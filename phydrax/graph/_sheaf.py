#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Matrix-free sheaf and connection Laplacians, heat flow, harmonic extension, and holonomy."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, assert_never, final

import equinox as eqx
import jax
import jax.core as jcore
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .. import ein
from .._dtype_names import (
    canonical_dtype,
    complex_precision_dtype,
    inexact_result_type,
    join_precision_dtype,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._model import register_artifact_value
from .._strict import StrictModule
from .._trainable import fixed_field, NonTrainableState
from .._validation import nonnegative_integer, positive_integer
from ..exterior._coefficients import (
    CoefficientSystem,
    graph_to_coefficient_system,
    SheafNormalization,
)
from ..linalg import (
    AbstractLinearOperator,
    ArraySpace,
    EuclideanPairing,
    hermitian_inverse_sqrt,
    hermitian_sqrt,
    HermitianSpectrum,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    LocalBlockDiagonalLinearOperator,
    matrix_exponential_action,
    MatrixFunctionPolicy,
    MatrixFunctionResult,
    OperatorCapabilities,
    OperatorPairing,
    OperatorProperties,
    prepare,
    prepare_local_block_factorization,
    solve,
    solve_local_blocks_detailed,
    StructuredDirect,
    TaylorExponentialPolicy,
)
from ..linalg._operators import _materialize_by_basis
from ..linalg._spaces import (
    _coordinate_dtype,
    _coordinate_pairing_weights,
    _has_diagonal_pairing,
    _has_euclidean_pairing,
)
from ..metrix._bures_wasserstein import (
    bures_wasserstein_geodesic_midpoint,
    BuresWassersteinSPDManifold,
)
from ..metrix._manifold import AbstractGeodesicManifold
from ..sparse import EdgeRelation, gather_routes, route_reduce
from ..typing import Bool, Float, parse, PyTree, Scalar
from ._cochain import GraphEdgeSemantics
from ._ir import GraphIR
from ._manifold_graph import (
    KNNSymmetrization,
    manifold_heat_kernel_graph,
    ManifoldGraphConnectivity,
    ManifoldHeatKernelResult,
)
from ._transport import (
    AbstractEdgeTransport,
    DiagonalEdgeTransport,
    EdgeTransportContext,
    FixedMatrixEdgeTransport,
    GeneralRestrictionTransport,
    IdentityEdgeTransport,
)


def _require_finite_float(value: object, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


def _require_positive_float(value: object, name: str, /) -> float:
    result = _require_finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be strictly positive; got {result}.")
    return result


def _require_nonnegative_float(value: object, name: str, /) -> float:
    result = _require_finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative; got {result}.")
    return result


def _real_dtype_of(dtype: DTypeLike, /) -> np.dtype:
    resolved = canonical_dtype(dtype)
    if jnp.issubdtype(resolved, jnp.complexfloating):
        return jnp.empty((), dtype=resolved).real.dtype
    if jnp.issubdtype(resolved, jnp.floating):
        return resolved
    return inexact_result_type(resolved)


def _complex_dtype_of(real_dtype: DTypeLike, /) -> np.dtype:
    return canonical_dtype(complex_precision_dtype(real_dtype))


def _inexact_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.bool_ or not jnp.issubdtype(array.dtype, jnp.number):
        raise TypeError(f"{name} must have a numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(inexact_result_type(array.dtype))
    return array


def _real_float_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.bool_ or jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.number):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(inexact_result_type(array.dtype))
    return array


def _scale_by_real(scale: Array, values: Array, /) -> Array:
    """Multiply real or complex ``values`` by real ``scale`` under strict dtype rules."""
    out_dtype = canonical_dtype(join_precision_dtype(scale.dtype, values.dtype))
    real_dt = _real_dtype_of(out_dtype)
    scale_r = scale.astype(real_dt)
    if jnp.issubdtype(out_dtype, jnp.complexfloating):
        vals_c = values.astype(out_dtype)
        return jax.lax.complex(scale_r * vals_c.real, scale_r * vals_c.imag)
    return scale_r * values.astype(real_dt)


def _hermitian_part(blocks: Array, /) -> Array:
    half = jnp.asarray(0.5, dtype=_real_dtype_of(blocks.dtype))
    return _scale_by_real(half, blocks + jnp.conj(jnp.swapaxes(blocks, -1, -2)))


def _apply_node_blocks(blocks: Array, values: Array, /) -> Array:
    """Apply ``(N, d, d)`` node blocks to ``(N, d, *channels)`` values."""
    num_nodes, fiber_dim, _ = blocks.shape
    payload_shape = values.shape[2:]
    out_dtype = canonical_dtype(join_precision_dtype(blocks.dtype, values.dtype))
    if num_nodes == 0 or any(size == 0 for size in payload_shape):
        return jnp.zeros((num_nodes, fiber_dim, *payload_shape), dtype=out_dtype)
    values_3d = values.reshape((num_nodes, fiber_dim, -1))
    if jnp.issubdtype(blocks.dtype, jnp.floating) and jnp.issubdtype(
        out_dtype, jnp.complexfloating
    ):
        real_dt = _real_dtype_of(out_dtype)
        b_real = blocks.astype(real_dt)
        v_c = values_3d.astype(out_dtype)
        out_r = ein.contract("nij,njp->nip", b_real, v_c.real)
        out_i = ein.contract("nij,njp->nip", b_real, v_c.imag)
        return jax.lax.complex(out_r, out_i).reshape(
            (num_nodes, fiber_dim, *payload_shape)
        )
    out = ein.contract(
        "nij,njp->nip",
        blocks.astype(out_dtype),
        values_3d.astype(out_dtype),
    )
    return out.reshape((num_nodes, fiber_dim, *payload_shape))


def _check_condition(
    value: Array,
    invalid: Array,
    message: str,
    /,
) -> Array:
    if isinstance(invalid, jcore.Tracer):
        return eqx.error_if(value, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return value


def _require_hermitian_valid(
    value: Array,
    valid: Array,
    message: str,
    /,
) -> Array:
    return _check_condition(value, ~jnp.all(valid), message)


def _solve_checked_local_blocks(
    blocks: Array,
    rhs: Array,
    *,
    positive_definite: bool,
    relative_pivot_tolerance: float | None = None,
    message: str,
) -> Array:
    factorization = prepare_local_block_factorization(
        blocks,
        positive_definite=positive_definite,
        relative_pivot_tolerance=relative_pivot_tolerance,
    )
    solved = solve_local_blocks_detailed(factorization, rhs)
    return _check_condition(solved.value, jnp.any(solved.failed_blocks), message)


def _validate_nonnegative_weights(
    weights: Array,
    valid: Array | None,
    name: str,
    /,
) -> Array:
    zero = jnp.asarray(0.0, dtype=weights.dtype)
    bad_entry = (~jnp.isfinite(weights)) | (weights < zero)
    if valid is not None:
        bad_entry = valid & bad_entry
    checked = _check_condition(
        weights,
        jnp.any(bad_entry),
        f"{name} must be finite and nonnegative on active edges.",
    )
    if valid is not None:
        return jnp.where(valid, checked, zero)
    return checked


def _validate_fiber_mask(
    fiber_mask: ArrayLike | None,
    num_nodes: int,
    fiber_dim: int | None,
    /,
) -> Array | None:
    if fiber_mask is None:
        return None
    mask = jnp.asarray(fiber_mask)
    if mask.dtype != jnp.bool_:
        raise TypeError(f"fiber_mask must have boolean dtype; got {mask.dtype!r}.")
    if mask.ndim != 2 or mask.shape[0] != num_nodes or mask.shape[1] < 1:
        raise ValueError(
            f"fiber_mask must have shape ({num_nodes}, fiber_dim) with fiber_dim >= 1; "
            f"got {mask.shape!r}."
        )
    if fiber_dim is not None and mask.shape[1] != fiber_dim:
        raise ValueError(
            f"fiber_mask fiber dimension ({mask.shape[1]}) must match fiber_dim ({fiber_dim})."
        )
    return mask


def _combine_active_mask(
    node_mask: Array | None,
    fiber_mask: Array | None,
    /,
) -> Array | None:
    if node_mask is None and fiber_mask is None:
        return None
    if node_mask is None:
        return fiber_mask
    if fiber_mask is None:
        return node_mask[:, None]
    return node_mask[:, None] & fiber_mask


def _apply_active_mask(values: Array, active_mask: Array | None, /) -> Array:
    if active_mask is None:
        return values
    expanded = active_mask.reshape(active_mask.shape + (1,) * (values.ndim - 2))
    return jnp.where(expanded, values, jnp.zeros((), dtype=values.dtype))


def _validate_fiber_metrics(
    fiber_metrics: ArrayLike | None,
    num_nodes: int,
    fiber_dim: int | None,
    /,
) -> Array | None:
    if fiber_metrics is None:
        return None
    metrics = _inexact_array(fiber_metrics, "fiber_metrics")
    if (
        metrics.ndim != 3
        or metrics.shape[0] != num_nodes
        or metrics.shape[1] != metrics.shape[2]
        or metrics.shape[1] < 1
    ):
        raise ValueError(
            f"fiber_metrics must have shape ({num_nodes}, d, d) with d >= 1; "
            f"got {metrics.shape!r}."
        )
    if fiber_dim is not None and metrics.shape[1] != fiber_dim:
        raise ValueError(
            f"fiber_metrics fiber dimension ({metrics.shape[1]}) must match "
            f"fiber_dim ({fiber_dim})."
        )
    factorization = prepare_local_block_factorization(metrics, positive_definite=True)
    return _check_condition(
        metrics,
        jnp.any(factorization.failed_blocks),
        "fiber_metrics must be finite, Hermitian, and positive definite.",
    )


def _effective_fiber_metrics(
    fiber_metrics: Array,
    active_mask: Array | None,
    dtype: np.dtype,
    /,
) -> Array:
    metrics = _hermitian_part(fiber_metrics.astype(dtype))
    if active_mask is None:
        return metrics
    num_nodes, fiber_dim, _ = metrics.shape
    mask_2d = jnp.broadcast_to(active_mask, (num_nodes, fiber_dim))
    mask_arr = mask_2d.astype(dtype)
    eye = jnp.broadcast_to(
        jnp.eye(fiber_dim, dtype=dtype)[None, :, :],
        (num_nodes, fiber_dim, fiber_dim),
    )
    one = jnp.asarray(1.0, dtype=dtype)
    inactive_diag = (one - mask_arr)[:, :, None] * eye
    return _hermitian_part(
        mask_arr[:, :, None] * metrics * mask_arr[:, None, :] + inactive_diag
    )


def _infer_graph_num_nodes(graph: GraphIR, node_count_hint: int | None, /) -> int:
    if graph.node_mask is not None:
        count = graph.node_mask.shape[0]
    elif graph.nodes is not None:
        leaves = jax.tree_util.tree_leaves(graph.nodes)
        if not leaves:
            raise ValueError("Graph node feature tree must contain at least one array.")
        count = jnp.asarray(leaves[0]).shape[0]
    elif not isinstance(graph.n_node, jcore.Tracer):
        count = graph.num_nodes
    elif node_count_hint is not None:
        count = node_count_hint
    else:
        raise ValueError("Unable to infer node count from a payload-free traced GraphIR.")
    if count < 1:
        raise ValueError(f"Graph must contain at least one node; got {count}.")
    return count


def _extract_raw_edge_weights(
    graph: GraphIR,
    edge_weight_key: str | None,
    raw_edge_count: int,
    /,
) -> Array:
    if edge_weight_key is None:
        return jnp.ones((raw_edge_count,), dtype=jnp.float64)
    if not isinstance(edge_weight_key, str) or not edge_weight_key:
        raise ValueError("edge_weight_key must be a nonempty string or None.")
    if not isinstance(graph.edges, Mapping) or edge_weight_key not in graph.edges:
        raise ValueError(f"GraphIR.edges has no {edge_weight_key!r} payload.")
    weights = _real_float_array(
        graph.edges[edge_weight_key], f"edges[{edge_weight_key!r}]"
    )
    if weights.shape != (raw_edge_count,):
        raise ValueError(
            f"Graph edge weights {edge_weight_key!r} must have shape ({raw_edge_count},); "
            f"got {weights.shape!r}."
        )
    return weights


def _canonical_reciprocal_orders_jax(
    senders: Array,
    receivers: Array,
    raw_valid: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute canonical ``u < v`` endpoints and forward/reverse gathers in pure JAX."""
    raw_count = senders.shape[0]
    cap = raw_count // 2
    has_active_self_loop = jnp.any(raw_valid & (senders == receivers))
    senders = _check_condition(
        senders,
        has_active_self_loop,
        "Self-loops are not supported in canonical undirected sheaf edges.",
    )

    is_fwd = senders < receivers
    is_rev = senders > receivers
    active_fwd = raw_valid & is_fwd
    active_rev = raw_valid & is_rev

    # Pass 1 preserves canonical slot indices when inactive edges remain reciprocal pairs.
    fwd_slot = jnp.lexsort((receivers, senders, ~is_fwd))[:cap]
    rev_slot = jnp.lexsort((senders, receivers, ~is_rev))[:cap]
    fwd_valid_1 = is_fwd[fwd_slot] & raw_valid[fwd_slot]
    rev_valid_1 = is_rev[rev_slot] & raw_valid[rev_slot]
    slot_aligned = (
        jnp.all(fwd_valid_1 == rev_valid_1)
        & jnp.all(
            (~fwd_valid_1)
            | (
                (senders[fwd_slot] == receivers[rev_slot])
                & (receivers[fwd_slot] == senders[rev_slot])
            )
        )
        & (
            jnp.sum(fwd_valid_1.astype(jnp.int32))
            == jnp.sum(active_fwd.astype(jnp.int32))
        )
        & (
            jnp.sum(rev_valid_1.astype(jnp.int32))
            == jnp.sum(active_rev.astype(jnp.int32))
        )
    )

    # Pass 2 packs active canonical edges first if inactive padding slots were asymmetric.
    fwd_pack = jnp.lexsort((receivers, senders, ~active_fwd))[:cap]
    rev_pack = jnp.lexsort((senders, receivers, ~active_rev))[:cap]
    fwd_order = jnp.where(slot_aligned, fwd_slot, fwd_pack)
    rev_order = jnp.where(slot_aligned, rev_slot, rev_pack)

    fwd_valid = active_fwd[fwd_order]
    rev_valid = active_rev[rev_order]
    u_raw = senders[fwd_order]
    v_raw = receivers[fwd_order]
    reciprocity_bad = (
        jnp.any(fwd_valid != rev_valid)
        | jnp.any(
            fwd_valid & ((u_raw != receivers[rev_order]) | (v_raw != senders[rev_order]))
        )
        | (jnp.sum(fwd_valid.astype(jnp.int32)) != jnp.sum(active_fwd.astype(jnp.int32)))
        | (jnp.sum(rev_valid.astype(jnp.int32)) != jnp.sum(active_rev.astype(jnp.int32)))
    )
    u_raw = _check_condition(
        u_raw,
        reciprocity_bad,
        "Reciprocal edge semantics require every active directed edge to have its reverse.",
    )
    safe_u = jnp.where(fwd_valid, u_raw, jnp.zeros((), dtype=jnp.int32))
    safe_v = jnp.where(fwd_valid, v_raw, jnp.zeros((), dtype=jnp.int32))
    return safe_u, safe_v, fwd_order, rev_order, fwd_valid


def _symmetrize_reciprocal_weights(
    raw_weights: Array,
    fwd_order: Array,
    rev_order: Array,
    fwd_valid: Array,
    /,
) -> Array:
    zero_w = jnp.zeros((), dtype=raw_weights.dtype)
    w_fwd = raw_weights[fwd_order]
    w_rev = raw_weights[rev_order]
    rtol = jnp.asarray(1e-8, dtype=raw_weights.dtype)
    atol = jnp.asarray(1e-12, dtype=raw_weights.dtype)
    mismatch = fwd_valid & (
        jnp.abs(w_fwd - w_rev) > atol + rtol * jnp.maximum(jnp.abs(w_fwd), jnp.abs(w_rev))
    )
    w_fwd = _check_condition(
        w_fwd,
        jnp.any(mismatch),
        "Reciprocal edge weights must agree across forward and reverse directions.",
    )
    half = jnp.asarray(0.5, dtype=raw_weights.dtype)
    return jnp.where(fwd_valid, half * (w_fwd + w_rev), zero_w)


def _canonical_reciprocal_edges_jax(
    senders: Array,
    receivers: Array,
    raw_weights: Array,
    raw_valid: Array,
    *,
    has_explicit_weights: bool,
) -> tuple[Array, Array, Array, Array]:
    """Extract canonical ``u < v`` edges from reciprocal directed edges in pure JAX."""
    safe_u, safe_v, fwd_order, rev_order, fwd_valid = _canonical_reciprocal_orders_jax(
        senders, receivers, raw_valid
    )
    if has_explicit_weights:
        weights = jnp.zeros(safe_u.shape, dtype=raw_weights.dtype)
    else:
        weights = _symmetrize_reciprocal_weights(
            raw_weights, fwd_order, rev_order, fwd_valid
        )
    return safe_u, safe_v, weights, fwd_valid


def _canonical_undirected_once_orders_jax(
    senders: Array,
    receivers: Array,
    raw_valid: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute canonical ``u < v`` endpoints and lexsort permutation in pure JAX."""
    has_active_self_loop = jnp.any(raw_valid & (senders == receivers))
    senders = _check_condition(
        senders,
        has_active_self_loop,
        "Self-loops are not supported in canonical undirected sheaf edges.",
    )
    u_raw = jnp.minimum(senders, receivers)
    v_raw = jnp.maximum(senders, receivers)
    is_nonloop = u_raw < v_raw
    order = jnp.lexsort((v_raw, u_raw, ~is_nonloop))
    valid = is_nonloop[order] & raw_valid[order]
    safe_u = jnp.where(valid, u_raw[order], jnp.zeros((), dtype=jnp.int32))
    safe_v = jnp.where(valid, v_raw[order], jnp.zeros((), dtype=jnp.int32))
    return safe_u, safe_v, order, valid


def _canonical_undirected_once_jax(
    senders: Array,
    receivers: Array,
    raw_weights: Array,
    raw_valid: Array,
    *,
    has_explicit_weights: bool,
) -> tuple[Array, Array, Array, Array]:
    """Extract canonical ``u < v`` edges from single-direction undirected edges."""
    safe_u, safe_v, order, valid = _canonical_undirected_once_orders_jax(
        senders, receivers, raw_valid
    )
    if has_explicit_weights:
        weights = jnp.zeros(safe_u.shape, dtype=raw_weights.dtype)
    else:
        zero_w = jnp.zeros((), dtype=raw_weights.dtype)
        weights = jnp.where(valid, raw_weights[order], zero_w)
    return safe_u, safe_v, weights, valid


def _coalesced_edge_partition(
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    edge_semantics: GraphEdgeSemantics,
    /,
) -> tuple[Array, Array, np.ndarray]:
    """Build canonical sorted ``(u, v)`` endpoints and segment IDs for coalesced edges."""
    if np.any(senders_np == receivers_np):
        raise ValueError(
            "Self-loops are not supported in canonical undirected sheaf edges."
        )
    oriented_pairs = set(zip(senders_np.tolist(), receivers_np.tolist(), strict=True))
    match edge_semantics:
        case "reciprocal":
            for src, dst in oriented_pairs:
                if (dst, src) not in oriented_pairs:
                    raise ValueError(
                        "Reciprocal edge semantics require every active directed edge to have its reverse."
                    )
            canonical_pairs = {
                (min(src, dst), max(src, dst)) for src, dst in oriented_pairs
            }
        case "undirected_once":
            canonical_pairs = {
                (min(src, dst), max(src, dst)) for src, dst in oriented_pairs
            }
        case _:
            assert_never(edge_semantics)

    ordered = sorted(canonical_pairs)
    u_arr = jnp.asarray([pair[0] for pair in ordered], dtype=jnp.int32)
    v_arr = jnp.asarray([pair[1] for pair in ordered], dtype=jnp.int32)
    pair_to_id = {pair: idx for idx, pair in enumerate(ordered)}
    canon_ids = np.asarray(
        [
            pair_to_id[(min(src, dst), max(src, dst))]
            for src, dst in zip(senders_np.tolist(), receivers_np.tolist(), strict=True)
        ],
        dtype=np.int32,
    )
    return u_arr, v_arr, canon_ids


def _canonical_edges_concrete_coalesced(
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    raw_weights: Array,
    edge_semantics: GraphEdgeSemantics,
    *,
    has_explicit_weights: bool,
) -> tuple[Array, Array, Array]:
    """Coalesce duplicate concrete unmasked directed edges identically to ``graph_to_cochain_complex``."""
    u_arr, v_arr, canon_ids = _coalesced_edge_partition(
        senders_np, receivers_np, edge_semantics
    )
    edge_count = u_arr.shape[0]
    if has_explicit_weights:
        return u_arr, v_arr, jnp.zeros((edge_count,), dtype=raw_weights.dtype)

    ids_arr = jnp.asarray(canon_ids, dtype=jnp.int32)
    if edge_semantics == "reciprocal":
        is_fwd = jnp.asarray(senders_np < receivers_np, dtype=jnp.bool_)
        zero = jnp.zeros((), dtype=raw_weights.dtype)
        fwd_w = jax.ops.segment_sum(
            jnp.where(is_fwd, raw_weights, zero), ids_arr, num_segments=edge_count
        )
        rev_w = jax.ops.segment_sum(
            jnp.where(~is_fwd, raw_weights, zero), ids_arr, num_segments=edge_count
        )
        rtol = jnp.asarray(1e-8, dtype=raw_weights.dtype)
        atol = jnp.asarray(1e-12, dtype=raw_weights.dtype)
        mismatch = jnp.abs(fwd_w - rev_w) > atol + rtol * jnp.maximum(
            jnp.abs(fwd_w), jnp.abs(rev_w)
        )
        fwd_w = _check_condition(
            fwd_w,
            jnp.any(mismatch),
            "Reciprocal edge weights must agree across forward and reverse directions.",
        )
        half = jnp.asarray(0.5, dtype=raw_weights.dtype)
        return u_arr, v_arr, half * (fwd_w + rev_w)

    weights = jax.ops.segment_sum(raw_weights, ids_arr, num_segments=edge_count)
    return u_arr, v_arr, weights


def _canonical_features_concrete_coalesced(
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    raw_features: Array,
    edge_semantics: GraphEdgeSemantics,
    /,
) -> Array:
    """Coalesce concrete unmasked edge features into canonical sorted ``(E, *feat_shape)``."""
    u_arr, _, canon_ids = _coalesced_edge_partition(
        senders_np, receivers_np, edge_semantics
    )
    edge_count = u_arr.shape[0]
    feat_shape = raw_features.shape[1:]
    if any(size == 0 for size in feat_shape):
        return jnp.zeros((edge_count, *feat_shape), dtype=raw_features.dtype)

    ids_arr = jnp.asarray(canon_ids, dtype=jnp.int32)
    real_dt = _real_dtype_of(raw_features.dtype)
    flat = raw_features.reshape((raw_features.shape[0], -1))
    one = jnp.ones((raw_features.shape[0],), dtype=real_dt)
    zero_r = jnp.zeros((), dtype=real_dt)
    zero_f = jnp.zeros((), dtype=raw_features.dtype)
    if edge_semantics == "reciprocal":
        is_fwd = jnp.asarray(senders_np < receivers_np, dtype=jnp.bool_)
        fwd_sum = jax.ops.segment_sum(
            jnp.where(is_fwd[:, None], flat, zero_f), ids_arr, num_segments=edge_count
        )
        rev_sum = jax.ops.segment_sum(
            jnp.where(~is_fwd[:, None], flat, zero_f), ids_arr, num_segments=edge_count
        )
        fwd_cnt = jax.ops.segment_sum(
            jnp.where(is_fwd, one, zero_r), ids_arr, num_segments=edge_count
        )
        rev_cnt = jax.ops.segment_sum(
            jnp.where(~is_fwd, one, zero_r), ids_arr, num_segments=edge_count
        )
        half = jnp.asarray(0.5, dtype=real_dt)
        fwd_mean = _scale_by_real(
            (jnp.asarray(1.0, dtype=real_dt) / fwd_cnt)[:, None], fwd_sum
        )
        rev_mean = _scale_by_real(
            (jnp.asarray(1.0, dtype=real_dt) / rev_cnt)[:, None], rev_sum
        )
        return _scale_by_real(half, fwd_mean + rev_mean).reshape(
            (edge_count, *feat_shape)
        )

    feat_sum = jax.ops.segment_sum(flat, ids_arr, num_segments=edge_count)
    cnt = jax.ops.segment_sum(one, ids_arr, num_segments=edge_count)
    inv_cnt = (jnp.asarray(1.0, dtype=real_dt) / cnt)[:, None]
    return _scale_by_real(inv_cnt, feat_sum).reshape((edge_count, *feat_shape))


def _validate_single_sheaf_graph(graph: GraphIR, /) -> None:
    if not isinstance(graph, GraphIR):
        raise TypeError("graph must be a GraphIR.")
    graph.validate()
    if graph.graph_mask is None:
        if graph.num_graphs != 1:
            raise ValueError("Sheaf Laplacian operations require a single graph.")
    elif not isinstance(graph.graph_mask, jcore.Tracer):
        if np.count_nonzero(np.asarray(graph.graph_mask, dtype=np.bool_)) > 1:
            raise ValueError(
                "Sheaf Laplacian operations require at most one active graph."
            )


def _concrete_duplicate_endpoints(
    raw_s: Array,
    raw_r: Array,
    semantics: GraphEdgeSemantics,
    *,
    has_mask: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return host endpoints when concrete unmasked input contains duplicate edges."""
    if has_mask or isinstance(raw_s, jcore.Tracer) or isinstance(raw_r, jcore.Tracer):
        return None
    s_np = np.asarray(raw_s, dtype=np.int32)
    r_np = np.asarray(raw_r, dtype=np.int32)
    if semantics == "reciprocal":
        unique_count = len(set(zip(s_np.tolist(), r_np.tolist(), strict=True)))
    else:
        unique_count = len(
            {
                (min(src, dst), max(src, dst))
                for src, dst in zip(s_np.tolist(), r_np.tolist(), strict=True)
            }
        )
    if unique_count != raw_s.shape[0]:
        return s_np, r_np
    return None


def _extract_canonical_edges_dispatch(
    raw_s: Array,
    raw_r: Array,
    raw_weights: Array,
    raw_valid: Array,
    semantics: GraphEdgeSemantics,
    *,
    has_mask: bool,
    has_explicit_weights: bool,
) -> tuple[Array, Array, Array, Array | None]:
    dup_endpoints = _concrete_duplicate_endpoints(
        raw_s, raw_r, semantics, has_mask=has_mask
    )
    if dup_endpoints is not None:
        s_np, r_np = dup_endpoints
        senders, receivers, weights = _canonical_edges_concrete_coalesced(
            s_np,
            r_np,
            raw_weights,
            semantics,
            has_explicit_weights=has_explicit_weights,
        )
        return senders, receivers, weights, None

    match semantics:
        case "reciprocal":
            senders, receivers, weights, valid_arr = _canonical_reciprocal_edges_jax(
                raw_s,
                raw_r,
                raw_weights,
                raw_valid,
                has_explicit_weights=has_explicit_weights,
            )
        case "undirected_once":
            senders, receivers, weights, valid_arr = _canonical_undirected_once_jax(
                raw_s,
                raw_r,
                raw_weights,
                raw_valid,
                has_explicit_weights=has_explicit_weights,
            )
        case _:
            assert_never(semantics)
    return senders, receivers, weights, (valid_arr if has_mask else None)


def _apply_node_mask_to_edges(
    senders: Array,
    receivers: Array,
    edge_valid: Array | None,
    node_mask: Array | None,
    /,
) -> tuple[Array, Array, Array | None]:
    if node_mask is None:
        return senders, receivers, edge_valid
    endpoints_active = node_mask[senders] & node_mask[receivers]
    merged_valid = (
        endpoints_active if edge_valid is None else (edge_valid & endpoints_active)
    )
    zero = jnp.zeros((), dtype=jnp.int32)
    return (
        jnp.where(merged_valid, senders, zero),
        jnp.where(merged_valid, receivers, zero),
        merged_valid,
    )


def _canonical_sheaf_edges(
    graph: GraphIR,
    edge_weights: ArrayLike | None,
    edge_weight_key: str | None,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    /,
    *,
    node_count_hint: int | None = None,
) -> tuple[int, Array, Array, Array, Array | None, Array | None]:
    """Extract canonical ``u < v`` undirected sheaf edges respecting node/edge masks."""
    _validate_single_sheaf_graph(graph)
    semantics = parse(edge_semantics, GraphEdgeSemantics, "edge_semantics")
    if edge_weights is not None and edge_weight_key is not None:
        raise ValueError("Specify at most one of edge_weights or edge_weight_key.")

    num_nodes = _infer_graph_num_nodes(graph, node_count_hint)
    node_mask = graph.node_mask
    explicit_weights = (
        None if edge_weights is None else _real_float_array(edge_weights, "edge_weights")
    )
    if explicit_weights is not None and explicit_weights.ndim != 1:
        raise ValueError(
            f"edge_weights must be rank-1; got shape {explicit_weights.shape!r}."
        )

    if graph.senders is None or graph.receivers is None or graph.senders.shape[0] == 0:
        w_dtype = jnp.float64 if explicit_weights is None else explicit_weights.dtype
        if explicit_weights is not None and explicit_weights.shape != (0,):
            raise ValueError(
                f"edge_weights must have shape (0,) for an edgeless graph; "
                f"got {explicit_weights.shape!r}."
            )
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        return (
            num_nodes,
            empty_idx,
            empty_idx,
            jnp.zeros((0,), dtype=w_dtype),
            None,
            node_mask,
        )

    raw_s = graph.senders.astype(jnp.int32)
    raw_r = graph.receivers.astype(jnp.int32)
    raw_count = raw_s.shape[0]
    raw_weights = (
        jnp.ones((raw_count,), dtype=explicit_weights.dtype)
        if explicit_weights is not None
        else _extract_raw_edge_weights(graph, edge_weight_key, raw_count)
    )
    has_mask = graph.edge_mask is not None or node_mask is not None
    raw_valid = (
        jnp.ones((raw_count,), dtype=jnp.bool_)
        if graph.edge_mask is None
        else graph.edge_mask.astype(jnp.bool_)
    )
    senders, receivers, weights, edge_valid = _extract_canonical_edges_dispatch(
        raw_s,
        raw_r,
        raw_weights,
        raw_valid,
        semantics,
        has_mask=has_mask,
        has_explicit_weights=explicit_weights is not None,
    )
    senders, receivers, edge_valid = _apply_node_mask_to_edges(
        senders, receivers, edge_valid, node_mask
    )

    edge_count = senders.shape[0]
    if explicit_weights is not None:
        if explicit_weights.shape != (edge_count,):
            raise ValueError(
                f"edge_weights must have shape ({edge_count},); "
                f"got {explicit_weights.shape!r}."
            )
        weights = explicit_weights

    weights = _validate_nonnegative_weights(weights, edge_valid, "edge_weights")
    return num_nodes, senders, receivers, weights, edge_valid, node_mask


def _canonical_graph_edge_features(
    graph: GraphIR,
    feature_key: str,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    /,
) -> Array | None:
    """Align ``graph.edges[feature_key]`` to canonical ``(E_undir, *feat_shape)`` order."""
    _validate_single_sheaf_graph(graph)
    if not isinstance(feature_key, str) or not feature_key:
        raise ValueError("feature_key must be a nonempty string.")
    semantics = parse(edge_semantics, GraphEdgeSemantics, "edge_semantics")
    if not isinstance(graph.edges, Mapping) or feature_key not in graph.edges:
        return None
    raw_feat = _inexact_array(graph.edges[feature_key], f"edges[{feature_key!r}]")
    if graph.senders is None or graph.receivers is None or graph.senders.shape[0] == 0:
        if raw_feat.ndim < 1 or raw_feat.shape[0] != 0:
            raise ValueError(
                f"Graph edge feature {feature_key!r} must have leading size 0 for an "
                f"edgeless graph; got shape {raw_feat.shape!r}."
            )
        return raw_feat

    raw_s = graph.senders.astype(jnp.int32)
    raw_r = graph.receivers.astype(jnp.int32)
    raw_count = raw_s.shape[0]
    if raw_feat.ndim < 1 or raw_feat.shape[0] != raw_count:
        raise ValueError(
            f"Graph edge feature {feature_key!r} must have leading size {raw_count}; "
            f"got shape {raw_feat.shape!r}."
        )

    node_mask = graph.node_mask
    has_mask = graph.edge_mask is not None or node_mask is not None
    raw_valid = (
        jnp.ones((raw_count,), dtype=jnp.bool_)
        if graph.edge_mask is None
        else graph.edge_mask.astype(jnp.bool_)
    )
    dup_endpoints = _concrete_duplicate_endpoints(
        raw_s, raw_r, semantics, has_mask=has_mask
    )
    if dup_endpoints is not None:
        s_np, r_np = dup_endpoints
        return _canonical_features_concrete_coalesced(s_np, r_np, raw_feat, semantics)

    match semantics:
        case "reciprocal":
            safe_u, safe_v, fwd_order, rev_order, valid_arr = (
                _canonical_reciprocal_orders_jax(raw_s, raw_r, raw_valid)
            )
            half = jnp.asarray(0.5, dtype=_real_dtype_of(raw_feat.dtype))
            feat = _scale_by_real(half, raw_feat[fwd_order] + raw_feat[rev_order])
        case "undirected_once":
            safe_u, safe_v, order, valid_arr = _canonical_undirected_once_orders_jax(
                raw_s, raw_r, raw_valid
            )
            feat = raw_feat[order]
        case _:
            assert_never(semantics)

    edge_valid = valid_arr if has_mask else None
    _, _, edge_valid = _apply_node_mask_to_edges(safe_u, safe_v, edge_valid, node_mask)
    if edge_valid is not None:
        valid_exp = edge_valid.reshape((feat.shape[0],) + (1,) * (feat.ndim - 1))
        feat = jnp.where(valid_exp, feat, jnp.zeros((), dtype=feat.dtype))
    return feat


def _resolve_section_layout(
    values: Array,
    num_nodes: int,
    expected_fiber: int | None,
    name: str,
    /,
    *,
    batch_ndim: int = 0,
) -> tuple[tuple[int, ...], int, tuple[int, ...]]:
    """Split ``values.shape`` into ``(batch_shape, fiber_dim, channel_shape)``."""
    resolved_batch_ndim = nonnegative_integer(batch_ndim, "batch_ndim")
    if values.ndim < resolved_batch_ndim + 2:
        raise ValueError(
            f"{name} must have at least {resolved_batch_ndim + 2} dimensions "
            f"((*batch[{resolved_batch_ndim}], num_nodes, fiber_dim, *channels)); "
            f"got shape {values.shape!r}."
        )
    batch_shape = values.shape[:resolved_batch_ndim]
    node_axis = values.shape[resolved_batch_ndim]
    fiber_axis = values.shape[resolved_batch_ndim + 1]
    channel_shape = values.shape[resolved_batch_ndim + 2 :]
    if node_axis != num_nodes:
        raise ValueError(
            f"{name} axis {resolved_batch_ndim} ({node_axis}) must match "
            f"num_nodes ({num_nodes}) for batch_ndim={resolved_batch_ndim}; "
            f"got shape {values.shape!r}."
        )
    if fiber_axis < 1:
        raise ValueError(
            f"{name} axis {resolved_batch_ndim + 1} must be positive; got {fiber_axis}."
        )
    if expected_fiber is not None and fiber_axis != expected_fiber:
        raise ValueError(
            f"{name} axis {resolved_batch_ndim + 1} ({fiber_axis}) must match "
            f"expected size ({expected_fiber}); got shape {values.shape!r}."
        )
    return batch_shape, fiber_axis, channel_shape


def _infer_expected_fiber_dim(
    transport: AbstractEdgeTransport,
    fiber_mask: Array | None,
    fiber_metrics: Array | None,
    explicit_fiber_dim: int | None = None,
    /,
) -> int | None:
    candidates: list[tuple[str, int]] = []
    if explicit_fiber_dim is not None:
        candidates.append(
            ("fiber_dim", positive_integer(explicit_fiber_dim, "fiber_dim"))
        )
    if transport.source_fiber_dim is not None:
        candidates.append(("transport.source_fiber_dim", transport.source_fiber_dim))
    if fiber_mask is not None:
        candidates.append(("fiber_mask", fiber_mask.shape[1]))
    if fiber_metrics is not None:
        candidates.append(("fiber_metrics", fiber_metrics.shape[1]))
    if not candidates:
        return None
    first_name, first_val = candidates[0]
    for other_name, other_val in candidates[1:]:
        if other_val != first_val:
            raise ValueError(
                f"{other_name} ({other_val}) disagrees with {first_name} ({first_val})."
            )
    return first_val


def _validate_transport_for_graph(
    transport: AbstractEdgeTransport,
    edge_count: int,
    /,
) -> None:
    if not isinstance(transport, AbstractEdgeTransport):
        raise TypeError("transport must be an AbstractEdgeTransport.")
    if transport.num_edges is not None and transport.num_edges != edge_count:
        raise ValueError(
            f"transport.num_edges ({transport.num_edges}) does not match canonical "
            f"undirected edge count ({edge_count})."
        )
    if (
        not isinstance(transport, GeneralRestrictionTransport)
        and transport.source_fiber_dim is not None
        and transport.target_fiber_dim is not None
        and transport.source_fiber_dim != transport.target_fiber_dim
    ):
        raise ValueError(
            "Endpoint transport must have matching source and target fiber dimensions; "
            "use GeneralRestrictionTransport for rectangular restriction maps."
        )


def _edge_relations(
    senders: Array,
    receivers: Array,
    num_nodes: int,
    edge_valid: Array | None,
    /,
) -> tuple[EdgeRelation, EdgeRelation]:
    rel_uv = EdgeRelation(
        senders,
        receivers,
        source_size=num_nodes,
        target_size=num_nodes,
        valid=edge_valid,
    )
    rel_vu = EdgeRelation(
        receivers,
        senders,
        source_size=num_nodes,
        target_size=num_nodes,
        valid=edge_valid,
    )
    return rel_uv, rel_vu


def _edge_restriction_grams(
    transport: AbstractEdgeTransport,
    edge_count: int,
    fiber_dim: int,
    dtype: np.dtype,
    context: EdgeTransportContext | None,
    /,
) -> tuple[Array, Array]:
    """Compute per-edge Gram matrices ``(F_u^H F_u, F_v^H F_v)`` of shape ``(E, d, d)``."""
    if edge_count == 0:
        empty = jnp.zeros((0, fiber_dim, fiber_dim), dtype=dtype)
        return empty, empty

    eye_e = jnp.broadcast_to(
        jnp.eye(fiber_dim, dtype=dtype)[None, :, :],
        (edge_count, fiber_dim, fiber_dim),
    )
    if isinstance(transport, GeneralRestrictionTransport):
        f_u = transport.source_maps.astype(dtype)
        f_v = transport.target_maps.astype(dtype)
        src_gram = ein.contract("eji,ejk->eik", jnp.conj(f_u), f_u)
        tgt_gram = ein.contract("eji,ejk->eik", jnp.conj(f_v), f_v)
        return src_gram, tgt_gram
    if isinstance(transport, FixedMatrixEdgeTransport):
        f_v = transport.matrices.astype(dtype)
        tgt_gram = ein.contract("eji,ejk->eik", jnp.conj(f_v), f_v)
        return eye_e, tgt_gram
    if isinstance(transport, DiagonalEdgeTransport):
        if transport.is_unitary:
            return eye_e, eye_e
        w = transport.weights.astype(dtype)
        diag_sq = jnp.real(jnp.conj(w) * w).astype(dtype)
        tgt_gram = diag_sq[:, :, None] * eye_e
        return eye_e, tgt_gram

    probe = eye_e
    f_u = transport.apply_source_restriction(probe, context=context).astype(dtype)
    f_v = transport.apply_target_restriction(probe, context=context).astype(dtype)
    src_gram = ein.contract("eji,ejk->eik", jnp.conj(f_u), f_u)
    tgt_gram = ein.contract("eji,ejk->eik", jnp.conj(f_v), f_v)
    return src_gram, tgt_gram


def _assemble_weak_degree_blocks(
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    num_nodes: int,
    fiber_dim: int,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    dtype: np.dtype,
    context: EdgeTransportContext | None,
    /,
) -> Array:
    """Assemble ``(N, d, d)`` Hermitian PSD vertex degree blocks ``D_weak``."""
    edge_count = senders.shape[0]
    if edge_count == 0:
        return jnp.zeros((num_nodes, fiber_dim, fiber_dim), dtype=dtype)
    rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
    if transport.is_unitary and not isinstance(transport, GeneralRestrictionTransport):
        deg = route_reduce(rel_vu, weights) + route_reduce(rel_uv, weights)
        eye = jnp.eye(fiber_dim, dtype=dtype)[None, :, :]
        blocks = _scale_by_real(deg[:, None, None], eye)
    else:
        src_gram, tgt_gram = _edge_restriction_grams(
            transport, edge_count, fiber_dim, dtype, context
        )
        w_exp = weights[:, None, None]
        blocks = route_reduce(rel_vu, _scale_by_real(w_exp, src_gram)) + route_reduce(
            rel_uv, _scale_by_real(w_exp, tgt_gram)
        )
    blocks = _hermitian_part(blocks)
    if active_mask is not None:
        mask_2d = jnp.broadcast_to(active_mask, (num_nodes, fiber_dim)).astype(dtype)
        blocks = mask_2d[:, :, None] * blocks * mask_2d[:, None, :]
    return _hermitian_part(blocks)


def _regularized_spectral_degree(
    metric_degree: Array,
    tolerance: float,
    /,
) -> tuple[Array, Array]:
    """Project out degree modes ``<= tolerance`` and shift the nullspace to SPD."""
    hermitian = _hermitian_part(metric_degree)
    spectrum = HermitianSpectrum(jax.lax.stop_gradient(hermitian), tolerance=tolerance)
    eigenvalues = _require_hermitian_valid(
        spectrum.eigenvalues,
        spectrum.valid,
        "Degree block eigendecomposition failed: blocks must be finite and Hermitian.",
    )
    eigenvectors = spectrum.eigenvectors
    tol = jnp.asarray(tolerance, dtype=eigenvalues.dtype)
    active = eigenvalues > tol
    all_active = jnp.all(active, axis=-1)
    none_active = ~jnp.any(active, axis=-1)
    rank = hermitian.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(rank, dtype=hermitian.dtype), hermitian.shape)
    projector = (
        eigenvectors * active.astype(eigenvectors.dtype)[..., None, :]
    ) @ jnp.conj(jnp.swapaxes(eigenvectors, -1, -2))
    projector = _hermitian_part(projector)
    projector = jnp.where(all_active[:, None, None], eye, projector)
    projector = jnp.where(none_active[:, None, None], jnp.zeros_like(eye), projector)
    projector = jax.lax.stop_gradient(projector)
    null_projector = eye - projector
    shift = jnp.asarray(max(1.0, 2.0 * tolerance), dtype=_real_dtype_of(hermitian.dtype))
    regularized = _hermitian_part(
        projector @ hermitian @ projector + _scale_by_real(shift, null_projector)
    )
    return regularized, projector


def _weak_laplacian_core(
    values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    /,
) -> Array:
    """Apply matrix-free unnormalized weak sheaf Laplacian ``P δ^H W δ P x``."""
    num_nodes = values.shape[0]
    edge_count = senders.shape[0]
    x_masked = _apply_active_mask(values.astype(out_dtype), active_mask)
    if edge_count == 0:
        return jnp.zeros_like(x_masked)

    rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
    x_u = gather_routes(rel_uv, x_masked)
    x_v = gather_routes(rel_vu, x_masked)
    w_exp = weights.reshape((edge_count,) + (1,) * (x_u.ndim - 1))

    if transport.is_unitary and not isinstance(transport, GeneralRestrictionTransport):
        p_xv = transport.apply(x_v, context=context).astype(out_dtype)
        ph_xu = transport.apply_adjoint(x_u, context=context).astype(out_dtype)
        contrib_u = _scale_by_real(w_exp, x_u - p_xv)
        contrib_v = _scale_by_real(w_exp, x_v - ph_xu)
    else:
        r_u = transport.apply_source_restriction(x_u, context=context).astype(out_dtype)
        r_v = transport.apply_target_restriction(x_v, context=context).astype(out_dtype)
        diff = _scale_by_real(w_exp, r_u - r_v)
        contrib_u = transport.apply_source_restriction_adjoint(
            diff, context=context
        ).astype(out_dtype)
        contrib_v = -transport.apply_target_restriction_adjoint(
            diff, context=context
        ).astype(out_dtype)

    out = route_reduce(rel_vu, contrib_u) + route_reduce(rel_uv, contrib_v)
    return _apply_active_mask(out.astype(out_dtype), active_mask)


def _infer_action_dtype(
    values_dtype: DTypeLike,
    weights_dtype: DTypeLike,
    transport: AbstractEdgeTransport,
    fiber_metrics: Array | None,
    /,
) -> np.dtype:
    dtypes: list[DTypeLike] = [values_dtype, weights_dtype]
    for leaf in jax.tree_util.tree_leaves(transport):
        if eqx.is_inexact_array(leaf):
            dtypes.append(leaf.dtype)
    if fiber_metrics is not None:
        dtypes.append(fiber_metrics.dtype)
    joined = canonical_dtype(join_precision_dtype(*dtypes))
    if transport._produces_complex_output() and not jnp.issubdtype(
        joined, jnp.complexfloating
    ):
        return _complex_dtype_of(_real_dtype_of(joined))
    return joined


def _prepare_metric_and_degree_blocks(
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    num_nodes: int,
    fiber_dim: int,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    fiber_metrics: Array | None,
    degree_tolerance: float,
    dtype: np.dtype,
    context: EdgeTransportContext | None,
    /,
) -> tuple[Array, Array, Array | None, Array | None]:
    """Assemble ``(D_weak, metric_degree, M_sqrt, M_inv_sqrt)`` for block normalization."""
    d_weak = _assemble_weak_degree_blocks(
        senders,
        receivers,
        weights,
        edge_valid,
        num_nodes,
        fiber_dim,
        transport,
        active_mask,
        dtype,
        context,
    )
    if fiber_metrics is None:
        return d_weak, d_weak, None, None
    g_eff = _effective_fiber_metrics(fiber_metrics, active_mask, dtype)
    m_sqrt_res = hermitian_sqrt(g_eff, tolerance=degree_tolerance)
    m_sqrt = _require_hermitian_valid(
        m_sqrt_res.value,
        m_sqrt_res.valid,
        "fiber_metrics square root failed: blocks must be finite and Hermitian PSD.",
    ).astype(dtype)
    m_inv_sqrt_res = hermitian_inverse_sqrt(g_eff, tolerance=degree_tolerance)
    m_inv_sqrt = _require_hermitian_valid(
        m_inv_sqrt_res.value,
        m_inv_sqrt_res.valid,
        "fiber_metrics inverse square root failed: blocks must be strictly positive definite.",
    ).astype(dtype)
    metric_degree = _hermitian_part(m_inv_sqrt @ d_weak @ m_inv_sqrt)
    return d_weak, metric_degree, m_sqrt, m_inv_sqrt


def _apply_unitary_normalized_core(
    values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    normalization: SheafNormalization,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    *,
    adjoint: bool = False,
) -> Array:
    """Fast O(E) path for unitary transports without custom ``fiber_metrics``."""
    num_nodes = values.shape[0]
    edge_count = senders.shape[0]
    if edge_count == 0:
        return jnp.zeros(values.shape, dtype=out_dtype)

    x_masked = _apply_active_mask(values.astype(out_dtype), active_mask)
    real_dt = _real_dtype_of(out_dtype)
    rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
    deg = (route_reduce(rel_vu, weights) + route_reduce(rel_uv, weights)).astype(real_dt)
    tol = jnp.asarray(degree_tolerance, dtype=real_dt)
    one = jnp.asarray(1.0, dtype=real_dt)
    zero = jnp.asarray(0.0, dtype=real_dt)
    active_deg = deg > tol
    safe_deg = jnp.where(active_deg, deg, one)
    trailing = (1,) * (x_masked.ndim - 1)

    match normalization:
        case "none":
            return _weak_laplacian_core(
                x_masked,
                senders,
                receivers,
                weights,
                edge_valid,
                transport,
                active_mask,
                context,
                out_dtype,
            )
        case "symmetric":
            inv_sqrt = jnp.where(active_deg, jax.lax.rsqrt(safe_deg), zero).reshape(
                (num_nodes, *trailing)
            )
            x_in = _scale_by_real(inv_sqrt, x_masked)
            y = _weak_laplacian_core(
                x_in,
                senders,
                receivers,
                weights,
                edge_valid,
                transport,
                active_mask,
                context,
                out_dtype,
            )
            return _apply_active_mask(_scale_by_real(inv_sqrt, y), active_mask)
        case "random_walk":
            inv_deg = jnp.where(active_deg, one / safe_deg, zero).reshape(
                (num_nodes, *trailing)
            )
            if adjoint:
                x_in = _scale_by_real(inv_deg, x_masked)
                return _weak_laplacian_core(
                    x_in,
                    senders,
                    receivers,
                    weights,
                    edge_valid,
                    transport,
                    active_mask,
                    context,
                    out_dtype,
                )
            y = _weak_laplacian_core(
                x_masked,
                senders,
                receivers,
                weights,
                edge_valid,
                transport,
                active_mask,
                context,
                out_dtype,
            )
            return _apply_active_mask(_scale_by_real(inv_deg, y), active_mask)
        case _:
            assert_never(normalization)


def _apply_general_unnormalized_core(
    x_masked: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    fiber_metrics: Array | None,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    /,
) -> Array:
    weak_out = _weak_laplacian_core(
        x_masked,
        senders,
        receivers,
        weights,
        edge_valid,
        transport,
        active_mask,
        context,
        out_dtype,
    )
    if fiber_metrics is None:
        return weak_out
    g_eff = _effective_fiber_metrics(fiber_metrics, active_mask, out_dtype)
    solved = _solve_checked_local_blocks(
        g_eff,
        weak_out,
        positive_definite=True,
        relative_pivot_tolerance=0.0,
        message="Local fiber_metrics block solve failed in unnormalized sheaf Laplacian.",
    ).astype(out_dtype)
    return _apply_active_mask(solved, active_mask)


def _apply_general_symmetric_core(
    x_masked: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    regularized: Array,
    projector: Array,
    m_sqrt: Array | None,
    m_inv_sqrt: Array | None,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    /,
) -> Array:
    inv_sqrt_res = hermitian_inverse_sqrt(regularized, tolerance=degree_tolerance)
    inv_sqrt_reg = _require_hermitian_valid(
        inv_sqrt_res.value,
        inv_sqrt_res.valid,
        "Regularized degree inverse square root failed in symmetric sheaf Laplacian.",
    ).astype(out_dtype)
    tilde_inv_sqrt = _hermitian_part(projector @ inv_sqrt_reg @ projector)
    if m_sqrt is not None and m_inv_sqrt is not None:
        right_scale = m_inv_sqrt @ tilde_inv_sqrt @ m_sqrt
        left_scale = m_inv_sqrt @ tilde_inv_sqrt @ m_inv_sqrt
    else:
        right_scale = tilde_inv_sqrt
        left_scale = tilde_inv_sqrt
    x_scaled = _apply_node_blocks(right_scale, x_masked)
    weak_out = _weak_laplacian_core(
        x_scaled,
        senders,
        receivers,
        weights,
        edge_valid,
        transport,
        active_mask,
        context,
        out_dtype,
    )
    return _apply_active_mask(_apply_node_blocks(left_scale, weak_out), active_mask)


def _apply_general_random_walk_core(
    x_masked: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    fiber_metrics: Array | None,
    regularized: Array,
    projector: Array,
    m_sqrt: Array | None,
    m_inv_sqrt: Array | None,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    *,
    adjoint: bool,
) -> Array:
    if adjoint:
        lifted = _apply_node_blocks(m_sqrt, x_masked) if m_sqrt is not None else x_masked
        proj = _apply_node_blocks(projector, lifted)
        solved = _solve_checked_local_blocks(
            regularized,
            proj,
            positive_definite=True,
            relative_pivot_tolerance=0.0,
            message="Regularized degree block solve failed in random-walk sheaf Laplacian adjoint.",
        ).astype(out_dtype)
        active_s = _apply_node_blocks(projector, solved)
        scaled = (
            _apply_node_blocks(m_inv_sqrt, active_s)
            if m_inv_sqrt is not None
            else active_s
        )
        weak_out = _weak_laplacian_core(
            scaled,
            senders,
            receivers,
            weights,
            edge_valid,
            transport,
            active_mask,
            context,
            out_dtype,
        )
        if fiber_metrics is None:
            return weak_out
        g_eff = _effective_fiber_metrics(fiber_metrics, active_mask, out_dtype)
        solved_g = _solve_checked_local_blocks(
            g_eff,
            weak_out,
            positive_definite=True,
            relative_pivot_tolerance=0.0,
            message="Local fiber_metrics block solve failed in random-walk sheaf Laplacian adjoint.",
        ).astype(out_dtype)
        return _apply_active_mask(solved_g, active_mask)

    weak_out = _weak_laplacian_core(
        x_masked,
        senders,
        receivers,
        weights,
        edge_valid,
        transport,
        active_mask,
        context,
        out_dtype,
    )
    lifted = (
        _apply_node_blocks(m_inv_sqrt, weak_out) if m_inv_sqrt is not None else weak_out
    )
    proj = _apply_node_blocks(projector, lifted)
    solved = _solve_checked_local_blocks(
        regularized,
        proj,
        positive_definite=True,
        relative_pivot_tolerance=0.0,
        message="Regularized degree block solve failed in random-walk sheaf Laplacian.",
    ).astype(out_dtype)
    active_s = _apply_node_blocks(projector, solved)
    out = _apply_node_blocks(m_inv_sqrt, active_s) if m_inv_sqrt is not None else active_s
    return _apply_active_mask(out, active_mask)


def _apply_general_laplacian_core(
    values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    fiber_metrics: Array | None,
    normalization: SheafNormalization,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    *,
    adjoint: bool = False,
) -> Array:
    """General path supporting non-unitary restrictions and SPD ``fiber_metrics``."""
    num_nodes, fiber_dim = values.shape[0], values.shape[1]
    edge_count = senders.shape[0]
    if edge_count == 0:
        return jnp.zeros(values.shape, dtype=out_dtype)

    x_masked = _apply_active_mask(values.astype(out_dtype), active_mask)
    if normalization == "none":
        return _apply_general_unnormalized_core(
            x_masked,
            senders,
            receivers,
            weights,
            edge_valid,
            transport,
            active_mask,
            fiber_metrics,
            context,
            out_dtype,
        )

    _, metric_degree, m_sqrt, m_inv_sqrt = _prepare_metric_and_degree_blocks(
        senders,
        receivers,
        weights,
        edge_valid,
        num_nodes,
        fiber_dim,
        transport,
        active_mask,
        fiber_metrics,
        degree_tolerance,
        out_dtype,
        context,
    )
    regularized, projector = _regularized_spectral_degree(metric_degree, degree_tolerance)

    match normalization:
        case "symmetric":
            return _apply_general_symmetric_core(
                x_masked,
                senders,
                receivers,
                weights,
                edge_valid,
                transport,
                active_mask,
                regularized,
                projector,
                m_sqrt,
                m_inv_sqrt,
                degree_tolerance,
                context,
                out_dtype,
            )
        case "random_walk":
            return _apply_general_random_walk_core(
                x_masked,
                senders,
                receivers,
                weights,
                edge_valid,
                transport,
                active_mask,
                fiber_metrics,
                regularized,
                projector,
                m_sqrt,
                m_inv_sqrt,
                context,
                out_dtype,
                adjoint=adjoint,
            )
        case _:
            assert_never(normalization)


def _apply_sheaf_laplacian_core(
    values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    fiber_metrics: Array | None,
    normalization: SheafNormalization,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    *,
    adjoint: bool = False,
) -> Array:
    if (
        transport.is_unitary
        and not isinstance(transport, GeneralRestrictionTransport)
        and fiber_metrics is None
    ):
        return _apply_unitary_normalized_core(
            values,
            senders,
            receivers,
            weights,
            edge_valid,
            transport,
            active_mask,
            normalization,
            degree_tolerance,
            context,
            out_dtype,
            adjoint=adjoint,
        )
    return _apply_general_laplacian_core(
        values,
        senders,
        receivers,
        weights,
        edge_valid,
        transport,
        active_mask,
        fiber_metrics,
        normalization,
        degree_tolerance,
        context,
        out_dtype,
        adjoint=adjoint,
    )


def _assemble_sheaf_diagonal_core(
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    num_nodes: int,
    fiber_dim: int,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    fiber_metrics: Array | None,
    normalization: SheafNormalization,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    /,
) -> Array:
    """Assemble exact flattened diagonal entries ``(N * d,)`` without densification."""
    edge_count = senders.shape[0]
    if edge_count == 0:
        return jnp.zeros((num_nodes * fiber_dim,), dtype=out_dtype)

    if (
        transport.is_unitary
        and not isinstance(transport, GeneralRestrictionTransport)
        and fiber_metrics is None
    ):
        real_dt = _real_dtype_of(out_dtype)
        rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
        deg = (route_reduce(rel_vu, weights) + route_reduce(rel_uv, weights)).astype(
            real_dt
        )
        tol = jnp.asarray(degree_tolerance, dtype=real_dt)
        one = jnp.asarray(1.0, dtype=real_dt)
        zero = jnp.asarray(0.0, dtype=real_dt)
        match normalization:
            case "none":
                node_diag = jnp.broadcast_to(deg[:, None], (num_nodes, fiber_dim))
            case "symmetric" | "random_walk":
                active_val = jnp.where(deg > tol, one, zero)
                node_diag = jnp.broadcast_to(active_val[:, None], (num_nodes, fiber_dim))
            case _:
                assert_never(normalization)
        return _apply_active_mask(node_diag.astype(out_dtype), active_mask).reshape((-1,))

    d_weak, metric_degree, m_sqrt, m_inv_sqrt = _prepare_metric_and_degree_blocks(
        senders,
        receivers,
        weights,
        edge_valid,
        num_nodes,
        fiber_dim,
        transport,
        active_mask,
        fiber_metrics,
        degree_tolerance,
        out_dtype,
        context,
    )
    match normalization:
        case "none":
            if fiber_metrics is None:
                diag_blocks = d_weak
            else:
                g_eff = _effective_fiber_metrics(fiber_metrics, active_mask, out_dtype)
                diag_blocks = _solve_checked_local_blocks(
                    g_eff,
                    d_weak,
                    positive_definite=True,
                    relative_pivot_tolerance=0.0,
                    message="Local fiber_metrics block solve failed during diagonal assembly.",
                ).astype(out_dtype)
        case "symmetric":
            regularized, projector = _regularized_spectral_degree(
                metric_degree, degree_tolerance
            )
            inv_sqrt_res = hermitian_inverse_sqrt(regularized, tolerance=degree_tolerance)
            inv_sqrt_reg = _require_hermitian_valid(
                inv_sqrt_res.value,
                inv_sqrt_res.valid,
                "Regularized degree inverse square root failed during diagonal assembly.",
            ).astype(out_dtype)
            tilde_inv_sqrt = _hermitian_part(projector @ inv_sqrt_reg @ projector)
            if m_sqrt is not None and m_inv_sqrt is not None:
                right_scale = m_inv_sqrt @ tilde_inv_sqrt @ m_sqrt
                left_scale = m_inv_sqrt @ tilde_inv_sqrt @ m_inv_sqrt
            else:
                right_scale = tilde_inv_sqrt
                left_scale = tilde_inv_sqrt
            diag_blocks = left_scale @ d_weak @ right_scale
        case "random_walk":
            regularized, projector = _regularized_spectral_degree(
                metric_degree, degree_tolerance
            )
            lifted = m_inv_sqrt @ d_weak if m_inv_sqrt is not None else d_weak
            solved = _solve_checked_local_blocks(
                regularized,
                projector @ lifted,
                positive_definite=True,
                relative_pivot_tolerance=0.0,
                message="Regularized degree block solve failed during diagonal assembly.",
            ).astype(out_dtype)
            active_s = projector @ solved
            diag_blocks = m_inv_sqrt @ active_s if m_inv_sqrt is not None else active_s
        case _:
            assert_never(normalization)

    diag = jnp.diagonal(diag_blocks, axis1=-2, axis2=-1).astype(out_dtype)
    return _apply_active_mask(diag, active_mask).reshape((-1,))


def _coboundary_core(
    values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    /,
) -> Array:
    """Compute ``sqrt(w_e) * (F_{u <= e} x_u - F_{v <= e} x_v)`` on ``(N, d, *channels)``."""
    num_nodes, fiber_dim = values.shape[0], values.shape[1]
    edge_count = senders.shape[0]
    edge_fiber = (
        transport.target_fiber_dim
        if transport.target_fiber_dim is not None
        else fiber_dim
    )
    payload_shape = values.shape[2:]
    if edge_count == 0:
        return jnp.zeros((0, edge_fiber, *payload_shape), dtype=out_dtype)

    x_masked = _apply_active_mask(values.astype(out_dtype), active_mask)
    rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
    x_u = gather_routes(rel_uv, x_masked)
    x_v = gather_routes(rel_vu, x_masked)

    r_u = transport.apply_source_restriction(x_u, context=context).astype(out_dtype)
    r_v = transport.apply_target_restriction(x_v, context=context).astype(out_dtype)
    diff = r_u - r_v

    real_dt = _real_dtype_of(out_dtype)
    zero = jnp.asarray(0.0, dtype=real_dt)
    w_r = weights.astype(real_dt)
    safe_w = jnp.where(w_r > zero, w_r, jnp.asarray(1.0, dtype=real_dt))
    sqrt_w = jnp.where(w_r > zero, jnp.sqrt(safe_w), zero)
    sqrt_w_exp = sqrt_w.reshape((edge_count,) + (1,) * (diff.ndim - 1))
    out = _scale_by_real(sqrt_w_exp, diff)
    if edge_valid is not None:
        valid_exp = edge_valid.reshape((edge_count,) + (1,) * (out.ndim - 1))
        out = jnp.where(valid_exp, out, jnp.zeros((), dtype=out.dtype))
    return out


def _dirichlet_energy_core(
    values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    context: EdgeTransportContext | None,
    out_dtype: np.dtype,
    /,
) -> Array:
    """Compute real scalar ``sum_e w_e ||F_{u <= e} x_u - F_{v <= e} x_v||_2^2``."""
    num_nodes = values.shape[0]
    edge_count = senders.shape[0]
    real_dt = _real_dtype_of(out_dtype)
    if edge_count == 0:
        return jnp.asarray(0.0, dtype=real_dt)

    x_masked = _apply_active_mask(values.astype(out_dtype), active_mask)
    rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
    x_u = gather_routes(rel_uv, x_masked)
    x_v = gather_routes(rel_vu, x_masked)

    r_u = transport.apply_source_restriction(x_u, context=context).astype(out_dtype)
    r_v = transport.apply_target_restriction(x_v, context=context).astype(out_dtype)
    diff = r_u - r_v
    sq_norm = jnp.sum(
        jnp.real(jnp.conj(diff) * diff),
        axis=tuple(range(1, diff.ndim)),
    ).astype(real_dt)
    if edge_valid is not None:
        sq_norm = jnp.where(edge_valid, sq_norm, jnp.asarray(0.0, dtype=real_dt))
    return jnp.sum(weights.astype(real_dt) * sq_norm).astype(real_dt)


def _apply_batched_section(
    values: Array,
    batch_shape: tuple[int, ...],
    kernel: Callable[[Array], Array],
    /,
) -> Array:
    if not batch_shape:
        return kernel(values)
    flat_batch = math.prod(batch_shape)
    event_shape = values.shape[len(batch_shape) :]
    reshaped = values.reshape((flat_batch, *event_shape))
    mapped = jax.vmap(kernel)(reshaped)
    return mapped.reshape((*batch_shape, *mapped.shape[1:]))


def _modal_laplacian_core(
    modal_values: Array,
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    node_mask: Array | None,
    transport: AbstractEdgeTransport,
    fiber_dim: int,
    normalization: SheafNormalization,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    /,
) -> Array:
    """Apply frequency-space unitary sheaf Laplacian directly to ``rfft`` modal payloads."""
    num_nodes = modal_values.shape[0]
    edge_count = senders.shape[0]
    active_mask = None if node_mask is None else node_mask[:, None]
    out_dtype = _infer_action_dtype(modal_values.dtype, weights.dtype, transport, None)
    if not isinstance(transport, IdentityEdgeTransport) and not jnp.issubdtype(
        out_dtype, jnp.complexfloating
    ):
        out_dtype = _complex_dtype_of(_real_dtype_of(out_dtype))

    modal_masked = _apply_active_mask(modal_values.astype(out_dtype), active_mask)
    if edge_count == 0:
        return jnp.zeros_like(modal_masked)

    real_dt = _real_dtype_of(out_dtype)
    rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
    deg = (route_reduce(rel_vu, weights) + route_reduce(rel_uv, weights)).astype(real_dt)
    tol = jnp.asarray(degree_tolerance, dtype=real_dt)
    one = jnp.asarray(1.0, dtype=real_dt)
    zero = jnp.asarray(0.0, dtype=real_dt)
    active_deg = deg > tol
    safe_deg = jnp.where(active_deg, deg, one)
    trailing = (1,) * (modal_masked.ndim - 1)

    if normalization == "symmetric":
        inv_sqrt = jnp.where(active_deg, jax.lax.rsqrt(safe_deg), zero).reshape(
            (num_nodes, *trailing)
        )
        modal_in = _scale_by_real(inv_sqrt, modal_masked)
    else:
        inv_sqrt = None
        modal_in = modal_masked

    m_u = gather_routes(rel_uv, modal_in)
    m_v = gather_routes(rel_vu, modal_in)
    p_mv = transport.apply_modal(m_v, context=context, fiber_dim=fiber_dim).astype(
        out_dtype
    )
    ph_mu = transport.apply_modal_adjoint(
        m_u, context=context, fiber_dim=fiber_dim
    ).astype(out_dtype)
    w_exp = weights.reshape((edge_count,) + (1,) * (m_u.ndim - 1))
    contrib_u = _scale_by_real(w_exp, m_u - p_mv)
    contrib_v = _scale_by_real(w_exp, m_v - ph_mu)
    out = route_reduce(rel_vu, contrib_u) + route_reduce(rel_uv, contrib_v)

    match normalization:
        case "none":
            pass
        case "symmetric":
            if inv_sqrt is not None:
                out = _scale_by_real(inv_sqrt, out)
        case "random_walk":
            inv_deg = jnp.where(active_deg, one / safe_deg, zero).reshape(
                (num_nodes, *trailing)
            )
            out = _scale_by_real(inv_deg, out)
        case _:
            assert_never(normalization)

    return _apply_active_mask(out.astype(out_dtype), active_mask)


def sheaf_coboundary_apply(
    graph: GraphIR,
    values: ArrayLike,
    transport: AbstractEdgeTransport,
    /,
    *,
    edge_weights: ArrayLike | None = None,
    edge_weight_key: str | None = None,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    fiber_mask: ArrayLike | None = None,
    transport_context: EdgeTransportContext | None = None,
    batch_ndim: int = 0,
) -> Array:
    """Compute the weighted sheaf coboundary ``sqrt(w_e) (F_{u <= e} x_u - F_{v <= e} x_v)``."""
    vals = _inexact_array(values, "values")
    num_nodes, senders, receivers, weights, edge_valid, node_mask = (
        _canonical_sheaf_edges(graph, edge_weights, edge_weight_key, edge_semantics)
    )
    _validate_transport_for_graph(transport, senders.shape[0])
    mask_arr = _validate_fiber_mask(fiber_mask, num_nodes, None)
    expected_fiber = _infer_expected_fiber_dim(transport, mask_arr, None)
    batch_shape, _, _ = _resolve_section_layout(
        vals, num_nodes, expected_fiber, "values", batch_ndim=batch_ndim
    )
    active_mask = _combine_active_mask(node_mask, mask_arr)
    out_dtype = _infer_action_dtype(vals.dtype, weights.dtype, transport, None)
    return _apply_batched_section(
        vals,
        batch_shape,
        lambda section: _coboundary_core(
            section,
            senders,
            receivers,
            weights,
            edge_valid,
            transport,
            active_mask,
            transport_context,
            out_dtype,
        ),
    )


def sheaf_dirichlet_energy(
    graph: GraphIR,
    values: ArrayLike,
    transport: AbstractEdgeTransport,
    /,
    *,
    edge_weights: ArrayLike | None = None,
    edge_weight_key: str | None = None,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    fiber_mask: ArrayLike | None = None,
    transport_context: EdgeTransportContext | None = None,
    batch_ndim: int = 0,
) -> Array:
    """Compute the sheaf Dirichlet energy ``sum_e w_e ||F_{u <= e} x_u - F_{v <= e} x_v||_2^2``."""
    vals = _inexact_array(values, "values")
    num_nodes, senders, receivers, weights, edge_valid, node_mask = (
        _canonical_sheaf_edges(graph, edge_weights, edge_weight_key, edge_semantics)
    )
    _validate_transport_for_graph(transport, senders.shape[0])
    mask_arr = _validate_fiber_mask(fiber_mask, num_nodes, None)
    expected_fiber = _infer_expected_fiber_dim(transport, mask_arr, None)
    batch_shape, _, _ = _resolve_section_layout(
        vals, num_nodes, expected_fiber, "values", batch_ndim=batch_ndim
    )
    active_mask = _combine_active_mask(node_mask, mask_arr)
    out_dtype = _infer_action_dtype(vals.dtype, weights.dtype, transport, None)
    return _apply_batched_section(
        vals,
        batch_shape,
        lambda section: _dirichlet_energy_core(
            section,
            senders,
            receivers,
            weights,
            edge_valid,
            transport,
            active_mask,
            transport_context,
            out_dtype,
        ),
    )


def sheaf_laplacian_apply(
    graph: GraphIR,
    values: ArrayLike,
    transport: AbstractEdgeTransport,
    /,
    *,
    edge_weights: ArrayLike | None = None,
    edge_weight_key: str | None = None,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    normalization: SheafNormalization = "none",
    fiber_metrics: ArrayLike | None = None,
    fiber_mask: ArrayLike | None = None,
    transport_context: EdgeTransportContext | None = None,
    degree_tolerance: float = 1e-10,
    batch_ndim: int = 0,
) -> Array:
    """Apply the matrix-free sheaf or connection Laplacian ``Delta_F x``."""
    normalization_ = parse(normalization, SheafNormalization, "normalization")
    tol = _require_positive_float(degree_tolerance, "degree_tolerance")
    vals = _inexact_array(values, "values")
    num_nodes, senders, receivers, weights, edge_valid, node_mask = (
        _canonical_sheaf_edges(graph, edge_weights, edge_weight_key, edge_semantics)
    )
    _validate_transport_for_graph(transport, senders.shape[0])
    mask_arr = _validate_fiber_mask(fiber_mask, num_nodes, None)
    metrics_arr = _validate_fiber_metrics(fiber_metrics, num_nodes, None)
    expected_fiber = _infer_expected_fiber_dim(transport, mask_arr, metrics_arr)
    batch_shape, _, _ = _resolve_section_layout(
        vals, num_nodes, expected_fiber, "values", batch_ndim=batch_ndim
    )
    active_mask = _combine_active_mask(node_mask, mask_arr)
    out_dtype = _infer_action_dtype(vals.dtype, weights.dtype, transport, metrics_arr)
    return _apply_batched_section(
        vals,
        batch_shape,
        lambda section: _apply_sheaf_laplacian_core(
            section,
            senders,
            receivers,
            weights,
            edge_valid,
            transport,
            active_mask,
            metrics_arr,
            normalization_,
            tol,
            transport_context,
            out_dtype,
        ),
    )


def sheaf_laplacian_apply_modal(
    graph: GraphIR,
    modal_values: ArrayLike,
    transport: AbstractEdgeTransport,
    /,
    *,
    fiber_dim: int,
    edge_weights: ArrayLike | None = None,
    edge_weight_key: str | None = None,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    normalization: SheafNormalization = "none",
    transport_context: EdgeTransportContext | None = None,
    degree_tolerance: float = 1e-10,
    batch_ndim: int = 0,
) -> Array:
    """Apply a unitary sheaf Laplacian directly in ``rfft`` modal coordinates without FFTs."""
    if not isinstance(transport, AbstractEdgeTransport):
        raise TypeError("transport must be an AbstractEdgeTransport.")
    if not transport.supports_modal_fast_path:
        raise ValueError(
            f"{type(transport).__name__} does not support the modal fast path."
        )
    if not transport.is_unitary:
        raise ValueError("Modal sheaf Laplacian fast path requires a unitary transport.")
    resolved_fiber = positive_integer(fiber_dim, "fiber_dim")
    if (
        transport.source_fiber_dim is not None
        and transport.source_fiber_dim != resolved_fiber
    ):
        raise ValueError(
            f"fiber_dim ({resolved_fiber}) does not match transport.source_fiber_dim "
            f"({transport.source_fiber_dim})."
        )
    normalization_ = parse(normalization, SheafNormalization, "normalization")
    tol = _require_positive_float(degree_tolerance, "degree_tolerance")
    modal = _inexact_array(modal_values, "modal_values")
    num_nodes, senders, receivers, weights, edge_valid, node_mask = (
        _canonical_sheaf_edges(graph, edge_weights, edge_weight_key, edge_semantics)
    )
    _validate_transport_for_graph(transport, senders.shape[0])
    num_modes = resolved_fiber // 2 + 1
    batch_shape, _, _ = _resolve_section_layout(
        modal, num_nodes, num_modes, "modal_values", batch_ndim=batch_ndim
    )
    return _apply_batched_section(
        modal,
        batch_shape,
        lambda section: _modal_laplacian_core(
            section,
            senders,
            receivers,
            weights,
            edge_valid,
            node_mask,
            transport,
            resolved_fiber,
            normalization_,
            tol,
            transport_context,
        ),
    )


@final
class SheafLaplacianEvidence(StrictModule, NonTrainableState):
    """Diagnostic evidence summarizing a sheaf or connection Laplacian operator."""

    __strict_contract__ = True

    sample_count: int = eqx.field(static=True)
    edge_count: int = eqx.field(static=True)
    fiber_dim: int = eqx.field(static=True)
    normalization: SheafNormalization = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    has_fiber_metrics: bool = eqx.field(static=True)
    has_fiber_mask: bool = eqx.field(static=True)
    min_degree: Float[Scalar] = fixed_field()
    max_degree: Float[Scalar] = fixed_field()
    orthogonality_defect: Float[Scalar] = fixed_field()
    bandwidth: float | None = eqx.field(static=True, default=None)
    belkin_niyogi_scale: Float[Scalar] | None = fixed_field(default=None)


@final
class SheafHolonomyEvidence(StrictModule, NonTrainableState):
    """Cycle holonomy diagnostics for a discrete connection on a graph."""

    __strict_contract__ = True

    holonomies: Array = fixed_field()
    frobenius_deviations: Array = fixed_field()
    normalized_traces: Array = fixed_field()
    max_deviation: Float[Scalar] = fixed_field()
    flat: Bool[Scalar] = fixed_field()
    tolerance: float = eqx.field(static=True)


def _build_operator_metric_pairing(
    fiber_metrics: Array,
    active_mask: Array | None,
    num_nodes: int,
    fiber_dim: int,
    dtype: np.dtype,
    operator_id: str,
    /,
) -> OperatorPairing:
    effective = _effective_fiber_metrics(fiber_metrics, active_mask, dtype)
    base_space = ArraySpace(
        (num_nodes, fiber_dim),
        dtype=dtype,
        space_id=canonical_fingerprint(
            {
                "kind": "sheaf-laplacian-metric-base",
                "operator": operator_id,
                "shape": [num_nodes, fiber_dim],
                "dtype": dtype.str,
            }
        ),
    )
    metric_operator = LocalBlockDiagonalLinearOperator(
        effective,
        source=base_space,
        target=base_space,
        properties=OperatorProperties(
            diagonal=fiber_dim == 1,
            self_adjoint=True,
            positive_definite=True,
            block_diagonal=True,
            evidence={
                **({"diagonal": "construction"} if fiber_dim == 1 else {}),
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "block_diagonal": "construction",
            },
        ),
        operator_id=f"{operator_id}:metric",
    )
    prepared_inverse = prepare(
        LinearSystem(metric_operator),
        LinearSolvePolicy(StructuredDirect()),
    )
    return OperatorPairing(
        metric_operator,
        prepared_inverse=prepared_inverse,
        pairing_id=f"{operator_id}:pairing",
    )


def _resolve_operator_dtype(
    explicit_dtype: DTypeLike | None,
    weights: Array,
    transport: AbstractEdgeTransport,
    fiber_metrics: Array | None,
    /,
) -> np.dtype:
    if explicit_dtype is not None:
        resolved = canonical_dtype(explicit_dtype)
        if not jnp.issubdtype(resolved, jnp.inexact):
            raise TypeError(f"dtype must be inexact; got {resolved!r}.")
        if transport._produces_complex_output() and not jnp.issubdtype(
            resolved, jnp.complexfloating
        ):
            raise TypeError(
                f"dtype {resolved!r} cannot represent complex output from "
                f"{type(transport).__name__}."
            )
        return resolved
    return _infer_action_dtype(weights.dtype, weights.dtype, transport, fiber_metrics)


def _extract_system_vertex_metric(
    system: CoefficientSystem,
    num_nodes: int,
    vertex_rank: int,
    dtype: np.dtype,
    /,
) -> Array | None:
    space = system.spaces[0]
    if _has_euclidean_pairing(space):
        return None
    if _has_diagonal_pairing(space):
        weights = jnp.real(_coordinate_pairing_weights(space)).reshape(
            (num_nodes, vertex_rank)
        )
        eye = jnp.eye(vertex_rank, dtype=dtype)[None, :, :]
        return weights.astype(dtype)[:, :, None] * eye
    if isinstance(space, ArraySpace) and isinstance(space.pairing, OperatorPairing):
        op = space.pairing.operator
        if (
            isinstance(op, LocalBlockDiagonalLinearOperator)
            and op.num_blocks == num_nodes
            and op.input_block_size == vertex_rank
            and op.output_block_size == vertex_rank
        ):
            if _has_euclidean_pairing(op.source):
                return op.blocks.astype(dtype)
            if _has_diagonal_pairing(op.source):
                w = jnp.real(_coordinate_pairing_weights(op.source)).reshape(
                    (num_nodes, vertex_rank)
                )
                return w.astype(op.blocks.dtype)[:, :, None] * op.blocks.astype(dtype)
    raise ValueError(
        "SheafLaplacianOperator.from_coefficient_system requires Euclidean, diagonal, "
        "or block-diagonal OperatorPairing on degree-0 space."
    )


def _collect_system_canonical_edges(
    incidence: Any,
    edge_count: int,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Validate 1-cell vertex incidences, reject parallel edges, and sort canonically."""
    src = incidence.relation.source_indices.astype(jnp.int32).reshape((-1,))
    tgt = incidence.relation.target_indices.astype(jnp.int32).reshape((-1,))
    valid = incidence.relation.valid.astype(jnp.bool_).reshape((-1,))
    signs = _real_float_array(incidence.signs, "incidence.signs").reshape((-1,))

    if src.shape[0] < 2 * edge_count:
        raise ValueError(
            f"1-complex requires 2 incident vertex routes per edge ({2 * edge_count}); "
            f"got {src.shape[0]}."
        )

    order = jnp.lexsort((src, tgt, ~valid))
    total_valid = jnp.sum(valid, dtype=jnp.int32)
    active_pairs = order[: 2 * edge_count].reshape((edge_count, 2))
    r_u_raw = active_pairs[:, 0]
    r_v_raw = active_pairs[:, 1]
    expected_edges = jnp.arange(edge_count, dtype=jnp.int32)
    bad_degree = (
        (total_valid != jnp.asarray(2 * edge_count, dtype=jnp.int32))
        | jnp.any(tgt[r_u_raw] != expected_edges)
        | jnp.any(tgt[r_v_raw] != expected_edges)
    )
    r_u_raw = _check_condition(
        r_u_raw,
        bad_degree,
        "Each edge must have exactly 2 incident vertex routes.",
    )

    u_raw = src[r_u_raw]
    v_raw = src[r_v_raw]
    u_raw = _check_condition(
        u_raw,
        jnp.any(u_raw == v_raw),
        "Self-loops are not supported in SheafLaplacianOperator.from_coefficient_system.",
    )

    s0 = signs[r_u_raw]
    s1 = signs[r_v_raw]
    one = jnp.asarray(1.0, dtype=signs.dtype)
    tol = jnp.asarray(1e-12, dtype=signs.dtype)
    bad_signs = jnp.any((jnp.abs(jnp.abs(s0) - one) > tol) | (jnp.abs(s0 + s1) > tol))
    u_raw = _check_condition(
        u_raw,
        bad_signs,
        "Each edge must have opposite unit incidence signs.",
    )

    edge_perm = jnp.lexsort((v_raw, u_raw))
    u_arr = u_raw[edge_perm]
    v_arr = v_raw[edge_perm]
    r_u_idx = r_u_raw[edge_perm]
    r_v_idx = r_v_raw[edge_perm]
    if edge_count > 1:
        has_parallel = jnp.any((u_arr[1:] == u_arr[:-1]) & (v_arr[1:] == v_arr[:-1]))
        u_arr = _check_condition(
            u_arr,
            has_parallel,
            "Parallel edges between the same vertex pair are not supported in "
            "SheafLaplacianOperator.from_coefficient_system.",
        )
    return u_arr, v_arr, r_u_idx, r_v_idx, edge_perm


def _extract_system_edge_weights_and_maps(
    edge_space: Any,
    edge_count: int,
    edge_rank: int,
    edge_perm: Array,
    f_u: Array,
    f_v: Array,
    real_dt: np.dtype,
    /,
) -> tuple[Array, Array, Array]:
    if _has_euclidean_pairing(edge_space):
        return f_u, f_v, jnp.ones((edge_count,), dtype=real_dt)
    if not _has_diagonal_pairing(edge_space):
        raise ValueError(
            "SheafLaplacianOperator.from_coefficient_system requires Euclidean or "
            "diagonal pairing on degree-1 edge space."
        )
    w_full = jnp.real(_coordinate_pairing_weights(edge_space)).reshape(
        (edge_count, edge_rank)
    )[edge_perm]
    if edge_rank == 1 or (
        not isinstance(w_full, jcore.Tracer)
        and bool(jnp.allclose(w_full, w_full[:, :1], atol=1e-14, rtol=1e-12))
    ):
        return f_u, f_v, w_full[:, 0].astype(real_dt)
    sqrt_w = jnp.sqrt(w_full).astype(real_dt)[:, :, None]
    return (
        _scale_by_real(sqrt_w, f_u),
        _scale_by_real(sqrt_w, f_v),
        jnp.ones((edge_count,), dtype=real_dt),
    )


def _extract_system_edge_data(
    system: CoefficientSystem,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Extract sorted canonical ``(u, v, F_u, F_v, edge_weights)`` from a 1-complex system."""
    incidence = system.topology.incidences[0]
    diff = system.differentials[0]
    edge_count = system.topology.entity_sets[1].count
    edge_rank = system.fiber_ranks[1]
    vertex_rank = system.fiber_ranks[0]
    u_arr, v_arr, r_u_idx, r_v_idx, edge_perm = _collect_system_canonical_edges(
        incidence, edge_count
    )
    real_dt = _real_dtype_of(dtype)
    signs_arr = _real_float_array(incidence.signs, "incidence.signs").reshape((-1,))
    coeffs_flat = diff.coefficients.reshape((-1, edge_rank, vertex_rank)).astype(dtype)
    raw_blocks = _scale_by_real(signs_arr.astype(real_dt)[:, None, None], coeffs_flat)
    f_u, f_v, edge_weights = _extract_system_edge_weights_and_maps(
        system.spaces[1],
        edge_count,
        edge_rank,
        edge_perm,
        raw_blocks[r_u_idx],
        raw_blocks[r_v_idx],
        real_dt,
    )
    return u_arr, v_arr, f_u, f_v, edge_weights


def _array_identity_record(value: Array | None, /) -> Any:
    if value is None:
        return None
    if isinstance(value, jcore.Tracer):
        return {
            "traced": True,
            "shape": list(value.shape),
            "dtype": value.dtype.str,
        }
    return array_tree_fingerprint(value)


def _build_sheaf_operator_id(
    *,
    operator_id: str | None,
    num_nodes: int,
    senders: Array,
    receivers: Array,
    edge_weights: Array,
    edge_valid: Array | None,
    node_mask: Array | None,
    fiber_mask: Array | None,
    fiber_metrics: Array | None,
    fiber_dim: int,
    normalization: SheafNormalization,
    edge_semantics: GraphEdgeSemantics,
    degree_tolerance: float,
    dtype: np.dtype,
    transport: AbstractEdgeTransport,
) -> str:
    if operator_id is not None:
        if not isinstance(operator_id, str) or not operator_id:
            raise ValueError("operator_id must be a nonempty string or None.")
        return operator_id
    return canonical_fingerprint(
        {
            "kind": "sheaf-laplacian",
            "num_nodes": num_nodes,
            "edge_count": senders.shape[0],
            "fiber_dim": fiber_dim,
            "normalization": normalization,
            "edge_semantics": edge_semantics,
            "degree_tolerance": degree_tolerance,
            "dtype": dtype.str,
            "transport": type(transport).__qualname__,
            "has_fiber_metrics": fiber_metrics is not None,
            "has_fiber_mask": fiber_mask is not None,
            "has_node_mask": node_mask is not None,
            "senders": _array_identity_record(senders),
            "receivers": _array_identity_record(receivers),
            "edge_weights": _array_identity_record(edge_weights),
            "edge_valid": _array_identity_record(edge_valid),
            "node_mask": _array_identity_record(node_mask),
            "fiber_mask": _array_identity_record(fiber_mask),
            "fiber_metrics": _array_identity_record(fiber_metrics),
        }
    )


def _sheaf_operator_properties(
    normalization: SheafNormalization,
    /,
) -> OperatorProperties:
    match normalization:
        case "none" | "symmetric":
            return OperatorProperties(
                self_adjoint=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_semidefinite": "construction",
                },
            )
        case "random_walk":
            return OperatorProperties()
        case _:
            assert_never(normalization)


def _active_degree_bounds(
    senders: Array,
    receivers: Array,
    weights: Array,
    edge_valid: Array | None,
    num_nodes: int,
    fiber_dim: int,
    transport: AbstractEdgeTransport,
    active_mask: Array | None,
    source_dtype: np.dtype,
    degree_tolerance: float,
    context: EdgeTransportContext | None,
    /,
) -> tuple[Array, Array]:
    """Compute ``(min_degree, max_degree)`` over active ``(node, fiber)`` subspaces."""
    real_dt = _real_dtype_of(source_dtype)
    zero = jnp.asarray(0.0, dtype=real_dt)
    if senders.shape[0] == 0:
        return zero, zero

    pos_inf = jnp.asarray(jnp.inf, dtype=real_dt)
    neg_inf = jnp.asarray(-jnp.inf, dtype=real_dt)
    if transport.is_unitary and not isinstance(transport, GeneralRestrictionTransport):
        rel_uv, rel_vu = _edge_relations(senders, receivers, num_nodes, edge_valid)
        node_deg = (route_reduce(rel_vu, weights) + route_reduce(rel_uv, weights)).astype(
            real_dt
        )
        if active_mask is None:
            return jnp.min(node_deg), jnp.max(node_deg)
        active_2d = jnp.broadcast_to(active_mask, (num_nodes, fiber_dim))
        active_nodes = jnp.any(active_2d, axis=-1)
        any_active = jnp.any(active_nodes)
        min_deg = jnp.where(
            any_active,
            jnp.min(jnp.where(active_nodes, node_deg, pos_inf)),
            zero,
        )
        max_deg = jnp.where(
            any_active,
            jnp.max(jnp.where(active_nodes, node_deg, neg_inf)),
            zero,
        )
        return min_deg, max_deg

    d_weak = _assemble_weak_degree_blocks(
        senders,
        receivers,
        weights,
        edge_valid,
        num_nodes,
        fiber_dim,
        transport,
        active_mask,
        source_dtype,
        context,
    )
    if active_mask is None:
        spectrum = HermitianSpectrum(d_weak, tolerance=degree_tolerance)
        eigs = _require_hermitian_valid(
            spectrum.eigenvalues,
            spectrum.valid,
            "Degree block eigendecomposition failed while computing operator evidence.",
        ).astype(real_dt)
        return jnp.min(eigs), jnp.max(eigs)

    active_2d = jnp.broadcast_to(active_mask, (num_nodes, fiber_dim))
    frob_sq = jnp.sum(jnp.real(jnp.conj(d_weak) * d_weak), axis=(-2, -1)).astype(real_dt)
    # Shift inactive coordinate axes strictly below -||D_i||_F so active eigenvalues sit at the top.
    shift = jnp.asarray(1.0, dtype=real_dt) + jnp.sqrt(jnp.maximum(frob_sq, zero))
    eye = jnp.broadcast_to(
        jnp.eye(fiber_dim, dtype=source_dtype)[None, :, :],
        (num_nodes, fiber_dim, fiber_dim),
    )
    inactive_diag = _scale_by_real(
        (-shift)[:, None, None] * (~active_2d).astype(real_dt)[:, :, None],
        eye,
    )
    d_shifted = _hermitian_part(d_weak + inactive_diag)
    spectrum = HermitianSpectrum(d_shifted, tolerance=degree_tolerance)
    eigs = _require_hermitian_valid(
        spectrum.eigenvalues,
        spectrum.valid,
        "Degree block eigendecomposition failed while computing operator evidence.",
    ).astype(real_dt)
    inactive_count = jnp.sum(~active_2d, axis=-1, dtype=jnp.int32)
    eig_active = (
        jnp.arange(fiber_dim, dtype=jnp.int32)[None, :] >= inactive_count[:, None]
    )
    any_active = jnp.any(eig_active)
    min_deg = jnp.where(
        any_active,
        jnp.min(jnp.where(eig_active, eigs, pos_inf)),
        zero,
    )
    max_deg = jnp.where(
        any_active,
        jnp.max(jnp.where(eig_active, eigs, neg_inf)),
        zero,
    )
    return min_deg, max_deg


@final
class SheafLaplacianOperator(AbstractLinearOperator):
    """Matrix-free sheaf and connection Laplacian ``AbstractLinearOperator`` on ``GraphIR``."""

    graph: GraphIR
    transport: AbstractEdgeTransport
    edge_weights: Array = fixed_field()
    senders: Array = fixed_field()
    receivers: Array = fixed_field()
    edge_valid: Array | None = fixed_field()
    fiber_metrics: Array | None = fixed_field()
    fiber_mask: Array | None = fixed_field()
    transport_context: EdgeTransportContext | None
    normalization: SheafNormalization = eqx.field(static=True)
    edge_semantics: GraphEdgeSemantics = eqx.field(static=True)
    degree_tolerance: float = eqx.field(static=True)
    num_nodes: int = eqx.field(static=True)
    fiber_dim: int = eqx.field(static=True)
    source: ArraySpace  # ty: ignore[incompatible-mutable-override]
    target: ArraySpace  # ty: ignore[incompatible-mutable-override]
    properties: OperatorProperties
    capabilities: OperatorCapabilities
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    operator_id: str = eqx.field(static=True)

    def __init__(
        self,
        graph: GraphIR,
        transport: AbstractEdgeTransport,
        /,
        *,
        fiber_dim: int | None = None,
        edge_weights: ArrayLike | None = None,
        edge_weight_key: str | None = None,
        edge_semantics: GraphEdgeSemantics = "reciprocal",
        normalization: SheafNormalization = "none",
        fiber_metrics: ArrayLike | None = None,
        fiber_mask: ArrayLike | None = None,
        transport_context: EdgeTransportContext | None = None,
        degree_tolerance: float = 1e-10,
        dtype: DTypeLike | None = None,
        operator_id: str | None = None,
    ) -> None:
        if transport_context is not None and not isinstance(
            transport_context, EdgeTransportContext
        ):
            raise TypeError("transport_context must be an EdgeTransportContext or None.")
        normalization_ = parse(normalization, SheafNormalization, "normalization")
        semantics_ = parse(edge_semantics, GraphEdgeSemantics, "edge_semantics")
        tol = _require_positive_float(degree_tolerance, "degree_tolerance")

        num_nodes, senders, receivers, weights, edge_valid, node_mask = (
            _canonical_sheaf_edges(graph, edge_weights, edge_weight_key, semantics_)
        )
        _validate_transport_for_graph(transport, senders.shape[0])

        mask_arr = _validate_fiber_mask(fiber_mask, num_nodes, None)
        metrics_arr = _validate_fiber_metrics(fiber_metrics, num_nodes, None)
        resolved_fiber = _infer_expected_fiber_dim(
            transport, mask_arr, metrics_arr, fiber_dim
        )
        if resolved_fiber is None:
            raise ValueError(
                "fiber_dim must be specified when transport has no fixed source_fiber_dim."
            )
        active_mask = _combine_active_mask(node_mask, mask_arr)

        resolved_dtype = _resolve_operator_dtype(dtype, weights, transport, metrics_arr)
        real_dt = _real_dtype_of(resolved_dtype)
        weights_cast = weights.astype(real_dt)
        metrics_cast = None if metrics_arr is None else metrics_arr.astype(resolved_dtype)

        op_id = _build_sheaf_operator_id(
            operator_id=operator_id,
            num_nodes=num_nodes,
            senders=senders,
            receivers=receivers,
            edge_weights=weights_cast,
            edge_valid=edge_valid,
            node_mask=node_mask,
            fiber_mask=mask_arr,
            fiber_metrics=metrics_cast,
            fiber_dim=resolved_fiber,
            normalization=normalization_,
            edge_semantics=semantics_,
            degree_tolerance=tol,
            dtype=resolved_dtype,
            transport=transport,
        )
        pairing = (
            EuclideanPairing()
            if metrics_cast is None
            else _build_operator_metric_pairing(
                metrics_cast,
                active_mask,
                num_nodes,
                resolved_fiber,
                resolved_dtype,
                op_id,
            )
        )
        space = ArraySpace(
            (num_nodes, resolved_fiber),
            dtype=resolved_dtype,
            pairing=pairing,
            space_id=canonical_fingerprint(
                {
                    "kind": "sheaf-section-space",
                    "operator": op_id,
                    "shape": [num_nodes, resolved_fiber],
                    "dtype": resolved_dtype.str,
                    "pairing": pairing.pairing_id,
                }
            ),
        )

        self.graph = graph
        self.transport = transport
        self.edge_weights = weights_cast
        self.senders = senders
        self.receivers = receivers
        self.edge_valid = edge_valid
        self.fiber_metrics = metrics_cast
        self.fiber_mask = mask_arr
        self.transport_context = transport_context
        self.normalization = normalization_
        self.edge_semantics = semantics_
        self.degree_tolerance = tol
        self.num_nodes = num_nodes
        self.fiber_dim = resolved_fiber
        self.source = space
        self.target = space
        self.properties = _sheaf_operator_properties(normalization_)
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = op_id

    def _active_mask(self) -> Array | None:
        return _combine_active_mask(self.graph.node_mask, self.fiber_mask)

    def mv(self, vector: PyTree[Any], /) -> Array:
        x = self.source.validate(vector)
        return _apply_sheaf_laplacian_core(
            x,
            self.senders,
            self.receivers,
            self.edge_weights,
            self.edge_valid,
            self.transport,
            self._active_mask(),
            self.fiber_metrics,
            self.normalization,
            self.degree_tolerance,
            self.transport_context,
            self.target.dtype,
            adjoint=False,
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        x = self.target.validate(vector)
        if self.properties.certifies("self_adjoint"):
            return self.mv(x)
        return _apply_sheaf_laplacian_core(
            x,
            self.senders,
            self.receivers,
            self.edge_weights,
            self.edge_valid,
            self.transport,
            self._active_mask(),
            self.fiber_metrics,
            self.normalization,
            self.degree_tolerance,
            self.transport_context,
            self.source.dtype,
            adjoint=True,
        )

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        covector = self.target.validate(vector)
        conjugate = jnp.conj(covector)
        lifted = self.target.inverse_riesz(conjugate)
        adj = self.adjoint_mv(lifted)
        return jnp.conj(self.source.riesz(adj))

    def _materialize(self, /) -> Array:
        return _materialize_by_basis(self)

    def _assemble_diagonal(self, /) -> Array:
        return _assemble_sheaf_diagonal_core(
            self.senders,
            self.receivers,
            self.edge_weights,
            self.edge_valid,
            self.num_nodes,
            self.fiber_dim,
            self.transport,
            self._active_mask(),
            self.fiber_metrics,
            self.normalization,
            self.degree_tolerance,
            self.transport_context,
            self.target.dtype,
        )

    def apply_section(
        self,
        values: ArrayLike,
        /,
        *,
        batch_ndim: int = 0,
    ) -> Array:
        """Apply the operator to ``(*batch, N, d, *channels)`` with ``len(batch) == batch_ndim``."""
        vals = _inexact_array(values, "values")
        batch_shape, _, _ = _resolve_section_layout(
            vals, self.num_nodes, self.fiber_dim, "values", batch_ndim=batch_ndim
        )
        out_dtype = canonical_dtype(join_precision_dtype(self.target.dtype, vals.dtype))
        return _apply_batched_section(
            vals,
            batch_shape,
            lambda section: _apply_sheaf_laplacian_core(
                section,
                self.senders,
                self.receivers,
                self.edge_weights,
                self.edge_valid,
                self.transport,
                self._active_mask(),
                self.fiber_metrics,
                self.normalization,
                self.degree_tolerance,
                self.transport_context,
                out_dtype,
                adjoint=False,
            ),
        )

    def apply_modal_section(
        self,
        modal_values: ArrayLike,
        /,
        *,
        batch_ndim: int = 0,
    ) -> Array:
        """Apply the modal fast path to ``(*batch, N, d // 2 + 1, *channels)`` payloads."""
        if not self.transport.supports_modal_fast_path:
            raise ValueError(
                f"{type(self.transport).__name__} does not support the modal fast path."
            )
        if self.fiber_metrics is not None or self.fiber_mask is not None:
            raise ValueError(
                "apply_modal_section requires fiber_metrics=None and fiber_mask=None."
            )
        modal = _inexact_array(modal_values, "modal_values")
        num_modes = self.fiber_dim // 2 + 1
        batch_shape, _, _ = _resolve_section_layout(
            modal, self.num_nodes, num_modes, "modal_values", batch_ndim=batch_ndim
        )
        return _apply_batched_section(
            modal,
            batch_shape,
            lambda section: _modal_laplacian_core(
                section,
                self.senders,
                self.receivers,
                self.edge_weights,
                self.edge_valid,
                self.graph.node_mask,
                self.transport,
                self.fiber_dim,
                self.normalization,
                self.degree_tolerance,
                self.transport_context,
            ),
        )

    def energy(
        self,
        values: ArrayLike,
        /,
        *,
        batch_ndim: int = 0,
    ) -> Array:
        """Evaluate the sheaf Dirichlet energy on ``self``'s canonical graph and transport."""
        vals = _inexact_array(values, "values")
        batch_shape, _, _ = _resolve_section_layout(
            vals, self.num_nodes, self.fiber_dim, "values", batch_ndim=batch_ndim
        )
        out_dtype = canonical_dtype(join_precision_dtype(self.target.dtype, vals.dtype))
        return _apply_batched_section(
            vals,
            batch_shape,
            lambda section: _dirichlet_energy_core(
                section,
                self.senders,
                self.receivers,
                self.edge_weights,
                self.edge_valid,
                self.transport,
                self._active_mask(),
                self.transport_context,
                out_dtype,
            ),
        )

    def evidence(
        self,
        /,
        *,
        bandwidth: float | None = None,
        belkin_niyogi_scale: ArrayLike | None = None,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> SheafLaplacianEvidence:
        """Compute degree and orthogonality diagnostics for this operator."""
        bw = (
            None if bandwidth is None else _require_positive_float(bandwidth, "bandwidth")
        )
        real_dt = _real_dtype_of(self.source.dtype)
        bn_arr = (
            None
            if belkin_niyogi_scale is None
            else jnp.asarray(belkin_niyogi_scale, dtype=real_dt)
        )
        if bn_arr is not None and bn_arr.shape != ():
            raise ValueError(
                f"belkin_niyogi_scale must be a scalar; got shape {bn_arr.shape!r}."
            )

        edge_count = self.senders.shape[0]
        min_deg, max_deg = _active_degree_bounds(
            self.senders,
            self.receivers,
            self.edge_weights,
            self.edge_valid,
            self.num_nodes,
            self.fiber_dim,
            self.transport,
            self._active_mask(),
            self.source.dtype,
            self.degree_tolerance,
            self.transport_context,
        )
        if edge_count == 0 or isinstance(self.transport, IdentityEdgeTransport):
            defect = jnp.asarray(0.0, dtype=real_dt)
        else:
            defect = self.transport.orthogonality_evidence(
                num_edges=edge_count,
                fiber_dim=self.fiber_dim,
                context=self.transport_context,
                max_bytes=max_bytes,
            ).max_orthogonality_defect.astype(real_dt)

        return SheafLaplacianEvidence(
            sample_count=self.num_nodes,
            edge_count=edge_count,
            fiber_dim=self.fiber_dim,
            normalization=self.normalization,
            is_unitary=self.transport.is_unitary,
            has_fiber_metrics=self.fiber_metrics is not None,
            has_fiber_mask=self.fiber_mask is not None,
            min_degree=min_deg.astype(real_dt),
            max_degree=max_deg.astype(real_dt),
            orthogonality_defect=defect.astype(real_dt),
            bandwidth=bw,
            belkin_niyogi_scale=bn_arr,
        )

    def to_coefficient_system(
        self,
        /,
        *,
        key: str | None = None,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> CoefficientSystem:
        """Convert this operator to an equivalent degree-0 ``phydrax.exterior.CoefficientSystem``."""
        if self.graph.node_mask is not None or self.graph.graph_mask is not None:
            raise ValueError(
                "to_coefficient_system does not support padded node or graph masks."
            )
        if self.fiber_mask is not None:
            raise ValueError(
                "to_coefficient_system does not support heterogeneous fiber_mask."
            )
        if self.edge_valid is not None:
            if isinstance(self.edge_valid, jcore.Tracer) or not bool(
                jnp.all(self.edge_valid)
            ):
                raise ValueError(
                    "to_coefficient_system does not support masked inactive edges."
                )

        edge_count = self.senders.shape[0]
        if isinstance(self.transport, GeneralRestrictionTransport):
            src = self.transport.source_maps.astype(self.source.dtype)
            tgt = self.transport.target_maps.astype(self.source.dtype)
            edge_fiber = src.shape[1]
            transports_array = jnp.stack((src, tgt), axis=1).reshape(
                (2 * edge_count, edge_fiber, self.fiber_dim)
            )
        else:
            transports_array = self.transport.as_dense_blocks(
                num_edges=edge_count,
                fiber_dim=self.fiber_dim,
                dtype=self.source.dtype,
                context=self.transport_context,
                max_bytes=max_bytes,
            )

        return graph_to_coefficient_system(
            self.graph,
            transports_array,
            edge_weights=self.edge_weights,
            fiber_metrics=self.fiber_metrics,
            edge_semantics=self.edge_semantics,
            key=key,
        )

    @classmethod
    def from_coefficient_system(
        cls,
        system: CoefficientSystem,
        /,
        *,
        degree: int = 0,
        normalization: SheafNormalization = "none",
        degree_tolerance: float = 1e-10,
    ) -> SheafLaplacianOperator:
        """Reconstruct a ``SheafLaplacianOperator`` from a degree-0 1-complex ``CoefficientSystem``."""
        if not isinstance(system, CoefficientSystem):
            raise TypeError("system must be a CoefficientSystem.")
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise TypeError("degree must be an integer.")
        if degree != 0:
            raise ValueError(
                "SheafLaplacianOperator.from_coefficient_system requires degree=0."
            )
        if system.dimension > 1:
            raise ValueError(
                "SheafLaplacianOperator.from_coefficient_system requires a 0- or "
                f"1-dimensional CellComplexTopology; got dimension {system.dimension}."
            )
        normalization_ = parse(normalization, SheafNormalization, "normalization")
        num_nodes = system.topology.entity_sets[0].count
        vertex_rank = system.fiber_ranks[0]
        dtype = _coordinate_dtype(system.spaces[0])
        fiber_metrics = _extract_system_vertex_metric(
            system, num_nodes, vertex_rank, dtype
        )

        if system.dimension == 0 or system.topology.entity_sets[1].count == 0:
            graph = GraphIR(
                nodes=jnp.zeros((num_nodes, 0), dtype=_real_dtype_of(dtype)),
                n_node=jnp.asarray([num_nodes], dtype=jnp.int32),
                n_edge=jnp.asarray([0], dtype=jnp.int32),
                validate=True,
            )
            empty_transport = FixedMatrixEdgeTransport(
                jnp.zeros((0, vertex_rank, vertex_rank), dtype=dtype),
                is_unitary=True,
                verify_unitary=False,
            )
            return cls(
                graph,
                empty_transport,
                fiber_dim=vertex_rank,
                edge_semantics="undirected_once",
                normalization=normalization_,
                fiber_metrics=fiber_metrics,
                degree_tolerance=degree_tolerance,
                dtype=dtype,
            )

        u_arr, v_arr, f_u, f_v, edge_weights = _extract_system_edge_data(system, dtype)
        edge_count = u_arr.shape[0]
        graph = GraphIR(
            nodes=jnp.zeros((num_nodes, 0), dtype=_real_dtype_of(dtype)),
            senders=u_arr,
            receivers=v_arr,
            n_node=jnp.asarray([num_nodes], dtype=jnp.int32),
            n_edge=jnp.asarray([edge_count], dtype=jnp.int32),
            validate=True,
        )
        edge_rank = f_u.shape[1]
        is_traced = isinstance(f_u, jcore.Tracer) or isinstance(f_v, jcore.Tracer)
        eye = jnp.broadcast_to(
            jnp.eye(vertex_rank, dtype=dtype)[None, :, :],
            (edge_count, vertex_rank, vertex_rank),
        )
        if (
            not is_traced
            and edge_rank == vertex_rank
            and bool(jnp.allclose(f_u, eye, atol=1e-13, rtol=1e-12))
        ):
            gram = ein.contract("eoi,eoj->eij", jnp.conj(f_v), f_v)
            unitary_flag = bool(jnp.allclose(gram, eye, atol=1e-10, rtol=1e-10))
            transport: AbstractEdgeTransport = FixedMatrixEdgeTransport(
                f_v,
                is_unitary=unitary_flag,
                verify_unitary=False,
            )
        else:
            transport = GeneralRestrictionTransport(f_u, f_v)

        return cls(
            graph,
            transport,
            fiber_dim=vertex_rank,
            edge_weights=edge_weights,
            edge_semantics="undirected_once",
            normalization=normalization_,
            fiber_metrics=fiber_metrics,
            degree_tolerance=degree_tolerance,
            dtype=dtype,
        )


def _cholesky_whitening_factors(
    fiber_metrics: Array,
    /,
) -> tuple[Array, Array]:
    """Return ``(lower_L, upper_R)`` where ``L L^H = R^H R = G``."""
    fac = prepare_local_block_factorization(fiber_metrics, positive_definite=True)
    lower = _check_condition(
        fac.factors,
        jnp.any(fac.failed_blocks),
        "fiber_metrics must be finite, Hermitian, and positive definite for whitening.",
    )
    upper = jnp.conj(jnp.swapaxes(lower, -1, -2))
    return lower, upper


def _whiten_transport_blocks(
    blocks: Array,
    lower_source: Array,
    upper_target: Array,
    /,
) -> Array:
    """Compute ``R_target @ P @ R_source^{-1}`` via triangular solve (no explicit inverse)."""
    dtype = canonical_dtype(
        join_precision_dtype(blocks.dtype, lower_source.dtype, upper_target.dtype)
    )
    scaled = upper_target.astype(dtype) @ blocks.astype(dtype)
    # LocalBlockFactorization does not expose a single-factor triangular solve for R_source^{-1};
    # solve R_source^H @ X^H = scaled^H directly using the Cholesky factor lower_source = R_source^H.
    solved_adj = jsp.linalg.solve_triangular(
        lower_source.astype(dtype),
        jnp.conj(jnp.swapaxes(scaled, -1, -2)),
        lower=True,
    )
    return jnp.conj(jnp.swapaxes(solved_adj, -1, -2))


def _whiten_right_only(
    blocks: Array,
    lower_source: Array,
    /,
) -> Array:
    """Compute ``F @ R_source^{-1}`` via triangular solve (no explicit inverse)."""
    dtype = canonical_dtype(join_precision_dtype(blocks.dtype, lower_source.dtype))
    # LocalBlockFactorization does not expose a single-factor triangular solve for R_source^{-1};
    # solve R_source^H @ X^H = blocks^H directly using the Cholesky factor lower_source = R_source^H.
    solved_adj = jsp.linalg.solve_triangular(
        lower_source.astype(dtype),
        jnp.conj(jnp.swapaxes(blocks.astype(dtype), -1, -2)),
        lower=True,
    )
    return jnp.conj(jnp.swapaxes(solved_adj, -1, -2))


def _geodesic_edge_midpoints(
    manifold: AbstractGeodesicManifold,
    x_u: Array,
    x_v: Array,
    /,
) -> Array:
    if isinstance(manifold, BuresWassersteinSPDManifold):
        return bures_wasserstein_geodesic_midpoint(
            x_u,
            x_v,
            tolerance=manifold.tolerance,
            precision=manifold.precision,
        )

    def midpoint_one(left: Array, right: Array, /) -> Array:
        step = manifold.log(left, right)
        half = jnp.asarray(0.5, dtype=step.dtype)
        return manifold.exp(left, half * step)

    return jax.vmap(midpoint_one)(x_u, x_v)


def _build_empty_sampled_transport(
    pts: Array,
    transport_fn: Callable[[Array, Array], Array],
    *,
    fiber_metrics: Array | None,
    midpoint_mode: bool,
    is_unitary: bool,
    verify_unitary: bool,
) -> tuple[AbstractEdgeTransport, int]:
    sample_block = _inexact_array(transport_fn(pts[0], pts[0]), "transport_fn")
    if sample_block.ndim != 2 or sample_block.shape[0] < 1 or sample_block.shape[1] < 1:
        raise ValueError(
            f"transport_fn(x, y) must return a 2D matrix (d_t, d_s); "
            f"got shape {sample_block.shape!r}."
        )
    d_t, d_s = sample_block.shape
    if midpoint_mode and is_unitary and fiber_metrics is not None and d_t != d_s:
        raise ValueError(
            "midpoint_mode=True with is_unitary=True and fiber_metrics requires "
            f"square transport matrices; got shape {sample_block.shape!r}."
        )
    empty = jnp.zeros((0, d_t, d_s), dtype=sample_block.dtype)
    if midpoint_mode and not is_unitary:
        return GeneralRestrictionTransport(empty, empty), d_s
    return (
        FixedMatrixEdgeTransport(
            empty, is_unitary=is_unitary, verify_unitary=verify_unitary
        ),
        d_s,
    )


def _build_midpoint_sampled_transport(
    pts: Array,
    senders: Array,
    receivers: Array,
    transport_fn: Callable[[Array, Array], Array],
    *,
    manifold: AbstractGeodesicManifold | None,
    fiber_metrics: Array | None,
    whiten_metrics: bool,
    is_unitary: bool,
    verify_unitary: bool,
) -> tuple[AbstractEdgeTransport, int]:
    if manifold is None:
        raise ValueError(
            "midpoint_mode=True requires an explicit AbstractGeodesicManifold."
        )
    midpoints = _geodesic_edge_midpoints(manifold, pts[senders], pts[receivers])
    f_u = _inexact_array(jax.vmap(transport_fn)(pts[senders], midpoints), "transport_fn")
    f_v = _inexact_array(
        jax.vmap(transport_fn)(pts[receivers], midpoints), "transport_fn"
    )
    if f_u.ndim != 3 or f_v.ndim != 3 or f_u.shape != f_v.shape:
        raise ValueError(
            "transport_fn(x, midpoint) must return 2D matrices of identical shape "
            f"(d_e, d_v); got {f_u.shape!r} and {f_v.shape!r}."
        )
    fiber_dim = f_u.shape[2]
    if is_unitary:
        if fiber_metrics is not None:
            if f_u.shape[1] != f_u.shape[2]:
                raise ValueError(
                    "midpoint_mode=True with is_unitary=True and fiber_metrics requires "
                    f"square transport matrices; got shape {f_u.shape!r}."
                )
            block_dt = canonical_dtype(join_precision_dtype(f_u.dtype, f_v.dtype))
            raw_blocks = _solve_checked_local_blocks(
                f_u.astype(block_dt),
                f_v.astype(block_dt),
                positive_definite=False,
                message=(
                    "midpoint_mode=True with fiber_metrics requires invertible "
                    "midpoint transport maps f_u."
                ),
            )
        else:
            raw_blocks = ein.contract("eji,ejk->eik", jnp.conj(f_u), f_v)
        if whiten_metrics and fiber_metrics is not None:
            lower, upper = _cholesky_whitening_factors(fiber_metrics)
            raw_blocks = _whiten_transport_blocks(
                raw_blocks, lower[receivers], upper[senders]
            )
        return (
            FixedMatrixEdgeTransport(
                raw_blocks, is_unitary=True, verify_unitary=verify_unitary
            ),
            fiber_dim,
        )
    if whiten_metrics and fiber_metrics is not None:
        lower, _ = _cholesky_whitening_factors(fiber_metrics)
        f_u = _whiten_right_only(f_u, lower[senders])
        f_v = _whiten_right_only(f_v, lower[receivers])
    return GeneralRestrictionTransport(f_u, f_v), fiber_dim


def _build_direct_sampled_transport(
    pts: Array,
    senders: Array,
    receivers: Array,
    transport_fn: Callable[[Array, Array], Array],
    *,
    fiber_metrics: Array | None,
    whiten_metrics: bool,
    is_unitary: bool,
    verify_unitary: bool,
) -> tuple[AbstractEdgeTransport, int]:
    raw_blocks = _inexact_array(
        jax.vmap(transport_fn)(pts[receivers], pts[senders]), "transport_fn"
    )
    if raw_blocks.ndim != 3 or raw_blocks.shape[1] < 1 or raw_blocks.shape[2] < 1:
        raise ValueError(
            "transport_fn(x_v, x_u) must return a 2D matrix (d_t, d_s); "
            f"got batched shape {raw_blocks.shape!r}."
        )
    fiber_dim = raw_blocks.shape[2]
    if whiten_metrics and fiber_metrics is not None:
        lower, upper = _cholesky_whitening_factors(fiber_metrics)
        raw_blocks = _whiten_transport_blocks(
            raw_blocks, lower[receivers], upper[senders]
        )
    return (
        FixedMatrixEdgeTransport(
            raw_blocks, is_unitary=is_unitary, verify_unitary=verify_unitary
        ),
        fiber_dim,
    )


def _build_sampled_transport(
    pts: Array,
    senders: Array,
    receivers: Array,
    transport_fn: Callable[[Array, Array], Array],
    *,
    manifold: AbstractGeodesicManifold | None,
    fiber_metrics: Array | None,
    whiten_metrics: bool,
    midpoint_mode: bool,
    is_unitary: bool,
    verify_unitary: bool,
) -> tuple[AbstractEdgeTransport, int]:
    if senders.shape[0] == 0:
        return _build_empty_sampled_transport(
            pts,
            transport_fn,
            fiber_metrics=fiber_metrics,
            midpoint_mode=midpoint_mode,
            is_unitary=is_unitary,
            verify_unitary=verify_unitary,
        )
    if midpoint_mode:
        return _build_midpoint_sampled_transport(
            pts,
            senders,
            receivers,
            transport_fn,
            manifold=manifold,
            fiber_metrics=fiber_metrics,
            whiten_metrics=whiten_metrics,
            is_unitary=is_unitary,
            verify_unitary=verify_unitary,
        )
    return _build_direct_sampled_transport(
        pts,
        senders,
        receivers,
        transport_fn,
        fiber_metrics=fiber_metrics,
        whiten_metrics=whiten_metrics,
        is_unitary=is_unitary,
        verify_unitary=verify_unitary,
    )


def sheaf_from_bundle_samples(
    points: ArrayLike,
    transport_fn: Callable[[Array, Array], Array],
    /,
    *,
    bandwidth: float,
    connectivity: ManifoldGraphConnectivity = "knn",
    k: int = 8,
    radius: float | None = None,
    symmetrization: KNNSymmetrization = "union",
    manifold: AbstractGeodesicManifold | None = None,
    distance_fn: Callable[[Array, Array], Array] | None = None,
    alpha: float = 0.0,
    belkin_niyogi_dim: int | None = None,
    volume: float | None = None,
    fiber_metrics: ArrayLike | None = None,
    whiten_metrics: bool = False,
    midpoint_mode: bool = False,
    normalization: SheafNormalization = "none",
    is_unitary: bool = True,
    verify_unitary: bool = False,
) -> tuple[SheafLaplacianOperator, ManifoldHeatKernelResult, SheafLaplacianEvidence]:
    """Build a sampled manifold connection Laplacian from bundle points and a transport map."""
    if not callable(transport_fn):
        raise TypeError("transport_fn must be callable.")
    for flag_name, flag_val in (
        ("whiten_metrics", whiten_metrics),
        ("midpoint_mode", midpoint_mode),
        ("is_unitary", is_unitary),
        ("verify_unitary", verify_unitary),
    ):
        if not isinstance(flag_val, bool):
            raise TypeError(f"{flag_name} must be a bool.")
    normalization_ = parse(normalization, SheafNormalization, "normalization")
    if midpoint_mode and manifold is None:
        raise ValueError(
            "midpoint_mode=True requires an explicit AbstractGeodesicManifold."
        )
    if whiten_metrics and fiber_metrics is None:
        raise ValueError("whiten_metrics=True requires explicit fiber_metrics.")

    hk_result = manifold_heat_kernel_graph(
        points,
        bandwidth=bandwidth,
        connectivity=connectivity,
        k=k,
        radius=radius,
        symmetrization=symmetrization,
        distance_fn=distance_fn,
        manifold=manifold,
        alpha=alpha,
        belkin_niyogi_dim=belkin_niyogi_dim,
        volume=volume,
    )
    num_nodes, senders, receivers, base_weights, _, _ = _canonical_sheaf_edges(
        hk_result.graph,
        None,
        "weight",
        "reciprocal",
    )
    weights = (
        base_weights * hk_result.belkin_niyogi_scale
        if belkin_niyogi_dim is not None
        else base_weights
    )
    pts = _inexact_array(points, "points")
    metrics_arr = _validate_fiber_metrics(fiber_metrics, num_nodes, None)

    transport, fiber_dim = _build_sampled_transport(
        pts,
        senders,
        receivers,
        transport_fn,
        manifold=manifold,
        fiber_metrics=metrics_arr,
        whiten_metrics=whiten_metrics,
        midpoint_mode=midpoint_mode,
        is_unitary=is_unitary,
        verify_unitary=verify_unitary,
    )
    operator_metrics = None if whiten_metrics else metrics_arr
    operator = SheafLaplacianOperator(
        hk_result.graph,
        transport,
        fiber_dim=fiber_dim,
        edge_weights=weights,
        edge_semantics="reciprocal",
        normalization=normalization_,
        fiber_metrics=operator_metrics,
    )
    bn_evidence = hk_result.belkin_niyogi_scale if belkin_niyogi_dim is not None else None
    evidence = operator.evidence(
        bandwidth=hk_result.bandwidth,
        belkin_niyogi_scale=bn_evidence,
    )
    return operator, hk_result, evidence


def sheaf_heat_flow(
    operator: SheafLaplacianOperator,
    initial: ArrayLike,
    time: float | ArrayLike,
    /,
    *,
    policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None = None,
) -> MatrixFunctionResult:
    """Evolve a sheaf section under heat diffusion ``exp(-time * Delta_F) initial``."""
    if not isinstance(operator, SheafLaplacianOperator):
        raise TypeError("operator must be a SheafLaplacianOperator.")
    if isinstance(time, bool):
        raise TypeError("time must be a nonnegative real scalar.")
    if isinstance(time, (int, float, np.integer, np.floating)):
        time_val = _require_nonnegative_float(time, "time")
        scale: float | Array = -time_val
    else:
        time_arr = _real_float_array(time, "time")
        if time_arr.shape != ():
            raise ValueError(f"time must be a scalar; got shape {time_arr.shape!r}.")
        zero = jnp.asarray(0.0, dtype=time_arr.dtype)
        time_arr = _check_condition(
            time_arr,
            (~jnp.isfinite(time_arr)) | (time_arr < zero),
            "time must be finite and nonnegative.",
        )
        scale = -time_arr

    init_arr = operator.source.validate(jnp.asarray(initial))
    return matrix_exponential_action(operator, init_arr, scale, policy=policy)


@final
class _InteriorSheafOperator(AbstractLinearOperator):
    """Interior Dirichlet restriction ``(Delta x)_I`` of a ``SheafLaplacianOperator``."""

    parent: SheafLaplacianOperator
    interior_indices: Array = fixed_field()
    interior_active_mask: Array | None = fixed_field()
    source: ArraySpace  # ty: ignore[incompatible-mutable-override]
    target: ArraySpace  # ty: ignore[incompatible-mutable-override]
    properties: OperatorProperties
    capabilities: OperatorCapabilities
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    operator_id: str = eqx.field(static=True)

    def __init__(
        self,
        parent: SheafLaplacianOperator,
        interior_indices: Array,
        interior_active_mask: Array | None,
        /,
    ) -> None:
        n_int = interior_indices.shape[0]
        dtype = parent.source.dtype
        op_id = canonical_fingerprint(
            {
                "kind": "interior-sheaf-laplacian",
                "parent": parent.operator_id,
                "interior_count": n_int,
                "interior_indices": _array_identity_record(interior_indices),
                "interior_active_mask": _array_identity_record(interior_active_mask),
            }
        )
        if parent.fiber_metrics is None:
            pairing = EuclideanPairing()
        else:
            pairing = _build_operator_metric_pairing(
                parent.fiber_metrics[interior_indices],
                interior_active_mask,
                n_int,
                parent.fiber_dim,
                dtype,
                op_id,
            )
        space = ArraySpace(
            (n_int, parent.fiber_dim),
            dtype=dtype,
            pairing=pairing,
            space_id=canonical_fingerprint(
                {
                    "kind": "interior-sheaf-space",
                    "operator": op_id,
                    "shape": [n_int, parent.fiber_dim],
                    "dtype": dtype.str,
                    "pairing": pairing.pairing_id,
                }
            ),
        )
        self.parent = parent
        self.interior_indices = interior_indices
        self.interior_active_mask = interior_active_mask
        self.source = space
        self.target = space
        self.properties = parent.properties
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
        )
        self.batch_shape = ()
        self.operator_id = op_id

    def _scatter(self, x_int: Array, /) -> Array:
        full = jnp.zeros(
            (self.parent.num_nodes, self.parent.fiber_dim), dtype=self.source.dtype
        )
        return full.at[self.interior_indices].set(x_int)

    def _apply_inactive_identity(self, x_int: Array, y_int: Array, /) -> Array:
        if self.interior_active_mask is None:
            return y_int
        return jnp.where(self.interior_active_mask, y_int, x_int)

    def mv(self, vector: PyTree[Any], /) -> Array:
        x_int = self.source.validate(vector)
        y_int = self.parent.mv(self._scatter(x_int))[self.interior_indices]
        return self._apply_inactive_identity(x_int, y_int)

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        x_int = self.target.validate(vector)
        if self.properties.certifies("self_adjoint"):
            return self.mv(x_int)
        y_int = self.parent.adjoint_mv(self._scatter(x_int))[self.interior_indices]
        return self._apply_inactive_identity(x_int, y_int)

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        covector = self.target.validate(vector)
        conjugate = jnp.conj(covector)
        lifted = self.target.inverse_riesz(conjugate)
        adj = self.adjoint_mv(lifted)
        return jnp.conj(self.source.riesz(adj))

    def _materialize(self, /) -> Array:
        return _materialize_by_basis(self)


def _verify_interior_boundary_connectivity(
    operator: SheafLaplacianOperator,
    active_nodes_np: np.ndarray,
    effective_bmask_np: np.ndarray,
    interior_np: np.ndarray,
    /,
) -> None:
    if isinstance(operator.senders, jcore.Tracer) or isinstance(
        operator.receivers, jcore.Tracer
    ):
        raise TypeError("sheaf_harmonic_extension requires concrete graph topology.")
    if isinstance(operator.edge_valid, jcore.Tracer):
        raise TypeError("sheaf_harmonic_extension requires a concrete edge_valid mask.")

    senders_np = np.asarray(operator.senders, dtype=np.int32)
    receivers_np = np.asarray(operator.receivers, dtype=np.int32)
    valid_np = (
        np.ones(senders_np.shape, dtype=np.bool_)
        if operator.edge_valid is None
        else np.asarray(operator.edge_valid, dtype=np.bool_)
    )
    if not isinstance(operator.edge_weights, jcore.Tracer):
        weights_np = np.asarray(operator.edge_weights, dtype=np.float64)
        valid_np = valid_np & (weights_np > 0.0)

    adjacency: list[list[int]] = [[] for _ in range(operator.num_nodes)]
    for u, v, is_valid in zip(
        senders_np.tolist(), receivers_np.tolist(), valid_np.tolist(), strict=True
    ):
        if is_valid and active_nodes_np[u] and active_nodes_np[v]:
            adjacency[u].append(v)
            adjacency[v].append(u)

    visited = np.zeros((operator.num_nodes,), dtype=np.bool_)
    queue: deque[int] = deque()
    for node in np.flatnonzero(effective_bmask_np).tolist():
        visited[node] = True
        queue.append(node)
    while queue:
        curr = queue.popleft()
        for nbr in adjacency[curr]:
            if not visited[nbr]:
                visited[nbr] = True
                queue.append(nbr)

    disconnected = [node for node in interior_np.tolist() if not visited[node]]
    if disconnected:
        raise ValueError(
            "sheaf_harmonic_extension requires every active interior node to be "
            "connected via active positive-weight edges to an active boundary node; "
            f"disconnected interior nodes: {disconnected}."
        )


def sheaf_harmonic_extension(
    operator: SheafLaplacianOperator,
    boundary_mask: ArrayLike,
    boundary_values: ArrayLike,
    /,
    *,
    policy: LinearSolvePolicy | None = None,
) -> LinearSolveResult:
    """Solve the Dirichlet harmonic extension ``(Delta_F s)_I = 0`` with ``s_B = boundary_values_B``."""
    if not isinstance(operator, SheafLaplacianOperator):
        raise TypeError("operator must be a SheafLaplacianOperator.")
    bmask = jnp.asarray(boundary_mask)
    if bmask.dtype != jnp.bool_:
        raise TypeError(f"boundary_mask must have boolean dtype; got {bmask.dtype!r}.")
    if bmask.shape != (operator.num_nodes,):
        raise ValueError(
            f"boundary_mask must have shape ({operator.num_nodes},); got {bmask.shape!r}."
        )
    if isinstance(bmask, jcore.Tracer):
        raise TypeError("boundary_mask must be concrete to form the interior system.")
    if isinstance(operator.graph.node_mask, jcore.Tracer):
        raise TypeError("sheaf_harmonic_extension requires a concrete node_mask.")

    bvals = operator.source.validate(jnp.asarray(boundary_values))
    bmask_np = np.asarray(bmask, dtype=np.bool_)
    active_nodes_np = (
        np.ones((operator.num_nodes,), dtype=np.bool_)
        if operator.graph.node_mask is None
        else np.asarray(operator.graph.node_mask, dtype=np.bool_)
    )
    effective_bmask_np = bmask_np & active_nodes_np
    if not bool(np.any(effective_bmask_np)):
        raise ValueError(
            "boundary_mask must specify at least one boundary node among active nodes."
        )
    interior_np = np.flatnonzero(active_nodes_np & (~effective_bmask_np)).astype(np.int32)
    if interior_np.size == 0:
        raise ValueError(
            "boundary_mask must leave at least one interior node among active nodes."
        )
    _verify_interior_boundary_connectivity(
        operator, active_nodes_np, effective_bmask_np, interior_np
    )

    interior_idx = jnp.asarray(interior_np, dtype=jnp.int32)
    effective_bmask = jnp.asarray(effective_bmask_np, dtype=jnp.bool_)
    dtype = operator.source.dtype
    x_boundary = jnp.where(effective_bmask[:, None], bvals, jnp.zeros((), dtype=dtype))
    active_mask = operator._active_mask()
    if active_mask is not None:
        x_boundary = _apply_active_mask(x_boundary, active_mask)
        interior_active: Array | None = jnp.broadcast_to(
            active_mask, (operator.num_nodes, operator.fiber_dim)
        )[interior_idx]
    else:
        interior_active = None

    rhs = -operator.mv(x_boundary)[interior_idx]
    if interior_active is not None:
        rhs = jnp.where(interior_active, rhs, jnp.zeros((), dtype=dtype))

    interior_op = _InteriorSheafOperator(operator, interior_idx, interior_active)
    result = solve(LinearSystem(interior_op), rhs, policy=policy)
    full_solution = x_boundary.at[interior_idx].set(
        jnp.asarray(result.value, dtype=dtype)
    )
    full_solution = _apply_active_mask(full_solution, active_mask)
    return eqx.tree_at(lambda r: r.value, result, full_solution)


def _mask_inactive_blocks_to_identity(
    blocks: Array, edge_valid: Array | None, /
) -> Array:
    if edge_valid is None:
        return blocks
    eye_batch = jnp.broadcast_to(
        jnp.eye(blocks.shape[1], dtype=blocks.dtype)[None, :, :],
        blocks.shape,
    )
    return jnp.where(edge_valid[:, None, None], blocks, eye_batch)


def _holonomy_edge_blocks(
    transport: AbstractEdgeTransport,
    edge_count: int,
    fiber_dim: int | None,
    context: EdgeTransportContext | None,
    max_bytes: int,
    edge_valid: Array | None,
    /,
) -> Array:
    if isinstance(transport, GeneralRestrictionTransport):
        if transport.source_fiber_dim != transport.target_fiber_dim:
            raise ValueError(
                "sheaf_holonomy_evidence requires square restriction maps; "
                f"got ({transport.target_fiber_dim}, {transport.source_fiber_dim})."
            )
        if edge_count == 0:
            return transport.source_maps
        f_u = _mask_inactive_blocks_to_identity(transport.source_maps, edge_valid)
        f_v = _mask_inactive_blocks_to_identity(transport.target_maps, edge_valid)
        return _solve_checked_local_blocks(
            f_u,
            f_v,
            positive_definite=False,
            message=(
                "sheaf_holonomy_evidence requires invertible source restriction maps F_u "
                "for GeneralRestrictionTransport."
            ),
        )
    blocks = transport.as_dense_blocks(
        num_edges=edge_count,
        fiber_dim=fiber_dim,
        context=context,
        max_bytes=max_bytes,
    )
    if blocks.shape[1] != blocks.shape[2]:
        raise ValueError(
            "sheaf_holonomy_evidence requires square edge transport blocks; "
            f"got shape {blocks.shape!r}."
        )
    return blocks


def _build_holonomy_edge_lookup(
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    valid_np: np.ndarray,
    /,
) -> dict[tuple[int, int], int]:
    edge_lookup: dict[tuple[int, int], int] = {}
    for idx, (u, v, is_valid) in enumerate(
        zip(senders_np.tolist(), receivers_np.tolist(), valid_np.tolist(), strict=True)
    ):
        if not is_valid:
            continue
        pair = (u, v)
        if pair in edge_lookup:
            raise ValueError(
                f"sheaf_holonomy_evidence does not support duplicate active edge {pair!r}."
            )
        edge_lookup[pair] = idx
    return edge_lookup


def _compile_single_holonomy_cycle(
    cycle: Sequence[int],
    cyc_idx: int,
    num_nodes: int,
    edge_lookup: Mapping[tuple[int, int], int],
    /,
) -> list[tuple[int, bool]]:
    if isinstance(cycle, (str, bytes)):
        raise TypeError(f"cycles[{cyc_idx}] must be a sequence of vertex indices.")
    vertices: list[int] = []
    for vertex in cycle:
        v_int = nonnegative_integer(vertex, f"cycles[{cyc_idx}] vertex")
        if v_int >= num_nodes:
            raise ValueError(
                f"cycles[{cyc_idx}] vertex {v_int} out of range [0, {num_nodes})."
            )
        vertices.append(v_int)
    if len(vertices) < 2:
        raise ValueError(
            f"cycles[{cyc_idx}] must contain at least 2 vertices; got {len(vertices)}."
        )
    hops: list[tuple[int, bool]] = []
    length = len(vertices)
    for pos in range(length):
        a = vertices[pos]
        b = vertices[(pos + 1) % length]
        if a == b:
            raise ValueError(f"cycles[{cyc_idx}] contains a self-loop ({a}, {a}).")
        pair = (a, b) if a < b else (b, a)
        if pair not in edge_lookup:
            raise ValueError(
                f"cycles[{cyc_idx}] edge ({a}, {b}) is not present in graph."
            )
        hops.append((edge_lookup[pair], a < b))
    return hops


def _compile_holonomy_cycles(
    cycles: Sequence[Sequence[int]],
    num_nodes: int,
    edge_lookup: Mapping[tuple[int, int], int],
    /,
) -> list[list[tuple[int, bool]]]:
    if isinstance(cycles, (str, bytes)):
        raise TypeError("cycles must be a sequence of vertex-index sequences.")
    return [
        _compile_single_holonomy_cycle(cycle, cyc_idx, num_nodes, edge_lookup)
        for cyc_idx, cycle in enumerate(cycles)
    ]


def sheaf_holonomy_evidence(
    graph: GraphIR,
    transport: AbstractEdgeTransport,
    cycles: Sequence[Sequence[int]],
    /,
    *,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    tolerance: float = 1e-8,
    context: EdgeTransportContext | None = None,
    fiber_dim: int | None = None,
    max_bytes: int = 64 * 1024 * 1024,
) -> SheafHolonomyEvidence:
    """Compute cycle holonomies ``H_C``, Frobenius deviations, and flatness evidence."""
    tol = _require_nonnegative_float(tolerance, "tolerance")
    num_nodes, senders, receivers, _, edge_valid, _ = _canonical_sheaf_edges(
        graph, None, None, edge_semantics
    )
    _validate_transport_for_graph(transport, senders.shape[0])
    if (
        isinstance(senders, jcore.Tracer)
        or isinstance(receivers, jcore.Tracer)
        or isinstance(edge_valid, jcore.Tracer)
    ):
        raise TypeError("sheaf_holonomy_evidence requires concrete graph topology.")

    senders_np = np.asarray(senders, dtype=np.int32)
    receivers_np = np.asarray(receivers, dtype=np.int32)
    valid_np = (
        np.ones(senders_np.shape, dtype=np.bool_)
        if edge_valid is None
        else np.asarray(edge_valid, dtype=np.bool_)
    )
    edge_lookup = _build_holonomy_edge_lookup(senders_np, receivers_np, valid_np)
    compiled_cycles = _compile_holonomy_cycles(cycles, num_nodes, edge_lookup)
    blocks = _holonomy_edge_blocks(
        transport, senders.shape[0], fiber_dim, context, max_bytes, edge_valid
    )
    dim = blocks.shape[1]
    dtype = blocks.dtype
    real_dt = _real_dtype_of(dtype)

    if not compiled_cycles:
        return SheafHolonomyEvidence(
            holonomies=jnp.zeros((0, dim, dim), dtype=dtype),
            frobenius_deviations=jnp.zeros((0,), dtype=real_dt),
            normalized_traces=jnp.zeros((0,), dtype=real_dt),
            max_deviation=jnp.asarray(0.0, dtype=real_dt),
            flat=jnp.asarray(True, dtype=jnp.bool_),
            tolerance=tol,
        )

    eye_d = jnp.eye(dim, dtype=dtype)
    if transport.is_unitary and not isinstance(transport, GeneralRestrictionTransport):
        blocks_forward = jnp.conj(jnp.swapaxes(blocks, -1, -2))
    else:
        active_blocks = _mask_inactive_blocks_to_identity(blocks, edge_valid)
        eye_batch = jnp.broadcast_to(eye_d[None, :, :], active_blocks.shape)
        blocks_forward = _solve_checked_local_blocks(
            active_blocks,
            eye_batch,
            positive_definite=False,
            message=(
                "sheaf_holonomy_evidence requires invertible edge transport blocks "
                "for non-unitary transports."
            ),
        )

    cycle_mats: list[Array] = []
    for hops in compiled_cycles:
        acc = eye_d
        for edge_idx, is_forward in hops:
            # Canonical edge (u, v) stores P_{v -> u}; u -> v applies P_{v -> u}^{-1}.
            step = blocks_forward[edge_idx] if is_forward else blocks[edge_idx]
            acc = step @ acc
        cycle_mats.append(acc)

    holonomies = jnp.stack(cycle_mats, axis=0)
    diff = holonomies - eye_d[None, :, :]
    frobenius_deviations = jnp.sqrt(
        jnp.sum(jnp.real(jnp.conj(diff) * diff), axis=(-2, -1))
    ).astype(real_dt)
    dim_scalar = jnp.asarray(dim, dtype=real_dt)
    normalized_traces = (
        jnp.real(jnp.trace(holonomies, axis1=-2, axis2=-1)).astype(real_dt) / dim_scalar
    )
    max_deviation = jnp.max(frobenius_deviations).astype(real_dt)
    flat = (max_deviation <= jnp.asarray(tol, dtype=real_dt)) & jnp.all(
        jnp.isfinite(frobenius_deviations)
    )
    return SheafHolonomyEvidence(
        holonomies=holonomies,
        frobenius_deviations=frobenius_deviations,
        normalized_traces=normalized_traces,
        max_deviation=max_deviation,
        flat=flat,
        tolerance=tol,
    )


for _artifact_type in (
    SheafLaplacianEvidence,
    SheafHolonomyEvidence,
    SheafLaplacianOperator,
):
    register_artifact_value(
        f"phydrax.graph.sheaf:{_artifact_type.__name__}",
        _artifact_type,
    )

del _artifact_type


__all__ = [
    "SheafHolonomyEvidence",
    "SheafLaplacianEvidence",
    "SheafLaplacianOperator",
    "SheafNormalization",
    "sheaf_coboundary_apply",
    "sheaf_dirichlet_energy",
    "sheaf_from_bundle_samples",
    "sheaf_harmonic_extension",
    "sheaf_heat_flow",
    "sheaf_holonomy_evidence",
    "sheaf_laplacian_apply",
    "sheaf_laplacian_apply_modal",
]
