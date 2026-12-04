#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 3 ML hard trees and host clustering/kNN."""

from __future__ import annotations

import ctypes
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._runtime import (
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    compute_available,
    ComputeStatus,
    ComputeUnavailableError,
    register_signatures,
)


_F64 = ctypes.c_double
_U32 = ctypes.c_uint32

SPLIT_SEARCH_EXACT = 0
SPLIT_SEARCH_HISTOGRAM = 1
SPLIT_SEARCH_RANDOM = 2

LINKAGE_CODES: dict[str, int] = {
    "ward": 0,
    "centroid": 1,
    "average": 2,
    "complete": 3,
    "single": 4,
}

METRIC_CODES: dict[str, int] = {
    "euclidean": 0,
    "squared-euclidean": 1,
    "manhattan": 2,
    "cosine": 3,
}


def is_concrete_cpu(*arrays: Any) -> bool:
    """Whether every array is a concrete, CPU-resident host-addressable value."""
    import jax
    import jax.core

    for array in arrays:
        if isinstance(array, jax.core.Tracer):
            return False
        if isinstance(array, np.ndarray):
            continue
        if isinstance(array, jax.Array):
            if not array.sharding.is_fully_addressable:
                return False
            if any(device.platform != "cpu" for device in array.devices()):
                return False
    return True


class _PhxMlTreeParams(ctypes.Structure):
    """Mirror of ``struct phx_ml_tree_params`` in ``phx_domain_cpu.h``."""

    _fields_ = (
        ("n_samples", _I64),
        ("n_features", _I64),
        ("n_outputs", _I64),
        ("node_capacity", _I32),
        ("max_depth", _I32),
        ("min_samples_split", _I32),
        ("min_samples_leaf", _I32),
        ("min_weight_leaf", _F64),
        ("min_gain", _F64),
        ("max_leaf_nodes", _I32),
        ("selected_feature_count", _I32),
        ("split_search", _I32),
        ("max_bins", _I32),
        ("max_categories", _I32),
        ("is_newton", _I32),
        ("is_complex", _I32),
        ("threshold_is_f32", _I32),
        ("value_is_f32", _I32),
        ("l2_regularization", _F64),
        ("l1_regularization", _F64),
        ("gamma", _F64),
        ("has_max_delta_step", _I32),
        ("max_delta_step", _F64),
        ("has_key", _I32),
        ("key_k0", _U32),
        ("key_k1", _U32),
        ("num_interaction_groups", _I32),
    )


class _PhxMlTreeOutputs(ctypes.Structure):
    """Mirror of ``struct phx_ml_tree_outputs`` in ``phx_domain_cpu.h``."""

    _fields_ = (
        ("feature_index", _P),
        ("threshold", _P),
        ("left_child", _P),
        ("right_child", _P),
        ("default_left", _P),
        ("split_kind", _P),
        ("category_values", _P),
        ("category_mask", _P),
        ("leaf_value_real", _P),
        ("leaf_value_imag", _P),
        ("node_mask", _P),
        ("leaf_mask", _P),
        ("node_gain", _P),
        ("node_cover", _P),
        ("capacity_exhausted", _P),
    )


_ML_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_ml_build_tree": (
        _I32,
        (
            ctypes.POINTER(_PhxMlTreeParams),
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_PhxMlTreeOutputs),
        ),
    ),
    "phx_compute_ml_agglomerative": (
        _I32,
        (_I64, _I64, _I64, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_ml_dbscan": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _I32,
            _I32,
            _F64,
            _F64,
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_compute_ml_knn_top_k": (
        _I32,
        (_I64, _I64, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_ml_radius_sum": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            _I32,
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
}

register_signatures(_ML_SIGNATURES)


def ml_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the ML domain ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _ = library["phx_compute_ml_build_tree"]
    except ComputeUnavailableError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


def _require_real(array: Any, name: str, /) -> None:
    if np.iscomplexobj(array):
        raise TypeError(f"{name} must be real-valued, not complex.")


class NativeTreeOutput(NamedTuple):
    """Native hard tree arrays matching ``TreeEnsemble`` single-tree slots."""

    feature_index: npt.NDArray[np.int32]
    threshold: npt.NDArray[np.float64]
    left_child: npt.NDArray[np.int32]
    right_child: npt.NDArray[np.int32]
    default_left: npt.NDArray[np.bool_]
    split_kind: npt.NDArray[np.int8]
    category_values: npt.NDArray[np.float64]
    category_mask: npt.NDArray[np.bool_]
    leaf_value: np.ndarray
    node_mask: npt.NDArray[np.bool_]
    leaf_mask: npt.NDArray[np.bool_]
    node_gain: npt.NDArray[np.float64]
    node_cover: npt.NDArray[np.float64]
    capacity_exhausted: bool


class NativeAgglomerativeOutput(NamedTuple):
    """Native batched agglomerative clustering output."""

    centers: np.ndarray
    mass: npt.NDArray[np.float64]
    labels: npt.NDArray[np.int32]
    final_count: npt.NDArray[np.int32]


class NativeDbscanOutput(NamedTuple):
    """Native batched DBSCAN / connectivity clustering output."""

    centers: np.ndarray
    mass: npt.NDArray[np.float64]
    labels: npt.NDArray[np.int32]
    core_points: np.ndarray
    core_labels: npt.NDArray[np.int32]
    core_active: npt.NDArray[np.bool_]
    cluster_count: npt.NDArray[np.int32]
    core_count: npt.NDArray[np.int32]
    active_count: npt.NDArray[np.int32]


def build_tree(
    x: npt.NDArray[np.float64],
    target: np.ndarray,
    weight_or_hess: npt.NDArray[np.float64],
    root_mask: npt.NDArray[np.bool_],
    *,
    node_capacity: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    min_weight_leaf: float,
    min_gain: float,
    max_leaf_nodes: int | None,
    selected_feature_count: int,
    split_search: str,
    max_bins: int,
    max_categories: int,
    feature_kinds: npt.NDArray[np.int8],
    is_newton: bool,
    threshold_is_f32: bool,
    value_is_f32: bool,
    l2_regularization: float,
    l1_regularization: float,
    gamma: float,
    max_delta_step: float | None,
    monotonic_constraints: npt.NDArray[np.int8] | None,
    interaction_offsets: npt.NDArray[np.int32] | None,
    interaction_features: npt.NDArray[np.int32] | None,
    key_words: tuple[int, int] | None,
) -> NativeTreeOutput:
    """Build one hard CART or Newton-GBDT tree via the native CPU C ABI."""
    library = _load_library()
    _require_real(x, "x")
    _require_real(weight_or_hess, "weight_or_hess")
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    if x_c.ndim != 2:
        raise ValueError("x must be a 2D array of shape (n_samples, n_features).")
    is_complex = np.iscomplexobj(target)
    if is_complex:
        t_real = np.ascontiguousarray(np.real(target), dtype=np.float64)
        t_imag: npt.NDArray[np.float64] | None = np.ascontiguousarray(
            np.imag(target), dtype=np.float64
        )
    else:
        t_real = np.ascontiguousarray(target, dtype=np.float64)
        t_imag = None
    if t_real.ndim != 2:
        raise ValueError("target must be a 2D array of shape (n_samples, n_outputs).")
    wh_c = np.ascontiguousarray(weight_or_hess, dtype=np.float64)
    mask_c = np.ascontiguousarray(root_mask, dtype=np.uint8)
    kinds_c = np.ascontiguousarray(feature_kinds, dtype=np.int8)
    mono_c = (
        None
        if monotonic_constraints is None
        else np.ascontiguousarray(monotonic_constraints, dtype=np.int8)
    )
    inter_off_c = (
        None
        if interaction_offsets is None
        else np.ascontiguousarray(interaction_offsets, dtype=np.int32)
    )
    inter_feat_c = (
        None
        if interaction_features is None
        else np.ascontiguousarray(interaction_features, dtype=np.int32)
    )

    n_samples, n_features = x_c.shape
    if t_real.shape[0] != n_samples:
        raise ValueError("target must have the same sample count as x.")
    n_outputs = t_real.shape[1]
    expected_wh_shape: tuple[int, ...] = (
        (n_samples, n_outputs) if is_newton else (n_samples,)
    )
    if wh_c.shape != expected_wh_shape:
        raise ValueError(f"weight_or_hess must have shape {expected_wh_shape}.")
    if mask_c.shape != (n_samples,):
        raise ValueError(f"root_mask must have shape {(n_samples,)}.")
    if kinds_c.shape != (n_features,):
        raise ValueError(f"feature_kinds must have shape {(n_features,)}.")
    if mono_c is not None and mono_c.shape != (n_features,):
        raise ValueError(f"monotonic_constraints must have shape {(n_features,)}.")
    if inter_off_c is not None and (inter_off_c.ndim != 1 or inter_off_c.size < 1):
        raise ValueError("interaction_offsets must be a non-empty 1D array.")
    if inter_feat_c is not None and inter_feat_c.ndim != 1:
        raise ValueError("interaction_features must be a 1D array.")
    if split_search == "exact":
        split_code = SPLIT_SEARCH_EXACT
    elif split_search == "histogram":
        split_code = SPLIT_SEARCH_HISTOGRAM
    elif split_search == "random":
        split_code = SPLIT_SEARCH_RANDOM
    else:
        raise ValueError(f"Unsupported split_search {split_search!r}.")
    num_groups = 0 if inter_off_c is None else inter_off_c.size - 1
    params = _PhxMlTreeParams(
        n_samples=n_samples,
        n_features=n_features,
        n_outputs=n_outputs,
        node_capacity=node_capacity,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        min_weight_leaf=min_weight_leaf,
        min_gain=min_gain,
        max_leaf_nodes=0 if max_leaf_nodes is None else max_leaf_nodes,
        selected_feature_count=selected_feature_count,
        split_search=split_code,
        max_bins=max_bins,
        max_categories=max_categories,
        is_newton=1 if is_newton else 0,
        is_complex=1 if is_complex else 0,
        threshold_is_f32=1 if threshold_is_f32 else 0,
        value_is_f32=1 if value_is_f32 else 0,
        l2_regularization=l2_regularization,
        l1_regularization=l1_regularization,
        gamma=gamma,
        has_max_delta_step=0 if max_delta_step is None else 1,
        max_delta_step=0.0 if max_delta_step is None else max_delta_step,
        has_key=0 if key_words is None else 1,
        key_k0=0 if key_words is None else key_words[0],
        key_k1=0 if key_words is None else key_words[1],
        num_interaction_groups=num_groups,
    )

    feature_index = np.empty((node_capacity,), dtype=np.int32)
    threshold = np.empty((node_capacity,), dtype=np.float64)
    left_child = np.empty((node_capacity,), dtype=np.int32)
    right_child = np.empty((node_capacity,), dtype=np.int32)
    default_left_u8 = np.empty((node_capacity,), dtype=np.uint8)
    split_kind = np.empty((node_capacity,), dtype=np.int8)
    category_values = np.empty((node_capacity, max_categories), dtype=np.float64)
    category_mask_u8 = np.empty((node_capacity, max_categories), dtype=np.uint8)
    leaf_value_real = np.empty((node_capacity, n_outputs), dtype=np.float64)
    leaf_value_imag = (
        np.empty((node_capacity, n_outputs), dtype=np.float64) if is_complex else None
    )
    node_mask_u8 = np.empty((node_capacity,), dtype=np.uint8)
    leaf_mask_u8 = np.empty((node_capacity,), dtype=np.uint8)
    node_gain = np.empty((node_capacity,), dtype=np.float64)
    node_cover = np.empty((node_capacity,), dtype=np.float64)
    cap_exhausted = np.zeros((1,), dtype=np.uint8)

    outputs = _PhxMlTreeOutputs(
        feature_index=_ptr(feature_index),
        threshold=_ptr(threshold),
        left_child=_ptr(left_child),
        right_child=_ptr(right_child),
        default_left=_ptr(default_left_u8),
        split_kind=_ptr(split_kind),
        category_values=_ptr(category_values),
        category_mask=_ptr(category_mask_u8),
        leaf_value_real=_ptr(leaf_value_real),
        leaf_value_imag=0 if leaf_value_imag is None else _ptr(leaf_value_imag),
        node_mask=_ptr(node_mask_u8),
        leaf_mask=_ptr(leaf_mask_u8),
        node_gain=_ptr(node_gain),
        node_cover=_ptr(node_cover),
        capacity_exhausted=_ptr(cap_exhausted),
    )

    status = ComputeStatus(
        library["phx_compute_ml_build_tree"](
            ctypes.byref(params),
            _ptr(x_c),
            _ptr(t_real),
            0 if t_imag is None else _ptr(t_imag),
            _ptr(wh_c),
            _ptr(mask_c),
            _ptr(kinds_c),
            0 if mono_c is None else _ptr(mono_c),
            0 if inter_off_c is None else _ptr(inter_off_c),
            0 if inter_feat_c is None else _ptr(inter_feat_c),
            ctypes.byref(outputs),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_ml_build_tree")

    leaf_value: np.ndarray = (
        leaf_value_real + 1j * leaf_value_imag
        if leaf_value_imag is not None
        else leaf_value_real
    )
    return NativeTreeOutput(
        feature_index=feature_index,
        threshold=threshold,
        left_child=left_child,
        right_child=right_child,
        default_left=default_left_u8.astype(np.bool_),
        split_kind=split_kind,
        category_values=category_values,
        category_mask=category_mask_u8.astype(np.bool_),
        leaf_value=leaf_value,
        node_mask=node_mask_u8.astype(np.bool_),
        leaf_mask=leaf_mask_u8.astype(np.bool_),
        node_gain=node_gain,
        node_cover=node_cover,
        capacity_exhausted=bool(cap_exhausted[0]),
    )


def agglomerative(
    x: np.ndarray,
    weights: npt.NDArray[np.float64],
    *,
    cluster_count: int,
    linkage: str,
    weight_is_f32: bool,
) -> NativeAgglomerativeOutput:
    """Run exact batched agglomerative clustering on host concrete arrays."""
    library = _load_library()
    _require_real(weights, "weights")
    if linkage not in LINKAGE_CODES:
        raise ValueError(f"Unsupported linkage {linkage!r}.")
    is_complex = np.iscomplexobj(x)
    x_real = np.ascontiguousarray(np.real(x), dtype=np.float64)
    x_imag: npt.NDArray[np.float64] | None = (
        np.ascontiguousarray(np.imag(x), dtype=np.float64) if is_complex else None
    )
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    if x_real.ndim != 3:
        raise ValueError("x must be a 3D array of shape (cases, n_samples, n_features).")
    case_count, n_samples, n_features = x_real.shape
    if w_c.shape != (case_count, n_samples):
        raise ValueError(f"weights must have shape {(case_count, n_samples)}.")
    centers_real = np.empty((case_count, cluster_count, n_features), dtype=np.float64)
    centers_imag = (
        np.empty((case_count, cluster_count, n_features), dtype=np.float64)
        if is_complex
        else None
    )
    mass = np.empty((case_count, cluster_count), dtype=np.float64)
    labels = np.empty((case_count, n_samples), dtype=np.int32)
    final_count = np.empty((case_count,), dtype=np.int32)

    status = ComputeStatus(
        library["phx_compute_ml_agglomerative"](
            case_count,
            n_samples,
            n_features,
            1 if is_complex else 0,
            1 if weight_is_f32 else 0,
            cluster_count,
            LINKAGE_CODES[linkage],
            _ptr(x_real),
            0 if x_imag is None else _ptr(x_imag),
            _ptr(w_c),
            _ptr(centers_real),
            0 if centers_imag is None else _ptr(centers_imag),
            _ptr(mass),
            _ptr(labels),
            _ptr(final_count),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_ml_agglomerative")

    centers: np.ndarray = (
        centers_real + 1j * centers_imag if centers_imag is not None else centers_real
    )
    return NativeAgglomerativeOutput(
        centers=centers,
        mass=mass,
        labels=labels,
        final_count=final_count,
    )


def dbscan(
    x: np.ndarray,
    weights: npt.NDArray[np.float64],
    *,
    radius: float,
    minimum_mass: float,
    cluster_capacity: int,
    core_capacity: int,
    weight_is_f32: bool,
) -> NativeDbscanOutput:
    """Run exact batched KD-tree + Union-Find DBSCAN / connectivity clustering."""
    library = _load_library()
    _require_real(weights, "weights")
    is_complex = np.iscomplexobj(x)
    x_real = np.ascontiguousarray(np.real(x), dtype=np.float64)
    x_imag: npt.NDArray[np.float64] | None = (
        np.ascontiguousarray(np.imag(x), dtype=np.float64) if is_complex else None
    )
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    if x_real.ndim != 3:
        raise ValueError("x must be a 3D array of shape (cases, n_samples, n_features).")
    case_count, n_samples, n_features = x_real.shape
    if w_c.shape != (case_count, n_samples):
        raise ValueError(f"weights must have shape {(case_count, n_samples)}.")

    centers_real = np.empty((case_count, cluster_capacity, n_features), dtype=np.float64)
    centers_imag = (
        np.empty((case_count, cluster_capacity, n_features), dtype=np.float64)
        if is_complex
        else None
    )
    mass = np.empty((case_count, cluster_capacity), dtype=np.float64)
    labels = np.empty((case_count, n_samples), dtype=np.int32)
    core_real = np.empty((case_count, core_capacity, n_features), dtype=np.float64)
    core_imag = (
        np.empty((case_count, core_capacity, n_features), dtype=np.float64)
        if is_complex
        else None
    )
    core_labels = np.empty((case_count, core_capacity), dtype=np.int32)
    core_active_u8 = np.empty((case_count, core_capacity), dtype=np.uint8)
    cluster_count = np.empty((case_count,), dtype=np.int32)
    core_count = np.empty((case_count,), dtype=np.int32)
    active_count = np.empty((case_count,), dtype=np.int32)

    status = ComputeStatus(
        library["phx_compute_ml_dbscan"](
            case_count,
            n_samples,
            n_features,
            1 if is_complex else 0,
            1 if weight_is_f32 else 0,
            radius,
            minimum_mass,
            cluster_capacity,
            core_capacity,
            _ptr(x_real),
            0 if x_imag is None else _ptr(x_imag),
            _ptr(w_c),
            _ptr(centers_real),
            0 if centers_imag is None else _ptr(centers_imag),
            _ptr(mass),
            _ptr(labels),
            _ptr(core_real),
            0 if core_imag is None else _ptr(core_imag),
            _ptr(core_labels),
            _ptr(core_active_u8),
            _ptr(cluster_count),
            _ptr(core_count),
            _ptr(active_count),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_ml_dbscan")

    centers: np.ndarray = (
        centers_real + 1j * centers_imag if centers_imag is not None else centers_real
    )
    core_points: np.ndarray = (
        core_real + 1j * core_imag if core_imag is not None else core_real
    )
    return NativeDbscanOutput(
        centers=centers,
        mass=mass,
        labels=labels,
        core_points=core_points,
        core_labels=core_labels,
        core_active=core_active_u8.astype(np.bool_),
        cluster_count=cluster_count,
        core_count=core_count,
        active_count=active_count,
    )


def knn_top_k(
    query: np.ndarray,
    support: np.ndarray,
    support_mask: npt.NDArray[np.bool_],
    *,
    metric: str,
    k: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Run exact batched host kNN top-k search."""
    library = _load_library()
    if metric not in METRIC_CODES:
        raise ValueError(f"Unsupported metric {metric!r}.")
    is_complex = np.iscomplexobj(query) or np.iscomplexobj(support)
    q_real = np.ascontiguousarray(np.real(query), dtype=np.float64)
    q_imag = (
        np.ascontiguousarray(np.imag(query), dtype=np.float64) if is_complex else None
    )
    s_real = np.ascontiguousarray(np.real(support), dtype=np.float64)
    s_imag = (
        np.ascontiguousarray(np.imag(support), dtype=np.float64) if is_complex else None
    )
    mask_u8 = np.ascontiguousarray(support_mask, dtype=np.uint8)
    if q_real.ndim != 3 or s_real.ndim != 3:
        raise ValueError(
            "query and support must be 3D arrays of shape (cases, count, n_features)."
        )
    case_count, n_queries, n_features = q_real.shape
    if s_real.shape[0] != case_count or s_real.shape[2] != n_features:
        raise ValueError("support case count and feature width must match query.")
    n_support = s_real.shape[1]
    if mask_u8.shape != (case_count, n_support):
        raise ValueError(f"support_mask must have shape {(case_count, n_support)}.")

    indices = np.empty((case_count, n_queries, k), dtype=np.int32)
    distances = np.empty((case_count, n_queries, k), dtype=np.float64)

    status = ComputeStatus(
        library["phx_compute_ml_knn_top_k"](
            case_count,
            n_queries,
            n_support,
            n_features,
            1 if is_complex else 0,
            METRIC_CODES[metric],
            k,
            _ptr(q_real),
            0 if q_imag is None else _ptr(q_imag),
            _ptr(s_real),
            0 if s_imag is None else _ptr(s_imag),
            _ptr(mask_u8),
            _ptr(indices),
            _ptr(distances),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_ml_knn_top_k")
    return indices, distances


def radius_sum(
    query: np.ndarray,
    support: np.ndarray,
    support_mask: npt.NDArray[np.bool_],
    support_weight: npt.NDArray[np.float64],
    values: np.ndarray,
    radii: npt.NDArray[np.float64],
    *,
    metric: str,
) -> tuple[np.ndarray, npt.NDArray[np.float64]]:
    """Run exact batched host radius weighted sum over support values."""
    library = _load_library()
    _require_real(support_weight, "support_weight")
    _require_real(radii, "radii")
    if metric not in METRIC_CODES:
        raise ValueError(f"Unsupported metric {metric!r}.")
    q_complex = np.iscomplexobj(query) or np.iscomplexobj(support)
    v_complex = np.iscomplexobj(values)
    q_real = np.ascontiguousarray(np.real(query), dtype=np.float64)
    q_imag = np.ascontiguousarray(np.imag(query), dtype=np.float64) if q_complex else None
    s_real = np.ascontiguousarray(np.real(support), dtype=np.float64)
    s_imag = (
        np.ascontiguousarray(np.imag(support), dtype=np.float64) if q_complex else None
    )
    mask_u8 = np.ascontiguousarray(support_mask, dtype=np.uint8)
    w_c = np.ascontiguousarray(support_weight, dtype=np.float64)
    v_real = np.ascontiguousarray(np.real(values), dtype=np.float64)
    v_imag = (
        np.ascontiguousarray(np.imag(values), dtype=np.float64) if v_complex else None
    )
    r_c = np.ascontiguousarray(radii, dtype=np.float64)

    if q_real.ndim != 3 or s_real.ndim != 3 or v_real.ndim != 3:
        raise ValueError("query, support, and values must be 3D arrays.")
    case_count, n_queries, n_features = q_real.shape
    if s_real.shape[0] != case_count or s_real.shape[2] != n_features:
        raise ValueError("support case count and feature width must match query.")
    n_support = s_real.shape[1]
    if v_real.shape[:2] != (case_count, n_support):
        raise ValueError("values leading axes must match (cases, n_support).")
    if mask_u8.shape != (case_count, n_support):
        raise ValueError(f"support_mask must have shape {(case_count, n_support)}.")
    if w_c.shape != (case_count, n_support):
        raise ValueError(f"support_weight must have shape {(case_count, n_support)}.")
    if r_c.shape != (case_count,):
        raise ValueError(f"radii must have shape {(case_count,)}.")
    n_channels = v_real.shape[2]

    num_real = np.empty((case_count, n_queries, n_channels), dtype=np.float64)
    num_imag = (
        np.empty((case_count, n_queries, n_channels), dtype=np.float64)
        if v_complex
        else None
    )
    den = np.empty((case_count, n_queries), dtype=np.float64)

    status = ComputeStatus(
        library["phx_compute_ml_radius_sum"](
            case_count,
            n_queries,
            n_support,
            n_features,
            n_channels,
            1 if q_complex else 0,
            1 if v_complex else 0,
            METRIC_CODES[metric],
            _ptr(r_c),
            _ptr(q_real),
            0 if q_imag is None else _ptr(q_imag),
            _ptr(s_real),
            0 if s_imag is None else _ptr(s_imag),
            _ptr(mask_u8),
            _ptr(w_c),
            _ptr(v_real),
            0 if v_imag is None else _ptr(v_imag),
            _ptr(num_real),
            0 if num_imag is None else _ptr(num_imag),
            _ptr(den),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_ml_radius_sum")

    numerator: np.ndarray = num_real + 1j * num_imag if num_imag is not None else num_real
    return numerator, den


__all__ = [
    "LINKAGE_CODES",
    "METRIC_CODES",
    "NativeAgglomerativeOutput",
    "NativeDbscanOutput",
    "NativeTreeOutput",
    "agglomerative",
    "build_tree",
    "dbscan",
    "is_concrete_cpu",
    "knn_top_k",
    "ml_compute_available",
    "radius_sum",
]
