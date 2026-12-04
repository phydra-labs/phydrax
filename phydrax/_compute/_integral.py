#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 3 BEM 3D Galerkin and H²/BBFMM/ACA assembly."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from enum import IntEnum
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
_AcaEvalCallback = ctypes.CFUNCTYPE(_I32, _P, _I64, _P)


class BemKernelKind(IntEnum):
    """Scalar 3D BEM fundamental-solution kernels in ``phx_domain_bem.h``."""

    LAPLACE_SINGLE = 0
    LAPLACE_DOUBLE = 1
    MODIFIED_HELMHOLTZ_SINGLE = 2
    MODIFIED_HELMHOLTZ_DOUBLE = 3
    HELMHOLTZ_SINGLE = 4
    HELMHOLTZ_DOUBLE = 5


class BemDuffyAdjacency(IntEnum):
    """Singular 4D Sauter-Schwab / Duffy pair adjacency kinds."""

    COINCIDENT = 0
    SHARED_EDGE = 1
    SHARED_VERTEX = 2


class BemFailureCode(IntEnum):
    """Canonical BEM 3D surface-pair refusal codes."""

    NONE = 0
    EXCEPTION_CAPACITY = 1
    PREPARATION_BYTES = 2
    RESIDENT_BYTES = 3
    SINGULAR_POINT_COINCIDENT = 4
    SINGULAR_POINT_SHARED_EDGE = 5
    SINGULAR_POINT_SHARED_VERTEX = 6
    SINGULAR_POINT_NEAR = 7
    SINGULAR_POINT_REGULAR = 8
    TOLERANCE_COINCIDENT = 9
    TOLERANCE_SHARED_EDGE = 10
    TOLERANCE_SHARED_VERTEX = 11
    NEAR_SUBDIVISION_DEPTH = 12
    TOLERANCE_REGULAR = 13


class H2AdmissibilityKind(IntEnum):
    """Dual-tree admissibility criterion for H² block partition."""

    SPHERE = 0
    BOX = 1


class _BemSurfacePairsSummary(ctypes.Structure):
    """Mirror of ``struct phx_bem_surface_pairs_summary``."""

    _fields_ = (
        ("exception_count", _I64),
        ("regular_point_count", _I64),
        ("is_complex", _I32),
        ("failure_code", _I32),
        ("counts", _I64 * 5),
        ("maximum_errors", _F64 * 5),
        ("maximum_tolerances", _F64 * 5),
        ("evaluations", _I64 * 5),
        ("class_workspace_bytes", _I64 * 5),
        ("preparation_workspace_bytes", _I64),
        ("resident_bytes", _I64),
    )


class _H2KdTreeSummary(ctypes.Structure):
    """Mirror of ``struct phx_h2_kdtree_summary``."""

    _fields_ = (
        ("cluster_count", _I64),
        ("point_count", _I64),
        ("dim", _I32),
        ("max_depth", _I32),
        ("root_index", _I32),
    )


class _H2BlockPartitionSummary(ctypes.Structure):
    """Mirror of ``struct phx_h2_block_partition_summary``."""

    _fields_ = (
        ("far_count", _I64),
        ("near_count", _I64),
    )


class _AcaSummary(ctypes.Structure):
    """Mirror of ``struct phx_aca_summary``."""

    _fields_ = (
        ("rank", _I64),
        ("aca_rank", _I64),
        ("row_evaluations", _I64),
        ("column_evaluations", _I64),
        ("estimated_relative_error", _F64),
        ("converged", _I32),
        ("is_complex", _I32),
    )


class _H2ExtendedSparseSummary(ctypes.Structure):
    """Mirror of ``struct phx_h2_extended_sparse_summary``."""

    _fields_ = (
        ("extended_size", _I64),
        ("nnz", _I64),
        ("is_complex", _I32),
    )


_INTEGRAL_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_bem_duffy_rule": (
        _I32,
        (_I32, _I32, _I64, ctypes.POINTER(_I64), _P, _P, _P),
    ),
    "phx_compute_bem_prepare_surface_pairs_3d": (
        _I32,
        (
            _I64,
            _P,
            _I64,
            _P,
            _I32,
            _F64,
            _I32,
            _I32,
            _I32,
            _F64,
            _I32,
            _F64,
            _F64,
            _I64,
            _I64,
            _I64,
            _I32,
            _I32,
            ctypes.POINTER(_BemSurfacePairsSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_bem_surface_pairs_copy": (
        _I32,
        (_P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_bem_surface_pairs_free": (None, (_P,)),
    "phx_compute_h2_kdtree_build": (
        _I32,
        (
            _I64,
            _I32,
            _P,
            _I64,
            _P,
            _I32,
            _I32,
            ctypes.POINTER(_H2KdTreeSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_h2_kdtree_copy": (
        _I32,
        (_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_h2_kdtree_free": (None, (_P,)),
    "phx_compute_h2_block_partition": (
        _I32,
        (
            _I32,
            _I32,
            _F64,
            _I64,
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_H2BlockPartitionSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_h2_block_partition_copy": (
        _I32,
        (_P, _P, _P, _P, _P),
    ),
    "phx_compute_h2_block_partition_free": (None, (_P,)),
    "phx_compute_h2_chebyshev_pack": (
        _I32,
        (
            _I32,
            _I32,
            _I64,
            _P,
            _I64,
            _P,
            _P,
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_compute_aca_partial": (
        _I32,
        (
            _I64,
            _I64,
            _I32,
            _F64,
            _I64,
            _I32,
            _P,
            _AcaEvalCallback,
            _AcaEvalCallback,
            _P,
            ctypes.POINTER(_AcaSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_aca_bem_galerkin_block": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _I32,
            _I64,
            _P,
            _I64,
            _P,
            _F64,
            _I64,
            _I32,
            ctypes.POINTER(_AcaSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_aca_copy": (
        _I32,
        (_P, _P, _P, _P),
    ),
    "phx_compute_aca_free": (None, (_P,)),
    "phx_compute_h2_extended_sparse_assemble": (
        _I32,
        (
            _I64,
            _I64,
            _I32,
            _I32,
            _F64,
            _F64,
            _F64,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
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
            ctypes.POINTER(_H2ExtendedSparseSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_coo_merge_csr": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _F64,
            _I32,
            ctypes.POINTER(_H2ExtendedSparseSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_h2_extended_sparse_copy": (
        _I32,
        (_P, _P, _P, _P, _P),
    ),
    "phx_compute_h2_extended_sparse_free": (None, (_P,)),
}

register_signatures(_INTEGRAL_SIGNATURES)


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


def _require_real(array: np.ndarray, name: str, /) -> None:
    if np.iscomplexobj(array):
        raise TypeError(f"{name} must be a real-valued array, not complex.")


def _default_parallelism() -> int:
    cpus = os.cpu_count() or 1
    return min(4, max(1, cpus))


def integral_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the BEM/H² ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _ = library["phx_compute_bem_prepare_surface_pairs_3d"]
        _ = library["phx_compute_h2_extended_sparse_assemble"]
    except ComputeUnavailableError:
        return False
    return True


class BemSurfacePairsOutput(NamedTuple):
    """Native 3D BEM surface-pair classification and quadrature output."""

    exception_keys: npt.NDArray[np.int64]
    targets: npt.NDArray[np.int32]
    sources: npt.NDArray[np.int32]
    classes: npt.NDArray[np.int32]
    values: npt.NDArray[np.float64] | npt.NDArray[np.complex128]
    regular_points: npt.NDArray[np.float64]
    regular_weights: npt.NDArray[np.float64]
    counts: tuple[int, int, int, int, int]
    maximum_errors: npt.NDArray[np.float64]
    maximum_tolerances: npt.NDArray[np.float64]
    evaluations: npt.NDArray[np.int64]
    class_workspace_bytes: tuple[int, int, int, int, int]
    preparation_workspace_bytes: int
    resident_bytes: int


class H2KdTreeOutput(NamedTuple):
    """Native host KD-tree cluster hierarchy output."""

    permutation: npt.NDArray[np.int32]
    index_offsets: npt.NDArray[np.int64]
    index_counts: npt.NDArray[np.int64]
    centers: npt.NDArray[np.float64]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    diameters: npt.NDArray[np.float64]
    basis_scales: npt.NDArray[np.float64]
    depths: npt.NDArray[np.int32]
    parents: npt.NDArray[np.int32]
    left_children: npt.NDArray[np.int32]
    right_children: npt.NDArray[np.int32]
    root_index: int
    max_depth: int


class AcaNativeOutput(NamedTuple):
    """Native host partially-pivoted ACA result."""

    left_factor: npt.NDArray[np.float64] | npt.NDArray[np.complex128]
    right_factor: npt.NDArray[np.float64] | npt.NDArray[np.complex128]
    singular_values: npt.NDArray[np.float64]
    rank: int
    aca_rank: int
    row_evaluations: int
    column_evaluations: int
    estimated_relative_error: float
    converged: bool


class ExtendedSparseOutput(NamedTuple):
    """Native CSR + sorted COO extended sparse matrix output."""

    indptr: npt.NDArray[np.int64]
    rows: npt.NDArray[np.int32]
    cols: npt.NDArray[np.int32]
    vals: npt.NDArray[np.float64] | npt.NDArray[np.complex128]
    extended_size: int
    nnz: int


_BEM_FAILURE_MESSAGES: dict[BemFailureCode, str] = {
    BemFailureCode.EXCEPTION_CAPACITY: (
        "[exception-capacity] Surface pair exceptions exceed max_exception_pairs."
    ),
    BemFailureCode.PREPARATION_BYTES: (
        "[preparation-bytes] Surface pair preparation exceeds its workspace-byte budget."
    ),
    BemFailureCode.RESIDENT_BYTES: (
        "[resident-bytes] Surface pair state exceeds its resident-byte budget."
    ),
    BemFailureCode.SINGULAR_POINT_COINCIDENT: (
        "[quadrature-coincident] Transformed Galerkin quadrature produced a singular point."
    ),
    BemFailureCode.SINGULAR_POINT_SHARED_EDGE: (
        "[quadrature-shared-edge] Transformed Galerkin quadrature produced a singular point."
    ),
    BemFailureCode.SINGULAR_POINT_SHARED_VERTEX: (
        "[quadrature-shared-vertex] Transformed Galerkin quadrature produced a singular point."
    ),
    BemFailureCode.SINGULAR_POINT_NEAR: (
        "[quadrature-near] Regular Galerkin quadrature encountered a singular point."
    ),
    BemFailureCode.SINGULAR_POINT_REGULAR: (
        "[quadrature-regular] Regular Galerkin quadrature encountered a singular point."
    ),
    BemFailureCode.TOLERANCE_COINCIDENT: (
        "[quadrature-coincident] coincident quadrature exceeds its tolerance."
    ),
    BemFailureCode.TOLERANCE_SHARED_EDGE: (
        "[quadrature-shared-edge] shared-edge quadrature exceeds its tolerance."
    ),
    BemFailureCode.TOLERANCE_SHARED_VERTEX: (
        "[quadrature-shared-vertex] shared-vertex quadrature exceeds its tolerance."
    ),
    BemFailureCode.NEAR_SUBDIVISION_DEPTH: (
        "[quadrature-near] Near-pair quadrature exhausted its subdivision capacity."
    ),
    BemFailureCode.TOLERANCE_REGULAR: (
        "[quadrature-regular] Regular-pair quadrature exceeds its tolerance."
    ),
}


def bem_duffy_rule(
    order: int,
    adjacency: BemDuffyAdjacency,
    /,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate a 4D Sauter-Schwab / Duffy quadrature rule natively."""
    library = _load_library()
    fn = library["phx_compute_bem_duffy_rule"]
    out_count = _I64(0)
    status = ComputeStatus(fn(order, int(adjacency), 0, ctypes.byref(out_count), 0, 0, 0))
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_bem_duffy_rule")
    count = out_count.value
    test_pts = np.empty((count, 2), dtype=np.float64)
    trial_pts = np.empty((count, 2), dtype=np.float64)
    weights = np.empty((count,), dtype=np.float64)
    fill_status = ComputeStatus(
        fn(
            order,
            int(adjacency),
            count,
            ctypes.byref(out_count),
            _ptr(test_pts),
            _ptr(trial_pts),
            _ptr(weights),
        )
    )
    if fill_status is not ComputeStatus.OK:
        _raise_for_call(fill_status, "phx_compute_bem_duffy_rule")
    return test_pts, trial_pts, weights


def bem_prepare_surface_pairs_3d(
    vertices: npt.NDArray[np.float64],
    faces: npt.NDArray[np.int32],
    /,
    *,
    kernel_kind: BemKernelKind = BemKernelKind.LAPLACE_SINGLE,
    kernel_parameter: float = 0.0,
    regular_order: int,
    singular_order: int,
    near_order: int,
    near_ratio: float,
    near_max_depth: int,
    absolute_tolerance: float,
    relative_tolerance: float,
    max_exception_pairs: int,
    max_preparation_workspace_bytes: int = 0,
    max_resident_bytes: int = 0,
    verify_regular_pairs: bool = True,
    parallelism: int | None = None,
) -> BemSurfacePairsOutput:
    """Classify and integrate 3D triangular surface pairs via native C++ BVH + Duffy."""
    library = _load_library()
    _require_real(vertices, "vertices")
    verts_c = np.ascontiguousarray(vertices, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int32)
    if verts_c.ndim != 2 or verts_c.shape[1] != 3:
        raise ValueError("vertices must have shape (num_vertices, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (num_faces, 3).")
    workers = _default_parallelism() if parallelism is None else parallelism
    summary = _BemSurfacePairsSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_bem_prepare_surface_pairs_3d"](
            verts_c.shape[0],
            _ptr(verts_c),
            faces_c.shape[0],
            _ptr(faces_c),
            int(kernel_kind),
            kernel_parameter,
            regular_order,
            singular_order,
            near_order,
            near_ratio,
            near_max_depth,
            absolute_tolerance,
            relative_tolerance,
            max_exception_pairs,
            max_preparation_workspace_bytes,
            max_resident_bytes,
            1 if verify_regular_pairs else 0,
            workers,
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if status is not ComputeStatus.OK:
        failure = BemFailureCode(summary.failure_code)
        message = _BEM_FAILURE_MESSAGES.get(failure)
        if message is not None:
            raise ValueError(message)
        _raise_for_call(status, "phx_compute_bem_prepare_surface_pairs_3d")

    try:
        exc_count = summary.exception_count
        reg_pts_count = summary.regular_point_count
        face_count = faces_c.shape[0]
        is_complex = bool(summary.is_complex)
        keys = np.empty((exc_count,), dtype=np.int64)
        targets = np.empty((exc_count,), dtype=np.int32)
        sources = np.empty((exc_count,), dtype=np.int32)
        classes = np.empty((exc_count,), dtype=np.int32)
        values: npt.NDArray[np.float64] | npt.NDArray[np.complex128] = (
            np.empty((exc_count,), dtype=np.complex128)
            if is_complex
            else np.empty((exc_count,), dtype=np.float64)
        )
        regular_points = np.empty((face_count, reg_pts_count, 3), dtype=np.float64)
        regular_weights = np.empty((face_count, reg_pts_count), dtype=np.float64)
        copy_status = ComputeStatus(
            library["phx_compute_bem_surface_pairs_copy"](
                handle,
                _ptr(keys),
                _ptr(targets),
                _ptr(sources),
                _ptr(classes),
                _ptr(values),
                _ptr(regular_points),
                _ptr(regular_weights),
            )
        )
        if copy_status is not ComputeStatus.OK:
            _raise_for_call(copy_status, "phx_compute_bem_surface_pairs_copy")
        return BemSurfacePairsOutput(
            exception_keys=keys,
            targets=targets,
            sources=sources,
            classes=classes,
            values=values,
            regular_points=regular_points,
            regular_weights=regular_weights,
            counts=(
                int(summary.counts[0]),
                int(summary.counts[1]),
                int(summary.counts[2]),
                int(summary.counts[3]),
                int(summary.counts[4]),
            ),
            maximum_errors=np.asarray(list(summary.maximum_errors), dtype=np.float64),
            maximum_tolerances=np.asarray(
                list(summary.maximum_tolerances), dtype=np.float64
            ),
            evaluations=np.asarray(list(summary.evaluations), dtype=np.int64),
            class_workspace_bytes=(
                int(summary.class_workspace_bytes[0]),
                int(summary.class_workspace_bytes[1]),
                int(summary.class_workspace_bytes[2]),
                int(summary.class_workspace_bytes[3]),
                int(summary.class_workspace_bytes[4]),
            ),
            preparation_workspace_bytes=summary.preparation_workspace_bytes,
            resident_bytes=summary.resident_bytes,
        )
    finally:
        if handle.value:
            library["phx_compute_bem_surface_pairs_free"](handle)


def h2_kdtree_build(
    points: npt.NDArray[np.float64],
    /,
    *,
    regular_points: npt.NDArray[np.float64] | None = None,
    leaf_size: int,
    maximum_depth: int,
    depth_error_message: str = "Fast BEM cluster tree exceeded maximum_depth.",
) -> H2KdTreeOutput:
    """Build a deterministic host KD-tree via longest-axis lexsort split."""
    library = _load_library()
    _require_real(points, "points")
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    if pts_c.ndim != 2:
        raise ValueError("points must have shape (num_points, dim).")
    n_pts, dim = pts_c.shape
    reg_c: npt.NDArray[np.float64] | None = None
    if regular_points is not None:
        _require_real(regular_points, "regular_points")
        reg_c = np.ascontiguousarray(regular_points, dtype=np.float64)
        if reg_c.ndim != 3 or reg_c.shape[0] != n_pts or reg_c.shape[2] != dim:
            raise ValueError(
                "regular_points must have shape (num_points, quad_count, dim)."
            )
    quad_count = 0 if reg_c is None else reg_c.shape[1]
    summary = _H2KdTreeSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_h2_kdtree_build"](
            n_pts,
            dim,
            _ptr(pts_c),
            quad_count,
            0 if reg_c is None else _ptr(reg_c),
            leaf_size,
            maximum_depth,
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if status is ComputeStatus.CAPACITY_EXCEEDED:
        raise ValueError(depth_error_message)
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_h2_kdtree_build")

    try:
        cc = summary.cluster_count
        perm = np.empty((n_pts,), dtype=np.int32)
        offsets = np.empty((cc,), dtype=np.int64)
        counts = np.empty((cc,), dtype=np.int64)
        centers = np.empty((cc, dim), dtype=np.float64)
        lower = np.empty((cc, dim), dtype=np.float64)
        upper = np.empty((cc, dim), dtype=np.float64)
        diameters = np.empty((cc,), dtype=np.float64)
        basis_scales = np.empty((cc,), dtype=np.float64)
        depths = np.empty((cc,), dtype=np.int32)
        parents = np.empty((cc,), dtype=np.int32)
        left_children = np.empty((cc,), dtype=np.int32)
        right_children = np.empty((cc,), dtype=np.int32)
        copy_status = ComputeStatus(
            library["phx_compute_h2_kdtree_copy"](
                handle,
                _ptr(perm),
                _ptr(offsets),
                _ptr(counts),
                _ptr(centers),
                _ptr(lower),
                _ptr(upper),
                _ptr(diameters),
                _ptr(basis_scales),
                _ptr(depths),
                _ptr(parents),
                _ptr(left_children),
                _ptr(right_children),
            )
        )
        if copy_status is not ComputeStatus.OK:
            _raise_for_call(copy_status, "phx_compute_h2_kdtree_copy")
        return H2KdTreeOutput(
            permutation=perm,
            index_offsets=offsets,
            index_counts=counts,
            centers=centers,
            lower=lower,
            upper=upper,
            diameters=diameters,
            basis_scales=basis_scales,
            depths=depths,
            parents=parents,
            left_children=left_children,
            right_children=right_children,
            root_index=summary.root_index,
            max_depth=summary.max_depth,
        )
    finally:
        if handle.value:
            library["phx_compute_h2_kdtree_free"](handle)


def h2_block_partition(
    *,
    dim: int,
    admissibility_kind: H2AdmissibilityKind,
    admissibility: float,
    maximum_blocks: int,
    target_root: int,
    target_centers: npt.NDArray[np.float64] | None,
    target_lower: npt.NDArray[np.float64] | None,
    target_upper: npt.NDArray[np.float64] | None,
    target_diameters: npt.NDArray[np.float64],
    target_child_offsets: npt.NDArray[np.int64],
    target_children: npt.NDArray[np.int32],
    source_root: int,
    source_centers: npt.NDArray[np.float64] | None,
    source_lower: npt.NDArray[np.float64] | None,
    source_upper: npt.NDArray[np.float64] | None,
    source_diameters: npt.NDArray[np.float64],
    source_child_offsets: npt.NDArray[np.int64],
    source_children: npt.NDArray[np.int32],
    capacity_error_message: str = "Block tree exceeded maximum_blocks.",
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
]:
    """Run deterministic dual-tree preorder block partition natively."""
    library = _load_library()
    _require_real(target_diameters, "target_diameters")
    _require_real(source_diameters, "source_diameters")
    t_diam = np.ascontiguousarray(target_diameters, dtype=np.float64)
    s_diam = np.ascontiguousarray(source_diameters, dtype=np.float64)
    t_off = np.ascontiguousarray(target_child_offsets, dtype=np.int64)
    s_off = np.ascontiguousarray(source_child_offsets, dtype=np.int64)
    t_ch = np.ascontiguousarray(target_children, dtype=np.int32)
    s_ch = np.ascontiguousarray(source_children, dtype=np.int32)
    if t_diam.ndim != 1 or s_diam.ndim != 1:
        raise ValueError("target_diameters and source_diameters must be 1D arrays.")
    t_count = t_diam.shape[0]
    s_count = s_diam.shape[0]
    if t_off.shape != (t_count + 1,) or s_off.shape != (s_count + 1,):
        raise ValueError("child offsets must have shape (cluster_count + 1,).")
    if t_ch.ndim != 1 or s_ch.ndim != 1:
        raise ValueError("target_children and source_children must be 1D arrays.")
    if int(t_off[-1]) > t_ch.size or int(s_off[-1]) > s_ch.size:
        raise ValueError("child offsets exceed child index array length.")
    t_cen: npt.NDArray[np.float64] | None = None
    if target_centers is not None:
        _require_real(target_centers, "target_centers")
        t_cen = np.ascontiguousarray(target_centers, dtype=np.float64)
        if t_cen.shape != (t_count, dim):
            raise ValueError("target_centers must have shape (target_count, dim).")
    s_cen: npt.NDArray[np.float64] | None = None
    if source_centers is not None:
        _require_real(source_centers, "source_centers")
        s_cen = np.ascontiguousarray(source_centers, dtype=np.float64)
        if s_cen.shape != (s_count, dim):
            raise ValueError("source_centers must have shape (source_count, dim).")
    t_lo: npt.NDArray[np.float64] | None = None
    if target_lower is not None:
        _require_real(target_lower, "target_lower")
        t_lo = np.ascontiguousarray(target_lower, dtype=np.float64)
        if t_lo.shape != (t_count, dim):
            raise ValueError("target_lower must have shape (target_count, dim).")
    t_hi: npt.NDArray[np.float64] | None = None
    if target_upper is not None:
        _require_real(target_upper, "target_upper")
        t_hi = np.ascontiguousarray(target_upper, dtype=np.float64)
        if t_hi.shape != (t_count, dim):
            raise ValueError("target_upper must have shape (target_count, dim).")
    s_lo: npt.NDArray[np.float64] | None = None
    if source_lower is not None:
        _require_real(source_lower, "source_lower")
        s_lo = np.ascontiguousarray(source_lower, dtype=np.float64)
        if s_lo.shape != (s_count, dim):
            raise ValueError("source_lower must have shape (source_count, dim).")
    s_hi: npt.NDArray[np.float64] | None = None
    if source_upper is not None:
        _require_real(source_upper, "source_upper")
        s_hi = np.ascontiguousarray(source_upper, dtype=np.float64)
        if s_hi.shape != (s_count, dim):
            raise ValueError("source_upper must have shape (source_count, dim).")

    summary = _H2BlockPartitionSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_h2_block_partition"](
            dim,
            int(admissibility_kind),
            admissibility,
            maximum_blocks,
            t_diam.shape[0],
            target_root,
            0 if t_cen is None else _ptr(t_cen),
            0 if t_lo is None else _ptr(t_lo),
            0 if t_hi is None else _ptr(t_hi),
            _ptr(t_diam),
            _ptr(t_off),
            _ptr(t_ch),
            s_diam.shape[0],
            source_root,
            0 if s_cen is None else _ptr(s_cen),
            0 if s_lo is None else _ptr(s_lo),
            0 if s_hi is None else _ptr(s_hi),
            _ptr(s_diam),
            _ptr(s_off),
            _ptr(s_ch),
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if status is ComputeStatus.CAPACITY_EXCEEDED:
        raise ValueError(capacity_error_message)
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_h2_block_partition")

    try:
        fc = summary.far_count
        nc = summary.near_count
        far_t = np.empty((fc,), dtype=np.int32)
        far_s = np.empty((fc,), dtype=np.int32)
        near_t = np.empty((nc,), dtype=np.int32)
        near_s = np.empty((nc,), dtype=np.int32)
        copy_status = ComputeStatus(
            library["phx_compute_h2_block_partition_copy"](
                handle, _ptr(far_t), _ptr(far_s), _ptr(near_t), _ptr(near_s)
            )
        )
        if copy_status is not ComputeStatus.OK:
            _raise_for_call(copy_status, "phx_compute_h2_block_partition_copy")
        return far_t, far_s, near_t, near_s
    finally:
        if handle.value:
            library["phx_compute_h2_block_partition_free"](handle)


def h2_chebyshev_pack(
    *,
    order: int,
    points: npt.NDArray[np.float64],
    cluster_lower: npt.NDArray[np.float64],
    cluster_upper: npt.NDArray[np.float64],
    leaf_cluster_ids: npt.NDArray[np.int32],
    leaf_sizes: npt.NDArray[np.int32],
    leaf_point_indices: npt.NDArray[np.int32],
    edge_children: npt.NDArray[np.int32],
    edge_parents: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Pack Chebyshev Lagrange leaf bases and child-to-parent transfer matrices."""
    library = _load_library()
    _require_real(points, "points")
    _require_real(cluster_lower, "cluster_lower")
    _require_real(cluster_upper, "cluster_upper")
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    lo_c = np.ascontiguousarray(cluster_lower, dtype=np.float64)
    hi_c = np.ascontiguousarray(cluster_upper, dtype=np.float64)
    l_ids = np.ascontiguousarray(leaf_cluster_ids, dtype=np.int32)
    l_sz = np.ascontiguousarray(leaf_sizes, dtype=np.int32)
    l_pts = np.ascontiguousarray(leaf_point_indices, dtype=np.int32)
    e_ch = np.ascontiguousarray(edge_children, dtype=np.int32)
    e_pa = np.ascontiguousarray(edge_parents, dtype=np.int32)
    if pts_c.ndim != 2:
        raise ValueError("points must have shape (point_count, dim).")
    n_pts, dim = pts_c.shape
    if dim < 1 or dim > 3 or order <= 0:
        raise ValueError("dim must be in [1, 3] and order must be positive.")
    if lo_c.ndim != 2 or hi_c.shape != lo_c.shape or lo_c.shape[1] != dim:
        raise ValueError(
            "cluster_lower and cluster_upper must have shape (cluster_count, dim)."
        )
    if l_pts.ndim != 2:
        raise ValueError("leaf_point_indices must have shape (leaf_count, max_leaf).")
    leaf_count, max_leaf = l_pts.shape
    if l_ids.shape != (leaf_count,) or l_sz.shape != (leaf_count,):
        raise ValueError("leaf_cluster_ids and leaf_sizes must have shape (leaf_count,).")
    if e_ch.ndim != 1 or e_pa.shape != e_ch.shape:
        raise ValueError(
            "edge_children and edge_parents must be 1D arrays of equal length."
        )
    k_nodes = order**dim
    edge_count = e_ch.shape[0]
    out_leaf_bases = np.empty((leaf_count, max_leaf, k_nodes), dtype=np.float64)
    out_transfers = np.empty((edge_count, k_nodes, k_nodes), dtype=np.float64)
    status = ComputeStatus(
        library["phx_compute_h2_chebyshev_pack"](
            dim,
            order,
            n_pts,
            _ptr(pts_c),
            lo_c.shape[0],
            _ptr(lo_c),
            _ptr(hi_c),
            leaf_count,
            max_leaf,
            _ptr(l_ids),
            _ptr(l_sz),
            _ptr(l_pts),
            edge_count,
            _ptr(e_ch),
            _ptr(e_pa),
            _ptr(out_leaf_bases),
            _ptr(out_transfers),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_h2_chebyshev_pack")
    return out_leaf_bases, out_transfers


def _copy_aca_result(
    library: Any,
    handle: _P,
    summary: _AcaSummary,
    rows: int,
    cols: int,
    /,
) -> AcaNativeOutput:
    rank = summary.rank
    is_complex = bool(summary.is_complex)
    left: npt.NDArray[np.float64] | npt.NDArray[np.complex128] = (
        np.empty((rows, rank), dtype=np.complex128)
        if is_complex
        else np.empty((rows, rank), dtype=np.float64)
    )
    right: npt.NDArray[np.float64] | npt.NDArray[np.complex128] = (
        np.empty((cols, rank), dtype=np.complex128)
        if is_complex
        else np.empty((cols, rank), dtype=np.float64)
    )
    sv = np.empty((rank,), dtype=np.float64)
    if rank > 0:
        copy_status = ComputeStatus(
            library["phx_compute_aca_copy"](handle, _ptr(left), _ptr(right), _ptr(sv))
        )
        if copy_status is not ComputeStatus.OK:
            _raise_for_call(copy_status, "phx_compute_aca_copy")
    return AcaNativeOutput(
        left_factor=left,
        right_factor=right,
        singular_values=sv,
        rank=rank,
        aca_rank=summary.aca_rank,
        row_evaluations=summary.row_evaluations,
        column_evaluations=summary.column_evaluations,
        estimated_relative_error=summary.estimated_relative_error,
        converged=bool(summary.converged),
    )


def aca_partial(
    rows: int,
    cols: int,
    evaluate_row: Callable[[int], Any],
    evaluate_column: Callable[[int], Any],
    /,
    *,
    is_complex: bool,
    tolerance: float,
    maximum_rank: int,
    recompress: bool,
    initial_row0: np.ndarray | None = None,
) -> AcaNativeOutput:
    """Execute host partially-pivoted ACA with optional QR/SVD recompression."""
    library = _load_library()
    work_dtype = np.dtype(np.complex128 if is_complex else np.float64)
    row_bytes = cols * work_dtype.itemsize
    col_bytes = rows * work_dtype.itemsize
    row0_c: np.ndarray | None = None
    if initial_row0 is not None:
        if not is_complex:
            _require_real(initial_row0, "initial_row0")
        row0_c = np.ascontiguousarray(initial_row0, dtype=work_dtype)
        if row0_c.shape != (cols,):
            raise ValueError("initial_row0 must have shape (cols,).")
    callback_error: list[BaseException] = []

    def row_cb(_ctx: object, index: int, out_ptr: int) -> int:
        try:
            raw_in = np.asarray(evaluate_row(index))
            if not is_complex and np.iscomplexobj(raw_in):
                raise TypeError("Real ACA row evaluation returned complex data.")
            raw = np.ascontiguousarray(raw_in, dtype=work_dtype)
            if raw.shape != (cols,) or not np.all(np.isfinite(raw)):
                raise ValueError(
                    "ACA row evaluation returned invalid or non-finite data."
                )
            ctypes.memmove(out_ptr, raw.ctypes.data, row_bytes)
            return int(ComputeStatus.OK)
        except BaseException as exc:
            if not callback_error:
                callback_error.append(exc)
            return int(ComputeStatus.INTERNAL_ERROR)

    def col_cb(_ctx: object, index: int, out_ptr: int) -> int:
        try:
            raw_in = np.asarray(evaluate_column(index))
            if not is_complex and np.iscomplexobj(raw_in):
                raise TypeError("Real ACA column evaluation returned complex data.")
            raw = np.ascontiguousarray(raw_in, dtype=work_dtype)
            if raw.shape != (rows,) or not np.all(np.isfinite(raw)):
                raise ValueError(
                    "ACA column evaluation returned invalid or non-finite data."
                )
            ctypes.memmove(out_ptr, raw.ctypes.data, col_bytes)
            return int(ComputeStatus.OK)
        except BaseException as exc:
            if not callback_error:
                callback_error.append(exc)
            return int(ComputeStatus.INTERNAL_ERROR)

    native_row_cb = _AcaEvalCallback(row_cb)
    native_col_cb = _AcaEvalCallback(col_cb)
    summary = _AcaSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_aca_partial"](
            rows,
            cols,
            1 if is_complex else 0,
            tolerance,
            maximum_rank,
            1 if recompress else 0,
            0 if row0_c is None else _ptr(row0_c),
            native_row_cb,
            native_col_cb,
            0,
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if callback_error:
        if handle.value:
            library["phx_compute_aca_free"](handle)
        raise callback_error[0]
    if status is not ComputeStatus.OK:
        if handle.value:
            library["phx_compute_aca_free"](handle)
        _raise_for_call(status, "phx_compute_aca_partial")

    try:
        return _copy_aca_result(library, handle, summary, rows, cols)
    finally:
        if handle.value:
            library["phx_compute_aca_free"](handle)


def aca_bem_galerkin_block(
    *,
    regular_points: npt.NDArray[np.float64],
    regular_weights: npt.NDArray[np.float64],
    exception_keys: npt.NDArray[np.int64],
    exception_values: npt.NDArray[np.float64],
    areas: npt.NDArray[np.float64],
    strong_formulation: bool,
    target_indices: npt.NDArray[np.int32],
    source_indices: npt.NDArray[np.int32],
    tolerance: float,
    maximum_rank: int,
    recompress: bool = True,
) -> AcaNativeOutput:
    """Execute zero-callback native partially-pivoted ACA on a Laplace Galerkin block."""
    library = _load_library()
    _require_real(regular_points, "regular_points")
    _require_real(regular_weights, "regular_weights")
    _require_real(exception_values, "exception_values")
    _require_real(areas, "areas")
    rp_c = np.ascontiguousarray(regular_points, dtype=np.float64)
    rw_c = np.ascontiguousarray(regular_weights, dtype=np.float64)
    ek_c = np.ascontiguousarray(exception_keys, dtype=np.int64)
    ev_c = np.ascontiguousarray(exception_values, dtype=np.float64)
    ar_c = np.ascontiguousarray(areas, dtype=np.float64)
    ti_c = np.ascontiguousarray(target_indices, dtype=np.int32)
    si_c = np.ascontiguousarray(source_indices, dtype=np.int32)
    if rp_c.ndim != 3 or rp_c.shape[2] != 3:
        raise ValueError("regular_points must have shape (face_count, quad_count, 3).")
    if rw_c.shape != rp_c.shape[:2]:
        raise ValueError("regular_weights must have shape (face_count, quad_count).")
    if ek_c.ndim != 1 or ev_c.shape != ek_c.shape:
        raise ValueError(
            "exception_keys and exception_values must be 1D arrays of equal length."
        )
    if ar_c.shape != (rp_c.shape[0],):
        raise ValueError("areas must have shape (face_count,).")
    if ti_c.ndim != 1 or si_c.ndim != 1:
        raise ValueError("target_indices and source_indices must be 1D arrays.")

    summary = _AcaSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_aca_bem_galerkin_block"](
            rp_c.shape[0],
            rp_c.shape[1],
            _ptr(rp_c),
            _ptr(rw_c),
            ek_c.shape[0],
            _ptr(ek_c),
            _ptr(ev_c),
            _ptr(ar_c),
            1 if strong_formulation else 0,
            ti_c.shape[0],
            _ptr(ti_c),
            si_c.shape[0],
            _ptr(si_c),
            tolerance,
            maximum_rank,
            1 if recompress else 0,
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if status is ComputeStatus.DEGENERATE_INPUT:
        raise ValueError("Admissible scalar blocks cannot contain coincident points.")
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_aca_bem_galerkin_block")

    try:
        return _copy_aca_result(library, handle, summary, ti_c.shape[0], si_c.shape[0])
    finally:
        if handle.value:
            library["phx_compute_aca_free"](handle)


def _copy_extended_sparse_result(
    library: Any,
    handle: _P,
    summary: _H2ExtendedSparseSummary,
    /,
) -> ExtendedSparseOutput:
    ext_size = summary.extended_size
    nnz = summary.nnz
    is_complex = bool(summary.is_complex)
    indptr = np.empty((ext_size + 1,), dtype=np.int64)
    rows = np.empty((nnz,), dtype=np.int32)
    cols = np.empty((nnz,), dtype=np.int32)
    vals: npt.NDArray[np.float64] | npt.NDArray[np.complex128] = (
        np.empty((nnz,), dtype=np.complex128)
        if is_complex
        else np.empty((nnz,), dtype=np.float64)
    )
    copy_status = ComputeStatus(
        library["phx_compute_h2_extended_sparse_copy"](
            handle, _ptr(indptr), _ptr(rows), _ptr(cols), _ptr(vals)
        )
    )
    if copy_status is not ComputeStatus.OK:
        _raise_for_call(copy_status, "phx_compute_h2_extended_sparse_copy")
    return ExtendedSparseOutput(
        indptr=indptr,
        rows=rows,
        cols=cols,
        vals=vals,
        extended_size=ext_size,
        nnz=nnz,
    )


def h2_extended_sparse_assemble(
    *,
    extended_size: int,
    n_dof: int,
    channels: int,
    is_complex: bool,
    total_shift: float | complex,
    entry_drop_tolerance: float,
    near_row_offsets: npt.NDArray[np.int64],
    near_rows: npt.NDArray[np.int32],
    near_col_offsets: npt.NDArray[np.int64],
    near_cols: npt.NDArray[np.int32],
    near_val_offsets: npt.NDArray[np.int64],
    near_vals: np.ndarray,
    leaf_dof_offsets: npt.NDArray[np.int64],
    leaf_dofs: npt.NDArray[np.int32],
    leaf_l_starts: npt.NDArray[np.int32],
    leaf_m_starts: npt.NDArray[np.int32],
    leaf_ranks: npt.NDArray[np.int32],
    leaf_q_offsets: npt.NDArray[np.int64],
    leaf_q: npt.NDArray[np.float64],
    transfer_m_c: npt.NDArray[np.int32],
    transfer_l_c: npt.NDArray[np.int32],
    transfer_m_p: npt.NDArray[np.int32],
    transfer_l_p: npt.NDArray[np.int32],
    transfer_r_c: npt.NDArray[np.int32],
    transfer_r_p: npt.NDArray[np.int32],
    transfer_t_offsets: npt.NDArray[np.int64],
    transfer_t: npt.NDArray[np.float64],
    k_nodes: int,
    m2l_l_starts: npt.NDArray[np.int32],
    m2l_m_starts: npt.NDArray[np.int32],
    m2l_r_t: npt.NDArray[np.int32],
    m2l_r_s: npt.NDArray[np.int32],
    m2l_rt_offsets: npt.NDArray[np.int64],
    m2l_rt: npt.NDArray[np.float64],
    m2l_rs_offsets: npt.NDArray[np.int64],
    m2l_rs: npt.NDArray[np.float64],
    m2l_c: np.ndarray,
) -> ExtendedSparseOutput:
    """Assemble the ExtendedSparseFormPreconditioner sparse matrix natively."""
    library = _load_library()
    _require_real(leaf_q, "leaf_q")
    _require_real(transfer_t, "transfer_t")
    _require_real(m2l_rt, "m2l_rt")
    _require_real(m2l_rs, "m2l_rs")
    if not is_complex:
        _require_real(near_vals, "near_vals")
        _require_real(m2l_c, "m2l_c")
    val_dtype = np.dtype(np.complex128 if is_complex else np.float64)
    nr_off = np.ascontiguousarray(near_row_offsets, dtype=np.int64)
    nr = np.ascontiguousarray(near_rows, dtype=np.int32)
    nc_off = np.ascontiguousarray(near_col_offsets, dtype=np.int64)
    nc = np.ascontiguousarray(near_cols, dtype=np.int32)
    nv_off = np.ascontiguousarray(near_val_offsets, dtype=np.int64)
    nv = np.ascontiguousarray(near_vals, dtype=val_dtype)

    ld_off = np.ascontiguousarray(leaf_dof_offsets, dtype=np.int64)
    ld = np.ascontiguousarray(leaf_dofs, dtype=np.int32)
    ll_s = np.ascontiguousarray(leaf_l_starts, dtype=np.int32)
    lm_s = np.ascontiguousarray(leaf_m_starts, dtype=np.int32)
    lr = np.ascontiguousarray(leaf_ranks, dtype=np.int32)
    lq_off = np.ascontiguousarray(leaf_q_offsets, dtype=np.int64)
    lq = np.ascontiguousarray(leaf_q, dtype=np.float64)

    tmc = np.ascontiguousarray(transfer_m_c, dtype=np.int32)
    tlc = np.ascontiguousarray(transfer_l_c, dtype=np.int32)
    tmp = np.ascontiguousarray(transfer_m_p, dtype=np.int32)
    tlp = np.ascontiguousarray(transfer_l_p, dtype=np.int32)
    trc = np.ascontiguousarray(transfer_r_c, dtype=np.int32)
    trp = np.ascontiguousarray(transfer_r_p, dtype=np.int32)
    tt_off = np.ascontiguousarray(transfer_t_offsets, dtype=np.int64)
    tt = np.ascontiguousarray(transfer_t, dtype=np.float64)

    ml = np.ascontiguousarray(m2l_l_starts, dtype=np.int32)
    mm = np.ascontiguousarray(m2l_m_starts, dtype=np.int32)
    mrt_r = np.ascontiguousarray(m2l_r_t, dtype=np.int32)
    mrs_r = np.ascontiguousarray(m2l_r_s, dtype=np.int32)
    mrt_off = np.ascontiguousarray(m2l_rt_offsets, dtype=np.int64)
    mrt = np.ascontiguousarray(m2l_rt, dtype=np.float64)
    mrs_off = np.ascontiguousarray(m2l_rs_offsets, dtype=np.int64)
    mrs = np.ascontiguousarray(m2l_rs, dtype=np.float64)
    mc = np.ascontiguousarray(m2l_c, dtype=val_dtype)

    if (
        nr_off.ndim != 1
        or nc_off.ndim != 1
        or nv_off.ndim != 1
        or nr.ndim != 1
        or nc.ndim != 1
        or nv.ndim != 1
    ):
        raise ValueError("Near-block offset and flat arrays must be 1D.")
    num_near = max(nr_off.shape[0] - 1, 0)
    if num_near > 0:
        if nc_off.shape != (num_near + 1,) or nv_off.shape != (num_near + 1,):
            raise ValueError("Near-block offset arrays must have matching lengths.")
        if (
            int(nr_off[-1]) > nr.size
            or int(nc_off[-1]) > nc.size
            or int(nv_off[-1]) > nv.size
        ):
            raise ValueError("Near-block offsets exceed flat array lengths.")
    if ll_s.ndim != 1 or ld.ndim != 1 or lq.ndim != 1:
        raise ValueError("Leaf arrays must be 1D.")
    num_leaves = ll_s.shape[0]
    if num_leaves > 0:
        if (
            ld_off.shape != (num_leaves + 1,)
            or lm_s.shape != (num_leaves,)
            or lr.shape != (num_leaves,)
            or lq_off.shape != (num_leaves + 1,)
        ):
            raise ValueError("Leaf metadata/offset shapes are inconsistent.")
        if int(ld_off[-1]) > ld.size or int(lq_off[-1]) > lq.size:
            raise ValueError("Leaf offsets exceed flat array lengths.")
    if tmc.ndim != 1 or tt.ndim != 1:
        raise ValueError("Transfer arrays must be 1D.")
    num_transfers = tmc.shape[0]
    if num_transfers > 0:
        if (
            tlc.shape != (num_transfers,)
            or tmp.shape != (num_transfers,)
            or tlp.shape != (num_transfers,)
            or trc.shape != (num_transfers,)
            or trp.shape != (num_transfers,)
            or tt_off.shape != (num_transfers + 1,)
        ):
            raise ValueError("Transfer metadata/offset shapes are inconsistent.")
        if int(tt_off[-1]) > tt.size:
            raise ValueError("Transfer offsets exceed flat transfer array length.")
    if ml.ndim != 1 or mrt.ndim != 1 or mrs.ndim != 1:
        raise ValueError("M2L index and factor arrays must be 1D.")
    num_m2l = ml.shape[0]
    if num_m2l > 0:
        if (
            mm.shape != (num_m2l,)
            or mrt_r.shape != (num_m2l,)
            or mrs_r.shape != (num_m2l,)
            or mrt_off.shape != (num_m2l + 1,)
            or mrs_off.shape != (num_m2l + 1,)
        ):
            raise ValueError("M2L metadata/offset shapes are inconsistent.")
        if int(mrt_off[-1]) > mrt.size or int(mrs_off[-1]) > mrs.size:
            raise ValueError("M2L factor offsets exceed flat factor array lengths.")
        if k_nodes <= 0 or channels <= 0 or mc.size < num_m2l * (k_nodes * channels) ** 2:
            raise ValueError(
                "M2L coupling buffer does not match (num_m2l, k_nodes, channels)."
            )

    shift_c = complex(total_shift)
    if not is_complex and shift_c.imag != 0.0:
        raise TypeError("Real extended sparse assembly cannot take a complex shift.")
    summary = _H2ExtendedSparseSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_h2_extended_sparse_assemble"](
            extended_size,
            n_dof,
            channels,
            1 if is_complex else 0,
            shift_c.real,
            shift_c.imag if is_complex else 0.0,
            entry_drop_tolerance,
            max(nr_off.shape[0] - 1, 0),
            _ptr(nr_off),
            _ptr(nr),
            _ptr(nc_off),
            _ptr(nc),
            _ptr(nv_off),
            _ptr(nv),
            ll_s.shape[0],
            _ptr(ld_off),
            _ptr(ld),
            _ptr(ll_s),
            _ptr(lm_s),
            _ptr(lr),
            _ptr(lq_off),
            _ptr(lq),
            tmc.shape[0],
            _ptr(tmc),
            _ptr(tlc),
            _ptr(tmp),
            _ptr(tlp),
            _ptr(trc),
            _ptr(trp),
            _ptr(tt_off),
            _ptr(tt),
            ml.shape[0],
            k_nodes,
            _ptr(ml),
            _ptr(mm),
            _ptr(mrt_r),
            _ptr(mrs_r),
            _ptr(mrt_off),
            _ptr(mrt),
            _ptr(mrs_off),
            _ptr(mrs),
            _ptr(mc),
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_h2_extended_sparse_assemble")

    try:
        return _copy_extended_sparse_result(library, handle, summary)
    finally:
        if handle.value:
            library["phx_compute_h2_extended_sparse_free"](handle)


def coo_merge_csr(
    num_rows: int,
    num_cols: int,
    rows: npt.NDArray[np.int32],
    cols: npt.NDArray[np.int32],
    vals: np.ndarray,
    /,
    *,
    entry_drop_tolerance: float = 0.0,
    filter_input: bool = False,
) -> ExtendedSparseOutput:
    """Deterministically sort and merge duplicate COO entries into CSR + COO."""
    library = _load_library()
    is_complex = bool(np.issubdtype(vals.dtype, np.complexfloating))
    val_dtype = np.dtype(np.complex128 if is_complex else np.float64)
    r_c = np.ascontiguousarray(rows, dtype=np.int32)
    c_c = np.ascontiguousarray(cols, dtype=np.int32)
    v_c = np.ascontiguousarray(vals, dtype=val_dtype)
    if r_c.ndim != 1 or c_c.shape != r_c.shape or v_c.shape != r_c.shape:
        raise ValueError("rows, cols, and vals must be 1D arrays of equal length.")
    summary = _H2ExtendedSparseSummary()
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_coo_merge_csr"](
            num_rows,
            num_cols,
            r_c.shape[0],
            1 if is_complex else 0,
            _ptr(r_c),
            _ptr(c_c),
            _ptr(v_c),
            entry_drop_tolerance,
            1 if filter_input else 0,
            ctypes.byref(summary),
            ctypes.byref(handle),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_coo_merge_csr")

    try:
        return _copy_extended_sparse_result(library, handle, summary)
    finally:
        if handle.value:
            library["phx_compute_h2_extended_sparse_free"](handle)


__all__ = [
    "AcaNativeOutput",
    "BemDuffyAdjacency",
    "BemFailureCode",
    "BemKernelKind",
    "BemSurfacePairsOutput",
    "ExtendedSparseOutput",
    "H2AdmissibilityKind",
    "H2KdTreeOutput",
    "aca_bem_galerkin_block",
    "aca_partial",
    "bem_duffy_rule",
    "bem_prepare_surface_pairs_3d",
    "coo_merge_csr",
    "h2_block_partition",
    "h2_chebyshev_pack",
    "h2_extended_sparse_assemble",
    "h2_kdtree_build",
    "integral_compute_available",
]
