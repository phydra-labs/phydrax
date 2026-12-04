#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""C ABI and CPU XLA FFI wrappers for ``phx_sparse_cpu`` (Layer 2 / Layer 4)."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._runtime import (
    compute_available,
    ComputeError,
    ComputeLibrary,
    ComputeStatus,
    load_compute,
    register_cpu_ffi_targets,
    register_signatures,
)


_P = ctypes.c_void_p
_I8 = ctypes.c_int8
_U8 = ctypes.c_uint8
_I32 = ctypes.c_int32
_I64 = ctypes.c_int64
_F64 = ctypes.c_double
_PI8 = ctypes.POINTER(_I8)
_PU8 = ctypes.POINTER(_U8)
_PI32 = ctypes.POINTER(_I32)
_PI64 = ctypes.POINTER(_I64)
_PF64 = ctypes.POINTER(_F64)


class SparseDTypeCode(IntEnum):
    """Dtype codes accepted by ``phx_sparse_cpu`` numeric kernels."""

    F32 = 0
    F64 = 1
    C64 = 2
    C128 = 3


class SparseOrderingRefusal(IntEnum):
    """Refusal kinds reported by native sparse ordering entry points."""

    NONE = 0
    WORK = 1
    SEPARATOR = 2


class SparseSymbolicRefusal(IntEnum):
    """Refusal kinds reported by native sparse ILU/IC/LU symbolic entry points."""

    NONE = 0
    NNZ = 1
    BYTES = 2
    WORK = 3


class AmgStrengthMode(IntEnum):
    """Strength-graph modes supported by ``phx_compute_amg_strength_graph``."""

    VANEK_SCALAR = 0
    VANEK_BLOCK = 1
    PAIRWISE_HEAVY_EDGE = 2
    PAIRWISE_NOTAY_DOUBLE = 3


class _PhxIluSymbolicCaps(ctypes.Structure):
    _fields_ = (
        ("batch_count", _I64),
        ("value_itemsize", _I64),
        ("index_itemsize", _I64),
        ("base_bytes", _I64),
        ("max_factor_nnz", _I64),
        ("max_factor_bytes", _I64),
        ("max_symbolic_work", _I64),
        ("initial_symbolic_work", _I64),
    )


class _PhxIluSymbolicOut(ctypes.Structure):
    _fields_ = (
        ("factor_capacity", _I64),
        ("strictly_lower_capacity", _I64),
        ("lower_capacity", _I64),
        ("upper_capacity", _I64),
        ("factor_indptr", _PI64),
        ("factor_indices", _PI64),
        ("factor_rows", _PI64),
        ("input_positions", _PI64),
        ("input_conjugate", _PU8),
        ("diagonal_positions", _PI64),
        ("column_offsets", _PI64),
        ("column_positions", _PI64),
        ("lower_indptr", _PI64),
        ("lower_indices", _PI64),
        ("lower_positions", _PI64),
        ("upper_indptr", _PI64),
        ("upper_indices", _PI64),
        ("upper_positions", _PI64),
        ("factor_nnz", _I64),
        ("strictly_lower_nnz", _I64),
        ("lower_nnz", _I64),
        ("upper_nnz", _I64),
        ("row_width", _I64),
        ("column_width", _I64),
        ("upper_width", _I64),
        ("factor_flops", _I64),
        ("factor_bytes", _I64),
        ("symbolic_work", _I64),
        ("refusal_kind", _I32),
        ("refusal_required", _I64),
        ("refusal_limit", _I64),
    )


class _PhxTriangularLevelsOut(ctypes.Structure):
    _fields_ = (
        ("row_indices", _PI64),
        ("diagonal_positions", _PI64),
        ("row_levels", _PI32),
        ("level_schedule", _PI64),
        ("transpose_indptr", _PI64),
        ("transpose_indices", _PI64),
        ("transpose_row_indices", _PI64),
        ("transpose_value_positions", _PI64),
        ("transpose_diagonal_positions", _PI64),
        ("transpose_row_levels", _PI32),
        ("transpose_level_schedule", _PI64),
        ("number_levels", _I64),
        ("transpose_number_levels", _I64),
        ("row_width", _I64),
        ("transpose_row_width", _I64),
        ("schedule_steps", _I64),
        ("schedule_block", _I64),
        ("transpose_schedule_steps", _I64),
        ("transpose_schedule_block", _I64),
        ("validation_error", _I32),
        ("validation_row", _I64),
    )


class _PhxAtaKktOut(ctypes.Structure):
    _fields_ = (
        ("entry_capacity", _I64),
        ("product_capacity", _I64),
        ("constraint_capacity", _I64),
        ("entry_rows", _PI32),
        ("entry_columns", _PI32),
        ("quadratic_positions", _PI32),
        ("product_positions", _PI32),
        ("product_left", _PI32),
        ("product_right", _PI32),
        ("product_weights", _PI32),
        ("constraint_positions", _PI32),
        ("constraint_edges", _PI32),
        ("primal_diagonal", _PI32),
        ("dual_diagonal", _PI32),
        ("num_entries", _I64),
        ("num_products", _I64),
        ("num_constraints", _I64),
        ("total_work", _I64),
        ("work_exceeded", _I32),
    )


class _PhxAugmentedKktOut(ctypes.Structure):
    _fields_ = (
        ("entry_capacity", _I64),
        ("equality_capacity", _I64),
        ("general_capacity", _I64),
        ("entry_rows", _PI32),
        ("entry_columns", _PI32),
        ("hessian_positions", _PI32),
        ("equality_jacobian_positions", _PI32),
        ("equality_jacobian_sources", _PI32),
        ("general_jacobian_positions", _PI32),
        ("general_jacobian_sources", _PI32),
        ("primal_diagonal_positions", _PI32),
        ("slack_diagonal_positions", _PI32),
        ("equality_dual_diag_positions", _PI32),
        ("general_dual_diag_positions", _PI32),
        ("slack_constraint_positions", _PI32),
        ("num_entries", _I64),
        ("num_equality_entries", _I64),
        ("num_general_entries", _I64),
    )


class _PhxSupernodalView(ctypes.Structure):
    _fields_ = (
        ("size", _I64),
        ("num_supernodes", _I64),
        ("factor_size", _I64),
        ("input_nnz", _I64),
        ("num_entries", _I64),
        ("rows_len", _I64),
        ("relative_len", _I64),
        ("front_entries", _I64),
        ("stack_entries", _I64),
        ("elimination", _PI64),
        ("supernode_columns", _PI64),
        ("row_offsets", _PI64),
        ("rows", _PI64),
        ("value_offsets", _PI64),
        ("update_offsets", _PI64),
        ("relative", _PI64),
        ("contiguous_update", _PU8),
        ("child_counts", _PI64),
        ("input_sources", _PI64),
        ("input_targets", _PI64),
        ("input_conjugate", _PU8),
        ("diagonal_targets", _PI64),
    )


_SPARSE_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_sparse_amd": (
        _I32,
        (_I64, _PI64, _PI64, _I64, _I64, _PI64, _PI64, _PI32),
    ),
    "phx_compute_sparse_colamd": (
        _I32,
        (_I64, _I64, _PI64, _PI64, _I64, _I64, _PI64, _PI64, _PI32),
    ),
    "phx_compute_sparse_rcm": (
        _I32,
        (_I64, _PI64, _PI64, _I64, _I64, _PI64, _PI64, _PI32),
    ),
    "phx_compute_sparse_nested_dissection": (
        _I32,
        (
            _I64,
            _PI64,
            _PI64,
            _I64,
            _PF64,
            _I64,
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI32,
            _PI64,
        ),
    ),
    "phx_compute_sparse_column_etree_counts": (
        _I32,
        (_I64, _I64, _PI64, _PI64, _I64, _PI64, _PI64, _PI64, _PI64, _PI32),
    ),
    "phx_compute_sparse_supernodal_counts": (
        _I32,
        (
            _I64,
            _PI64,
            _PI64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PU8,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
        ),
    ),
    "phx_compute_sparse_supernodal_analyze": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PU8,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
        ),
    ),
    "phx_compute_sparse_ilu_symbolic": (
        _I32,
        (
            _I64,
            _PI64,
            _PI64,
            _I64,
            _PI64,
            _I32,
            _I64,
            ctypes.POINTER(_PhxIluSymbolicCaps),
            ctypes.POINTER(_PhxIluSymbolicOut),
        ),
    ),
    "phx_compute_sparse_triangular_levels": (
        _I32,
        (
            _I64,
            _PI64,
            _PI64,
            _I64,
            _I32,
            _I32,
            ctypes.POINTER(_PhxTriangularLevelsOut),
        ),
    ),
    "phx_compute_sparse_ata_kkt_pattern": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _I64,
            _PI64,
            _PI64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI32,
            _I64,
            ctypes.POINTER(_PhxAtaKktOut),
        ),
    ),
    "phx_compute_sparse_augmented_kkt_pattern": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _PI32,
            _PI32,
            _PI32,
            _PI32,
            _I64,
            _PI32,
            _PI32,
            _I64,
            ctypes.POINTER(_PhxAugmentedKktOut),
        ),
    ),
    "phx_compute_supernodal_factor": (
        _I32,
        (
            _I32,
            _I64,
            ctypes.POINTER(_PhxSupernodalView),
            _P,
            _F64,
            _F64,
            _I32,
            _F64,
            _P,
            _PI32,
            _P,
            _PI32,
            _PI32,
            _PI32,
            _PU8,
            _PI32,
            _PI8,
        ),
    ),
    "phx_compute_supernodal_admit": (
        _I32,
        (
            _I32,
            _I64,
            ctypes.POINTER(_PhxSupernodalView),
            _P,
            _F64,
            _F64,
            _I32,
            _F64,
            _PI32,
            _P,
            _PI32,
            _PI32,
            _PU8,
        ),
    ),
    "phx_compute_supernodal_solve": (
        _I32,
        (
            _I32,
            _I32,
            _I32,
            _I64,
            _I64,
            ctypes.POINTER(_PhxSupernodalView),
            _P,
            _P,
            _P,
            _PI32,
            _PI32,
        ),
    ),
    "phx_compute_supernodal_tangent": (
        _I32,
        (
            _I32,
            _I32,
            _I32,
            _I64,
            ctypes.POINTER(_PhxSupernodalView),
            _P,
            _PI8,
            _P,
            _P,
        ),
    ),
    "phx_compute_supernodal_product": (
        _I32,
        (
            _I32,
            _I32,
            _I32,
            _I64,
            ctypes.POINTER(_PhxSupernodalView),
            _P,
            _P,
            _P,
        ),
    ),
    "phx_compute_sparse_csr_trsv": (
        _I32,
        (
            _I32,
            _I64,
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _P,
            _P,
            _I32,
            _I32,
            _I32,
            _F64,
            _P,
            _PI32,
            _P,
            _PU8,
        ),
    ),
    "phx_compute_sparse_csr_ilu": (
        _I32,
        (
            _I32,
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PU8,
            _PI64,
            _PI64,
            _P,
            _F64,
            _F64,
            _F64,
            _I64,
            _I32,
            _F64,
            _P,
            _PI32,
            _P,
            _PI32,
            _PI32,
            _PI32,
        ),
    ),
    "phx_compute_sparse_csr_ic": (
        _I32,
        (
            _I32,
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PI64,
            _PU8,
            _PI64,
            _PI64,
            _P,
            _F64,
            _F64,
            _F64,
            _I64,
            _I32,
            _F64,
            _P,
            _PI32,
            _P,
            _PI32,
            _PI32,
            _PI32,
        ),
    ),
    "phx_compute_amg_strength_graph": (
        _I32,
        (
            _I32,
            _I32,
            _I64,
            _PI64,
            _PI64,
            _P,
            _I64,
            _I64,
            _PI64,
            _F64,
            _I64,
            _PI64,
            _PI64,
            _PF64,
            _PI64,
            _PI64,
        ),
    ),
    "phx_compute_amg_vanek_aggregates": (
        _I32,
        (_I64, _PI64, _PI64, _PF64, _I64, _PI64, _PI64),
    ),
    "phx_compute_amg_pairwise_match": (
        _I32,
        (_I64, _PI64, _PI64, _PF64, _I64, _I32, _PI64, _PI64, _PI64),
    ),
    "phx_compute_amg_tentative_prolongator": (
        _I32,
        (
            _I32,
            _I64,
            _I64,
            _I64,
            _PI64,
            _P,
            _I32,
            _F64,
            _I32,
            _PI64,
            _PI64,
            _P,
            _PI64,
            _P,
            _PI64,
            _PI64,
        ),
    ),
    "phx_compute_amg_arnoldi_radius": (
        _I32,
        (_I32, _I64, _PI64, _PI64, _P, _I64, _I64, _PF64),
    ),
    "phx_compute_amg_galerkin_rap": (
        _I32,
        (
            _I32,
            _I64,
            _I64,
            _I64,
            _I64,
            _PI64,
            _PI64,
            _P,
            _I64,
            _PI64,
            _PI64,
            _P,
            _I64,
            _PI64,
            _PI64,
            _P,
            _I64,
            _I32,
            _I32,
            _I64,
            _PI64,
            _PI64,
            _P,
            _PI64,
        ),
    ),
}

register_signatures(_SPARSE_SIGNATURES)

_LATE_BOUND: dict[int, dict[str, Any]] = {}
_REQUIRED_FFI_SENTINEL = "phydrax_cpu_supernodal_factor_f64"


def _bind_sparse_symbol(library: ComputeLibrary, name: str, /) -> Any:
    """Resolve one sparse C ABI symbol, binding lazily if loaded before import."""
    bound = library._functions.get(name)
    if bound is not None:
        return bound
    lib_id = id(library._library)
    cache = _LATE_BOUND.setdefault(lib_id, {})
    cached = cache.get(name)
    if cached is not None:
        return cached
    restype, argtypes = _SPARSE_SIGNATURES[name]
    func = library._library[name]
    func.restype = restype
    func.argtypes = argtypes
    cache[name] = func
    return func


def sparse_cpu_available() -> bool:
    """Whether the native compute library with ``phx_sparse_cpu`` symbols is loaded."""
    if not compute_available():
        return False
    library = load_compute()
    if "phx_compute_sparse_amd" in library._functions:
        return True
    try:
        _bind_sparse_symbol(library, "phx_compute_sparse_amd")
    except AttributeError:
        return False
    return True


def sparse_cpu_ffi_available() -> bool:
    """Whether the native compute library exposes ``phx_sparse_cpu`` CPU XLA FFI."""
    if not compute_available():
        return False
    library = load_compute()
    if not library.has_xla_ffi:
        return False
    return any(name == _REQUIRED_FFI_SENTINEL for name, _ in library.ffi_handlers)


def _check_status(status: int, operation: str, /) -> None:
    code = ComputeStatus(status)
    if code is not ComputeStatus.OK:
        raise ComputeError(code, f"{operation} failed")


def _ptr_i64(array: np.ndarray | None, /) -> Any:
    if array is None or array.size == 0:
        return ctypes.cast(0, _PI64)
    return array.ctypes.data_as(_PI64)


def _ptr_i32(array: np.ndarray | None, /) -> Any:
    if array is None or array.size == 0:
        return ctypes.cast(0, _PI32)
    return array.ctypes.data_as(_PI32)


def _ptr_i8(array: np.ndarray | None, /) -> Any:
    if array is None or array.size == 0:
        return ctypes.cast(0, _PI8)
    return array.ctypes.data_as(_PI8)


def _ptr_u8(array: np.ndarray | None, /) -> Any:
    if array is None or array.size == 0:
        return ctypes.cast(0, _PU8)
    return array.ctypes.data_as(_PU8)


def _ptr_f64(array: np.ndarray | None, /) -> Any:
    if array is None or array.size == 0:
        return ctypes.cast(0, _PF64)
    return array.ctypes.data_as(_PF64)


def _ptr_void(array: np.ndarray | None, /) -> Any:
    if array is None or array.size == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(array.ctypes.data)


def _contig_i64(array: np.ndarray, /) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.int64)


def _contig_i32(array: np.ndarray, /) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.int32)


def _contig_u8(array: np.ndarray, /) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.uint8)


def _dtype_code(dtype: np.dtype[Any], /) -> SparseDTypeCode:
    resolved = np.dtype(dtype)
    if resolved == np.dtype(np.float32):
        return SparseDTypeCode.F32
    if resolved == np.dtype(np.float64):
        return SparseDTypeCode.F64
    if resolved == np.dtype(np.complex64):
        return SparseDTypeCode.C64
    if resolved == np.dtype(np.complex128):
        return SparseDTypeCode.C128
    raise ValueError(f"Unsupported native sparse dtype {resolved!r}.")


def _ffi_suffix(dtype: np.dtype[Any], /) -> str:
    resolved = np.dtype(dtype)
    if resolved == np.dtype(np.float32):
        return "f32"
    if resolved == np.dtype(np.float64):
        return "f64"
    if resolved == np.dtype(np.complex64):
        return "c64"
    if resolved == np.dtype(np.complex128):
        return "c128"
    raise ValueError(f"Unsupported native sparse FFI dtype {resolved!r}.")


def _real_dtype(dtype: np.dtype[Any], /) -> np.dtype[Any]:
    resolved = np.dtype(dtype)
    if resolved == np.dtype(np.complex64):
        return np.dtype(np.float32)
    if resolved == np.dtype(np.complex128):
        return np.dtype(np.float64)
    return resolved


# ------------------------------------------------------------------ Ordering


@dataclass(frozen=True, slots=True)
class NativeOrderingResult:
    """Result of a native fill-reducing ordering call."""

    permutation: np.ndarray
    work: int
    refusal: SparseOrderingRefusal
    refusal_value: int = 0
    separator_sizes: tuple[int, ...] = ()
    leaf_sizes: tuple[int, ...] = ()


def sparse_amd(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    /,
    *,
    work_limit: int | None = None,
) -> NativeOrderingResult:
    """Run native AMD ordering on a square CSR pattern."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_amd")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    out_perm = np.empty(size, dtype=np.int64)
    out_work = _I64(0)
    out_refusal = _I32(0)
    limit = -1 if work_limit is None else work_limit
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            limit,
            _ptr_i64(out_perm),
            ctypes.byref(out_work),
            ctypes.byref(out_refusal),
        )
    )
    refusal = SparseOrderingRefusal(out_refusal.value)
    if ComputeStatus(status) is ComputeStatus.CAPACITY_EXCEEDED and refusal is not SparseOrderingRefusal.NONE:
        return NativeOrderingResult(
            permutation=out_perm,
            work=out_work.value,
            refusal=refusal,
            refusal_value=out_work.value,
        )
    _check_status(status, "phx_compute_sparse_amd")
    return NativeOrderingResult(
        permutation=out_perm,
        work=out_work.value,
        refusal=SparseOrderingRefusal.NONE,
    )


def sparse_colamd(
    n_rows: int,
    n_cols: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    /,
    *,
    work_limit: int | None = None,
) -> NativeOrderingResult:
    """Run native COLAMD column ordering on a CSR pattern."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_colamd")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    out_perm = np.empty(n_cols, dtype=np.int64)
    out_work = _I64(0)
    out_refusal = _I32(0)
    limit = -1 if work_limit is None else work_limit
    status = int(
        fn(
            n_rows,
            n_cols,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            limit,
            _ptr_i64(out_perm),
            ctypes.byref(out_work),
            ctypes.byref(out_refusal),
        )
    )
    refusal = SparseOrderingRefusal(out_refusal.value)
    if ComputeStatus(status) is ComputeStatus.CAPACITY_EXCEEDED and refusal is not SparseOrderingRefusal.NONE:
        return NativeOrderingResult(
            permutation=out_perm,
            work=out_work.value,
            refusal=refusal,
            refusal_value=out_work.value,
        )
    _check_status(status, "phx_compute_sparse_colamd")
    return NativeOrderingResult(
        permutation=out_perm,
        work=out_work.value,
        refusal=SparseOrderingRefusal.NONE,
    )


def sparse_rcm(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    /,
    *,
    work_limit: int | None = None,
) -> NativeOrderingResult:
    """Run native Reverse Cuthill-McKee ordering on a square CSR pattern."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_rcm")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    out_perm = np.empty(size, dtype=np.int64)
    out_work = _I64(0)
    out_refusal = _I32(0)
    limit = -1 if work_limit is None else work_limit
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            limit,
            _ptr_i64(out_perm),
            ctypes.byref(out_work),
            ctypes.byref(out_refusal),
        )
    )
    refusal = SparseOrderingRefusal(out_refusal.value)
    if ComputeStatus(status) is ComputeStatus.CAPACITY_EXCEEDED and refusal is not SparseOrderingRefusal.NONE:
        return NativeOrderingResult(
            permutation=out_perm,
            work=out_work.value,
            refusal=refusal,
            refusal_value=out_work.value,
        )
    _check_status(status, "phx_compute_sparse_rcm")
    return NativeOrderingResult(
        permutation=out_perm,
        work=out_work.value,
        refusal=SparseOrderingRefusal.NONE,
    )


def sparse_nested_dissection(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    /,
    *,
    coordinates: np.ndarray | None,
    leaf_capacity: int,
    separator_capacity: int | None = None,
    work_limit: int | None = None,
) -> NativeOrderingResult:
    """Run native graph or geometric nested dissection."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_nested_dissection")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_coords = (
        None if coordinates is None else np.ascontiguousarray(coordinates, dtype=np.float64)
    )
    coord_dim = 0 if c_coords is None else c_coords.shape[1]
    out_perm = np.empty(size, dtype=np.int64)
    out_seps = np.empty(size, dtype=np.int64)
    out_leaves = np.empty(size, dtype=np.int64)
    num_seps = _I64(0)
    num_leaves = _I64(0)
    out_work = _I64(0)
    out_refusal = _I32(0)
    out_refusal_val = _I64(0)
    sep_cap = -1 if separator_capacity is None else separator_capacity
    limit = -1 if work_limit is None else work_limit
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            _ptr_f64(c_coords),
            coord_dim,
            leaf_capacity,
            sep_cap,
            limit,
            _ptr_i64(out_perm),
            _ptr_i64(out_seps),
            ctypes.byref(num_seps),
            _ptr_i64(out_leaves),
            ctypes.byref(num_leaves),
            ctypes.byref(out_work),
            ctypes.byref(out_refusal),
            ctypes.byref(out_refusal_val),
        )
    )
    refusal = SparseOrderingRefusal(out_refusal.value)
    if ComputeStatus(status) is ComputeStatus.CAPACITY_EXCEEDED and refusal is not SparseOrderingRefusal.NONE:
        return NativeOrderingResult(
            permutation=out_perm,
            work=out_work.value,
            refusal=refusal,
            refusal_value=out_refusal_val.value,
        )
    _check_status(status, "phx_compute_sparse_nested_dissection")
    return NativeOrderingResult(
        permutation=out_perm,
        work=out_work.value,
        refusal=SparseOrderingRefusal.NONE,
        separator_sizes=tuple(out_seps[: num_seps.value].tolist()),
        leaf_sizes=tuple(out_leaves[: num_leaves.value].tolist()),
    )


# ------------------------------------------------------------------ Symbolic


def sparse_column_etree_counts(
    n_rows: int,
    n_cols: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    inverse_col_perm: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute column etree, DFS postorder, GNP column counts, and structural rank."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_column_etree_counts")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_inv = _contig_i64(inverse_col_perm)
    out_parent = np.empty(n_cols, dtype=np.int64)
    out_post = np.empty(n_cols, dtype=np.int64)
    out_counts = np.empty(n_cols, dtype=np.int64)
    out_nonsing = _I32(0)
    status = int(
        fn(
            n_rows,
            n_cols,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            _ptr_i64(c_inv),
            _ptr_i64(out_parent),
            _ptr_i64(out_post),
            _ptr_i64(out_counts),
            ctypes.byref(out_nonsing),
        )
    )
    _check_status(status, "phx_compute_sparse_column_etree_counts")
    return out_parent, out_post, out_counts, bool(out_nonsing.value)


@dataclass(frozen=True, slots=True)
class NativeSupernodalCounts:
    """Phase-1 supernodal symbolic analysis arrays."""

    post_parent: np.ndarray
    postorder: np.ndarray
    column_counts: np.ndarray
    lower_indptr: np.ndarray
    lower_indices: np.ndarray
    source_rows: np.ndarray
    source_columns: np.ndarray
    source_positions: np.ndarray
    source_conjugate: np.ndarray
    supernode_columns: np.ndarray
    row_counts: np.ndarray


def sparse_supernodal_counts(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    inverse_perm: np.ndarray,
    /,
) -> NativeSupernodalCounts:
    """Run Phase 1 of supernodal Cholesky symbolic analysis."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_supernodal_counts")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_inv = _contig_i64(inverse_perm)
    nnz = c_indices.size

    post_parent = np.empty(size, dtype=np.int64)
    postorder = np.empty(size, dtype=np.int64)
    column_counts = np.empty(size, dtype=np.int64)
    lower_indptr = np.empty(size + 1, dtype=np.int64)
    lower_indices = np.empty(nnz, dtype=np.int64)
    lower_nnz = _I64(0)
    source_rows = np.empty(nnz, dtype=np.int64)
    source_columns = np.empty(nnz, dtype=np.int64)
    source_positions = np.empty(nnz, dtype=np.int64)
    source_conjugate = np.empty(nnz, dtype=np.uint8)
    num_pairs = _I64(0)
    supernode_columns = np.empty(size + 1, dtype=np.int64)
    row_counts = np.empty(size, dtype=np.int64)
    num_supernodes = _I64(0)

    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            nnz,
            _ptr_i64(c_inv),
            _ptr_i64(post_parent),
            _ptr_i64(postorder),
            _ptr_i64(column_counts),
            _ptr_i64(lower_indptr),
            _ptr_i64(lower_indices),
            ctypes.byref(lower_nnz),
            _ptr_i64(source_rows),
            _ptr_i64(source_columns),
            _ptr_i64(source_positions),
            _ptr_u8(source_conjugate),
            ctypes.byref(num_pairs),
            _ptr_i64(supernode_columns),
            _ptr_i64(row_counts),
            ctypes.byref(num_supernodes),
        )
    )
    _check_status(status, "phx_compute_sparse_supernodal_counts")
    ns = num_supernodes.value
    npairs = num_pairs.value
    lnnz = lower_nnz.value
    return NativeSupernodalCounts(
        post_parent=post_parent,
        postorder=postorder,
        column_counts=column_counts,
        lower_indptr=lower_indptr,
        lower_indices=lower_indices[:lnnz].copy(),
        source_rows=source_rows[:npairs].copy(),
        source_columns=source_columns[:npairs].copy(),
        source_positions=source_positions[:npairs].copy(),
        source_conjugate=source_conjugate[:npairs].astype(np.bool_, copy=True),
        supernode_columns=supernode_columns[: ns + 1].copy(),
        row_counts=row_counts[:ns].copy(),
    )


@dataclass(frozen=True, slots=True)
class NativeSupernodalAnalysis:
    """Phase-2 supernodal symbolic analysis arrays and scalar counts."""

    elimination: np.ndarray
    row_offsets: np.ndarray
    rows: np.ndarray
    value_offsets: np.ndarray
    update_offsets: np.ndarray
    relative: np.ndarray
    contiguous_update: np.ndarray
    child_counts: np.ndarray
    input_targets: np.ndarray
    diagonal_targets: np.ndarray
    factor_size: int
    factor_flops: int
    solve_flops: int
    front_entries: int
    stack_entries: int


def sparse_supernodal_analyze(
    size: int,
    permutation: np.ndarray,
    counts: NativeSupernodalCounts,
    /,
) -> NativeSupernodalAnalysis:
    """Run Phase 2 of supernodal Cholesky symbolic analysis."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_supernodal_analyze")
    num_supernodes = counts.row_counts.size
    num_pairs = counts.source_positions.size
    rows_total = int(np.sum(counts.row_counts, dtype=np.int64))
    widths = np.diff(counts.supernode_columns)
    update_total = int(np.sum(counts.row_counts - widths, dtype=np.int64))

    c_perm = _contig_i64(permutation)
    c_post_parent = _contig_i64(counts.post_parent)
    c_postorder = _contig_i64(counts.postorder)
    c_lower_indptr = _contig_i64(counts.lower_indptr)
    c_lower_indices = _contig_i64(counts.lower_indices)
    c_src_rows = _contig_i64(counts.source_rows)
    c_src_cols = _contig_i64(counts.source_columns)
    c_sn_cols = _contig_i64(counts.supernode_columns)
    c_row_counts = _contig_i64(counts.row_counts)

    elimination = np.empty(size, dtype=np.int64)
    row_offsets = np.empty(num_supernodes + 1, dtype=np.int64)
    rows = np.empty(rows_total, dtype=np.int64)
    value_offsets = np.empty(num_supernodes + 1, dtype=np.int64)
    update_offsets = np.empty(num_supernodes + 1, dtype=np.int64)
    relative = np.empty(update_total, dtype=np.int64)
    contiguous_u8 = np.empty(num_supernodes, dtype=np.uint8)
    child_counts = np.empty(num_supernodes, dtype=np.int64)
    input_targets = np.empty(num_pairs, dtype=np.int64)
    diagonal_targets = np.empty(size, dtype=np.int64)
    factor_size = _I64(0)
    factor_flops = _I64(0)
    solve_flops = _I64(0)
    front_entries = _I64(0)
    stack_entries = _I64(0)

    status = int(
        fn(
            size,
            num_supernodes,
            num_pairs,
            rows_total,
            _ptr_i64(c_perm),
            _ptr_i64(c_post_parent),
            _ptr_i64(c_postorder),
            _ptr_i64(c_lower_indptr),
            _ptr_i64(c_lower_indices),
            _ptr_i64(c_src_rows),
            _ptr_i64(c_src_cols),
            _ptr_i64(c_sn_cols),
            _ptr_i64(c_row_counts),
            _ptr_i64(elimination),
            _ptr_i64(row_offsets),
            _ptr_i64(rows),
            _ptr_i64(value_offsets),
            _ptr_i64(update_offsets),
            _ptr_i64(relative),
            _ptr_u8(contiguous_u8),
            _ptr_i64(child_counts),
            _ptr_i64(input_targets),
            _ptr_i64(diagonal_targets),
            ctypes.byref(factor_size),
            ctypes.byref(factor_flops),
            ctypes.byref(solve_flops),
            ctypes.byref(front_entries),
            ctypes.byref(stack_entries),
        )
    )
    _check_status(status, "phx_compute_sparse_supernodal_analyze")
    return NativeSupernodalAnalysis(
        elimination=elimination,
        row_offsets=row_offsets,
        rows=rows,
        value_offsets=value_offsets,
        update_offsets=update_offsets,
        relative=relative,
        contiguous_update=contiguous_u8.astype(np.bool_, copy=True),
        child_counts=child_counts,
        input_targets=input_targets,
        diagonal_targets=diagonal_targets,
        factor_size=factor_size.value,
        factor_flops=factor_flops.value,
        solve_flops=solve_flops.value,
        front_entries=front_entries.value,
        stack_entries=stack_entries.value,
    )


@dataclass(frozen=True, slots=True)
class NativeIluSymbolicResult:
    """Symbolic ILU(k)/IC(k)/LU/Cholesky schedule or resource refusal."""

    refusal: SparseSymbolicRefusal
    refusal_required: int
    refusal_limit: int
    factor_indptr: np.ndarray
    factor_indices: np.ndarray
    factor_rows: np.ndarray
    input_positions: np.ndarray
    input_conjugate: np.ndarray
    diagonal_positions: np.ndarray
    column_offsets: np.ndarray
    column_positions: np.ndarray
    lower_indptr: np.ndarray
    lower_indices: np.ndarray
    lower_positions: np.ndarray
    upper_indptr: np.ndarray | None
    upper_indices: np.ndarray | None
    upper_positions: np.ndarray | None
    factor_nnz: int
    row_width: int
    column_width: int
    upper_width: int
    factor_flops: int
    factor_bytes: int
    symbolic_work: int


def sparse_ilu_symbolic(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    permutation: np.ndarray,
    /,
    *,
    is_cholesky: bool,
    fill_level: int | None,
    batch_count: int,
    value_itemsize: int,
    index_itemsize: int,
    base_bytes: int,
    max_factor_nnz: int | None,
    max_factor_bytes: int | None,
    max_symbolic_work: int | None,
    initial_symbolic_work: int,
) -> NativeIluSymbolicResult:
    """Build symbolic ILU/IC/LU/Cholesky elimination schedule in C++."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_ilu_symbolic")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_perm = _contig_i64(permutation)

    caps = _PhxIluSymbolicCaps(
        batch_count=batch_count,
        value_itemsize=value_itemsize,
        index_itemsize=index_itemsize,
        base_bytes=base_bytes,
        max_factor_nnz=-1 if max_factor_nnz is None else max_factor_nnz,
        max_factor_bytes=-1 if max_factor_bytes is None else max_factor_bytes,
        max_symbolic_work=-1 if max_symbolic_work is None else max_symbolic_work,
        initial_symbolic_work=initial_symbolic_work,
    )
    level = -1 if fill_level is None else fill_level

    # Probe exact output capacities with zero-length buffers first (no over-allocation).
    probe = _PhxIluSymbolicOut()
    probe.factor_capacity = 0
    probe.strictly_lower_capacity = 0
    probe.lower_capacity = 0
    probe.upper_capacity = 0
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            _ptr_i64(c_perm),
            1 if is_cholesky else 0,
            level,
            ctypes.byref(caps),
            ctypes.byref(probe),
        )
    )
    refusal = SparseSymbolicRefusal(probe.refusal_kind)
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_b = np.empty(0, dtype=np.bool_)
    if refusal is not SparseSymbolicRefusal.NONE:
        return NativeIluSymbolicResult(
            refusal=refusal,
            refusal_required=probe.refusal_required,
            refusal_limit=probe.refusal_limit,
            factor_indptr=empty_i64,
            factor_indices=empty_i64,
            factor_rows=empty_i64,
            input_positions=empty_i64,
            input_conjugate=empty_b,
            diagonal_positions=empty_i64,
            column_offsets=empty_i64,
            column_positions=empty_i64,
            lower_indptr=empty_i64,
            lower_indices=empty_i64,
            lower_positions=empty_i64,
            upper_indptr=None,
            upper_indices=None,
            upper_positions=None,
            factor_nnz=probe.factor_nnz,
            row_width=probe.row_width,
            column_width=probe.column_width,
            upper_width=probe.upper_width,
            factor_flops=probe.factor_flops,
            factor_bytes=probe.factor_bytes,
            symbolic_work=probe.symbolic_work,
        )
    if ComputeStatus(status) not in (ComputeStatus.OK, ComputeStatus.CAPACITY_EXCEEDED):
        _check_status(status, "phx_compute_sparse_ilu_symbolic")

    f_nnz = probe.factor_nnz
    sl_nnz = probe.strictly_lower_nnz
    l_nnz = probe.lower_nnz
    u_nnz = probe.upper_nnz

    factor_indptr = np.empty(size + 1, dtype=np.int64)
    factor_indices = np.empty(f_nnz, dtype=np.int64)
    factor_rows = np.empty(f_nnz, dtype=np.int64)
    input_positions = np.empty(f_nnz, dtype=np.int64)
    input_conjugate_u8 = np.empty(f_nnz, dtype=np.uint8)
    diagonal_positions = np.empty(size, dtype=np.int64)
    column_offsets = np.empty(size + 1, dtype=np.int64)
    column_positions = np.empty(sl_nnz, dtype=np.int64)
    lower_indptr = np.empty(size + 1, dtype=np.int64)
    lower_indices = np.empty(l_nnz, dtype=np.int64)
    lower_positions = np.empty(l_nnz, dtype=np.int64)
    upper_indptr = None if is_cholesky else np.empty(size + 1, dtype=np.int64)
    upper_indices = None if is_cholesky else np.empty(u_nnz, dtype=np.int64)
    upper_positions = None if is_cholesky else np.empty(u_nnz, dtype=np.int64)

    out = _PhxIluSymbolicOut(
        factor_capacity=f_nnz,
        strictly_lower_capacity=sl_nnz,
        lower_capacity=l_nnz,
        upper_capacity=u_nnz,
        factor_indptr=_ptr_i64(factor_indptr),
        factor_indices=_ptr_i64(factor_indices),
        factor_rows=_ptr_i64(factor_rows),
        input_positions=_ptr_i64(input_positions),
        input_conjugate=_ptr_u8(input_conjugate_u8),
        diagonal_positions=_ptr_i64(diagonal_positions),
        column_offsets=_ptr_i64(column_offsets),
        column_positions=_ptr_i64(column_positions),
        lower_indptr=_ptr_i64(lower_indptr),
        lower_indices=_ptr_i64(lower_indices),
        lower_positions=_ptr_i64(lower_positions),
        upper_indptr=_ptr_i64(upper_indptr),
        upper_indices=_ptr_i64(upper_indices),
        upper_positions=_ptr_i64(upper_positions),
    )
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            c_indices.size,
            _ptr_i64(c_perm),
            1 if is_cholesky else 0,
            level,
            ctypes.byref(caps),
            ctypes.byref(out),
        )
    )
    _check_status(status, "phx_compute_sparse_ilu_symbolic")
    return NativeIluSymbolicResult(
        refusal=SparseSymbolicRefusal.NONE,
        refusal_required=0,
        refusal_limit=0,
        factor_indptr=factor_indptr,
        factor_indices=factor_indices,
        factor_rows=factor_rows,
        input_positions=input_positions,
        input_conjugate=input_conjugate_u8.astype(np.bool_, copy=True),
        diagonal_positions=diagonal_positions,
        column_offsets=column_offsets,
        column_positions=column_positions,
        lower_indptr=lower_indptr,
        lower_indices=lower_indices,
        lower_positions=lower_positions,
        upper_indptr=upper_indptr,
        upper_indices=upper_indices,
        upper_positions=upper_positions,
        factor_nnz=out.factor_nnz,
        row_width=out.row_width,
        column_width=out.column_width,
        upper_width=out.upper_width,
        factor_flops=out.factor_flops,
        factor_bytes=out.factor_bytes,
        symbolic_work=out.symbolic_work,
    )


@dataclass(frozen=True, slots=True)
class NativeTriangularLevelsResult:
    """Native CSR triangular level and wavefront schedule result."""

    validation_error: int
    validation_row: int
    row_indices: np.ndarray
    diagonal_positions: np.ndarray
    row_levels: np.ndarray
    level_schedule: np.ndarray
    number_levels: int
    row_width: int
    transpose_indptr: np.ndarray
    transpose_indices: np.ndarray
    transpose_row_indices: np.ndarray
    transpose_value_positions: np.ndarray
    transpose_diagonal_positions: np.ndarray
    transpose_row_levels: np.ndarray
    transpose_level_schedule: np.ndarray
    transpose_number_levels: int
    transpose_row_width: int


def sparse_triangular_levels(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    /,
    *,
    is_upper: bool,
    unit_diagonal: bool,
) -> NativeTriangularLevelsResult:
    """Validate CSR triangular matrix and compute forward + transpose level schedules."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_triangular_levels")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    nnz = c_indices.size
    sched_cap = max(1, 2 * size)

    row_indices = np.empty(nnz, dtype=np.int64)
    diagonal_positions = np.empty(size, dtype=np.int64)
    row_levels = np.empty(size, dtype=np.int32)
    level_schedule = np.empty(sched_cap, dtype=np.int64)
    transpose_indptr = np.empty(size + 1, dtype=np.int64)
    transpose_indices = np.empty(nnz, dtype=np.int64)
    transpose_row_indices = np.empty(nnz, dtype=np.int64)
    transpose_value_positions = np.empty(nnz, dtype=np.int64)
    transpose_diagonal_positions = np.empty(size, dtype=np.int64)
    transpose_row_levels = np.empty(size, dtype=np.int32)
    transpose_level_schedule = np.empty(sched_cap, dtype=np.int64)

    out = _PhxTriangularLevelsOut(
        row_indices=_ptr_i64(row_indices),
        diagonal_positions=_ptr_i64(diagonal_positions),
        row_levels=_ptr_i32(row_levels),
        level_schedule=_ptr_i64(level_schedule),
        transpose_indptr=_ptr_i64(transpose_indptr),
        transpose_indices=_ptr_i64(transpose_indices),
        transpose_row_indices=_ptr_i64(transpose_row_indices),
        transpose_value_positions=_ptr_i64(transpose_value_positions),
        transpose_diagonal_positions=_ptr_i64(transpose_diagonal_positions),
        transpose_row_levels=_ptr_i32(transpose_row_levels),
        transpose_level_schedule=_ptr_i64(transpose_level_schedule),
    )
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            nnz,
            1 if is_upper else 0,
            1 if unit_diagonal else 0,
            ctypes.byref(out),
        )
    )
    if out.validation_error != 0:
        return NativeTriangularLevelsResult(
            validation_error=out.validation_error,
            validation_row=out.validation_row,
            row_indices=row_indices,
            diagonal_positions=diagonal_positions,
            row_levels=row_levels,
            level_schedule=np.empty((0, 0), dtype=np.int64),
            number_levels=0,
            row_width=0,
            transpose_indptr=transpose_indptr,
            transpose_indices=transpose_indices,
            transpose_row_indices=transpose_row_indices,
            transpose_value_positions=transpose_value_positions,
            transpose_diagonal_positions=transpose_diagonal_positions,
            transpose_row_levels=transpose_row_levels,
            transpose_level_schedule=np.empty((0, 0), dtype=np.int64),
            transpose_number_levels=0,
            transpose_row_width=0,
        )
    _check_status(status, "phx_compute_sparse_triangular_levels")
    steps = out.schedule_steps
    block = out.schedule_block
    t_steps = out.transpose_schedule_steps
    t_block = out.transpose_schedule_block
    return NativeTriangularLevelsResult(
        validation_error=0,
        validation_row=-1,
        row_indices=row_indices,
        diagonal_positions=diagonal_positions,
        row_levels=row_levels,
        level_schedule=level_schedule[: steps * block].reshape(steps, block).copy(),
        number_levels=out.number_levels,
        row_width=out.row_width,
        transpose_indptr=transpose_indptr,
        transpose_indices=transpose_indices,
        transpose_row_indices=transpose_row_indices,
        transpose_value_positions=transpose_value_positions,
        transpose_diagonal_positions=transpose_diagonal_positions,
        transpose_row_levels=transpose_row_levels,
        transpose_level_schedule=transpose_level_schedule[: t_steps * t_block]
        .reshape(t_steps, t_block)
        .copy(),
        transpose_number_levels=out.transpose_number_levels,
        transpose_row_width=out.transpose_row_width,
    )


@dataclass(frozen=True, slots=True)
class NativeAtaKktResult:
    """Canonical CSR sparsity and scatter plan for reduced conic KKT."""

    work_exceeded: bool
    total_work: int
    entry_rows: np.ndarray
    entry_columns: np.ndarray
    quadratic_positions: np.ndarray
    product_positions: np.ndarray
    product_left: np.ndarray
    product_right: np.ndarray
    product_weights: np.ndarray
    constraint_positions: np.ndarray
    constraint_edges: np.ndarray
    primal_diagonal: np.ndarray
    dual_diagonal: np.ndarray


def sparse_ata_kkt_pattern(
    n: int,
    m: int,
    zero_rows: np.ndarray,
    a_rows: np.ndarray,
    a_cols: np.ndarray,
    a_edges: np.ndarray,
    q_rows: np.ndarray,
    q_cols: np.ndarray,
    block_starts: np.ndarray,
    block_stops: np.ndarray,
    block_kinds: np.ndarray,
    /,
    *,
    max_symbolic_work: int,
) -> NativeAtaKktResult:
    """Build reduced conic KKT canonical CSR pattern and scatter routes."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_ata_kkt_pattern")
    c_zero = _contig_i64(zero_rows)
    c_ar = _contig_i64(a_rows)
    c_ac = _contig_i64(a_cols)
    c_ae = _contig_i64(a_edges)
    c_qr = _contig_i64(q_rows)
    c_qc = _contig_i64(q_cols)
    c_bs = _contig_i64(block_starts)
    c_be = _contig_i64(block_stops)
    c_bk = _contig_i32(block_kinds)

    probe = _PhxAtaKktOut()
    status = int(
        fn(
            n,
            m,
            c_zero.size,
            _ptr_i64(c_zero),
            _ptr_i64(c_ar),
            _ptr_i64(c_ac),
            _ptr_i64(c_ae),
            c_ar.size,
            _ptr_i64(c_qr),
            _ptr_i64(c_qc),
            c_qr.size,
            c_bs.size,
            _ptr_i64(c_bs),
            _ptr_i64(c_be),
            _ptr_i32(c_bk),
            max_symbolic_work,
            ctypes.byref(probe),
        )
    )
    empty_i32 = np.empty(0, dtype=np.int32)
    if probe.work_exceeded != 0:
        return NativeAtaKktResult(
            work_exceeded=True,
            total_work=probe.total_work,
            entry_rows=empty_i32,
            entry_columns=empty_i32,
            quadratic_positions=empty_i32,
            product_positions=empty_i32,
            product_left=empty_i32,
            product_right=empty_i32,
            product_weights=empty_i32,
            constraint_positions=empty_i32,
            constraint_edges=empty_i32,
            primal_diagonal=empty_i32,
            dual_diagonal=empty_i32,
        )
    if ComputeStatus(status) not in (ComputeStatus.OK, ComputeStatus.CAPACITY_EXCEEDED):
        _check_status(status, "phx_compute_sparse_ata_kkt_pattern")

    n_entries = probe.num_entries
    n_products = probe.num_products
    n_constraints = probe.num_constraints

    entry_rows = np.empty(n_entries, dtype=np.int32)
    entry_columns = np.empty(n_entries, dtype=np.int32)
    quadratic_positions = np.empty(c_qr.size, dtype=np.int32)
    product_positions = np.empty(n_products, dtype=np.int32)
    product_left = np.empty(n_products, dtype=np.int32)
    product_right = np.empty(n_products, dtype=np.int32)
    product_weights = np.empty(n_products, dtype=np.int32)
    constraint_positions = np.empty(n_constraints, dtype=np.int32)
    constraint_edges = np.empty(n_constraints, dtype=np.int32)
    primal_diagonal = np.empty(n, dtype=np.int32)
    dual_diagonal = np.empty(c_zero.size, dtype=np.int32)

    out = _PhxAtaKktOut(
        entry_capacity=n_entries,
        product_capacity=n_products,
        constraint_capacity=n_constraints,
        entry_rows=_ptr_i32(entry_rows),
        entry_columns=_ptr_i32(entry_columns),
        quadratic_positions=_ptr_i32(quadratic_positions),
        product_positions=_ptr_i32(product_positions),
        product_left=_ptr_i32(product_left),
        product_right=_ptr_i32(product_right),
        product_weights=_ptr_i32(product_weights),
        constraint_positions=_ptr_i32(constraint_positions),
        constraint_edges=_ptr_i32(constraint_edges),
        primal_diagonal=_ptr_i32(primal_diagonal),
        dual_diagonal=_ptr_i32(dual_diagonal),
    )
    status = int(
        fn(
            n,
            m,
            c_zero.size,
            _ptr_i64(c_zero),
            _ptr_i64(c_ar),
            _ptr_i64(c_ac),
            _ptr_i64(c_ae),
            c_ar.size,
            _ptr_i64(c_qr),
            _ptr_i64(c_qc),
            c_qr.size,
            c_bs.size,
            _ptr_i64(c_bs),
            _ptr_i64(c_be),
            _ptr_i32(c_bk),
            max_symbolic_work,
            ctypes.byref(out),
        )
    )
    _check_status(status, "phx_compute_sparse_ata_kkt_pattern")
    return NativeAtaKktResult(
        work_exceeded=False,
        total_work=out.total_work,
        entry_rows=entry_rows,
        entry_columns=entry_columns,
        quadratic_positions=quadratic_positions,
        product_positions=product_positions,
        product_left=product_left,
        product_right=product_right,
        product_weights=product_weights,
        constraint_positions=constraint_positions,
        constraint_edges=constraint_edges,
        primal_diagonal=primal_diagonal,
        dual_diagonal=dual_diagonal,
    )


@dataclass(frozen=True, slots=True)
class NativeAugmentedKktResult:
    """Canonical CSR sparsity and scatter routes for augmented bound-form KKT."""

    entry_rows: np.ndarray
    entry_columns: np.ndarray
    hessian_positions: np.ndarray
    equality_jacobian_positions: np.ndarray
    equality_jacobian_sources: np.ndarray
    general_jacobian_positions: np.ndarray
    general_jacobian_sources: np.ndarray
    primal_diagonal_positions: np.ndarray
    slack_diagonal_positions: np.ndarray
    equality_dual_diag_positions: np.ndarray
    general_dual_diag_positions: np.ndarray
    slack_constraint_positions: np.ndarray


def sparse_augmented_kkt_pattern(
    n: int,
    equality_indices: np.ndarray,
    general_indices: np.ndarray,
    h_rows: np.ndarray,
    h_cols: np.ndarray,
    j_rows: np.ndarray,
    j_cols: np.ndarray,
    /,
) -> NativeAugmentedKktResult:
    """Build canonical sorted CSR pattern for bound-form augmented KKT."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_augmented_kkt_pattern")
    c_eq = _contig_i32(equality_indices)
    c_gen = _contig_i32(general_indices)
    c_hr = _contig_i32(h_rows)
    c_hc = _contig_i32(h_cols)
    c_jr = _contig_i32(j_rows)
    c_jc = _contig_i32(j_cols)
    nc = c_eq.size
    nd = c_gen.size

    probe = _PhxAugmentedKktOut()
    status = int(
        fn(
            n,
            nc,
            nd,
            _ptr_i32(c_eq),
            _ptr_i32(c_gen),
            _ptr_i32(c_hr),
            _ptr_i32(c_hc),
            c_hr.size,
            _ptr_i32(c_jr),
            _ptr_i32(c_jc),
            c_jr.size,
            ctypes.byref(probe),
        )
    )
    if ComputeStatus(status) not in (ComputeStatus.OK, ComputeStatus.CAPACITY_EXCEEDED):
        _check_status(status, "phx_compute_sparse_augmented_kkt_pattern")

    n_entries = probe.num_entries
    n_eq = probe.num_equality_entries
    n_gen = probe.num_general_entries

    entry_rows = np.empty(n_entries, dtype=np.int32)
    entry_columns = np.empty(n_entries, dtype=np.int32)
    hessian_positions = np.empty(c_hr.size, dtype=np.int32)
    eq_pos = np.empty(n_eq, dtype=np.int32)
    eq_src = np.empty(n_eq, dtype=np.int32)
    gen_pos = np.empty(n_gen, dtype=np.int32)
    gen_src = np.empty(n_gen, dtype=np.int32)
    primal_diag = np.empty(n, dtype=np.int32)
    slack_diag = np.empty(nd, dtype=np.int32)
    eq_dual_diag = np.empty(nc, dtype=np.int32)
    gen_dual_diag = np.empty(nd, dtype=np.int32)
    slack_constraint = np.empty(2 * nd, dtype=np.int32)

    out = _PhxAugmentedKktOut(
        entry_capacity=n_entries,
        equality_capacity=n_eq,
        general_capacity=n_gen,
        entry_rows=_ptr_i32(entry_rows),
        entry_columns=_ptr_i32(entry_columns),
        hessian_positions=_ptr_i32(hessian_positions),
        equality_jacobian_positions=_ptr_i32(eq_pos),
        equality_jacobian_sources=_ptr_i32(eq_src),
        general_jacobian_positions=_ptr_i32(gen_pos),
        general_jacobian_sources=_ptr_i32(gen_src),
        primal_diagonal_positions=_ptr_i32(primal_diag),
        slack_diagonal_positions=_ptr_i32(slack_diag),
        equality_dual_diag_positions=_ptr_i32(eq_dual_diag),
        general_dual_diag_positions=_ptr_i32(gen_dual_diag),
        slack_constraint_positions=_ptr_i32(slack_constraint),
    )
    status = int(
        fn(
            n,
            nc,
            nd,
            _ptr_i32(c_eq),
            _ptr_i32(c_gen),
            _ptr_i32(c_hr),
            _ptr_i32(c_hc),
            c_hr.size,
            _ptr_i32(c_jr),
            _ptr_i32(c_jc),
            c_jr.size,
            ctypes.byref(out),
        )
    )
    _check_status(status, "phx_compute_sparse_augmented_kkt_pattern")
    return NativeAugmentedKktResult(
        entry_rows=entry_rows,
        entry_columns=entry_columns,
        hessian_positions=hessian_positions,
        equality_jacobian_positions=eq_pos,
        equality_jacobian_sources=eq_src,
        general_jacobian_positions=gen_pos,
        general_jacobian_sources=gen_src,
        primal_diagonal_positions=primal_diag,
        slack_diagonal_positions=slack_diag,
        equality_dual_diag_positions=eq_dual_diag,
        general_dual_diag_positions=gen_dual_diag,
        slack_constraint_positions=slack_constraint,
    )


# -------------------------------------------------------- Supernodal Numeric


def _build_supernodal_view(
    *,
    size: int,
    factor_size: int,
    input_nnz: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray,
    row_offsets: np.ndarray,
    value_offsets: np.ndarray,
    elimination: np.ndarray | None = None,
    rows: np.ndarray | None = None,
    update_offsets: np.ndarray | None = None,
    relative: np.ndarray | None = None,
    contiguous_update: np.ndarray | None = None,
    child_counts: np.ndarray | None = None,
    input_sources: np.ndarray | None = None,
    input_targets: np.ndarray | None = None,
    input_conjugate: np.ndarray | None = None,
    diagonal_targets: np.ndarray | None = None,
) -> tuple[_PhxSupernodalView, tuple[np.ndarray, ...]]:
    """Build a contiguous ``_PhxSupernodalView`` and return keep-alive buffers."""
    keep: list[np.ndarray] = []

    def _k64(arr: np.ndarray | None) -> Any:
        if arr is None:
            return ctypes.cast(0, _PI64)
        c = _contig_i64(arr)
        keep.append(c)
        return _ptr_i64(c)

    def _ku8(arr: np.ndarray | None) -> Any:
        if arr is None:
            return ctypes.cast(0, _PU8)
        c = _contig_u8(arr)
        keep.append(c)
        return _ptr_u8(c)

    c_sn_cols = _contig_i64(supernode_columns)
    keep.append(c_sn_cols)
    view = _PhxSupernodalView(
        size=size,
        num_supernodes=c_sn_cols.size - 1,
        factor_size=factor_size,
        input_nnz=input_nnz,
        num_entries=0 if input_sources is None else input_sources.size,
        rows_len=0 if rows is None else rows.size,
        relative_len=0 if relative is None else relative.size,
        front_entries=front_entries,
        stack_entries=stack_entries,
        elimination=_k64(elimination),
        supernode_columns=_ptr_i64(c_sn_cols),
        row_offsets=_k64(row_offsets),
        rows=_k64(rows),
        value_offsets=_k64(value_offsets),
        update_offsets=_k64(update_offsets),
        relative=_k64(relative),
        contiguous_update=_ku8(contiguous_update),
        child_counts=_k64(child_counts),
        input_sources=_k64(input_sources),
        input_targets=_k64(input_targets),
        input_conjugate=_ku8(input_conjugate),
        diagonal_targets=_k64(diagonal_targets),
    )
    return view, tuple(keep)


def supernodal_factor(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray,
    row_offsets: np.ndarray,
    value_offsets: np.ndarray,
    update_offsets: np.ndarray,
    relative: np.ndarray,
    contiguous_update: np.ndarray,
    child_counts: np.ndarray,
    input_sources: np.ndarray,
    input_targets: np.ndarray,
    input_conjugate: np.ndarray,
    diagonal_targets: np.ndarray,
    values: np.ndarray,
    diagonal_shift: float,
    pivot_tolerance: float,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Run native multifrontal supernodal Cholesky factorization."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_supernodal_factor")
    c_values = np.ascontiguousarray(values)
    dt = _dtype_code(c_values.dtype)
    rdtype = _real_dtype(c_values.dtype)
    batch_shape = c_values.shape[:-1]
    batch_count = prod(batch_shape) if batch_shape else 1
    input_nnz = c_values.shape[-1]

    view, _keep = _build_supernodal_view(
        size=size,
        factor_size=factor_size,
        input_nnz=input_nnz,
        front_entries=front_entries,
        stack_entries=stack_entries,
        supernode_columns=supernode_columns,
        row_offsets=row_offsets,
        value_offsets=value_offsets,
        update_offsets=update_offsets,
        relative=relative,
        contiguous_update=contiguous_update,
        child_counts=child_counts,
        input_sources=input_sources,
        input_targets=input_targets,
        input_conjugate=input_conjugate,
        diagonal_targets=diagonal_targets,
    )
    out_panels = np.empty((*batch_shape, factor_size), dtype=c_values.dtype)
    out_status = np.empty(batch_shape, dtype=np.int32)
    out_min_pivot = np.empty(batch_shape, dtype=rdtype)
    out_replaced = np.empty(batch_shape, dtype=np.int32)
    out_rejected = np.empty(batch_shape, dtype=np.int32)
    out_nonzeros = np.empty(batch_shape, dtype=np.int32)
    out_finite_u8 = np.empty(batch_shape, dtype=np.uint8)
    out_min_pos = np.empty(batch_shape, dtype=np.int32)
    out_pivot_kinds = np.empty((*batch_shape, size), dtype=np.int8)

    status = int(
        fn(
            int(dt),
            batch_count,
            ctypes.byref(view),
            _ptr_void(c_values),
            diagonal_shift,
            pivot_tolerance,
            1 if allow_replacement else 0,
            replacement_value,
            _ptr_void(out_panels),
            _ptr_i32(out_status),
            _ptr_void(out_min_pivot),
            _ptr_i32(out_replaced),
            _ptr_i32(out_rejected),
            _ptr_i32(out_nonzeros),
            _ptr_u8(out_finite_u8),
            _ptr_i32(out_min_pos),
            _ptr_i8(out_pivot_kinds),
        )
    )
    _check_status(status, "phx_compute_supernodal_factor")
    return (
        out_panels,
        out_status,
        out_min_pivot,
        out_replaced,
        out_rejected,
        out_nonzeros,
        out_finite_u8.astype(np.bool_, copy=True),
        out_min_pos,
        out_pivot_kinds,
    )


def supernodal_admit(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray,
    row_offsets: np.ndarray,
    value_offsets: np.ndarray,
    update_offsets: np.ndarray,
    relative: np.ndarray,
    contiguous_update: np.ndarray,
    child_counts: np.ndarray,
    input_sources: np.ndarray,
    input_targets: np.ndarray,
    input_conjugate: np.ndarray,
    diagonal_targets: np.ndarray,
    values: np.ndarray,
    diagonal_shift: float,
    pivot_tolerance: float,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run native multifrontal supernodal admission without panel output."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_supernodal_admit")
    c_values = np.ascontiguousarray(values)
    dt = _dtype_code(c_values.dtype)
    rdtype = _real_dtype(c_values.dtype)
    batch_shape = c_values.shape[:-1]
    batch_count = prod(batch_shape) if batch_shape else 1
    input_nnz = c_values.shape[-1]

    view, _keep = _build_supernodal_view(
        size=size,
        factor_size=factor_size,
        input_nnz=input_nnz,
        front_entries=front_entries,
        stack_entries=stack_entries,
        supernode_columns=supernode_columns,
        row_offsets=row_offsets,
        value_offsets=value_offsets,
        update_offsets=update_offsets,
        relative=relative,
        contiguous_update=contiguous_update,
        child_counts=child_counts,
        input_sources=input_sources,
        input_targets=input_targets,
        input_conjugate=input_conjugate,
        diagonal_targets=diagonal_targets,
    )
    out_status = np.empty(batch_shape, dtype=np.int32)
    out_min_pivot = np.empty(batch_shape, dtype=rdtype)
    out_replaced = np.empty(batch_shape, dtype=np.int32)
    out_rejected = np.empty(batch_shape, dtype=np.int32)
    out_finite_u8 = np.empty(batch_shape, dtype=np.uint8)

    status = int(
        fn(
            int(dt),
            batch_count,
            ctypes.byref(view),
            _ptr_void(c_values),
            diagonal_shift,
            pivot_tolerance,
            1 if allow_replacement else 0,
            replacement_value,
            _ptr_i32(out_status),
            _ptr_void(out_min_pivot),
            _ptr_i32(out_replaced),
            _ptr_i32(out_rejected),
            _ptr_u8(out_finite_u8),
        )
    )
    _check_status(status, "phx_compute_supernodal_admit")
    return (
        out_status,
        out_min_pivot,
        out_replaced,
        out_rejected,
        out_finite_u8.astype(np.bool_, copy=True),
    )


def supernodal_solve(
    *,
    size: int,
    factor_size: int,
    elimination: np.ndarray,
    supernode_columns: np.ndarray,
    row_offsets: np.ndarray,
    rows: np.ndarray,
    value_offsets: np.ndarray,
    panels: np.ndarray,
    rhs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run native supernodal triangular solve (supports mixed factor/RHS dtypes)."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_supernodal_solve")
    out_dtype = np.result_type(panels.dtype, rhs.dtype)
    panel_batch = panels.shape[:-1]
    rhs_batch = rhs.shape[:-2]
    batch_shape = np.broadcast_shapes(panel_batch, rhs_batch)
    batch_count = prod(batch_shape) if batch_shape else 1
    nrhs = rhs.shape[-1]

    c_panels = np.ascontiguousarray(np.broadcast_to(panels, (*batch_shape, factor_size)))
    c_rhs = np.ascontiguousarray(np.broadcast_to(rhs, (*batch_shape, size, nrhs)))
    p_dt = _dtype_code(c_panels.dtype)
    r_dt = _dtype_code(c_rhs.dtype)
    o_dt = _dtype_code(out_dtype)

    view, _keep = _build_supernodal_view(
        size=size,
        factor_size=factor_size,
        input_nnz=0,
        front_entries=0,
        stack_entries=0,
        supernode_columns=supernode_columns,
        row_offsets=row_offsets,
        value_offsets=value_offsets,
        elimination=elimination,
        rows=rows,
    )
    out_solution = np.empty((*batch_shape, size, nrhs), dtype=out_dtype)
    out_fwd = np.empty(batch_shape, dtype=np.int32)
    out_bwd = np.empty(batch_shape, dtype=np.int32)

    status = int(
        fn(
            int(p_dt),
            int(r_dt),
            int(o_dt),
            batch_count,
            nrhs,
            ctypes.byref(view),
            _ptr_void(c_panels),
            _ptr_void(c_rhs),
            _ptr_void(out_solution),
            _ptr_i32(out_fwd),
            _ptr_i32(out_bwd),
        )
    )
    _check_status(status, "phx_compute_supernodal_solve")
    return out_solution, out_fwd, out_bwd


def supernodal_tangent(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray,
    row_offsets: np.ndarray,
    value_offsets: np.ndarray,
    update_offsets: np.ndarray,
    relative: np.ndarray,
    contiguous_update: np.ndarray,
    child_counts: np.ndarray,
    panels: np.ndarray,
    pivot_kinds: np.ndarray,
    seed: np.ndarray,
) -> np.ndarray:
    """Run native multifrontal supernodal Cholesky tangent pushforward."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_supernodal_tangent")
    out_dtype = np.result_type(panels.dtype, seed.dtype)
    batch_shape = np.broadcast_shapes(panels.shape[:-1], pivot_kinds.shape[:-1], seed.shape[:-1])
    batch_count = prod(batch_shape) if batch_shape else 1

    c_panels = np.ascontiguousarray(np.broadcast_to(panels, (*batch_shape, factor_size)))
    c_kinds = np.ascontiguousarray(
        np.broadcast_to(pivot_kinds, (*batch_shape, size)), dtype=np.int8
    )
    c_seed = np.ascontiguousarray(np.broadcast_to(seed, (*batch_shape, factor_size)))

    view, _keep = _build_supernodal_view(
        size=size,
        factor_size=factor_size,
        input_nnz=0,
        front_entries=front_entries,
        stack_entries=stack_entries,
        supernode_columns=supernode_columns,
        row_offsets=row_offsets,
        value_offsets=value_offsets,
        update_offsets=update_offsets,
        relative=relative,
        contiguous_update=contiguous_update,
        child_counts=child_counts,
    )
    out_tangents = np.empty((*batch_shape, factor_size), dtype=out_dtype)
    status = int(
        fn(
            int(_dtype_code(c_panels.dtype)),
            int(_dtype_code(c_seed.dtype)),
            int(_dtype_code(out_dtype)),
            batch_count,
            ctypes.byref(view),
            _ptr_void(c_panels),
            _ptr_i8(c_kinds),
            _ptr_void(c_seed),
            _ptr_void(out_tangents),
        )
    )
    _check_status(status, "phx_compute_supernodal_tangent")
    return out_tangents


def supernodal_product(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray,
    row_offsets: np.ndarray,
    value_offsets: np.ndarray,
    update_offsets: np.ndarray,
    relative: np.ndarray,
    contiguous_update: np.ndarray,
    child_counts: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """Run native multifrontal symmetric panel product ``U V^H + V U^H``."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_supernodal_product")
    out_dtype = np.result_type(left.dtype, right.dtype)
    batch_shape = np.broadcast_shapes(left.shape[:-1], right.shape[:-1])
    batch_count = prod(batch_shape) if batch_shape else 1

    c_left = np.ascontiguousarray(np.broadcast_to(left, (*batch_shape, factor_size)))
    c_right = np.ascontiguousarray(np.broadcast_to(right, (*batch_shape, factor_size)))
    view, _keep = _build_supernodal_view(
        size=size,
        factor_size=factor_size,
        input_nnz=0,
        front_entries=front_entries,
        stack_entries=stack_entries,
        supernode_columns=supernode_columns,
        row_offsets=row_offsets,
        value_offsets=value_offsets,
        update_offsets=update_offsets,
        relative=relative,
        contiguous_update=contiguous_update,
        child_counts=child_counts,
    )
    out_product = np.empty((*batch_shape, factor_size), dtype=out_dtype)
    status = int(
        fn(
            int(_dtype_code(c_left.dtype)),
            int(_dtype_code(c_right.dtype)),
            int(_dtype_code(out_dtype)),
            batch_count,
            ctypes.byref(view),
            _ptr_void(c_left),
            _ptr_void(c_right),
            _ptr_void(out_product),
        )
    )
    _check_status(status, "phx_compute_supernodal_product")
    return out_product


# ------------------------------------------- Unpadded CSR ILU/IC & SpTRSV


def sparse_csr_trsv(
    *,
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    diagonal_positions: np.ndarray,
    values: np.ndarray,
    rhs: np.ndarray,
    is_upper: bool,
    unit_diagonal: bool,
    conjugate: bool,
    pivot_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run native unpadded CSR triangular solve."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_sparse_csr_trsv")
    dtype = np.result_type(values.dtype, rhs.dtype)
    batch_shape = np.broadcast_shapes(values.shape[:-1], rhs.shape[:-2])
    batch_count = prod(batch_shape) if batch_shape else 1
    nrhs = rhs.shape[-1]
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_diag = _contig_i64(diagonal_positions)
    c_vals = np.ascontiguousarray(
        np.broadcast_to(values, (*batch_shape, c_indices.size)), dtype=dtype
    )
    c_rhs = np.ascontiguousarray(
        np.broadcast_to(rhs, (*batch_shape, size, nrhs)), dtype=dtype
    )
    out_sol = np.empty((*batch_shape, size, nrhs), dtype=dtype)
    out_status = np.empty(batch_shape, dtype=np.int32)
    out_min_pivot = np.empty(batch_shape, dtype=_real_dtype(dtype))
    out_finite_u8 = np.empty(batch_shape, dtype=np.uint8)
    status = int(
        fn(
            int(_dtype_code(dtype)),
            batch_count,
            size,
            c_indices.size,
            nrhs,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            _ptr_i64(c_diag),
            _ptr_void(c_vals),
            _ptr_void(c_rhs),
            1 if is_upper else 0,
            1 if unit_diagonal else 0,
            1 if conjugate else 0,
            pivot_tolerance,
            _ptr_void(out_sol),
            _ptr_i32(out_status),
            _ptr_void(out_min_pivot),
            _ptr_u8(out_finite_u8),
        )
    )
    _check_status(status, "phx_compute_sparse_csr_trsv")
    return out_sol, out_status, out_min_pivot, out_finite_u8.astype(np.bool_, copy=True)


def _sparse_csr_factor_common(
    symbol: str,
    *,
    size: int,
    factor_indptr: np.ndarray,
    factor_indices: np.ndarray,
    factor_rows: np.ndarray,
    diagonal_positions: np.ndarray,
    input_positions: np.ndarray,
    input_conjugate: np.ndarray,
    column_offsets: np.ndarray,
    column_positions: np.ndarray,
    input_values: np.ndarray,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, symbol)
    c_vals = np.ascontiguousarray(input_values)
    dt = _dtype_code(c_vals.dtype)
    batch_shape = c_vals.shape[:-1]
    batch_count = prod(batch_shape) if batch_shape else 1
    c_f_indptr = _contig_i64(factor_indptr)
    c_f_indices = _contig_i64(factor_indices)
    c_f_rows = _contig_i64(factor_rows)
    c_diag = _contig_i64(diagonal_positions)
    c_in_pos = _contig_i64(input_positions)
    c_in_conj = _contig_u8(input_conjugate)
    c_col_off = _contig_i64(column_offsets)
    c_col_pos = _contig_i64(column_positions)

    factor_nnz = c_f_indices.size
    out_vals = np.empty((*batch_shape, factor_nnz), dtype=c_vals.dtype)
    out_status = np.empty(batch_shape, dtype=np.int32)
    out_min_pivot = np.empty(batch_shape, dtype=_real_dtype(c_vals.dtype))
    out_replaced = np.empty(batch_shape, dtype=np.int32)
    out_rejected = np.empty(batch_shape, dtype=np.int32)
    out_dropped = np.empty(batch_shape, dtype=np.int32)
    status = int(
        fn(
            int(dt),
            batch_count,
            size,
            factor_nnz,
            c_vals.shape[-1],
            c_col_pos.size,
            _ptr_i64(c_f_indptr),
            _ptr_i64(c_f_indices),
            _ptr_i64(c_f_rows),
            _ptr_i64(c_diag),
            _ptr_i64(c_in_pos),
            _ptr_u8(c_in_conj),
            _ptr_i64(c_col_off),
            _ptr_i64(c_col_pos),
            _ptr_void(c_vals),
            diagonal_shift,
            pivot_tolerance,
            drop_tolerance,
            -1 if maximum_fill_per_row is None else maximum_fill_per_row,
            1 if allow_replacement else 0,
            replacement_value,
            _ptr_void(out_vals),
            _ptr_i32(out_status),
            _ptr_void(out_min_pivot),
            _ptr_i32(out_replaced),
            _ptr_i32(out_rejected),
            _ptr_i32(out_dropped),
        )
    )
    _check_status(status, symbol)
    return out_vals, out_status, out_min_pivot, out_replaced, out_rejected, out_dropped


def sparse_csr_ilu(
    *,
    size: int,
    factor_indptr: np.ndarray,
    factor_indices: np.ndarray,
    factor_rows: np.ndarray,
    diagonal_positions: np.ndarray,
    input_positions: np.ndarray,
    input_conjugate: np.ndarray,
    column_offsets: np.ndarray,
    column_positions: np.ndarray,
    input_values: np.ndarray,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run native unpadded CSR ILU(k)/ILUT/LU elimination."""
    return _sparse_csr_factor_common(
        "phx_compute_sparse_csr_ilu",
        size=size,
        factor_indptr=factor_indptr,
        factor_indices=factor_indices,
        factor_rows=factor_rows,
        diagonal_positions=diagonal_positions,
        input_positions=input_positions,
        input_conjugate=input_conjugate,
        column_offsets=column_offsets,
        column_positions=column_positions,
        input_values=input_values,
        diagonal_shift=diagonal_shift,
        pivot_tolerance=pivot_tolerance,
        drop_tolerance=drop_tolerance,
        maximum_fill_per_row=maximum_fill_per_row,
        allow_replacement=allow_replacement,
        replacement_value=replacement_value,
    )


def sparse_csr_ic(
    *,
    size: int,
    factor_indptr: np.ndarray,
    factor_indices: np.ndarray,
    factor_rows: np.ndarray,
    diagonal_positions: np.ndarray,
    input_positions: np.ndarray,
    input_conjugate: np.ndarray,
    column_offsets: np.ndarray,
    column_positions: np.ndarray,
    input_values: np.ndarray,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run native unpadded CSR IC(k)/Cholesky elimination."""
    return _sparse_csr_factor_common(
        "phx_compute_sparse_csr_ic",
        size=size,
        factor_indptr=factor_indptr,
        factor_indices=factor_indices,
        factor_rows=factor_rows,
        diagonal_positions=diagonal_positions,
        input_positions=input_positions,
        input_conjugate=input_conjugate,
        column_offsets=column_offsets,
        column_positions=column_positions,
        input_values=input_values,
        diagonal_shift=diagonal_shift,
        pivot_tolerance=pivot_tolerance,
        drop_tolerance=drop_tolerance,
        maximum_fill_per_row=maximum_fill_per_row,
        allow_replacement=allow_replacement,
        replacement_value=replacement_value,
    )


# --------------------------------------------------------------- CPU AMG Setup


def amg_strength_graph(
    mode: AmgStrengthMode,
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    /,
    *,
    num_blocks: int | None = None,
    block_offsets: np.ndarray | None = None,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Build symmetrized AMG strength graph in sorted CSR."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_amg_strength_graph")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_vals = np.ascontiguousarray(values)
    dt = _dtype_code(c_vals.dtype)
    nb = size if num_blocks is None else num_blocks
    c_blocks = None if block_offsets is None else _contig_i64(block_offsets)

    out_indptr = np.empty(nb + 1, dtype=np.int64)
    out_in_degree = (
        np.empty(nb, dtype=np.int64)
        if mode is AmgStrengthMode.PAIRWISE_NOTAY_DOUBLE
        else None
    )
    out_nnz = _I64(0)
    # First guess: <= 2 * nnz (for undirected symmetrization); retry on capacity_exceeded.
    cap = max(1, 2 * c_indices.size)
    out_indices = np.empty(cap, dtype=np.int64)
    out_weights = np.empty(cap, dtype=np.float64)
    status = int(
        fn(
            int(dt),
            int(mode),
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            _ptr_void(c_vals),
            c_indices.size,
            nb,
            _ptr_i64(c_blocks),
            threshold,
            cap,
            _ptr_i64(out_indptr),
            _ptr_i64(out_indices),
            _ptr_f64(out_weights),
            ctypes.byref(out_nnz),
            _ptr_i64(out_in_degree),
        )
    )
    if ComputeStatus(status) is ComputeStatus.CAPACITY_EXCEEDED:
        cap = out_nnz.value
        out_indices = np.empty(cap, dtype=np.int64)
        out_weights = np.empty(cap, dtype=np.float64)
        status = int(
            fn(
                int(dt),
                int(mode),
                size,
                _ptr_i64(c_indptr),
                _ptr_i64(c_indices),
                _ptr_void(c_vals),
                c_indices.size,
                nb,
                _ptr_i64(c_blocks),
                threshold,
                cap,
                _ptr_i64(out_indptr),
                _ptr_i64(out_indices),
                _ptr_f64(out_weights),
                ctypes.byref(out_nnz),
                _ptr_i64(out_in_degree),
            )
        )
    _check_status(status, "phx_compute_amg_strength_graph")
    nnz = out_nnz.value
    return (
        out_indptr,
        out_indices[:nnz].copy(),
        out_weights[:nnz].copy(),
        out_in_degree,
    )


def amg_vanek_aggregates(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    /,
) -> tuple[np.ndarray, int]:
    """Run native 3-pass Vanek-Mandel-Brezina greedy aggregation."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_amg_vanek_aggregates")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_weights = np.ascontiguousarray(weights, dtype=np.float64)
    out_agg = np.empty(size, dtype=np.int64)
    out_num = _I64(0)
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            _ptr_f64(c_weights),
            c_indices.size,
            _ptr_i64(out_agg),
            ctypes.byref(out_num),
        )
    )
    _check_status(status, "phx_compute_amg_vanek_aggregates")
    return out_agg, out_num.value


def amg_pairwise_match(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    /,
    *,
    drop_isolated: bool = False,
    node_priority: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Run native deterministic heavy-edge / Notay pairwise matching."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_amg_pairwise_match")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_weights = np.ascontiguousarray(weights, dtype=np.float64)
    c_prio = None if node_priority is None else _contig_i64(node_priority)
    out_agg = np.empty(size, dtype=np.int64)
    out_coarse = _I64(0)
    status = int(
        fn(
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            _ptr_f64(c_weights),
            c_indices.size,
            1 if drop_isolated else 0,
            _ptr_i64(c_prio),
            _ptr_i64(out_agg),
            ctypes.byref(out_coarse),
        )
    )
    _check_status(status, "phx_compute_amg_pairwise_match")
    return out_agg, out_coarse.value


def amg_tentative_prolongator(
    n_fine: int,
    num_aggregates: int,
    aggregate: np.ndarray,
    candidates: np.ndarray,
    /,
    *,
    rank_tolerance: float | None = None,
    parallelism: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build tentative prolongator CSR and coarse near-nullspace via parallel QR."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_amg_tentative_prolongator")
    c_agg = _contig_i64(aggregate)
    c_cand = np.ascontiguousarray(candidates)
    dt = _dtype_code(c_cand.dtype)
    n_candidates = c_cand.shape[1]

    out_indptr = np.empty(n_fine + 1, dtype=np.int64)
    max_nnz = n_fine * n_candidates
    out_indices = np.empty(max_nnz, dtype=np.int64)
    out_values = np.empty(max_nnz, dtype=c_cand.dtype)
    out_nnz = _I64(0)
    max_coarse = num_aggregates * n_candidates
    out_coarse = np.empty((max_coarse, n_candidates), dtype=c_cand.dtype)
    out_coarse_size = _I64(0)
    out_ranks = np.empty(num_aggregates, dtype=np.int64)
    status = int(
        fn(
            int(dt),
            n_fine,
            n_candidates,
            num_aggregates,
            _ptr_i64(c_agg),
            _ptr_void(c_cand),
            0 if rank_tolerance is None else 1,
            0.0 if rank_tolerance is None else rank_tolerance,
            parallelism,
            _ptr_i64(out_indptr),
            _ptr_i64(out_indices),
            _ptr_void(out_values),
            ctypes.byref(out_nnz),
            _ptr_void(out_coarse),
            ctypes.byref(out_coarse_size),
            _ptr_i64(out_ranks),
        )
    )
    _check_status(status, "phx_compute_amg_tentative_prolongator")
    nnz = out_nnz.value
    coarse_size = out_coarse_size.value
    return (
        out_indptr,
        out_indices[:nnz].copy(),
        out_values[:nnz].copy(),
        out_coarse[:coarse_size].copy(),
        out_ranks,
    )


def amg_arnoldi_radius(
    size: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    /,
    *,
    max_steps: int = 15,
) -> float:
    """Estimate spectral radius of ``D^{-1} A`` via deterministic MGS Arnoldi."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_amg_arnoldi_radius")
    c_indptr = _contig_i64(indptr)
    c_indices = _contig_i64(indices)
    c_vals = np.ascontiguousarray(values)
    dt = _dtype_code(c_vals.dtype)
    out_radius = _F64(0.0)
    status = int(
        fn(
            int(dt),
            size,
            _ptr_i64(c_indptr),
            _ptr_i64(c_indices),
            _ptr_void(c_vals),
            c_indices.size,
            max_steps,
            ctypes.byref(out_radius),
        )
    )
    _check_status(status, "phx_compute_amg_arnoldi_radius")
    return float(out_radius.value)


def amg_galerkin_rap(
    *,
    r_rows: int,
    a_rows: int,
    a_cols: int,
    p_cols: int,
    r_indptr: np.ndarray | None,
    r_indices: np.ndarray | None,
    r_values: np.ndarray | None,
    a_indptr: np.ndarray,
    a_indices: np.ndarray,
    a_values: np.ndarray,
    p_indptr: np.ndarray,
    p_indices: np.ndarray,
    p_values: np.ndarray,
    drop_zeros: bool = True,
    parallelism: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute multi-threaded CSR ``R @ A @ P`` (or ``A @ P`` when ``r_indptr`` is None)."""
    lib = load_compute()
    fn = _bind_sparse_symbol(lib, "phx_compute_amg_galerkin_rap")
    dtype = (
        np.result_type(a_values.dtype, p_values.dtype)
        if r_values is None
        else np.result_type(r_values.dtype, a_values.dtype, p_values.dtype)
    )
    dt = _dtype_code(dtype)
    c_r_indptr = None if r_indptr is None else _contig_i64(r_indptr)
    c_r_indices = None if r_indices is None else _contig_i64(r_indices)
    c_r_values = None if r_values is None else np.ascontiguousarray(r_values, dtype=dtype)
    c_a_indptr = _contig_i64(a_indptr)
    c_a_indices = _contig_i64(a_indices)
    c_a_values = np.ascontiguousarray(a_values, dtype=dtype)
    c_p_indptr = _contig_i64(p_indptr)
    c_p_indices = _contig_i64(p_indices)
    c_p_values = np.ascontiguousarray(p_values, dtype=dtype)

    out_rows = a_rows if c_r_indptr is None else r_rows
    out_indptr = np.empty(out_rows + 1, dtype=np.int64)
    out_nnz = _I64(0)
    r_nnz = 0 if c_r_indices is None else c_r_indices.size

    # First pass with zero capacity gives exact output nnz and indptr.
    status = int(
        fn(
            int(dt),
            r_rows,
            a_rows,
            a_cols,
            p_cols,
            _ptr_i64(c_r_indptr),
            _ptr_i64(c_r_indices),
            _ptr_void(c_r_values),
            r_nnz,
            _ptr_i64(c_a_indptr),
            _ptr_i64(c_a_indices),
            _ptr_void(c_a_values),
            c_a_indices.size,
            _ptr_i64(c_p_indptr),
            _ptr_i64(c_p_indices),
            _ptr_void(c_p_values),
            c_p_indices.size,
            1 if drop_zeros else 0,
            parallelism,
            0,
            _ptr_i64(out_indptr),
            ctypes.cast(0, _PI64),
            ctypes.c_void_p(0),
            ctypes.byref(out_nnz),
        )
    )
    if ComputeStatus(status) not in (ComputeStatus.OK, ComputeStatus.CAPACITY_EXCEEDED):
        _check_status(status, "phx_compute_amg_galerkin_rap")

    nnz = out_nnz.value
    out_indices = np.empty(nnz, dtype=np.int64)
    out_values = np.empty(nnz, dtype=dtype)
    if nnz > 0:
        status = int(
            fn(
                int(dt),
                r_rows,
                a_rows,
                a_cols,
                p_cols,
                _ptr_i64(c_r_indptr),
                _ptr_i64(c_r_indices),
                _ptr_void(c_r_values),
                r_nnz,
                _ptr_i64(c_a_indptr),
                _ptr_i64(c_a_indices),
                _ptr_void(c_a_values),
                c_a_indices.size,
                _ptr_i64(c_p_indptr),
                _ptr_i64(c_p_indices),
                _ptr_void(c_p_values),
                c_p_indices.size,
                1 if drop_zeros else 0,
                parallelism,
                nnz,
                _ptr_i64(out_indptr),
                _ptr_i64(out_indices),
                _ptr_void(out_values),
                ctypes.byref(out_nnz),
            )
        )
        _check_status(status, "phx_compute_amg_galerkin_rap")
    return out_indptr, out_indices, out_values


# ----------------------------------------------------------- CPU XLA FFI


def _ffi_call(
    target_name: str,
    result_types: Any,
    operands: tuple[Array, ...],
    attributes: Mapping[str, object],
    /,
) -> Any:
    register_cpu_ffi_targets()
    return jax.ffi.ffi_call(
        target_name,
        result_types,
        vmap_method="broadcast_all",
    )(*operands, **attributes)


def _as_i64_operand(array: np.ndarray | Array, /) -> Array:
    return jnp.asarray(array, dtype=jnp.int64)


def _as_u8_operand(array: np.ndarray | Array, /) -> Array:
    return jnp.asarray(array, dtype=jnp.uint8)


def ffi_supernodal_factor(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray | Array,
    row_offsets: np.ndarray | Array,
    value_offsets: np.ndarray | Array,
    update_offsets: np.ndarray | Array,
    relative: np.ndarray | Array,
    contiguous_update: np.ndarray | Array,
    child_counts: np.ndarray | Array,
    input_sources: np.ndarray | Array,
    input_targets: np.ndarray | Array,
    input_conjugate: np.ndarray | Array,
    diagonal_targets: np.ndarray | Array,
    values: Array,
    diagonal_shift: float,
    pivot_tolerance: float,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Call stateless CPU XLA FFI supernodal Cholesky factorization."""
    batch_shape = values.shape[:-1]
    dtype = np.dtype(values.dtype)
    rdtype = _real_dtype(dtype)
    target = f"phydrax_cpu_supernodal_factor_{_ffi_suffix(dtype)}"
    result_types = (
        jax.ShapeDtypeStruct((*batch_shape, factor_size), dtype),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, rdtype),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.bool_),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct((*batch_shape, size), jnp.int8),
    )
    operands = (
        _as_i64_operand(supernode_columns),
        _as_i64_operand(row_offsets),
        _as_i64_operand(value_offsets),
        _as_i64_operand(update_offsets),
        _as_i64_operand(relative),
        _as_u8_operand(contiguous_update),
        _as_i64_operand(child_counts),
        _as_i64_operand(input_sources),
        _as_i64_operand(input_targets),
        _as_u8_operand(input_conjugate),
        _as_i64_operand(diagonal_targets),
        values,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "factor_size": np.int64(factor_size),
        "front_entries": np.int64(front_entries),
        "stack_entries": np.int64(stack_entries),
        "diagonal_shift": np.float64(diagonal_shift),
        "pivot_tolerance": np.float64(pivot_tolerance),
        "allow_replacement": np.int64(1 if allow_replacement else 0),
        "replacement_value": np.float64(replacement_value),
    }
    return tuple(_ffi_call(target, result_types, operands, attrs))


def ffi_supernodal_admit(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray | Array,
    row_offsets: np.ndarray | Array,
    value_offsets: np.ndarray | Array,
    update_offsets: np.ndarray | Array,
    relative: np.ndarray | Array,
    contiguous_update: np.ndarray | Array,
    child_counts: np.ndarray | Array,
    input_sources: np.ndarray | Array,
    input_targets: np.ndarray | Array,
    input_conjugate: np.ndarray | Array,
    diagonal_targets: np.ndarray | Array,
    values: Array,
    diagonal_shift: float,
    pivot_tolerance: float,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[Array, Array, Array, Array, Array]:
    """Call stateless CPU XLA FFI supernodal Cholesky admission."""
    batch_shape = values.shape[:-1]
    dtype = np.dtype(values.dtype)
    rdtype = _real_dtype(dtype)
    target = f"phydrax_cpu_supernodal_admit_{_ffi_suffix(dtype)}"
    result_types = (
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, rdtype),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.bool_),
    )
    operands = (
        _as_i64_operand(supernode_columns),
        _as_i64_operand(row_offsets),
        _as_i64_operand(value_offsets),
        _as_i64_operand(update_offsets),
        _as_i64_operand(relative),
        _as_u8_operand(contiguous_update),
        _as_i64_operand(child_counts),
        _as_i64_operand(input_sources),
        _as_i64_operand(input_targets),
        _as_u8_operand(input_conjugate),
        _as_i64_operand(diagonal_targets),
        values,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "factor_size": np.int64(factor_size),
        "front_entries": np.int64(front_entries),
        "stack_entries": np.int64(stack_entries),
        "diagonal_shift": np.float64(diagonal_shift),
        "pivot_tolerance": np.float64(pivot_tolerance),
        "allow_replacement": np.int64(1 if allow_replacement else 0),
        "replacement_value": np.float64(replacement_value),
    }
    return tuple(_ffi_call(target, result_types, operands, attrs))


def ffi_supernodal_solve(
    *,
    size: int,
    factor_size: int,
    elimination: np.ndarray | Array,
    supernode_columns: np.ndarray | Array,
    row_offsets: np.ndarray | Array,
    rows: np.ndarray | Array,
    value_offsets: np.ndarray | Array,
    panels: Array,
    rhs: Array,
) -> tuple[Array, Array, Array]:
    """Call stateless CPU XLA FFI supernodal Cholesky solve."""
    out_dtype = jnp.result_type(panels.dtype, rhs.dtype)
    batch_shape = jnp.broadcast_shapes(panels.shape[:-1], rhs.shape[:-2])
    nrhs = rhs.shape[-1]
    panels_b = jnp.broadcast_to(panels.astype(out_dtype), (*batch_shape, factor_size))
    rhs_b = jnp.broadcast_to(rhs.astype(out_dtype), (*batch_shape, size, nrhs))
    target = f"phydrax_cpu_supernodal_solve_{_ffi_suffix(np.dtype(out_dtype))}"
    result_types = (
        jax.ShapeDtypeStruct((*batch_shape, size, nrhs), out_dtype),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
    )
    operands = (
        _as_i64_operand(elimination),
        _as_i64_operand(supernode_columns),
        _as_i64_operand(row_offsets),
        _as_i64_operand(rows),
        _as_i64_operand(value_offsets),
        panels_b,
        rhs_b,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "factor_size": np.int64(factor_size),
    }
    return tuple(_ffi_call(target, result_types, operands, attrs))


def ffi_supernodal_tangent(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray | Array,
    row_offsets: np.ndarray | Array,
    value_offsets: np.ndarray | Array,
    update_offsets: np.ndarray | Array,
    relative: np.ndarray | Array,
    contiguous_update: np.ndarray | Array,
    child_counts: np.ndarray | Array,
    panels: Array,
    pivot_kinds: Array,
    seed: Array,
) -> Array:
    """Call stateless CPU XLA FFI supernodal Cholesky tangent pushforward."""
    out_dtype = jnp.result_type(panels.dtype, seed.dtype)
    batch_shape = jnp.broadcast_shapes(
        panels.shape[:-1], pivot_kinds.shape[:-1], seed.shape[:-1]
    )
    panels_b = jnp.broadcast_to(panels.astype(out_dtype), (*batch_shape, factor_size))
    kinds_b = jnp.broadcast_to(pivot_kinds.astype(jnp.int8), (*batch_shape, size))
    seed_b = jnp.broadcast_to(seed.astype(out_dtype), (*batch_shape, factor_size))
    target = f"phydrax_cpu_supernodal_tangent_{_ffi_suffix(np.dtype(out_dtype))}"
    result_type = jax.ShapeDtypeStruct((*batch_shape, factor_size), out_dtype)
    operands = (
        _as_i64_operand(supernode_columns),
        _as_i64_operand(row_offsets),
        _as_i64_operand(value_offsets),
        _as_i64_operand(update_offsets),
        _as_i64_operand(relative),
        _as_u8_operand(contiguous_update),
        _as_i64_operand(child_counts),
        panels_b,
        kinds_b,
        seed_b,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "factor_size": np.int64(factor_size),
        "front_entries": np.int64(front_entries),
        "stack_entries": np.int64(stack_entries),
    }
    result: Array = _ffi_call(target, result_type, operands, attrs)
    return result


def ffi_supernodal_product(
    *,
    size: int,
    factor_size: int,
    front_entries: int,
    stack_entries: int,
    supernode_columns: np.ndarray | Array,
    row_offsets: np.ndarray | Array,
    value_offsets: np.ndarray | Array,
    update_offsets: np.ndarray | Array,
    relative: np.ndarray | Array,
    contiguous_update: np.ndarray | Array,
    child_counts: np.ndarray | Array,
    left: Array,
    right: Array,
) -> Array:
    """Call stateless CPU XLA FFI supernodal symmetric panel product."""
    out_dtype = jnp.result_type(left.dtype, right.dtype)
    batch_shape = jnp.broadcast_shapes(left.shape[:-1], right.shape[:-1])
    left_b = jnp.broadcast_to(left.astype(out_dtype), (*batch_shape, factor_size))
    right_b = jnp.broadcast_to(right.astype(out_dtype), (*batch_shape, factor_size))
    target = f"phydrax_cpu_supernodal_product_{_ffi_suffix(np.dtype(out_dtype))}"
    result_type = jax.ShapeDtypeStruct((*batch_shape, factor_size), out_dtype)
    operands = (
        _as_i64_operand(supernode_columns),
        _as_i64_operand(row_offsets),
        _as_i64_operand(value_offsets),
        _as_i64_operand(update_offsets),
        _as_i64_operand(relative),
        _as_u8_operand(contiguous_update),
        _as_i64_operand(child_counts),
        left_b,
        right_b,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "factor_size": np.int64(factor_size),
        "front_entries": np.int64(front_entries),
        "stack_entries": np.int64(stack_entries),
    }
    result: Array = _ffi_call(target, result_type, operands, attrs)
    return result


def ffi_sparse_trsv(
    *,
    size: int,
    is_upper: bool,
    indptr: np.ndarray | Array,
    indices: np.ndarray | Array,
    off_values: Array,
    safe_diagonal: Array,
    rhs: Array,
) -> Array:
    """Call stateless CPU XLA FFI unpadded CSR triangular solve."""
    out_dtype = jnp.result_type(off_values.dtype, safe_diagonal.dtype, rhs.dtype)
    batch_shape = jnp.broadcast_shapes(
        off_values.shape[:-1], safe_diagonal.shape[:-1], rhs.shape[:-2]
    )
    nrhs = rhs.shape[-1]
    nnz = off_values.shape[-1]
    off_b = jnp.broadcast_to(off_values.astype(out_dtype), (*batch_shape, nnz))
    diag_b = jnp.broadcast_to(safe_diagonal.astype(out_dtype), (*batch_shape, size))
    rhs_b = jnp.broadcast_to(rhs.astype(out_dtype), (*batch_shape, size, nrhs))
    target = f"phydrax_cpu_sparse_trsv_{_ffi_suffix(np.dtype(out_dtype))}"
    result_type = jax.ShapeDtypeStruct((*batch_shape, size, nrhs), out_dtype)
    operands = (
        _as_i64_operand(indptr),
        _as_i64_operand(indices),
        off_b,
        diag_b,
        rhs_b,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "is_upper": np.int64(1 if is_upper else 0),
    }
    result: Array = _ffi_call(target, result_type, operands, attrs)
    return result


def ffi_sparse_csr_elim(
    *,
    size: int,
    factor_nnz: int,
    is_cholesky: bool,
    factor_indptr: np.ndarray | Array,
    factor_indices: np.ndarray | Array,
    factor_rows: np.ndarray | Array,
    diagonal_positions: np.ndarray | Array,
    input_positions: np.ndarray | Array,
    input_conjugate: np.ndarray | Array,
    column_offsets: np.ndarray | Array,
    column_positions: np.ndarray | Array,
    input_values: Array,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Call stateless CPU XLA FFI unpadded CSR ILU/IC/LU/Cholesky elimination."""
    batch_shape = input_values.shape[:-1]
    dtype = np.dtype(input_values.dtype)
    rdtype = _real_dtype(dtype)
    target = f"phydrax_cpu_sparse_csr_elim_{_ffi_suffix(dtype)}"
    result_types = (
        jax.ShapeDtypeStruct((*batch_shape, factor_nnz), dtype),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, rdtype),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
    )
    operands = (
        _as_i64_operand(factor_indptr),
        _as_i64_operand(factor_indices),
        _as_i64_operand(factor_rows),
        _as_i64_operand(diagonal_positions),
        _as_i64_operand(input_positions),
        _as_u8_operand(input_conjugate),
        _as_i64_operand(column_offsets),
        _as_i64_operand(column_positions),
        input_values,
    )
    attrs: dict[str, object] = {
        "size": np.int64(size),
        "factor_nnz": np.int64(factor_nnz),
        "is_cholesky": np.int64(1 if is_cholesky else 0),
        "diagonal_shift": np.float64(diagonal_shift),
        "pivot_tolerance": np.float64(pivot_tolerance),
        "drop_tolerance": np.float64(drop_tolerance),
        "maximum_fill_per_row": np.int64(
            -1 if maximum_fill_per_row is None else maximum_fill_per_row
        ),
        "allow_replacement": np.int64(1 if allow_replacement else 0),
        "replacement_value": np.float64(replacement_value),
    }
    return tuple(_ffi_call(target, result_types, operands, attrs))


__all__ = [
    "AmgStrengthMode",
    "NativeAtaKktResult",
    "NativeAugmentedKktResult",
    "NativeIluSymbolicResult",
    "NativeOrderingResult",
    "NativeSupernodalAnalysis",
    "NativeSupernodalCounts",
    "NativeTriangularLevelsResult",
    "SparseDTypeCode",
    "SparseOrderingRefusal",
    "SparseSymbolicRefusal",
    "amg_arnoldi_radius",
    "amg_galerkin_rap",
    "amg_pairwise_match",
    "amg_strength_graph",
    "amg_tentative_prolongator",
    "amg_vanek_aggregates",
    "ffi_sparse_csr_elim",
    "ffi_sparse_trsv",
    "ffi_supernodal_admit",
    "ffi_supernodal_factor",
    "ffi_supernodal_product",
    "ffi_supernodal_solve",
    "ffi_supernodal_tangent",
    "sparse_amd",
    "sparse_ata_kkt_pattern",
    "sparse_augmented_kkt_pattern",
    "sparse_colamd",
    "sparse_column_etree_counts",
    "sparse_cpu_available",
    "sparse_cpu_ffi_available",
    "sparse_csr_ic",
    "sparse_csr_ilu",
    "sparse_csr_trsv",
    "sparse_ilu_symbolic",
    "sparse_nested_dissection",
    "sparse_rcm",
    "sparse_supernodal_analyze",
    "sparse_supernodal_counts",
    "sparse_triangular_levels",
    "supernodal_admit",
    "supernodal_factor",
    "supernodal_product",
    "supernodal_solve",
    "supernodal_tangent",
]
