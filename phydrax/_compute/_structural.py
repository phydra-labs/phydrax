#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 1 structural sparsity DependencyMap store."""

from __future__ import annotations

import ctypes
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt

from ._runtime import (
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    compute_available,
    ComputeLibrary,
    ComputeStatus,
    register_signatures,
)


_STRUCTURAL_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_dep_store_create": (_I32, (ctypes.POINTER(_P),)),
    "phx_compute_dep_store_destroy": (None, (_P,)),
    "phx_compute_dep_empty": (_I32, (_P, _I64, ctypes.POINTER(_I32))),
    "phx_compute_dep_identity": (_I32, (_P, _I64, ctypes.POINTER(_I32))),
    "phx_compute_dep_from_csr": (_I32, (_P, _I64, _P, _P, ctypes.POINTER(_I32))),
    "phx_compute_dep_to_csr_sizes": (
        _I32,
        (_P, _I32, ctypes.POINTER(_I64), ctypes.POINTER(_I64)),
    ),
    "phx_compute_dep_to_csr_data": (_I32, (_P, _I32, _P, _P)),
    "phx_compute_dep_to_coo_size": (
        _I32,
        (_P, _I64, _P, ctypes.POINTER(_I64), ctypes.POINTER(_I64)),
    ),
    "phx_compute_dep_to_coo_data": (_I32, (_P, _I64, _P, _P, _P)),
    "phx_compute_dep_any_nonempty": (_I32, (_P, _I32, ctypes.POINTER(_I32))),
    "phx_compute_dep_equal": (_I32, (_P, _I32, _I32, ctypes.POINTER(_I32))),
    "phx_compute_dep_clear_mask": (_I32, (_P, _I32, _I64, _P, ctypes.POINTER(_I32))),
    "phx_compute_dep_conservative": (
        _I32,
        (_P, _I64, _P, _I64, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_elementwise_binary": (
        _I32,
        (
            _P,
            _I32,
            _I32,
            _I32,
            _P,
            _I32,
            _P,
            _I32,
            _P,
            _I32,
            _I32,
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_dep_elementwise_nary": (
        _I32,
        (_P, _I64, _P, _I64, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_broadcast": (
        _I32,
        (_P, _I32, _I32, _P, _I32, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_transpose": (
        _I32,
        (_P, _I32, _I32, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_slice": (
        _I32,
        (_P, _I32, _I32, _P, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_reduce": (
        _I32,
        (_P, _I32, _I32, _P, _I32, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_dot_general": (
        _I32,
        (
            _P,
            _I32,
            _I32,
            _I32,
            _P,
            _I32,
            _P,
            _I32,
            _P,
            _P,
            _I32,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_dep_conv": (
        _I32,
        (
            _P,
            _I32,
            _I32,
            _P,
            _P,
            _I32,
            _I32,
            _P,
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _I64,
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_dep_gather": (_I32, (_P, _I32, _I64, _P, ctypes.POINTER(_I32))),
    "phx_compute_dep_scatter": (
        _I32,
        (_P, _I32, _I32, _I64, _P, _I32, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_union_pair": (_I32, (_P, _I32, _I32, ctypes.POINTER(_I32))),
    "phx_compute_dep_select_const": (
        _I32,
        (_P, _I64, _P, _I64, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_dep_concat_pool": (
        _I32,
        (_P, _I64, _P, _I64, _P, ctypes.POINTER(_I32)),
    ),
}

register_signatures(_STRUCTURAL_SIGNATURES)


def _fn(library: ComputeLibrary, name: str, /) -> Any:
    """Resolve a structural DependencyMap C ABI symbol lazily."""
    functions: Any = library._functions
    existing = functions.get(name)
    if existing is not None:
        return existing
    restype, argtypes = _STRUCTURAL_SIGNATURES[name]
    function: Any = library._library[name]
    function.restype = restype
    function.argtypes = argtypes
    functions[name] = function
    return function


def structural_compute_available() -> bool:
    """Whether the native compute library exports the DependencyMap C ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _fn(library, "phx_compute_dep_store_create")
    except AttributeError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


class NativeDependencyStore:
    """RAII wrapper around a C++ ``phx_dep_store`` sorted-vector dependency arena."""

    __slots__ = ("_handle", "_library")

    def __init__(self) -> None:
        self._library: ComputeLibrary = _load_library()
        handle = _P(0)
        status = ComputeStatus(
            _fn(self._library, "phx_compute_dep_store_create")(ctypes.byref(handle))
        )
        if status is not ComputeStatus.OK:
            _raise_for_call(status, "phx_compute_dep_store_create")
        self._handle: _P = handle

    def close(self) -> None:
        """Destroy the underlying native store immediately."""
        if self._handle.value:
            _fn(self._library, "phx_compute_dep_store_destroy")(self._handle)
            self._handle = _P(0)

    def __enter__(self) -> NativeDependencyStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check(self, name: str, raw_status: int) -> None:
        status = ComputeStatus(raw_status)
        if status is not ComputeStatus.OK:
            _raise_for_call(status, name)

    def empty(self, size: int) -> int:
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_empty",
            _fn(self._library, "phx_compute_dep_empty")(
                self._handle, size, ctypes.byref(out_id)
            ),
        )
        return out_id.value

    def identity(self, size: int) -> int:
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_identity",
            _fn(self._library, "phx_compute_dep_identity")(
                self._handle, size, ctypes.byref(out_id)
            ),
        )
        return out_id.value

    def from_csr(
        self,
        offsets: npt.NDArray[np.int64],
        indices: npt.NDArray[np.int32],
    ) -> int:
        offsets_c = np.ascontiguousarray(offsets, dtype=np.int64)
        indices_c = np.ascontiguousarray(indices, dtype=np.int32)
        size = offsets_c.size - 1
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_from_csr",
            _fn(self._library, "phx_compute_dep_from_csr")(
                self._handle,
                size,
                _ptr(offsets_c),
                _ptr(indices_c),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def from_sets(self, deps: list[set[int]]) -> int:
        size = len(deps)
        offsets = np.empty((size + 1,), dtype=np.int64)
        offsets[0] = 0
        flat: list[int] = []
        for idx, entries in enumerate(deps):
            if entries:
                flat.extend(sorted(entries))
            offsets[idx + 1] = len(flat)
        indices = np.asarray(flat, dtype=np.int32)
        return self.from_csr(offsets, indices)

    def to_csr(
        self,
        array_id: int,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32]]:
        out_size = _I64(0)
        out_nnz = _I64(0)
        self._check(
            "phx_compute_dep_to_csr_sizes",
            _fn(self._library, "phx_compute_dep_to_csr_sizes")(
                self._handle,
                array_id,
                ctypes.byref(out_size),
                ctypes.byref(out_nnz),
            ),
        )
        offsets = np.empty((out_size.value + 1,), dtype=np.int64)
        indices = np.empty((out_nnz.value,), dtype=np.int32)
        self._check(
            "phx_compute_dep_to_csr_data",
            _fn(self._library, "phx_compute_dep_to_csr_data")(
                self._handle,
                array_id,
                _ptr(offsets),
                _ptr(indices),
            ),
        )
        return offsets, indices

    def to_sets(self, array_id: int) -> list[set[int]]:
        offsets, indices = self.to_csr(array_id)
        size = offsets.size - 1
        indices_list = indices.tolist()
        offsets_list = offsets.tolist()
        return [
            set(indices_list[offsets_list[i] : offsets_list[i + 1]])
            for i in range(size)
        ]

    def to_coo(
        self,
        array_ids: list[int],
    ) -> tuple[int, npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        ids_c = np.asarray(array_ids, dtype=np.int32)
        out_rows_count = _I64(0)
        out_nnz = _I64(0)
        self._check(
            "phx_compute_dep_to_coo_size",
            _fn(self._library, "phx_compute_dep_to_coo_size")(
                self._handle,
                ids_c.size,
                _ptr(ids_c),
                ctypes.byref(out_rows_count),
                ctypes.byref(out_nnz),
            ),
        )
        nnz = out_nnz.value
        rows = np.empty((nnz,), dtype=np.int32)
        cols = np.empty((nnz,), dtype=np.int32)
        if nnz > 0:
            self._check(
                "phx_compute_dep_to_coo_data",
                _fn(self._library, "phx_compute_dep_to_coo_data")(
                    self._handle,
                    ids_c.size,
                    _ptr(ids_c),
                    _ptr(rows),
                    _ptr(cols),
                ),
            )
        return out_rows_count.value, rows, cols

    def any_nonempty(self, array_id: int) -> bool:
        out_flag = _I32(0)
        self._check(
            "phx_compute_dep_any_nonempty",
            _fn(self._library, "phx_compute_dep_any_nonempty")(
                self._handle, array_id, ctypes.byref(out_flag)
            ),
        )
        return out_flag.value != 0

    def equal(self, id1: int, id2: int) -> bool:
        out_eq = _I32(0)
        self._check(
            "phx_compute_dep_equal",
            _fn(self._library, "phx_compute_dep_equal")(
                self._handle, id1, id2, ctypes.byref(out_eq)
            ),
        )
        return out_eq.value != 0

    def clear_mask(
        self,
        array_id: int,
        clear_mask: npt.NDArray[np.bool_],
    ) -> int:
        mask_c = np.ascontiguousarray(clear_mask, dtype=np.uint8)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_clear_mask",
            _fn(self._library, "phx_compute_dep_clear_mask")(
                self._handle,
                array_id,
                mask_c.size,
                _ptr(mask_c),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def conservative(self, input_ids: list[int], out_size: int) -> int:
        ids_c = np.asarray(input_ids, dtype=np.int32)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_conservative",
            _fn(self._library, "phx_compute_dep_conservative")(
                self._handle,
                ids_c.size,
                _ptr(ids_c),
                out_size,
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def elementwise_binary(
        self,
        id1: int,
        id2: int,
        in1_shape: tuple[int, ...],
        in2_shape: tuple[int, ...],
        out_shape: tuple[int, ...],
        *,
        zero_d1: bool = False,
        zero_d2: bool = False,
    ) -> int:
        s1 = np.asarray(in1_shape, dtype=np.int64)
        s2 = np.asarray(in2_shape, dtype=np.int64)
        so = np.asarray(out_shape, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_elementwise_binary",
            _fn(self._library, "phx_compute_dep_elementwise_binary")(
                self._handle,
                id1,
                id2,
                len(in1_shape),
                _ptr(s1),
                len(in2_shape),
                _ptr(s2),
                len(out_shape),
                _ptr(so),
                1 if zero_d1 else 0,
                1 if zero_d2 else 0,
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def elementwise_nary(self, input_ids: list[int], out_size: int) -> int:
        ids_c = np.asarray(input_ids, dtype=np.int32)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_elementwise_nary",
            _fn(self._library, "phx_compute_dep_elementwise_nary")(
                self._handle,
                ids_c.size,
                _ptr(ids_c),
                out_size,
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def broadcast(
        self,
        in_id: int,
        in_shape: tuple[int, ...],
        out_shape: tuple[int, ...],
        broadcast_dims: tuple[int, ...],
    ) -> int:
        si = np.asarray(in_shape, dtype=np.int64)
        so = np.asarray(out_shape, dtype=np.int64)
        bd = np.asarray(broadcast_dims, dtype=np.int32)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_broadcast",
            _fn(self._library, "phx_compute_dep_broadcast")(
                self._handle,
                in_id,
                len(in_shape),
                _ptr(si),
                len(out_shape),
                _ptr(so),
                _ptr(bd),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def transpose(
        self,
        in_id: int,
        in_shape: tuple[int, ...],
        permutation: tuple[int, ...],
    ) -> int:
        si = np.asarray(in_shape, dtype=np.int64)
        perm = np.asarray(permutation, dtype=np.int32)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_transpose",
            _fn(self._library, "phx_compute_dep_transpose")(
                self._handle,
                in_id,
                len(in_shape),
                _ptr(si),
                _ptr(perm),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def slice(
        self,
        in_id: int,
        in_shape: tuple[int, ...],
        starts: tuple[int, ...],
        limits: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> int:
        si = np.asarray(in_shape, dtype=np.int64)
        st = np.asarray(starts, dtype=np.int64)
        lm = np.asarray(limits, dtype=np.int64)
        sd = np.asarray(strides, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_slice",
            _fn(self._library, "phx_compute_dep_slice")(
                self._handle,
                in_id,
                len(in_shape),
                _ptr(si),
                _ptr(st),
                _ptr(lm),
                _ptr(sd),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def reduce(
        self,
        in_id: int,
        in_shape: tuple[int, ...],
        axes: tuple[int, ...],
    ) -> int:
        si = np.asarray(in_shape, dtype=np.int64)
        ax = np.asarray(axes, dtype=np.int32)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_reduce",
            _fn(self._library, "phx_compute_dep_reduce")(
                self._handle,
                in_id,
                len(in_shape),
                _ptr(si),
                len(axes),
                _ptr(ax),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def dot_general(
        self,
        lhs_id: int,
        rhs_id: int,
        lhs_shape: tuple[int, ...],
        rhs_shape: tuple[int, ...],
        lhs_contract: tuple[int, ...],
        rhs_contract: tuple[int, ...],
        lhs_batch: tuple[int, ...],
        rhs_batch: tuple[int, ...],
        lhs_zero_mask: npt.NDArray[np.bool_] | None = None,
        rhs_zero_mask: npt.NDArray[np.bool_] | None = None,
    ) -> int:
        sl = np.asarray(lhs_shape, dtype=np.int64)
        sr = np.asarray(rhs_shape, dtype=np.int64)
        lc = np.asarray(lhs_contract, dtype=np.int32)
        rc = np.asarray(rhs_contract, dtype=np.int32)
        lb = np.asarray(lhs_batch, dtype=np.int32)
        rb = np.asarray(rhs_batch, dtype=np.int32)
        lz = (
            None
            if lhs_zero_mask is None
            else np.ascontiguousarray(lhs_zero_mask, dtype=np.uint8)
        )
        rz = (
            None
            if rhs_zero_mask is None
            else np.ascontiguousarray(rhs_zero_mask, dtype=np.uint8)
        )
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_dot_general",
            _fn(self._library, "phx_compute_dep_dot_general")(
                self._handle,
                lhs_id,
                rhs_id,
                len(lhs_shape),
                _ptr(sl),
                len(rhs_shape),
                _ptr(sr),
                len(lhs_contract),
                _ptr(lc),
                _ptr(rc),
                len(lhs_batch),
                _ptr(lb),
                _ptr(rb),
                0 if lz is None else _ptr(lz),
                0 if rz is None else _ptr(rz),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def conv(
        self,
        lhs_id: int,
        lhs_shape: tuple[int, ...],
        out_shape: tuple[int, ...],
        lhs_batch_dim: int,
        lhs_feature_dim: int,
        lhs_spatial_dims: tuple[int, ...],
        out_batch_dim: int,
        out_feature_dim: int,
        out_spatial_dims: tuple[int, ...],
        kernel_spatial_sizes: tuple[int, ...],
        window_strides: tuple[int, ...],
        lhs_dilation: tuple[int, ...],
        rhs_dilation: tuple[int, ...],
        pad_low: tuple[int, ...],
        feature_group_count: int,
        batch_group_count: int,
    ) -> int:
        sl = np.asarray(lhs_shape, dtype=np.int64)
        so = np.asarray(out_shape, dtype=np.int64)
        lsd = np.asarray(lhs_spatial_dims, dtype=np.int32)
        osd = np.asarray(out_spatial_dims, dtype=np.int32)
        kss = np.asarray(kernel_spatial_sizes, dtype=np.int64)
        ws = np.asarray(window_strides, dtype=np.int64)
        ld = np.asarray(lhs_dilation, dtype=np.int64)
        rd = np.asarray(rhs_dilation, dtype=np.int64)
        pl = np.asarray(pad_low, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_conv",
            _fn(self._library, "phx_compute_dep_conv")(
                self._handle,
                lhs_id,
                len(lhs_shape),
                _ptr(sl),
                _ptr(so),
                lhs_batch_dim,
                lhs_feature_dim,
                _ptr(lsd),
                out_batch_dim,
                out_feature_dim,
                _ptr(osd),
                _ptr(kss),
                _ptr(ws),
                _ptr(ld),
                _ptr(rd),
                _ptr(pl),
                feature_group_count,
                batch_group_count,
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def gather(
        self,
        in_id: int,
        flat_map: npt.NDArray[np.int64],
    ) -> int:
        map_c = np.ascontiguousarray(flat_map, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_gather",
            _fn(self._library, "phx_compute_dep_gather")(
                self._handle,
                in_id,
                map_c.size,
                _ptr(map_c),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def scatter(
        self,
        operand_id: int,
        updates_id: int,
        flat_map: npt.NDArray[np.int64],
        *,
        is_combine: bool,
    ) -> int:
        map_c = np.ascontiguousarray(flat_map, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_scatter",
            _fn(self._library, "phx_compute_dep_scatter")(
                self._handle,
                operand_id,
                updates_id,
                map_c.size,
                _ptr(map_c),
                1 if is_combine else 0,
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def union_pair(self, id1: int, id2: int) -> int:
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_union_pair",
            _fn(self._library, "phx_compute_dep_union_pair")(
                self._handle, id1, id2, ctypes.byref(out_id)
            ),
        )
        return out_id.value

    def select_const(
        self,
        case_ids: list[int],
        flat_which: npt.NDArray[np.int64],
    ) -> int:
        ids_c = np.asarray(case_ids, dtype=np.int32)
        which_c = np.ascontiguousarray(flat_which, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_select_const",
            _fn(self._library, "phx_compute_dep_select_const")(
                self._handle,
                ids_c.size,
                _ptr(ids_c),
                which_c.size,
                _ptr(which_c),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value

    def concat_pool(
        self,
        input_ids: list[int],
        pool_map: npt.NDArray[np.int64],
    ) -> int:
        ids_c = np.asarray(input_ids, dtype=np.int32)
        map_c = np.ascontiguousarray(pool_map, dtype=np.int64)
        out_id = _I32(0)
        self._check(
            "phx_compute_dep_concat_pool",
            _fn(self._library, "phx_compute_dep_concat_pool")(
                self._handle,
                ids_c.size,
                _ptr(ids_c),
                map_c.size,
                _ptr(map_c),
                ctypes.byref(out_id),
            ),
        )
        return out_id.value
