#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native STEP/IGES parsers, B-Rep sessions, SSI/blend/p-curve, and CAD fast-path kernels."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import final, NamedTuple, NoReturn

import numpy as np

from .._validation import finite_real_scalar
from ._cad_meshing import _cad_model_structure, _CadModel, CadModel
from ._runtime import (
    _data_pointer,
    _F64,
    _flag_array,
    _I32,
    _I64,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _nonnegative_int32_argument,
    _P,
    _raise_for_call,
    _real_array,
    _U64,
    _validate_csr_offsets,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
    register_signatures,
)


class _StepSummary(ctypes.Structure):
    _fields_ = [
        ("schema", _I32),
        ("error_kind", _I32),
        ("error_entity_id", _I64),
        ("error_byte_offset", ctypes.c_uint32),
        ("max_ref_depth", ctypes.c_uint32),
        ("entity_count", _I64),
        ("part_count", _I64),
        ("header_record_count", _I64),
        ("value_count", _I64),
        ("type_name_count", _I64),
        ("ref_edge_count", _I64),
        ("error_chain_length", _I64),
        ("error_message_length", _I64),
    ]


_STEP_ENTITY_DTYPE = np.dtype(
    [
        ("id", np.int64),
        ("part_offset", np.uint32),
        ("part_count", np.uint32),
        ("is_complex", np.uint32),
        ("byte_offset", np.uint32),
    ],
    align=True,
)


_STEP_PART_DTYPE = np.dtype(
    [
        ("type_name_id", np.uint32),
        ("arg_offset", np.uint32),
        ("arg_count", np.uint32),
    ],
    align=True,
)


_STEP_VALUE_DTYPE = np.dtype(
    [
        ("int_val", np.int64),
        ("real_val", np.float64),
        ("raw_offset", np.uint32),
        ("raw_length", np.uint32),
        ("child_offset", np.uint32),
        ("child_count", np.uint32),
        ("type_name_id", np.uint32),
        ("kind", np.uint8),
        ("reserved", np.uint8, (3,)),
    ],
    align=True,
)


class _IgesSummary(ctypes.Structure):
    _fields_ = [
        ("error_kind", _I32),
        ("error_de_pointer", _I32),
        ("error_line_number", ctypes.c_uint32),
        ("unit_flag", _I32),
        ("model_scale", _F64),
        ("min_resolution", _F64),
        ("has_min_resolution", _I32),
        ("param_delimiter", ctypes.c_uint8),
        ("record_delimiter", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 2),
        ("entry_count", _I64),
        ("param_count", _I64),
        ("arena_bytes", _I64),
        ("global_param_offset", _I64),
        ("global_param_count", _I64),
        ("ref_edge_count", _I64),
        ("error_chain_length", _I64),
        ("error_message_length", _I64),
    ]


_IGES_ENTRY_DTYPE = np.dtype(
    [
        ("de_pointer", np.int32),
        ("entity_type", np.int32),
        ("param_data_ptr", np.int32),
        ("structure_ptr", np.int32),
        ("transform_ptr", np.int32),
        ("form", np.int32),
        ("param_line_count", np.int32),
        ("status_number", np.int32),
        ("param_offset", np.uint32),
        ("param_count", np.uint32),
        ("subscript", np.int32),
        ("label", "S9"),
        ("reserved", "S3"),
    ],
    align=True,
)


_IGES_PARAM_DTYPE = np.dtype(
    [
        ("int_val", np.int64),
        ("real_val", np.float64),
        ("raw_offset", np.uint32),
        ("raw_length", np.uint32),
        ("kind", np.uint8),
        ("reserved", np.uint8, (3,)),
    ],
    align=True,
)


@dataclass(frozen=True, slots=True)
class NativeStepAst:
    ok: bool
    schema: int
    error_kind: int
    error_entity_id: int
    error_byte_offset: int
    error_chain: tuple[int, ...]
    error_message: str
    max_ref_depth: int
    type_names: tuple[str, ...]
    entities: np.ndarray
    parts: np.ndarray
    header_records: np.ndarray
    values: np.ndarray
    packed_counts: np.ndarray | None


@dataclass(frozen=True, slots=True)
class NativeIgesAst:
    ok: bool
    error_kind: int
    error_de_pointer: int
    error_line_number: int
    error_chain: tuple[int, ...]
    error_message: str
    unit_flag: int
    model_scale: float
    min_resolution: float
    has_min_resolution: bool
    param_delimiter: str
    record_delimiter: str
    global_param_offset: int
    global_param_count: int
    entries: np.ndarray
    params: np.ndarray
    arena: bytes


def step_parse_native(
    data: bytes | bytearray | memoryview, /, *, validate_graph: bool = True
) -> NativeStepAst:
    """Parse and graph-validate a STEP Part-21 buffer via native meshcore."""
    buf = np.frombuffer(data, dtype=np.uint8)
    library = _load_library()
    handle = _P()
    summary = _StepSummary()
    status = library["phx_mc_step_parse"](
        buf.ctypes.data if buf.size > 0 else 0,
        buf.size,
        1 if validate_graph else 0,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    try:
        if status not in (MeshcoreStatus.OK, MeshcoreStatus.INVALID_INPUT):
            _raise_for_call(status, "step_parse")
        if status != MeshcoreStatus.OK:
            chain_arr = np.empty((summary.error_chain_length,), dtype=np.int64)
            msg_buf = ctypes.create_string_buffer(max(1, summary.error_message_length))
            if handle.value:
                _raise_for_call(
                    library["phx_mc_step_error_detail"](
                        handle,
                        summary.error_chain_length,
                        chain_arr.ctypes.data if chain_arr.size else 0,
                        summary.error_message_length,
                        ctypes.addressof(msg_buf)
                        if summary.error_message_length > 0
                        else 0,
                    ),
                    "step_error_detail",
                )
            msg = msg_buf.raw[: summary.error_message_length].decode(
                "utf-8", errors="replace"
            )
            return NativeStepAst(
                ok=False,
                schema=int(summary.schema),
                error_kind=int(summary.error_kind),
                error_entity_id=int(summary.error_entity_id),
                error_byte_offset=int(summary.error_byte_offset),
                error_chain=tuple(int(v) for v in chain_arr),
                error_message=msg,
                max_ref_depth=0,
                type_names=(),
                entities=np.empty((0,), dtype=_STEP_ENTITY_DTYPE),
                parts=np.empty((0,), dtype=_STEP_PART_DTYPE),
                header_records=np.empty((0,), dtype=_STEP_PART_DTYPE),
                values=np.empty((0,), dtype=_STEP_VALUE_DTYPE),
                packed_counts=None,
            )
        total_bytes = ctypes.c_int64()
        _raise_for_call(
            library["phx_mc_step_export_type_names"](
                handle, 0, 0, 0, 0, ctypes.byref(total_bytes)
            ),
            "step_export_type_names",
        )
        name_offsets = np.empty((summary.type_name_count + 1,), dtype=np.int64)
        name_bytes = ctypes.create_string_buffer(max(1, total_bytes.value))
        _raise_for_call(
            library["phx_mc_step_export_type_names"](
                handle,
                name_offsets.size,
                name_offsets.ctypes.data,
                total_bytes.value,
                ctypes.addressof(name_bytes) if total_bytes.value > 0 else 0,
                ctypes.byref(total_bytes),
            ),
            "step_export_type_names",
        )
        raw_names = name_bytes.raw[: total_bytes.value]
        type_names = tuple(
            raw_names[int(name_offsets[i]) : int(name_offsets[i + 1])].decode("ascii")
            for i in range(summary.type_name_count)
        )
        entities = np.empty((summary.entity_count,), dtype=_STEP_ENTITY_DTYPE)
        parts = np.empty((summary.part_count,), dtype=_STEP_PART_DTYPE)
        header_records = np.empty((summary.header_record_count,), dtype=_STEP_PART_DTYPE)
        values = np.empty((summary.value_count,), dtype=_STEP_VALUE_DTYPE)
        _raise_for_call(
            library["phx_mc_step_export_ast"](
                handle,
                entities.size,
                entities.ctypes.data if entities.size else 0,
                parts.size,
                parts.ctypes.data if parts.size else 0,
                header_records.size,
                header_records.ctypes.data if header_records.size else 0,
                values.size,
                values.ctypes.data if values.size else 0,
            ),
            "step_export_ast",
        )
        packed_counts_arr = np.zeros((10,), dtype=np.int64)
        packed_status = MeshcoreStatus(
            library["phx_mc_step_packed_counts"](handle, packed_counts_arr.ctypes.data)
        )
        packed_counts: np.ndarray | None
        if packed_status == MeshcoreStatus.OK:
            packed_counts = packed_counts_arr
        elif packed_status == MeshcoreStatus.INVALID_INPUT:
            packed_counts = None
        else:
            _raise_for_call(packed_status, "step_packed_counts")
            packed_counts = None
        return NativeStepAst(
            ok=True,
            schema=int(summary.schema),
            error_kind=0,
            error_entity_id=0,
            error_byte_offset=0,
            error_chain=(),
            error_message="",
            max_ref_depth=int(summary.max_ref_depth),
            type_names=type_names,
            entities=entities,
            parts=parts,
            header_records=header_records,
            values=values,
            packed_counts=packed_counts,
        )
    finally:
        if handle.value:
            library["phx_mc_step_free"](handle)


def iges_parse_native(
    data: bytes | bytearray | memoryview, /, *, validate_graph: bool = True
) -> NativeIgesAst:
    """Parse and graph-validate an IGES 5.3 buffer via native meshcore."""
    buf = np.frombuffer(data, dtype=np.uint8)
    library = _load_library()
    handle = _P()
    summary = _IgesSummary()
    status = library["phx_mc_iges_parse"](
        buf.ctypes.data if buf.size > 0 else 0,
        buf.size,
        1 if validate_graph else 0,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    try:
        if status not in (MeshcoreStatus.OK, MeshcoreStatus.INVALID_INPUT):
            _raise_for_call(status, "iges_parse")
        if status != MeshcoreStatus.OK:
            chain_arr = np.empty((summary.error_chain_length,), dtype=np.int32)
            msg_buf = ctypes.create_string_buffer(max(1, summary.error_message_length))
            if handle.value:
                _raise_for_call(
                    library["phx_mc_iges_error_detail"](
                        handle,
                        summary.error_chain_length,
                        chain_arr.ctypes.data if chain_arr.size else 0,
                        summary.error_message_length,
                        ctypes.addressof(msg_buf)
                        if summary.error_message_length > 0
                        else 0,
                    ),
                    "iges_error_detail",
                )
            msg = msg_buf.raw[: summary.error_message_length].decode(
                "utf-8", errors="replace"
            )
            return NativeIgesAst(
                ok=False,
                error_kind=int(summary.error_kind),
                error_de_pointer=int(summary.error_de_pointer),
                error_line_number=int(summary.error_line_number),
                error_chain=tuple(int(v) for v in chain_arr),
                error_message=msg,
                unit_flag=int(summary.unit_flag),
                model_scale=float(summary.model_scale),
                min_resolution=float(summary.min_resolution),
                has_min_resolution=bool(summary.has_min_resolution),
                param_delimiter=",",
                record_delimiter=";",
                global_param_offset=0,
                global_param_count=0,
                entries=np.empty((0,), dtype=_IGES_ENTRY_DTYPE),
                params=np.empty((0,), dtype=_IGES_PARAM_DTYPE),
                arena=b"",
            )
        entries = np.empty((summary.entry_count,), dtype=_IGES_ENTRY_DTYPE)
        params = np.empty((summary.param_count,), dtype=_IGES_PARAM_DTYPE)
        arena_buf = ctypes.create_string_buffer(max(1, summary.arena_bytes))
        _raise_for_call(
            library["phx_mc_iges_export_ast"](
                handle,
                entries.size,
                entries.ctypes.data if entries.size else 0,
                params.size,
                params.ctypes.data if params.size else 0,
                summary.arena_bytes,
                ctypes.addressof(arena_buf) if summary.arena_bytes > 0 else 0,
            ),
            "iges_export_ast",
        )
        return NativeIgesAst(
            ok=True,
            error_kind=0,
            error_de_pointer=0,
            error_line_number=0,
            error_chain=(),
            error_message="",
            unit_flag=int(summary.unit_flag),
            model_scale=float(summary.model_scale),
            min_resolution=float(summary.min_resolution),
            has_min_resolution=bool(summary.has_min_resolution),
            param_delimiter=chr(summary.param_delimiter),
            record_delimiter=chr(summary.record_delimiter),
            global_param_offset=int(summary.global_param_offset),
            global_param_count=int(summary.global_param_count),
            entries=entries,
            params=params,
            arena=arena_buf.raw[: summary.arena_bytes],
        )
    finally:
        if handle.value:
            library["phx_mc_iges_free"](handle)


@dataclass(frozen=True, slots=True)
class NativeStepPoints:
    """Bulk-extracted Cartesian points from a parsed STEP document."""

    entity_ids: np.ndarray
    coords: np.ndarray
    dims: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeStepIntLists:
    """Bulk-extracted 2-level CSR integer or reference lists from STEP entities."""

    entity_ids: np.ndarray
    entity_offsets: np.ndarray
    list_offsets: np.ndarray
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeIgesParamReals:
    """Bulk-extracted binary64 parameter real slices from a parsed IGES document."""

    de_pointers: np.ndarray
    offsets: np.ndarray
    values: np.ndarray


def _immutable_bytes(data: bytes | bytearray | memoryview, /) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError("data must be bytes, bytearray, or memoryview.")


def _export_step_ast_from_handle(
    library: MeshcoreLibrary,
    handle: _P,
    summary: _StepSummary,
    ok: bool,
    /,
) -> NativeStepAst:
    if not ok:
        chain_arr = np.empty((summary.error_chain_length,), dtype=np.int64)
        msg_buf = ctypes.create_string_buffer(max(1, summary.error_message_length))
        if handle.value:
            _raise_for_call(
                library["phx_mc_step_error_detail"](
                    handle,
                    summary.error_chain_length,
                    chain_arr.ctypes.data if chain_arr.size else 0,
                    summary.error_message_length,
                    ctypes.addressof(msg_buf) if summary.error_message_length > 0 else 0,
                ),
                "step_error_detail",
            )
        msg = msg_buf.raw[: summary.error_message_length].decode(
            "utf-8", errors="replace"
        )
        return NativeStepAst(
            ok=False,
            schema=int(summary.schema),
            error_kind=int(summary.error_kind),
            error_entity_id=int(summary.error_entity_id),
            error_byte_offset=int(summary.error_byte_offset),
            error_chain=tuple(int(v) for v in chain_arr),
            error_message=msg,
            max_ref_depth=0,
            type_names=(),
            entities=np.empty((0,), dtype=_STEP_ENTITY_DTYPE),
            parts=np.empty((0,), dtype=_STEP_PART_DTYPE),
            header_records=np.empty((0,), dtype=_STEP_PART_DTYPE),
            values=np.empty((0,), dtype=_STEP_VALUE_DTYPE),
            packed_counts=None,
        )
    total_bytes = ctypes.c_int64()
    _raise_for_call(
        library["phx_mc_step_export_type_names"](
            handle, 0, 0, 0, 0, ctypes.byref(total_bytes)
        ),
        "step_export_type_names",
    )
    name_offsets = np.empty((summary.type_name_count + 1,), dtype=np.int64)
    name_bytes = ctypes.create_string_buffer(max(1, total_bytes.value))
    _raise_for_call(
        library["phx_mc_step_export_type_names"](
            handle,
            name_offsets.size,
            name_offsets.ctypes.data,
            total_bytes.value,
            ctypes.addressof(name_bytes) if total_bytes.value > 0 else 0,
            ctypes.byref(total_bytes),
        ),
        "step_export_type_names",
    )
    raw_names = name_bytes.raw[: total_bytes.value]
    type_names = tuple(
        raw_names[int(name_offsets[i]) : int(name_offsets[i + 1])].decode("ascii")
        for i in range(summary.type_name_count)
    )
    entities = np.empty((summary.entity_count,), dtype=_STEP_ENTITY_DTYPE)
    parts = np.empty((summary.part_count,), dtype=_STEP_PART_DTYPE)
    header_records = np.empty((summary.header_record_count,), dtype=_STEP_PART_DTYPE)
    values = np.empty((summary.value_count,), dtype=_STEP_VALUE_DTYPE)
    _raise_for_call(
        library["phx_mc_step_export_ast"](
            handle,
            entities.size,
            entities.ctypes.data if entities.size else 0,
            parts.size,
            parts.ctypes.data if parts.size else 0,
            header_records.size,
            header_records.ctypes.data if header_records.size else 0,
            values.size,
            values.ctypes.data if values.size else 0,
        ),
        "step_export_ast",
    )
    packed_counts_arr = np.zeros((10,), dtype=np.int64)
    packed_status = MeshcoreStatus(
        library["phx_mc_step_packed_counts"](handle, packed_counts_arr.ctypes.data)
    )
    packed_counts: np.ndarray | None
    if packed_status == MeshcoreStatus.OK:
        packed_counts = packed_counts_arr
    elif packed_status == MeshcoreStatus.INVALID_INPUT:
        packed_counts = None
    else:
        _raise_for_call(packed_status, "step_packed_counts")
        packed_counts = None
    return NativeStepAst(
        ok=True,
        schema=int(summary.schema),
        error_kind=0,
        error_entity_id=0,
        error_byte_offset=0,
        error_chain=(),
        error_message="",
        max_ref_depth=int(summary.max_ref_depth),
        type_names=type_names,
        entities=entities,
        parts=parts,
        header_records=header_records,
        values=values,
        packed_counts=packed_counts,
    )


def _export_iges_ast_from_handle(
    library: MeshcoreLibrary,
    handle: _P,
    summary: _IgesSummary,
    ok: bool,
    /,
) -> NativeIgesAst:
    if not ok:
        chain_arr = np.empty((summary.error_chain_length,), dtype=np.int32)
        msg_buf = ctypes.create_string_buffer(max(1, summary.error_message_length))
        if handle.value:
            _raise_for_call(
                library["phx_mc_iges_error_detail"](
                    handle,
                    summary.error_chain_length,
                    chain_arr.ctypes.data if chain_arr.size else 0,
                    summary.error_message_length,
                    ctypes.addressof(msg_buf) if summary.error_message_length > 0 else 0,
                ),
                "iges_error_detail",
            )
        msg = msg_buf.raw[: summary.error_message_length].decode(
            "utf-8", errors="replace"
        )
        return NativeIgesAst(
            ok=False,
            error_kind=int(summary.error_kind),
            error_de_pointer=int(summary.error_de_pointer),
            error_line_number=int(summary.error_line_number),
            error_chain=tuple(int(v) for v in chain_arr),
            error_message=msg,
            unit_flag=int(summary.unit_flag),
            model_scale=float(summary.model_scale),
            min_resolution=float(summary.min_resolution),
            has_min_resolution=bool(summary.has_min_resolution),
            param_delimiter=",",
            record_delimiter=";",
            global_param_offset=0,
            global_param_count=0,
            entries=np.empty((0,), dtype=_IGES_ENTRY_DTYPE),
            params=np.empty((0,), dtype=_IGES_PARAM_DTYPE),
            arena=b"",
        )
    entries = np.empty((summary.entry_count,), dtype=_IGES_ENTRY_DTYPE)
    params = np.empty((summary.param_count,), dtype=_IGES_PARAM_DTYPE)
    arena_buf = ctypes.create_string_buffer(max(1, summary.arena_bytes))
    _raise_for_call(
        library["phx_mc_iges_export_ast"](
            handle,
            entries.size,
            entries.ctypes.data if entries.size else 0,
            params.size,
            params.ctypes.data if params.size else 0,
            summary.arena_bytes,
            ctypes.addressof(arena_buf) if summary.arena_bytes > 0 else 0,
        ),
        "iges_export_ast",
    )
    return NativeIgesAst(
        ok=True,
        error_kind=0,
        error_de_pointer=0,
        error_line_number=0,
        error_chain=(),
        error_message="",
        unit_flag=int(summary.unit_flag),
        model_scale=float(summary.model_scale),
        min_resolution=float(summary.min_resolution),
        has_min_resolution=bool(summary.has_min_resolution),
        param_delimiter=chr(summary.param_delimiter),
        record_delimiter=chr(summary.record_delimiter),
        global_param_offset=int(summary.global_param_offset),
        global_param_count=int(summary.global_param_count),
        entries=entries,
        params=params,
        arena=arena_buf.raw[: summary.arena_bytes],
    )


@final
class NativeStepDocument:
    """Managed native STEP Part-21 parsed document supporting bulk extractors."""

    def __init__(
        self,
        data: bytes | bytearray | memoryview,
        /,
        *,
        validate_graph: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._handle = _P()
        self._library = _load_library()
        # phx_mc_step_parse borrows the input buffer zero-copy until free.
        self._raw = _immutable_bytes(data)
        self._buf = np.frombuffer(self._raw, dtype=np.uint8)
        self._summary = _StepSummary()
        status = self._library["phx_mc_step_parse"](
            self._buf.ctypes.data if self._buf.size > 0 else 0,
            self._buf.size,
            1 if validate_graph else 0,
            ctypes.byref(self._handle),
            ctypes.byref(self._summary),
        )
        if status not in (MeshcoreStatus.OK, MeshcoreStatus.INVALID_INPUT):
            self.close()
            _raise_for_call(status, "step_parse")
        self.ok = status == MeshcoreStatus.OK

    def __copy__(self) -> NoReturn:
        raise TypeError("NativeStepDocument owns a native handle and cannot be copied.")

    def __deepcopy__(self, memo: dict[int, object], /) -> NoReturn:
        raise TypeError("NativeStepDocument owns a native handle and cannot be copied.")

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._handle.value:
                handle = self._handle
                self._handle = _P()
                self._closed = True
                self._library["phx_mc_step_free"](handle)
            else:
                self._closed = True

    def __enter__(self) -> NativeStepDocument:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except BaseException:
            pass

    def export_ast(self) -> NativeStepAst:
        """Export the parsed STEP AST or structured parse error from this handle."""
        with self._lock:
            if self._closed:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "NativeStepDocument is closed."
                )
            return _export_step_ast_from_handle(
                self._library, self._handle, self._summary, self.ok
            )

    def extract_cartesian_points(
        self, entity_type_name: str | None = None, /
    ) -> NativeStepPoints:
        """Bulk-extract 2D/3D Cartesian points directly from this parsed document."""
        encoded: bytes | None = None
        if entity_type_name is not None:
            if not isinstance(entity_type_name, str):
                raise TypeError("entity_type_name must be a str or None.")
            encoded = entity_type_name.encode("ascii")
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "NativeStepDocument is closed."
                )
            count = _I64(0)
            fn = self._library["phx_mc_step_extract_cartesian_points"]
            _raise_for_call(
                fn(self._handle, encoded, 0, 0, 0, 0, ctypes.byref(count)),
                "step_extract_cartesian_points",
            )
            n = int(count.value)
            entity_ids = np.empty((n,), dtype=np.int64)
            coords = np.empty((n, 3), dtype=np.float64)
            dims = np.empty((n,), dtype=np.uint8)
            if n > 0:
                _raise_for_call(
                    fn(
                        self._handle,
                        encoded,
                        n,
                        entity_ids.ctypes.data,
                        coords.ctypes.data,
                        dims.ctypes.data,
                        ctypes.byref(count),
                    ),
                    "step_extract_cartesian_points",
                )
            return NativeStepPoints(entity_ids=entity_ids, coords=coords, dims=dims)

    def extract_entity_int_lists(
        self,
        entity_type_name: str,
        arg_index: int,
        /,
        *,
        value_mode: int = 0,
    ) -> NativeStepIntLists:
        """Bulk-extract 1D/2D integer or #ref lists into a 2-level CSR layout."""
        if not isinstance(entity_type_name, str) or not entity_type_name:
            raise ValueError("entity_type_name must be a non-empty str.")
        arg_idx = _nonnegative_int32_argument(arg_index, "arg_index")
        mode = _int32_argument(value_mode, "value_mode")
        if mode not in (0, 1):
            raise ValueError("value_mode must be 0 (integers) or 1 (#refs).")
        encoded = entity_type_name.encode("ascii")
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "NativeStepDocument is closed."
                )
            e_cnt = _I64(0)
            l_cnt = _I64(0)
            v_cnt = _I64(0)
            fn = self._library["phx_mc_step_extract_entity_int_lists"]
            _raise_for_call(
                fn(
                    self._handle,
                    encoded,
                    arg_idx,
                    mode,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    ctypes.byref(e_cnt),
                    ctypes.byref(l_cnt),
                    ctypes.byref(v_cnt),
                ),
                "step_extract_entity_int_lists",
            )
            ne, nl, nv = int(e_cnt.value), int(l_cnt.value), int(v_cnt.value)
            entity_ids = np.empty((ne,), dtype=np.int64)
            entity_offsets = np.zeros((ne + 1,), dtype=np.int64)
            list_offsets = np.zeros((nl + 1,), dtype=np.int64)
            values = np.empty((nv,), dtype=np.int64)
            if ne > 0 or nl > 0 or nv > 0:
                _raise_for_call(
                    fn(
                        self._handle,
                        encoded,
                        arg_idx,
                        mode,
                        ne,
                        nl,
                        nv,
                        _data_pointer(entity_ids),
                        entity_offsets.ctypes.data,
                        list_offsets.ctypes.data,
                        _data_pointer(values),
                        ctypes.byref(e_cnt),
                        ctypes.byref(l_cnt),
                        ctypes.byref(v_cnt),
                    ),
                    "step_extract_entity_int_lists",
                )
            return NativeStepIntLists(
                entity_ids=entity_ids,
                entity_offsets=entity_offsets,
                list_offsets=list_offsets,
                values=values,
            )


@final
class NativeIgesDocument:
    """Managed native IGES 5.3 parsed document supporting bulk numeric extraction."""

    def __init__(
        self,
        data: bytes | bytearray | memoryview,
        /,
        *,
        validate_graph: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._handle = _P()
        self._library = _load_library()
        self._raw = _immutable_bytes(data)
        self._buf = np.frombuffer(self._raw, dtype=np.uint8)
        self._summary = _IgesSummary()
        status = self._library["phx_mc_iges_parse"](
            self._buf.ctypes.data if self._buf.size > 0 else 0,
            self._buf.size,
            1 if validate_graph else 0,
            ctypes.byref(self._handle),
            ctypes.byref(self._summary),
        )
        if status not in (MeshcoreStatus.OK, MeshcoreStatus.INVALID_INPUT):
            self.close()
            _raise_for_call(status, "iges_parse")
        self.ok = status == MeshcoreStatus.OK

    def __copy__(self) -> NoReturn:
        raise TypeError("NativeIgesDocument owns a native handle and cannot be copied.")

    def __deepcopy__(self, memo: dict[int, object], /) -> NoReturn:
        raise TypeError("NativeIgesDocument owns a native handle and cannot be copied.")

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._handle.value:
                handle = self._handle
                self._handle = _P()
                self._closed = True
                self._library["phx_mc_iges_free"](handle)
            else:
                self._closed = True

    def __enter__(self) -> NativeIgesDocument:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except BaseException:
            pass

    def export_ast(self) -> NativeIgesAst:
        """Export the parsed IGES AST or structured parse error from this handle."""
        with self._lock:
            if self._closed:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "NativeIgesDocument is closed."
                )
            return _export_iges_ast_from_handle(
                self._library, self._handle, self._summary, self.ok
            )

    def extract_param_reals(
        self,
        *,
        entity_type: int = 0,
        de_pointer: int = 0,
        start_param: int = 0,
        param_count: int = 0,
    ) -> NativeIgesParamReals:
        """Bulk-extract binary64 real parameters from matching IGES directory entries."""
        etype = _nonnegative_int32_argument(entity_type, "entity_type")
        de_ptr = _nonnegative_int32_argument(de_pointer, "de_pointer")
        start = _nonnegative_int32_argument(start_param, "start_param")
        count_arg = _nonnegative_int32_argument(param_count, "param_count")
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "NativeIgesDocument is closed."
                )
            e_cnt = _I64(0)
            v_cnt = _I64(0)
            fn = self._library["phx_mc_iges_extract_param_reals"]
            _raise_for_call(
                fn(
                    self._handle,
                    etype,
                    de_ptr,
                    start,
                    count_arg,
                    0,
                    0,
                    0,
                    0,
                    0,
                    ctypes.byref(e_cnt),
                    ctypes.byref(v_cnt),
                ),
                "iges_extract_param_reals",
            )
            ne, nv = int(e_cnt.value), int(v_cnt.value)
            de_pointers = np.empty((ne,), dtype=np.int32)
            offsets = np.zeros((ne + 1,), dtype=np.int64)
            values = np.empty((nv,), dtype=np.float64)
            if ne > 0 or nv > 0:
                _raise_for_call(
                    fn(
                        self._handle,
                        etype,
                        de_ptr,
                        start,
                        count_arg,
                        ne,
                        nv,
                        _data_pointer(de_pointers),
                        offsets.ctypes.data,
                        _data_pointer(values),
                        ctypes.byref(e_cnt),
                        ctypes.byref(v_cnt),
                    ),
                    "iges_extract_param_reals",
                )
            return NativeIgesParamReals(
                de_pointers=de_pointers, offsets=offsets, values=values
            )


def step_extract_cartesian_points(
    source: bytes | bytearray | memoryview | NativeStepDocument,
    entity_type_name: str | None = None,
    /,
    *,
    validate_graph: bool = False,
) -> NativeStepPoints:
    """Bulk-extract STEP Cartesian points without Python AST hydration."""
    if isinstance(source, NativeStepDocument):
        return source.extract_cartesian_points(entity_type_name)
    with NativeStepDocument(source, validate_graph=validate_graph) as doc:
        if not doc.ok:
            raise ValueError("step_extract_cartesian_points: STEP parse failed.")
        return doc.extract_cartesian_points(entity_type_name)


def step_extract_entity_int_lists(
    source: bytes | bytearray | memoryview | NativeStepDocument,
    entity_type_name: str,
    arg_index: int,
    /,
    *,
    value_mode: int = 0,
    validate_graph: bool = False,
) -> NativeStepIntLists:
    """Bulk-extract STEP 1D/2D integer or #ref lists into a 2-level CSR structure."""
    if isinstance(source, NativeStepDocument):
        return source.extract_entity_int_lists(
            entity_type_name, arg_index, value_mode=value_mode
        )
    with NativeStepDocument(source, validate_graph=validate_graph) as doc:
        if not doc.ok:
            raise ValueError("step_extract_entity_int_lists: STEP parse failed.")
        return doc.extract_entity_int_lists(
            entity_type_name, arg_index, value_mode=value_mode
        )


def iges_extract_param_reals(
    source: bytes | bytearray | memoryview | NativeIgesDocument,
    /,
    *,
    entity_type: int = 0,
    de_pointer: int = 0,
    start_param: int = 0,
    param_count: int = 0,
    validate_graph: bool = False,
) -> NativeIgesParamReals:
    """Bulk-extract binary64 real parameters from a parsed IGES 5.3 document."""
    if isinstance(source, NativeIgesDocument):
        return source.extract_param_reals(
            entity_type=entity_type,
            de_pointer=de_pointer,
            start_param=start_param,
            param_count=param_count,
        )
    with NativeIgesDocument(source, validate_graph=validate_graph) as doc:
        if not doc.ok:
            raise ValueError("iges_extract_param_reals: IGES parse failed.")
        return doc.extract_param_reals(
            entity_type=entity_type,
            de_pointer=de_pointer,
            start_param=start_param,
            param_count=param_count,
        )


class _BrepSessionCreateRequest(ctypes.Structure):
    _fields_ = [
        ("vertex_count", _I64),
        ("vertex_points", _P),
        ("vertex_tolerances", _P),
        ("edge_count", _I64),
        ("edge_vertices", _P),
        ("edge_curve_nodes", _P),
        ("edge_ranges", _P),
        ("edge_degenerate", _P),
        ("coedge_count", _I64),
        ("coedge_edges", _P),
        ("coedge_senses", _P),
        ("coedge_uv_offsets", _P),
        ("coedge_uv_points", _P),
        ("coedge_uv_point_count", _I64),
        ("loop_count", _I64),
        ("loop_faces", _P),
        ("loop_coedge_offsets", _P),
        ("loop_is_outer", _P),
        ("face_count", _I64),
        ("face_surface_nodes", _P),
        ("face_orientations", _P),
        ("face_periods", _P),
        ("face_uv_domains", _P),
        ("face_loop_offsets", _P),
        ("face_is_planar", _P),
        ("face_plane_normals", _P),
        ("face_plane_offsets", _P),
        ("face_bboxes", _P),
        ("reconstruct_shells", _I32),
        ("parallelism", _I32),
        ("cad_model", _P),
    ]


def _validate_coeff_bounds(
    model: CadModel,
    coeff_lo: object | None,
    coeff_hi: object | None,
    /,
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    if (coeff_lo is None) != (coeff_hi is None):
        raise ValueError("coeff_lo and coeff_hi must both be provided or both be None.")
    if coeff_lo is None or coeff_hi is None:
        return None, None, 0
    clo = _real_array(coeff_lo, "coeff_lo")
    chi = _real_array(coeff_hi, "coeff_hi")
    if clo.ndim != 1 or chi.ndim != 1:
        raise ValueError("coeff_lo and coeff_hi must be one-dimensional arrays.")
    if clo.shape != chi.shape:
        raise ValueError(
            f"coeff_lo length {clo.size} does not match coeff_hi length {chi.size}."
        )
    expected = model.node_reals.size
    if clo.size != expected:
        raise ValueError(
            f"coeff_lo and coeff_hi length {clo.size} must match model.node_reals length {expected}."
        )
    if clo.size and (
        bool(np.any(np.isnan(clo)))
        or bool(np.any(np.isnan(chi)))
        or bool(np.any(clo > chi))
    ):
        raise ValueError(
            "coeff_lo and coeff_hi must be non-NaN with coeff_lo <= coeff_hi."
        )
    return clo, chi, clo.size


def _brep_face_geometry_banks(
    nf: int,
    /,
    *,
    face_surface_nodes: np.ndarray | None,
    face_periods: np.ndarray | None,
    face_uv_domains: np.ndarray | None,
    face_is_planar: np.ndarray | None,
    face_plane_normals: np.ndarray | None,
    face_plane_offsets: np.ndarray | None,
    face_bboxes: np.ndarray | None,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Normalize the optional geometry banks against the admitted face count."""
    fsn: np.ndarray | None = None
    if face_surface_nodes is not None:
        fsn = _native_integer_array(
            face_surface_nodes, "face_surface_nodes", np.dtype(np.int32)
        )
        if fsn.shape != (nf,):
            raise ValueError("face_surface_nodes must have shape (F,).")

    fp: np.ndarray | None = None
    if face_periods is not None:
        fp = _real_array(face_periods, "face_periods")
        if fp.shape != (nf, 2):
            raise ValueError("face_periods must have shape (F, 2).")

    fud: np.ndarray | None = None
    if face_uv_domains is not None:
        fud = _real_array(face_uv_domains, "face_uv_domains")
        if fud.shape != (nf, 4):
            raise ValueError("face_uv_domains must have shape (F, 4).")

    fip: np.ndarray | None = None
    if face_is_planar is not None:
        fip = _flag_array(face_is_planar, "face_is_planar", np.dtype(np.uint8))
        if fip.shape != (nf,):
            raise ValueError("face_is_planar must have shape (F,).")

    fpn: np.ndarray | None = None
    if face_plane_normals is not None:
        fpn = _real_array(face_plane_normals, "face_plane_normals")
        if fpn.shape != (nf, 3):
            raise ValueError("face_plane_normals must have shape (F, 3).")

    fpo: np.ndarray | None = None
    if face_plane_offsets is not None:
        fpo = _real_array(face_plane_offsets, "face_plane_offsets")
        if fpo.shape != (nf,):
            raise ValueError("face_plane_offsets must have shape (F,).")

    fbb: np.ndarray | None = None
    if face_bboxes is not None:
        fbb = _real_array(face_bboxes, "face_bboxes")
        if fbb.shape != (nf, 6):
            raise ValueError("face_bboxes must have shape (F, 6).")
    return fsn, fp, fud, fip, fpn, fpo, fbb


@final
class NativeBrepSession:
    """Managed opaque handle to a committed native phx_mc_brep_session."""

    def __init__(
        self,
        handle: _P,
        library: MeshcoreLibrary,
        *,
        cad_model: CadModel | None = None,
    ) -> None:
        self._handle = handle
        self._library = library
        self._lock = threading.Lock()
        self._closed = False
        self._cad_model = cad_model

    def __copy__(self) -> NoReturn:
        raise TypeError("NativeBrepSession owns a native handle and cannot be copied.")

    def __deepcopy__(self, memo: dict[int, object], /) -> NoReturn:
        raise TypeError("NativeBrepSession owns a native handle and cannot be copied.")

    @classmethod
    def from_face_bboxes(
        cls,
        face_bboxes: np.ndarray,
        /,
        *,
        face_orientations: np.ndarray | None = None,
        parallelism: int | None = None,
    ) -> NativeBrepSession:
        """Create a lightweight BVH-indexed session from (F, 6) face AABBs."""
        boxes = _real_array(face_bboxes, "face_bboxes")
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise ValueError("face_bboxes must have shape (F, 6).")
        n = boxes.shape[0]
        if face_orientations is None:
            orients = np.ones((n,), dtype=np.int8)
        else:
            orients = _native_integer_array(
                face_orientations, "face_orientations", np.dtype(np.int8)
            )
            if orients.shape != (n,):
                raise ValueError("face_orientations must have shape (F,).")
        loop_offsets = np.zeros((n + 1,), dtype=np.int64)
        from .._exact_kernels import exact_kernel_parallelism

        workers = _nonnegative_int32_argument(
            exact_kernel_parallelism() if parallelism is None else parallelism,
            "parallelism",
        )
        req = _BrepSessionCreateRequest()
        req.face_count = n
        req.face_orientations = _data_pointer(orients)
        req.face_loop_offsets = loop_offsets.ctypes.data
        req.face_bboxes = _data_pointer(boxes)
        req.coedge_uv_point_count = 0
        req.reconstruct_shells = 0
        req.parallelism = workers
        req.cad_model = 0
        library = _load_library()
        handle = _P()
        _raise_for_call(
            library["phx_mc_brep_session_create"](
                ctypes.byref(req), ctypes.byref(handle)
            ),
            "brep_session_create",
        )
        return cls(handle, library)

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._handle.value:
                handle = self._handle
                self._handle = _P()
                self._closed = True
                self._library["phx_mc_brep_session_free"](handle)
            else:
                self._closed = True

    def __enter__(self) -> NativeBrepSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except BaseException:
            pass

    @property
    def generation(self) -> int:
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            gen = _U64()
            _raise_for_call(
                self._library["phx_mc_brep_session_generation"](
                    self._handle, ctypes.byref(gen)
                ),
                "brep_session_generation",
            )
            return int(gen.value)

    def broad_phase_pairs(
        self,
        other: NativeBrepSession | None = None,
        /,
        *,
        tolerance: float = 0.0,
        parallelism: int | None = None,
    ) -> np.ndarray:
        """Return canonically sorted (K, 2) int32 overlapping face pairs."""
        tol = finite_real_scalar(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be non-negative.")
        from .._exact_kernels import exact_kernel_parallelism

        workers = _nonnegative_int32_argument(
            exact_kernel_parallelism() if parallelism is None else parallelism,
            "parallelism",
        )
        if other is not None:
            if not isinstance(other, NativeBrepSession):
                raise TypeError("other must be a NativeBrepSession or None.")
            if other._library is not self._library:
                raise ValueError(
                    "Both B-Rep sessions must belong to the same meshcore library."
                )

        def _query(other_handle: _P) -> np.ndarray:
            count = ctypes.c_int64()
            _raise_for_call(
                self._library["phx_mc_brep_session_broad_phase_pairs"](
                    self._handle,
                    other_handle,
                    tol,
                    workers,
                    0,
                    0,
                    ctypes.byref(count),
                ),
                "brep_session_broad_phase_pairs",
            )
            pairs = np.empty((count.value, 2), dtype=np.int32)
            if count.value > 0:
                _raise_for_call(
                    self._library["phx_mc_brep_session_broad_phase_pairs"](
                        self._handle,
                        other_handle,
                        tol,
                        workers,
                        count.value,
                        pairs.ctypes.data,
                        ctypes.byref(count),
                    ),
                    "brep_session_broad_phase_pairs",
                )
            return pairs

        if other is None:
            with self._lock:
                if self._closed or not self._handle.value:
                    raise MeshcoreError(
                        MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                    )
                return _query(_P(0))
        if other is self:
            with self._lock:
                if self._closed or not self._handle.value:
                    raise MeshcoreError(
                        MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                    )
                return _query(self._handle)
        first, second = (self, other) if id(self) < id(other) else (other, self)
        with first._lock, second._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            if other._closed or not other._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "Other BrepSession is closed."
                )
            return _query(other._handle)

    def locate_points(
        self,
        points: np.ndarray,
        /,
        *,
        boundary_tolerance: float = 1e-9,
        parallelism: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Classify (N, 3) points against solids via BVH ray parity."""
        pts = _real_array(points, "points")
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("points must have shape (N, 3).")
        btol = finite_real_scalar(boundary_tolerance, "boundary_tolerance")
        if btol < 0.0:
            raise ValueError("boundary_tolerance must be non-negative.")
        n = pts.shape[0]
        from .._exact_kernels import exact_kernel_parallelism

        workers = _nonnegative_int32_argument(
            exact_kernel_parallelism() if parallelism is None else parallelism,
            "parallelism",
        )
        solid_ids = np.empty((n,), dtype=np.int32)
        face_ids = np.empty((n,), dtype=np.int32)
        statuses = np.empty((n,), dtype=np.int8)
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            _raise_for_call(
                self._library["phx_mc_brep_session_locate_points"](
                    self._handle,
                    n,
                    _data_pointer(pts),
                    btol,
                    workers,
                    _data_pointer(solid_ids),
                    _data_pointer(face_ids),
                    _data_pointer(statuses),
                ),
                "brep_session_locate_points",
            )
        return solid_ids, face_ids, statuses

    @classmethod
    def from_topology(
        cls,
        *,
        vertex_points: np.ndarray,
        edge_vertices: np.ndarray,
        coedge_edges: np.ndarray,
        coedge_senses: np.ndarray,
        loop_faces: np.ndarray,
        loop_coedge_offsets: np.ndarray,
        loop_is_outer: np.ndarray,
        face_orientations: np.ndarray,
        face_loop_offsets: np.ndarray,
        vertex_tolerances: np.ndarray | None = None,
        edge_curve_nodes: np.ndarray | None = None,
        edge_ranges: np.ndarray | None = None,
        edge_degenerate: np.ndarray | None = None,
        coedge_uv_offsets: np.ndarray | None = None,
        coedge_uv_points: np.ndarray | None = None,
        face_surface_nodes: np.ndarray | None = None,
        face_periods: np.ndarray | None = None,
        face_uv_domains: np.ndarray | None = None,
        face_is_planar: np.ndarray | None = None,
        face_plane_normals: np.ndarray | None = None,
        face_plane_offsets: np.ndarray | None = None,
        face_bboxes: np.ndarray | None = None,
        reconstruct_shells: bool = True,
        parallelism: int | None = None,
        cad_model: CadModel | None = None,
    ) -> NativeBrepSession:
        """Create a committed native B-Rep session from full SoA topology banks."""
        vp = _real_array(vertex_points, "vertex_points")
        if vp.ndim != 2 or vp.shape[1] != 3:
            raise ValueError("vertex_points must have shape (V, 3).")
        nv = vp.shape[0]

        ev = _native_integer_array(edge_vertices, "edge_vertices", np.dtype(np.int32))
        if ev.ndim != 2 or ev.shape[1] != 2:
            raise ValueError("edge_vertices must have shape (E, 2).")
        ne = ev.shape[0]

        ce_e = _native_integer_array(coedge_edges, "coedge_edges", np.dtype(np.int32))
        if ce_e.ndim != 1:
            raise ValueError("coedge_edges must have shape (CE,).")
        nce = ce_e.shape[0]

        ce_s = _native_integer_array(coedge_senses, "coedge_senses", np.dtype(np.int8))
        if ce_s.shape != (nce,):
            raise ValueError("coedge_senses must have shape (CE,).")

        lf = _native_integer_array(loop_faces, "loop_faces", np.dtype(np.int32))
        if lf.ndim != 1:
            raise ValueError("loop_faces must have shape (L,).")
        nl = lf.shape[0]

        lco = _native_integer_array(
            loop_coedge_offsets, "loop_coedge_offsets", np.dtype(np.int64)
        )
        _validate_csr_offsets(lco, nl, nce, "loop_coedge_offsets", exact_end=True)

        lio = _flag_array(loop_is_outer, "loop_is_outer", np.dtype(np.uint8))
        if lio.shape != (nl,):
            raise ValueError("loop_is_outer must have shape (L,).")

        fo = _native_integer_array(
            face_orientations, "face_orientations", np.dtype(np.int8)
        )
        if fo.ndim != 1:
            raise ValueError("face_orientations must have shape (F,).")
        nf = fo.shape[0]

        flo = _native_integer_array(
            face_loop_offsets, "face_loop_offsets", np.dtype(np.int64)
        )
        _validate_csr_offsets(flo, nf, nl, "face_loop_offsets", exact_end=True)

        vt: np.ndarray | None = None
        if vertex_tolerances is not None:
            vt = _real_array(vertex_tolerances, "vertex_tolerances")
            if vt.shape != (nv,):
                raise ValueError("vertex_tolerances must have shape (V,).")

        ecn: np.ndarray | None = None
        if edge_curve_nodes is not None:
            ecn = _native_integer_array(
                edge_curve_nodes, "edge_curve_nodes", np.dtype(np.int32)
            )
            if ecn.shape != (ne,):
                raise ValueError("edge_curve_nodes must have shape (E,).")

        er: np.ndarray | None = None
        if edge_ranges is not None:
            er = _real_array(edge_ranges, "edge_ranges")
            if er.shape != (ne, 2):
                raise ValueError("edge_ranges must have shape (E, 2).")

        ed: np.ndarray | None = None
        if edge_degenerate is not None:
            ed = _flag_array(edge_degenerate, "edge_degenerate", np.dtype(np.uint8))
            if ed.shape != (ne,):
                raise ValueError("edge_degenerate must have shape (E,).")

        cuo: np.ndarray | None = None
        cup: np.ndarray | None = None
        uv_count = 0
        if coedge_uv_points is not None and coedge_uv_offsets is None:
            raise ValueError("coedge_uv_points requires coedge_uv_offsets.")
        if coedge_uv_offsets is not None:
            cuo = _native_integer_array(
                coedge_uv_offsets, "coedge_uv_offsets", np.dtype(np.int64)
            )
            if coedge_uv_points is not None:
                cup = _real_array(coedge_uv_points, "coedge_uv_points")
                if cup.ndim != 2 or cup.shape[1] != 2:
                    raise ValueError("coedge_uv_points must have shape (U, 2).")
                uv_count = cup.shape[0]
            _validate_csr_offsets(cuo, nce, uv_count, "coedge_uv_offsets")

        fsn, fp, fud, fip, fpn, fpo, fbb = _brep_face_geometry_banks(
            nf,
            face_surface_nodes=face_surface_nodes,
            face_periods=face_periods,
            face_uv_domains=face_uv_domains,
            face_is_planar=face_is_planar,
            face_plane_normals=face_plane_normals,
            face_plane_offsets=face_plane_offsets,
            face_bboxes=face_bboxes,
        )

        cad_struct: _CadModel | None = None
        _cad_keep: tuple[np.ndarray, ...] = ()
        if cad_model is not None:
            cad_struct, _cad_keep = _cad_model_structure(cad_model)

        from .._exact_kernels import exact_kernel_parallelism

        workers = _nonnegative_int32_argument(
            exact_kernel_parallelism() if parallelism is None else parallelism,
            "parallelism",
        )
        req = _BrepSessionCreateRequest()
        req.vertex_count = nv
        req.vertex_points = _data_pointer(vp)
        req.vertex_tolerances = _data_pointer(vt)
        req.edge_count = ne
        req.edge_vertices = _data_pointer(ev)
        req.edge_curve_nodes = _data_pointer(ecn)
        req.edge_ranges = _data_pointer(er)
        req.edge_degenerate = _data_pointer(ed)
        req.coedge_count = nce
        req.coedge_edges = _data_pointer(ce_e)
        req.coedge_senses = _data_pointer(ce_s)
        req.coedge_uv_offsets = _data_pointer(cuo)
        req.coedge_uv_points = _data_pointer(cup)
        req.coedge_uv_point_count = uv_count
        req.loop_count = nl
        req.loop_faces = _data_pointer(lf)
        req.loop_coedge_offsets = _data_pointer(lco)
        req.loop_is_outer = _data_pointer(lio)
        req.face_count = nf
        req.face_surface_nodes = _data_pointer(fsn)
        req.face_orientations = _data_pointer(fo)
        req.face_periods = _data_pointer(fp)
        req.face_uv_domains = _data_pointer(fud)
        req.face_loop_offsets = _data_pointer(flo)
        req.face_is_planar = _data_pointer(fip)
        req.face_plane_normals = _data_pointer(fpn)
        req.face_plane_offsets = _data_pointer(fpo)
        req.face_bboxes = _data_pointer(fbb)
        req.reconstruct_shells = 1 if reconstruct_shells else 0
        req.parallelism = workers
        req.cad_model = 0 if cad_struct is None else ctypes.addressof(cad_struct)

        library = _load_library()
        handle = _P()
        _raise_for_call(
            library["phx_mc_brep_session_create"](
                ctypes.byref(req), ctypes.byref(handle)
            ),
            "brep_session_create",
        )
        del _cad_keep
        return cls(handle, library, cad_model=cad_model)

    def export_topology(self) -> NativeBrepTopology:
        """Export committed topology arrays from this native B-Rep session."""
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            sizes = np.zeros((10,), dtype=np.int64)
            _raise_for_call(
                self._library["phx_mc_brep_session_export_sizes"](
                    self._handle, sizes.ctypes.data
                ),
                "brep_session_export_sizes",
            )
            nv, ne, nce, nl, nf, nsh, nso, nuv, nsf, nss = (int(v) for v in sizes)
            vp = np.empty((nv, 3), dtype=np.float64)
            ev = np.empty((ne, 2), dtype=np.int32)
            ecn = np.empty((ne,), dtype=np.int32)
            er = np.empty((ne, 2), dtype=np.float64)
            ed = np.empty((ne,), dtype=np.uint8)
            ce_e = np.empty((nce,), dtype=np.int32)
            ce_s = np.empty((nce,), dtype=np.int8)
            cuo = np.zeros((nce + 1,), dtype=np.int64)
            cup = np.empty((nuv, 2), dtype=np.float64)
            lf = np.empty((nl,), dtype=np.int32)
            lco = np.zeros((nl + 1,), dtype=np.int64)
            lio = np.empty((nl,), dtype=np.uint8)
            fsn = np.empty((nf,), dtype=np.int32)
            fo = np.empty((nf,), dtype=np.int8)
            flo = np.zeros((nf + 1,), dtype=np.int64)
            sfo = np.zeros((nsh + 1,), dtype=np.int64)
            sic = np.empty((nsh,), dtype=np.uint8)
            svs = np.empty((nsh,), dtype=np.int8)
            sf = np.empty((nsf,), dtype=np.int32)
            sf_o = np.empty((nsf,), dtype=np.int8)
            sso = np.zeros((nso + 1,), dtype=np.int64)
            ss = np.empty((nss,), dtype=np.int32)

            arr = _BrepSessionExportArrays(
                vertex_capacity=nv,
                vertex_points=vp.ctypes.data if nv else 0,
                edge_capacity=ne,
                edge_vertices=ev.ctypes.data if ne else 0,
                edge_curve_nodes=ecn.ctypes.data if ne else 0,
                edge_ranges=er.ctypes.data if ne else 0,
                edge_degenerate=ed.ctypes.data if ne else 0,
                coedge_capacity=nce,
                coedge_edges=ce_e.ctypes.data if nce else 0,
                coedge_senses=ce_s.ctypes.data if nce else 0,
                coedge_uv_offsets=cuo.ctypes.data,
                uv_point_capacity=nuv,
                coedge_uv_points=cup.ctypes.data if nuv else 0,
                loop_capacity=nl,
                loop_faces=lf.ctypes.data if nl else 0,
                loop_coedge_offsets=lco.ctypes.data,
                loop_is_outer=lio.ctypes.data if nl else 0,
                face_capacity=nf,
                face_surface_nodes=fsn.ctypes.data if nf else 0,
                face_orientations=fo.ctypes.data if nf else 0,
                face_loop_offsets=flo.ctypes.data,
                shell_capacity=nsh,
                shell_face_offsets=sfo.ctypes.data,
                shell_is_closed=sic.ctypes.data if nsh else 0,
                shell_volume_signs=svs.ctypes.data if nsh else 0,
                shell_face_capacity=nsf,
                shell_faces=sf.ctypes.data if nsf else 0,
                shell_face_orientations=sf_o.ctypes.data if nsf else 0,
                solid_capacity=nso,
                solid_shell_offsets=sso.ctypes.data,
                solid_shell_capacity=nss,
                solid_shells=ss.ctypes.data if nss else 0,
            )
            _raise_for_call(
                self._library["phx_mc_brep_session_export_topology"](
                    self._handle, ctypes.byref(arr)
                ),
                "brep_session_export_topology",
            )
            return NativeBrepTopology(
                vertex_points=vp,
                edge_vertices=ev,
                edge_curve_nodes=ecn,
                edge_ranges=er,
                edge_degenerate=ed,
                coedge_edges=ce_e,
                coedge_senses=ce_s,
                coedge_uv_offsets=cuo,
                coedge_uv_points=cup,
                loop_faces=lf,
                loop_coedge_offsets=lco,
                loop_is_outer=lio,
                face_surface_nodes=fsn,
                face_orientations=fo,
                face_loop_offsets=flo,
                shell_face_offsets=sfo,
                shell_is_closed=sic,
                shell_volume_signs=svs,
                shell_faces=sf,
                shell_face_orientations=sf_o,
                solid_shell_offsets=sso,
                solid_shells=ss,
            )

    def heal(
        self,
        *,
        max_healing_tolerance: float = 0.0,
        min_edge_length: float = 0.0,
        stitch_gaps: bool = False,
        collapse_micro_edges: bool = False,
        remove_sliver_faces: bool = False,
        normalize_periodic_seams: bool = False,
        orient_shells: bool = False,
        parallelism: int | None = None,
    ) -> NativeBrepHealResult:
        """Run displacement-bounded native topology healing passes on this session."""
        max_tol = finite_real_scalar(max_healing_tolerance, "max_healing_tolerance")
        if max_tol < 0.0:
            raise ValueError("max_healing_tolerance must be non-negative.")
        min_len = finite_real_scalar(min_edge_length, "min_edge_length")
        if min_len < 0.0:
            raise ValueError("min_edge_length must be non-negative.")
        from .._exact_kernels import exact_kernel_parallelism

        workers = _nonnegative_int32_argument(
            exact_kernel_parallelism() if parallelism is None else parallelism,
            "parallelism",
        )
        req = _BrepHealRequest(
            max_healing_tolerance=max_tol,
            min_edge_length=min_len,
            stitch_gaps=1 if stitch_gaps else 0,
            collapse_micro_edges=1 if collapse_micro_edges else 0,
            remove_sliver_faces=1 if remove_sliver_faces else 0,
            normalize_periodic_seams=1 if normalize_periodic_seams else 0,
            orient_shells=1 if orient_shells else 0,
            parallelism=workers,
        )
        out_handle = _P()
        report_handle = _P()
        summary = _BrepHealSummary()
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            status = self._library["phx_mc_brep_session_heal"](
                self._handle,
                ctypes.byref(req),
                ctypes.byref(out_handle),
                ctypes.byref(report_handle),
                ctypes.byref(summary),
            )
            library = self._library
            cad_model_ref = self._cad_model
        healed_session: NativeBrepSession | None = (
            NativeBrepSession(out_handle, library, cad_model=cad_model_ref)
            if out_handle.value
            else None
        )
        returned = False
        try:
            if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
                _raise_for_call(status, "brep_session_heal")
            nd = int(summary.vertex_displacement_count)
            no = int(summary.unhealed_open_edge_count)
            nr = int(summary.reason_length)
            disp_ids = np.empty((nd,), dtype=np.int32)
            disp_vals = np.empty((nd,), dtype=np.float64)
            open_edges = np.empty((no,), dtype=np.int32)
            reason_buf = ctypes.create_string_buffer(max(1, nr))
            if report_handle.value:
                _raise_for_call(
                    library["phx_mc_brep_heal_report_export"](
                        report_handle,
                        nd,
                        disp_ids.ctypes.data if nd else 0,
                        disp_vals.ctypes.data if nd else 0,
                        no,
                        open_edges.ctypes.data if no else 0,
                        nr,
                        ctypes.addressof(reason_buf) if nr else 0,
                    ),
                    "brep_heal_report_export",
                )
            result = NativeBrepHealResult(
                succeeded=bool(summary.succeeded),
                reason=reason_buf.raw[:nr].decode("utf-8", errors="replace"),
                session=healed_session,
                max_vertex_displacement=float(summary.max_vertex_displacement),
                max_edge_displacement=float(summary.max_edge_displacement),
                vertices_merged=int(summary.vertices_merged),
                edges_stitched=int(summary.edges_stitched),
                micro_edges_collapsed=int(summary.micro_edges_collapsed),
                sliver_faces_removed=int(summary.sliver_faces_removed),
                seams_normalized=int(summary.seams_normalized),
                shells_flipped=int(summary.shells_flipped),
                vertex_displacement_ids=disp_ids,
                vertex_displacement_values=disp_vals,
                unhealed_open_edges=open_edges,
            )
            returned = True
            return result
        finally:
            if not returned and healed_session is not None:
                healed_session.close()
            if report_handle.value:
                library["phx_mc_brep_heal_report_free"](report_handle)

    def counts(self) -> NativeBrepCounts:
        """Return topology entity counts (vertices..solids) for this session."""
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            counts_arr = np.zeros((7,), dtype=np.int64)
            _raise_for_call(
                self._library["phx_mc_brep_session_counts"](
                    self._handle, counts_arr.ctypes.data
                ),
                "brep_session_counts",
            )
            return NativeBrepCounts(
                vertices=int(counts_arr[0]),
                edges=int(counts_arr[1]),
                coedges=int(counts_arr[2]),
                loops=int(counts_arr[3]),
                faces=int(counts_arr[4]),
                shells=int(counts_arr[5]),
                solids=int(counts_arr[6]),
            )

    def total_volume(self) -> float:
        """Return total signed volume across solids of this committed session."""
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            vol = _F64(0.0)
            _raise_for_call(
                self._library["phx_mc_brep_session_total_volume"](
                    self._handle, ctypes.byref(vol)
                ),
                "brep_session_total_volume",
            )
            return float(vol.value)

    def boolean_lineage(self) -> np.ndarray:
        """Export structured ``(result_face, source_operand, source_face)`` rows."""
        with self._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            count = _I64(0)
            fn = self._library["phx_mc_brep_session_boolean_lineage"]
            _raise_for_call(
                fn(self._handle, 0, 0, ctypes.byref(count)),
                "brep_session_boolean_lineage",
            )
            n = int(count.value)
            rows = np.empty((n,), dtype=_BREP_FACE_LINEAGE_DTYPE)
            if n > 0:
                _raise_for_call(
                    fn(self._handle, n, rows.ctypes.data, ctypes.byref(count)),
                    "brep_session_boolean_lineage",
                )
            return rows

    def boolean(
        self,
        other: NativeBrepSession,
        op: int | str,
        /,
        *,
        tolerance: float = 1e-9,
        parallelism: int | None = None,
    ) -> NativeBrepBooleanResult:
        """Run a native B-Rep Boolean operation with lock ordering by object id."""
        if not isinstance(other, NativeBrepSession):
            raise TypeError("other must be a NativeBrepSession.")
        if other._library is not self._library:
            raise ValueError(
                "Both B-Rep sessions must belong to the same meshcore library."
            )
        op_code = _parse_brep_boolean_op(op)
        tol = finite_real_scalar(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be non-negative.")
        from .._exact_kernels import exact_kernel_parallelism

        workers = _nonnegative_int32_argument(
            exact_kernel_parallelism() if parallelism is None else parallelism,
            "parallelism",
        )

        def _invoke(handle_b: _P) -> NativeBrepBooleanResult:
            out_handle = _P()
            bool_status = _I32(0)
            stats = np.zeros((4,), dtype=np.int64)
            lineage_count = _I64(0)
            status = self._library["phx_mc_brep_session_boolean"](
                self._handle,
                handle_b,
                op_code,
                tol,
                workers,
                ctypes.byref(out_handle),
                ctypes.byref(bool_status),
                stats.ctypes.data,
                ctypes.byref(lineage_count),
            )
            if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
                if out_handle.value:
                    self._library["phx_mc_brep_session_free"](out_handle)
                _raise_for_call(status, "brep_session_boolean")
            out_session = (
                NativeBrepSession(out_handle, self._library) if out_handle.value else None
            )
            return NativeBrepBooleanResult(
                session=out_session,
                boolean_status=int(bool_status.value),
                broad_phase_pairs=int(stats[0]),
                intersected_pairs=int(stats[1]),
                touched_faces_a=int(stats[2]),
                touched_faces_b=int(stats[3]),
                face_lineage_count=int(lineage_count.value),
            )

        if other is self:
            with self._lock:
                if self._closed or not self._handle.value:
                    raise MeshcoreError(
                        MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                    )
                return _invoke(self._handle)
        first, second = (self, other) if id(self) < id(other) else (other, self)
        with first._lock, second._lock:
            if self._closed or not self._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "BrepSession is closed."
                )
            if other._closed or not other._handle.value:
                raise MeshcoreError(
                    MeshcoreStatus.STALE_GENERATION, "Other BrepSession is closed."
                )
            return _invoke(other._handle)


BREP_BOOLEAN_UNION = 0
BREP_BOOLEAN_INTERSECTION = 1
BREP_BOOLEAN_DIFFERENCE = 2
BREP_BOOLEAN_PARTITION = 3

_BREP_BOOLEAN_OP_NAMES: dict[str, int] = {
    "union": BREP_BOOLEAN_UNION,
    "intersection": BREP_BOOLEAN_INTERSECTION,
    "difference": BREP_BOOLEAN_DIFFERENCE,
    "partition": BREP_BOOLEAN_PARTITION,
}


def _parse_brep_boolean_op(op: int | str, /) -> int:
    if isinstance(op, str):
        code = _BREP_BOOLEAN_OP_NAMES.get(op)
        if code is None:
            raise ValueError(
                f"Unknown B-Rep Boolean op {op!r}; expected one of {tuple(_BREP_BOOLEAN_OP_NAMES)}."
            )
        return code
    code = _int32_argument(op, "op")
    if not 0 <= code <= 3:
        raise ValueError(f"B-Rep Boolean op must lie in [0, 3]; got {code}.")
    return code


_BREP_FACE_LINEAGE_DTYPE = np.dtype(
    [
        ("result_face", np.int32),
        ("source_operand", np.int32),
        ("source_face", np.int32),
    ],
    align=True,
)


_KRAWCZYK_ROOT_DTYPE = np.dtype(
    [
        ("dim", np.int32),
        ("status", np.int32),
        ("lower", np.float64, (6,)),
        ("upper", np.float64, (6,)),
        ("midpoint", np.float64, (6,)),
        ("contraction", np.float64),
    ],
    align=True,
)


class NativeBrepCounts(NamedTuple):
    """Topology entity counts of a committed ``NativeBrepSession``."""

    vertices: int
    edges: int
    coedges: int
    loops: int
    faces: int
    shells: int
    solids: int


@dataclass(frozen=True, slots=True)
class NativeBrepBooleanResult:
    """Result handle, status, and statistics of ``NativeBrepSession.boolean``."""

    session: NativeBrepSession | None
    boolean_status: int
    broad_phase_pairs: int
    intersected_pairs: int
    touched_faces_a: int
    touched_faces_b: int
    face_lineage_count: int


@dataclass(frozen=True, slots=True)
class NativeCurveSurfaceIsolation:
    """Certified Krawczyk roots from ``phx_mc_cad_isolate_curve_surface``."""

    roots: np.ndarray
    unresolved_count: int
    resolved: bool


@dataclass(frozen=True, slots=True)
class NativeSsiBranchMarch:
    """Certified SSI chart sequence from ``phx_mc_cad_march_ssi_branch``."""

    charts: np.ndarray
    closed: bool
    complete: bool
    resolved: bool


def _pair_f64(values: Sequence[float] | np.ndarray, name: str, /) -> ctypes.Array[_F64]:
    arr = _real_array(values, name)
    if arr.shape != (2,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a finite 2-element sequence.")
    return (_F64 * 2)(float(arr[0]), float(arr[1]))


def _quad_f64(values: Sequence[float] | np.ndarray, name: str, /) -> ctypes.Array[_F64]:
    arr = _real_array(values, name)
    if arr.shape != (4,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a finite 4-element sequence.")
    return (_F64 * 4)(float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def cad_isolate_curve_surface(
    model: CadModel,
    curve_node: int,
    t_lo: float,
    t_hi: float,
    surf_node: int,
    uv_lo: Sequence[float] | np.ndarray,
    uv_hi: Sequence[float] | np.ndarray,
    /,
    *,
    coeff_lo: object | None = None,
    coeff_hi: object | None = None,
    max_depth: int = 0,
    max_boxes: int = 0,
    min_width: float = 0.0,
    parallelism: int | None = None,
) -> NativeCurveSurfaceIsolation:
    """Isolate certified Krawczyk curve-surface intersection roots in C++."""
    from .._exact_kernels import exact_kernel_parallelism

    c_node = _int32_argument(curve_node, "curve_node")
    s_node = _int32_argument(surf_node, "surf_node")
    lo_t = finite_real_scalar(t_lo, "t_lo")
    hi_t = finite_real_scalar(t_hi, "t_hi")
    uv_lo_c = _pair_f64(uv_lo, "uv_lo")
    uv_hi_c = _pair_f64(uv_hi, "uv_hi")
    depth = _nonnegative_int32_argument(max_depth, "max_depth")
    boxes = _nonnegative_int32_argument(max_boxes, "max_boxes")
    width = finite_real_scalar(min_width, "min_width")
    if width < 0.0:
        raise ValueError("min_width must be non-negative.")
    workers = _nonnegative_int32_argument(
        exact_kernel_parallelism() if parallelism is None else parallelism,
        "parallelism",
    )
    structure, _keep = _cad_model_structure(model)
    clo, chi, ccount = _validate_coeff_bounds(model, coeff_lo, coeff_hi)
    library = _load_library()
    fn = library["phx_mc_cad_isolate_curve_surface"]

    capacity = 64
    roots = np.empty((capacity,), dtype=_KRAWCZYK_ROOT_DTYPE)
    root_count = _I64(0)
    unresolved_count = _I64(0)
    status = fn(
        ctypes.addressof(structure),
        c_node,
        lo_t,
        hi_t,
        s_node,
        ctypes.addressof(uv_lo_c),
        ctypes.addressof(uv_hi_c),
        _data_pointer(clo),
        _data_pointer(chi),
        ccount,
        depth,
        boxes,
        width,
        workers,
        capacity,
        roots.ctypes.data,
        ctypes.byref(root_count),
        ctypes.byref(unresolved_count),
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED and root_count.value > capacity:
        capacity = int(root_count.value)
        roots = np.empty((capacity,), dtype=_KRAWCZYK_ROOT_DTYPE)
        status = fn(
            ctypes.addressof(structure),
            c_node,
            lo_t,
            hi_t,
            s_node,
            ctypes.addressof(uv_lo_c),
            ctypes.addressof(uv_hi_c),
            _data_pointer(clo),
            _data_pointer(chi),
            ccount,
            depth,
            boxes,
            width,
            workers,
            capacity,
            roots.ctypes.data,
            ctypes.byref(root_count),
            ctypes.byref(unresolved_count),
        )
    del _keep
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "cad_isolate_curve_surface")
    return NativeCurveSurfaceIsolation(
        roots=roots[: int(root_count.value)].copy(),
        unresolved_count=int(unresolved_count.value),
        resolved=status == MeshcoreStatus.OK,
    )


def cad_march_ssi_branch(
    model: CadModel,
    surf1: int,
    b1_lo: Sequence[float] | np.ndarray,
    b1_hi: Sequence[float] | np.ndarray,
    surf2: int,
    b2_lo: Sequence[float] | np.ndarray,
    b2_hi: Sequence[float] | np.ndarray,
    q_start: Sequence[float] | np.ndarray,
    /,
    *,
    coeff_lo: object | None = None,
    coeff_hi: object | None = None,
    tangent_sign: int = 1,
    step_size: float = 0.05,
    max_steps: int = 4096,
) -> NativeSsiBranchMarch:
    """March one certified surface-surface intersection branch from ``q_start``."""
    s1 = _int32_argument(surf1, "surf1")
    s2 = _int32_argument(surf2, "surf2")
    b1_lo_c = _pair_f64(b1_lo, "b1_lo")
    b1_hi_c = _pair_f64(b1_hi, "b1_hi")
    b2_lo_c = _pair_f64(b2_lo, "b2_lo")
    b2_hi_c = _pair_f64(b2_hi, "b2_hi")
    q_start_c = _quad_f64(q_start, "q_start")
    tsign = _int32_argument(tangent_sign, "tangent_sign")
    if tsign not in (-1, 1):
        raise ValueError("tangent_sign must be -1 or 1.")
    step = finite_real_scalar(step_size, "step_size")
    if step < 0.0:
        raise ValueError("step_size must be non-negative.")
    steps = _nonnegative_int32_argument(max_steps, "max_steps")

    structure, _keep = _cad_model_structure(model)
    clo, chi, ccount = _validate_coeff_bounds(model, coeff_lo, coeff_hi)
    library = _load_library()
    fn = library["phx_mc_cad_march_ssi_branch"]

    capacity = max(steps, 256) if steps > 0 else 256
    charts = np.empty((capacity,), dtype=_SSI_CHART_DTYPE)
    chart_count = _I64(0)
    closed = _I32(0)
    complete = _I32(0)
    status = fn(
        ctypes.addressof(structure),
        s1,
        ctypes.addressof(b1_lo_c),
        ctypes.addressof(b1_hi_c),
        s2,
        ctypes.addressof(b2_lo_c),
        ctypes.addressof(b2_hi_c),
        _data_pointer(clo),
        _data_pointer(chi),
        ccount,
        ctypes.addressof(q_start_c),
        tsign,
        step,
        steps,
        capacity,
        charts.ctypes.data,
        ctypes.byref(chart_count),
        ctypes.byref(closed),
        ctypes.byref(complete),
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED and chart_count.value > capacity:
        capacity = int(chart_count.value)
        charts = np.empty((capacity,), dtype=_SSI_CHART_DTYPE)
        status = fn(
            ctypes.addressof(structure),
            s1,
            ctypes.addressof(b1_lo_c),
            ctypes.addressof(b1_hi_c),
            s2,
            ctypes.addressof(b2_lo_c),
            ctypes.addressof(b2_hi_c),
            _data_pointer(clo),
            _data_pointer(chi),
            ccount,
            ctypes.addressof(q_start_c),
            tsign,
            step,
            steps,
            capacity,
            charts.ctypes.data,
            ctypes.byref(chart_count),
            ctypes.byref(closed),
            ctypes.byref(complete),
        )
    del _keep
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "cad_march_ssi_branch")
    return NativeSsiBranchMarch(
        charts=charts[: int(chart_count.value)].copy(),
        closed=bool(closed.value),
        complete=bool(complete.value),
        resolved=status == MeshcoreStatus.OK,
    )


class _CadSsiRequest(ctypes.Structure):
    _fields_ = [
        ("model", _P),
        ("surf1", _I32),
        ("surf2", _I32),
        ("b1_lo", _F64 * 2),
        ("b1_hi", _F64 * 2),
        ("p1", _F64 * 2),
        ("b2_lo", _F64 * 2),
        ("b2_hi", _F64 * 2),
        ("p2", _F64 * 2),
        ("coeff_lo", _P),
        ("coeff_hi", _P),
        ("coeff_count", _I64),
        ("step_size", _F64),
        ("max_steps", _I32),
        ("max_depth", _I32),
        ("max_boxes", _I32),
        ("fit_splines", _I32),
        ("fit_position_tolerance", _F64),
        ("fit_angular_tolerance", _F64),
        ("parallelism", _I32),
    ]


class _CadSsiSummary(ctypes.Structure):
    _fields_ = [
        ("status", _I32),
        ("overlap_coincident", _I32),
        ("overlap_normal_sign", ctypes.c_int8),
        ("reserved", ctypes.c_int8 * 7),
        ("overlap_max_residual_upper", _F64),
        ("branch_count", _I64),
        ("total_chart_count", _I64),
        ("total_knot_count", _I64),
        ("total_ctrl_count", _I64),
        ("singularity_count", _I64),
        ("unresolved_count", _I64),
    ]


_SSI_CHART_DTYPE = np.dtype(
    [
        ("axis", np.int32),
        ("reserved", np.int32),
        ("start", np.float64, (4,)),
        ("end", np.float64, (4,)),
        ("lower", np.float64, (4,)),
        ("upper", np.float64, (4,)),
        ("preconditioner", np.float64, (9,)),
        ("contraction", np.float64),
    ],
    align=True,
)


_SSI_BRANCH_DTYPE = np.dtype(
    [
        ("chart_offset", np.int64),
        ("chart_count", np.int64),
        ("closed", np.int32),
        ("complete", np.int32),
        ("start_singularity", np.int32),
        ("end_singularity", np.int32),
        ("has_fitted", np.int32),
        ("fitted_degree", np.int32),
        ("fitted_certified", np.int32),
        ("reserved", np.int32),
        ("knot_offset", np.int64),
        ("knot_count", np.int64),
        ("ctrl_offset", np.int64),
        ("ctrl_count", np.int64),
        ("certified_position_bound", np.float64),
        ("certified_angular_bound", np.float64),
    ],
    align=True,
)


_SSI_SINGULARITY_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("certified", np.int32),
        ("q", np.float64, (4,)),
        ("point", np.float64, (3,)),
        ("normal", np.float64, (3,)),
        ("branch_tangents", np.float64, (8,)),
    ],
    align=True,
)


_SSI_UNRESOLVED_DTYPE = np.dtype(
    [
        ("lo", np.float64, (4,)),
        ("hi", np.float64, (4,)),
        ("depth", np.int32),
        ("loop_free", np.int32),
    ],
    align=True,
)


@dataclass(frozen=True, slots=True)
class NativeSsiResult:
    status: int
    overlap_coincident: bool
    overlap_normal_sign: int
    overlap_max_residual_upper: float
    branches: np.ndarray
    charts: np.ndarray
    knots: np.ndarray
    ctrl_3d: np.ndarray
    ctrl_uv1: np.ndarray
    ctrl_uv2: np.ndarray
    singularities: np.ndarray
    unresolved: np.ndarray


def cad_intersect_surfaces(
    model: CadModel,
    surf1: int,
    b1_lo: tuple[float, float],
    b1_hi: tuple[float, float],
    p1: tuple[float, float],
    surf2: int,
    b2_lo: tuple[float, float],
    b2_hi: tuple[float, float],
    p2: tuple[float, float],
    /,
    *,
    coeff_lo: np.ndarray | None = None,
    coeff_hi: np.ndarray | None = None,
    step_size: float = 0.05,
    max_steps: int = 4096,
    max_depth: int = 14,
    max_boxes: int = 4096,
    fit_splines: bool = False,
    fit_position_tolerance: float = 1e-6,
    fit_angular_tolerance: float = 1e-4,
    parallelism: int | None = None,
) -> NativeSsiResult:
    """Invoke the native C++20 certified surface-surface intersection engine."""
    from .._exact_kernels import exact_kernel_parallelism

    workers = _nonnegative_int32_argument(
        exact_kernel_parallelism() if parallelism is None else parallelism,
        "parallelism",
    )
    structure, _keep = _cad_model_structure(model)
    clo, chi, ccount = _validate_coeff_bounds(model, coeff_lo, coeff_hi)
    req = _CadSsiRequest(
        model=ctypes.addressof(structure),
        surf1=_int32_argument(surf1, "surf1"),
        surf2=_int32_argument(surf2, "surf2"),
        b1_lo=(_F64 * 2)(float(b1_lo[0]), float(b1_lo[1])),
        b1_hi=(_F64 * 2)(float(b1_hi[0]), float(b1_hi[1])),
        p1=(_F64 * 2)(float(p1[0]), float(p1[1])),
        b2_lo=(_F64 * 2)(float(b2_lo[0]), float(b2_lo[1])),
        b2_hi=(_F64 * 2)(float(b2_hi[0]), float(b2_hi[1])),
        p2=(_F64 * 2)(float(p2[0]), float(p2[1])),
        coeff_lo=_data_pointer(clo),
        coeff_hi=_data_pointer(chi),
        coeff_count=ccount,
        step_size=float(step_size),
        max_steps=_nonnegative_int32_argument(max_steps, "max_steps"),
        max_depth=_nonnegative_int32_argument(max_depth, "max_depth"),
        max_boxes=_nonnegative_int32_argument(max_boxes, "max_boxes"),
        fit_splines=1 if fit_splines else 0,
        fit_position_tolerance=float(fit_position_tolerance),
        fit_angular_tolerance=float(fit_angular_tolerance),
        parallelism=workers,
    )
    library = _load_library()
    handle = _P()
    summary = _CadSsiSummary()
    status = library["phx_mc_cad_intersect_surfaces"](
        ctypes.byref(req), ctypes.byref(handle), ctypes.byref(summary)
    )
    try:
        if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
            _raise_for_call(status, "cad_intersect_surfaces")
        nb = int(summary.branch_count)
        nc = int(summary.total_chart_count)
        nk = int(summary.total_knot_count)
        np_ = int(summary.total_ctrl_count)
        ns = int(summary.singularity_count)
        nu = int(summary.unresolved_count)
        branches = np.empty((nb,), dtype=_SSI_BRANCH_DTYPE)
        charts = np.empty((nc,), dtype=_SSI_CHART_DTYPE)
        knots = np.empty((nk,), dtype=np.float64)
        ctrl_3d = np.empty((np_, 3), dtype=np.float64)
        ctrl_uv1 = np.empty((np_, 2), dtype=np.float64)
        ctrl_uv2 = np.empty((np_, 2), dtype=np.float64)
        singularities = np.empty((ns,), dtype=_SSI_SINGULARITY_DTYPE)
        unresolved = np.empty((nu,), dtype=_SSI_UNRESOLVED_DTYPE)
        if handle.value:
            _raise_for_call(
                library["phx_mc_cad_ssi_export"](
                    handle,
                    nb,
                    branches.ctypes.data if nb else 0,
                    nc,
                    charts.ctypes.data if nc else 0,
                    nk,
                    knots.ctypes.data if nk else 0,
                    np_,
                    ctrl_3d.ctypes.data if np_ else 0,
                    ctrl_uv1.ctypes.data if np_ else 0,
                    ctrl_uv2.ctypes.data if np_ else 0,
                    ns,
                    singularities.ctypes.data if ns else 0,
                    nu,
                    unresolved.ctypes.data if nu else 0,
                ),
                "cad_ssi_export",
            )
        return NativeSsiResult(
            status=int(summary.status),
            overlap_coincident=bool(summary.overlap_coincident),
            overlap_normal_sign=int(summary.overlap_normal_sign),
            overlap_max_residual_upper=float(summary.overlap_max_residual_upper),
            branches=branches,
            charts=charts,
            knots=knots,
            ctrl_3d=ctrl_3d,
            ctrl_uv1=ctrl_uv1,
            ctrl_uv2=ctrl_uv2,
            singularities=singularities,
            unresolved=unresolved,
        )
    finally:
        if handle.value:
            library["phx_mc_cad_ssi_free"](handle)


class _CadBlendRequest(ctypes.Structure):
    _fields_ = [
        ("model", _P),
        ("surf1", _I32),
        ("surf2", _I32),
        ("edge_node", _I32),
        ("edge_t0", _F64),
        ("edge_t1", _F64),
        ("domain1_lo", _F64 * 2),
        ("domain1_hi", _F64 * 2),
        ("domain2_lo", _F64 * 2),
        ("domain2_hi", _F64 * 2),
        ("has_seed_start", _I32),
        ("has_seed_end", _I32),
        ("seed_uv1_start", _F64 * 2),
        ("seed_uv2_start", _F64 * 2),
        ("seed_uv1_end", _F64 * 2),
        ("seed_uv2_end", _F64 * 2),
        ("profile_kind", _I32),
        ("radius_law_kind", _I32),
        ("r0", _F64),
        ("r1", _F64),
        ("dr0", _F64),
        ("dr1", _F64),
        ("radius_degree", _I32),
        ("radius_knot_count", _I64),
        ("radius_knots", _P),
        ("radius_ctrl_count", _I64),
        ("radius_ctrl_values", _P),
        ("chamfer_d1", _F64),
        ("chamfer_d2", _F64),
        ("chamfer_angle", _F64),
        ("sign1", ctypes.c_int8),
        ("sign2", ctypes.c_int8),
        ("reserved", ctypes.c_int8 * 6),
        ("min_samples", _I32),
        ("max_samples", _I32),
        ("position_tolerance", _F64),
        ("angular_tolerance", _F64),
        ("curvature_safety_factor", _F64),
        ("parallelism", _I32),
        ("coeff_lo", _P),
        ("coeff_hi", _P),
        ("coeff_count", _I64),
    ]


class _CadBlendSummary(ctypes.Structure):
    _fields_ = [
        ("status", _I32),
        ("regularity_certified", _I32),
        ("non_self_intersection_certified", _I32),
        ("u_degree", _I32),
        ("v_degree", _I32),
        ("num_u", _I32),
        ("num_v", _I32),
        ("rail1_degree", _I32),
        ("rail2_degree", _I32),
        ("spine_degree", _I32),
        ("u_knot_count", _I64),
        ("v_knot_count", _I64),
        ("rail1_knot_count", _I64),
        ("rail1_ctrl_count", _I64),
        ("rail2_knot_count", _I64),
        ("rail2_ctrl_count", _I64),
        ("spine_knot_count", _I64),
        ("spine_ctrl_count", _I64),
        ("sample_count", _I64),
        ("reason_length", _I64),
        ("failure_s", _F64),
        ("certified_position_bound", _F64),
        ("certified_g1_angle_bound", _F64),
        ("certified_g2_curvature_bound", _F64),
        ("max_radius_curvature_product", _F64),
        ("minimum_jacobian_lower_bound", _F64),
    ]


_BLEND_SAMPLE_DTYPE = np.dtype(
    [
        ("s", np.float64),
        ("spine", np.float64, (3,)),
        ("p1", np.float64, (3,)),
        ("p2", np.float64, (3,)),
        ("uv1", np.float64, (2,)),
        ("uv2", np.float64, (2,)),
        ("n1", np.float64, (3,)),
        ("n2", np.float64, (3,)),
        ("radius", np.float64),
        ("kappa1_max", np.float64),
        ("kappa2_max", np.float64),
        ("krawczyk_certified", np.int32),
        ("reserved", np.int32),
    ],
    align=True,
)


class _CadBlendExportArrays(ctypes.Structure):
    _fields_ = [
        ("u_knot_capacity", _I64),
        ("u_knots", _P),
        ("v_knot_capacity", _I64),
        ("v_knots", _P),
        ("ctrl_capacity", _I64),
        ("control_points", _P),
        ("weights", _P),
        ("rail1_knot_capacity", _I64),
        ("rail1_knots", _P),
        ("rail1_ctrl_capacity", _I64),
        ("rail1_ctrl_3d", _P),
        ("rail1_ctrl_uv", _P),
        ("rail2_knot_capacity", _I64),
        ("rail2_knots", _P),
        ("rail2_ctrl_capacity", _I64),
        ("rail2_ctrl_3d", _P),
        ("rail2_ctrl_uv", _P),
        ("spine_knot_capacity", _I64),
        ("spine_knots", _P),
        ("spine_ctrl_capacity", _I64),
        ("spine_ctrl_3d", _P),
        ("sample_capacity", _I64),
        ("samples", _P),
        ("reason_capacity", _I64),
        ("reason", _P),
    ]


@dataclass(frozen=True, slots=True)
class NativeBlendResult:
    status: int
    reason: str
    failure_s: float
    regularity_certified: bool
    non_self_intersection_certified: bool
    u_degree: int
    v_degree: int
    num_u: int
    num_v: int
    u_knots: np.ndarray
    v_knots: np.ndarray
    control_points: np.ndarray
    weights: np.ndarray
    rail1_degree: int
    rail1_knots: np.ndarray
    rail1_ctrl_3d: np.ndarray
    rail1_ctrl_uv: np.ndarray
    rail2_degree: int
    rail2_knots: np.ndarray
    rail2_ctrl_3d: np.ndarray
    rail2_ctrl_uv: np.ndarray
    spine_degree: int
    spine_knots: np.ndarray
    spine_ctrl_3d: np.ndarray
    samples: np.ndarray
    certified_position_bound: float
    certified_g1_angle_bound: float
    certified_g2_curvature_bound: float
    max_radius_curvature_product: float
    minimum_jacobian_lower_bound: float


def _export_blend_result(
    library: MeshcoreLibrary, handle: _P, summary: _CadBlendSummary, /
) -> NativeBlendResult:
    """Copy the native surface, rails, spine and certificate while the handle is live."""
    nu = int(summary.num_u)
    nv = int(summary.num_v)
    nctrl = nu * nv
    u_knots = np.empty((int(summary.u_knot_count),), dtype=np.float64)
    v_knots = np.empty((int(summary.v_knot_count),), dtype=np.float64)
    ctrl_pts = np.empty((nu, nv, 3), dtype=np.float64)
    weights = np.empty((nu, nv), dtype=np.float64)
    r1k = np.empty((int(summary.rail1_knot_count),), dtype=np.float64)
    r1c = int(summary.rail1_ctrl_count)
    r1_3d = np.empty((r1c, 3), dtype=np.float64)
    r1_uv = np.empty((r1c, 2), dtype=np.float64)
    r2k = np.empty((int(summary.rail2_knot_count),), dtype=np.float64)
    r2c = int(summary.rail2_ctrl_count)
    r2_3d = np.empty((r2c, 3), dtype=np.float64)
    r2_uv = np.empty((r2c, 2), dtype=np.float64)
    spk = np.empty((int(summary.spine_knot_count),), dtype=np.float64)
    spc = int(summary.spine_ctrl_count)
    sp_3d = np.empty((spc, 3), dtype=np.float64)
    nsamp = int(summary.sample_count)
    samples = np.empty((nsamp,), dtype=_BLEND_SAMPLE_DTYPE)
    rlen = int(summary.reason_length)
    reason_buf = ctypes.create_string_buffer(max(1, rlen))
    arr = _CadBlendExportArrays(
        u_knot_capacity=u_knots.size,
        u_knots=u_knots.ctypes.data if u_knots.size else 0,
        v_knot_capacity=v_knots.size,
        v_knots=v_knots.ctypes.data if v_knots.size else 0,
        ctrl_capacity=nctrl,
        control_points=ctrl_pts.ctypes.data if nctrl else 0,
        weights=weights.ctypes.data if nctrl else 0,
        rail1_knot_capacity=r1k.size,
        rail1_knots=r1k.ctypes.data if r1k.size else 0,
        rail1_ctrl_capacity=r1c,
        rail1_ctrl_3d=r1_3d.ctypes.data if r1c else 0,
        rail1_ctrl_uv=r1_uv.ctypes.data if r1c else 0,
        rail2_knot_capacity=r2k.size,
        rail2_knots=r2k.ctypes.data if r2k.size else 0,
        rail2_ctrl_capacity=r2c,
        rail2_ctrl_3d=r2_3d.ctypes.data if r2c else 0,
        rail2_ctrl_uv=r2_uv.ctypes.data if r2c else 0,
        spine_knot_capacity=spk.size,
        spine_knots=spk.ctypes.data if spk.size else 0,
        spine_ctrl_capacity=spc,
        spine_ctrl_3d=sp_3d.ctypes.data if spc else 0,
        sample_capacity=nsamp,
        samples=samples.ctypes.data if nsamp else 0,
        reason_capacity=rlen,
        reason=ctypes.addressof(reason_buf) if rlen else 0,
    )
    _raise_for_call(
        library["phx_mc_cad_blend_export"](handle, ctypes.byref(arr)),
        "cad_blend_export",
    )
    return NativeBlendResult(
        status=int(summary.status),
        reason=reason_buf.raw[:rlen].decode("utf-8", errors="replace"),
        failure_s=float(summary.failure_s),
        regularity_certified=bool(summary.regularity_certified),
        non_self_intersection_certified=bool(summary.non_self_intersection_certified),
        u_degree=int(summary.u_degree),
        v_degree=int(summary.v_degree),
        num_u=nu,
        num_v=nv,
        u_knots=u_knots,
        v_knots=v_knots,
        control_points=ctrl_pts,
        weights=weights,
        rail1_degree=int(summary.rail1_degree),
        rail1_knots=r1k,
        rail1_ctrl_3d=r1_3d,
        rail1_ctrl_uv=r1_uv,
        rail2_degree=int(summary.rail2_degree),
        rail2_knots=r2k,
        rail2_ctrl_3d=r2_3d,
        rail2_ctrl_uv=r2_uv,
        spine_degree=int(summary.spine_degree),
        spine_knots=spk,
        spine_ctrl_3d=sp_3d,
        samples=samples,
        certified_position_bound=float(summary.certified_position_bound),
        certified_g1_angle_bound=float(summary.certified_g1_angle_bound),
        certified_g2_curvature_bound=float(summary.certified_g2_curvature_bound),
        max_radius_curvature_product=float(summary.max_radius_curvature_product),
        minimum_jacobian_lower_bound=float(summary.minimum_jacobian_lower_bound),
    )


def cad_trace_blend_ribbon(
    model: CadModel,
    surf1: int,
    surf2: int,
    /,
    *,
    edge_node: int = -1,
    edge_t0: float = 0.0,
    edge_t1: float = 1.0,
    domain1_lo: tuple[float, float] = (-1e6, -1e6),
    domain1_hi: tuple[float, float] = (1e6, 1e6),
    domain2_lo: tuple[float, float] = (-1e6, -1e6),
    domain2_hi: tuple[float, float] = (1e6, 1e6),
    seed_uv1_start: tuple[float, float] | None = None,
    seed_uv2_start: tuple[float, float] | None = None,
    seed_uv1_end: tuple[float, float] | None = None,
    seed_uv2_end: tuple[float, float] | None = None,
    profile_kind: int = 0,
    radius_law_kind: int = 0,
    r0: float = 0.0,
    r1: float = 0.0,
    dr0: float = 0.0,
    dr1: float = 0.0,
    radius_degree: int = 3,
    radius_knots: np.ndarray | None = None,
    radius_ctrl_values: np.ndarray | None = None,
    chamfer_d1: float = 0.0,
    chamfer_d2: float = 0.0,
    chamfer_angle: float = 0.0,
    sign1: int = 1,
    sign2: int = 1,
    min_samples: int = 17,
    max_samples: int = 129,
    position_tolerance: float = 1e-6,
    angular_tolerance: float = 1e-4,
    curvature_safety_factor: float = 0.99,
    coeff_lo: np.ndarray | None = None,
    coeff_hi: np.ndarray | None = None,
    parallelism: int | None = None,
) -> NativeBlendResult:
    """Trace and continuously certify a rolling-ball/variable-radius/chamfer blend ribbon."""
    from .._exact_kernels import exact_kernel_parallelism

    workers = _nonnegative_int32_argument(
        exact_kernel_parallelism() if parallelism is None else parallelism,
        "parallelism",
    )
    if isinstance(sign1, bool) or not isinstance(sign1, (int, np.integer)):
        raise TypeError("sign1 must be an integer (+1 or -1).")
    if isinstance(sign2, bool) or not isinstance(sign2, (int, np.integer)):
        raise TypeError("sign2 must be an integer (+1 or -1).")
    s1 = int(sign1)
    s2 = int(sign2)
    if s1 not in (-1, 1) or s2 not in (-1, 1):
        raise ValueError("sign1 and sign2 must each be +1 or -1.")
    if (seed_uv1_start is None) != (seed_uv2_start is None):
        raise ValueError(
            "seed_uv1_start and seed_uv2_start must both be provided or both be None."
        )
    if (seed_uv1_end is None) != (seed_uv2_end is None):
        raise ValueError(
            "seed_uv1_end and seed_uv2_end must both be provided or both be None."
        )
    structure, _keep = _cad_model_structure(model)
    rk: np.ndarray | None = None
    if radius_knots is not None:
        rk = _real_array(radius_knots, "radius_knots")
        if rk.ndim != 1:
            raise ValueError("radius_knots must be one-dimensional.")
    rc: np.ndarray | None = None
    if radius_ctrl_values is not None:
        rc = _real_array(radius_ctrl_values, "radius_ctrl_values")
        if rc.ndim != 1:
            raise ValueError("radius_ctrl_values must be one-dimensional.")
    clo, chi, ccount = _validate_coeff_bounds(model, coeff_lo, coeff_hi)

    has_start = seed_uv1_start is not None and seed_uv2_start is not None
    has_end = seed_uv1_end is not None and seed_uv2_end is not None
    req = _CadBlendRequest(
        model=ctypes.addressof(structure),
        surf1=_int32_argument(surf1, "surf1"),
        surf2=_int32_argument(surf2, "surf2"),
        edge_node=_int32_argument(edge_node, "edge_node"),
        edge_t0=float(edge_t0),
        edge_t1=float(edge_t1),
        domain1_lo=(_F64 * 2)(float(domain1_lo[0]), float(domain1_lo[1])),
        domain1_hi=(_F64 * 2)(float(domain1_hi[0]), float(domain1_hi[1])),
        domain2_lo=(_F64 * 2)(float(domain2_lo[0]), float(domain2_lo[1])),
        domain2_hi=(_F64 * 2)(float(domain2_hi[0]), float(domain2_hi[1])),
        has_seed_start=1 if has_start else 0,
        has_seed_end=1 if has_end else 0,
        seed_uv1_start=(_F64 * 2)(float(seed_uv1_start[0]), float(seed_uv1_start[1]))
        if has_start and seed_uv1_start is not None
        else (_F64 * 2)(0.0, 0.0),
        seed_uv2_start=(_F64 * 2)(float(seed_uv2_start[0]), float(seed_uv2_start[1]))
        if has_start and seed_uv2_start is not None
        else (_F64 * 2)(0.0, 0.0),
        seed_uv1_end=(_F64 * 2)(float(seed_uv1_end[0]), float(seed_uv1_end[1]))
        if has_end and seed_uv1_end is not None
        else (_F64 * 2)(0.0, 0.0),
        seed_uv2_end=(_F64 * 2)(float(seed_uv2_end[0]), float(seed_uv2_end[1]))
        if has_end and seed_uv2_end is not None
        else (_F64 * 2)(0.0, 0.0),
        profile_kind=_int32_argument(profile_kind, "profile_kind"),
        radius_law_kind=_int32_argument(radius_law_kind, "radius_law_kind"),
        r0=float(r0),
        r1=float(r1),
        dr0=float(dr0),
        dr1=float(dr1),
        radius_degree=_nonnegative_int32_argument(radius_degree, "radius_degree"),
        radius_knot_count=0 if rk is None else rk.size,
        radius_knots=_data_pointer(rk),
        radius_ctrl_count=0 if rc is None else rc.size,
        radius_ctrl_values=_data_pointer(rc),
        chamfer_d1=float(chamfer_d1),
        chamfer_d2=float(chamfer_d2),
        chamfer_angle=float(chamfer_angle),
        sign1=s1,
        sign2=s2,
        min_samples=_nonnegative_int32_argument(min_samples, "min_samples"),
        max_samples=_nonnegative_int32_argument(max_samples, "max_samples"),
        position_tolerance=float(position_tolerance),
        angular_tolerance=float(angular_tolerance),
        curvature_safety_factor=float(curvature_safety_factor),
        parallelism=workers,
        coeff_lo=_data_pointer(clo),
        coeff_hi=_data_pointer(chi),
        coeff_count=ccount,
    )
    library = _load_library()
    handle = _P()
    summary = _CadBlendSummary()
    _raise_for_call(
        library["phx_mc_cad_trace_blend_ribbon"](
            ctypes.byref(req), ctypes.byref(handle), ctypes.byref(summary)
        ),
        "cad_trace_blend_ribbon",
    )
    try:
        return _export_blend_result(library, handle, summary)
    finally:
        if handle.value:
            library["phx_mc_cad_blend_free"](handle)


class _CadPcurveRequest(ctypes.Structure):
    _fields_ = [
        ("model", _P),
        ("curve_node", _I32),
        ("surface_node", _I32),
        ("t0", _F64),
        ("t1", _F64),
        ("uv_lo", _F64 * 2),
        ("uv_hi", _F64 * 2),
        ("periods", _F64 * 2),
        ("coeff_lo", _P),
        ("coeff_hi", _P),
        ("coeff_count", _I64),
        ("max_healing_tolerance", _F64),
        ("min_samples", _I32),
        ("max_samples", _I32),
        ("degree", _I32),
        ("cert_max_depth", _I32),
        ("parallelism", _I32),
    ]


class _CadPcurveSummary(ctypes.Structure):
    _fields_ = [
        ("status", _I32),
        ("degree", _I32),
        ("knot_count", _I64),
        ("ctrl_count", _I64),
        ("certified_max_gap", _F64),
        ("crosses_seam", _I32),
        ("touches_pole", _I32),
    ]


@dataclass(frozen=True, slots=True)
class NativePcurveResult:
    status: int
    degree: int
    knots: np.ndarray
    ctrl_uv: np.ndarray
    certified_max_gap: float
    crosses_seam: bool
    touches_pole: bool


def cad_recover_pcurve(
    model: CadModel,
    curve_node: int,
    t0: float,
    t1: float,
    surface_node: int,
    uv_lo: tuple[float, float],
    uv_hi: tuple[float, float],
    periods: tuple[float, float],
    /,
    *,
    max_healing_tolerance: float = 1e-6,
    min_samples: int = 17,
    max_samples: int = 257,
    degree: int = 3,
    cert_max_depth: int = 10,
    coeff_lo: np.ndarray | None = None,
    coeff_hi: np.ndarray | None = None,
    parallelism: int | None = None,
) -> NativePcurveResult:
    """Recover an interval-certified 2D B-spline p-curve lifting C_3d onto S(u,v)."""
    from .._exact_kernels import exact_kernel_parallelism

    workers = _nonnegative_int32_argument(
        exact_kernel_parallelism() if parallelism is None else parallelism,
        "parallelism",
    )
    structure, _keep = _cad_model_structure(model)
    clo, chi, ccount = _validate_coeff_bounds(model, coeff_lo, coeff_hi)
    req = _CadPcurveRequest(
        model=ctypes.addressof(structure),
        curve_node=_int32_argument(curve_node, "curve_node"),
        surface_node=_int32_argument(surface_node, "surface_node"),
        t0=float(t0),
        t1=float(t1),
        uv_lo=(_F64 * 2)(float(uv_lo[0]), float(uv_lo[1])),
        uv_hi=(_F64 * 2)(float(uv_hi[0]), float(uv_hi[1])),
        periods=(_F64 * 2)(float(periods[0]), float(periods[1])),
        coeff_lo=_data_pointer(clo),
        coeff_hi=_data_pointer(chi),
        coeff_count=ccount,
        max_healing_tolerance=float(max_healing_tolerance),
        min_samples=_nonnegative_int32_argument(min_samples, "min_samples"),
        max_samples=_nonnegative_int32_argument(max_samples, "max_samples"),
        degree=_nonnegative_int32_argument(degree, "degree"),
        cert_max_depth=_nonnegative_int32_argument(cert_max_depth, "cert_max_depth"),
        parallelism=workers,
    )
    library = _load_library()
    handle = _P()
    summary = _CadPcurveSummary()
    _raise_for_call(
        library["phx_mc_cad_recover_pcurve"](
            ctypes.byref(req), ctypes.byref(handle), ctypes.byref(summary)
        ),
        "cad_recover_pcurve",
    )
    try:
        nk = int(summary.knot_count)
        np_ = int(summary.ctrl_count)
        knots = np.empty((nk,), dtype=np.float64)
        ctrl_uv = np.empty((np_, 2), dtype=np.float64)
        if handle.value:
            _raise_for_call(
                library["phx_mc_cad_pcurve_export"](
                    handle,
                    nk,
                    knots.ctypes.data if nk else 0,
                    np_,
                    ctrl_uv.ctypes.data if np_ else 0,
                ),
                "cad_pcurve_export",
            )
        return NativePcurveResult(
            status=int(summary.status),
            degree=int(summary.degree),
            knots=knots,
            ctrl_uv=ctrl_uv,
            certified_max_gap=float(summary.certified_max_gap),
            crosses_seam=bool(summary.crosses_seam),
            touches_pole=bool(summary.touches_pole),
        )
    finally:
        if handle.value:
            library["phx_mc_cad_pcurve_free"](handle)


class _BrepHealRequest(ctypes.Structure):
    _fields_ = [
        ("max_healing_tolerance", _F64),
        ("min_edge_length", _F64),
        ("stitch_gaps", _I32),
        ("collapse_micro_edges", _I32),
        ("remove_sliver_faces", _I32),
        ("normalize_periodic_seams", _I32),
        ("orient_shells", _I32),
        ("parallelism", _I32),
    ]


class _BrepHealSummary(ctypes.Structure):
    _fields_ = [
        ("succeeded", _I32),
        ("reserved", _I32),
        ("max_vertex_displacement", _F64),
        ("max_edge_displacement", _F64),
        ("vertices_merged", _I64),
        ("edges_stitched", _I64),
        ("micro_edges_collapsed", _I64),
        ("sliver_faces_removed", _I64),
        ("seams_normalized", _I64),
        ("shells_flipped", _I64),
        ("vertex_displacement_count", _I64),
        ("unhealed_open_edge_count", _I64),
        ("reason_length", _I64),
    ]


class _BrepSessionExportArrays(ctypes.Structure):
    _fields_ = [
        ("vertex_capacity", _I64),
        ("vertex_points", _P),
        ("edge_capacity", _I64),
        ("edge_vertices", _P),
        ("edge_curve_nodes", _P),
        ("edge_ranges", _P),
        ("edge_degenerate", _P),
        ("coedge_capacity", _I64),
        ("coedge_edges", _P),
        ("coedge_senses", _P),
        ("coedge_uv_offsets", _P),
        ("uv_point_capacity", _I64),
        ("coedge_uv_points", _P),
        ("loop_capacity", _I64),
        ("loop_faces", _P),
        ("loop_coedge_offsets", _P),
        ("loop_is_outer", _P),
        ("face_capacity", _I64),
        ("face_surface_nodes", _P),
        ("face_orientations", _P),
        ("face_loop_offsets", _P),
        ("shell_capacity", _I64),
        ("shell_face_offsets", _P),
        ("shell_is_closed", _P),
        ("shell_volume_signs", _P),
        ("shell_face_capacity", _I64),
        ("shell_faces", _P),
        ("shell_face_orientations", _P),
        ("solid_capacity", _I64),
        ("solid_shell_offsets", _P),
        ("solid_shell_capacity", _I64),
        ("solid_shells", _P),
    ]


@dataclass(frozen=True, slots=True)
class NativeBrepTopology:
    vertex_points: np.ndarray
    edge_vertices: np.ndarray
    edge_curve_nodes: np.ndarray
    edge_ranges: np.ndarray
    edge_degenerate: np.ndarray
    coedge_edges: np.ndarray
    coedge_senses: np.ndarray
    coedge_uv_offsets: np.ndarray
    coedge_uv_points: np.ndarray
    loop_faces: np.ndarray
    loop_coedge_offsets: np.ndarray
    loop_is_outer: np.ndarray
    face_surface_nodes: np.ndarray
    face_orientations: np.ndarray
    face_loop_offsets: np.ndarray
    shell_face_offsets: np.ndarray
    shell_is_closed: np.ndarray
    shell_volume_signs: np.ndarray
    shell_faces: np.ndarray
    shell_face_orientations: np.ndarray
    solid_shell_offsets: np.ndarray
    solid_shells: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeBrepHealResult:
    succeeded: bool
    reason: str
    session: NativeBrepSession | None
    max_vertex_displacement: float
    max_edge_displacement: float
    vertices_merged: int
    edges_stitched: int
    micro_edges_collapsed: int
    sliver_faces_removed: int
    seams_normalized: int
    shells_flipped: int
    vertex_displacement_ids: np.ndarray
    vertex_displacement_values: np.ndarray
    unhealed_open_edges: np.ndarray


CAD_COEDGE_GAP_CERTIFIED: int = 0
CAD_COEDGE_GAP_EXCEEDED: int = 1
CAD_COEDGE_GAP_UNRESOLVED: int = 2


class _CadCoedgeGapBatchRequest(ctypes.Structure):
    _fields_ = [
        ("model", _P),
        ("coeff_lo", _P),
        ("coeff_hi", _P),
        ("coeff_count", _I64),
        ("count", _I64),
        ("curve3d_nodes", _P),
        ("pcurve_nodes", _P),
        ("surface_nodes", _P),
        ("t_lo", _P),
        ("t_hi", _P),
        ("tolerances", _P),
        ("max_depth", _I32),
        ("parallelism", _I32),
    ]


class _CadBsplineEvalRequest(ctypes.Structure):
    _fields_ = [
        ("parametric_dim", _I32),
        ("ambient_dim", _I32),
        ("u_degree", _I32),
        ("v_degree", _I32),
        ("num_u", _I64),
        ("num_v", _I64),
        ("u_knots", _P),
        ("v_knots", _P),
        ("control_points", _P),
        ("weights", _P),
        ("point_count", _I64),
        ("params", _P),
        ("max_order", _I32),
        ("parallelism", _I32),
    ]


class _CadBsplineInvertRequest(ctypes.Structure):
    _fields_ = [
        ("ambient_dim", _I32),
        ("degree", _I32),
        ("num_ctrl", _I64),
        ("knots", _P),
        ("control_points", _P),
        ("weights", _P),
        ("t_lo", _F64),
        ("t_hi", _F64),
        ("sample_count", _I32),
        ("max_newton_iters", _I32),
        ("target_count", _I64),
        ("targets", _P),
        ("parallelism", _I32),
    ]


class _CadBernsteinJacobianRequest(ctypes.Structure):
    _fields_ = [
        ("u_degree", _I32),
        ("v_degree", _I32),
        ("num_u", _I64),
        ("num_v", _I64),
        ("u_knots", _P),
        ("v_knots", _P),
        ("control_points", _P),
        ("weights", _P),
        ("restrict_domain", _I32),
        ("u_lo", _F64),
        ("u_hi", _F64),
        ("v_lo", _F64),
        ("v_hi", _F64),
        ("max_splits_per_span", _I32),
        ("parallelism", _I32),
    ]


class CadCoedgeGapBatchResult(NamedTuple):
    """Per-coedge gap certification statuses and outward-rounded gap bounds."""

    status_flags: np.ndarray
    gap_lo: np.ndarray
    gap_hi: np.ndarray


class CadBsplineEvalResult(NamedTuple):
    """Batched B-spline/NURBS evaluation positions and requested partial derivatives."""

    positions: np.ndarray
    d1_u: np.ndarray | None
    d1_v: np.ndarray | None
    d2_uu: np.ndarray | None
    d2_uv: np.ndarray | None
    d2_vv: np.ndarray | None


class CadBsplineInvertBatchResult(NamedTuple):
    """Batched B-spline curve closest-point inversion results and certificates."""

    params: np.ndarray
    distances: np.ndarray
    gap_upper: np.ndarray
    certified: np.ndarray


class CadBernsteinJacobianResult(NamedTuple):
    """Whole-domain or restricted surface Jacobian lower bound and 3D AABB."""

    jacobian_lb: float
    aabb_lo: np.ndarray
    aabb_hi: np.ndarray


def _resolve_cad_parallelism(parallelism: int | None, /) -> int:
    if parallelism is None:
        from .._exact_kernels import exact_kernel_parallelism

        return _nonnegative_int32_argument(exact_kernel_parallelism(), "parallelism")
    return _nonnegative_int32_argument(parallelism, "parallelism")


def _parse_surface_domain(domain: object, /) -> tuple[float, float, float, float]:
    """Parse ``(u_lo, u_hi, v_lo, v_hi)`` or ``((u_lo, u_hi), (v_lo, v_hi))``."""
    if isinstance(domain, np.ndarray):
        arr = _real_array(domain, "domain")
        if arr.shape == (4,):
            raw: tuple[object, object, object, object] = (
                arr[0],
                arr[1],
                arr[2],
                arr[3],
            )
        elif arr.shape == (2, 2):
            raw = (arr[0, 0], arr[0, 1], arr[1, 0], arr[1, 1])
        else:
            raise ValueError(
                "domain must be (u_lo, u_hi, v_lo, v_hi) or ((u_lo, u_hi), (v_lo, v_hi))."
            )
    elif isinstance(domain, Sequence) and not isinstance(domain, (str, bytes, bytearray)):
        if len(domain) == 4:
            raw = (domain[0], domain[1], domain[2], domain[3])
        elif (
            len(domain) == 2
            and isinstance(domain[0], Sequence)
            and isinstance(domain[1], Sequence)
            and not isinstance(domain[0], (str, bytes, bytearray))
            and not isinstance(domain[1], (str, bytes, bytearray))
            and len(domain[0]) == 2
            and len(domain[1]) == 2
        ):
            raw = (domain[0][0], domain[0][1], domain[1][0], domain[1][1])
        else:
            raise ValueError(
                "domain must be (u_lo, u_hi, v_lo, v_hi) or ((u_lo, u_hi), (v_lo, v_hi))."
            )
    else:
        raise TypeError(
            "domain must be a 4-tuple (u_lo, u_hi, v_lo, v_hi) or nested ((u_lo, u_hi), (v_lo, v_hi))."
        )
    u_lo = finite_real_scalar(raw[0], "domain.u_lo")
    u_hi = finite_real_scalar(raw[1], "domain.u_hi")
    v_lo = finite_real_scalar(raw[2], "domain.v_lo")
    v_hi = finite_real_scalar(raw[3], "domain.v_hi")
    if not (u_lo < u_hi) or not (v_lo < v_hi):
        raise ValueError("domain bounds must satisfy u_lo < u_hi and v_lo < v_hi.")
    return u_lo, u_hi, v_lo, v_hi


def cad_certify_coedge_gaps_batch(
    model: CadModel,
    curve3d_nodes: object,
    pcurve_nodes: object,
    surface_nodes: object,
    t_lo: object,
    t_hi: object,
    tolerances: object,
    *,
    coeff_lo: object | None = None,
    coeff_hi: object | None = None,
    max_depth: int = 0,
    parallelism: int | None = 0,
) -> CadCoedgeGapBatchResult:
    """Batch whole-domain interval coedge gap certification over a ``CadModel``.

    For each coedge ``i``, certifies ``sup_{t in [t_lo[i], t_hi[i]]} ||C_i(t) - S_i(p_i(t))||``
    using outward-rounded interval jets and Bernstein convex hulls.
    """
    structure, _keep = _cad_model_structure(model)
    clo, chi, ccount = _validate_coeff_bounds(model, coeff_lo, coeff_hi)
    c_nodes = _native_integer_array(curve3d_nodes, "curve3d_nodes", np.dtype(np.int32))
    p_nodes = _native_integer_array(pcurve_nodes, "pcurve_nodes", np.dtype(np.int32))
    s_nodes = _native_integer_array(surface_nodes, "surface_nodes", np.dtype(np.int32))
    t0 = _real_array(t_lo, "t_lo")
    t1 = _real_array(t_hi, "t_hi")
    tols = _real_array(tolerances, "tolerances")
    if c_nodes.ndim != 1:
        raise ValueError("curve3d_nodes must be one-dimensional.")
    count = c_nodes.shape[0]
    for name, arr in (
        ("pcurve_nodes", p_nodes),
        ("surface_nodes", s_nodes),
        ("t_lo", t0),
        ("t_hi", t1),
        ("tolerances", tols),
    ):
        if arr.shape != (count,):
            raise ValueError(f"{name} must have shape ({count},).")
    depth = _nonnegative_int32_argument(max_depth, "max_depth")
    workers = _resolve_cad_parallelism(parallelism)
    status_flags = np.empty((count,), dtype=np.int32)
    gap_lo = np.empty((count,), dtype=np.float64)
    gap_hi = np.empty((count,), dtype=np.float64)
    req = _CadCoedgeGapBatchRequest(
        model=ctypes.addressof(structure),
        coeff_lo=_data_pointer(clo),
        coeff_hi=_data_pointer(chi),
        coeff_count=ccount,
        count=count,
        curve3d_nodes=_data_pointer(c_nodes),
        pcurve_nodes=_data_pointer(p_nodes),
        surface_nodes=_data_pointer(s_nodes),
        t_lo=_data_pointer(t0),
        t_hi=_data_pointer(t1),
        tolerances=_data_pointer(tols),
        max_depth=depth,
        parallelism=workers,
    )
    library = _load_library()
    _raise_for_call(
        library["phx_mc_cad_certify_coedge_gaps_batch"](
            ctypes.byref(req),
            _data_pointer(status_flags),
            _data_pointer(gap_lo),
            _data_pointer(gap_hi),
        ),
        "cad_certify_coedge_gaps_batch",
    )
    return CadCoedgeGapBatchResult(status_flags, gap_lo, gap_hi)


class _BsplineEvalInputs(NamedTuple):
    u_degree: int
    v_degree: int
    num_u: int
    num_v: int
    ambient_dim: int
    u_knots: np.ndarray
    v_knots: np.ndarray | None
    control_points: np.ndarray
    weights: np.ndarray | None
    params: np.ndarray
    point_count: int


def _prepare_bspline_curve_eval(
    u_deg: int,
    v_degree: int | None,
    uk: np.ndarray,
    ctrl: np.ndarray,
    prm: np.ndarray,
    weights: object | None,
    /,
) -> _BsplineEvalInputs:
    v_deg = 0 if v_degree is None else _nonnegative_int32_argument(v_degree, "v_degree")
    if ctrl.ndim != 2 or ctrl.shape[1] < 1:
        raise ValueError(
            "control_points must have shape (num_u, ambient_dim) for a curve."
        )
    num_u, ambient_dim = ctrl.shape[0], ctrl.shape[1]
    if num_u <= u_deg or uk.size != num_u + u_deg + 1:
        raise ValueError(
            "u_knots length must equal num_u + u_degree + 1 with num_u > u_degree."
        )
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = _real_array(weights, "weights")
        if w_arr.shape != (num_u,):
            raise ValueError(f"weights must have shape ({num_u},).")
    if prm.ndim == 2 and prm.shape[1] == 1:
        prm = np.ascontiguousarray(prm[:, 0], dtype=np.float64)
    elif prm.ndim != 1:
        raise ValueError(
            "params must have shape (point_count,) or (point_count, 1) for a curve."
        )
    return _BsplineEvalInputs(
        u_deg, v_deg, num_u, 0, ambient_dim, uk, None, ctrl, w_arr, prm, prm.shape[0]
    )


def _prepare_bspline_surface_eval(
    u_deg: int,
    v_degree: int | None,
    uk: np.ndarray,
    v_knots: object | None,
    ctrl: np.ndarray,
    prm: np.ndarray,
    weights: object | None,
    /,
) -> _BsplineEvalInputs:
    if v_degree is None:
        raise ValueError("v_degree is required when parametric_dim == 2.")
    v_deg = _nonnegative_int32_argument(v_degree, "v_degree")
    if v_knots is None:
        raise ValueError("v_knots is required when parametric_dim == 2.")
    vk = _real_array(v_knots, "v_knots")
    if vk.ndim != 1:
        raise ValueError("v_knots must be one-dimensional.")
    if ctrl.ndim != 3 or ctrl.shape[2] < 1:
        raise ValueError(
            "control_points must have shape (num_u, num_v, ambient_dim) for a surface."
        )
    num_u, num_v, ambient_dim = ctrl.shape[0], ctrl.shape[1], ctrl.shape[2]
    if num_u <= u_deg or uk.size != num_u + u_deg + 1:
        raise ValueError(
            "u_knots length must equal num_u + u_degree + 1 with num_u > u_degree."
        )
    if num_v <= v_deg or vk.size != num_v + v_deg + 1:
        raise ValueError(
            "v_knots length must equal num_v + v_degree + 1 with num_v > v_degree."
        )
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = _real_array(weights, "weights")
        if w_arr.shape != (num_u, num_v):
            raise ValueError(f"weights must have shape ({num_u}, {num_v}).")
    if prm.ndim != 2 or prm.shape[1] != 2:
        raise ValueError("params must have shape (point_count, 2) for a surface.")
    return _BsplineEvalInputs(
        u_deg, v_deg, num_u, num_v, ambient_dim, uk, vk, ctrl, w_arr, prm, prm.shape[0]
    )


def cad_eval_bspline_batch(
    parametric_dim: int,
    u_degree: int,
    v_degree: int | None,
    u_knots: object,
    v_knots: object | None,
    control_points: object,
    params: object,
    *,
    weights: object | None = None,
    max_order: int = 1,
    parallelism: int | None = 0,
) -> CadBsplineEvalResult:
    """Batch evaluation of a polynomial or rational B-spline curve or surface."""
    pdim = _int32_argument(parametric_dim, "parametric_dim")
    if pdim not in (1, 2):
        raise ValueError("parametric_dim must be 1 (curve) or 2 (surface).")
    u_deg = _nonnegative_int32_argument(u_degree, "u_degree")
    order = _int32_argument(max_order, "max_order")
    if order not in (0, 1, 2):
        raise ValueError("max_order must be 0, 1, or 2.")
    workers = _resolve_cad_parallelism(parallelism)
    uk = _real_array(u_knots, "u_knots")
    if uk.ndim != 1:
        raise ValueError("u_knots must be one-dimensional.")
    ctrl = _real_array(control_points, "control_points")
    prm = _real_array(params, "params")
    inputs = (
        _prepare_bspline_curve_eval(u_deg, v_degree, uk, ctrl, prm, weights)
        if pdim == 1
        else _prepare_bspline_surface_eval(
            u_deg, v_degree, uk, v_knots, ctrl, prm, weights
        )
    )
    out_shape = (inputs.point_count, inputs.ambient_dim)
    positions = np.empty(out_shape, dtype=np.float64)
    d1_u = np.empty(out_shape, dtype=np.float64) if order >= 1 else None
    d1_v = np.empty(out_shape, dtype=np.float64) if order >= 1 and pdim == 2 else None
    d2_uu = np.empty(out_shape, dtype=np.float64) if order >= 2 else None
    d2_uv = np.empty(out_shape, dtype=np.float64) if order >= 2 and pdim == 2 else None
    d2_vv = np.empty(out_shape, dtype=np.float64) if order >= 2 and pdim == 2 else None

    req = _CadBsplineEvalRequest(
        parametric_dim=pdim,
        ambient_dim=inputs.ambient_dim,
        u_degree=inputs.u_degree,
        v_degree=inputs.v_degree,
        num_u=inputs.num_u,
        num_v=inputs.num_v,
        u_knots=_data_pointer(inputs.u_knots),
        v_knots=_data_pointer(inputs.v_knots),
        control_points=_data_pointer(inputs.control_points),
        weights=_data_pointer(inputs.weights),
        point_count=inputs.point_count,
        params=_data_pointer(inputs.params),
        max_order=order,
        parallelism=workers,
    )
    library = _load_library()
    _raise_for_call(
        library["phx_mc_cad_eval_bspline_batch"](
            ctypes.byref(req),
            _data_pointer(positions),
            _data_pointer(d1_u),
            _data_pointer(d1_v),
            _data_pointer(d2_uu),
            _data_pointer(d2_uv),
            _data_pointer(d2_vv),
        ),
        "cad_eval_bspline_batch",
    )
    return CadBsplineEvalResult(positions, d1_u, d1_v, d2_uu, d2_uv, d2_vv)


def cad_invert_bspline_curve_batch(
    degree: int,
    knots: object,
    control_points: object,
    t_lo: float,
    t_hi: float,
    targets: object,
    *,
    weights: object | None = None,
    sample_count: int = 0,
    max_newton_iters: int = 0,
    parallelism: int | None = 0,
) -> CadBsplineInvertBatchResult:
    """Batch closest-point parameter inversion for a polynomial or rational B-spline curve."""
    deg = _nonnegative_int32_argument(degree, "degree")
    kn = _real_array(knots, "knots")
    if kn.ndim != 1:
        raise ValueError("knots must be one-dimensional.")
    ctrl = _real_array(control_points, "control_points")
    if ctrl.ndim != 2 or ctrl.shape[1] < 1:
        raise ValueError("control_points must have shape (num_ctrl, ambient_dim).")
    num_ctrl = ctrl.shape[0]
    ambient_dim = ctrl.shape[1]
    if num_ctrl <= deg or kn.size != num_ctrl + deg + 1:
        raise ValueError(
            "knots length must equal num_ctrl + degree + 1 with num_ctrl > degree."
        )
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = _real_array(weights, "weights")
        if w_arr.shape != (num_ctrl,):
            raise ValueError(f"weights must have shape ({num_ctrl},).")
    lo = finite_real_scalar(t_lo, "t_lo")
    hi = finite_real_scalar(t_hi, "t_hi")
    if not (lo <= hi):
        raise ValueError("t_lo must be less than or equal to t_hi.")
    tgt = _real_array(targets, "targets")
    if tgt.ndim != 2 or tgt.shape[1] != ambient_dim:
        raise ValueError(f"targets must have shape (target_count, {ambient_dim}).")
    target_count = tgt.shape[0]
    samples = _nonnegative_int32_argument(sample_count, "sample_count")
    iters = _nonnegative_int32_argument(max_newton_iters, "max_newton_iters")
    workers = _resolve_cad_parallelism(parallelism)

    out_params = np.empty((target_count,), dtype=np.float64)
    out_distances = np.empty((target_count,), dtype=np.float64)
    out_gap_upper = np.empty((target_count,), dtype=np.float64)
    out_certified = np.empty((target_count,), dtype=np.int32)
    req = _CadBsplineInvertRequest(
        ambient_dim=ambient_dim,
        degree=deg,
        num_ctrl=num_ctrl,
        knots=_data_pointer(kn),
        control_points=_data_pointer(ctrl),
        weights=_data_pointer(w_arr),
        t_lo=lo,
        t_hi=hi,
        sample_count=samples,
        max_newton_iters=iters,
        target_count=target_count,
        targets=_data_pointer(tgt),
        parallelism=workers,
    )
    library = _load_library()
    _raise_for_call(
        library["phx_mc_cad_invert_bspline_curve_batch"](
            ctypes.byref(req),
            _data_pointer(out_params),
            _data_pointer(out_distances),
            _data_pointer(out_gap_upper),
            _data_pointer(out_certified),
        ),
        "cad_invert_bspline_curve_batch",
    )
    return CadBsplineInvertBatchResult(
        out_params,
        out_distances,
        out_gap_upper,
        out_certified.astype(np.bool_),
    )


def cad_iv_bernstein_mul_2d(
    a_lo: object,
    a_hi: object,
    b_lo: object,
    b_hi: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 2D Bernstein interval polynomial multiplication."""
    alo = _real_array(a_lo, "a_lo")
    ahi = _real_array(a_hi, "a_hi")
    blo = _real_array(b_lo, "b_lo")
    bhi = _real_array(b_hi, "b_hi")
    if alo.shape != ahi.shape:
        raise ValueError("a_lo and a_hi must have identical shapes.")
    if blo.shape != bhi.shape:
        raise ValueError("b_lo and b_hi must have identical shapes.")
    if alo.ndim not in (2, 3) or blo.ndim not in (2, 3):
        raise ValueError(
            "Bernstein nets must have shape (pu + 1, pv + 1) or (pu + 1, pv + 1, channels)."
        )
    nu1, nv1 = alo.shape[0], alo.shape[1]
    a_ch = 1 if alo.ndim == 2 else alo.shape[2]
    nu2, nv2 = blo.shape[0], blo.shape[1]
    b_ch = 1 if blo.ndim == 2 else blo.shape[2]
    if nu1 < 1 or nv1 < 1 or a_ch < 1 or nu2 < 1 or nv2 < 1 or b_ch < 1:
        raise ValueError("Bernstein net extents and channel counts must be positive.")
    if a_ch != b_ch and a_ch != 1 and b_ch != 1:
        raise ValueError(
            f"Incompatible Bernstein channel counts {a_ch} and {b_ch}; "
            "channels must match or one operand must have 1 channel."
        )
    pu1, pv1 = nu1 - 1, nv1 - 1
    pu2, pv2 = nu2 - 1, nv2 - 1
    out_ch = max(a_ch, b_ch)
    out_shape: tuple[int, ...] = (
        (pu1 + pu2 + 1, pv1 + pv2 + 1)
        if alo.ndim == 2 and blo.ndim == 2
        else (pu1 + pu2 + 1, pv1 + pv2 + 1, out_ch)
    )
    out_lo = np.empty(out_shape, dtype=np.float64)
    out_hi = np.empty(out_shape, dtype=np.float64)
    library = _load_library()
    _raise_for_call(
        library["phx_mc_cad_iv_bernstein_mul_2d"](
            pu1,
            pv1,
            a_ch,
            alo.ctypes.data,
            ahi.ctypes.data,
            pu2,
            pv2,
            b_ch,
            blo.ctypes.data,
            bhi.ctypes.data,
            out_lo.ctypes.data,
            out_hi.ctypes.data,
        ),
        "cad_iv_bernstein_mul_2d",
    )
    return out_lo, out_hi


def cad_certify_bernstein_jacobian_lb(
    u_degree: int,
    v_degree: int,
    u_knots: object,
    v_knots: object,
    control_points: object,
    *,
    weights: object | None = None,
    domain: object | None = None,
    max_splits_per_span: int = 0,
    parallelism: int | None = 0,
) -> CadBernsteinJacobianResult:
    """Whole-domain or restricted outward-rounded Bernstein lower bound on ``||S_u x S_v||_2``."""
    u_deg = _int32_argument(u_degree, "u_degree")
    v_deg = _int32_argument(v_degree, "v_degree")
    if u_deg < 1 or v_deg < 1:
        raise ValueError("u_degree and v_degree must be at least 1.")
    uk = _real_array(u_knots, "u_knots")
    vk = _real_array(v_knots, "v_knots")
    if uk.ndim != 1 or vk.ndim != 1:
        raise ValueError("u_knots and v_knots must be one-dimensional.")
    ctrl = _real_array(control_points, "control_points")
    if ctrl.ndim != 3 or ctrl.shape[2] != 3:
        raise ValueError("control_points must have shape (num_u, num_v, 3).")
    num_u, num_v = ctrl.shape[0], ctrl.shape[1]
    if num_u <= u_deg or uk.size != num_u + u_deg + 1:
        raise ValueError(
            "u_knots length must equal num_u + u_degree + 1 with num_u > u_degree."
        )
    if num_v <= v_deg or vk.size != num_v + v_deg + 1:
        raise ValueError(
            "v_knots length must equal num_v + v_degree + 1 with num_v > v_degree."
        )
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = _real_array(weights, "weights")
        if w_arr.shape != (num_u, num_v):
            raise ValueError(f"weights must have shape ({num_u}, {num_v}).")
    if domain is None:
        restrict_domain = 0
        u_lo = u_hi = v_lo = v_hi = 0.0
    else:
        restrict_domain = 1
        u_lo, u_hi, v_lo, v_hi = _parse_surface_domain(domain)
    splits = _nonnegative_int32_argument(max_splits_per_span, "max_splits_per_span")
    workers = _resolve_cad_parallelism(parallelism)

    jacobian_lb = _F64(0.0)
    aabb_lo = np.empty((3,), dtype=np.float64)
    aabb_hi = np.empty((3,), dtype=np.float64)
    req = _CadBernsteinJacobianRequest(
        u_degree=u_deg,
        v_degree=v_deg,
        num_u=num_u,
        num_v=num_v,
        u_knots=_data_pointer(uk),
        v_knots=_data_pointer(vk),
        control_points=_data_pointer(ctrl),
        weights=_data_pointer(w_arr),
        restrict_domain=restrict_domain,
        u_lo=u_lo,
        u_hi=u_hi,
        v_lo=v_lo,
        v_hi=v_hi,
        max_splits_per_span=splits,
        parallelism=workers,
    )
    library = _load_library()
    _raise_for_call(
        library["phx_mc_cad_certify_bernstein_jacobian_lb"](
            ctypes.byref(req),
            ctypes.byref(jacobian_lb),
            aabb_lo.ctypes.data,
            aabb_hi.ctypes.data,
        ),
        "cad_certify_bernstein_jacobian_lb",
    )
    return CadBernsteinJacobianResult(float(jacobian_lb.value), aabb_lo, aabb_hi)


register_signatures(
    {
        "phx_mc_step_parse": (_I32, (_P, _I64, _I32, _P, _P)),
        "phx_mc_step_error_detail": (_I32, (_P, _I64, _P, _I64, _P)),
        "phx_mc_step_export_type_names": (_I32, (_P, _I64, _P, _I64, _P, _P)),
        "phx_mc_step_export_ast": (_I32, (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _P)),
        "phx_mc_step_packed_counts": (_I32, (_P, _P)),
        "phx_mc_step_extract_cartesian_points": (
            _I32,
            (_P, ctypes.c_char_p, _I64, _P, _P, _P, _P),
        ),
        "phx_mc_step_extract_entity_int_lists": (
            _I32,
            (
                _P,
                ctypes.c_char_p,
                _I32,
                _I32,
                _I64,
                _I64,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
            ),
        ),
        "phx_mc_step_free": (None, (_P,)),
        "phx_mc_iges_parse": (_I32, (_P, _I64, _I32, _P, _P)),
        "phx_mc_iges_error_detail": (_I32, (_P, _I64, _P, _I64, _P)),
        "phx_mc_iges_export_ast": (_I32, (_P, _I64, _P, _I64, _P, _I64, _P)),
        "phx_mc_iges_extract_param_reals": (
            _I32,
            (_P, _I32, _I32, _I32, _I32, _I64, _I64, _P, _P, _P, _P, _P),
        ),
        "phx_mc_iges_free": (None, (_P,)),
        "phx_mc_brep_session_create": (_I32, (_P, _P)),
        "phx_mc_brep_session_free": (None, (_P,)),
        "phx_mc_brep_session_generation": (_I32, (_P, _P)),
        "phx_mc_brep_session_counts": (_I32, (_P, _P)),
        "phx_mc_brep_session_broad_phase_pairs": (
            _I32,
            (_P, _P, _F64, _I32, _I64, _P, _P),
        ),
        "phx_mc_brep_session_locate_points": (
            _I32,
            (_P, _I64, _P, _F64, _I32, _P, _P, _P),
        ),
        "phx_mc_brep_session_boolean": (
            _I32,
            (_P, _P, _I32, _F64, _I32, _P, _P, _P, _P),
        ),
        "phx_mc_brep_session_boolean_lineage": (_I32, (_P, _I64, _P, _P)),
        "phx_mc_brep_session_total_volume": (_I32, (_P, _P)),
        "phx_mc_cad_isolate_curve_surface": (
            _I32,
            (
                _P,
                _I32,
                _F64,
                _F64,
                _I32,
                _P,
                _P,
                _P,
                _P,
                _I64,
                _I32,
                _I32,
                _F64,
                _I32,
                _I64,
                _P,
                _P,
                _P,
            ),
        ),
        "phx_mc_cad_march_ssi_branch": (
            _I32,
            (
                _P,
                _I32,
                _P,
                _P,
                _I32,
                _P,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _I32,
                _F64,
                _I32,
                _I64,
                _P,
                _P,
                _P,
                _P,
            ),
        ),
        "phx_mc_cad_intersect_surfaces": (_I32, (_P, _P, _P)),
        "phx_mc_cad_ssi_export": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _P, _P, _P, _I64, _P, _I64, _P),
        ),
        "phx_mc_cad_ssi_free": (None, (_P,)),
        "phx_mc_cad_trace_blend_ribbon": (_I32, (_P, _P, _P)),
        "phx_mc_cad_blend_export": (_I32, (_P, _P)),
        "phx_mc_cad_blend_free": (None, (_P,)),
        "phx_mc_cad_recover_pcurve": (_I32, (_P, _P, _P)),
        "phx_mc_cad_pcurve_export": (_I32, (_P, _I64, _P, _I64, _P)),
        "phx_mc_cad_pcurve_free": (None, (_P,)),
        "phx_mc_brep_session_heal": (_I32, (_P, _P, _P, _P, _P)),
        "phx_mc_brep_heal_report_export": (_I32, (_P, _I64, _P, _P, _I64, _P, _I64, _P)),
        "phx_mc_brep_heal_report_free": (None, (_P,)),
        "phx_mc_brep_session_export_sizes": (_I32, (_P, _P)),
        "phx_mc_brep_session_export_topology": (_I32, (_P, _P)),
        "phx_mc_cad_certify_coedge_gaps_batch": (_I32, (_P, _P, _P, _P)),
        "phx_mc_cad_eval_bspline_batch": (_I32, (_P, _P, _P, _P, _P, _P, _P)),
        "phx_mc_cad_invert_bspline_curve_batch": (_I32, (_P, _P, _P, _P, _P)),
        "phx_mc_cad_iv_bernstein_mul_2d": (
            _I32,
            (_I32, _I32, _I32, _P, _P, _I32, _I32, _I32, _P, _P, _P, _P),
        ),
        "phx_mc_cad_certify_bernstein_jacobian_lb": (_I32, (_P, _P, _P, _P)),
    }
)
