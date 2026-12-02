#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded-security Apache Parquet columnar table interchange adapter.

Uses optional ``pyarrow`` strictly through ``probe_backend`` and
``import_backend_module`` without importing ``pyarrow`` at module load time.
All file reads flow through ``read_bounded_resource`` with ``trusted_root``
confinement and ``ResourceLimits``; all file writes flow through
``publish_bytes`` returning a durable ``PublicationReceipt``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, assert_never, final, Literal

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike

from .._external_resource import (
    account_bounded_resource,
    bounded_resource_from_bytes,
    BoundedResource,
    read_bounded_resource,
    ResourceLimits,
    ResourceManifest,
    ResourceReadError,
)
from .._fingerprint import array_bytes_digest, canonical_fingerprint
from .._publication import PublicationMode, PublicationReceipt, publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..backends._availability import import_backend_module, probe_backend
from ..backends._types import (
    BackendAvailability,
    BackendCapabilities,
    BackendUnavailableError,
)
from ..typing import parse
from ._report import (
    AdapterCapability,
    AdapterError,
    AdapterFormatProfile,
    AdapterReport,
    AdapterRequirement,
    AdapterStatus,
)


type ParquetCompression = Literal["none", "snappy", "gzip", "zstd", "lz4", "brotli"]

_PARQUET_MAGIC: bytes = b"PAR1"
_CAP_PARQUET_COLUMNS = AdapterCapability("apache-parquet.typed-columns")

DEFAULT_PARQUET_LIMITS: ResourceLimits = ResourceLimits(
    max_bytes=256 * 1024 * 1024,
    max_depth=16,
    max_nodes=1_024,
    max_attributes=4_096,
    max_losses=256,
)

PARQUET_BACKEND_CAPABILITIES: BackendCapabilities = BackendCapabilities(
    backend="pyarrow",
    problem_kinds=("parquet-read", "parquet-write"),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("float32", "float64", "int32", "int64"),
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=False,
)


def parquet_pyarrow_availability() -> BackendAvailability:
    """Probe optional ``pyarrow.parquet`` availability without eager import."""
    return probe_backend(
        PARQUET_BACKEND_CAPABILITIES,
        module="pyarrow.parquet",
        requirement="pyarrow",
        distributions=("pyarrow",),
    )


class ParquetAdapterError(AdapterError):
    """Fail-closed Apache Parquet interchange error retaining its adapter report."""

    report: AdapterReport | None

    def __init__(
        self,
        status: AdapterStatus,
        message: str,
        /,
        *,
        report: AdapterReport | None = None,
    ) -> None:
        self.report = report
        super().__init__(status, message)


def _normalize_column_array(name: str, value: ArrayLike, /) -> np.ndarray:
    arr = np.array(value, copy=True)
    if arr.ndim != 1:
        raise ValueError(
            f"Parquet column {name!r} must be a 1D array; got shape {arr.shape}."
        )
    if arr.dtype.kind == "O":
        items = arr.tolist()
        if not all(isinstance(item, str) for item in items):
            raise TypeError(
                f"Parquet column {name!r} contains unsupported object values."
            )
        arr = np.asarray(items, dtype=np.str_)
    elif arr.dtype.kind == "U":
        # Arrow string does not encode NumPy's unused fixed-width capacity.
        arr = np.asarray(arr.tolist(), dtype=np.str_)
    elif arr.dtype.kind not in ("b", "i", "u", "f", "S") or (
        arr.dtype.kind == "f" and arr.dtype.itemsize not in (2, 4, 8)
    ):
        raise TypeError(
            f"Parquet column {name!r} has unsupported dtype {arr.dtype}; "
            "expected boolean, integer, float16/32/64, or string."
        )
    elif not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    arr.setflags(write=False)
    return arr


def _normalize_metadata(
    metadata: Mapping[str, str] | Sequence[tuple[str, str]] | None, /
) -> tuple[tuple[str, str], ...]:
    if metadata is None:
        return ()
    items = list(metadata.items()) if isinstance(metadata, Mapping) else list(metadata)
    normalized: dict[str, str] = {}
    for key, value in items:
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("Parquet metadata keys and values must be strings.")
        if key in normalized:
            raise ValueError(f"Duplicate Parquet metadata key {key!r}.")
        normalized[key] = value
    return tuple(sorted(normalized.items()))


@final
class ParquetTableRecord(StrictModule, NonTrainableState):
    """Immutable host columnar table record exchanged across Apache Parquet."""

    columns: tuple[tuple[str, np.ndarray], ...]
    column_names: tuple[str, ...] = eqx.field(static=True)
    row_count: int = eqx.field(static=True)
    schema_dtypes: tuple[tuple[str, str], ...] = eqx.field(static=True)
    metadata: tuple[tuple[str, str], ...] = eqx.field(static=True)
    resource_manifest: ResourceManifest | None = eqx.field(static=True)
    table_id: str = eqx.field(static=True)

    def __init__(
        self,
        columns: Mapping[str, ArrayLike] | Sequence[tuple[str, ArrayLike]],
        /,
        *,
        metadata: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        resource_manifest: ResourceManifest | None = None,
    ) -> None:
        if isinstance(columns, Mapping):
            raw_items = list(columns.items())
        elif isinstance(columns, Sequence) and not isinstance(columns, (str, bytes)):
            raw_items = list(columns)
        else:
            raise TypeError(
                "columns must be a mapping or sequence of (name, 1D array) pairs."
            )
        if not raw_items:
            raise ValueError("ParquetTableRecord requires at least one column.")
        if resource_manifest is not None and not isinstance(
            resource_manifest, ResourceManifest
        ):
            raise TypeError("resource_manifest must be a ResourceManifest or None.")
        seen: set[str] = set()
        normalized_cols: list[tuple[str, np.ndarray]] = []
        row_count: int | None = None
        for entry in raw_items:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("Each column entry must be a (name, array) pair.")
            raw_name, raw_values = entry
            if not isinstance(raw_name, str) or not raw_name:
                raise ValueError("Parquet column names must be non-empty strings.")
            name = raw_name
            if name in seen:
                raise ValueError(f"Duplicate Parquet column name {name!r}.")
            seen.add(name)
            arr = _normalize_column_array(name, raw_values)
            if row_count is None:
                row_count = arr.shape[0]
            elif arr.shape[0] != row_count:
                raise ValueError(
                    f"Parquet column {name!r} has length {arr.shape[0]}; "
                    f"expected {row_count}."
                )
            normalized_cols.append((name, arr))
        assert_row_count = 0 if row_count is None else row_count
        meta_pairs = _normalize_metadata(metadata)
        col_tuple = tuple(normalized_cols)
        names_tuple = tuple(name for name, _ in col_tuple)
        dtypes_tuple = tuple((name, arr.dtype.str) for name, arr in col_tuple)
        self.columns = col_tuple
        self.column_names = names_tuple
        self.row_count = assert_row_count
        self.schema_dtypes = dtypes_tuple
        self.metadata = meta_pairs
        self.resource_manifest = resource_manifest
        self.table_id = canonical_fingerprint(
            {
                "kind": "parquet-table-record",
                "row_count": assert_row_count,
                "columns": [
                    [name, arr.dtype.str, array_bytes_digest(arr)]
                    for name, arr in col_tuple
                ],
                "metadata": [list(item) for item in meta_pairs],
            }
        )

    def column(self, name: str, /) -> np.ndarray:
        """Return one read-only NumPy column vector by exact name."""
        for col_name, values in self.columns:
            if col_name == name:
                return values
        raise KeyError(name)

    def as_dict(self) -> dict[str, np.ndarray]:
        """Return a mapping from column name to read-only NumPy column array."""
        return dict(self.columns)


def _resolve_limits(limits: ResourceLimits | None, /) -> ResourceLimits:
    if limits is None:
        return DEFAULT_PARQUET_LIMITS
    if not isinstance(limits, ResourceLimits):
        raise TypeError("limits must be a ResourceLimits or None.")
    return limits


def _admit_parquet_bytes(
    source: str | os.PathLike[str] | bytes,
    trusted_root: str | os.PathLike[str] | None,
    limits: ResourceLimits,
    /,
) -> BoundedResource:
    if isinstance(source, bytes):
        try:
            return bounded_resource_from_bytes(source, limits=limits)
        except ResourceReadError as error:
            status = (
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
                if error.reason == "policy"
                else AdapterStatus.MALFORMED_SOURCE
            )
            raise ParquetAdapterError(status, str(error)) from error
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError("path must be a filesystem path or bytes.")
    file_path = Path(os.fspath(source))
    if trusted_root is None:
        read_root = file_path.parent
        target = Path(file_path.name) if ".." not in file_path.parts else file_path
    else:
        read_root = Path(os.fspath(trusted_root))
        if (
            not read_root.is_absolute()
            and not file_path.is_absolute()
            and ".." not in file_path.parts
            and file_path.is_relative_to(read_root)
        ):
            target = file_path.relative_to(read_root)
        else:
            target = file_path
    try:
        return read_bounded_resource(target, trusted_root=read_root, limits=limits)
    except ResourceReadError as error:
        status = (
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
            if error.reason == "policy"
            else AdapterStatus.INCONSISTENT_SOURCE
            if error.reason == "inconsistent"
            else AdapterStatus.MALFORMED_SOURCE
        )
        raise ParquetAdapterError(status, str(error)) from error


def _pyarrow_compression_name(compression: ParquetCompression, /) -> str:
    match compression:
        case "none":
            return "NONE"
        case "snappy":
            return "SNAPPY"
        case "gzip":
            return "GZIP"
        case "zstd":
            return "ZSTD"
        case "lz4":
            return "LZ4"
        case "brotli":
            return "BROTLI"
        case _ as unreachable:
            assert_never(unreachable)


def _require_pyarrow(
    capability: str,
    source_format: str,
    target_format: str,
    source_id: str,
    stage: str,
    /,
) -> tuple[Any, Any]:
    avail = parquet_pyarrow_availability()
    if not avail.available:
        report = AdapterReport(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            source_format,
            target_format,
            source_id=source_id,
            target_id="unavailable",
            stage=stage,
            source_profile=AdapterFormatProfile(source_format),
            target_profile=AdapterFormatProfile(target_format),
            assumptions=(f"Optional dependency missing: {avail.reason}",),
            requirements=(AdapterRequirement(_CAP_PARQUET_COLUMNS.semantic_id),),
            capabilities=(),
        )
        raise ParquetAdapterError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            f"Apache Parquet support requires optional 'pyarrow': {avail.reason}",
            report=report,
        )
    try:
        pa_mod = import_backend_module(avail, capability, "pyarrow")
        pq_mod = import_backend_module(avail, capability, "pyarrow.parquet")
    except BackendUnavailableError as error:
        report = AdapterReport(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            source_format,
            target_format,
            source_id=source_id,
            target_id="unavailable",
            stage=stage,
            source_profile=AdapterFormatProfile(source_format),
            target_profile=AdapterFormatProfile(target_format),
            assumptions=(str(error),),
            requirements=(AdapterRequirement(_CAP_PARQUET_COLUMNS.semantic_id),),
            capabilities=(),
        )
        raise ParquetAdapterError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE, str(error), report=report
        ) from error
    return pa_mod, pq_mod


def _extract_arrow_column(name: str, chunked: Any, arrow_types: Any, /) -> np.ndarray:
    if chunked.null_count > 0:
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Parquet column {name!r} contains {chunked.null_count} null value(s), "
            "which are refused by the strict dense numeric table profile.",
        )
    dtype = chunked.type
    if arrow_types.is_fixed_size_binary(dtype):
        return np.asarray(chunked.to_pylist(), dtype=f"S{dtype.byte_width}")
    if arrow_types.is_string(dtype) or arrow_types.is_large_string(dtype):
        return np.asarray(chunked.to_pylist(), dtype=np.str_)
    if not (
        arrow_types.is_boolean(dtype)
        or arrow_types.is_integer(dtype)
        or arrow_types.is_floating(dtype)
    ):
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Parquet column {name!r} has unsupported Arrow type {dtype}.",
        )
    return chunked.to_numpy(zero_copy_only=False)


def _check_parquet_decode_budget(
    metadata: Any, column_count: int, limits: ResourceLimits, /
) -> None:
    if (
        metadata.num_columns > limits.max_attributes
        or metadata.num_row_groups > limits.max_nodes
    ):
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Parquet footer exceeds the configured column or row-group limit.",
        )
    if metadata.num_rows * column_count * 8 > limits.max_bytes:
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Parquet row and column counts exceed the configured decode budget.",
        )
    remaining_bytes = limits.max_bytes
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        remaining_bytes -= group.total_byte_size
        if remaining_bytes < 0:
            raise ParquetAdapterError(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                "Uncompressed Parquet row groups exceed the configured decode budget.",
            )


def read_parquet_table(
    path: str | os.PathLike[str] | bytes,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    columns: Sequence[str] | None = None,
) -> tuple[ParquetTableRecord, AdapterReport]:
    """Read one bounded Apache Parquet table via optional ``pyarrow``."""
    resolved_limits = _resolve_limits(limits)
    requested_columns: list[str] | None = None
    if columns is not None:
        if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)):
            raise TypeError("columns must be a sequence of column names or None.")
        if not all(isinstance(col, str) and col for col in columns):
            raise ValueError("columns must contain non-empty column names.")
        requested_columns = list(columns)
        if not requested_columns or len(set(requested_columns)) != len(requested_columns):
            raise ValueError("columns must contain non-empty unique column names.")
    resource = _admit_parquet_bytes(path, trusted_root, resolved_limits)
    data = resource.data
    if len(data) < 12 or data[:4] != _PARQUET_MAGIC or data[-4:] != _PARQUET_MAGIC:
        raise ParquetAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "Input does not carry valid Apache Parquet 'PAR1' header/footer magic bytes.",
        )
    source_id = canonical_fingerprint(
        {
            "kind": "apache-parquet-source",
            "content_sha256": resource.manifest.content_sha256,
            "size_bytes": resource.manifest.size_bytes,
        }
    )
    pa_mod, pq_mod = _require_pyarrow(
        "parquet-read",
        "apache-parquet",
        "phydrax-parquet-table-record",
        source_id,
        "import",
    )
    try:
        parquet = pq_mod.ParquetFile(
            pa_mod.BufferReader(data),
            thrift_string_size_limit=resolved_limits.max_bytes,
            thrift_container_size_limit=resolved_limits.max_attributes
            + resolved_limits.max_nodes,
        )
        names = parquet.schema_arrow.names
        if len(names) != len(set(names)):
            raise ParquetAdapterError(
                AdapterStatus.MALFORMED_SOURCE, "Parquet column names must be unique."
            )
        order = names if requested_columns is None else requested_columns
        if missing := set(order).difference(names):
            raise ParquetAdapterError(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"Requested Parquet columns do not exist: {sorted(missing)!r}.",
            )
        _check_parquet_decode_budget(parquet.metadata, len(order), resolved_limits)
        table = parquet.read(columns=requested_columns, use_threads=False)
        extracted = [
            (name, _extract_arrow_column(name, table.column(name), pa_mod.types))
            for name in order
        ]
        decoded_meta = {
            key.decode("utf-8"): value.decode("utf-8")
            for key, value in (table.schema.metadata or {}).items()
        }
    except ParquetAdapterError:
        raise
    except UnicodeDecodeError as error:
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Parquet schema metadata must contain UTF-8 keys and values.",
        ) from error
    except Exception as error:
        raise ParquetAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"Failed to decode Apache Parquet payload: {error}",
        ) from error
    try:
        accounted = account_bounded_resource(
            resource,
            depth=1,
            nodes=max(1, parquet.metadata.num_row_groups),
            attributes=parquet.metadata.num_columns,
            losses=0,
        )
    except ResourceReadError as error:
        raise ParquetAdapterError(AdapterStatus.MALFORMED_SOURCE, str(error)) from error
    record = ParquetTableRecord(
        extracted,
        metadata=decoded_meta,
        resource_manifest=accounted.manifest,
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "apache-parquet",
        "phydrax-parquet-table-record",
        source_id=source_id,
        target_id=record.table_id,
        stage="import",
        source_profile=AdapterFormatProfile(
            "apache-parquet", qualifiers={"profile": "arrow-columnar"}
        ),
        target_profile=AdapterFormatProfile("phydrax-parquet-table-record"),
        preserved_fields=("column_names", "schema_dtypes", "values", "schema_metadata"),
        assumptions=(
            "Host-only bounded read through read_bounded_resource",
            "Null values in dense columns are refused fail-closed",
        ),
        requirements=(AdapterRequirement(_CAP_PARQUET_COLUMNS.semantic_id),),
        capabilities=(_CAP_PARQUET_COLUMNS,),
    )
    return record, report


def write_parquet_table(
    columns: ParquetTableRecord | Mapping[str, ArrayLike],
    path: str | os.PathLike[str],
    /,
    *,
    mode: PublicationMode = "exclusive",
    compression: ParquetCompression = "zstd",
    limits: ResourceLimits | None = None,
    metadata: Mapping[str, str] | None = None,
) -> tuple[PublicationReceipt, AdapterReport]:
    """Serialize one columnar table via optional ``pyarrow`` and publish atomically."""
    resolved_limits = _resolve_limits(limits)
    pub_mode = parse(mode, PublicationMode, "mode")
    comp = parse(compression, ParquetCompression, "compression")
    if isinstance(columns, ParquetTableRecord):
        record = (
            columns
            if metadata is None
            else ParquetTableRecord(
                columns.columns,
                metadata={**dict(columns.metadata), **dict(metadata)},
            )
        )
    else:
        record = ParquetTableRecord(columns, metadata=metadata)
    pa_mod, pq_mod = _require_pyarrow(
        "parquet-write",
        "phydrax-parquet-table-record",
        "apache-parquet",
        record.table_id,
        "export",
    )
    if len(record.columns) > resolved_limits.max_attributes:
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Parquet column count exceeds the configured limit.",
        )
    try:
        arrays = {
            name: (
                pa_mod.array(
                    arr.view(f"V{arr.dtype.itemsize}").tolist(),
                    type=pa_mod.binary(arr.dtype.itemsize),
                )
                if arr.dtype.kind == "S"
                else pa_mod.array(arr.tolist(), type=pa_mod.string())
                if arr.dtype.kind == "U"
                else pa_mod.array(arr)
            )
            for name, arr in record.columns
        }
        table = pa_mod.table(arrays)
        if record.metadata:
            encoded_meta = {
                k.encode("utf-8"): v.encode("utf-8") for k, v in record.metadata
            }
            table = table.replace_schema_metadata(encoded_meta)
        sink = pa_mod.BufferOutputStream()
        pq_mod.write_table(table, sink, compression=_pyarrow_compression_name(comp))
        payload = sink.getvalue().to_pybytes()
    except Exception as error:
        raise ParquetAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Failed to encode Apache Parquet payload: {error}",
        ) from error
    if len(payload) > resolved_limits.max_bytes:
        raise ParquetAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"Serialized Parquet payload ({len(payload)} bytes) exceeds "
            f"max_bytes={resolved_limits.max_bytes}.",
        )
    receipt = publish_bytes(
        path, payload, maximum_bytes=resolved_limits.max_bytes, mode=pub_mode
    )
    target_id = canonical_fingerprint(
        {
            "kind": "apache-parquet-output",
            "compression": comp,
            "content_sha256": receipt.content_sha256,
            "size_bytes": receipt.size_bytes,
        }
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "phydrax-parquet-table-record",
        "apache-parquet",
        source_id=record.table_id,
        target_id=target_id,
        stage="export",
        source_profile=AdapterFormatProfile("phydrax-parquet-table-record"),
        target_profile=AdapterFormatProfile(
            "apache-parquet",
            qualifiers={"profile": "arrow-columnar", "compression": comp},
        ),
        preserved_fields=("column_names", "schema_dtypes", "values", "schema_metadata"),
        assumptions=("Atomic publication through publish_bytes",),
        requirements=(AdapterRequirement(_CAP_PARQUET_COLUMNS.semantic_id),),
        capabilities=(_CAP_PARQUET_COLUMNS,),
    )
    return receipt, report


__all__ = [
    "DEFAULT_PARQUET_LIMITS",
    "PARQUET_BACKEND_CAPABILITIES",
    "ParquetAdapterError",
    "ParquetCompression",
    "ParquetTableRecord",
    "parquet_pyarrow_availability",
    "read_parquet_table",
    "write_parquet_table",
]
