#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Shared bounded CF-NetCDF reader backed by core h5py and scipy.io.netcdf_file."""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import h5py
import numpy as np
from scipy.io import netcdf_file

from .._external_resource import OpenedResource
from .._hdf5_resource import HDF5Limits, inspect_hdf5_resource


type NetCDFFlavor = Literal["netcdf4", "netcdf3"]

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_NETCDF3_MAGICS = (b"CDF\x01", b"CDF\x02")
_CDF5_MAGIC = b"CDF\x05"

_NETCDF4_BOOKKEEPING_ATTRS: frozenset[str] = frozenset(
    {
        "DIMENSION_LIST",
        "REFERENCE_LIST",
        "CLASS",
        "NAME",
        "_Netcdf4Dimid",
        "_Netcdf4Coordinates",
        "_NCProperties",
    }
)

_NETCDF3_REAL_DTYPES: Mapping[tuple[str, int], np.dtype[Any]] = MappingProxyType(
    {
        ("b", 1): np.dtype(np.int8),
        ("h", 2): np.dtype(np.int16),
        ("i", 4): np.dtype(np.int32),
        ("f", 4): np.dtype(np.float32),
        ("d", 8): np.dtype(np.float64),
    }
)


def decode_netcdf_text_attr(value: Any, name: str, /) -> str:
    """Decode one NetCDF text attribute strictly as UTF-8, refusing non-text values."""
    if isinstance(value, str):
        return value.rstrip("\x00")
    if isinstance(value, (bytes, np.bytes_)):
        raw_bytes = bytes(value).rstrip(b"\x00")
        try:
            return raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"NetCDF attribute {name!r} is not valid UTF-8 text."
            ) from error
    if isinstance(value, np.ndarray):
        if value.size == 1 and value.dtype.kind in ("S", "U", "O"):
            scalar = value.reshape(()).item()
            if isinstance(scalar, (str, bytes, np.bytes_)):
                return decode_netcdf_text_attr(scalar, name)
        raise ValueError(f"NetCDF attribute {name!r} must be scalar UTF-8 text.")
    raise ValueError(f"NetCDF attribute {name!r} must be UTF-8 text.")


def _is_real_numeric_dtype(dtype: np.dtype[Any], /) -> bool:
    return not dtype.hasobject and dtype.kind in ("i", "u", "f")


def _single_sentinel_mask(
    raw: np.ndarray, sentinel: np.ndarray, attr_name: str, /
) -> np.ndarray:
    if not _is_real_numeric_dtype(sentinel.dtype):
        raise ValueError(f"CF attribute {attr_name!r} must be real numeric.")
    if raw.dtype.kind == "f":
        cast_sentinel = sentinel.astype(raw.dtype).reshape(())
        if np.isnan(cast_sentinel):
            return np.isnan(raw)
        return raw == cast_sentinel
    info = np.iinfo(raw.dtype)
    if sentinel.dtype.kind in ("i", "u"):
        ival = int(sentinel.item())
        if ival < info.min or ival > info.max:
            return np.zeros(raw.shape, dtype=np.bool_)
        return raw == np.asarray(ival, dtype=raw.dtype)
    fval = float(sentinel.item())
    if not np.isfinite(fval) or not fval.is_integer():
        return np.zeros(raw.shape, dtype=np.bool_)
    ival = int(fval)
    if ival < info.min or ival > info.max:
        return np.zeros(raw.shape, dtype=np.bool_)
    return raw == np.asarray(ival, dtype=raw.dtype)


def _sentinel_mask(raw: np.ndarray, attrs: Mapping[str, Any], /) -> np.ndarray:
    masked = np.zeros(raw.shape, dtype=np.bool_)
    fill_raw = attrs.get("_FillValue")
    if fill_raw is not None:
        fill_arr = np.asarray(fill_raw)
        if fill_arr.size != 1 or not _is_real_numeric_dtype(fill_arr.dtype):
            raise ValueError("CF _FillValue must be a scalar real numeric value.")
        masked |= _single_sentinel_mask(raw, fill_arr.reshape(()), "_FillValue")
    missing_raw = attrs.get("missing_value")
    if missing_raw is not None:
        missing_arr = np.asarray(missing_raw)
        if missing_arr.ndim > 1 or not _is_real_numeric_dtype(missing_arr.dtype):
            raise ValueError(
                "CF missing_value must be a scalar or 1D real numeric array."
            )
        for index in range(missing_arr.size):
            masked |= _single_sentinel_mask(
                raw,
                missing_arr.reshape((-1,))[index : index + 1].reshape(()),
                "missing_value",
            )
    return masked


def _cf_scalar_float(attrs: Mapping[str, Any], key: str, /) -> float | None:
    raw = attrs.get(key)
    if raw is None:
        return None
    arr = np.asarray(raw)
    if arr.size != 1 or not _is_real_numeric_dtype(arr.dtype):
        raise ValueError(f"CF {key} must be a finite real scalar.")
    value = float(arr.reshape(()).item())
    if not np.isfinite(value):
        raise ValueError(f"CF {key} must be finite.")
    return value


def unpack_cf_array(
    raw: np.ndarray, attrs: Mapping[str, Any], name: str, /
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack one CF-1.8 numeric array: raw-dtype fill/missing mask then float64 scaling."""
    if not _is_real_numeric_dtype(raw.dtype):
        raise ValueError(f"CF variable {name!r} must have a real numeric dtype.")
    masked = _sentinel_mask(raw, attrs)
    scale_factor = _cf_scalar_float(attrs, "scale_factor")
    add_offset = _cf_scalar_float(attrs, "add_offset")
    unpacked = raw.astype(np.float64, copy=True)
    if np.any(masked):
        unpacked[masked] = np.nan
    if scale_factor is not None:
        unpacked = unpacked * scale_factor
    if add_offset is not None:
        unpacked = unpacked + add_offset
    if np.any(masked):
        unpacked[masked] = np.nan
    valid = (~masked) & np.isfinite(unpacked)
    return unpacked, valid


def _logical_attrs(
    raw_attrs: Mapping[str, Any], flavor: NetCDFFlavor, /
) -> dict[str, Any]:
    if flavor == "netcdf4":
        return {
            str(key): value
            for key, value in raw_attrs.items()
            if str(key) not in _NETCDF4_BOOKKEEPING_ATTRS
        }
    return {str(key): value for key, value in raw_attrs.items()}


def _is_hdf5_dimension_scale(dataset: Any, /) -> bool:
    cls = dataset.attrs.get("CLASS")
    if isinstance(cls, (bytes, np.bytes_)):
        return bytes(cls).rstrip(b"\x00") == b"DIMENSION_SCALE"
    if isinstance(cls, str):
        return cls.rstrip("\x00") == "DIMENSION_SCALE"
    return False


def _hdf5_variable_dimensions(dataset: Any, name: str, /) -> tuple[str, ...]:
    dims: list[str] = []
    for axis in range(dataset.ndim):
        dim_scale = dataset.dims[axis]
        label = str(dim_scale.label).strip()
        if len(dim_scale) >= 1:
            scale_ds = dim_scale[0]
            if scale_ds.ndim != 1 or scale_ds.shape[0] != dataset.shape[axis]:
                raise ValueError(
                    f"NetCDF-4 variable {name!r} has mismatched dimension scale length on axis {axis}."
                )
            scale_name = str(scale_ds.name).lstrip("/")
            if not scale_name or (label and label != scale_name):
                raise ValueError(
                    f"NetCDF-4 variable {name!r} has conflicting dimension scale metadata on axis {axis}."
                )
            dims.append(scale_name)
        elif label:
            dims.append(label)
        elif dataset.ndim == 1 and _is_hdf5_dimension_scale(dataset):
            dims.append(str(dataset.name).lstrip("/"))
        else:
            raise ValueError(
                f"NetCDF-4 variable {name!r} is missing dimension scale metadata on axis {axis}."
            )
    return tuple(dims)


def _check_bounds(
    name: str,
    shape: tuple[int, ...],
    itemsize: int,
    *,
    max_elements: int,
    max_bytes: int,
) -> None:
    if any(extent < 0 for extent in shape):
        raise ValueError(f"NetCDF variable {name!r} has negative extent.")
    elements = math.prod(shape) if shape else 1
    if elements > max_elements or elements * itemsize > max_bytes:
        raise ValueError(f"NetCDF variable {name!r} exceeds decoded resource limits.")


@dataclass(frozen=True, slots=True)
class NetCDFReader:
    """Bounded read-only view over one NetCDF-4/HDF5 or classic NetCDF-3 file."""

    flavor: NetCDFFlavor
    attrs: Mapping[str, Any]
    _handle: Any
    _max_elements: int
    _max_data_bytes: int

    def _get_var(self, name: str) -> Any:
        if self.flavor == "netcdf4":
            if name not in self._handle:
                raise ValueError(f"NetCDF variable {name!r} is absent.")
            item = self._handle[name]
            if not isinstance(item, h5py.Dataset):
                raise ValueError(f"NetCDF entry {name!r} is not a dataset.")
            return item
        if name not in self._handle.variables:
            raise ValueError(f"NetCDF variable {name!r} is absent.")
        return self._handle.variables[name]

    def has_variable(self, name: str) -> bool:
        if self.flavor == "netcdf4":
            return name in self._handle and isinstance(self._handle[name], h5py.Dataset)
        return name in self._handle.variables

    def variable_shape(self, name: str) -> tuple[int, ...]:
        var = self._get_var(name)
        return tuple(int(extent) for extent in var.shape)

    def variable_is_real_numeric(self, name: str) -> bool:
        var = self._get_var(name)
        if self.flavor == "netcdf4":
            return _is_real_numeric_dtype(np.dtype(var.dtype))
        return (str(var.typecode()), int(var.itemsize())) in _NETCDF3_REAL_DTYPES

    def variable_dimensions(self, name: str) -> tuple[str, ...]:
        var = self._get_var(name)
        if self.flavor == "netcdf4":
            return _hdf5_variable_dimensions(var, name)
        return tuple(str(dim) for dim in var.dimensions)

    def variable_attrs(self, name: str) -> Mapping[str, Any]:
        var = self._get_var(name)
        raw = var.attrs if self.flavor == "netcdf4" else vars(var).get("_attributes", {})
        return _logical_attrs(raw, self.flavor)

    def text_attr(
        self,
        name: str,
        /,
        *,
        variable: str | None = None,
        required: bool = True,
    ) -> str | None:
        source = self.attrs if variable is None else self.variable_attrs(variable)
        if name not in source:
            if required:
                raise ValueError(f"Required NetCDF attribute {name!r} is absent.")
            return None
        return decode_netcdf_text_attr(source[name], name)

    def read_raw_variable(
        self,
        name: str,
        /,
        *,
        max_elements: int | None = None,
        max_bytes: int | None = None,
    ) -> np.ndarray:
        var = self._get_var(name)
        elem_limit = self._max_elements if max_elements is None else max_elements
        byte_limit = self._max_data_bytes if max_bytes is None else max_bytes
        if self.flavor == "netcdf4":
            dtype = np.dtype(var.dtype)
            if not _is_real_numeric_dtype(dtype):
                raise ValueError(f"NetCDF variable {name!r} is not real numeric.")
            shape = tuple(int(extent) for extent in var.shape)
            _check_bounds(
                name,
                shape,
                dtype.itemsize,
                max_elements=elem_limit,
                max_bytes=byte_limit,
            )
            native = dtype.newbyteorder("=")
            return np.array(var[()], dtype=native, copy=True)
        type_key = (str(var.typecode()), int(var.itemsize()))
        native_dtype = _NETCDF3_REAL_DTYPES.get(type_key)
        if native_dtype is None:
            raise ValueError(f"NetCDF variable {name!r} is not real numeric.")
        shape = tuple(int(extent) for extent in var.shape)
        _check_bounds(
            name,
            shape,
            native_dtype.itemsize,
            max_elements=elem_limit,
            max_bytes=byte_limit,
        )
        return np.array(var.data, dtype=native_dtype, copy=True)

    def read_cf_variable(
        self,
        name: str,
        /,
        *,
        max_elements: int | None = None,
        max_bytes: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        raw = self.read_raw_variable(name, max_elements=max_elements, max_bytes=max_bytes)
        return unpack_cf_array(raw, self.variable_attrs(name), name)


def _detect_netcdf_flavor(resource: OpenedResource, /) -> NetCDFFlavor:
    resource.stream.seek(0)
    head = resource.stream.read(8)
    resource.stream.seek(0)
    if head == _HDF5_MAGIC:
        return "netcdf4"
    if len(head) >= 4 and head[:4] in _NETCDF3_MAGICS:
        return "netcdf3"
    if len(head) >= 4 and head[:4] == _CDF5_MAGIC:
        raise ValueError("NetCDF-3 CDF-5 (64-bit data) format is not supported.")
    raise ValueError(
        "Unrecognized NetCDF file header; expected NetCDF-4/HDF5 or NetCDF-3 classic magic."
    )


@contextmanager
def open_netcdf_resource(
    resource: OpenedResource,
    /,
    *,
    max_elements: int,
    max_data_bytes: int,
    max_attributes: int = 16_384,
    max_rank: int = 8,
    hdf5_limits: HDF5Limits | None = None,
) -> Generator[NetCDFReader, None, None]:
    """Open one bounded NetCDF-4 or NetCDF-3 resource with structural preflight."""
    flavor = _detect_netcdf_flavor(resource)
    if flavor == "netcdf4":
        preflight_elements = max(max_elements, 100_000_000)
        preflight_bytes = max(max_data_bytes, preflight_elements * 8)
        limits = (
            hdf5_limits
            if hdf5_limits is not None
            else HDF5Limits(
                max_objects=4096,
                max_datasets=4096,
                max_attributes=max(max_attributes + 1024, 16_384),
                max_attribute_bytes=64_000_000,
                max_rank=max(max_rank, 4),
                max_axis_length=preflight_elements,
                max_dataset_elements=preflight_elements,
                max_dataset_bytes=preflight_bytes,
                max_total_dataset_bytes=preflight_bytes * 16,
                max_dtype_itemsize=256,
                allowed_filter_ids=frozenset({1, 2, 3}),
                allow_virtual_datasets=False,
                allow_soft_links=False,
                allow_reference_or_object_dtypes=True,
            )
        )
        inspect_hdf5_resource(resource, limits=limits)
        resource.stream.seek(0)
        try:
            with h5py.File(resource.stream, mode="r") as handle:
                yield NetCDFReader(
                    "netcdf4",
                    _logical_attrs(handle.attrs, "netcdf4"),
                    handle,
                    max_elements,
                    max_data_bytes,
                )
        except (OSError, RuntimeError) as error:
            raise ValueError("NetCDF-4/HDF5 resource is invalid.") from error
        return

    resource.stream.seek(0)
    try:
        handle = netcdf_file(resource.stream, mode="r", mmap=False)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError("Classic NetCDF-3 resource is invalid.") from error
    try:
        raw_attrs: Mapping[str, Any] = vars(handle).get("_attributes", {})
        yield NetCDFReader(
            "netcdf3",
            _logical_attrs(raw_attrs, "netcdf3"),
            handle,
            max_elements,
            max_data_bytes,
        )
    finally:
        handle.close()


__all__ = [
    "NetCDFFlavor",
    "NetCDFReader",
    "decode_netcdf_text_attr",
    "open_netcdf_resource",
    "unpack_cf_array",
]
