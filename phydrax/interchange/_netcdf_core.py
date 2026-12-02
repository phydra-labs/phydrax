#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Shared bounded CF-NetCDF reader for classic CDF and NetCDF-4/HDF5."""

from __future__ import annotations

import math
import struct
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import h5py
import numpy as np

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

_CLASSIC_DTYPES = {
    1: np.dtype("i1"),
    2: np.dtype("S1"),
    3: np.dtype(">i2"),
    4: np.dtype(">i4"),
    5: np.dtype(">f4"),
    6: np.dtype(">f8"),
}


@dataclass(frozen=True, slots=True)
class _ClassicVariable:
    offset: int
    dtype: np.dtype[Any]
    shape: tuple[int, ...]
    dimensions: tuple[str, ...]
    attrs: dict[str, Any]
    record: bool


class _ClassicNetCDF:
    """Read the CDF-1/2 header without reading any variable payloads."""

    def __init__(
        self, resource: OpenedResource, max_attrs: int, max_rank: int, /
    ) -> None:
        self.stream = resource.stream
        self.size = resource.manifest.size_bytes
        self.attr_limit = max_attrs
        self.attr_byte_limit = 64_000_000
        version = self._take(4)[-1]
        records = self._uint()
        if records == 0xFFFFFFFF:
            raise ValueError(
                "Streaming NetCDF-3 with unknown record count is unsupported."
            )
        dimensions: list[tuple[str, int]] = []
        unlimited: int | None = None
        for index in range(self._count(10, 4096)):
            name, extent = self._name(), self._uint()
            if extent == 0:
                if unlimited is not None:
                    raise ValueError(
                        "Classic NetCDF-3 has multiple unlimited dimensions."
                    )
                unlimited = index
                extent = records
            dimensions.append((name, extent))
        if len({name for name, _ in dimensions}) != len(dimensions):
            raise ValueError("Classic NetCDF-3 has duplicate dimensions.")
        self.attrs = self._attributes()
        self.variables: dict[str, _ClassicVariable] = {}
        record_sizes: list[int] = []
        for _ in range(self._count(11, 4096)):
            name = self._name()
            rank = self._uint()
            if rank > max_rank:
                raise ValueError("Classic NetCDF-3 variable exceeds its rank limit.")
            dim_ids = tuple(self._uint() for _ in range(rank))
            if (
                any(item >= len(dimensions) for item in dim_ids)
                or unlimited in dim_ids[1:]
            ):
                raise ValueError("Classic NetCDF-3 has invalid variable dimensions.")
            record = bool(dim_ids and dim_ids[0] == unlimited)
            dim_names = tuple(dimensions[item][0] for item in dim_ids)
            shape = tuple(dimensions[item][1] for item in dim_ids)
            attrs = self._attributes()
            dtype = self._dtype()
            self._uint()  # vsize is redundant and may be saturated at UINT32_MAX.
            offset = (
                self._uint() if version == 1 else struct.unpack(">Q", self._take(8))[0]
            )
            if name in self.variables:
                raise ValueError("Classic NetCDF-3 has duplicate variables.")
            self.variables[name] = _ClassicVariable(
                offset, dtype, shape, dim_names, attrs, record
            )
            if record:
                record_sizes.append(math.prod(shape[1:]) * dtype.itemsize)
        self.record_stride = (
            record_sizes[0]
            if len(record_sizes) == 1
            else sum(n + (-n % 4) for n in record_sizes)
        )
        header_end = self.stream.tell()
        for variable in self.variables.values():
            count = records if variable.record else 1
            elements = math.prod(
                variable.shape[1:] if variable.record else variable.shape
            )
            if not count:
                continue
            end = (
                variable.offset
                + (count - 1) * self.record_stride
                + elements * variable.dtype.itemsize
            )
            if variable.offset < header_end or end > self.size:
                raise ValueError(
                    "Classic NetCDF-3 variable data are outside the resource."
                )

    def _take(self, size: int, /) -> bytes:
        if size > self.size - self.stream.tell():
            raise ValueError("Classic NetCDF-3 resource is truncated.")
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("Classic NetCDF-3 resource is truncated.")
        return data

    def _uint(self) -> int:
        return struct.unpack(">I", self._take(4))[0]

    def _count(self, expected_tag: int, limit: int, /) -> int:
        tag, count = struct.unpack(">II", self._take(8))
        if (tag, count) == (0, 0):
            return 0
        if tag != expected_tag or count > limit:
            raise ValueError(
                "Classic NetCDF-3 header list is invalid or exceeds resource limits."
            )
        return count

    def _name(self) -> str:
        size = self._uint()
        if not 0 < size <= 256:
            raise ValueError("Classic NetCDF-3 name length is invalid.")
        return self._padded(size).decode("utf-8")

    def _padded(self, size: int, /) -> bytes:
        data = self._take(size)
        self._take(-size % 4)
        return data

    def _dtype(self) -> np.dtype[Any]:
        dtype = _CLASSIC_DTYPES.get(self._uint())
        if dtype is None:
            raise ValueError("Classic NetCDF-3 has an unknown data type.")
        return dtype

    def _attributes(self) -> dict[str, Any]:
        count = self._count(12, self.attr_limit)
        self.attr_limit -= count
        attrs: dict[str, Any] = {}
        for _ in range(count):
            name, dtype, length = self._name(), self._dtype(), self._uint()
            size = length * dtype.itemsize
            if size > self.attr_byte_limit:
                raise ValueError("Classic NetCDF-3 attributes exceed their byte limit.")
            self.attr_byte_limit -= size
            raw = self._padded(size)
            if name in attrs:
                raise ValueError("Classic NetCDF-3 has duplicate attributes.")
            attrs[name] = raw if dtype.kind == "S" else np.frombuffer(raw, dtype=dtype)
        return attrs

    def read(self, variable: _ClassicVariable, /) -> np.ndarray:
        dtype = variable.dtype
        if (
            not variable.record
            or self.record_stride == math.prod(variable.shape[1:]) * dtype.itemsize
        ):
            count = math.prod(variable.shape)
            if count:
                self.stream.seek(variable.offset)
                raw = self._take(count * dtype.itemsize)
            else:
                raw = b""
            return np.frombuffer(raw, dtype=dtype).reshape(variable.shape)
        output = np.empty(variable.shape, dtype=dtype)
        stride_items = math.prod(variable.shape[1:])
        for index, row in enumerate(output.reshape((variable.shape[0], stride_items))):
            self.stream.seek(variable.offset + index * self.record_stride)
            row[:] = np.frombuffer(self._take(stride_items * dtype.itemsize), dtype=dtype)
        return output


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


def _mask_cf_range(
    raw: np.ndarray, attrs: Mapping[str, Any], masked: np.ndarray, /
) -> None:
    lower, upper = attrs.get("valid_min"), attrs.get("valid_max")
    valid_range = attrs.get("valid_range")
    if valid_range is not None:
        bounds = np.asarray(valid_range)
        if (
            lower is not None
            or upper is not None
            or bounds.shape != (2,)
            or not _is_real_numeric_dtype(bounds.dtype)
        ):
            raise ValueError(
                "CF valid_range must be two real values without valid_min or valid_max."
            )
        lower, upper = bounds
    endpoints: list[int | float | None] = []
    for key, value in (("valid_min", lower), ("valid_max", upper)):
        arr = np.asarray(value)
        if value is None:
            endpoints.append(None)
        elif (
            arr.size == 1
            and _is_real_numeric_dtype(arr.dtype)
            and np.isfinite(arr.item())
        ):
            # Keep integer bounds exact, including int64 and uint64.
            endpoints.append(arr.item())
        else:
            raise ValueError(f"CF {key} must be a finite real scalar.")
    low, high = endpoints
    if low is not None and high is not None and low > high:
        raise ValueError("CF valid range bounds are reversed.")
    if low is not None:
        masked |= raw < low
    if high is not None:
        masked |= raw > high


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
    """Mask packed values in their source domain, then apply CF unpacking."""
    if not _is_real_numeric_dtype(raw.dtype):
        raise ValueError(f"CF variable {name!r} must have a real numeric dtype.")
    unsigned = attrs.get("_Unsigned")
    if (
        unsigned is not None
        and decode_netcdf_text_attr(unsigned, "_Unsigned").strip().lower() != "false"
    ):
        raise ValueError("CF unsigned packed reinterpretation is not supported.")
    masked = _sentinel_mask(raw, attrs)
    _mask_cf_range(raw, attrs, masked)
    scale_factor = _cf_scalar_float(attrs, "scale_factor")
    add_offset = _cf_scalar_float(attrs, "add_offset")
    unpacked = raw.astype(np.float64, copy=True)
    unpacked[masked] = np.nan
    if scale_factor is not None:
        unpacked *= scale_factor
    if add_offset is not None:
        unpacked += add_offset
    valid = np.isfinite(unpacked)
    return unpacked, valid


@dataclass(frozen=True, slots=True)
class _NetCDF4Attrs(Mapping[str, Any]):
    """Expose logical attributes without decoding unrelated HDF5 values."""

    _attrs: Any

    def __getitem__(self, key: str) -> Any:
        if key in _NETCDF4_BOOKKEEPING_ATTRS:
            raise KeyError(key)
        return self._attrs[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key in self._attrs if key not in _NETCDF4_BOOKKEEPING_ATTRS)

    def __len__(self) -> int:
        return len(self._attrs) - sum(
            key in self._attrs for key in _NETCDF4_BOOKKEEPING_ATTRS
        )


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
        scale_count = len(dim_scale)
        if scale_count > 1:
            raise ValueError(
                f"NetCDF-4 variable {name!r} has multiple dimension scales on axis {axis}."
            )
        if scale_count == 1:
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
        return _is_real_numeric_dtype(np.dtype(var.dtype))

    def variable_dimensions(self, name: str) -> tuple[str, ...]:
        var = self._get_var(name)
        if self.flavor == "netcdf4":
            return _hdf5_variable_dimensions(var, name)
        return tuple(str(dim) for dim in var.dimensions)

    def variable_attrs(self, name: str) -> Mapping[str, Any]:
        var = self._get_var(name)
        return _NetCDF4Attrs(var.attrs) if self.flavor == "netcdf4" else var.attrs

    def text_attr(
        self,
        name: str,
        /,
        *,
        variable: str | None = None,
        required: bool = True,
    ) -> str | None:
        source = self.attrs if variable is None else self.variable_attrs(variable)
        try:
            value = source[name]
        except KeyError:
            if required:
                raise ValueError(
                    f"Required NetCDF attribute {name!r} is absent."
                ) from None
            return None
        return decode_netcdf_text_attr(value, name)

    def read_raw_variable(
        self,
        name: str,
        /,
        *,
        max_elements: int | None = None,
        max_bytes: int | None = None,
    ) -> np.ndarray:
        var = self._get_var(name)
        elem_limit = (
            self._max_elements
            if max_elements is None
            else min(max_elements, self._max_elements)
        )
        byte_limit = (
            self._max_data_bytes
            if max_bytes is None
            else min(max_bytes, self._max_data_bytes)
        )
        dtype = np.dtype(var.dtype)
        if not _is_real_numeric_dtype(dtype):
            raise ValueError(f"NetCDF variable {name!r} is not real numeric.")
        _check_bounds(
            name,
            tuple(int(extent) for extent in var.shape),
            dtype.itemsize,
            max_elements=elem_limit,
            max_bytes=byte_limit,
        )
        if self.flavor == "netcdf4" and var.chunks is not None:
            _check_bounds(
                f"{name} chunk",
                var.chunks,
                dtype.itemsize,
                max_elements=elem_limit,
                max_bytes=byte_limit,
            )
        raw = np.asarray(var[()]) if self.flavor == "netcdf4" else self._handle.read(var)
        return raw.astype(dtype.newbyteorder("="), copy=False)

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
                    _NetCDF4Attrs(handle.attrs),
                    handle,
                    max_elements,
                    max_data_bytes,
                )
        except (OSError, RuntimeError) as error:
            raise ValueError("NetCDF-4/HDF5 resource is invalid.") from error
        return

    resource.stream.seek(0)
    handle = _ClassicNetCDF(resource, max_attributes, max_rank)
    yield NetCDFReader(
        "netcdf3",
        handle.attrs,
        handle,
        max_elements,
        max_data_bytes,
    )


__all__ = [
    "NetCDFFlavor",
    "NetCDFReader",
    "decode_netcdf_text_attr",
    "open_netcdf_resource",
    "unpack_cf_array",
]
