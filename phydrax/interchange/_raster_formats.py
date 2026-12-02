#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast, Literal

import numpy as np

from .._external_resource import (
    BoundedResource,
    open_bounded_resource,
    read_bounded_resource,
    ResourceLimits,
)
from .._resource_archive import admit_zip_resource, ArchiveLimits
from ..units import UnitDefinition
from ._geospatial import GeospatialContract, QualifiedGeospatialGrid
from ._netcdf_core import open_netcdf_resource, unpack_cf_array


class GeospatialFormatDependencyError(RuntimeError):
    """An optional bounded raster/grid decoder is unavailable."""


def _rasterio() -> Any:
    try:
        return cast(Any, import_module("rasterio"))
    except ImportError as error:
        raise GeospatialFormatDependencyError(
            "GeoTIFF decoding requires the optional rasterio runtime; "
            "install phydrax[geo]."
        ) from error


def _xarray() -> Any:
    try:
        return cast(Any, import_module("xarray"))
    except ImportError as error:
        raise GeospatialFormatDependencyError(
            "Consolidated ZIP-Zarr decoding requires xarray; install phydrax[geo]."
        ) from error


def read_geotiff_grid(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    contract: GeospatialContract,
    value_unit: UnitDefinition,
    band: int = 1,
    expected_crs: str,
    name: str = "z",
    value_role: Literal["scalar", "vertical"] = "scalar",
) -> QualifiedGeospatialGrid:
    if contract.registration != "pixel":
        raise ValueError("GeoTIFF raster samples require a pixel-registered contract.")
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    rasterio = _rasterio()
    with rasterio.io.MemoryFile(resource.data) as memory:
        with memory.open(driver="GTiff") as dataset:
            if dataset.count < band or band < 1:
                raise ValueError("Requested GeoTIFF band is absent.")
            if dataset.crs is None:
                raise ValueError(
                    "GeoTIFF has no CRS and cannot be geospatially qualified."
                )
            source_crs = dataset.crs.to_string()
            if source_crs != expected_crs or contract.horizontal_crs != expected_crs:
                raise ValueError(
                    "GeoTIFF CRS does not exactly match the declared contract."
                )
            transform = dataset.transform
            if (
                transform.b != 0
                or transform.d != 0
                or transform.a == 0
                or transform.e == 0
            ):
                raise ValueError(
                    "Qualified GeoTIFF grid requires axis-aligned nondegenerate pixels."
                )
            decoded_nodes = int(
                dataset.height * dataset.width + dataset.height + dataset.width
            )
            attribute_count = len(dataset.tags()) + len(dataset.tags(band))
            if (
                decoded_nodes > limits.max_nodes
                or attribute_count > limits.max_attributes
            ):
                raise ValueError("GeoTIFF decoded grid exceeds its resource limits.")
            values = dataset.read(band, masked=True)
            data = np.asarray(values.data)
            scale, offset = dataset.scales[band - 1], dataset.offsets[band - 1]
            if not (math.isfinite(scale) and math.isfinite(offset)):
                raise ValueError("GeoTIFF band scale and offset must be finite.")
            if scale != 1.0 or offset != 0.0:
                data = data.astype(np.float64) * scale + offset
            valid = ~np.ma.getmaskarray(values) & np.isfinite(data)
            data = np.where(valid, data, 0)
            x = transform.c + (np.arange(dataset.width) + 0.5) * transform.a
            y = transform.f + (np.arange(dataset.height) + 0.5) * transform.e
    return QualifiedGeospatialGrid(
        x,
        y,
        data,
        contract,
        value_unit=value_unit,
        name=name,
        valid=valid,
        value_role=value_role,
        resources=(resource.manifest,),
    )


def _grid_from_dataset(
    dataset: Any,
    *,
    resource: BoundedResource,
    contract: GeospatialContract,
    value_unit: UnitDefinition,
    variable: str,
    x_name: str,
    y_name: str,
    name: str,
    value_role: Literal["scalar", "vertical"],
    limits: ResourceLimits,
) -> QualifiedGeospatialGrid:
    if (
        variable not in dataset
        or x_name not in dataset.coords
        or y_name not in dataset.coords
    ):
        raise ValueError("Declared grid variable or coordinate is absent.")
    values = dataset[variable]
    selected = (values, dataset.coords[x_name], dataset.coords[y_name])
    decoded_nodes = sum(item.size for item in selected)
    attribute_count = len(dataset.attrs) + sum(len(item.attrs) for item in selected)
    if decoded_nodes > limits.max_nodes or attribute_count > limits.max_attributes:
        raise ValueError("Selected grid exceeds resource limits or is not real numeric.")
    if tuple(values.dims) != (y_name, x_name):
        raise ValueError(
            "Grid variable dimensions must be exactly declared (y, x) order."
        )
    for item, dimensions in zip(selected[1:], ((x_name,), (y_name,)), strict=True):
        if tuple(item.dims) != dimensions:
            raise ValueError("Declared grid coordinates must be dimension coordinates.")
    for item in selected:
        chunks = item.encoding.get("chunks")
        if item.dtype.kind not in "iuf" or (
            chunks is not None and math.prod(chunks) > limits.max_nodes
        ):
            raise ValueError(
                "Selected grid chunks exceed resource limits or are not real numeric."
            )
    raw, valid = unpack_cf_array(np.asarray(values.values), values.attrs, variable)
    x_values, x_valid = unpack_cf_array(
        np.asarray(selected[1].values), selected[1].attrs, x_name
    )
    y_values, y_valid = unpack_cf_array(
        np.asarray(selected[2].values), selected[2].attrs, y_name
    )
    if not (x_valid.all() and y_valid.all()):
        raise ValueError("Declared grid coordinates must all be valid.")
    data = np.where(valid, raw, 0)
    return QualifiedGeospatialGrid(
        x_values,
        y_values,
        data,
        contract,
        value_unit=value_unit,
        name=name,
        valid=valid,
        value_role=value_role,
        resources=(resource.manifest,),
    )


def read_cf_netcdf_grid(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    contract: GeospatialContract,
    value_unit: UnitDefinition,
    variable: str,
    x_name: str,
    y_name: str,
    name: str = "z",
    value_role: Literal["scalar", "vertical"] = "scalar",
) -> QualifiedGeospatialGrid:
    selected_names = (variable, x_name, y_name)
    with (
        open_bounded_resource(path, trusted_root=trusted_root, limits=limits) as resource,
        open_netcdf_resource(
            resource,
            max_elements=limits.max_nodes,
            max_data_bytes=limits.max_nodes * 8,
            max_attributes=limits.max_attributes,
        ) as dataset,
    ):
        if any(not dataset.has_variable(item) for item in selected_names):
            raise ValueError("Declared grid variable or coordinate is absent.")
        decoded_nodes = sum(
            math.prod(dataset.variable_shape(item)) for item in selected_names
        )
        attribute_count = len(dataset.attrs) + sum(
            len(dataset.variable_attrs(item)) for item in selected_names
        )
        if (
            decoded_nodes > limits.max_nodes
            or attribute_count > limits.max_attributes
            or any(not dataset.variable_is_real_numeric(item) for item in selected_names)
        ):
            raise ValueError(
                "Selected grid exceeds resource limits or is not real numeric."
            )
        if dataset.variable_dimensions(variable) != (y_name, x_name):
            raise ValueError(
                "Grid variable dimensions must be exactly declared (y, x) order."
            )
        if any(dataset.variable_dimensions(axis) != (axis,) for axis in (x_name, y_name)):
            raise ValueError("Declared grid coordinates must be dimension coordinates.")
        x_values, x_valid = dataset.read_cf_variable(x_name)
        y_values, y_valid = dataset.read_cf_variable(y_name)
        if not (x_valid.all() and y_valid.all()):
            raise ValueError("Declared grid coordinates must all be valid.")
        raw_values, valid = dataset.read_cf_variable(
            variable, max_elements=limits.max_nodes
        )
    data = np.where(valid, raw_values, 0.0)
    return QualifiedGeospatialGrid(
        x_values,
        y_values,
        data,
        contract,
        value_unit=value_unit,
        name=name,
        valid=valid,
        value_role=value_role,
        resources=(resource.manifest,),
    )


def read_consolidated_zip_zarr_grid(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    contract: GeospatialContract,
    value_unit: UnitDefinition,
    variable: str,
    x_name: str,
    y_name: str,
    name: str = "z",
    value_role: Literal["scalar", "vertical"] = "scalar",
) -> QualifiedGeospatialGrid:
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    admit_zip_resource(
        resource,
        limits=ArchiveLimits(
            max_container_bytes=limits.max_bytes,
            max_members=limits.max_nodes + limits.max_attributes,
            max_member_bytes=limits.max_bytes,
            max_total_uncompressed_bytes=limits.max_bytes,
            max_name_bytes=4096,
            max_depth=limits.max_depth,
            max_compression_ratio=1000,
        ),
    )
    xarray = _xarray()
    try:
        zarr = cast(Any, import_module("zarr"))
    except ImportError as error:
        raise GeospatialFormatDependencyError(
            "Consolidated ZIP-Zarr decoding requires the optional zarr runtime; "
            "install phydrax[geo]."
        ) from error
    with TemporaryDirectory(prefix="phydrax-zarr-") as temporary:
        archive = Path(temporary) / "grid.zarr.zip"
        archive.write_bytes(resource.data)
        store = zarr.storage.ZipStore(archive, mode="r")
        try:
            with xarray.open_zarr(
                store,
                consolidated=True,
                chunks=None,
                create_default_indexes=False,
                decode_cf=False,
            ) as dataset:
                return _grid_from_dataset(
                    dataset,
                    resource=resource,
                    contract=contract,
                    value_unit=value_unit,
                    variable=variable,
                    x_name=x_name,
                    y_name=y_name,
                    name=name,
                    value_role=value_role,
                    limits=limits,
                )
        finally:
            store.close()


__all__ = [
    "GeospatialFormatDependencyError",
    "read_cf_netcdf_grid",
    "read_consolidated_zip_zarr_grid",
    "read_geotiff_grid",
]
