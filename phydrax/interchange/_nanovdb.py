#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host-only zero-dependency standard NanoVDB (.nvdb) binary encoder and verifier."""

from __future__ import annotations

import os
import struct
import zlib
from collections.abc import Sequence
from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._meshcore import _codecs as _native_codecs
from .._publication import PublicationMode, PublicationReceipt, publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization.spatial._halo_sparse_blocks import HaloSparseBlockTopologyState
from ..discretization.spatial._morton import morton_decode_integer
from ..discretization.spatial._sdf_subgrid import PreparedQuantizedSubgridSDF
from ..discretization.spatial._voxel import SparseVoxelField
from ..typing import checked, parse


type NanoVDBGridType = Literal["float32", "float64", "vec3f"]
type NanoVDBGridClass = Literal[
    "unknown", "level-set", "fog-volume", "staggered", "voxel-volume"
]
type NanoVDBChecksumMode = Literal["none", "partial", "full"]

NANOVDB_MAGIC_NUMBER: int = 0x304244566F6E614E  # "NanoVDB0" little-endian
NANOVDB_VERSION_MAJOR: int = 32
NANOVDB_VERSION_MINOR: int = 6
NANOVDB_VERSION_PATCH: int = 0
NANOVDB_VERSION: int = (
    (NANOVDB_VERSION_MAJOR << 21) | (NANOVDB_VERSION_MINOR << 10) | NANOVDB_VERSION_PATCH
)
NANOVDB_CODEC_NONE: int = 0
NANOVDB_ALIGNMENT: int = 32
NANOVDB_FILE_HEADER_SIZE: int = 16
NANOVDB_FILE_METADATA_SIZE: int = 176
NANOVDB_GRID_DATA_SIZE: int = 672
NANOVDB_TREE_DATA_SIZE: int = 64

_GRID_FLAG_HAS_MIN_MAX: int = 1 << 1
_GRID_FLAG_HAS_BBOX: int = 1 << 2
_GRID_FLAG_HAS_AVERAGE: int = 1 << 3
_GRID_FLAG_HAS_STD_DEVIATION: int = 1 << 4
_GRID_FLAG_IS_BREADTH_FIRST: int = 1 << 5
_DEFAULT_GRID_FLAGS: int = (
    _GRID_FLAG_HAS_MIN_MAX
    | _GRID_FLAG_HAS_BBOX
    | _GRID_FLAG_HAS_AVERAGE
    | _GRID_FLAG_HAS_STD_DEVIATION
    | _GRID_FLAG_IS_BREADTH_FIRST
)

# 5-4-3 VDB hierarchy dimensions
_LEAF_LOG2: int = 3
_LOWER_LOG2: int = 4
_UPPER_LOG2: int = 5
_LEAF_DIM: int = 1 << _LEAF_LOG2  # 8
_LOWER_DIM: int = 1 << _LOWER_LOG2  # 16
_UPPER_DIM: int = 1 << _UPPER_LOG2  # 32
_LEAF_TOTAL: int = _LEAF_DIM**3  # 512
_LOWER_TOTAL: int = _LOWER_DIM**3  # 4096
_UPPER_TOTAL: int = _UPPER_DIM**3  # 32768
_LOWER_SHIFT: int = _LEAF_LOG2  # 3
_UPPER_SHIFT: int = _LEAF_LOG2 + _LOWER_LOG2  # 7
_ROOT_SHIFT: int = _LEAF_LOG2 + _LOWER_LOG2 + _UPPER_LOG2  # 12
_INT32_MIN: int = -(2**31)
_INT32_MAX: int = 2**31 - 1


def _align32(size: int, /) -> int:
    return (size + (NANOVDB_ALIGNMENT - 1)) & ~(NANOVDB_ALIGNMENT - 1)


def _fnv1a_64(data: bytes, /) -> int:
    h = 14695981039346656037
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _grid_type_code(grid_type: NanoVDBGridType, /) -> int:
    match grid_type:
        case "float32":
            return 1
        case "float64":
            return 2
        case "vec3f":
            return 6
        case unreachable:
            assert_never(unreachable)


def _grid_type_from_code(code: int, /) -> NanoVDBGridType:
    if code == 1:
        return "float32"
    if code == 2:
        return "float64"
    if code == 6:
        return "vec3f"
    raise ValueError(f"Unsupported NanoVDB grid type code {code}.")


def _grid_class_code(grid_class: NanoVDBGridClass, /) -> int:
    match grid_class:
        case "unknown":
            return 0
        case "level-set":
            return 1
        case "fog-volume":
            return 2
        case "staggered":
            return 3
        case "voxel-volume":
            return 7
        case unreachable:
            assert_never(unreachable)


def _grid_class_from_code(code: int, /) -> NanoVDBGridClass:
    if code == 0:
        return "unknown"
    if code == 1:
        return "level-set"
    if code == 2:
        return "fog-volume"
    if code == 3:
        return "staggered"
    if code == 7:
        return "voxel-volume"
    raise ValueError(f"Unsupported NanoVDB grid class code {code}.")


def _coord_to_root_key(x: int, y: int, z: int, /) -> int:
    """Standard NanoVDB 64-bit RootTile key from aligned 4096-voxel tile origin."""
    mask21 = (1 << 21) - 1
    kx = (x >> _ROOT_SHIFT) & mask21
    ky = (y >> _ROOT_SHIFT) & mask21
    kz = (z >> _ROOT_SHIFT) & mask21
    return (kx << 42) | (ky << 21) | kz


def _value_layout(
    grid_type: NanoVDBGridType, /
) -> tuple[np.dtype[np.floating], int, int, int, int]:
    """Return ``(numpy_dtype, channels, root_header_bytes, internal_stats_bytes, leaf_stats_bytes)``."""
    match grid_type:
        case "float32":
            # RootData<float>: 24(bbox)+4(table)+20(bg,min,max,avg,std)=48 -> 64
            # InternalData stats: 16 -> 32; LeafData stats: 16 (total header 96)
            return np.dtype("<f4"), 1, 64, 32, 16
        case "float64":
            # RootData<double>: 24+4+4pad+40=72 -> 96
            # InternalData stats: 32; LeafData stats: 32 + 16pad = 48 (total header 128)
            return np.dtype("<f8"), 1, 96, 32, 48
        case "vec3f":
            # RootData<Vec3f>: 24+4+12+12+12+4+4=72 -> 96
            # InternalData stats: 12+12+4+4=32; LeafData stats: 32 + 16pad = 48 (total header 128)
            return np.dtype("<f4"), 3, 96, 32, 48
        case unreachable:
            assert_never(unreachable)


def _normalize_background(
    value: float | Sequence[float],
    grid_type: NanoVDBGridType,
    /,
) -> tuple[float, ...]:
    _, channels, _, _, _ = _value_layout(grid_type)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        vals = tuple(float(v) for v in value)
        if len(vals) == 1 and channels == 3:
            vals = (vals[0], vals[0], vals[0])
        if len(vals) != channels:
            raise ValueError(
                f"background_value must have {channels} component(s) for {grid_type}."
            )
    else:
        scalar = float(value)
        vals = (scalar,) * channels
    if any(not isfinite(v) for v in vals):
        raise ValueError("background_value entries must be finite.")
    return vals


def _normalize_vec3(
    values: Sequence[float] | ArrayLike, name: str, *, positive: bool
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-element sequence.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} entries must be strictly positive.")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@final
class NanoVDBExportPolicy(StrictModule, NonTrainableState):
    """Host-only configuration for NanoVDB binary serialization and publication."""

    grid_type: NanoVDBGridType = eqx.field(static=True)
    grid_class: NanoVDBGridClass = eqx.field(static=True)
    prune_leaves: bool = eqx.field(static=True)
    prune_tolerance: float = eqx.field(static=True)
    checksum_mode: NanoVDBChecksumMode = eqx.field(static=True)
    maximum_bytes: int = eqx.field(static=True)
    publication_mode: PublicationMode = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        grid_type: NanoVDBGridType = "float32",
        grid_class: NanoVDBGridClass = "fog-volume",
        prune_leaves: bool = True,
        prune_tolerance: float = 0.0,
        checksum_mode: NanoVDBChecksumMode = "full",
        maximum_bytes: int = 256 * 1024 * 1024,
        publication_mode: PublicationMode = "exclusive",
    ) -> None:
        g_type = parse(grid_type, NanoVDBGridType, "grid_type")
        g_class = parse(grid_class, NanoVDBGridClass, "grid_class")
        chk = parse(checksum_mode, NanoVDBChecksumMode, "checksum_mode")
        pub = parse(publication_mode, PublicationMode, "publication_mode")
        if not isinstance(prune_leaves, bool):
            raise TypeError("prune_leaves must be a bool.")
        tol = float(prune_tolerance)
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("prune_tolerance must be finite and nonnegative.")
        if (
            isinstance(maximum_bytes, bool)
            or not isinstance(maximum_bytes, int)
            or maximum_bytes <= 0
        ):
            raise ValueError("maximum_bytes must be a positive integer.")
        self.grid_type = g_type
        self.grid_class = g_class
        self.prune_leaves = prune_leaves
        self.prune_tolerance = tol
        self.checksum_mode = chk
        self.maximum_bytes = maximum_bytes
        self.publication_mode = pub
        self.policy_id = canonical_fingerprint(
            {
                "kind": "nanovdb-export-policy",
                "grid_type": g_type,
                "grid_class": g_class,
                "prune_leaves": prune_leaves,
                "prune_tolerance": tol,
                "checksum_mode": chk,
                "maximum_bytes": maximum_bytes,
                "publication_mode": pub,
            }
        )


@final
class NanoVDBGridSpec(StrictModule, NonTrainableState):
    """Host-only canonical sparse-voxel payload ready for NanoVDB binary encoding."""

    active_coordinates: np.ndarray
    active_values: np.ndarray
    name: str = eqx.field(static=True)
    grid_type: NanoVDBGridType = eqx.field(static=True)
    grid_class: NanoVDBGridClass = eqx.field(static=True)
    voxel_size: tuple[float, float, float] = eqx.field(static=True)
    origin: tuple[float, float, float] = eqx.field(static=True)
    background_value: tuple[float, ...] = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        active_coordinates: ArrayLike,
        active_values: ArrayLike,
        /,
        *,
        grid_type: NanoVDBGridType = "float32",
        grid_class: NanoVDBGridClass = "fog-volume",
        voxel_size: Sequence[float] = (1.0, 1.0, 1.0),
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        background_value: float | Sequence[float] = 0.0,
    ) -> None:
        clean_name = str(name).strip()
        if not clean_name or len(clean_name.encode("utf-8")) > 255:
            raise ValueError("NanoVDB grid name must be 1..255 UTF-8 bytes.")
        g_type = parse(grid_type, NanoVDBGridType, "grid_type")
        g_class = parse(grid_class, NanoVDBGridClass, "grid_class")
        vsize = _normalize_vec3(voxel_size, "voxel_size", positive=True)
        orig = _normalize_vec3(origin, "origin", positive=False)
        bg = _normalize_background(background_value, g_type)

        coords = np.ascontiguousarray(active_coordinates, dtype=np.int32)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("active_coordinates must have shape (count, 3).")
        if coords.shape[0] > 1:
            order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
            ordered = coords[order]
            if bool(np.any(np.all(ordered[1:] == ordered[:-1], axis=1))):
                raise ValueError(
                    "active_coordinates must not contain duplicate voxel coordinates."
                )
        np_dtype, channels, _, _, _ = _value_layout(g_type)
        vals = np.asarray(active_values, dtype=np_dtype)
        expected_val_shape = (
            (coords.shape[0],) if channels == 1 else (coords.shape[0], channels)
        )
        if vals.shape != expected_val_shape:
            raise ValueError(
                f"active_values must have shape {expected_val_shape}; got {vals.shape}."
            )
        if vals.size > 0 and not np.all(np.isfinite(vals)):
            raise ValueError("active_values must contain only finite values.")

        self.active_coordinates = coords
        self.active_values = np.ascontiguousarray(vals, dtype=np_dtype)
        self.name = clean_name
        self.grid_type = g_type
        self.grid_class = g_class
        self.voxel_size = vsize
        self.origin = orig
        self.background_value = bg
        self.spec_id = canonical_fingerprint(
            {
                "kind": "nanovdb-grid-spec",
                "name": clean_name,
                "grid_type": g_type,
                "grid_class": g_class,
                "voxel_size": list(vsize),
                "origin": list(orig),
                "background_value": list(bg),
                "payload": array_tree_fingerprint(
                    {"coords": self.active_coordinates, "values": self.active_values}
                ),
            }
        )


@final
class NanoVDBHeaderInfo(StrictModule, NonTrainableState):
    """Decoded and verified NanoVDB file, grid, and tree header summary."""

    magic: int = eqx.field(static=True)
    version: tuple[int, int, int] = eqx.field(static=True)
    grid_count: int = eqx.field(static=True)
    codec: int = eqx.field(static=True)
    grid_name: str = eqx.field(static=True)
    grid_type: NanoVDBGridType = eqx.field(static=True)
    grid_class: NanoVDBGridClass = eqx.field(static=True)
    grid_size: int = eqx.field(static=True)
    file_size: int = eqx.field(static=True)
    voxel_count: int = eqx.field(static=True)
    leaf_count: int = eqx.field(static=True)
    lower_count: int = eqx.field(static=True)
    upper_count: int = eqx.field(static=True)
    root_tile_count: int = eqx.field(static=True)
    voxel_size: tuple[float, float, float] = eqx.field(static=True)
    origin: tuple[float, float, float] = eqx.field(static=True)
    index_bbox_min: tuple[int, int, int] = eqx.field(static=True)
    index_bbox_max: tuple[int, int, int] = eqx.field(static=True)
    world_bbox_min: tuple[float, float, float] = eqx.field(static=True)
    world_bbox_max: tuple[float, float, float] = eqx.field(static=True)
    checksum: int = eqx.field(static=True)
    checksum_valid: bool = eqx.field(static=True)
    grid_buffer_offset: int = eqx.field(static=True)


# ---------------------------------------------------------------------------
# Source Adapters -> NanoVDBGridSpec
# ---------------------------------------------------------------------------


def _prune_voxels(
    coords: np.ndarray,
    values: np.ndarray,
    background: tuple[float, ...],
    tolerance: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    if coords.shape[0] == 0:
        return coords, values
    if values.ndim == 1:
        diff = np.abs(values.astype(np.float64) - background[0])
    else:
        bg_arr = np.asarray(background, dtype=np.float64)[None, :]
        diff = np.max(np.abs(values.astype(np.float64) - bg_arr), axis=-1)
    keep = diff > tolerance
    return coords[keep], values[keep]


@checked
def grid_spec_from_halo_blocks(
    state: HaloSparseBlockTopologyState,
    interior_values: ArrayLike,
    /,
    *,
    name: str = "density",
    grid_type: NanoVDBGridType = "float32",
    grid_class: NanoVDBGridClass = "fog-volume",
    background_value: float | Sequence[float] = 0.0,
    prune_leaves: bool = True,
    prune_tolerance: float = 0.0,
) -> NanoVDBGridSpec:
    """Extract active voxels from ``HaloSparseBlockTopologyState`` into a ``NanoVDBGridSpec``."""
    g_type = parse(grid_type, NanoVDBGridType, "grid_type")
    g_class = parse(grid_class, NanoVDBGridClass, "grid_class")
    np_dtype, channels, _, _, _ = _value_layout(g_type)
    bg = _normalize_background(background_value, g_type)

    vals_host = np.asarray(interior_values, dtype=np_dtype)
    expected_prefix = (state.plan.block_capacity,) + state.plan.block_shape
    expected_shape = expected_prefix if channels == 1 else expected_prefix + (channels,)
    if vals_host.shape != expected_shape:
        raise ValueError(
            f"interior_values must have shape {expected_shape}; got {vals_host.shape}."
        )
    active_blocks = np.asarray(state.block_active, dtype=np.bool_)
    block_coords = np.asarray(state.block_coordinates, dtype=np.int32)[active_blocks]
    active_vals = vals_host[active_blocks]
    bx, by, bz = state.plan.block_shape
    if block_coords.shape[0] == 0:
        coords_out = np.zeros((0, 3), dtype=np.int32)
        vals_out = np.zeros((0,) if channels == 1 else (0, channels), dtype=np_dtype)
    else:
        lx, ly, lz = np.meshgrid(
            np.arange(bx, dtype=np.int32),
            np.arange(by, dtype=np.int32),
            np.arange(bz, dtype=np.int32),
            indexing="ij",
        )
        local_ijk = np.stack((lx, ly, lz), axis=-1).reshape((-1, 3))
        block_origins = block_coords * np.asarray((bx, by, bz), dtype=np.int32)[None, :]
        coords_out = (block_origins[:, None, :] + local_ijk[None, :, :]).reshape((-1, 3))
        vals_out = active_vals.reshape((-1,) if channels == 1 else (-1, channels))
        if prune_leaves:
            coords_out, vals_out = _prune_voxels(
                coords_out, vals_out, bg, prune_tolerance
            )

    spacing = np.asarray(state.plan.voxel_spacing(), dtype=np.float64)
    lower = np.asarray(state.plan.domain_lower(), dtype=np.float64)
    origin = lower + 0.5 * spacing
    return NanoVDBGridSpec(
        name,
        coords_out,
        vals_out,
        grid_type=g_type,
        grid_class=g_class,
        voxel_size=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        background_value=bg,
    )


@checked
def grid_spec_from_sparse_voxel_field(
    field: SparseVoxelField,
    /,
    *,
    name: str = "density",
    grid_type: NanoVDBGridType = "float32",
    grid_class: NanoVDBGridClass = "fog-volume",
    prune_leaves: bool = True,
    prune_tolerance: float = 0.0,
) -> NanoVDBGridSpec:
    """Extract active 3D voxels from ``SparseVoxelField`` into a ``NanoVDBGridSpec``."""
    grid = field.grid
    if grid.dimension != 3:
        raise ValueError("NanoVDB export requires a 3D SparseVoxelField.")
    g_type = parse(grid_type, NanoVDBGridType, "grid_type")
    g_class = parse(grid_class, NanoVDBGridClass, "grid_class")
    np_dtype, channels, _, _, _ = _value_layout(g_type)

    bg_raw = np.asarray(field.background_value, dtype=np.float64)
    bg_arg: float | Sequence[float] = (
        float(bg_raw.item())
        if bg_raw.ndim == 0
        else tuple(float(x) for x in bg_raw.reshape(-1))
    )
    bg = _normalize_background(bg_arg, g_type)

    vals_host = np.asarray(field.values, dtype=np_dtype)
    expected_tail = () if channels == 1 else (channels,)
    if vals_host.shape[2:] != expected_tail:
        raise ValueError(
            f"SparseVoxelField trailing shape {vals_host.shape[2:]} does not match "
            f"grid_type {g_type!r}."
        )
    voxel_active = np.asarray(grid.voxel_active, dtype=np.bool_)
    brick_active = np.asarray(grid.brick_groups.group_active, dtype=np.bool_)
    if grid.brick_depth == 0:
        brick_coords = np.zeros((grid.brick_capacity, 3), dtype=np.int32)
    else:
        brick_coords = np.asarray(
            morton_decode_integer(grid.brick_groups.group_keys, 3, grid.brick_depth),
            dtype=np.int32,
        )
    b = grid.brick_size
    lx, ly, lz = np.meshgrid(
        np.arange(b, dtype=np.int32),
        np.arange(b, dtype=np.int32),
        np.arange(b, dtype=np.int32),
        indexing="ij",
    )
    local_ijk = np.stack((lx, ly, lz), axis=-1).reshape((-1, 3))
    all_ijk = (brick_coords[:, None, :] * b + local_ijk[None, :, :]).reshape((-1, 3))
    mask = (voxel_active & brick_active[:, None]).reshape((-1,))
    coords_out = all_ijk[mask]
    vals_out = vals_host.reshape((-1,) + expected_tail)[mask]
    if prune_leaves:
        coords_out, vals_out = _prune_voxels(coords_out, vals_out, bg, prune_tolerance)

    lower = np.asarray(grid.address_plan.lower, dtype=np.float64)
    upper = np.asarray(grid.address_plan.upper, dtype=np.float64)
    spacing = (upper - lower) / float(grid.address_plan.resolution)
    origin = lower + 0.5 * spacing
    return NanoVDBGridSpec(
        name,
        coords_out,
        vals_out,
        grid_type=g_type,
        grid_class=g_class,
        voxel_size=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        background_value=bg,
    )


@checked
def grid_spec_from_quantized_subgrid_sdf(
    sdf: PreparedQuantizedSubgridSDF,
    /,
    *,
    name: str = "sdf",
    grid_type: NanoVDBGridType = "float32",
    grid_class: NanoVDBGridClass = "level-set",
    background_value: float | None = None,
    prune_leaves: bool = True,
    prune_tolerance: float = 0.0,
) -> NanoVDBGridSpec:
    """Dequantize active narrow-band subgrids of ``PreparedQuantizedSubgridSDF``."""
    g_type = parse(grid_type, NanoVDBGridType, "grid_type")
    g_class = parse(grid_class, NanoVDBGridClass, "grid_class")
    np_dtype, channels, _, _, _ = _value_layout(g_type)
    if channels != 1:
        raise ValueError(
            "PreparedQuantizedSubgridSDF export requires a scalar grid_type "
            "('float32' or 'float64')."
        )
    if background_value is not None:
        bg_scalar = float(background_value)
    elif sdf.plan.narrow_band_thickness is not None:
        bg_scalar = float(sdf.plan.narrow_band_thickness)
    else:
        span = np.asarray(sdf.upper_bound, dtype=np.float64) - np.asarray(
            sdf.lower_bound, dtype=np.float64
        )
        bg_scalar = float(
            max(
                sdf.plan.narrow_band_relative * float(np.linalg.norm(span)),
                abs(sdf.evidence.subgrid_max_value),
            )
        )
    bg = _normalize_background(bg_scalar, g_type)

    indir = np.asarray(sdf.indirection_table, dtype=np.int32)
    atlas = np.asarray(sdf.subgrid_atlas)
    subgrid_size = sdf.subgrid_size
    local_dim = subgrid_size + 1
    fine_nodes = (
        sdf.coarse_dims[0] * subgrid_size + 1,
        sdf.coarse_dims[1] * subgrid_size + 1,
        sdf.coarse_dims[2] * subgrid_size + 1,
    )
    active_cells = np.argwhere(indir >= 0)
    if active_cells.shape[0] == 0:
        coords_out = np.empty((0, 3), dtype=np.int32)
        vals_out = np.empty((0,), dtype=np_dtype)
    else:
        slots = indir[active_cells[:, 0], active_cells[:, 1], active_cells[:, 2]]
        selected_atlas = atlas[slots]
        match sdf.quantization:
            case "float32":
                dequant = selected_atlas.astype(np.float64)
            case "uint8" | "uint16":
                scale = float(np.asarray(sdf.subgrid_scale, dtype=np.float64))
                offset = float(np.asarray(sdf.subgrid_min_value, dtype=np.float64))
                dequant = selected_atlas.astype(np.float64) * scale + offset
            case unreachable:
                assert_never(unreachable)
        lx, ly, lz = np.meshgrid(
            np.arange(local_dim, dtype=np.int32),
            np.arange(local_dim, dtype=np.int32),
            np.arange(local_dim, dtype=np.int32),
            indexing="ij",
        )
        local_ijk = np.stack((lx, ly, lz), axis=-1).reshape((-1, 3))
        all_ijk = (
            active_cells[:, None, :].astype(np.int32) * subgrid_size
            + local_ijk[None, :, :]
        ).reshape((-1, 3))
        all_vals = dequant.reshape((-1,))
        # Deduplicate shared duplicated-boundary nodes across adjacent active coarse cells.
        flat_keys = (
            all_ijk[:, 0].astype(np.int64) * (fine_nodes[1] * fine_nodes[2])
            + all_ijk[:, 1].astype(np.int64) * fine_nodes[2]
            + all_ijk[:, 2].astype(np.int64)
        )
        _, unique_idx = np.unique(flat_keys, return_index=True)
        coords_out = all_ijk[unique_idx]
        vals_out = all_vals[unique_idx].astype(np_dtype)
        if prune_leaves:
            coords_out, vals_out = _prune_voxels(
                coords_out, vals_out, bg, prune_tolerance
            )

    vsize = _normalize_vec3(
        np.asarray(sdf.fine_spacing, dtype=np.float64), "fine_spacing", positive=True
    )
    orig = _normalize_vec3(
        np.asarray(sdf.lower_bound, dtype=np.float64), "lower_bound", positive=False
    )
    return NanoVDBGridSpec(
        name,
        coords_out,
        vals_out,
        grid_type=g_type,
        grid_class=g_class,
        voxel_size=vsize,
        origin=orig,
        background_value=bg,
    )


def _resolve_grid_spec(
    source: (
        NanoVDBGridSpec
        | HaloSparseBlockTopologyState
        | SparseVoxelField
        | PreparedQuantizedSubgridSDF
    ),
    policy: NanoVDBExportPolicy,
    /,
    *,
    name: str,
    values: ArrayLike | None,
    background_value: float | Sequence[float] | None,
) -> NanoVDBGridSpec:
    if isinstance(source, NanoVDBGridSpec):
        if policy.prune_leaves:
            coords, vals = _prune_voxels(
                source.active_coordinates,
                source.active_values,
                source.background_value,
                policy.prune_tolerance,
            )
            return NanoVDBGridSpec(
                source.name,
                coords,
                vals,
                grid_type=source.grid_type,
                grid_class=source.grid_class,
                voxel_size=source.voxel_size,
                origin=source.origin,
                background_value=source.background_value,
            )
        return source
    if isinstance(source, HaloSparseBlockTopologyState):
        if values is None:
            raise ValueError(
                "values must be provided when encoding HaloSparseBlockTopologyState."
            )
        return grid_spec_from_halo_blocks(
            source,
            values,
            name=name,
            grid_type=policy.grid_type,
            grid_class=policy.grid_class,
            background_value=0.0 if background_value is None else background_value,
            prune_leaves=policy.prune_leaves,
            prune_tolerance=policy.prune_tolerance,
        )
    if isinstance(source, SparseVoxelField):
        return grid_spec_from_sparse_voxel_field(
            source,
            name=name,
            grid_type=policy.grid_type,
            grid_class=policy.grid_class,
            prune_leaves=policy.prune_leaves,
            prune_tolerance=policy.prune_tolerance,
        )
    if isinstance(source, PreparedQuantizedSubgridSDF):
        bg_sdf: float | None = None
        if background_value is not None:
            if isinstance(background_value, Sequence) and not isinstance(
                background_value, (str, bytes)
            ):
                raise ValueError(
                    "background_value must be a scalar float for PreparedQuantizedSubgridSDF."
                )
            bg_sdf = float(background_value)
        return grid_spec_from_quantized_subgrid_sdf(
            source,
            name=name,
            grid_type=policy.grid_type,
            grid_class=policy.grid_class,
            background_value=bg_sdf,
            prune_leaves=policy.prune_leaves,
            prune_tolerance=policy.prune_tolerance,
        )
    raise TypeError(
        "source must be NanoVDBGridSpec, HaloSparseBlockTopologyState, "
        "SparseVoxelField, or PreparedQuantizedSubgridSDF."
    )


# ---------------------------------------------------------------------------
# 5-4-3 Binary Tree Construction & Serialization
# ---------------------------------------------------------------------------


def _pack_stats(
    values: np.ndarray,
    grid_type: NanoVDBGridType,
    pad_bytes: int,
    /,
) -> bytes:
    """Pack ``(min, max, avg, std)`` statistics for a node, padded to ``pad_bytes``."""
    if values.size == 0:
        return b"\x00" * pad_bytes
    match grid_type:
        case "float32":
            vmin = float(np.min(values))
            vmax = float(np.max(values))
            vavg = float(np.mean(values, dtype=np.float64))
            vstd = float(np.std(values, dtype=np.float64))
            raw = struct.pack("<ffff", vmin, vmax, vavg, vstd)
        case "float64":
            vmin = float(np.min(values))
            vmax = float(np.max(values))
            vavg = float(np.mean(values, dtype=np.float64))
            vstd = float(np.std(values, dtype=np.float64))
            raw = struct.pack("<dddd", vmin, vmax, vavg, vstd)
        case "vec3f":
            mags = np.linalg.norm(values.astype(np.float64), axis=-1)
            vmin_v = np.min(values, axis=0)
            vmax_v = np.max(values, axis=0)
            vavg = float(np.mean(mags))
            vstd = float(np.std(mags))
            raw = struct.pack(
                "<ffffffff",
                float(vmin_v[0]),
                float(vmin_v[1]),
                float(vmin_v[2]),
                float(vmax_v[0]),
                float(vmax_v[1]),
                float(vmax_v[2]),
                vavg,
                vstd,
            )
        case unreachable:
            assert_never(unreachable)
    return raw + b"\x00" * (pad_bytes - len(raw))


def _pack_map(
    voxel_size: tuple[float, float, float], origin: tuple[float, float, float], /
) -> bytes:
    """Pack NanoVDB 264-byte affine ``Map`` struct."""
    sx, sy, sz = voxel_size
    ox, oy, oz = origin
    mat_d = (sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, sz)
    inv_d = (1.0 / sx, 0.0, 0.0, 0.0, 1.0 / sy, 0.0, 0.0, 0.0, 1.0 / sz)
    vec_d = (ox, oy, oz)
    return struct.pack(
        "<9f9f3ff9d9d3dd",
        *mat_d,
        *inv_d,
        *vec_d,
        0.0,
        *mat_d,
        *inv_d,
        *vec_d,
        0.0,
    )


def _pack_root_header(
    bbox_min: tuple[int, int, int],
    bbox_max: tuple[int, int, int],
    table_size: int,
    background: tuple[float, ...],
    all_values: np.ndarray,
    grid_type: NanoVDBGridType,
    /,
) -> bytes:
    _, _, root_hdr_bytes, _, _ = _value_layout(grid_type)
    prefix = struct.pack(
        "<6iI",
        bbox_min[0],
        bbox_min[1],
        bbox_min[2],
        bbox_max[0],
        bbox_max[1],
        bbox_max[2],
        table_size,
    )
    match grid_type:
        case "float32":
            bg_bytes = struct.pack("<f", background[0])
            stats = _pack_stats(all_values, grid_type, 16)
            raw = prefix + bg_bytes + stats
        case "float64":
            bg_bytes = b"\x00\x00\x00\x00" + struct.pack("<d", background[0])
            stats = _pack_stats(all_values, grid_type, 32)
            raw = prefix + bg_bytes + stats
        case "vec3f":
            bg_bytes = struct.pack("<fff", background[0], background[1], background[2])
            stats = _pack_stats(all_values, grid_type, 32)
            raw = prefix + bg_bytes + stats
        case unreachable:
            assert_never(unreachable)
    return raw + b"\x00" * (root_hdr_bytes - len(raw))


def _pack_root_tile(
    key: int,
    child_offset: int,
    background: tuple[float, ...],
    grid_type: NanoVDBGridType,
    /,
) -> bytes:
    """Pack one 32-byte ``RootTile<T>`` pointing to an Upper internal child."""
    match grid_type:
        case "float32":
            return struct.pack("<QqIf8x", key, child_offset, 0, background[0])
        case "float64":
            return struct.pack("<QqI4xd", key, child_offset, 0, background[0])
        case "vec3f":
            return struct.pack(
                "<QqIfff",
                key,
                child_offset,
                0,
                background[0],
                background[1],
                background[2],
            )
        case unreachable:
            assert_never(unreachable)


def _pack_internal_node(
    log2dim: int,
    bbox_min: tuple[int, int, int],
    bbox_max: tuple[int, int, int],
    child_offsets: dict[int, int],
    node_values: np.ndarray,
    background: tuple[float, ...],
    grid_type: NanoVDBGridType,
    /,
) -> bytes:
    """Pack one 32-byte-aligned Upper (log2=5) or Lower (log2=4) internal node."""
    total = (1 << log2dim) ** 3
    mask_words = total // 64
    _, _, _, stats_bytes, _ = _value_layout(grid_type)
    value_mask = np.zeros((mask_words,), dtype="<u8")
    child_mask = np.zeros((mask_words,), dtype="<u8")
    tile_stride = 16 if grid_type == "vec3f" else 8
    table_buf = bytearray(total * tile_stride)

    # Pre-fill inactive tiles with background value
    if grid_type == "float32":
        bg_tile = struct.pack("<f4x", background[0])
    elif grid_type == "float64":
        bg_tile = struct.pack("<d", background[0])
    else:
        bg_tile = struct.pack("<fff4x", background[0], background[1], background[2])
    if any(v != 0.0 for v in background):
        table_buf[:] = bg_tile * total

    for local_idx, rel_offset in child_offsets.items():
        word = local_idx >> 6
        bit = local_idx & 63
        child_mask[word] |= np.uint64(1 << bit)
        pos = local_idx * tile_stride
        struct.pack_into("<q", table_buf, pos, rel_offset)

    header = struct.pack(
        "<6iQ",
        bbox_min[0],
        bbox_min[1],
        bbox_min[2],
        bbox_max[0],
        bbox_max[1],
        bbox_max[2],
        0,
    )
    stats = _pack_stats(node_values, grid_type, stats_bytes)
    payload = (
        header + value_mask.tobytes() + child_mask.tobytes() + stats + bytes(table_buf)
    )
    pad = _align32(len(payload)) - len(payload)
    return payload + (b"\x00" * pad)


def _pack_leaf_node(
    leaf_origin: tuple[int, int, int],
    local_coords: np.ndarray,
    local_values: np.ndarray,
    background: tuple[float, ...],
    grid_type: NanoVDBGridType,
    /,
) -> bytes:
    """Pack one 32-byte-aligned 8x8x8 ``LeafData<T>`` node."""
    np_dtype, channels, _, _, leaf_stats_bytes = _value_layout(grid_type)
    lx = local_coords[:, 0]
    ly = local_coords[:, 1]
    lz = local_coords[:, 2]
    dx = int(np.max(lx) - np.min(lx))
    dy = int(np.max(ly) - np.min(ly))
    dz = int(np.max(lz) - np.min(lz))
    bbox_min = (
        leaf_origin[0] + int(np.min(lx)),
        leaf_origin[1] + int(np.min(ly)),
        leaf_origin[2] + int(np.min(lz)),
    )
    linear = (lx << 6) | (ly << 3) | lz
    value_mask = np.zeros((8,), dtype="<u8")
    for idx in linear:
        i = int(idx)
        value_mask[i >> 6] |= np.uint64(1 << (i & 63))

    if channels == 1:
        voxels = np.full((_LEAF_TOTAL,), background[0], dtype=np_dtype)
    else:
        voxels = np.broadcast_to(
            np.asarray(background, dtype=np_dtype)[None, :], (_LEAF_TOTAL, channels)
        ).copy()
    voxels[linear] = local_values

    header = struct.pack(
        "<3i4B",
        bbox_min[0],
        bbox_min[1],
        bbox_min[2],
        dx,
        dy,
        dz,
        0,
    )
    stats = _pack_stats(local_values, grid_type, leaf_stats_bytes)
    payload = header + value_mask.tobytes() + stats + voxels.tobytes()
    pad = _align32(len(payload)) - len(payload)
    return payload + (b"\x00" * pad)


def _group_543_hierarchy(
    coords: np.ndarray,
    values: np.ndarray,
    /,
) -> tuple[
    list[tuple[int, int, int]],
    dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
    list[tuple[int, int, int]],
    dict[tuple[int, int, int], list[tuple[int, int, int]]],
    list[tuple[int, int, int]],
    dict[tuple[int, int, int], list[tuple[int, int, int]]],
    list[tuple[int, int, int]],
    dict[tuple[int, int, int], list[tuple[int, int, int]]],
]:
    """Group active voxel coordinates into sorted canonical 5-4-3 VDB tree origins."""
    if coords.shape[0] == 0:
        return [], {}, [], {}, [], {}, [], {}
    leaf_origins_arr = (coords >> _LEAF_LOG2) << _LEAF_LOG2
    leaf_map: dict[tuple[int, int, int], list[int]] = {}
    for idx in range(coords.shape[0]):
        key = (
            int(leaf_origins_arr[idx, 0]),
            int(leaf_origins_arr[idx, 1]),
            int(leaf_origins_arr[idx, 2]),
        )
        leaf_map.setdefault(key, []).append(idx)

    leaf_keys = sorted(leaf_map.keys())
    leaf_data: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    lower_children: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for lk in leaf_keys:
        indices = np.asarray(leaf_map[lk], dtype=np.int64)
        local_xyz = (coords[indices] & (_LEAF_DIM - 1)).astype(np.int32)
        leaf_data[lk] = (local_xyz, values[indices])
        lower_key = (
            (lk[0] >> _UPPER_SHIFT) << _UPPER_SHIFT,
            (lk[1] >> _UPPER_SHIFT) << _UPPER_SHIFT,
            (lk[2] >> _UPPER_SHIFT) << _UPPER_SHIFT,
        )
        lower_children.setdefault(lower_key, []).append(lk)

    lower_keys = sorted(lower_children.keys())
    upper_children: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for lo_k in lower_keys:
        upper_key = (
            (lo_k[0] >> _ROOT_SHIFT) << _ROOT_SHIFT,
            (lo_k[1] >> _ROOT_SHIFT) << _ROOT_SHIFT,
            (lo_k[2] >> _ROOT_SHIFT) << _ROOT_SHIFT,
        )
        upper_children.setdefault(upper_key, []).append(lo_k)

    upper_keys = sorted(
        upper_children.keys(),
        key=lambda k: _coord_to_root_key(k[0], k[1], k[2]),
    )
    root_children: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {
        uk: [uk] for uk in upper_keys
    }
    return (
        leaf_keys,
        leaf_data,
        lower_keys,
        lower_children,
        upper_keys,
        upper_children,
        upper_keys,
        root_children,
    )


def _compute_checksum(
    grid_buffer: bytearray,
    leaf_abs_offset: int,
    mode: NanoVDBChecksumMode,
    /,
) -> int:
    match mode:
        case "none":
            return 0
        case "partial":
            head_crc = (
                zlib.crc32(memoryview(grid_buffer)[16:leaf_abs_offset]) & 0xFFFFFFFF
            )
            return head_crc
        case "full":
            head_crc = (
                zlib.crc32(memoryview(grid_buffer)[16:leaf_abs_offset]) & 0xFFFFFFFF
            )
            tail_crc = zlib.crc32(memoryview(grid_buffer)[leaf_abs_offset:]) & 0xFFFFFFFF
            return head_crc | (tail_crc << 32)
        case unreachable:
            assert_never(unreachable)


def _pack_upper_nodes(
    upper_keys: list[tuple[int, int, int]],
    upper_children: dict[tuple[int, int, int], list[tuple[int, int, int]]],
    lower_children: dict[tuple[int, int, int], list[tuple[int, int, int]]],
    leaf_data: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
    lower_index_map: dict[tuple[int, int, int], int],
    upper_rel: int,
    lower_rel: int,
    upper_node_size: int,
    lower_node_size: int,
    empty_values: np.ndarray,
    background_value: tuple[float, ...],
    grid_type: NanoVDBGridType,
    /,
) -> list[bytes]:
    """Serialize all 32^3 UpperInternalNode blocks with relative child offsets."""
    upper_parts: list[bytes] = []
    for u_idx, uk in enumerate(upper_keys):
        this_rel = upper_rel + u_idx * upper_node_size
        child_offsets: dict[int, int] = {}
        u_vals_list: list[np.ndarray] = []
        u_min = [_INT32_MAX, _INT32_MAX, _INT32_MAX]
        u_max = [_INT32_MIN, _INT32_MIN, _INT32_MIN]
        for lo_k in upper_children[uk]:
            lo_idx = lower_index_map[lo_k]
            child_rel = (lower_rel + lo_idx * lower_node_size) - this_rel
            lx = (lo_k[0] >> _UPPER_SHIFT) & (_UPPER_DIM - 1)
            ly = (lo_k[1] >> _UPPER_SHIFT) & (_UPPER_DIM - 1)
            lz = (lo_k[2] >> _UPPER_SHIFT) & (_UPPER_DIM - 1)
            child_offsets[(lx << 10) | (ly << 5) | lz] = child_rel
            for lk in lower_children[lo_k]:
                lc, lv = leaf_data[lk]
                u_vals_list.append(lv)
                for a in range(3):
                    u_min[a] = min(u_min[a], lk[a] + int(np.min(lc[:, a])))
                    u_max[a] = max(u_max[a], lk[a] + int(np.max(lc[:, a])))
        u_vals = np.concatenate(u_vals_list, axis=0) if u_vals_list else empty_values
        upper_parts.append(
            _pack_internal_node(
                _UPPER_LOG2,
                (u_min[0], u_min[1], u_min[2]),
                (u_max[0], u_max[1], u_max[2]),
                child_offsets,
                u_vals,
                background_value,
                grid_type,
            )
        )
    return upper_parts


def _pack_lower_nodes(
    lower_keys: list[tuple[int, int, int]],
    lower_children: dict[tuple[int, int, int], list[tuple[int, int, int]]],
    leaf_data: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
    leaf_index_map: dict[tuple[int, int, int], int],
    lower_rel: int,
    leaf_rel: int,
    lower_node_size: int,
    leaf_node_size: int,
    empty_values: np.ndarray,
    background_value: tuple[float, ...],
    grid_type: NanoVDBGridType,
    /,
) -> list[bytes]:
    """Serialize all 16^3 LowerInternalNode blocks with relative child offsets."""
    lower_parts: list[bytes] = []
    for lo_idx, lo_k in enumerate(lower_keys):
        this_rel = lower_rel + lo_idx * lower_node_size
        child_offsets: dict[int, int] = {}
        lo_vals_list: list[np.ndarray] = []
        lo_min = [_INT32_MAX, _INT32_MAX, _INT32_MAX]
        lo_max = [_INT32_MIN, _INT32_MIN, _INT32_MIN]
        for lk in lower_children[lo_k]:
            lf_idx = leaf_index_map[lk]
            child_rel = (leaf_rel + lf_idx * leaf_node_size) - this_rel
            lx = (lk[0] >> _LOWER_SHIFT) & (_LOWER_DIM - 1)
            ly = (lk[1] >> _LOWER_SHIFT) & (_LOWER_DIM - 1)
            lz = (lk[2] >> _LOWER_SHIFT) & (_LOWER_DIM - 1)
            child_offsets[(lx << 8) | (ly << 4) | lz] = child_rel
            lc, lv = leaf_data[lk]
            lo_vals_list.append(lv)
            for a in range(3):
                lo_min[a] = min(lo_min[a], lk[a] + int(np.min(lc[:, a])))
                lo_max[a] = max(lo_max[a], lk[a] + int(np.max(lc[:, a])))
        lo_vals = np.concatenate(lo_vals_list, axis=0) if lo_vals_list else empty_values
        lower_parts.append(
            _pack_internal_node(
                _LOWER_LOG2,
                (lo_min[0], lo_min[1], lo_min[2]),
                (lo_max[0], lo_max[1], lo_max[2]),
                child_offsets,
                lo_vals,
                background_value,
                grid_type,
            )
        )
    return lower_parts


def _pack_grid_and_tree_headers(
    spec: NanoVDBGridSpec,
    grid_size: int,
    w_min: tuple[float, float, float],
    w_max: tuple[float, float, float],
    rel_offsets: tuple[int, int, int, int],
    node_counts: tuple[int, int, int],
    voxel_count: int,
    /,
) -> tuple[bytes, bytes]:
    """Pack standard 672-byte ``GridData`` and 64-byte ``TreeData`` headers."""
    name_raw = spec.name.encode("utf-8")
    name_256 = name_raw + b"\x00" * (256 - len(name_raw))
    grid_header = (
        struct.pack(
            "<QQIIIIQ",
            NANOVDB_MAGIC_NUMBER,
            0,  # checksum placeholder
            NANOVDB_VERSION,
            _DEFAULT_GRID_FLAGS,
            0,  # grid index
            1,  # grid count
            grid_size,
        )
        + name_256
        + _pack_map(spec.voxel_size, spec.origin)
        + struct.pack(
            "<6d3dIIqIIQQ",
            w_min[0],
            w_min[1],
            w_min[2],
            w_max[0],
            w_max[1],
            w_max[2],
            spec.voxel_size[0],
            spec.voxel_size[1],
            spec.voxel_size[2],
            _grid_class_code(spec.grid_class),
            _grid_type_code(spec.grid_type),
            0,
            0,
            0,
            0,
            0,
        )
    )
    leaf_rel, lower_rel, upper_rel, root_rel = rel_offsets
    leaf_count, lower_count, upper_count = node_counts
    tree_header = struct.pack(
        "<4Q3I3IQ",
        leaf_rel,
        lower_rel,
        upper_rel,
        root_rel,
        leaf_count,
        lower_count,
        upper_count,
        0,
        0,
        0,
        voxel_count,
    )
    return grid_header, tree_header


def _node_byte_sizes(grid_type: NanoVDBGridType, /) -> tuple[int, int, int, int]:
    """Return ``(tile_stride, upper_node_size, lower_node_size, leaf_node_size)``."""
    np_dtype, channels, _, internal_stats_bytes, leaf_stats_bytes = _value_layout(
        grid_type
    )
    tile_stride = 16 if grid_type == "vec3f" else 8
    upper_node_size = _align32(
        32 + 2 * (_UPPER_TOTAL // 8) + internal_stats_bytes + _UPPER_TOTAL * tile_stride
    )
    lower_node_size = _align32(
        32 + 2 * (_LOWER_TOTAL // 8) + internal_stats_bytes + _LOWER_TOTAL * tile_stride
    )
    leaf_node_size = _align32(
        16
        + (_LEAF_TOTAL // 8)
        + leaf_stats_bytes
        + _LEAF_TOTAL * np_dtype.itemsize * channels
    )
    return tile_stride, upper_node_size, lower_node_size, leaf_node_size


def _require_buffer_range(
    offset: int,
    length: int,
    lower: int,
    upper: int,
    label: str,
    /,
) -> None:
    if offset < lower or length < 0 or offset + length > upper:
        raise ValueError(f"Corrupt NanoVDB {label} offset or size exceeds buffer bounds.")


def _compute_grid_bounds(
    coords: np.ndarray,
    origin: tuple[float, float, float],
    voxel_size: tuple[float, float, float],
    /,
) -> tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    if coords.shape[0] > 0:
        idx_min = (
            int(np.min(coords[:, 0])),
            int(np.min(coords[:, 1])),
            int(np.min(coords[:, 2])),
        )
        idx_max = (
            int(np.max(coords[:, 0])),
            int(np.max(coords[:, 1])),
            int(np.max(coords[:, 2])),
        )
    else:
        idx_min = (0, 0, 0)
        idx_max = (0, 0, 0)
    w_min = (
        origin[0] + voxel_size[0] * idx_min[0],
        origin[1] + voxel_size[1] * idx_min[1],
        origin[2] + voxel_size[2] * idx_min[2],
    )
    w_max = (
        origin[0] + voxel_size[0] * idx_max[0],
        origin[1] + voxel_size[1] * idx_max[1],
        origin[2] + voxel_size[2] * idx_max[2],
    )
    return idx_min, idx_max, w_min, w_max


def _pack_root_section(
    upper_keys: list[tuple[int, int, int]],
    idx_min: tuple[int, int, int],
    idx_max: tuple[int, int, int],
    upper_rel: int,
    root_rel: int,
    upper_node_size: int,
    root_byte_size: int,
    spec: NanoVDBGridSpec,
    /,
) -> bytes:
    """Pack 32-byte-aligned RootData header and sorted root tile array."""
    root_parts: list[bytes] = [
        _pack_root_header(
            idx_min,
            idx_max,
            len(upper_keys),
            spec.background_value,
            spec.active_values,
            spec.grid_type,
        )
    ]
    for u_idx, uk in enumerate(upper_keys):
        key64 = _coord_to_root_key(uk[0], uk[1], uk[2])
        child_rel_from_root = (upper_rel + u_idx * upper_node_size) - root_rel
        root_parts.append(
            _pack_root_tile(
                key64, child_rel_from_root, spec.background_value, spec.grid_type
            )
        )
    root_bytes = b"".join(root_parts)
    return root_bytes + b"\x00" * (root_byte_size - len(root_bytes))


def _encode_single_grid_buffer(
    spec: NanoVDBGridSpec,
    checksum_mode: NanoVDBChecksumMode,
    /,
) -> tuple[
    bytes,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[int, int, int, int],
]:
    """Serialize one ``NanoVDBGridSpec`` into a 32-byte-aligned NanoVDB grid buffer."""
    coords = spec.active_coordinates
    values = spec.active_values
    g_type = spec.grid_type
    _, _, root_hdr_bytes, _, _ = _value_layout(g_type)
    voxel_count = coords.shape[0]
    (
        leaf_keys,
        leaf_data,
        lower_keys,
        lower_children,
        upper_keys,
        upper_children,
        _,
        _,
    ) = _group_543_hierarchy(coords, values)

    leaf_count, lower_count, upper_count = (
        len(leaf_keys),
        len(lower_keys),
        len(upper_keys),
    )
    idx_min, idx_max, w_min, w_max = _compute_grid_bounds(
        coords, spec.origin, spec.voxel_size
    )
    _, upper_node_size, lower_node_size, leaf_node_size = _node_byte_sizes(g_type)
    root_byte_size = _align32(root_hdr_bytes + upper_count * 32)

    root_rel = NANOVDB_TREE_DATA_SIZE
    upper_rel = root_rel + root_byte_size
    lower_rel = upper_rel + upper_count * upper_node_size
    leaf_rel = lower_rel + lower_count * lower_node_size
    grid_size = NANOVDB_GRID_DATA_SIZE + leaf_rel + leaf_count * leaf_node_size

    root_bytes = _pack_root_section(
        upper_keys,
        idx_min,
        idx_max,
        upper_rel,
        root_rel,
        upper_node_size,
        root_byte_size,
        spec,
    )
    lower_index_map = {k: i for i, k in enumerate(lower_keys)}
    leaf_index_map = {k: i for i, k in enumerate(leaf_keys)}
    upper_parts = _pack_upper_nodes(
        upper_keys,
        upper_children,
        lower_children,
        leaf_data,
        lower_index_map,
        upper_rel,
        lower_rel,
        upper_node_size,
        lower_node_size,
        values[:0],
        spec.background_value,
        g_type,
    )
    lower_parts = _pack_lower_nodes(
        lower_keys,
        lower_children,
        leaf_data,
        leaf_index_map,
        lower_rel,
        leaf_rel,
        lower_node_size,
        leaf_node_size,
        values[:0],
        spec.background_value,
        g_type,
    )
    leaf_parts = [
        _pack_leaf_node(
            lk, leaf_data[lk][0], leaf_data[lk][1], spec.background_value, g_type
        )
        for lk in leaf_keys
    ]
    grid_header, tree_header = _pack_grid_and_tree_headers(
        spec,
        grid_size,
        w_min,
        w_max,
        (leaf_rel, lower_rel, upper_rel, root_rel),
        (leaf_count, lower_count, upper_count),
        voxel_count,
    )
    grid_buf = bytearray()
    grid_buf.extend(grid_header)
    grid_buf.extend(tree_header)
    grid_buf.extend(root_bytes)
    for section in (upper_parts, lower_parts, leaf_parts):
        for part in section:
            grid_buf.extend(part)

    checksum = _compute_checksum(
        grid_buf, NANOVDB_GRID_DATA_SIZE + leaf_rel, checksum_mode
    )
    struct.pack_into("<Q", grid_buf, 8, checksum)
    return (
        bytes(grid_buf),
        idx_min,
        idx_max,
        w_min,
        w_max,
        (leaf_count, lower_count, upper_count, 1),
    )


def encode_nanovdb_bytes(
    source: (
        NanoVDBGridSpec
        | HaloSparseBlockTopologyState
        | SparseVoxelField
        | PreparedQuantizedSubgridSDF
    ),
    /,
    *,
    policy: NanoVDBExportPolicy | None = None,
    name: str = "density",
    values: ArrayLike | None = None,
    background_value: float | Sequence[float] | None = None,
) -> bytes:
    """Encode a sparse 3D field into standard NanoVDB ``.nvdb`` file bytes."""
    policy_ = NanoVDBExportPolicy() if policy is None else policy
    if not isinstance(policy_, NanoVDBExportPolicy):
        raise TypeError("policy must be NanoVDBExportPolicy or None.")
    spec = _resolve_grid_spec(
        source, policy_, name=name, values=values, background_value=background_value
    )
    match spec.grid_type:
        case "float32":
            native_gtype = _native_codecs.NanoVdbGridType.FLOAT32
        case "float64":
            native_gtype = _native_codecs.NanoVdbGridType.FLOAT64
        case "vec3f":
            native_gtype = _native_codecs.NanoVdbGridType.VEC3F
        case _ as unreachable:
            assert_never(unreachable)
    match policy_.checksum_mode:
        case "none":
            native_crc = _native_codecs.NanoVdbChecksumMode.NONE
        case "partial":
            native_crc = _native_codecs.NanoVdbChecksumMode.PARTIAL
        case "full":
            native_crc = _native_codecs.NanoVdbChecksumMode.FULL
        case _ as unreachable_crc:
            assert_never(unreachable_crc)
    bg_raw = spec.background_value
    bg_tuple = (
        (float(bg_raw[0]), float(bg_raw[1]), float(bg_raw[2]))
        if len(bg_raw) == 3
        else (float(bg_raw[0]), 0.0, 0.0)
    )
    native_payload = _native_codecs.nanovdb_encode(
        name=spec.name,
        grid_type=native_gtype,
        grid_class=_grid_class_code(spec.grid_class),
        checksum_mode=native_crc,
        voxel_size=spec.voxel_size,
        origin=spec.origin,
        background=bg_tuple,
        coords_i32=spec.active_coordinates,
        values_raw=spec.active_values,
        max_bytes=policy_.maximum_bytes,
    )
    if native_payload is not None:
        return native_payload

    grid_bytes, idx_min, idx_max, w_min, w_max, node_counts = _encode_single_grid_buffer(
        spec, policy_.checksum_mode
    )
    name_bytes = spec.name.encode("utf-8")
    file_header = struct.pack(
        "<QIHH",
        NANOVDB_MAGIC_NUMBER,
        NANOVDB_VERSION,
        1,
        NANOVDB_CODEC_NONE,
    )
    file_meta = struct.pack(
        "<4QII6d6i3dI4I3IHHI",
        len(grid_bytes),
        len(grid_bytes),
        _fnv1a_64(name_bytes),
        spec.active_coordinates.shape[0],
        _grid_type_code(spec.grid_type),
        _grid_class_code(spec.grid_class),
        w_min[0],
        w_min[1],
        w_min[2],
        w_max[0],
        w_max[1],
        w_max[2],
        idx_min[0],
        idx_min[1],
        idx_min[2],
        idx_max[0],
        idx_max[1],
        idx_max[2],
        spec.voxel_size[0],
        spec.voxel_size[1],
        spec.voxel_size[2],
        len(name_bytes),
        node_counts[0],
        node_counts[1],
        node_counts[2],
        node_counts[3],
        0,
        0,
        0,
        NANOVDB_CODEC_NONE,
        0,
        NANOVDB_VERSION,
    )
    payload = file_header + file_meta + name_bytes + grid_bytes
    if len(payload) > policy_.maximum_bytes:
        raise ValueError(
            f"Encoded NanoVDB payload ({len(payload)} bytes) exceeds policy maximum_bytes "
            f"({policy_.maximum_bytes})."
        )
    return payload


def _validate_tree_sections(
    buf: bytes,
    tree_offset: int,
    grid_end: int,
    g_type: NanoVDBGridType,
    rel_offsets: tuple[int, int, int, int],
    node_counts: tuple[int, int, int],
    /,
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """Validate all tree section offsets/sizes and unpack RootData bbox and tile count."""
    leaf_rel, lower_rel, upper_rel, root_rel = rel_offsets
    leaf_count, lower_count, upper_count = node_counts
    _, _, root_hdr_bytes, _, _ = _value_layout(g_type)
    _, upper_node_size, lower_node_size, leaf_node_size = _node_byte_sizes(g_type)
    data_lower = tree_offset + NANOVDB_TREE_DATA_SIZE
    root_abs = tree_offset + root_rel
    _require_buffer_range(root_abs, root_hdr_bytes, data_lower, grid_end, "RootData")
    root_bbox_and_size = struct.unpack_from("<6iI", buf, root_abs)
    root_tile_count: int = root_bbox_and_size[6]
    _require_buffer_range(
        root_abs + root_hdr_bytes,
        root_tile_count * 32,
        data_lower,
        grid_end,
        "root tile table",
    )
    _require_buffer_range(
        tree_offset + upper_rel,
        upper_count * upper_node_size,
        data_lower,
        grid_end,
        "UpperInternalNode array",
    )
    _require_buffer_range(
        tree_offset + lower_rel,
        lower_count * lower_node_size,
        data_lower,
        grid_end,
        "LowerInternalNode array",
    )
    _require_buffer_range(
        tree_offset + leaf_rel,
        leaf_count * leaf_node_size,
        data_lower,
        grid_end,
        "LeafData array",
    )
    idx_min = (
        root_bbox_and_size[0],
        root_bbox_and_size[1],
        root_bbox_and_size[2],
    )
    idx_max = (
        root_bbox_and_size[3],
        root_bbox_and_size[4],
        root_bbox_and_size[5],
    )
    return idx_min, idx_max, root_tile_count


def decode_nanovdb_header(data: bytes, /) -> NanoVDBHeaderInfo:
    """Decode and verify NanoVDB file header, grid metadata, tree header, and CRC32."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be a bytes-like object.")
    buf = bytes(data)
    native = _native_codecs.nanovdb_decode_header(buf)
    if native is not None:
        return NanoVDBHeaderInfo(
            magic=native.magic,
            version=(native.version_major, native.version_minor, native.version_patch),
            grid_count=native.grid_count,
            codec=native.codec,
            grid_name=native.name,
            grid_type=_grid_type_from_code(native.grid_type),
            grid_class=_grid_class_from_code(native.grid_class),
            grid_size=native.grid_size,
            file_size=native.file_size,
            voxel_count=native.voxel_count,
            leaf_count=native.leaf_count,
            lower_count=native.lower_count,
            upper_count=native.upper_count,
            root_tile_count=native.root_tile_count,
            voxel_size=native.voxel_size,
            origin=native.origin,
            index_bbox_min=native.index_bbox_min,
            index_bbox_max=native.index_bbox_max,
            world_bbox_min=native.world_bbox_min,
            world_bbox_max=native.world_bbox_max,
            checksum=native.checksum,
            checksum_valid=native.checksum_valid,
            grid_buffer_offset=native.grid_buffer_offset,
        )
    min_prefix = NANOVDB_FILE_HEADER_SIZE + NANOVDB_FILE_METADATA_SIZE
    if len(buf) < min_prefix:
        raise ValueError("Truncated NanoVDB file header.")
    magic, version, grid_count, codec = struct.unpack_from("<QIHH", buf, 0)
    if magic != NANOVDB_MAGIC_NUMBER:
        raise ValueError(f"Invalid NanoVDB file magic 0x{magic:016x}.")
    if grid_count < 1:
        raise ValueError("NanoVDB file must contain at least one grid.")
    if codec != NANOVDB_CODEC_NONE:
        raise ValueError(
            f"Unsupported compressed NanoVDB codec {codec}; expected 0 (NONE)."
        )

    meta = struct.unpack_from("<4QII6d6i3dI4I3IHHI", buf, NANOVDB_FILE_HEADER_SIZE)
    grid_size: int = meta[0]
    file_size: int = meta[1]
    meta_voxel_count: int = meta[3]
    g_type = _grid_type_from_code(meta[4])
    g_class = _grid_class_from_code(meta[5])
    name_size: int = meta[21]
    grid_offset = min_prefix + name_size
    min_grid_size = NANOVDB_GRID_DATA_SIZE + NANOVDB_TREE_DATA_SIZE
    if grid_size < min_grid_size:
        raise ValueError("NanoVDB grid_size is smaller than required header sizes.")
    if grid_size % NANOVDB_ALIGNMENT != 0:
        raise ValueError("NanoVDB grid_size must be a multiple of 32 bytes.")
    if len(buf) < grid_offset + grid_size:
        raise ValueError("NanoVDB buffer shorter than declared grid_size.")

    grid_end = grid_offset + grid_size
    grid_name = buf[min_prefix:grid_offset].decode("utf-8")
    g_magic, g_checksum, _, _, _, _, g_size = struct.unpack_from(
        "<QQIIIIQ", buf, grid_offset
    )
    if g_magic != NANOVDB_MAGIC_NUMBER:
        raise ValueError(f"Invalid NanoVDB GridData magic 0x{g_magic:016x}.")
    if g_size != grid_size:
        raise ValueError("GridData.mGridSize disagrees with FileMetaData.gridSize.")
    vec_d = struct.unpack_from("<3d", buf, grid_offset + 296 + 232)
    world_bbox = struct.unpack_from("<6d", buf, grid_offset + 560)
    voxel_size = struct.unpack_from("<3d", buf, grid_offset + 608)

    tree_offset = grid_offset + NANOVDB_GRID_DATA_SIZE
    tree = struct.unpack_from("<4Q3I3IQ", buf, tree_offset)
    leaf_rel, lower_rel, upper_rel, root_rel = tree[0], tree[1], tree[2], tree[3]
    leaf_count, lower_count, upper_count = tree[4], tree[5], tree[6]
    tree_voxel_count: int = tree[10]
    if tree_voxel_count != meta_voxel_count:
        raise ValueError("TreeData.mVoxelCount disagrees with FileMetaData.voxelCount.")

    idx_min, idx_max, root_tile_count = _validate_tree_sections(
        buf,
        tree_offset,
        grid_end,
        g_type,
        (leaf_rel, lower_rel, upper_rel, root_rel),
        (leaf_count, lower_count, upper_count),
    )

    grid_view = memoryview(buf)[grid_offset:grid_end]
    leaf_abs_in_grid = NANOVDB_GRID_DATA_SIZE + leaf_rel
    if g_checksum == 0:
        checksum_ok = True
    else:
        head_crc = zlib.crc32(grid_view[16:leaf_abs_in_grid]) & 0xFFFFFFFF
        tail_crc = zlib.crc32(grid_view[leaf_abs_in_grid:]) & 0xFFFFFFFF
        stored_lo = g_checksum & 0xFFFFFFFF
        stored_hi = (g_checksum >> 32) & 0xFFFFFFFF
        checksum_ok = (stored_lo == head_crc) and (stored_hi in (0, tail_crc))

    ver_major = (version >> 21) & 0x7FF
    ver_minor = (version >> 10) & 0x7FF
    ver_patch = version & 0x3FF
    return NanoVDBHeaderInfo(
        magic=magic,
        version=(ver_major, ver_minor, ver_patch),
        grid_count=grid_count,
        codec=codec,
        grid_name=grid_name,
        grid_type=g_type,
        grid_class=g_class,
        grid_size=grid_size,
        file_size=file_size,
        voxel_count=tree_voxel_count,
        leaf_count=leaf_count,
        lower_count=lower_count,
        upper_count=upper_count,
        root_tile_count=root_tile_count,
        voxel_size=(voxel_size[0], voxel_size[1], voxel_size[2]),
        origin=(vec_d[0], vec_d[1], vec_d[2]),
        index_bbox_min=idx_min,
        index_bbox_max=idx_max,
        world_bbox_min=(world_bbox[0], world_bbox[1], world_bbox[2]),
        world_bbox_max=(world_bbox[3], world_bbox[4], world_bbox[5]),
        checksum=g_checksum,
        checksum_valid=checksum_ok,
        grid_buffer_offset=grid_offset,
    )


def sample_nanovdb_voxel(
    data: bytes,
    ijk: tuple[int, int, int],
    /,
) -> tuple[bool, float | tuple[float, float, float]]:
    """Traverse the binary 5-4-3 NanoVDB tree to read ``(is_active, value)`` at ``ijk``."""
    info = decode_nanovdb_header(data)
    x, y, z = int(ijk[0]), int(ijk[1]), int(ijk[2])
    native_sample = _native_codecs.nanovdb_sample_voxels(
        data, np.asarray([[x, y, z]], dtype=np.int32)
    )
    if native_sample is not None:
        active_arr, vals_arr = native_sample
        is_active = bool(active_arr[0])
        if info.grid_type == "vec3f":
            return is_active, (
                float(vals_arr[0, 0]),
                float(vals_arr[0, 1]),
                float(vals_arr[0, 2]),
            )
        return is_active, float(vals_arr[0, 0])
    g_type = info.grid_type
    np_dtype, channels, root_hdr_bytes, internal_stats_bytes, leaf_stats_bytes = (
        _value_layout(g_type)
    )
    tile_stride, upper_node_size, lower_node_size, leaf_node_size = _node_byte_sizes(
        g_type
    )
    grid_end = info.grid_buffer_offset + info.grid_size
    tree_abs = info.grid_buffer_offset + NANOVDB_GRID_DATA_SIZE
    data_lower = tree_abs + NANOVDB_TREE_DATA_SIZE
    root_rel: int = struct.unpack_from("<Q", data, tree_abs + 24)[0]
    root_abs = tree_abs + root_rel

    # Read background value from RootData
    if g_type == "float32":
        bg: float | tuple[float, float, float] = struct.unpack_from(
            "<f", data, root_abs + 28
        )[0]
    elif g_type == "float64":
        bg = struct.unpack_from("<d", data, root_abs + 32)[0]
    else:
        bg_t = struct.unpack_from("<fff", data, root_abs + 28)
        bg = (bg_t[0], bg_t[1], bg_t[2])

    if info.root_tile_count == 0:
        return False, bg

    target_key = _coord_to_root_key(x, y, z)
    tile_base = root_abs + root_hdr_bytes
    upper_abs = -1
    for t_idx in range(info.root_tile_count):
        t_key, child_off = struct.unpack_from("<Qq", data, tile_base + t_idx * 32)
        if t_key == target_key:
            if child_off > 0:
                upper_abs = root_abs + child_off
                _require_buffer_range(
                    upper_abs, upper_node_size, data_lower, grid_end, "UpperInternalNode"
                )
            break
    if upper_abs < 0:
        return False, bg

    # Upper node lookup
    ux = (x >> _UPPER_SHIFT) & (_UPPER_DIM - 1)
    uy = (y >> _UPPER_SHIFT) & (_UPPER_DIM - 1)
    uz = (z >> _UPPER_SHIFT) & (_UPPER_DIM - 1)
    u_slot = (ux << 10) | (uy << 5) | uz
    u_cmask_off = upper_abs + 32 + (_UPPER_TOTAL // 8)
    u_word: int = struct.unpack_from("<Q", data, u_cmask_off + (u_slot >> 6) * 8)[0]
    if ((u_word >> (u_slot & 63)) & 1) == 0:
        return False, bg
    u_table_off = upper_abs + 32 + 2 * (_UPPER_TOTAL // 8) + internal_stats_bytes
    lower_rel: int = struct.unpack_from("<q", data, u_table_off + u_slot * tile_stride)[0]
    if lower_rel <= 0:
        raise ValueError("Corrupt NanoVDB LowerInternalNode child offset.")
    lower_abs = upper_abs + lower_rel
    _require_buffer_range(
        lower_abs, lower_node_size, data_lower, grid_end, "LowerInternalNode"
    )

    # Lower node lookup
    lx = (x >> _LOWER_SHIFT) & (_LOWER_DIM - 1)
    ly = (y >> _LOWER_SHIFT) & (_LOWER_DIM - 1)
    lz = (z >> _LOWER_SHIFT) & (_LOWER_DIM - 1)
    lo_slot = (lx << 8) | (ly << 4) | lz
    lo_cmask_off = lower_abs + 32 + (_LOWER_TOTAL // 8)
    lo_word: int = struct.unpack_from("<Q", data, lo_cmask_off + (lo_slot >> 6) * 8)[0]
    if ((lo_word >> (lo_slot & 63)) & 1) == 0:
        return False, bg
    lo_table_off = lower_abs + 32 + 2 * (_LOWER_TOTAL // 8) + internal_stats_bytes
    leaf_rel: int = struct.unpack_from("<q", data, lo_table_off + lo_slot * tile_stride)[
        0
    ]
    if leaf_rel <= 0:
        raise ValueError("Corrupt NanoVDB LeafData child offset.")
    leaf_abs = lower_abs + leaf_rel
    _require_buffer_range(leaf_abs, leaf_node_size, data_lower, grid_end, "LeafData")

    # Leaf node lookup
    fx = x & (_LEAF_DIM - 1)
    fy = y & (_LEAF_DIM - 1)
    fz = z & (_LEAF_DIM - 1)
    f_slot = (fx << 6) | (fy << 3) | fz
    f_word: int = struct.unpack_from("<Q", data, leaf_abs + 16 + (f_slot >> 6) * 8)[0]
    is_active = ((f_word >> (f_slot & 63)) & 1) == 1
    vals_off = leaf_abs + 16 + (_LEAF_TOTAL // 8) + leaf_stats_bytes
    entry_off = vals_off + f_slot * np_dtype.itemsize * channels
    if g_type == "float32":
        val: float | tuple[float, float, float] = struct.unpack_from(
            "<f", data, entry_off
        )[0]
    elif g_type == "float64":
        val = struct.unpack_from("<d", data, entry_off)[0]
    else:
        vt = struct.unpack_from("<fff", data, entry_off)
        val = (vt[0], vt[1], vt[2])
    return is_active, val


def write_nanovdb_file(
    path: str | os.PathLike[str],
    source: (
        NanoVDBGridSpec
        | HaloSparseBlockTopologyState
        | SparseVoxelField
        | PreparedQuantizedSubgridSDF
    ),
    /,
    *,
    policy: NanoVDBExportPolicy | None = None,
    name: str = "density",
    values: ArrayLike | None = None,
    background_value: float | Sequence[float] | None = None,
) -> PublicationReceipt:
    """Atomically write and validate a leaf-pruned NanoVDB ``.nvdb`` file via ``publish_bytes``."""
    policy_ = NanoVDBExportPolicy() if policy is None else policy
    if not isinstance(policy_, NanoVDBExportPolicy):
        raise TypeError("policy must be NanoVDBExportPolicy or None.")
    payload = encode_nanovdb_bytes(
        source,
        policy=policy_,
        name=name,
        values=values,
        background_value=background_value,
    )
    info = decode_nanovdb_header(payload)
    if not info.checksum_valid:
        raise ValueError("Encoded NanoVDB payload failed CRC32 checksum verification.")

    return publish_bytes(
        path,
        payload,
        maximum_bytes=policy_.maximum_bytes,
        mode=policy_.publication_mode,
    )


__all__ = [
    "NANOVDB_ALIGNMENT",
    "NANOVDB_CODEC_NONE",
    "NANOVDB_FILE_HEADER_SIZE",
    "NANOVDB_FILE_METADATA_SIZE",
    "NANOVDB_GRID_DATA_SIZE",
    "NANOVDB_MAGIC_NUMBER",
    "NANOVDB_TREE_DATA_SIZE",
    "NANOVDB_VERSION",
    "NANOVDB_VERSION_MAJOR",
    "NANOVDB_VERSION_MINOR",
    "NANOVDB_VERSION_PATCH",
    "NanoVDBChecksumMode",
    "NanoVDBExportPolicy",
    "NanoVDBGridClass",
    "NanoVDBGridSpec",
    "NanoVDBGridType",
    "NanoVDBHeaderInfo",
    "decode_nanovdb_header",
    "encode_nanovdb_bytes",
    "grid_spec_from_halo_blocks",
    "grid_spec_from_quantized_subgrid_sdf",
    "grid_spec_from_sparse_voxel_field",
    "sample_nanovdb_voxel",
    "write_nanovdb_file",
]
