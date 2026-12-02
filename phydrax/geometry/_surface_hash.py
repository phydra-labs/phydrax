#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""64-bit octahedral Morton spatial surface hashing and hierarchical coarsening.

Encodes unit-sphere latitude/longitude coordinates ``(lat_rad, lon_rad)`` onto
the octahedral square ``[-1, 1]^2`` (Cigolle et al. 2014) and interleaves the
quantized axes into a deterministic 64-bit unsigned Morton key. The top
``RESERVED_CLASS_PREFIX_BITS = 19`` bits reserve a disjoint namespace for
location-independent surface classes (terrain, interior floors, building
footprints, etc.) so reserved class keys never collide with spatial keys at any
coarsening scale.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._jax_config import x64_enabled
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_integer
from ..typing import checked


RESERVED_CLASS_PREFIX_BITS: int = 19
_SPATIAL_PAYLOAD_BITS: int = 64 - RESERVED_CLASS_PREFIX_BITS  # 45 bits
_MAX_BITS_PER_AXIS: int = _SPATIAL_PAYLOAD_BITS // 2  # 22 bits per axis (44 Morton bits)


class SurfaceHashClass(IntEnum):
    """Reserved location-independent surface hash classes in the upper 19-bit prefix."""

    SPATIAL = 0
    TERRAIN = 1
    INTERIOR_FLOOR = 2
    BUILDING_FOOTPRINT = 3
    VEGETATION = 4
    WATER = 5
    ROAD = 6


@final
class SpatialSurfaceHashConfig(StrictModule, NonTrainableState):
    """Configuration for 64-bit octahedral Morton spatial surface hashing."""

    bits_per_axis: int = eqx.field(static=True)
    reserved_prefix_bits: int = eqx.field(static=True)
    config_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        bits_per_axis: int = _MAX_BITS_PER_AXIS,
        reserved_prefix_bits: int = RESERVED_CLASS_PREFIX_BITS,
    ) -> None:
        prefix = positive_integer(reserved_prefix_bits, "reserved_prefix_bits")
        if prefix >= 62:
            raise ValueError("reserved_prefix_bits must be less than 62.")
        max_axis_bits = (64 - prefix) // 2
        b_axis = positive_integer(bits_per_axis, "bits_per_axis")
        if b_axis > max_axis_bits:
            raise ValueError(
                f"bits_per_axis={b_axis} exceeds available spatial capacity "
                f"({max_axis_bits} bits per axis for reserved_prefix_bits={prefix})."
            )
        self.bits_per_axis = b_axis
        self.reserved_prefix_bits = prefix
        self.config_id = canonical_fingerprint(
            {
                "kind": "spatial-surface-hash-config",
                "bits_per_axis": b_axis,
                "reserved_prefix_bits": prefix,
            }
        )

    @property
    def payload_bits(self) -> int:
        return 64 - self.reserved_prefix_bits

    @property
    def morton_bits(self) -> int:
        return 2 * self.bits_per_axis


def _require_uint64() -> None:
    if not x64_enabled():
        raise ValueError(
            "64-bit spatial surface hashes require JAX x64 (uint64) to be enabled."
        )


def _split_by_1_u64(x: Array, /) -> Array:
    """Spread lower 32 bits of uint64 into even bit positions (0, 2, 4, ...)."""
    v = x & jnp.uint64(0x00000000FFFFFFFF)
    v = (v | (v << jnp.uint64(16))) & jnp.uint64(0x0000FFFF0000FFFF)
    v = (v | (v << jnp.uint64(8))) & jnp.uint64(0x00FF00FF00FF00FF)
    v = (v | (v << jnp.uint64(4))) & jnp.uint64(0x0F0F0F0F0F0F0F0F)
    v = (v | (v << jnp.uint64(2))) & jnp.uint64(0x3333333333333333)
    v = (v | (v << jnp.uint64(1))) & jnp.uint64(0x5555555555555555)
    return v


def _compact_by_1_u64(x: Array, /) -> Array:
    """Compact even bit positions (0, 2, 4, ...) of uint64 into lower 32 bits."""
    v = x & jnp.uint64(0x5555555555555555)
    v = (v | (v >> jnp.uint64(1))) & jnp.uint64(0x3333333333333333)
    v = (v | (v >> jnp.uint64(2))) & jnp.uint64(0x0F0F0F0F0F0F0F0F)
    v = (v | (v >> jnp.uint64(4))) & jnp.uint64(0x00FF00FF00FF00FF)
    v = (v | (v >> jnp.uint64(8))) & jnp.uint64(0x0000FFFF0000FFFF)
    v = (v | (v >> jnp.uint64(16))) & jnp.uint64(0x00000000FFFFFFFF)
    return v


def _sign_not_zero(x: Array, /) -> Array:
    dtype = x.dtype
    return jnp.where(
        x >= jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
        jnp.asarray(-1.0, dtype=dtype),
    )


@checked
def encode_surface_class_hash(
    surface_class: SurfaceHashClass,
    /,
    *,
    config: SpatialSurfaceHashConfig | None = None,
) -> Array:
    """Encode one reserved location-independent ``SurfaceHashClass`` as uint64."""
    _require_uint64()
    cfg = SpatialSurfaceHashConfig() if config is None else config
    code = int(surface_class)
    if code == int(SurfaceHashClass.SPATIAL):
        raise ValueError(
            "SurfaceHashClass.SPATIAL is encoded via encode_octahedral_morton_hash."
        )
    if code < 0 or code >= (1 << cfg.reserved_prefix_bits):
        raise ValueError(
            f"SurfaceHashClass value {code} exceeds {cfg.reserved_prefix_bits}-bit prefix."
        )
    return jnp.uint64(code << cfg.payload_bits)


@checked
def is_reserved_surface_hash(
    keys: ArrayLike,
    /,
    *,
    config: SpatialSurfaceHashConfig | None = None,
) -> Array:
    """Return True where ``keys`` belong to the reserved non-spatial class prefix."""
    _require_uint64()
    cfg = SpatialSurfaceHashConfig() if config is None else config
    keys_u64 = jnp.asarray(keys, dtype=jnp.uint64)
    prefix = keys_u64 >> jnp.uint64(cfg.payload_bits)
    return prefix != jnp.uint64(0)


@checked
def encode_octahedral_morton_hash(
    lat_rad: ArrayLike,
    lon_rad: ArrayLike,
    /,
    *,
    config: SpatialSurfaceHashConfig | None = None,
) -> Array:
    """Encode spherical ``(lat_rad, lon_rad)`` coordinates into 64-bit octahedral Morton keys."""
    _require_uint64()
    cfg = SpatialSurfaceHashConfig() if config is None else config
    lat = jnp.asarray(lat_rad, dtype=jnp.float64)
    lon = jnp.asarray(lon_rad, dtype=jnp.float64)
    if lat.shape != lon.shape:
        raise ValueError(
            f"lat_rad and lon_rad must have matching shapes; got {lat.shape} and {lon.shape}."
        )
    half_pi = jnp.asarray(0.5 * math.pi, dtype=jnp.float64)
    lat_clamped = jnp.clip(lat, -half_pi, half_pi)
    cos_lat = jnp.cos(lat_clamped)
    eps = jnp.asarray(1.0e-15, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    x_raw = cos_lat * jnp.cos(lon)
    y_raw = cos_lat * jnp.sin(lon)
    z_raw = jnp.sin(lat_clamped)
    # Snap tiny trig residuals at poles and ±pi antimeridian so equivalent points hash identically.
    x = jnp.where(jnp.abs(x_raw) < eps, zero, x_raw)
    y = jnp.where(jnp.abs(y_raw) < eps, zero, y_raw)
    z = jnp.where(jnp.abs(z_raw) < eps, zero, z_raw)

    l1_norm = jnp.abs(x) + jnp.abs(y) + jnp.abs(z)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    safe_l1 = jnp.where(l1_norm > zero, l1_norm, one)
    px = x / safe_l1
    py = y / safe_l1
    u = jnp.where(z >= zero, px, (one - jnp.abs(py)) * _sign_not_zero(px))
    v = jnp.where(z >= zero, py, (one - jnp.abs(px)) * _sign_not_zero(py))

    max_coord = float((1 << cfg.bits_per_axis) - 1)
    half = jnp.asarray(0.5, dtype=jnp.float64)
    scale = jnp.asarray(max_coord, dtype=jnp.float64)
    u_unit = jnp.clip((u + one) * half, zero, one)
    v_unit = jnp.clip((v + one) * half, zero, one)
    qu = jnp.rint(u_unit * scale).astype(jnp.uint64)
    qv = jnp.rint(v_unit * scale).astype(jnp.uint64)
    return _split_by_1_u64(qu) | (_split_by_1_u64(qv) << jnp.uint64(1))


@checked
def decode_octahedral_morton_hash(
    keys: ArrayLike,
    /,
    *,
    config: SpatialSurfaceHashConfig | None = None,
) -> tuple[Array, Array]:
    """Decode 64-bit octahedral Morton spatial keys back to ``(lat_rad, lon_rad)``.

    Reserved non-spatial class keys decode to ``(NaN, NaN)`` to remain fail-closed.
    """
    _require_uint64()
    cfg = SpatialSurfaceHashConfig() if config is None else config
    keys_u64 = jnp.asarray(keys, dtype=jnp.uint64)
    reserved = (keys_u64 >> jnp.uint64(cfg.payload_bits)) != jnp.uint64(0)
    morton_mask = jnp.uint64((1 << cfg.morton_bits) - 1)
    payload = keys_u64 & morton_mask

    qu = _compact_by_1_u64(payload).astype(jnp.float64)
    qv = _compact_by_1_u64(payload >> jnp.uint64(1)).astype(jnp.float64)
    inv_scale = jnp.asarray(1.0 / float((1 << cfg.bits_per_axis) - 1), dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    two = jnp.asarray(2.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)

    u = two * qu * inv_scale - one
    v = two * qv * inv_scale - one
    z = one - jnp.abs(u) - jnp.abs(v)
    x = jnp.where(z >= zero, u, (one - jnp.abs(v)) * _sign_not_zero(u))
    y = jnp.where(z >= zero, v, (one - jnp.abs(u)) * _sign_not_zero(v))
    norm = jnp.sqrt(x * x + y * y + z * z)
    safe_norm = jnp.where(norm > zero, norm, one)
    xn = x / safe_norm
    yn = y / safe_norm
    zn = jnp.clip(z / safe_norm, -one, one)

    lat = jnp.arcsin(zn)
    lon = jnp.arctan2(yn, xn)
    nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
    lat = jnp.where(reserved, nan, lat)
    lon = jnp.where(reserved, nan, lon)
    return lat, lon


@checked
def coarsen_surface_hash(
    keys: ArrayLike,
    shift_bits: int,
    /,
    *,
    config: SpatialSurfaceHashConfig | None = None,
) -> Array:
    """Hierarchically coarsen spatial Morton keys by zeroing ``shift_bits`` LSBs.

    Reserved class keys in the upper 19-bit prefix are preserved unchanged.
    """
    _require_uint64()
    cfg = SpatialSurfaceHashConfig() if config is None else config
    if isinstance(shift_bits, bool) or not isinstance(shift_bits, (int, np.integer)):
        raise TypeError("shift_bits must be an integer.")
    shift = int(shift_bits)
    if shift < 0 or shift > cfg.morton_bits:
        raise ValueError(f"shift_bits must lie in [0, {cfg.morton_bits}]; got {shift}.")
    keys_u64 = jnp.asarray(keys, dtype=jnp.uint64)
    if shift == 0:
        return keys_u64
    reserved = (keys_u64 >> jnp.uint64(cfg.payload_bits)) != jnp.uint64(0)
    shift_u64 = jnp.uint64(shift)
    coarsened = (keys_u64 >> shift_u64) << shift_u64
    return jnp.where(reserved, keys_u64, coarsened)


__all__ = [
    "RESERVED_CLASS_PREFIX_BITS",
    "SpatialSurfaceHashConfig",
    "SurfaceHashClass",
    "coarsen_surface_hash",
    "decode_octahedral_morton_hash",
    "encode_octahedral_morton_hash",
    "encode_surface_class_hash",
    "is_reserved_surface_hash",
]
