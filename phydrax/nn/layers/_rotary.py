#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Multi-axis rotary position embeddings for measure-aware attention."""

from __future__ import annotations

from typing import final

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

from ..._differentiation import DerivativeRegularity
from ..._dtype_names import real_precision_dtype_name
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar, positive_integer
from ...typing import checked, Dim, Float, Size
from .._contracts import SMOOTH
from ._measure_attention import MeasureAwareAttention


class RotaryCoordDim(Dim):
    """Number of spatial or index coordinate axes rotated by RoPE."""


class RotaryFrequencyDim(Dim):
    """Number of rotary frequency pairs allocated to each coordinate axis."""


class RotaryHeadDim(Dim):
    """Attention head dimension receiving rotary position embeddings."""


def _canonical_rotary_coordinates(
    coordinates: Array,
    *,
    batch: int,
    tokens: int,
    coord_dim: int,
) -> Array:
    """Broadcast 1D index or continuous coordinate arrays to ``(B, T, coord_dim)``."""
    coords = jnp.asarray(coordinates)
    if coords.ndim == 1 and coord_dim == 1 and coords.shape == (tokens,):
        return jnp.broadcast_to(coords.reshape((1, tokens, 1)), (batch, tokens, 1))
    if coords.ndim == 2:
        if coords.shape == (tokens, coord_dim):
            return jnp.broadcast_to(coords[None, :, :], (batch, tokens, coord_dim))
        if coord_dim == 1 and coords.shape == (batch, tokens):
            return coords.reshape((batch, tokens, 1))
        raise ValueError(
            "Rotary coordinates with rank 2 must have shape "
            f"{(tokens, coord_dim)} or {(batch, tokens)} when coord_dim=1; "
            f"got {coords.shape}."
        )
    if coords.ndim == 3:
        if (
            coords.shape[1] != tokens
            or coords.shape[2] != coord_dim
            or coords.shape[0] not in (1, batch)
        ):
            raise ValueError(
                "Rotary coordinates with rank 3 must have shape "
                f"(1|{batch}, {tokens}, {coord_dim}); got {coords.shape}."
            )
        return jnp.broadcast_to(coords, (batch, tokens, coord_dim))
    raise ValueError(
        "Rotary coordinates must have rank 1 (for 1D indices), 2, or 3; "
        f"got rank {coords.ndim} with shape {coords.shape}."
    )


def _canonical_rotary_mask(
    mask: Array,
    *,
    batch: int,
    tokens: int,
) -> Array:
    """Broadcast a token validity mask to ``(B, T)`` Boolean form."""
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    if mask_arr.ndim == 1 and mask_arr.shape == (tokens,):
        return jnp.broadcast_to(mask_arr[None, :], (batch, tokens))
    if (
        mask_arr.ndim == 2
        and mask_arr.shape[1] == tokens
        and mask_arr.shape[0] in (1, batch)
    ):
        return jnp.broadcast_to(mask_arr, (batch, tokens))
    raise ValueError(
        f"Rotary mask must have shape {(tokens,)} or (1|{batch}, {tokens}); "
        f"got {mask_arr.shape}."
    )


@final
class RotaryPositionEmbedding(StrictModule, NonTrainableState):
    """Continuous or discrete multi-axis rotary position embedding (ND-RoPE).

    Splits each head dimension into ``coord_dim`` axial groups of
    ``pairs_per_axis = head_dim // (2 * coord_dim)`` 2D rotation planes,
    leaving any trailing ``head_dim - 2 * coord_dim * pairs_per_axis``
    channels unrotated. Because each 2D rotation is orthogonal, inner products
    depend only on relative coordinate displacements and preserve head norms.

    ``dtype`` selects the real floating dtype of the stored inverse frequency
    table; ``None`` keeps JAX's default floating dtype.
    """

    __strict_contract__ = True

    inv_frequencies: Float[RotaryFrequencyDim]
    coord_dim: Size[RotaryCoordDim] = eqx.field(static=True)
    head_dim: Size[RotaryHeadDim] = eqx.field(static=True)
    pairs_per_axis: Size[RotaryFrequencyDim] = eqx.field(static=True)
    base: float = eqx.field(static=True)
    frequency_scale: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        coord_dim: int,
        head_dim: int,
        base: float = 10_000.0,
        frequency_scale: float = 1.0,
        dtype: DTypeLike | None = None,
    ) -> None:
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_coord_dim = positive_integer(coord_dim, "coord_dim")
        resolved_head_dim = positive_integer(head_dim, "head_dim")
        resolved_base = finite_real_scalar(base, "base")
        if resolved_base <= 0.0:
            raise ValueError("base must be positive.")
        resolved_scale = finite_real_scalar(frequency_scale, "frequency_scale")
        if resolved_scale <= 0.0:
            raise ValueError("frequency_scale must be positive.")
        pairs = resolved_head_dim // (2 * resolved_coord_dim)
        if pairs < 1:
            raise ValueError(
                f"head_dim ({resolved_head_dim}) must be at least "
                f"2 * coord_dim ({2 * resolved_coord_dim})."
            )
        resolved_dtype = (
            jnp.asarray(0.0).dtype if param_dtype is None else jnp.dtype(param_dtype)
        )
        exponents = jnp.arange(pairs, dtype=resolved_dtype) / jnp.asarray(
            float(pairs), dtype=resolved_dtype
        )
        inv_frequencies = jnp.asarray(resolved_scale, dtype=resolved_dtype) * (
            jnp.asarray(resolved_base, dtype=resolved_dtype) ** (-exponents)
        )
        self.inv_frequencies = inv_frequencies
        self.coord_dim = resolved_coord_dim
        self.head_dim = resolved_head_dim
        self.pairs_per_axis = pairs
        self.base = resolved_base
        self.frequency_scale = resolved_scale

    @property
    def rotated_dim(self) -> int:
        """Number of leading head channels rotated across all coordinate axes."""
        return 2 * self.coord_dim * self.pairs_per_axis

    def apply(
        self,
        values: Array,
        coordinates: Array,
        /,
        *,
        mask: Array | None = None,
    ) -> Array:
        """Rotate rank-4 ``(batch, tokens, heads, head_dim)`` query/key tensors."""
        tensor = jnp.asarray(values)
        if not jnp.issubdtype(tensor.dtype, jnp.floating):
            raise TypeError("RotaryPositionEmbedding values must have floating dtype.")
        if tensor.ndim != 4:
            raise ValueError(
                "RotaryPositionEmbedding values must have rank 4 "
                f"(batch, tokens, heads, head_dim); got shape {tensor.shape}."
            )
        batch, tokens, heads, head_dim = tensor.shape
        if head_dim != self.head_dim:
            raise ValueError(
                f"RotaryPositionEmbedding expected head_dim {self.head_dim}; "
                f"got {head_dim}."
            )
        coords_raw = jnp.asarray(coordinates)
        if not (
            jnp.issubdtype(coords_raw.dtype, jnp.floating)
            or jnp.issubdtype(coords_raw.dtype, jnp.integer)
        ):
            raise TypeError(
                "RotaryPositionEmbedding coordinates must have real floating or "
                f"integer dtype; got {coords_raw.dtype}."
            )
        work_dtype = tensor.dtype
        coords = _canonical_rotary_coordinates(
            coords_raw,
            batch=batch,
            tokens=tokens,
            coord_dim=self.coord_dim,
        ).astype(work_dtype)
        if mask is not None:
            canonical_mask = _canonical_rotary_mask(mask, batch=batch, tokens=tokens)
            safe_coords = jnp.where(
                canonical_mask[..., None],
                coords,
                jnp.asarray(0.0, dtype=work_dtype),
            )
        else:
            safe_coords = coords
        frequencies = self.inv_frequencies.astype(work_dtype)
        rotated_pairs = self.coord_dim * self.pairs_per_axis
        angles = (safe_coords[..., None] * frequencies[None, None, None, :]).reshape(
            (batch, tokens, 1, rotated_pairs)
        )
        cos = jnp.cos(angles)
        sin = jnp.sin(angles)
        rotated_width = 2 * rotated_pairs
        paired = tensor[..., :rotated_width].reshape(
            (batch, tokens, heads, rotated_pairs, 2)
        )
        even = paired[..., 0]
        odd = paired[..., 1]
        out_even = even * cos - odd * sin
        out_odd = even * sin + odd * cos
        rotated = jnp.stack((out_even, out_odd), axis=-1).reshape(
            (batch, tokens, heads, rotated_width)
        )
        if rotated_width == self.head_dim:
            return rotated
        return jnp.concatenate((rotated, tensor[..., rotated_width:]), axis=-1)

    def _value_regularity(self) -> DerivativeRegularity | None:
        return SMOOTH


@checked
def attend_with_rotary(
    attention: MeasureAwareAttention,
    source: Array,
    query: Array,
    source_weights: Array,
    /,
    *,
    source_coordinates: Array | None = None,
    query_coordinates: Array | None = None,
    rotary: RotaryPositionEmbedding | None = None,
    source_mask: Array | None = None,
    query_mask: Array | None = None,
    projected_key: Array | None = None,
    projected_value: Array | None = None,
) -> Array:
    """Apply `MeasureAwareAttention` with optional RoPE and hoisted KV caches."""
    if (projected_key is None) != (projected_value is None):
        raise ValueError(
            "projected_key and projected_value must both be provided or both be None."
        )
    projected_query = attention.project_query(query)
    if rotary is not None:
        if query_coordinates is None:
            raise ValueError(
                "query_coordinates is required when rotary embeddings are active."
            )
        projected_query = rotary.apply(
            projected_query, query_coordinates, mask=query_mask
        )
    if projected_key is None:
        key_tensor, value_tensor = attention.project_source(source)
        if rotary is not None:
            if source_coordinates is None:
                raise ValueError(
                    "source_coordinates is required when rotary embeddings are active "
                    "without cached projected_key."
                )
            key_tensor = rotary.apply(key_tensor, source_coordinates, mask=source_mask)
    else:
        if projected_value is None:
            raise ValueError("projected_key and projected_value must both be provided.")
        key_tensor = projected_key
        value_tensor = projected_value
    return attention.attend_projected(
        projected_query,
        key_tensor,
        value_tensor,
        source_weights,
        source_mask=source_mask,
        query_mask=query_mask,
    )


__all__ = [
    "RotaryCoordDim",
    "RotaryFrequencyDim",
    "RotaryHeadDim",
    "RotaryPositionEmbedding",
    "attend_with_rotary",
]
