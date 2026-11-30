#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Conditioning, Perceiver pooling, latent blocks, and chunked field decoders."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import prod
from typing import final, Literal, TypedDict

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import DTypeLike

from ...._differentiation import DerivativeRegularity
from ...._doc import DOC_KEY0
from ...._dtype_names import real_precision_dtype_name, RealPrecisionDType
from ...._model import register_artifact_value
from ...._strict import StrictModule
from ...._trainable import ParameterOwner
from ...._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
)
from ....typing import PRNGKey
from ..._contracts import (
    AFFINE,
    compose_regularity,
    product_regularity,
    SMOOTH,
    sum_regularity,
)
from ...activations import activation_regularity
from ...layers._linear import Linear
from ...layers._measure_attention import (
    AttentionExecution,
    AttentionKernel,
    MeasureAwareAttention,
)
from ...layers._rotary import attend_with_rotary, RotaryPositionEmbedding
from ._attention import _measure_attention_regularity


class _AttentionOptions(TypedDict):
    num_heads: int
    head_dim: int
    kernel: AttentionKernel
    execution: AttentionExecution
    block_size: int | None
    accumulation_dtype: str
    dtype: RealPrecisionDType | None


class _ChanneledAttentionOptions(_AttentionOptions):
    source_channels: int
    query_channels: int
    out_channels: int


def _feature_norm(norm: eqx.nn.RMSNorm, values: Array, /) -> Array:
    array = jnp.asarray(values)
    flattened = array.reshape((-1, array.shape[-1]))
    return jax.vmap(norm)(flattened).reshape(array.shape)


def _scaled_normal(
    key: PRNGKey, shape: tuple[int, ...], dtype: RealPrecisionDType | None, /
) -> Array:
    """Standard-normal embeddings scaled by ``1/sqrt(shape[-1])`` in ``dtype``."""
    return jr.normal(key, shape, dtype=dtype) / jnp.sqrt(
        jnp.asarray(float(shape[-1]), dtype=dtype)
    )


def _masked(values: Array, mask: Array, /) -> Array:
    """Zero masked rows without ``0 * NaN`` contamination."""
    return jnp.where(mask[..., None], values, jnp.asarray(0.0, dtype=values.dtype))


def _feature_norm_regularity(norm: eqx.nn.RMSNorm, /) -> DerivativeRegularity | None:
    return SMOOTH if norm.eps > 0.0 else None


def _prepare_condition(
    condition: Array,
    case_shape: tuple[int, ...],
    tokens: int,
    condition_dim: int,
    /,
) -> Array:
    """Normalize per-case or per-token conditioning to ``(cases, 1|T, condition_dim)``."""
    array = jnp.asarray(condition)
    cases = prod(case_shape) if case_shape else 1
    if tuple(array.shape) == case_shape + (condition_dim,):
        return array.reshape((cases, 1, condition_dim))
    if tuple(array.shape) == case_shape + (tokens, condition_dim):
        return array.reshape((cases, tokens, condition_dim))
    if tuple(array.shape) == (cases, condition_dim):
        return array.reshape((cases, 1, condition_dim))
    if tuple(array.shape) == (cases, tokens, condition_dim):
        return array
    raise ValueError(
        "Condition tensor must have shape "
        f"{case_shape + (condition_dim,)} or {case_shape + (tokens, condition_dim)}; "
        f"got {array.shape}."
    )


def _apply_adaln_modulation(values: Array, shift: Array, scale: Array, /) -> Array:
    """Apply ``values * (1 + scale) + shift`` strictly in ``values.dtype``."""
    dtype = values.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    return values * (one + scale.astype(dtype)) + shift.astype(dtype)


def _broadcast_row_array(
    value: Array | None,
    *,
    leading: tuple[int, ...],
    tokens: int,
    batch: int,
    dtype: jnp.dtype,
    default_fill: float | bool,
    name: str,
) -> Array:
    if value is None:
        return jnp.full((batch, tokens), default_fill, dtype=dtype)
    array = jnp.asarray(value, dtype=dtype)
    if tuple(array.shape) == (tokens,):
        return jnp.broadcast_to(array[None, :], (batch, tokens))
    if tuple(array.shape) == leading + (tokens,):
        return array.reshape((batch, tokens))
    if tuple(array.shape) == (batch, tokens):
        return array
    raise ValueError(
        f"{name} must have shape {(tokens,)} or {leading + (tokens,)}; got {array.shape}."
    )


@final
class AdaLNZero(StrictModule, ParameterOwner):
    """Zero-initialized adaptive layer-normalization modulation head (DiT adaLN-Zero).

    Maps conditioning features ``(..., condition_dim)`` through ``SiLU`` and a
    zero-initialized linear projection into six modulation tensors
    ``(shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn)`` so
    every modulated residual block initializes as an exact identity map.

    ``dtype`` selects the real floating dtype of the projection parameters;
    ``None`` keeps JAX's default floating dtype.
    """

    projection: Linear
    condition_dim: int = eqx.field(static=True)
    width: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        condition_dim: int,
        width: int,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_condition = positive_integer(condition_dim, "condition_dim")
        resolved_width = positive_integer(width, "width")
        linear = Linear(
            in_size=resolved_condition,
            out_size=6 * resolved_width,
            activation=None,
            rwf=False,
            use_bias=True,
            bias_init_lim=0.0,
            dtype=param_dtype,
            key=key,
        )
        weight_dtype = jnp.asarray(linear.weight).dtype
        self.projection = eqx.tree_at(
            lambda layer: (layer.weight, layer.bias),
            linear,
            (
                jnp.zeros((6 * resolved_width, resolved_condition), dtype=weight_dtype),
                jnp.zeros((6 * resolved_width,), dtype=weight_dtype),
            ),
        )
        self.condition_dim = resolved_condition
        self.width = resolved_width

    def __call__(
        self,
        condition: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        array = jnp.asarray(condition)
        if array.ndim < 1 or array.shape[-1] != self.condition_dim:
            raise ValueError(
                f"AdaLNZero expected trailing condition_dim {self.condition_dim}; "
                f"got shape {array.shape}."
            )
        projected = self.projection(jnn.silu(array))
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = jnp.split(
            projected, 6, axis=-1
        )
        return shift_a, scale_a, gate_a, shift_f, scale_f, gate_f

    def _value_regularity(self) -> DerivativeRegularity | None:
        return SMOOTH


@final
class LatentTokenBlock(StrictModule, ParameterOwner):
    """Quadrature-aware pre-normalized transformer block for abstract or spatial tokens.

    Supports optional `RotaryPositionEmbedding` on spatial token coordinates and
    optional `AdaLNZero` conditioning without altering unconditioned execution
    when omitted.

    ``dtype`` selects the real floating dtype of the attention, normalization,
    conditioning, and feed-forward parameters; ``None`` keeps JAX's default
    floating dtype.
    """

    attention: MeasureAwareAttention
    attention_norm: eqx.nn.RMSNorm
    feed_forward_norm: eqx.nn.RMSNorm
    gate: Linear
    value: Linear
    output: Linear
    modulation: AdaLNZero | None
    rotary: RotaryPositionEmbedding | None
    width: int = eqx.field(static=True)
    condition_dim: int | None = eqx.field(static=True)

    def __init__(
        self,
        width: int,
        /,
        *,
        num_heads: int = 8,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        kernel: AttentionKernel = "softmax",
        execution: AttentionExecution = "auto",
        block_size: int | None = None,
        accumulation_dtype: str = "input",
        norm_eps: float = 1e-6,
        condition_dim: int | None = None,
        rotary: RotaryPositionEmbedding | None = None,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_width = positive_integer(width, "width")
        resolved_heads = positive_integer(num_heads, "num_heads")
        resolved_ffn_mult = finite_real_scalar(
            feed_forward_multiplier, "feed_forward_multiplier"
        )
        hidden = round(resolved_ffn_mult * resolved_width)
        if hidden <= 0:
            raise ValueError("feed_forward_multiplier must produce a positive width.")
        resolved_head_dim = (
            resolved_width // resolved_heads
            if head_dim is None
            else positive_integer(head_dim, "head_dim")
        )
        if head_dim is None and resolved_width % resolved_heads != 0:
            raise ValueError("Token width must be divisible by num_heads.")
        resolved_eps = finite_real_scalar(norm_eps, "norm_eps")
        if resolved_eps <= 0.0:
            raise ValueError("norm_eps must be positive.")
        resolved_condition: int | None = (
            None
            if condition_dim is None
            else positive_integer(condition_dim, "condition_dim")
        )
        if rotary is not None:
            if not isinstance(rotary, RotaryPositionEmbedding):
                raise TypeError("rotary must be a RotaryPositionEmbedding or None.")
            if rotary.head_dim != resolved_head_dim:
                raise ValueError(
                    f"rotary head_dim ({rotary.head_dim}) must match block head_dim "
                    f"({resolved_head_dim})."
                )

        if resolved_condition is None:
            attention_key, gate_key, value_key, output_key = jr.split(key, 4)
            modulation: AdaLNZero | None = None
        else:
            attention_key, gate_key, value_key, output_key, mod_key = jr.split(key, 5)
            modulation = AdaLNZero(
                condition_dim=resolved_condition,
                width=resolved_width,
                dtype=param_dtype,
                key=mod_key,
            )

        self.attention = MeasureAwareAttention(
            source_channels=resolved_width,
            query_channels=resolved_width,
            out_channels=resolved_width,
            num_heads=resolved_heads,
            head_dim=resolved_head_dim,
            kernel=kernel,
            execution=execution,
            block_size=block_size,
            accumulation_dtype=accumulation_dtype,
            dtype=param_dtype,
            key=attention_key,
        )
        self.attention_norm = eqx.nn.RMSNorm(
            resolved_width, eps=resolved_eps, use_bias=False, dtype=param_dtype
        )
        self.feed_forward_norm = eqx.nn.RMSNorm(
            resolved_width, eps=resolved_eps, use_bias=False, dtype=param_dtype
        )
        self.gate = Linear(
            in_size=resolved_width,
            out_size=hidden,
            activation=None,
            use_bias=False,
            dtype=param_dtype,
            key=gate_key,
        )
        self.value = Linear(
            in_size=resolved_width,
            out_size=hidden,
            activation=None,
            use_bias=False,
            dtype=param_dtype,
            key=value_key,
        )
        self.output = Linear(
            in_size=hidden,
            out_size=resolved_width,
            activation=None,
            use_bias=False,
            dtype=param_dtype,
            key=output_key,
        )
        self.modulation = modulation
        self.rotary = rotary
        self.width = resolved_width
        self.condition_dim = resolved_condition

    def _attend(
        self,
        normalized: Array,
        flattened_weights: Array,
        flattened_mask: Array,
        flattened_coords: Array | None,
        /,
    ) -> Array:
        if self.rotary is None:
            return self.attention(
                normalized,
                normalized,
                flattened_weights,
                source_mask=flattened_mask,
                query_mask=flattened_mask,
            )
        if flattened_coords is None:
            raise ValueError(
                "coordinates are required when LatentTokenBlock uses rotary embeddings."
            )
        return attend_with_rotary(
            self.attention,
            normalized,
            normalized,
            flattened_weights,
            source_coordinates=flattened_coords,
            query_coordinates=flattened_coords,
            rotary=self.rotary,
            source_mask=flattened_mask,
            query_mask=flattened_mask,
        )

    def __call__(
        self,
        values: Array,
        weights: Array,
        mask: Array,
        /,
        *,
        coordinates: Array | None = None,
        condition: Array | None = None,
    ) -> Array:
        array = jnp.asarray(values)
        case_shape = tuple(array.shape[:-2])
        cases = prod(case_shape) if case_shape else 1
        tokens = array.shape[-2]
        flattened = array.reshape((cases, tokens, self.width))
        flattened_weights = jnp.asarray(weights).reshape((cases, tokens))
        flattened_mask = jnp.asarray(mask, dtype=jnp.bool_).reshape((cases, tokens))
        flattened = _masked(flattened, flattened_mask)
        flattened_weights = jnp.where(
            flattened_mask,
            flattened_weights,
            jnp.asarray(0.0, dtype=flattened_weights.dtype),
        )
        flattened_coords: Array | None = None
        if self.rotary is not None:
            if coordinates is None:
                raise ValueError(
                    "coordinates are required when LatentTokenBlock uses rotary embeddings."
                )
            coords_arr = jnp.asarray(coordinates)
            expected_coords = case_shape + (tokens, self.rotary.coord_dim)
            if tuple(coords_arr.shape) == expected_coords:
                flattened_coords = coords_arr.reshape(
                    (cases, tokens, self.rotary.coord_dim)
                )
            elif tuple(coords_arr.shape) == (cases, tokens, self.rotary.coord_dim):
                flattened_coords = coords_arr
            else:
                raise ValueError(
                    f"LatentTokenBlock coordinates must have shape {expected_coords}; "
                    f"got {coords_arr.shape}."
                )
            flattened_coords = _masked(flattened_coords, flattened_mask)

        if self.modulation is None:
            if condition is not None:
                raise ValueError(
                    "condition was supplied to an unconditioned LatentTokenBlock."
                )
            normalized = _feature_norm(self.attention_norm, flattened)
            attended = self._attend(
                normalized, flattened_weights, flattened_mask, flattened_coords
            )
            updated = flattened + attended
            normalized = _feature_norm(self.feed_forward_norm, updated)
            feed_forward = self.output(
                jnn.silu(self.gate(normalized)) * self.value(normalized)
            )
            updated = _masked(updated + feed_forward, flattened_mask)
            return updated.reshape(array.shape)

        if condition is None:
            raise ValueError(
                "condition is required when LatentTokenBlock declares condition_dim."
            )
        if self.condition_dim is None:
            raise ValueError("Conditioned LatentTokenBlock requires condition_dim.")
        prepared_cond = _prepare_condition(
            condition, case_shape, tokens, self.condition_dim
        ).astype(flattened.dtype)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(
            prepared_cond
        )
        normalized = _apply_adaln_modulation(
            _feature_norm(self.attention_norm, flattened), shift_a, scale_a
        )
        attended = self._attend(
            normalized, flattened_weights, flattened_mask, flattened_coords
        )
        updated = flattened + gate_a.astype(attended.dtype) * attended
        normalized = _apply_adaln_modulation(
            _feature_norm(self.feed_forward_norm, updated), shift_f, scale_f
        )
        feed_forward = self.output(
            jnn.silu(self.gate(normalized)) * self.value(normalized)
        )
        updated = _masked(
            updated + gate_f.astype(feed_forward.dtype) * feed_forward,
            flattened_mask,
        )
        return updated.reshape(array.shape)

    def _value_regularity(self) -> DerivativeRegularity | None:
        attn_reg = _measure_attention_regularity(self.attention)
        if self.rotary is not None:
            attn_reg = compose_regularity(self.rotary._value_regularity(), attn_reg)
        attended = compose_regularity(
            _feature_norm_regularity(self.attention_norm),
            attn_reg,
        )
        feed_forward = compose_regularity(
            _feature_norm_regularity(self.feed_forward_norm),
            product_regularity(
                (
                    compose_regularity(
                        self.gate._value_regularity(), activation_regularity(jnn.silu)
                    ),
                    self.value._value_regularity(),
                )
            ),
            self.output._value_regularity(),
        )
        if self.modulation is not None:
            mod_reg = self.modulation._value_regularity()
            attended = product_regularity((mod_reg, attended))
            feed_forward = product_regularity((mod_reg, feed_forward))
        return compose_regularity(
            sum_regularity((AFFINE, attended)), sum_regularity((AFFINE, feed_forward))
        )


@final
class PerceiverPool(StrictModule, ParameterOwner):
    """Multi-layer learned-query Perceiver pooler with empty-support AD safety.

    Alternates measure-aware cross-attention from learned query latents into a
    variable-length masked sequence with latent self-attention (`LatentTokenBlock`).
    Rows with zero valid source support evaluate to exact zeros with finite zero
    derivatives at all orders (no ``0 * NaN`` contamination).

    ``dtype`` selects the real floating dtype of all parameters; ``None`` keeps
    JAX's default floating dtype.
    """

    latents: Array
    cross_query_norms: tuple[eqx.nn.RMSNorm, ...]
    cross_source_norms: tuple[eqx.nn.RMSNorm, ...]
    cross_attentions: tuple[MeasureAwareAttention, ...]
    self_blocks: tuple[tuple[LatentTokenBlock, ...], ...]
    output_norm: eqx.nn.RMSNorm
    in_channels: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    num_latents: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    self_depth: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        in_channels: int,
        width: int,
        num_latents: int,
        depth: int = 1,
        self_depth: int = 1,
        num_heads: int = 4,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        kernel: AttentionKernel = "softmax",
        execution: AttentionExecution = "auto",
        block_size: int | None = None,
        accumulation_dtype: str = "input",
        norm_eps: float = 1e-6,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_in = positive_integer(in_channels, "in_channels")
        resolved_width = positive_integer(width, "width")
        resolved_latents = positive_integer(num_latents, "num_latents")
        resolved_depth = positive_integer(depth, "depth")
        resolved_self_depth = nonnegative_integer(self_depth, "self_depth")
        resolved_heads = positive_integer(num_heads, "num_heads")
        resolved_head_dim = (
            resolved_width // resolved_heads
            if head_dim is None
            else positive_integer(head_dim, "head_dim")
        )
        if head_dim is None and resolved_width % resolved_heads != 0:
            raise ValueError("PerceiverPool width must be divisible by num_heads.")
        resolved_eps = finite_real_scalar(norm_eps, "norm_eps")
        if resolved_eps <= 0.0:
            raise ValueError("norm_eps must be positive.")
        resolved_ffn_mult = finite_real_scalar(
            feed_forward_multiplier, "feed_forward_multiplier"
        )
        if round(resolved_ffn_mult * resolved_width) <= 0:
            raise ValueError("feed_forward_multiplier must produce a positive width.")

        key_count = 1 + resolved_depth * (1 + resolved_self_depth)
        keys = iter(jr.split(key, key_count))
        self.latents = _scaled_normal(
            next(keys), (resolved_latents, resolved_width), param_dtype
        )
        self.cross_query_norms = tuple(
            eqx.nn.RMSNorm(
                resolved_width, eps=resolved_eps, use_bias=False, dtype=param_dtype
            )
            for _ in range(resolved_depth)
        )
        self.cross_source_norms = tuple(
            eqx.nn.RMSNorm(
                resolved_in, eps=resolved_eps, use_bias=False, dtype=param_dtype
            )
            for _ in range(resolved_depth)
        )
        self.cross_attentions = tuple(
            MeasureAwareAttention(
                source_channels=resolved_in,
                query_channels=resolved_width,
                out_channels=resolved_width,
                num_heads=resolved_heads,
                head_dim=resolved_head_dim,
                kernel=kernel,
                execution=execution,
                block_size=block_size,
                accumulation_dtype=accumulation_dtype,
                dtype=param_dtype,
                key=next(keys),
            )
            for _ in range(resolved_depth)
        )
        self.self_blocks = tuple(
            tuple(
                LatentTokenBlock(
                    resolved_width,
                    num_heads=resolved_heads,
                    head_dim=resolved_head_dim,
                    feed_forward_multiplier=resolved_ffn_mult,
                    kernel=kernel,
                    execution=execution,
                    block_size=block_size,
                    accumulation_dtype=accumulation_dtype,
                    norm_eps=resolved_eps,
                    dtype=param_dtype,
                    key=next(keys),
                )
                for _ in range(resolved_self_depth)
            )
            for _ in range(resolved_depth)
        )
        self.output_norm = eqx.nn.RMSNorm(
            resolved_width, eps=resolved_eps, use_bias=False, dtype=param_dtype
        )
        self.in_channels = resolved_in
        self.width = resolved_width
        self.num_latents = resolved_latents
        self.depth = resolved_depth
        self.self_depth = resolved_self_depth

    def __call__(
        self,
        values: Array,
        /,
        *,
        weights: Array | None = None,
        mask: Array | None = None,
    ) -> Array:
        array = jnp.asarray(values)
        if not jnp.issubdtype(array.dtype, jnp.floating):
            raise TypeError("PerceiverPool values must have floating dtype.")
        if array.ndim < 2 or array.shape[-1] != self.in_channels:
            raise ValueError(
                f"PerceiverPool expected shape (..., tokens, {self.in_channels}); "
                f"got {array.shape}."
            )
        leading = tuple(array.shape[:-2])
        source_count = array.shape[-2]
        if source_count <= 0:
            raise ValueError("PerceiverPool requires at least one source slot.")
        batch = prod(leading) if leading else 1
        flat_values = array.reshape((batch, source_count, self.in_channels))
        work_dtype = flat_values.dtype
        zero = jnp.asarray(0.0, dtype=work_dtype)

        flat_mask = _broadcast_row_array(
            mask,
            leading=leading,
            tokens=source_count,
            batch=batch,
            dtype=jnp.dtype(jnp.bool_),
            default_fill=True,
            name="mask",
        )
        flat_weights = _broadcast_row_array(
            weights,
            leading=leading,
            tokens=source_count,
            batch=batch,
            dtype=work_dtype,
            default_fill=1.0,
            name="weights",
        )
        effective_measure = jnp.where(
            flat_mask & jnp.isfinite(flat_weights) & (flat_weights > 0.0),
            flat_weights,
            zero,
        )
        active_source = effective_measure > 0.0
        has_source = jnp.any(active_source, axis=-1)
        safe_values = jnp.where(active_source[..., None], flat_values, zero)

        latents = jnp.broadcast_to(self.latents, (batch, self.num_latents, self.width))
        latent_mask = jnp.broadcast_to(has_source[:, None], (batch, self.num_latents))
        latent_weights = jnp.ones((batch, self.num_latents), dtype=latents.dtype)

        for layer_idx in range(self.depth):
            norm_q = _feature_norm(self.cross_query_norms[layer_idx], latents)
            norm_src = _feature_norm(self.cross_source_norms[layer_idx], safe_values)
            attended = self.cross_attentions[layer_idx](
                norm_src,
                norm_q,
                effective_measure,
                source_mask=active_source,
                query_mask=latent_mask,
            )
            latents = latents + attended
            for block in self.self_blocks[layer_idx]:
                latents = block(latents, latent_weights, latent_mask)

        latents = _feature_norm(self.output_norm, latents)
        latents = jnp.where(
            has_source[:, None, None], latents, jnp.asarray(0.0, dtype=latents.dtype)
        )
        return latents.reshape(leading + (self.num_latents, self.width))

    def _value_regularity(self) -> DerivativeRegularity | None:
        state: DerivativeRegularity | None = AFFINE
        for layer_idx in range(self.depth):
            cross = compose_regularity(
                sum_regularity(
                    (
                        compose_regularity(
                            state,
                            _feature_norm_regularity(self.cross_query_norms[layer_idx]),
                        ),
                        _feature_norm_regularity(self.cross_source_norms[layer_idx]),
                    )
                ),
                _measure_attention_regularity(self.cross_attentions[layer_idx]),
            )
            state = sum_regularity((state, cross))
            for block in self.self_blocks[layer_idx]:
                state = compose_regularity(state, block._value_regularity())
        return compose_regularity(state, _feature_norm_regularity(self.output_norm))


@dataclass(frozen=True, slots=True)
class _DecoderConfig:
    param_dtype: RealPrecisionDType | None
    coord_dim: int
    width: int
    depth: int
    num_heads: int
    head_dim: int
    hidden: int
    out_channels: int
    out_size: int | Literal["scalar"]
    norm_eps: float
    condition_dim: int | None
    query_chunk_size: int | None
    query_workspace_bytes: int


@dataclass(frozen=True, slots=True)
class _DecoderLayers:
    query_lift: Linear
    cross_query_norms: tuple[eqx.nn.RMSNorm, ...]
    cross_source_norms: tuple[eqx.nn.RMSNorm, ...]
    cross_attentions: tuple[MeasureAwareAttention, ...]
    feed_forward_norms: tuple[eqx.nn.RMSNorm, ...]
    gates: tuple[Linear, ...]
    values: tuple[Linear, ...]
    ffn_outputs: tuple[Linear, ...]
    modulations: tuple[AdaLNZero, ...]
    final_norm: eqx.nn.RMSNorm
    projection: Linear


def _validate_decoder_config(
    *,
    coord_dim: int,
    width: int,
    out_size: int | Literal["scalar"],
    depth: int,
    num_heads: int,
    head_dim: int | None,
    feed_forward_multiplier: float,
    norm_eps: float,
    rotary: RotaryPositionEmbedding | None,
    condition_dim: int | None,
    query_chunk_size: int | None,
    query_workspace_bytes: int,
    dtype: DTypeLike | None,
) -> _DecoderConfig:
    param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
    resolved_coord_dim = positive_integer(coord_dim, "coord_dim")
    resolved_width = positive_integer(width, "width")
    resolved_depth = positive_integer(depth, "depth")
    resolved_heads = positive_integer(num_heads, "num_heads")
    if out_size == "scalar":
        resolved_out_size: int | Literal["scalar"] = "scalar"
        resolved_out_channels = 1
    else:
        resolved_out_channels = positive_integer(out_size, "out_size")
        resolved_out_size = resolved_out_channels
    resolved_head_dim = (
        resolved_width // resolved_heads
        if head_dim is None
        else positive_integer(head_dim, "head_dim")
    )
    if head_dim is None and resolved_width % resolved_heads != 0:
        raise ValueError("AnchoredFieldDecoder width must be divisible by num_heads.")
    resolved_ffn_mult = finite_real_scalar(
        feed_forward_multiplier, "feed_forward_multiplier"
    )
    hidden = round(resolved_ffn_mult * resolved_width)
    if hidden <= 0:
        raise ValueError("feed_forward_multiplier must produce a positive width.")
    resolved_eps = finite_real_scalar(norm_eps, "norm_eps")
    if resolved_eps <= 0.0:
        raise ValueError("norm_eps must be positive.")
    if rotary is not None:
        if not isinstance(rotary, RotaryPositionEmbedding):
            raise TypeError("rotary must be a RotaryPositionEmbedding or None.")
        if rotary.coord_dim != resolved_coord_dim:
            raise ValueError(
                f"rotary coord_dim ({rotary.coord_dim}) must match decoder "
                f"coord_dim ({resolved_coord_dim})."
            )
        if rotary.head_dim != resolved_head_dim:
            raise ValueError(
                f"rotary head_dim ({rotary.head_dim}) must match decoder "
                f"head_dim ({resolved_head_dim})."
            )
    resolved_condition: int | None = (
        None
        if condition_dim is None
        else positive_integer(condition_dim, "condition_dim")
    )
    resolved_chunk: int | None = (
        None
        if query_chunk_size is None
        else positive_integer(query_chunk_size, "query_chunk_size")
    )
    resolved_workspace = positive_integer(query_workspace_bytes, "query_workspace_bytes")
    return _DecoderConfig(
        param_dtype=param_dtype,
        coord_dim=resolved_coord_dim,
        width=resolved_width,
        depth=resolved_depth,
        num_heads=resolved_heads,
        head_dim=resolved_head_dim,
        hidden=hidden,
        out_channels=resolved_out_channels,
        out_size=resolved_out_size,
        norm_eps=resolved_eps,
        condition_dim=resolved_condition,
        query_chunk_size=resolved_chunk,
        query_workspace_bytes=resolved_workspace,
    )


def _build_decoder_ffn_layers(
    config: _DecoderConfig,
    keys: Iterator[PRNGKey],
    /,
) -> tuple[
    tuple[eqx.nn.RMSNorm, ...],
    tuple[Linear, ...],
    tuple[Linear, ...],
    tuple[Linear, ...],
    tuple[AdaLNZero, ...],
]:
    feed_forward_norms = tuple(
        eqx.nn.RMSNorm(
            config.width,
            eps=config.norm_eps,
            use_bias=False,
            dtype=config.param_dtype,
        )
        for _ in range(config.depth)
    )
    gates = tuple(
        Linear(
            in_size=config.width,
            out_size=config.hidden,
            activation=None,
            use_bias=False,
            dtype=config.param_dtype,
            key=next(keys),
        )
        for _ in range(config.depth)
    )
    values = tuple(
        Linear(
            in_size=config.width,
            out_size=config.hidden,
            activation=None,
            use_bias=False,
            dtype=config.param_dtype,
            key=next(keys),
        )
        for _ in range(config.depth)
    )
    ffn_outputs = tuple(
        Linear(
            in_size=config.hidden,
            out_size=config.width,
            activation=None,
            use_bias=False,
            dtype=config.param_dtype,
            key=next(keys),
        )
        for _ in range(config.depth)
    )
    modulations = (
        ()
        if config.condition_dim is None
        else tuple(
            AdaLNZero(
                condition_dim=config.condition_dim,
                width=config.width,
                dtype=config.param_dtype,
                key=next(keys),
            )
            for _ in range(config.depth)
        )
    )
    return feed_forward_norms, gates, values, ffn_outputs, modulations


def _build_decoder_layers(
    config: _DecoderConfig,
    *,
    kernel: AttentionKernel,
    execution: AttentionExecution,
    block_size: int | None,
    accumulation_dtype: str,
    key: PRNGKey,
) -> _DecoderLayers:
    per_layer_keys = 4 + (1 if config.condition_dim is not None else 0)
    keys = iter(jr.split(key, 2 + config.depth * per_layer_keys))
    query_lift = Linear(
        in_size=config.coord_dim,
        out_size=config.width,
        activation=jnn.gelu,
        dtype=config.param_dtype,
        key=next(keys),
    )
    cross_query_norms = tuple(
        eqx.nn.RMSNorm(
            config.width,
            eps=config.norm_eps,
            use_bias=False,
            dtype=config.param_dtype,
        )
        for _ in range(config.depth)
    )
    cross_source_norms = tuple(
        eqx.nn.RMSNorm(
            config.width,
            eps=config.norm_eps,
            use_bias=False,
            dtype=config.param_dtype,
        )
        for _ in range(config.depth)
    )
    cross_attentions = tuple(
        MeasureAwareAttention(
            source_channels=config.width,
            query_channels=config.width,
            out_channels=config.width,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            kernel=kernel,
            execution=execution,
            block_size=block_size,
            attention_workspace_bytes=config.query_workspace_bytes,
            accumulation_dtype=accumulation_dtype,
            dtype=config.param_dtype,
            key=next(keys),
        )
        for _ in range(config.depth)
    )
    feed_forward_norms, gates, values, ffn_outputs, modulations = (
        _build_decoder_ffn_layers(config, keys)
    )
    final_norm = eqx.nn.RMSNorm(
        config.width,
        eps=config.norm_eps,
        use_bias=False,
        dtype=config.param_dtype,
    )
    projection = Linear(
        in_size=config.width,
        out_size=config.out_channels,
        activation=None,
        dtype=config.param_dtype,
        key=next(keys),
    )
    return _DecoderLayers(
        query_lift=query_lift,
        cross_query_norms=cross_query_norms,
        cross_source_norms=cross_source_norms,
        cross_attentions=cross_attentions,
        feed_forward_norms=feed_forward_norms,
        gates=gates,
        values=values,
        ffn_outputs=ffn_outputs,
        modulations=modulations,
        final_norm=final_norm,
        projection=projection,
    )


@final
class AnchoredFieldDecoder(StrictModule, ParameterOwner):
    """Multi-layer pre-RMSNorm cross-attention + SwiGLU decoder with KV caching and tiling.

    Hoists per-layer anchor ``(K, V)`` projections (and anchor RoPE) once via
    :meth:`project_context`, then decodes arbitrary query point clouds either
    directly or through a compiled ``jax.lax.map`` tiled loop bounded by
    ``query_chunk_size`` with clamped tail indices and explicit validity masking.

    ``dtype`` selects the real floating dtype of all learned parameters;
    ``None`` keeps JAX's default floating dtype.
    """

    query_lift: Linear
    cross_query_norms: tuple[eqx.nn.RMSNorm, ...]
    cross_source_norms: tuple[eqx.nn.RMSNorm, ...]
    cross_attentions: tuple[MeasureAwareAttention, ...]
    feed_forward_norms: tuple[eqx.nn.RMSNorm, ...]
    gates: tuple[Linear, ...]
    values: tuple[Linear, ...]
    ffn_outputs: tuple[Linear, ...]
    modulations: tuple[AdaLNZero, ...]
    final_norm: eqx.nn.RMSNorm
    projection: Linear
    rotary: RotaryPositionEmbedding | None
    coord_dim: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)
    condition_dim: int | None = eqx.field(static=True)
    query_chunk_size: int | None = eqx.field(static=True)
    query_workspace_bytes: int = eqx.field(static=True)

    # Flat keyword-only constructor surface keeps public decoder options explicit.
    def __init__(
        self,
        *,
        coord_dim: int,
        width: int,
        out_size: int | Literal["scalar"],
        depth: int = 1,
        num_heads: int = 8,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        kernel: AttentionKernel = "softmax",
        execution: AttentionExecution = "auto",
        block_size: int | None = None,
        accumulation_dtype: str = "input",
        norm_eps: float = 1e-6,
        rotary: RotaryPositionEmbedding | None = None,
        condition_dim: int | None = None,
        query_chunk_size: int | None = None,
        query_workspace_bytes: int = 4 * 1024 * 1024,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        config = _validate_decoder_config(
            coord_dim=coord_dim,
            width=width,
            out_size=out_size,
            depth=depth,
            num_heads=num_heads,
            head_dim=head_dim,
            feed_forward_multiplier=feed_forward_multiplier,
            norm_eps=norm_eps,
            rotary=rotary,
            condition_dim=condition_dim,
            query_chunk_size=query_chunk_size,
            query_workspace_bytes=query_workspace_bytes,
            dtype=dtype,
        )
        layers = _build_decoder_layers(
            config,
            kernel=kernel,
            execution=execution,
            block_size=block_size,
            accumulation_dtype=accumulation_dtype,
            key=key,
        )
        self.query_lift = layers.query_lift
        self.cross_query_norms = layers.cross_query_norms
        self.cross_source_norms = layers.cross_source_norms
        self.cross_attentions = layers.cross_attentions
        self.feed_forward_norms = layers.feed_forward_norms
        self.gates = layers.gates
        self.values = layers.values
        self.ffn_outputs = layers.ffn_outputs
        self.modulations = layers.modulations
        self.final_norm = layers.final_norm
        self.projection = layers.projection
        self.rotary = rotary
        self.coord_dim = config.coord_dim
        self.width = config.width
        self.depth = config.depth
        self.out_channels = config.out_channels
        self.out_size = config.out_size
        self.condition_dim = config.condition_dim
        self.query_chunk_size = config.query_chunk_size
        self.query_workspace_bytes = config.query_workspace_bytes

    def project_context(
        self,
        anchor_values: Array,
        anchor_coordinates: Array | None = None,
        /,
        *,
        anchor_mask: Array | None = None,
    ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
        """Project and optionally rotate per-layer anchor ``(K, V)`` tensors once."""
        anchors = jnp.asarray(anchor_values)
        if anchors.ndim < 2 or anchors.shape[-1] != self.width:
            raise ValueError(
                f"AnchoredFieldDecoder expected anchor values ending in "
                f"(num_anchors, {self.width}); got {anchors.shape}."
            )
        case_shape = tuple(anchors.shape[:-2])
        cases = prod(case_shape) if case_shape else 1
        num_anchors = anchors.shape[-2]
        flat_anchors = anchors.reshape((cases, num_anchors, self.width))
        flat_coords: Array | None = None
        if self.rotary is not None:
            if anchor_coordinates is None:
                raise ValueError(
                    "anchor_coordinates is required when AnchoredFieldDecoder uses "
                    "rotary embeddings."
                )
            coords_arr = jnp.asarray(anchor_coordinates)
            expected = case_shape + (num_anchors, self.coord_dim)
            if tuple(coords_arr.shape) != expected:
                raise ValueError(
                    f"anchor_coordinates must have shape {expected}; got {coords_arr.shape}."
                )
            flat_coords = coords_arr.reshape((cases, num_anchors, self.coord_dim))

        flat_mask: Array | None = None
        if anchor_mask is not None:
            mask_arr = jnp.asarray(anchor_mask, dtype=jnp.bool_)
            expected_mask = case_shape + (num_anchors,)
            if tuple(mask_arr.shape) == expected_mask:
                flat_mask = mask_arr.reshape((cases, num_anchors))
            elif tuple(mask_arr.shape) == (cases, num_anchors):
                flat_mask = mask_arr
            else:
                raise ValueError(
                    f"anchor_mask must have shape {expected_mask}; got {mask_arr.shape}."
                )
            flat_anchors = _masked(flat_anchors, flat_mask)
            if flat_coords is not None:
                flat_coords = _masked(flat_coords, flat_mask)

        projected_keys: list[Array] = []
        projected_values: list[Array] = []
        for idx in range(self.depth):
            norm_source = _feature_norm(self.cross_source_norms[idx], flat_anchors)
            key_tensor, value_tensor = self.cross_attentions[idx].project_source(
                norm_source
            )
            if self.rotary is not None:
                if flat_coords is None:
                    raise ValueError(
                        "anchor_coordinates is required for rotary decoding."
                    )
                key_tensor = self.rotary.apply(key_tensor, flat_coords, mask=flat_mask)
            head_shape = (
                self.cross_attentions[idx].num_heads,
                self.cross_attentions[idx].head_dim,
            )
            projected_keys.append(
                key_tensor.reshape(case_shape + (num_anchors,) + head_shape)
            )
            projected_values.append(
                value_tensor.reshape(case_shape + (num_anchors,) + head_shape)
            )
        return tuple(projected_keys), tuple(projected_values)

    def _resolve_projected_kv(
        self,
        anchors: Array,
        anchor_coordinates: Array | None,
        projected_keys: Sequence[Array],
        projected_values: Sequence[Array],
        *,
        anchor_mask: Array | None = None,
        case_shape: tuple[int, ...],
        cases: int,
        num_anchors: int,
    ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
        if not projected_keys and not projected_values:
            raw_keys, raw_values = self.project_context(
                anchors, anchor_coordinates, anchor_mask=anchor_mask
            )
        else:
            if len(projected_keys) != self.depth or len(projected_values) != self.depth:
                raise ValueError(
                    f"AnchoredFieldDecoder requires {self.depth} cached key/value "
                    f"layers; got {len(projected_keys)} keys and {len(projected_values)} values."
                )
            raw_keys = tuple(jnp.asarray(k) for k in projected_keys)
            raw_values = tuple(jnp.asarray(v) for v in projected_values)

        flat_keys: list[Array] = []
        flat_values: list[Array] = []
        for idx in range(self.depth):
            heads = self.cross_attentions[idx].num_heads
            head_dim = self.cross_attentions[idx].head_dim
            expected_shaped = case_shape + (num_anchors, heads, head_dim)
            expected_flat = (cases, num_anchors, heads, head_dim)
            key_arr = raw_keys[idx]
            val_arr = raw_values[idx]
            if tuple(key_arr.shape) not in (expected_shaped, expected_flat):
                raise ValueError(
                    f"Cached key layer {idx} must have shape {expected_shaped}; "
                    f"got {key_arr.shape}."
                )
            if tuple(val_arr.shape) not in (expected_shaped, expected_flat):
                raise ValueError(
                    f"Cached value layer {idx} must have shape {expected_shaped}; "
                    f"got {val_arr.shape}."
                )
            flat_keys.append(key_arr.reshape(expected_flat))
            flat_values.append(val_arr.reshape(expected_flat))
        return tuple(flat_keys), tuple(flat_values)

    def _resolve_modulations(
        self,
        condition: Array | None,
        *,
        case_shape: tuple[int, ...],
        cases: int,
        dtype: jnp.dtype,
    ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], ...]:
        if not self.modulations:
            if condition is not None:
                raise ValueError(
                    "condition was supplied to an unconditioned AnchoredFieldDecoder."
                )
            return ()
        if condition is None or self.condition_dim is None:
            raise ValueError(
                "condition is required when AnchoredFieldDecoder declares condition_dim."
            )
        array = jnp.asarray(condition, dtype=dtype)
        if tuple(array.shape) == case_shape + (self.condition_dim,):
            cond = array.reshape((cases, 1, self.condition_dim))
        elif tuple(array.shape) == (cases, self.condition_dim):
            cond = array.reshape((cases, 1, self.condition_dim))
        else:
            raise ValueError(
                f"AnchoredFieldDecoder condition must have shape "
                f"{case_shape + (self.condition_dim,)}; got {array.shape}."
            )
        return tuple(mod(cond) for mod in self.modulations)

    def _decode_block(
        self,
        chunk_coords: Array,
        chunk_mask: Array,
        flat_anchors: Array,
        flat_anchor_weights: Array,
        flat_anchor_mask: Array,
        keys_flat: tuple[Array, ...],
        values_flat: tuple[Array, ...],
        mods: tuple[tuple[Array, Array, Array, Array, Array, Array], ...],
        /,
    ) -> Array:
        work_dtype = flat_anchors.dtype
        coords_work = chunk_coords.astype(work_dtype)
        safe_coords = jnp.where(
            chunk_mask[..., None],
            coords_work,
            jnp.asarray(0.0, dtype=work_dtype),
        )
        hidden = _masked(self.query_lift(safe_coords), chunk_mask)
        for idx in range(self.depth):
            if mods:
                shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mods[idx]
                norm_q = _apply_adaln_modulation(
                    _feature_norm(self.cross_query_norms[idx], hidden), shift_a, scale_a
                )
            else:
                norm_q = _feature_norm(self.cross_query_norms[idx], hidden)
            attended = attend_with_rotary(
                self.cross_attentions[idx],
                flat_anchors,
                norm_q,
                flat_anchor_weights,
                query_coordinates=safe_coords if self.rotary is not None else None,
                rotary=self.rotary,
                source_mask=flat_anchor_mask,
                query_mask=chunk_mask,
                projected_key=keys_flat[idx],
                projected_value=values_flat[idx],
            )
            if mods:
                _, _, gate_a, shift_f, scale_f, gate_f = mods[idx]
                hidden = hidden + gate_a.astype(attended.dtype) * attended
                norm_f = _apply_adaln_modulation(
                    _feature_norm(self.feed_forward_norms[idx], hidden), shift_f, scale_f
                )
                ffn = self.ffn_outputs[idx](
                    jnn.silu(self.gates[idx](norm_f)) * self.values[idx](norm_f)
                )
                hidden = _masked(hidden + gate_f.astype(ffn.dtype) * ffn, chunk_mask)
            else:
                hidden = hidden + attended
                norm_f = _feature_norm(self.feed_forward_norms[idx], hidden)
                ffn = self.ffn_outputs[idx](
                    jnn.silu(self.gates[idx](norm_f)) * self.values[idx](norm_f)
                )
                hidden = _masked(hidden + ffn, chunk_mask)
        decoded = _feature_norm(self.final_norm, hidden)
        return _masked(self.projection(decoded), chunk_mask)

    def __call__(
        self,
        anchor_values: Array,
        anchor_weights: Array,
        anchor_mask: Array,
        query_coordinates: Array,
        query_mask: Array,
        /,
        *,
        anchor_coordinates: Array | None = None,
        condition: Array | None = None,
        projected_keys: Sequence[Array] = (),
        projected_values: Sequence[Array] = (),
    ) -> Array:
        anchors = jnp.asarray(anchor_values)
        if anchors.ndim < 2 or anchors.shape[-1] != self.width:
            raise ValueError(
                f"AnchoredFieldDecoder expected anchor values ending in "
                f"(num_anchors, {self.width}); got {anchors.shape}."
            )
        case_shape = tuple(anchors.shape[:-2])
        case_ndim = len(case_shape)
        cases = prod(case_shape) if case_shape else 1
        num_anchors = anchors.shape[-2]

        weights_arr = jnp.asarray(anchor_weights)
        if tuple(weights_arr.shape) != case_shape + (num_anchors,):
            raise ValueError(
                f"anchor_weights must have shape {case_shape + (num_anchors,)}; "
                f"got {weights_arr.shape}."
            )
        mask_arr = jnp.asarray(anchor_mask, dtype=jnp.bool_)
        if tuple(mask_arr.shape) != case_shape + (num_anchors,):
            raise ValueError(
                f"anchor_mask must have shape {case_shape + (num_anchors,)}; "
                f"got {mask_arr.shape}."
            )

        q_coords = jnp.asarray(query_coordinates)
        if (
            q_coords.ndim < case_ndim + 2
            or tuple(q_coords.shape[:case_ndim]) != case_shape
            or q_coords.shape[-1] != self.coord_dim
        ):
            raise ValueError(
                "query_coordinates must have shape "
                f"{case_shape} + query_sample_shape + ({self.coord_dim},); "
                f"got {q_coords.shape}."
            )
        query_sample_shape = tuple(q_coords.shape[case_ndim:-1])
        query_count = prod(query_sample_shape)
        if query_count <= 0:
            raise ValueError("AnchoredFieldDecoder requires at least one query point.")
        q_mask = jnp.asarray(query_mask, dtype=jnp.bool_)
        if tuple(q_mask.shape) != case_shape + query_sample_shape:
            raise ValueError(
                f"query_mask must have shape {case_shape + query_sample_shape}; "
                f"got {q_mask.shape}."
            )

        flat_anchor_mask = mask_arr.reshape((cases, num_anchors))
        flat_anchors = _masked(
            anchors.reshape((cases, num_anchors, self.width)), flat_anchor_mask
        )
        flat_anchor_weights = jnp.where(
            flat_anchor_mask,
            weights_arr.reshape((cases, num_anchors)),
            jnp.asarray(0.0, dtype=weights_arr.dtype),
        )
        flat_q_coords = q_coords.reshape((cases, query_count, self.coord_dim))
        flat_q_mask = q_mask.reshape((cases, query_count))

        keys_flat, values_flat = self._resolve_projected_kv(
            anchors,
            anchor_coordinates,
            projected_keys,
            projected_values,
            anchor_mask=flat_anchor_mask,
            case_shape=case_shape,
            cases=cases,
            num_anchors=num_anchors,
        )
        mods = self._resolve_modulations(
            condition,
            case_shape=case_shape,
            cases=cases,
            dtype=flat_anchors.dtype,
        )

        if self.query_chunk_size is None or query_count <= self.query_chunk_size:
            output = self._decode_block(
                flat_q_coords,
                flat_q_mask,
                flat_anchors,
                flat_anchor_weights,
                flat_anchor_mask,
                keys_flat,
                values_flat,
                mods,
            )
        else:
            tile = self.query_chunk_size
            num_blocks = (query_count + tile - 1) // tile

            def run_block(block_index: Array) -> Array:
                ids = block_index * tile + jnp.arange(tile, dtype=jnp.int32)
                safe_ids = jnp.minimum(ids, query_count - 1)
                chunk_coords = flat_q_coords[:, safe_ids, :]
                chunk_mask = flat_q_mask[:, safe_ids] & (ids < query_count)[None, :]
                return self._decode_block(
                    chunk_coords,
                    chunk_mask,
                    flat_anchors,
                    flat_anchor_weights,
                    flat_anchor_mask,
                    keys_flat,
                    values_flat,
                    mods,
                )

            blocks = jax.lax.map(run_block, jnp.arange(num_blocks, dtype=jnp.int32))
            output = blocks.swapaxes(0, 1).reshape(
                (cases, num_blocks * tile, self.out_channels)
            )[:, :query_count, :]

        shaped = output.reshape(case_shape + query_sample_shape + (self.out_channels,))
        return shaped[..., 0] if self.out_size == "scalar" else shaped

    def _value_regularity(
        self,
        anchor_regularity: DerivativeRegularity | None = SMOOTH,
        /,
    ) -> DerivativeRegularity | None:
        query_reg = self.query_lift._value_regularity()
        for idx in range(self.depth):
            attn_reg = _measure_attention_regularity(self.cross_attentions[idx])
            if self.rotary is not None:
                attn_reg = compose_regularity(self.rotary._value_regularity(), attn_reg)
            cross = compose_regularity(
                sum_regularity(
                    (
                        compose_regularity(
                            query_reg,
                            _feature_norm_regularity(self.cross_query_norms[idx]),
                        ),
                        compose_regularity(
                            anchor_regularity,
                            _feature_norm_regularity(self.cross_source_norms[idx]),
                        ),
                    )
                ),
                attn_reg,
            )
            ffn = compose_regularity(
                _feature_norm_regularity(self.feed_forward_norms[idx]),
                product_regularity(
                    (
                        compose_regularity(
                            self.gates[idx]._value_regularity(),
                            activation_regularity(jnn.silu),
                        ),
                        self.values[idx]._value_regularity(),
                    )
                ),
                self.ffn_outputs[idx]._value_regularity(),
            )
            if self.modulations:
                mod_reg = self.modulations[idx]._value_regularity()
                cross = product_regularity((mod_reg, cross))
                ffn = product_regularity((mod_reg, ffn))
            query_reg = sum_regularity((query_reg, cross))
            query_reg = compose_regularity(query_reg, sum_regularity((AFFINE, ffn)))
        return compose_regularity(
            query_reg,
            _feature_norm_regularity(self.final_norm),
            self.projection._value_regularity(),
        )


register_artifact_value("equinox.nn:RMSNorm", eqx.nn.RMSNorm)
register_artifact_value("phydrax.operator.layer:AdaLNZero", AdaLNZero)
register_artifact_value("phydrax.operator.layer:LatentTokenBlock", LatentTokenBlock)
register_artifact_value("phydrax.operator.layer:PerceiverPool", PerceiverPool)
register_artifact_value(
    "phydrax.operator.layer:AnchoredFieldDecoder", AnchoredFieldDecoder
)


__all__ = [
    "AdaLNZero",
    "AnchoredFieldDecoder",
    "LatentTokenBlock",
    "PerceiverPool",
]
