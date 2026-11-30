#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""CAD-Native Transformer Operator (CANTO) and gauge-invariant NURBS tokenizer."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import assert_never, ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import DTypeLike

from phydrax._differentiation import DerivativeRegularity
from phydrax._doc import DOC_KEY0
from phydrax._dtype_names import real_precision_dtype_name, RealPrecisionDType
from phydrax._frozendict import frozendict
from phydrax._model import register_artifact_value
from phydrax._strict import StrictModule
from phydrax._trainable import ParameterOwner
from phydrax._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
)
from phydrax.nn._contracts import (
    AFFINE,
    compose_regularity,
    sum_regularity,
)
from phydrax.nn._keys import EvalKey
from phydrax.nn.layers._linear import Linear
from phydrax.nn.layers._measure_attention import (
    AttentionExecution,
    AttentionKernel,
    MeasureAwareAttention,
)
from phydrax.nn.layers._rotary import RotaryPositionEmbedding
from phydrax.nn.operator.branches import (
    apply_branch_interactions,
    bidirectional_branch_interactions,
    BranchedEncodedOperatorState,
    BranchInteractionSpec,
    OperatorBranchGraph,
    OperatorBranchSpec,
)
from phydrax.nn.operator.capabilities import ConfiguredOperatorContract
from phydrax.nn.operator.context import (
    EncodedOperatorState,
    operator_context_fingerprint,
)
from phydrax.nn.operator.data import (
    FunctionSamples,
    NURBSPatchSamples,
    OperatorBatch,
    OperatorFieldBatch,
    OperatorOutputSpec,
    OperatorPrediction,
)
from phydrax.nn.operator.encoded import AbstractEncodedOperatorModel
from phydrax.nn.operator.layers._attention import _measure_attention_regularity
from phydrax.nn.operator.layers._pooling import (
    _ChanneledAttentionOptions,
    _feature_norm,
    _feature_norm_regularity,
    _masked,
    _scaled_normal,
    AnchoredFieldDecoder,
    LatentTokenBlock,
    PerceiverPool,
)
from phydrax.typing import parse, PRNGKey

from ._upt import (
    _branch_input_channels,
    _extract_global_condition,
    _flatten_function_values,
    _flatten_geometry,
    LatentTokenProcessor,
)


PatchTokenizerMode: TypeAlias = Literal["perceiver", "fixed_grid"]
PatchMeasureMode: TypeAlias = Literal["area", "uniform"]


def _canonical_control_features(
    control_points: Array,
    control_weights: Array,
    control_param_coords: Array,
    active_ctrl: Array,
    work_dtype: jnp.dtype,
    /,
) -> Array:
    """Build gauge-invariant control features ``(cp, w / mean_active(w), greville)``."""
    zero = jnp.asarray(0.0, dtype=work_dtype)
    one = jnp.asarray(1.0, dtype=work_dtype)
    cp_safe = jnp.where(active_ctrl[..., None], control_points.astype(work_dtype), zero)
    cpc_safe = jnp.where(
        active_ctrl[..., None], control_param_coords.astype(work_dtype), zero
    )
    cw_active = jnp.where(active_ctrl, control_weights.astype(work_dtype), zero)
    ctrl_count = jnp.sum(active_ctrl.astype(work_dtype), axis=-1, keepdims=True)
    safe_count = jnp.where(ctrl_count > zero, ctrl_count, one)
    mean_cw = jnp.sum(cw_active, axis=-1, keepdims=True) / safe_count
    safe_mean = jnp.where(mean_cw > zero, mean_cw, one)
    w_norm = jnp.where(active_ctrl, cw_active / safe_mean, zero)
    return jnp.concatenate((cp_safe, w_norm[..., None], cpc_safe), axis=-1)


def _canonical_knot_features(
    knot_vector: Array,
    active_km: Array,
    work_dtype: jnp.dtype,
    /,
) -> Array:
    """Build affine- and padding-invariant knot features ``(u_norm, idx_norm, 1/(idx+1))``."""
    zero = jnp.asarray(0.0, dtype=work_dtype)
    one = jnp.asarray(1.0, dtype=work_dtype)
    kv_clean = jnp.where(active_km, knot_vector.astype(work_dtype), zero)
    first_idx = jnp.argmax(active_km, axis=-1, keepdims=True)
    first_val = jnp.take_along_axis(kv_clean, first_idx, axis=-1)
    safe_kv = jnp.where(active_km, kv_clean, first_val)
    u_min = jnp.min(safe_kv, axis=-1, keepdims=True)
    u_max = jnp.max(safe_kv, axis=-1, keepdims=True)
    span = u_max - u_min
    safe_span = jnp.where(span > zero, span, one)
    u_norm = jnp.where(active_km, (safe_kv - u_min) / safe_span, zero)

    active_idx = jnp.where(
        active_km,
        jnp.cumsum(active_km.astype(jnp.int32), axis=-1).astype(work_dtype) - one,
        zero,
    )
    active_count = jnp.sum(active_km.astype(work_dtype), axis=-1, keepdims=True)
    idx_denom = jnp.maximum(active_count - one, one)
    idx_norm = jnp.where(active_km, active_idx / idx_denom, zero)
    inv_idx = jnp.where(active_km, one / (active_idx + one), zero)
    return jnp.stack((u_norm, idx_norm, inv_idx), axis=-1)


def _canonical_patch_weights(
    samples: NURBSPatchSamples,
    measure_mode: PatchMeasureMode,
    case_shape: tuple[int, ...],
    work_dtype: jnp.dtype,
    /,
) -> Array:
    match measure_mode:
        case "area":
            return samples.weights(normalized=False, case_shape=case_shape).astype(
                work_dtype
            )
        case "uniform":
            return samples.mask_array(case_shape=case_shape).astype(work_dtype)
        case _:
            assert_never(measure_mode)


@dataclass(frozen=True, slots=True)
class _TokenizerParts:
    degree_embeddings: Array
    patch_feature_lift: Linear | None
    control_pool: PerceiverPool | None
    knot_pools: tuple[PerceiverPool, ...]
    fusion_hidden: Linear | None
    fusion_out: Linear
    fixed_control_count: int | None
    fixed_knot_lengths: tuple[int, ...] | None


def _build_perceiver_tokenizer_parts(
    *,
    param_dim: int,
    width: int,
    max_degree: int,
    patch_feature_channels: int,
    ctrl_feature_dim: int,
    control_latents: int,
    knot_latents: int,
    pool_depth: int,
    pool_self_depth: int,
    num_heads: int,
    head_dim: int | None,
    feed_forward_multiplier: float,
    attention_kernel: AttentionKernel,
    attention_execution: AttentionExecution,
    attention_block_size: int | None,
    accumulation_dtype: str,
    norm_eps: float,
    fixed_control_count: int | None,
    fixed_knot_lengths: Sequence[int] | None,
    param_dtype: RealPrecisionDType | None,
    key: PRNGKey,
) -> _TokenizerParts:
    if fixed_control_count is not None or fixed_knot_lengths is not None:
        raise ValueError(
            "fixed_control_count and fixed_knot_lengths are only valid "
            "when mode='fixed_grid'."
        )
    resolved_ctrl_latents = positive_integer(control_latents, "control_latents")
    resolved_knot_latents = positive_integer(knot_latents, "knot_latents")
    key_count = 2 + (1 if patch_feature_channels > 0 else 0) + 1 + param_dim
    keys = iter(jr.split(key, key_count))
    degree_embeddings = _scaled_normal(
        next(keys), (param_dim, max_degree + 1, width), param_dtype
    )
    patch_feature_lift = (
        Linear(
            in_size=patch_feature_channels,
            out_size=width,
            activation=jnn.silu,
            dtype=param_dtype,
            key=next(keys),
        )
        if patch_feature_channels > 0
        else None
    )
    control_pool = PerceiverPool(
        in_channels=ctrl_feature_dim,
        width=width,
        num_latents=resolved_ctrl_latents,
        depth=pool_depth,
        self_depth=pool_self_depth,
        num_heads=num_heads,
        head_dim=head_dim,
        feed_forward_multiplier=feed_forward_multiplier,
        kernel=attention_kernel,
        execution=attention_execution,
        block_size=attention_block_size,
        accumulation_dtype=accumulation_dtype,
        norm_eps=norm_eps,
        dtype=param_dtype,
        key=next(keys),
    )
    knot_pools = tuple(
        PerceiverPool(
            in_channels=3,
            width=width,
            num_latents=resolved_knot_latents,
            depth=pool_depth,
            self_depth=pool_self_depth,
            num_heads=num_heads,
            head_dim=head_dim,
            feed_forward_multiplier=feed_forward_multiplier,
            kernel=attention_kernel,
            execution=attention_execution,
            block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            norm_eps=norm_eps,
            dtype=param_dtype,
            key=next(keys),
        )
        for _ in range(param_dim)
    )
    fused_dim = (resolved_ctrl_latents + param_dim * resolved_knot_latents) * width
    fusion_out = Linear(
        in_size=fused_dim,
        out_size=width,
        activation=None,
        dtype=param_dtype,
        key=next(keys),
    )
    return _TokenizerParts(
        degree_embeddings=degree_embeddings,
        patch_feature_lift=patch_feature_lift,
        control_pool=control_pool,
        knot_pools=knot_pools,
        fusion_hidden=None,
        fusion_out=fusion_out,
        fixed_control_count=None,
        fixed_knot_lengths=None,
    )


def _build_fixed_grid_tokenizer_parts(
    *,
    param_dim: int,
    width: int,
    max_degree: int,
    patch_feature_channels: int,
    ctrl_feature_dim: int,
    fixed_control_count: int | None,
    fixed_knot_lengths: Sequence[int] | None,
    param_dtype: RealPrecisionDType | None,
    key: PRNGKey,
) -> _TokenizerParts:
    if fixed_control_count is None or fixed_knot_lengths is None:
        raise ValueError(
            "NURBSPatchTokenizer with mode='fixed_grid' requires "
            "fixed_control_count and fixed_knot_lengths."
        )
    resolved_fixed_ctrl = positive_integer(fixed_control_count, "fixed_control_count")
    resolved_fixed_knots = tuple(
        positive_integer(length, f"fixed_knot_lengths[{axis_idx}]")
        for axis_idx, length in enumerate(fixed_knot_lengths)
    )
    if len(resolved_fixed_knots) != param_dim:
        raise ValueError(
            f"fixed_knot_lengths must have length param_dim={param_dim}; "
            f"got {len(resolved_fixed_knots)}."
        )
    key_count = 3 + (1 if patch_feature_channels > 0 else 0)
    keys = iter(jr.split(key, key_count))
    degree_embeddings = _scaled_normal(
        next(keys), (param_dim, max_degree + 1, width), param_dtype
    )
    patch_feature_lift = (
        Linear(
            in_size=patch_feature_channels,
            out_size=width,
            activation=jnn.silu,
            dtype=param_dtype,
            key=next(keys),
        )
        if patch_feature_channels > 0
        else None
    )
    flat_dim = resolved_fixed_ctrl * ctrl_feature_dim + sum(resolved_fixed_knots) * 3
    fusion_hidden = Linear(
        in_size=flat_dim,
        out_size=width,
        activation=jnn.silu,
        dtype=param_dtype,
        key=next(keys),
    )
    fusion_out = Linear(
        in_size=width,
        out_size=width,
        activation=None,
        dtype=param_dtype,
        key=next(keys),
    )
    return _TokenizerParts(
        degree_embeddings=degree_embeddings,
        patch_feature_lift=patch_feature_lift,
        control_pool=None,
        knot_pools=(),
        fusion_hidden=fusion_hidden,
        fusion_out=fusion_out,
        fixed_control_count=resolved_fixed_ctrl,
        fixed_knot_lengths=resolved_fixed_knots,
    )


@final
class NURBSPatchTokenizer(StrictModule, ParameterOwner):
    """Gauge-invariant neural tokenizer for padded rational NURBS patches.

    Canonicalizes projective rational weights (``w / mean_active(w)``) and
    affine knot parameterizations (``(u - u_min) / (u_max - u_min)`` with
    padding-invariant index encodings) before encoding each patch through
    either a variable-cardinality ``"perceiver"`` pooler or a ``"fixed_grid"``
    MLP, fused with explicit per-axis degree embeddings and optional per-patch
    features.

    ``dtype`` selects the real floating dtype of all learned parameters;
    ``None`` keeps JAX's default floating dtype.
    """

    degree_embeddings: Array
    patch_feature_lift: Linear | None
    control_pool: PerceiverPool | None
    knot_pools: tuple[PerceiverPool, ...]
    fusion_hidden: Linear | None
    fusion_out: Linear
    output_norm: eqx.nn.RMSNorm
    mode: PatchTokenizerMode = eqx.field(static=True)
    coord_dim: int = eqx.field(static=True)
    param_dim: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    max_degree: int = eqx.field(static=True)
    patch_feature_channels: int = eqx.field(static=True)
    patch_chunk_size: int | None = eqx.field(static=True)
    fixed_control_count: int | None = eqx.field(static=True)
    fixed_knot_lengths: tuple[int, ...] | None = eqx.field(static=True)

    # Flat keyword-only constructor surface keeps public tokenizer options explicit.
    def __init__(
        self,
        *,
        coord_dim: int,
        param_dim: int = 2,
        width: int = 128,
        mode: PatchTokenizerMode = "perceiver",
        max_degree: int = 8,
        patch_feature_channels: int = 0,
        control_latents: int = 4,
        knot_latents: int = 2,
        pool_depth: int = 1,
        pool_self_depth: int = 1,
        num_heads: int = 4,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        attention_kernel: AttentionKernel = "softmax",
        attention_execution: AttentionExecution = "auto",
        attention_block_size: int | None = None,
        accumulation_dtype: str = "input",
        norm_eps: float = 1e-6,
        fixed_control_count: int | None = None,
        fixed_knot_lengths: Sequence[int] | None = None,
        patch_chunk_size: int | None = None,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        # Resolve an explicit parameter dtype before any key use.
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_coord = positive_integer(coord_dim, "coord_dim")
        resolved_param = positive_integer(param_dim, "param_dim")
        if resolved_param not in (1, 2, 3):
            raise ValueError(
                f"NURBSPatchTokenizer param_dim must be 1, 2, or 3; got {resolved_param}."
            )
        resolved_width = positive_integer(width, "width")
        resolved_mode = parse(mode, PatchTokenizerMode, "mode")
        resolved_max_deg = positive_integer(max_degree, "max_degree")
        resolved_feat_ch = nonnegative_integer(
            patch_feature_channels, "patch_feature_channels"
        )
        resolved_chunk = (
            None
            if patch_chunk_size is None
            else positive_integer(patch_chunk_size, "patch_chunk_size")
        )
        resolved_eps = finite_real_scalar(norm_eps, "norm_eps")
        if resolved_eps <= 0.0:
            raise ValueError("norm_eps must be positive.")

        ctrl_feature_dim = resolved_coord + 1 + resolved_param
        match resolved_mode:
            case "perceiver":
                parts = _build_perceiver_tokenizer_parts(
                    param_dim=resolved_param,
                    width=resolved_width,
                    max_degree=resolved_max_deg,
                    patch_feature_channels=resolved_feat_ch,
                    ctrl_feature_dim=ctrl_feature_dim,
                    control_latents=control_latents,
                    knot_latents=knot_latents,
                    pool_depth=pool_depth,
                    pool_self_depth=pool_self_depth,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    feed_forward_multiplier=feed_forward_multiplier,
                    attention_kernel=attention_kernel,
                    attention_execution=attention_execution,
                    attention_block_size=attention_block_size,
                    accumulation_dtype=accumulation_dtype,
                    norm_eps=resolved_eps,
                    fixed_control_count=fixed_control_count,
                    fixed_knot_lengths=fixed_knot_lengths,
                    param_dtype=param_dtype,
                    key=key,
                )
            case "fixed_grid":
                parts = _build_fixed_grid_tokenizer_parts(
                    param_dim=resolved_param,
                    width=resolved_width,
                    max_degree=resolved_max_deg,
                    patch_feature_channels=resolved_feat_ch,
                    ctrl_feature_dim=ctrl_feature_dim,
                    fixed_control_count=fixed_control_count,
                    fixed_knot_lengths=fixed_knot_lengths,
                    param_dtype=param_dtype,
                    key=key,
                )
            case _:
                assert_never(resolved_mode)

        self.degree_embeddings = parts.degree_embeddings
        self.patch_feature_lift = parts.patch_feature_lift
        self.control_pool = parts.control_pool
        self.knot_pools = parts.knot_pools
        self.fusion_hidden = parts.fusion_hidden
        self.fusion_out = parts.fusion_out
        self.output_norm = eqx.nn.RMSNorm(
            resolved_width, eps=resolved_eps, use_bias=False, dtype=param_dtype
        )
        self.mode = resolved_mode
        self.coord_dim = resolved_coord
        self.param_dim = resolved_param
        self.width = resolved_width
        self.max_degree = resolved_max_deg
        self.patch_feature_channels = resolved_feat_ch
        self.patch_chunk_size = resolved_chunk
        self.fixed_control_count = parts.fixed_control_count
        self.fixed_knot_lengths = parts.fixed_knot_lengths

    def _encode_flat_chunk(
        self,
        cp: Array,
        cw: Array,
        cpc: Array,
        cmask: Array,
        kvs: tuple[Array, ...],
        kms: tuple[Array, ...],
        degrees: Array,
        pmask: Array,
        pfeatures: Array | None,
        /,
    ) -> Array:
        work_dtype = self.degree_embeddings.dtype
        batch_patches = cp.shape[0]
        active_ctrl = cmask & pmask[:, None]
        ctrl_features = _canonical_control_features(cp, cw, cpc, active_ctrl, work_dtype)
        knot_features = tuple(
            _canonical_knot_features(kv, km & pmask[:, None], work_dtype)
            for kv, km in zip(kvs, kms, strict=True)
        )
        active_kms = tuple(km & pmask[:, None] for km in kms)

        match self.mode:
            case "perceiver":
                if self.control_pool is None:
                    raise RuntimeError("Perceiver tokenizer requires control_pool.")
                ctrl_pooled = self.control_pool(ctrl_features, mask=active_ctrl).reshape(
                    (batch_patches, -1)
                )
                knot_pooled = [
                    pool(kf, mask=akm).reshape((batch_patches, -1))
                    for pool, kf, akm in zip(
                        self.knot_pools, knot_features, active_kms, strict=True
                    )
                ]
                fused = self.fusion_out(
                    jnp.concatenate((ctrl_pooled, *knot_pooled), axis=-1)
                )
            case "fixed_grid":
                if (
                    self.fusion_hidden is None
                    or self.fixed_control_count is None
                    or self.fixed_knot_lengths is None
                ):
                    raise RuntimeError("Fixed-grid tokenizer requires fusion_hidden.")
                if cp.shape[1] != self.fixed_control_count:
                    raise ValueError(
                        f"Fixed-grid tokenizer expected {self.fixed_control_count} "
                        f"control slots; got {cp.shape[1]}."
                    )
                knot_lengths = tuple(kv.shape[1] for kv in kvs)
                if knot_lengths != self.fixed_knot_lengths:
                    raise ValueError(
                        f"Fixed-grid tokenizer expected knot lengths "
                        f"{self.fixed_knot_lengths}; got {knot_lengths}."
                    )
                parts = [ctrl_features.reshape((batch_patches, -1))]
                parts.extend(kf.reshape((batch_patches, -1)) for kf in knot_features)
                fused = self.fusion_out(
                    self.fusion_hidden(jnp.concatenate(parts, axis=-1))
                )
            case _:
                assert_never(self.mode)

        clamped_deg = jnp.clip(degrees, 0, self.max_degree)
        axis_ids = jnp.arange(self.param_dim, dtype=jnp.int32)[None, :]
        deg_embed = jnp.sum(self.degree_embeddings[axis_ids, clamped_deg], axis=-2)
        combined = fused + deg_embed
        if self.patch_feature_lift is not None:
            if pfeatures is None:
                raise ValueError(
                    f"NURBSPatchTokenizer requires patch_features with "
                    f"{self.patch_feature_channels} channels."
                )
            safe_feat = jnp.where(
                pmask[:, None],
                pfeatures.astype(work_dtype),
                jnp.asarray(0.0, dtype=work_dtype),
            )
            combined = combined + self.patch_feature_lift(safe_feat)
        normalized = _feature_norm(self.output_norm, combined)
        return _masked(normalized, pmask)

    def _encode_chunked(
        self,
        cp: Array,
        cw: Array,
        cpc: Array,
        cmask: Array,
        kvs: tuple[Array, ...],
        kms: tuple[Array, ...],
        degrees: Array,
        pmask: Array,
        pfeatures: Array | None,
        chunk_size: int,
        /,
    ) -> Array:
        total = cp.shape[0]
        num_chunks = (total + chunk_size - 1) // chunk_size
        chunk_starts = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_size
        offsets = jnp.arange(chunk_size, dtype=jnp.int32)

        def encode_one(start: Array) -> Array:
            ids = start + offsets
            valid = ids < total
            safe_ids = jnp.minimum(ids, total - 1)
            chunk_pmask = pmask[safe_ids] & valid
            chunk_feat = None if pfeatures is None else pfeatures[safe_ids]
            return self._encode_flat_chunk(
                cp[safe_ids],
                cw[safe_ids],
                cpc[safe_ids],
                cmask[safe_ids],
                tuple(kv[safe_ids] for kv in kvs),
                tuple(km[safe_ids] for km in kms),
                degrees[safe_ids],
                chunk_pmask,
                chunk_feat,
            )

        encoded_chunks = jax.lax.map(encode_one, chunk_starts)
        return encoded_chunks.reshape((num_chunks * chunk_size, self.width))[:total]

    def __call__(
        self,
        samples: NURBSPatchSamples,
        /,
        *,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        if not isinstance(samples, NURBSPatchSamples):
            raise TypeError(
                f"NURBSPatchTokenizer requires NURBSPatchSamples; got {type(samples).__name__}."
            )
        if samples.coord_dim != self.coord_dim:
            raise ValueError(
                f"NURBSPatchTokenizer expected coord_dim {self.coord_dim}; "
                f"got {samples.coord_dim}."
            )
        if samples.param_dim != self.param_dim:
            raise ValueError(
                f"NURBSPatchTokenizer expected param_dim {self.param_dim}; "
                f"got {samples.param_dim}."
            )
        if self.patch_feature_channels == 0:
            if samples.patch_features is not None:
                raise ValueError(
                    "NURBSPatchTokenizer with patch_feature_channels=0 cannot consume "
                    "patch_features."
                )
        else:
            if samples.patch_features is None:
                raise ValueError(
                    f"NURBSPatchTokenizer requires patch_features with "
                    f"{self.patch_feature_channels} channels."
                )
            if samples.patch_features.shape[-1] != self.patch_feature_channels:
                raise ValueError(
                    f"NURBSPatchTokenizer expected {self.patch_feature_channels} "
                    f"patch_features channels; got {samples.patch_features.shape[-1]}."
                )

        target_cases = (
            samples.geometry_case_shape if case_shape is None else tuple(case_shape)
        )
        explicit_cases = samples.geometry_case_shape
        if explicit_cases and explicit_cases != target_cases:
            raise ValueError(
                f"NURBSPatchSamples case shape {explicit_cases} cannot broadcast "
                f"to requested {target_cases}."
            )

        num_patches = samples.sample_shape[0]
        max_ctrl = samples.control_points.shape[-2]
        prefix = target_cases + (num_patches,)
        total_patches = prod(prefix)

        cp = jnp.broadcast_to(
            samples.control_points, prefix + (max_ctrl, self.coord_dim)
        ).reshape((total_patches, max_ctrl, self.coord_dim))
        cw = jnp.broadcast_to(samples.control_weights, prefix + (max_ctrl,)).reshape(
            (total_patches, max_ctrl)
        )
        cpc = jnp.broadcast_to(
            samples.control_param_coords, prefix + (max_ctrl, self.param_dim)
        ).reshape((total_patches, max_ctrl, self.param_dim))
        cmask = jnp.broadcast_to(samples.control_mask, prefix + (max_ctrl,)).reshape(
            (total_patches, max_ctrl)
        )
        kvs = tuple(
            jnp.broadcast_to(kv, prefix + (kv.shape[-1],)).reshape(
                (total_patches, kv.shape[-1])
            )
            for kv in samples.knot_vectors
        )
        kms = tuple(
            jnp.broadcast_to(km, prefix + (km.shape[-1],)).reshape(
                (total_patches, km.shape[-1])
            )
            for km in samples.knot_masks
        )
        degrees = jnp.broadcast_to(samples.degrees, prefix + (self.param_dim,)).reshape(
            (total_patches, self.param_dim)
        )
        pmask = jnp.broadcast_to(samples.patch_mask, prefix).reshape((total_patches,))
        pfeatures: Array | None = None
        if samples.patch_features is not None:
            pfeatures = jnp.broadcast_to(
                samples.patch_features, prefix + (self.patch_feature_channels,)
            ).reshape((total_patches, self.patch_feature_channels))

        if self.patch_chunk_size is None or total_patches <= self.patch_chunk_size:
            encoded = self._encode_flat_chunk(
                cp, cw, cpc, cmask, kvs, kms, degrees, pmask, pfeatures
            )
        else:
            encoded = self._encode_chunked(
                cp,
                cw,
                cpc,
                cmask,
                kvs,
                kms,
                degrees,
                pmask,
                pfeatures,
                self.patch_chunk_size,
            )
        return encoded.reshape(prefix + (self.width,))

    def _value_regularity(self) -> DerivativeRegularity | None:
        parts: list[DerivativeRegularity | None] = [AFFINE]
        match self.mode:
            case "perceiver":
                if self.control_pool is not None:
                    parts.append(self.control_pool._value_regularity())
                parts.extend(pool._value_regularity() for pool in self.knot_pools)
                body = compose_regularity(
                    sum_regularity(parts), self.fusion_out._value_regularity()
                )
            case "fixed_grid":
                hidden_reg = (
                    AFFINE
                    if self.fusion_hidden is None
                    else self.fusion_hidden._value_regularity()
                )
                body = compose_regularity(hidden_reg, self.fusion_out._value_regularity())
            case _:
                assert_never(self.mode)
        if self.patch_feature_lift is not None:
            body = sum_regularity((body, self.patch_feature_lift._value_regularity()))
        return compose_regularity(body, _feature_norm_regularity(self.output_norm))


def _bidirectional_stage_interactions(
    left: str,
    right: str,
    *,
    physics_depth: int,
    parameter_group: str,
) -> list[BranchInteractionSpec]:
    interactions: list[BranchInteractionSpec] = []
    for stage in range(physics_depth):
        interactions.extend(
            bidirectional_branch_interactions(
                left, right, stage=stage, parameter_group=parameter_group
            )
        )
    return interactions


def _nurbs_prediction_branch(
    name: str,
    *,
    source_name: str,
    query_name: str,
    out_channels: int | Literal["scalar"],
) -> OperatorBranchSpec:
    return OperatorBranchSpec(
        name,
        role="both",
        geometry_kind="nurbs_patches",
        source_name=source_name,
        query_name=query_name,
        output_spec=OperatorOutputSpec(out_channels),
        processor_group="physics",
    )


def _volume_point_branch(
    *,
    source_name: str,
    query_name: str,
    out_channels: int | Literal["scalar"],
) -> OperatorBranchSpec:
    return OperatorBranchSpec(
        "volume",
        role="both",
        geometry_kind="point_cloud",
        source_name=source_name,
        query_name=query_name,
        output_spec=OperatorOutputSpec(out_channels),
        processor_group="physics",
    )


def _build_volume_only_graph(
    *,
    volume_out_channels: int | Literal["scalar"],
    geo_key: str,
    vol_src: str | None,
    resolved_vol_ch: int,
    resolved_vol_anchors: int,
    volume_query_key: str | None,
    physics_depth: int,
) -> tuple[OperatorBranchGraph, dict[str, int], dict[str, int]]:
    vol_query = (
        "query"
        if volume_query_key is None
        else canonical_identifier(volume_query_key, "volume_query_key")
    )
    if vol_src is None:
        return (
            OperatorBranchGraph(
                (
                    _nurbs_prediction_branch(
                        "volume",
                        source_name=geo_key,
                        query_name=vol_query,
                        out_channels=volume_out_channels,
                    ),
                )
            ),
            {"volume": 0},
            {},
        )
    branches = (
        OperatorBranchSpec(
            "geometry",
            role="conditioning",
            geometry_kind="nurbs_patches",
            source_name=geo_key,
            processor_group="physics",
        ),
        _volume_point_branch(
            source_name=vol_src,
            query_name=vol_query,
            out_channels=volume_out_channels,
        ),
    )
    interactions = _bidirectional_stage_interactions(
        "geometry",
        "volume",
        physics_depth=physics_depth,
        parameter_group="cad_volume",
    )
    return (
        OperatorBranchGraph(branches, interactions=interactions),
        {"geometry": 0, "volume": resolved_vol_ch},
        {"volume": resolved_vol_anchors},
    )


def _build_coupled_surface_volume_graph(
    *,
    surface_out_channels: int | Literal["scalar"],
    volume_out_channels: int | Literal["scalar"],
    geo_key: str,
    vol_src: str | None,
    resolved_vol_ch: int,
    resolved_vol_anchors: int,
    surface_query_key: str | None,
    volume_query_key: str | None,
    physics_depth: int,
) -> tuple[OperatorBranchGraph, dict[str, int], dict[str, int]]:
    surf_query = (
        "surface"
        if surface_query_key is None
        else canonical_identifier(surface_query_key, "surface_query_key")
    )
    vol_query = (
        "volume"
        if volume_query_key is None
        else canonical_identifier(volume_query_key, "volume_query_key")
    )
    surface_branch = _nurbs_prediction_branch(
        "surface",
        source_name=geo_key,
        query_name=surf_query,
        out_channels=surface_out_channels,
    )
    input_channels: dict[str, int] = {"surface": 0}
    anchor_counts: dict[str, int] = {}
    if vol_src is None:
        volume_branch = _nurbs_prediction_branch(
            "volume",
            source_name=geo_key,
            query_name=vol_query,
            out_channels=volume_out_channels,
        )
        input_channels["volume"] = 0
    else:
        volume_branch = _volume_point_branch(
            source_name=vol_src,
            query_name=vol_query,
            out_channels=volume_out_channels,
        )
        input_channels["volume"] = resolved_vol_ch
        anchor_counts["volume"] = resolved_vol_anchors
    interactions = _bidirectional_stage_interactions(
        "surface",
        "volume",
        physics_depth=physics_depth,
        parameter_group="surface_volume",
    )
    return (
        OperatorBranchGraph((surface_branch, volume_branch), interactions=interactions),
        input_channels,
        anchor_counts,
    )


def _build_default_canto_graph(
    *,
    surface_out_channels: int | Literal["scalar"] | None,
    volume_out_channels: int | Literal["scalar"] | None,
    geometry_source_key: str,
    volume_source_key: str | None,
    volume_input_channels: int | Literal["scalar"],
    volume_anchor_count: int,
    surface_query_key: str | None,
    volume_query_key: str | None,
    physics_depth: int,
) -> tuple[OperatorBranchGraph, dict[str, int], dict[str, int]]:
    if surface_out_channels is None and volume_out_channels is None:
        raise ValueError(
            "CANTO requires at least one of surface_out_channels, "
            "volume_out_channels, or an explicit graph."
        )
    geo_key = canonical_identifier(geometry_source_key, "geometry_source_key")
    vol_src = (
        None
        if volume_source_key is None
        else canonical_identifier(volume_source_key, "volume_source_key")
    )
    resolved_vol_ch = _branch_input_channels(volume_input_channels)
    resolved_vol_anchors = positive_integer(volume_anchor_count, "volume_anchor_count")

    if surface_out_channels is not None and volume_out_channels is None:
        if vol_src is not None:
            raise ValueError(
                "volume_source_key requires volume_out_channels when graph is None."
            )
        surf_query = (
            "query"
            if surface_query_key is None
            else canonical_identifier(surface_query_key, "surface_query_key")
        )
        return (
            OperatorBranchGraph(
                (
                    _nurbs_prediction_branch(
                        "surface",
                        source_name=geo_key,
                        query_name=surf_query,
                        out_channels=surface_out_channels,
                    ),
                )
            ),
            {"surface": 0},
            {},
        )
    if volume_out_channels is not None and surface_out_channels is None:
        return _build_volume_only_graph(
            volume_out_channels=volume_out_channels,
            geo_key=geo_key,
            vol_src=vol_src,
            resolved_vol_ch=resolved_vol_ch,
            resolved_vol_anchors=resolved_vol_anchors,
            volume_query_key=volume_query_key,
            physics_depth=physics_depth,
        )
    if surface_out_channels is None or volume_out_channels is None:
        raise RuntimeError("Unreachable CANTO default graph configuration.")
    return _build_coupled_surface_volume_graph(
        surface_out_channels=surface_out_channels,
        volume_out_channels=volume_out_channels,
        geo_key=geo_key,
        vol_src=vol_src,
        resolved_vol_ch=resolved_vol_ch,
        resolved_vol_anchors=resolved_vol_anchors,
        surface_query_key=surface_query_key,
        volume_query_key=volume_query_key,
        physics_depth=physics_depth,
    )


def _resolve_custom_input_channels(
    graph: OperatorBranchGraph,
    input_channels: Mapping[str, int | Literal["scalar"]] | None,
    /,
) -> dict[str, int]:
    if input_channels is None:
        return {name: 0 for name in graph.conditioning_names}
    unknown = set(input_channels) - set(graph.conditioning_names)
    if unknown:
        raise ValueError(f"input_channels references unknown branches {sorted(unknown)}.")
    resolved: dict[str, int] = {}
    for name in graph.conditioning_names:
        if name not in input_channels:
            resolved[name] = 0
            continue
        ch = _branch_input_channels(input_channels[name])
        if graph.branch(name).geometry_kind == "nurbs_patches" and ch != 0:
            raise ValueError(
                f"NURBS branch {name!r} uses patch_feature_channels on the "
                "tokenizer rather than input_channels; pass 0 or omit."
            )
        resolved[name] = ch
    return resolved


def _resolve_custom_anchor_counts(
    non_nurbs: Sequence[str],
    anchor_counts: int | Mapping[str, int],
    /,
) -> dict[str, int]:
    if isinstance(anchor_counts, Mapping):
        unknown_a = set(anchor_counts) - set(non_nurbs)
        if unknown_a:
            raise ValueError(
                f"anchor_counts applies only to non-NURBS conditioning branches; "
                f"unexpected {sorted(unknown_a)}."
            )
        resolved: dict[str, int] = {}
        for name in non_nurbs:
            if name not in anchor_counts:
                raise ValueError(
                    f"anchor_counts must specify a count for non-NURBS branch {name!r}."
                )
            resolved[name] = positive_integer(
                anchor_counts[name], f"anchor_counts[{name!r}]"
            )
        return resolved
    count = positive_integer(anchor_counts, "anchor_counts")
    return {name: count for name in non_nurbs}


def _resolve_custom_canto_graph(
    graph: OperatorBranchGraph,
    *,
    input_channels: Mapping[str, int | Literal["scalar"]] | None,
    anchor_counts: int | Mapping[str, int],
) -> tuple[dict[str, int], dict[str, int]]:
    if not graph.conditioning_names:
        raise ValueError("CANTO graph requires at least one conditioning branch.")
    if not graph.prediction_names:
        raise ValueError("CANTO graph requires at least one prediction branch.")
    nurbs_branches = [
        name
        for name in graph.conditioning_names
        if graph.branch(name).geometry_kind == "nurbs_patches"
    ]
    if not nurbs_branches:
        raise ValueError(
            "CANTO graph requires at least one conditioning branch with "
            "geometry_kind='nurbs_patches'."
        )
    non_nurbs = [
        name
        for name in graph.conditioning_names
        if graph.branch(name).geometry_kind != "nurbs_patches"
    ]
    resolved_channels = _resolve_custom_input_channels(graph, input_channels)
    resolved_anchors = _resolve_custom_anchor_counts(non_nurbs, anchor_counts)
    return resolved_channels, resolved_anchors


def _resolve_decoder_sources(graph: OperatorBranchGraph, /) -> tuple[str, ...]:
    conditioning = set(graph.conditioning_names)
    sources: list[str] = []
    for name in graph.prediction_names:
        branch = graph.branch(name)
        if name in conditioning:
            sources.append(name)
        elif branch.decoder_group in conditioning:
            sources.append(branch.decoder_group)
        elif len(graph.conditioning_names) == 1:
            sources.append(graph.conditioning_names[0])
        else:
            raise ValueError(
                f"Prediction-only branch {name!r} must set decoder_group to a "
                f"conditioning branch in {graph.conditioning_names}."
            )
    return tuple(sources)


def _predict_canto(
    model: CANTO,
    batch: OperatorBatch,
    key: EvalKey,
    /,
) -> OperatorPrediction:
    condition = model._condition_from_batch(batch)
    state = model.encode_inputs(batch, condition=condition, key=key)
    queries = {}
    for name in model.prediction_names:
        branch = model.graph.branch(name)
        if branch.query_name is None:
            raise ValueError(f"Prediction branch {name!r} has no query_name.")
        queries[name] = batch.query(branch.query_name)
    values = model.decode_queries(state, queries, condition=condition)
    fields = {}
    for name in model.prediction_names:
        branch = model.graph.branch(name)
        if branch.query_name is None or branch.output_spec is None:
            raise ValueError(
                f"Prediction branch {name!r} requires query_name and output_spec."
            )
        fields[name] = OperatorFieldBatch(
            values[name],
            query_name=branch.query_name,
            spec=branch.output_spec,
        )
    return OperatorPrediction(
        fields,
        batch.queries,
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )


def _canto_contract(model: CANTO, /) -> ConfiguredOperatorContract:
    from phydrax.nn.operator.catalog import operator_architecture_contract

    contract = operator_architecture_contract("CANTO")
    capabilities = replace(
        contract.capabilities,
        spatial_dimensions=(model.coord_dim,),
    )
    if model.global_condition_key is not None:
        capabilities = replace(
            capabilities,
            global_condition_sources=(model.global_condition_key,),
        )
    if capabilities == contract.capabilities:
        return contract
    return replace(contract, capabilities=capabilities)


@dataclass(frozen=True, slots=True)
class _CANTOConfig:
    param_dtype: RealPrecisionDType | None
    graph: OperatorBranchGraph
    input_channels: dict[str, int]
    anchor_counts: dict[str, int]
    conditioning_names: tuple[str, ...]
    prediction_names: tuple[str, ...]
    decoder_sources: tuple[str, ...]
    default_output_branch: str
    out_size: int | Literal["scalar"]
    physics_groups: tuple[str, ...]
    interaction_groups: tuple[str, ...]
    coord_dim: int
    param_dim: int
    width: int
    geometry_depth: int
    physics_depth: int
    decoder_depth: int
    num_heads: int
    head_dim: int
    measure_mode: PatchMeasureMode
    num_geometry_latents: int | None
    use_rotary: bool
    condition_dim: int | None
    global_condition_key: str | None


@dataclass(frozen=True, slots=True)
class _CANTORotaries:
    branch_has_coords: dict[str, bool]
    shared_rotary: RotaryPositionEmbedding | None
    group_rotary: dict[str, RotaryPositionEmbedding | None]
    interaction_rotaries: tuple[RotaryPositionEmbedding | None, ...]


@dataclass(frozen=True, slots=True)
class _CANTOModules:
    tokenizer: NURBSPatchTokenizer
    geometry_processor: LatentTokenProcessor | None
    geometry_pool: PerceiverPool | None
    source_lifts: tuple[Linear | None, ...]
    role_embeddings: Array
    physics_processors: tuple[tuple[LatentTokenBlock, ...], ...]
    interaction_attention: tuple[MeasureAwareAttention, ...]
    decoders: tuple[AnchoredFieldDecoder, ...]


def _resolve_canto_graph_and_maps(
    *,
    graph: OperatorBranchGraph | None,
    surface_out_channels: int | Literal["scalar"] | None,
    volume_out_channels: int | Literal["scalar"] | None,
    geometry_source_key: str,
    volume_source_key: str | None,
    volume_input_channels: int | Literal["scalar"],
    volume_anchor_count: int,
    surface_query_key: str | None,
    volume_query_key: str | None,
    input_channels: Mapping[str, int | Literal["scalar"]] | None,
    anchor_counts: int | Mapping[str, int] | None,
    physics_depth: int,
) -> tuple[OperatorBranchGraph, dict[str, int], dict[str, int]]:
    if graph is not None:
        if surface_out_channels is not None or volume_out_channels is not None:
            raise ValueError(
                "Pass either graph or surface_out_channels/volume_out_channels, not both."
            )
        if (
            volume_source_key is not None
            or surface_query_key is not None
            or volume_query_key is not None
        ):
            raise ValueError(
                "volume_source_key, surface_query_key, and volume_query_key are "
                "only valid when graph is None."
            )
        effective_anchors: int | Mapping[str, int] = (
            64 if anchor_counts is None else anchor_counts
        )
        ch_map, anc_map = _resolve_custom_canto_graph(
            graph,
            input_channels=input_channels,
            anchor_counts=effective_anchors,
        )
        return graph, ch_map, anc_map
    if input_channels is not None or anchor_counts is not None:
        raise ValueError(
            "input_channels and anchor_counts require an explicit graph; use "
            "volume_input_channels and volume_anchor_count for the default graph."
        )
    return _build_default_canto_graph(
        surface_out_channels=surface_out_channels,
        volume_out_channels=volume_out_channels,
        geometry_source_key=geometry_source_key,
        volume_source_key=volume_source_key,
        volume_input_channels=volume_input_channels,
        volume_anchor_count=volume_anchor_count,
        surface_query_key=surface_query_key,
        volume_query_key=volume_query_key,
        physics_depth=physics_depth,
    )


@dataclass(frozen=True, slots=True)
class _CANTOScalars:
    param_dtype: RealPrecisionDType | None
    coord_dim: int
    param_dim: int
    width: int
    geometry_depth: int
    physics_depth: int
    decoder_depth: int
    num_heads: int
    head_dim: int
    measure_mode: PatchMeasureMode
    num_geometry_latents: int | None
    use_rotary: bool
    condition_dim: int | None
    global_condition_key: str | None


def _validate_canto_scalars(
    *,
    coord_dim: int,
    param_dim: int,
    width: int,
    geometry_depth: int,
    physics_depth: int,
    decoder_depth: int,
    num_heads: int,
    head_dim: int | None,
    measure_mode: PatchMeasureMode,
    num_geometry_latents: int | None,
    use_rotary: bool,
    condition_dim: int | None,
    global_condition_key: str | None,
    dtype: DTypeLike | None,
) -> _CANTOScalars:
    param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
    resolved_coord = positive_integer(coord_dim, "coord_dim")
    resolved_param = positive_integer(param_dim, "param_dim")
    if resolved_param not in (1, 2, 3):
        raise ValueError(f"CANTO param_dim must be 1, 2, or 3; got {resolved_param}.")
    resolved_width = positive_integer(width, "width")
    resolved_geo_depth = nonnegative_integer(geometry_depth, "geometry_depth")
    resolved_phys_depth = nonnegative_integer(physics_depth, "physics_depth")
    if resolved_geo_depth + resolved_phys_depth <= 0:
        raise ValueError("CANTO requires geometry_depth + physics_depth >= 1.")
    resolved_dec_depth = positive_integer(decoder_depth, "decoder_depth")
    resolved_heads = positive_integer(num_heads, "num_heads")
    resolved_head_dim = (
        resolved_width // resolved_heads
        if head_dim is None
        else positive_integer(head_dim, "head_dim")
    )
    if head_dim is None and resolved_width % resolved_heads != 0:
        raise ValueError("CANTO width must be divisible by num_heads.")
    resolved_measure = parse(measure_mode, PatchMeasureMode, "measure_mode")
    resolved_geo_latents = (
        None
        if num_geometry_latents is None
        else positive_integer(num_geometry_latents, "num_geometry_latents")
    )
    resolved_cond_dim = (
        None
        if condition_dim is None
        else positive_integer(condition_dim, "condition_dim")
    )
    resolved_global_key = (
        None
        if global_condition_key is None
        else canonical_identifier(global_condition_key, "global_condition_key")
    )
    if resolved_global_key is not None and resolved_cond_dim is None:
        raise ValueError("global_condition_key requires condition_dim.")
    return _CANTOScalars(
        param_dtype=param_dtype,
        coord_dim=resolved_coord,
        param_dim=resolved_param,
        width=resolved_width,
        geometry_depth=resolved_geo_depth,
        physics_depth=resolved_phys_depth,
        decoder_depth=resolved_dec_depth,
        num_heads=resolved_heads,
        head_dim=resolved_head_dim,
        measure_mode=resolved_measure,
        num_geometry_latents=resolved_geo_latents,
        use_rotary=bool(use_rotary),
        condition_dim=resolved_cond_dim,
        global_condition_key=resolved_global_key,
    )


def _validate_canto_config(
    *,
    coord_dim: int,
    param_dim: int,
    surface_out_channels: int | Literal["scalar"] | None,
    volume_out_channels: int | Literal["scalar"] | None,
    graph: OperatorBranchGraph | None,
    geometry_source_key: str,
    volume_source_key: str | None,
    volume_input_channels: int | Literal["scalar"],
    volume_anchor_count: int,
    surface_query_key: str | None,
    volume_query_key: str | None,
    input_channels: Mapping[str, int | Literal["scalar"]] | None,
    anchor_counts: int | Mapping[str, int] | None,
    default_output_branch: str | None,
    width: int,
    geometry_depth: int,
    physics_depth: int,
    decoder_depth: int,
    num_heads: int,
    head_dim: int | None,
    measure_mode: PatchMeasureMode,
    num_geometry_latents: int | None,
    use_rotary: bool,
    condition_dim: int | None,
    global_condition_key: str | None,
    dtype: DTypeLike | None,
) -> _CANTOConfig:
    scalars = _validate_canto_scalars(
        coord_dim=coord_dim,
        param_dim=param_dim,
        width=width,
        geometry_depth=geometry_depth,
        physics_depth=physics_depth,
        decoder_depth=decoder_depth,
        num_heads=num_heads,
        head_dim=head_dim,
        measure_mode=measure_mode,
        num_geometry_latents=num_geometry_latents,
        use_rotary=use_rotary,
        condition_dim=condition_dim,
        global_condition_key=global_condition_key,
        dtype=dtype,
    )
    resolved_graph, ch_map, anc_map = _resolve_canto_graph_and_maps(
        graph=graph,
        surface_out_channels=surface_out_channels,
        volume_out_channels=volume_out_channels,
        geometry_source_key=geometry_source_key,
        volume_source_key=volume_source_key,
        volume_input_channels=volume_input_channels,
        volume_anchor_count=volume_anchor_count,
        surface_query_key=surface_query_key,
        volume_query_key=volume_query_key,
        input_channels=input_channels,
        anchor_counts=anchor_counts,
        physics_depth=scalars.physics_depth,
    )
    for interaction in resolved_graph.interactions:
        if interaction.stage >= scalars.physics_depth:
            raise ValueError(
                "Branch interaction stages must be smaller than physics_depth."
            )
    cond_names = resolved_graph.conditioning_names
    pred_names = resolved_graph.prediction_names
    decoder_sources = _resolve_decoder_sources(resolved_graph)
    chosen_output = (
        pred_names[0]
        if default_output_branch is None
        else canonical_identifier(default_output_branch, "default_output_branch")
    )
    if chosen_output not in pred_names:
        raise ValueError("default_output_branch must be a prediction branch.")
    default_spec = resolved_graph.branch(chosen_output).output_spec
    if default_spec is None:
        raise ValueError("Default output branch requires an output_spec.")
    physics_groups = tuple(
        dict.fromkeys(resolved_graph.branch(name).processor_group for name in cond_names)
    )
    interaction_groups = tuple(
        sorted({item.parameter_group for item in resolved_graph.interactions})
    )
    return _CANTOConfig(
        param_dtype=scalars.param_dtype,
        graph=resolved_graph,
        input_channels=ch_map,
        anchor_counts=anc_map,
        conditioning_names=cond_names,
        prediction_names=pred_names,
        decoder_sources=decoder_sources,
        default_output_branch=chosen_output,
        out_size=default_spec.channels,
        physics_groups=physics_groups,
        interaction_groups=interaction_groups,
        coord_dim=scalars.coord_dim,
        param_dim=scalars.param_dim,
        width=scalars.width,
        geometry_depth=scalars.geometry_depth,
        physics_depth=scalars.physics_depth,
        decoder_depth=scalars.decoder_depth,
        num_heads=scalars.num_heads,
        head_dim=scalars.head_dim,
        measure_mode=scalars.measure_mode,
        num_geometry_latents=scalars.num_geometry_latents,
        use_rotary=scalars.use_rotary,
        condition_dim=scalars.condition_dim,
        global_condition_key=scalars.global_condition_key,
    )


def _build_canto_rotaries(config: _CANTOConfig, /) -> _CANTORotaries:
    # A branch carries spatial coordinates downstream unless it is a NURBS
    # branch compressed through PerceiverPool into abstract latents.
    branch_has_coords = {
        name: not (
            config.graph.branch(name).geometry_kind == "nurbs_patches"
            and config.num_geometry_latents is not None
        )
        for name in config.conditioning_names
    }
    shared_rotary: RotaryPositionEmbedding | None = (
        RotaryPositionEmbedding(
            coord_dim=config.coord_dim,
            head_dim=config.head_dim,
            dtype=config.param_dtype,
        )
        if config.use_rotary
        else None
    )
    group_rotary = {
        group_name: (
            shared_rotary
            if all(
                branch_has_coords[name]
                for name in config.conditioning_names
                if config.graph.branch(name).processor_group == group_name
            )
            else None
        )
        for group_name in config.physics_groups
    }
    interaction_rotaries = tuple(
        shared_rotary
        if all(
            branch_has_coords[endpoint]
            for item in config.graph.interactions
            if item.parameter_group == group_name
            for endpoint in (item.source, item.target)
        )
        else None
        for group_name in config.interaction_groups
    )
    return _CANTORotaries(
        branch_has_coords=branch_has_coords,
        shared_rotary=shared_rotary,
        group_rotary=group_rotary,
        interaction_rotaries=interaction_rotaries,
    )


def _build_canto_geometry_modules(
    config: _CANTOConfig,
    rotaries: _CANTORotaries,
    *,
    feed_forward_multiplier: float,
    tokenizer_mode: PatchTokenizerMode,
    max_degree: int,
    patch_feature_channels: int,
    control_latents: int,
    knot_latents: int,
    pool_depth: int,
    pool_self_depth: int,
    fixed_control_count: int | None,
    fixed_knot_lengths: Sequence[int] | None,
    patch_chunk_size: int | None,
    geometry_pool_depth: int,
    geometry_pool_self_depth: int,
    attention_kernel: AttentionKernel,
    attention_execution: AttentionExecution,
    attention_block_size: int | None,
    accumulation_dtype: str,
    norm_eps: float,
    keys: Iterator[PRNGKey],
) -> tuple[
    NURBSPatchTokenizer,
    LatentTokenProcessor | None,
    PerceiverPool | None,
]:
    tokenizer = NURBSPatchTokenizer(
        coord_dim=config.coord_dim,
        param_dim=config.param_dim,
        width=config.width,
        mode=tokenizer_mode,
        max_degree=max_degree,
        patch_feature_channels=patch_feature_channels,
        control_latents=control_latents,
        knot_latents=knot_latents,
        pool_depth=pool_depth,
        pool_self_depth=pool_self_depth,
        num_heads=config.num_heads,
        head_dim=config.head_dim,
        feed_forward_multiplier=feed_forward_multiplier,
        attention_kernel=attention_kernel,
        attention_execution=attention_execution,
        attention_block_size=attention_block_size,
        accumulation_dtype=accumulation_dtype,
        norm_eps=norm_eps,
        fixed_control_count=fixed_control_count,
        fixed_knot_lengths=fixed_knot_lengths,
        patch_chunk_size=patch_chunk_size,
        dtype=config.param_dtype,
        key=next(keys),
    )
    geometry_processor: LatentTokenProcessor | None = (
        LatentTokenProcessor(
            config.width,
            config.geometry_depth,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            feed_forward_multiplier=feed_forward_multiplier,
            kernel=attention_kernel,
            execution=attention_execution,
            block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            norm_eps=norm_eps,
            condition_dim=config.condition_dim,
            rotary=rotaries.shared_rotary,
            dtype=config.param_dtype,
            key=next(keys),
        )
        if config.geometry_depth > 0
        else None
    )
    geometry_pool: PerceiverPool | None = (
        PerceiverPool(
            in_channels=config.width,
            width=config.width,
            num_latents=config.num_geometry_latents,
            depth=geometry_pool_depth,
            self_depth=geometry_pool_self_depth,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            feed_forward_multiplier=feed_forward_multiplier,
            kernel=attention_kernel,
            execution=attention_execution,
            block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            norm_eps=norm_eps,
            dtype=config.param_dtype,
            key=next(keys),
        )
        if config.num_geometry_latents is not None
        else None
    )
    return tokenizer, geometry_processor, geometry_pool


def _build_canto_decoders(
    config: _CANTOConfig,
    rotaries: _CANTORotaries,
    *,
    feed_forward_multiplier: float,
    attention_kernel: AttentionKernel,
    attention_execution: AttentionExecution,
    attention_block_size: int | None,
    accumulation_dtype: str,
    norm_eps: float,
    query_chunk_size: int | None,
    query_workspace_bytes: int,
    keys: Iterator[PRNGKey],
) -> tuple[AnchoredFieldDecoder, ...]:
    decoders: list[AnchoredFieldDecoder] = []
    for pred_name, source_name in zip(
        config.prediction_names, config.decoder_sources, strict=True
    ):
        output_spec = config.graph.branch(pred_name).output_spec
        if output_spec is None:
            raise ValueError(f"Prediction branch {pred_name!r} requires an output_spec.")
        decoders.append(
            AnchoredFieldDecoder(
                coord_dim=config.coord_dim,
                width=config.width,
                out_size=output_spec.channels,
                depth=config.decoder_depth,
                num_heads=config.num_heads,
                head_dim=config.head_dim,
                feed_forward_multiplier=feed_forward_multiplier,
                kernel=attention_kernel,
                execution=attention_execution,
                block_size=attention_block_size,
                accumulation_dtype=accumulation_dtype,
                norm_eps=norm_eps,
                rotary=(
                    rotaries.shared_rotary
                    if rotaries.branch_has_coords[source_name]
                    else None
                ),
                condition_dim=config.condition_dim,
                query_chunk_size=query_chunk_size,
                query_workspace_bytes=query_workspace_bytes,
                dtype=config.param_dtype,
                key=next(keys),
            )
        )
    return tuple(decoders)


def _build_canto_modules(
    config: _CANTOConfig,
    rotaries: _CANTORotaries,
    *,
    feed_forward_multiplier: float,
    tokenizer_mode: PatchTokenizerMode,
    max_degree: int,
    patch_feature_channels: int,
    control_latents: int,
    knot_latents: int,
    pool_depth: int,
    pool_self_depth: int,
    fixed_control_count: int | None,
    fixed_knot_lengths: Sequence[int] | None,
    patch_chunk_size: int | None,
    geometry_pool_depth: int,
    geometry_pool_self_depth: int,
    attention_kernel: AttentionKernel,
    attention_execution: AttentionExecution,
    attention_block_size: int | None,
    accumulation_dtype: str,
    norm_eps: float,
    query_chunk_size: int | None,
    query_workspace_bytes: int,
    key: PRNGKey,
) -> _CANTOModules:
    non_nurbs_count = sum(
        1
        for name in config.conditioning_names
        if config.graph.branch(name).geometry_kind != "nurbs_patches"
    )
    key_count = (
        1
        + (1 if config.geometry_depth > 0 else 0)
        + (1 if config.num_geometry_latents is not None else 0)
        + non_nurbs_count
        + 1
        + config.physics_depth * len(config.physics_groups)
        + len(config.interaction_groups)
        + len(config.prediction_names)
    )
    keys = iter(jr.split(key, key_count))
    tokenizer, geometry_processor, geometry_pool = _build_canto_geometry_modules(
        config,
        rotaries,
        feed_forward_multiplier=feed_forward_multiplier,
        tokenizer_mode=tokenizer_mode,
        max_degree=max_degree,
        patch_feature_channels=patch_feature_channels,
        control_latents=control_latents,
        knot_latents=knot_latents,
        pool_depth=pool_depth,
        pool_self_depth=pool_self_depth,
        fixed_control_count=fixed_control_count,
        fixed_knot_lengths=fixed_knot_lengths,
        patch_chunk_size=patch_chunk_size,
        geometry_pool_depth=geometry_pool_depth,
        geometry_pool_self_depth=geometry_pool_self_depth,
        attention_kernel=attention_kernel,
        attention_execution=attention_execution,
        attention_block_size=attention_block_size,
        accumulation_dtype=accumulation_dtype,
        norm_eps=norm_eps,
        keys=keys,
    )
    source_lifts = tuple(
        None
        if config.graph.branch(name).geometry_kind == "nurbs_patches"
        else Linear(
            in_size=config.input_channels[name] + config.coord_dim,
            out_size=config.width,
            activation=jnn.gelu,
            dtype=config.param_dtype,
            key=next(keys),
        )
        for name in config.conditioning_names
    )
    role_embeddings = _scaled_normal(
        next(keys), (len(config.conditioning_names), config.width), config.param_dtype
    )
    physics_processors = tuple(
        tuple(
            LatentTokenBlock(
                config.width,
                num_heads=config.num_heads,
                head_dim=config.head_dim,
                feed_forward_multiplier=feed_forward_multiplier,
                kernel=attention_kernel,
                execution=attention_execution,
                block_size=attention_block_size,
                accumulation_dtype=accumulation_dtype,
                norm_eps=norm_eps,
                condition_dim=config.condition_dim,
                rotary=rotaries.group_rotary[group_name],
                dtype=config.param_dtype,
                key=next(keys),
            )
            for group_name in config.physics_groups
        )
        for _ in range(config.physics_depth)
    )
    attention_kwargs: _ChanneledAttentionOptions = {
        "source_channels": config.width,
        "query_channels": config.width,
        "out_channels": config.width,
        "num_heads": config.num_heads,
        "head_dim": config.head_dim,
        "kernel": attention_kernel,
        "execution": attention_execution,
        "block_size": attention_block_size,
        "accumulation_dtype": accumulation_dtype,
        "dtype": config.param_dtype,
    }
    interaction_attention = tuple(
        MeasureAwareAttention(key=next(keys), **attention_kwargs)
        for _ in config.interaction_groups
    )
    decoders = _build_canto_decoders(
        config,
        rotaries,
        feed_forward_multiplier=feed_forward_multiplier,
        attention_kernel=attention_kernel,
        attention_execution=attention_execution,
        attention_block_size=attention_block_size,
        accumulation_dtype=accumulation_dtype,
        norm_eps=norm_eps,
        query_chunk_size=query_chunk_size,
        query_workspace_bytes=query_workspace_bytes,
        keys=keys,
    )
    return _CANTOModules(
        tokenizer=tokenizer,
        geometry_processor=geometry_processor,
        geometry_pool=geometry_pool,
        source_lifts=source_lifts,
        role_embeddings=role_embeddings,
        physics_processors=physics_processors,
        interaction_attention=interaction_attention,
        decoders=decoders,
    )


@final
class CANTO(AbstractEncodedOperatorModel):
    """CAD-Native Transformer Operator operating directly on rational NURBS patches.

    Encodes multi-patch CAD geometry via a gauge-invariant `NURBSPatchTokenizer`,
    area- or uniform-weighted `MeasureAwareAttention` geometry processing with
    3D/ND `RotaryPositionEmbedding` on patch centroids, optional `PerceiverPool`
    compression, shared-weight branched physics stages with bidirectional
    interactions, optional `AdaLNZero` global conditioning, and KV-cached
    chunked `AnchoredFieldDecoder` heads for surface-only, volume-only, coupled
    surface-volume, or custom `OperatorBranchGraph` tasks.

    ``dtype`` selects the real floating dtype of every learned parameter;
    ``None`` keeps JAX's default floating dtype.
    """

    operator_architecture = "CANTO"
    _operator_prediction_builder: ClassVar = staticmethod(_predict_canto)
    _operator_contract_builder: ClassVar = staticmethod(_canto_contract)

    graph: OperatorBranchGraph
    tokenizer: NURBSPatchTokenizer
    geometry_processor: LatentTokenProcessor | None
    geometry_pool: PerceiverPool | None
    source_lifts: tuple[Linear | None, ...]
    role_embeddings: Array
    physics_groups: tuple[str, ...] = eqx.field(static=True)
    physics_processors: tuple[tuple[LatentTokenBlock, ...], ...]
    interaction_groups: tuple[str, ...] = eqx.field(static=True)
    interaction_attention: tuple[MeasureAwareAttention, ...]
    interaction_rotaries: tuple[RotaryPositionEmbedding | None, ...]
    decoders: tuple[AnchoredFieldDecoder, ...]
    conditioning_names: tuple[str, ...] = eqx.field(static=True)
    prediction_names: tuple[str, ...] = eqx.field(static=True)
    decoder_source_branches: tuple[str, ...] = eqx.field(static=True)
    default_output_branch: str = eqx.field(static=True)
    input_channels: frozendict[str, int] = eqx.field(static=True)
    anchor_counts: frozendict[str, int] = eqx.field(static=True)
    coord_dim: int = eqx.field(static=True)
    param_dim: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    geometry_depth: int = eqx.field(static=True)
    physics_depth: int = eqx.field(static=True)
    measure_mode: PatchMeasureMode = eqx.field(static=True)
    num_geometry_latents: int | None = eqx.field(static=True)
    use_rotary: bool = eqx.field(static=True)
    condition_dim: int | None = eqx.field(static=True)
    global_condition_key: str | None = eqx.field(static=True)
    in_size: tuple[int, ...] = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)

    # Flat keyword-only constructor surface keeps public CANTO options explicit.
    def __init__(
        self,
        *,
        coord_dim: int = 3,
        param_dim: int = 2,
        surface_out_channels: int | Literal["scalar"] | None = None,
        volume_out_channels: int | Literal["scalar"] | None = None,
        graph: OperatorBranchGraph | None = None,
        geometry_source_key: str = "geometry",
        volume_source_key: str | None = None,
        volume_input_channels: int | Literal["scalar"] = 0,
        volume_anchor_count: int = 64,
        surface_query_key: str | None = None,
        volume_query_key: str | None = None,
        input_channels: Mapping[str, int | Literal["scalar"]] | None = None,
        anchor_counts: int | Mapping[str, int] | None = None,
        default_output_branch: str | None = None,
        width: int = 128,
        geometry_depth: int = 2,
        physics_depth: int = 4,
        decoder_depth: int = 2,
        num_heads: int = 8,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        tokenizer_mode: PatchTokenizerMode = "perceiver",
        measure_mode: PatchMeasureMode = "area",
        max_degree: int = 8,
        patch_feature_channels: int = 0,
        control_latents: int = 4,
        knot_latents: int = 2,
        pool_depth: int = 1,
        pool_self_depth: int = 1,
        fixed_control_count: int | None = None,
        fixed_knot_lengths: Sequence[int] | None = None,
        patch_chunk_size: int | None = None,
        num_geometry_latents: int | None = None,
        geometry_pool_depth: int = 1,
        geometry_pool_self_depth: int = 1,
        use_rotary: bool = True,
        condition_dim: int | None = None,
        global_condition_key: str | None = None,
        attention_kernel: AttentionKernel = "softmax",
        attention_execution: AttentionExecution = "auto",
        attention_block_size: int | None = None,
        accumulation_dtype: str = "input",
        norm_eps: float = 1e-6,
        query_chunk_size: int | None = None,
        query_workspace_bytes: int = 4 * 1024 * 1024,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        config = _validate_canto_config(
            coord_dim=coord_dim,
            param_dim=param_dim,
            surface_out_channels=surface_out_channels,
            volume_out_channels=volume_out_channels,
            graph=graph,
            geometry_source_key=geometry_source_key,
            volume_source_key=volume_source_key,
            volume_input_channels=volume_input_channels,
            volume_anchor_count=volume_anchor_count,
            surface_query_key=surface_query_key,
            volume_query_key=volume_query_key,
            input_channels=input_channels,
            anchor_counts=anchor_counts,
            default_output_branch=default_output_branch,
            width=width,
            geometry_depth=geometry_depth,
            physics_depth=physics_depth,
            decoder_depth=decoder_depth,
            num_heads=num_heads,
            head_dim=head_dim,
            measure_mode=measure_mode,
            num_geometry_latents=num_geometry_latents,
            use_rotary=use_rotary,
            condition_dim=condition_dim,
            global_condition_key=global_condition_key,
            dtype=dtype,
        )
        rotaries = _build_canto_rotaries(config)
        modules = _build_canto_modules(
            config,
            rotaries,
            feed_forward_multiplier=feed_forward_multiplier,
            tokenizer_mode=tokenizer_mode,
            max_degree=max_degree,
            patch_feature_channels=patch_feature_channels,
            control_latents=control_latents,
            knot_latents=knot_latents,
            pool_depth=pool_depth,
            pool_self_depth=pool_self_depth,
            fixed_control_count=fixed_control_count,
            fixed_knot_lengths=fixed_knot_lengths,
            patch_chunk_size=patch_chunk_size,
            geometry_pool_depth=geometry_pool_depth,
            geometry_pool_self_depth=geometry_pool_self_depth,
            attention_kernel=attention_kernel,
            attention_execution=attention_execution,
            attention_block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            norm_eps=norm_eps,
            query_chunk_size=query_chunk_size,
            query_workspace_bytes=query_workspace_bytes,
            key=key,
        )
        self.graph = config.graph
        self.tokenizer = modules.tokenizer
        self.geometry_processor = modules.geometry_processor
        self.geometry_pool = modules.geometry_pool
        self.source_lifts = modules.source_lifts
        self.role_embeddings = modules.role_embeddings
        self.physics_groups = config.physics_groups
        self.physics_processors = modules.physics_processors
        self.interaction_groups = config.interaction_groups
        self.interaction_attention = modules.interaction_attention
        self.interaction_rotaries = rotaries.interaction_rotaries
        self.decoders = modules.decoders
        self.conditioning_names = config.conditioning_names
        self.prediction_names = config.prediction_names
        self.decoder_source_branches = config.decoder_sources
        self.default_output_branch = config.default_output_branch
        self.input_channels = frozendict(config.input_channels)
        self.anchor_counts = frozendict(config.anchor_counts)
        self.coord_dim = config.coord_dim
        self.param_dim = config.param_dim
        self.width = config.width
        self.geometry_depth = config.geometry_depth
        self.physics_depth = config.physics_depth
        self.measure_mode = config.measure_mode
        self.num_geometry_latents = config.num_geometry_latents
        self.use_rotary = config.use_rotary
        self.condition_dim = config.condition_dim
        self.global_condition_key = config.global_condition_key
        self.in_size = tuple(
            config.input_channels[name] for name in config.conditioning_names
        )
        self.out_size = config.out_size

    @property
    def operator_output_specs(self) -> dict[str, OperatorOutputSpec]:
        specs: dict[str, OperatorOutputSpec] = {}
        for name in self.prediction_names:
            output_spec = self.graph.branch(name).output_spec
            if output_spec is None:
                raise ValueError(f"Prediction branch {name!r} requires an output_spec.")
            specs[name] = output_spec
        return specs

    def _condition_from_batch(self, batch: OperatorBatch, /) -> Array | None:
        if self.global_condition_key is None or self.condition_dim is None:
            return None
        return _extract_global_condition(
            batch, self.global_condition_key, self.condition_dim
        )

    def _encode_nurbs_source(
        self,
        source: NURBSPatchSamples,
        case_shape: tuple[int, ...],
        condition: Array | None,
        /,
    ) -> EncodedOperatorState:
        work_dtype = self.role_embeddings.dtype
        tokens = self.tokenizer(source, case_shape=case_shape)
        centroids = source.centroids(case_shape=case_shape).astype(work_dtype)
        pmask = source.mask_array(case_shape=case_shape)
        weights = _canonical_patch_weights(
            source, self.measure_mode, case_shape, work_dtype
        )

        layer_values: tuple[Array, ...] = ()
        if self.geometry_processor is not None:
            tokens, geo_layers = self.geometry_processor(
                tokens,
                weights,
                pmask,
                coordinates=centroids if self.use_rotary else None,
                condition=condition,
                return_layers=True,
            )
            layer_values = geo_layers

        fingerprint = operator_context_fingerprint(source, case_shape=case_shape)
        if self.geometry_pool is not None:
            pooled = self.geometry_pool(tokens, weights=weights, mask=pmask)
            has_any = jnp.any(
                pmask & jnp.isfinite(weights) & (weights > 0.0),
                axis=-1,
                keepdims=True,
            )
            pooled_mask = jnp.broadcast_to(
                has_any, case_shape + (self.geometry_pool.num_latents,)
            )
            pooled_weights = pooled_mask.astype(pooled.dtype)
            return EncodedOperatorState(
                kind="learned",
                values=pooled,
                coordinates=None,
                weights=pooled_weights,
                mask=pooled_mask,
                case_shape=case_shape,
                schema_fingerprint=fingerprint,
            )

        return EncodedOperatorState(
            kind="parametric_patch",
            values=_masked(tokens, pmask),
            coordinates=centroids,
            weights=weights,
            mask=pmask,
            case_shape=case_shape,
            schema_fingerprint=fingerprint,
            layer_values=layer_values,
        )

    def _encode_function_branch(
        self,
        batch: OperatorBatch,
        name: str,
        index: int,
        /,
    ) -> EncodedOperatorState:
        spec = self.graph.branch(name)
        if spec.source_name is None:
            raise ValueError(f"Conditioning branch {name!r} requires a source_name.")
        source = batch.input(spec.source_name)
        if not isinstance(source, FunctionSamples):
            raise TypeError(
                f"CANTO branch {name!r} requires FunctionSamples; "
                f"got {type(source).__name__}."
            )
        lift = self.source_lifts[index]
        if lift is None:
            raise RuntimeError(f"Non-NURBS branch {name!r} requires a source lift.")
        work_dtype = self.role_embeddings.dtype
        coordinates, weights, mask = _flatten_geometry(source, batch.case_shape)
        if coordinates.shape[-1] != self.coord_dim:
            raise ValueError(
                f"CANTO branch {name!r} expected coord_dim {self.coord_dim}; "
                f"got {coordinates.shape[-1]}."
            )
        coords_cast = coordinates.astype(work_dtype)
        weights_cast = weights.astype(work_dtype)
        values: Array | None = None
        if self.input_channels[name] == 0:
            if source.values is not None:
                raise ValueError(
                    f"CANTO coordinate-only branch {name!r} declared 0 input channels "
                    "and cannot consume source values."
                )
        else:
            values = _flatten_function_values(
                source, batch.case_shape, self.input_channels[name]
            ).astype(work_dtype)

        count = coords_cast.shape[-2]
        anchors = self.anchor_counts[name]
        if anchors > count:
            raise ValueError(
                f"CANTO branch {name!r} cannot choose {anchors} anchors from {count} points."
            )
        selected = np.rint(np.linspace(0, count - 1, anchors)).astype(np.int32)
        anchor_coords = jnp.take(coords_cast, selected, axis=-2)
        anchor_weights = jnp.take(weights_cast, selected, axis=-1)
        anchor_mask = jnp.take(mask, selected, axis=-1)
        safe_anchor_coords = _masked(anchor_coords, anchor_mask)
        if values is None:
            lift_input = safe_anchor_coords
        else:
            anchor_vals = _masked(jnp.take(values, selected, axis=-2), anchor_mask)
            lift_input = jnp.concatenate((anchor_vals, safe_anchor_coords), axis=-1)
        anchor_values = lift(lift_input)
        return EncodedOperatorState(
            kind="sampled_anchor",
            values=_masked(anchor_values, anchor_mask),
            coordinates=safe_anchor_coords,
            weights=jnp.where(
                anchor_mask,
                anchor_weights,
                jnp.asarray(0.0, dtype=anchor_weights.dtype),
            ),
            mask=anchor_mask,
            case_shape=batch.case_shape,
            schema_fingerprint=operator_context_fingerprint(
                source, case_shape=batch.case_shape
            ),
        )

    def encode_inputs(
        self,
        batch: OperatorBatch,
        /,
        *,
        condition: Array | None = None,
        key: EvalKey = DOC_KEY0,
    ) -> BranchedEncodedOperatorState:
        del key
        resolved_condition = (
            self._condition_from_batch(batch) if condition is None else condition
        )
        nurbs_cache: dict[str, EncodedOperatorState] = {}
        branches: dict[str, EncodedOperatorState] = {}
        for index, name in enumerate(self.conditioning_names):
            spec = self.graph.branch(name)
            if spec.source_name is None:
                raise ValueError(f"Conditioning branch {name!r} requires a source_name.")
            if spec.geometry_kind == "nurbs_patches":
                if spec.source_name not in nurbs_cache:
                    raw = batch.input(spec.source_name)
                    if not isinstance(raw, NURBSPatchSamples):
                        raise TypeError(
                            f"CANTO NURBS branch {name!r} requires NURBSPatchSamples; "
                            f"got {type(raw).__name__}."
                        )
                    nurbs_cache[spec.source_name] = self._encode_nurbs_source(
                        raw, batch.case_shape, resolved_condition
                    )
                base_state = nurbs_cache[spec.source_name]
            else:
                base_state = self._encode_function_branch(batch, name, index)
            shifted = _masked(
                base_state.values
                + jnp.broadcast_to(self.role_embeddings[index], base_state.values.shape),
                base_state.mask,
            )
            branches[name] = base_state.replace_layers(
                base_state.layer_values + (shifted,)
            )

        state = BranchedEncodedOperatorState(branches, condition=resolved_condition)
        attention = dict(
            zip(self.interaction_groups, self.interaction_attention, strict=True)
        )
        rotary_map = (
            {
                group_name: rotary
                for group_name, rotary in zip(
                    self.interaction_groups, self.interaction_rotaries, strict=True
                )
                if rotary is not None
            }
            if self.use_rotary
            else None
        )
        for stage, blocks in enumerate(self.physics_processors):
            block_by_group = dict(zip(self.physics_groups, blocks, strict=True))
            replacements: dict[str, EncodedOperatorState] = {}
            for name in self.conditioning_names:
                branch = state.branch(name)
                block = block_by_group[self.graph.branch(name).processor_group]
                updated = block(
                    branch.values,
                    branch.weights,
                    branch.mask,
                    coordinates=branch.coordinates if block.rotary is not None else None,
                    condition=resolved_condition,
                )
                replacements[name] = branch.replace_layers(
                    branch.layer_values + (updated,)
                )
            state = state.replace(replacements)
            state = apply_branch_interactions(
                state,
                self.graph,
                attention,
                stage,
                rotary_by_group=rotary_map,
            )
        return state

    def project_decoder_context(
        self,
        state: BranchedEncodedOperatorState,
        branch_name: str,
        /,
    ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
        """Pre-project decoder ``(K, V)`` tensors once for repeated query batches."""
        if branch_name not in self.prediction_names:
            raise KeyError(
                f"Unknown CANTO prediction branch {branch_name!r}; "
                f"expected {self.prediction_names}."
            )
        index = self.prediction_names.index(branch_name)
        source_branch = state.branch(self.decoder_source_branches[index])
        return self.decoders[index].project_context(
            source_branch.values,
            source_branch.coordinates,
            anchor_mask=source_branch.mask,
        )

    def decode_branch(
        self,
        state: BranchedEncodedOperatorState,
        branch_name: str,
        query: FunctionSamples,
        /,
        *,
        condition: Array | None = None,
        projected_keys: Sequence[Array] = (),
        projected_values: Sequence[Array] = (),
    ) -> Array:
        if branch_name not in self.prediction_names:
            raise KeyError(
                f"Unknown CANTO prediction branch {branch_name!r}; "
                f"expected {self.prediction_names}."
            )
        index = self.prediction_names.index(branch_name)
        decoder = self.decoders[index]
        branch = state.branch(self.decoder_source_branches[index])
        coordinates = query.coordinates_array(case_shape=state.case_shape)
        if coordinates.shape[-1] != self.coord_dim:
            raise ValueError(
                f"CANTO branch {branch_name!r} expected query coordinate dimension "
                f"{self.coord_dim}; got {coordinates.shape[-1]}."
            )
        query_mask = query.mask_array(case_shape=state.case_shape)
        resolved_condition = state.condition if condition is None else condition
        return decoder(
            branch.values,
            branch.weights,
            branch.mask,
            coordinates.astype(self.role_embeddings.dtype),
            query_mask,
            anchor_coordinates=branch.coordinates,
            condition=resolved_condition,
            projected_keys=projected_keys,
            projected_values=projected_values,
        )

    def decode_queries(
        self,
        state: BranchedEncodedOperatorState,
        queries: Mapping[str, FunctionSamples],
        /,
        *,
        condition: Array | None = None,
    ) -> frozendict[str, Array]:
        if set(queries) != set(self.prediction_names):
            raise ValueError("queries must cover every CANTO prediction branch exactly.")
        resolved_condition = state.condition if condition is None else condition
        return frozendict(
            {
                name: self.decode_branch(
                    state, name, queries[name], condition=resolved_condition
                )
                for name in self.prediction_names
            }
        )

    def decode_query(
        self,
        state: BranchedEncodedOperatorState,
        query: FunctionSamples,
        /,
        *,
        condition: Array | None = None,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        del key
        resolved_condition = state.condition if condition is None else condition
        return self.decode_branch(
            state, self.default_output_branch, query, condition=resolved_condition
        )

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        condition = self._condition_from_batch(batch)
        state = self.encode_inputs(batch, condition=condition, key=key)
        return self.decode_query(
            state, batch.require_single_query(), condition=condition, key=key
        )

    def __call__(
        self,
        x: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("CANTO requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)

    def _value_regularity(self) -> DerivativeRegularity | None:
        state: DerivativeRegularity | None = self.tokenizer._value_regularity()
        if self.geometry_processor is not None:
            state = compose_regularity(state, self.geometry_processor._value_regularity())
        if self.geometry_pool is not None:
            state = compose_regularity(state, self.geometry_pool._value_regularity())
        lift_regs = [
            lift._value_regularity() for lift in self.source_lifts if lift is not None
        ]
        if lift_regs:
            state = sum_regularity((state, *lift_regs))
        interaction_terms: list[DerivativeRegularity | None] = [AFFINE]
        for attention, rotary in zip(
            self.interaction_attention, self.interaction_rotaries, strict=True
        ):
            attn_reg = _measure_attention_regularity(attention)
            if rotary is not None:
                attn_reg = compose_regularity(rotary._value_regularity(), attn_reg)
            interaction_terms.append(attn_reg)
        interaction = sum_regularity(interaction_terms)
        for stage, blocks in enumerate(self.physics_processors):
            state = compose_regularity(
                state,
                sum_regularity(block._value_regularity() for block in blocks),
                interaction if self.graph.interactions_at(stage) else AFFINE,
            )
        return sum_regularity(
            decoder._value_regularity(state) for decoder in self.decoders
        )


register_artifact_value("phydrax.operator.layer:NURBSPatchTokenizer", NURBSPatchTokenizer)


__all__ = [
    "CANTO",
    "NURBSPatchTokenizer",
    "PatchMeasureMode",
    "PatchTokenizerMode",
]
