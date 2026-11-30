#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import ClassVar, final, Literal, overload

import equinox as eqx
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
from phydrax.nn._utils import _get_size
from phydrax.nn.layers._linear import Linear
from phydrax.nn.layers._measure_attention import (
    AttentionExecution,
    AttentionKernel,
    MeasureAwareAttention,
)
from phydrax.nn.layers._rotary import RotaryPositionEmbedding
from phydrax.nn.operator.branches import (
    apply_branch_interactions,
    BranchedEncodedOperatorState,
    OperatorBranchGraph,
)
from phydrax.nn.operator.capabilities import ConfiguredOperatorContract
from phydrax.nn.operator.context import (
    EncodedOperatorState,
    operator_context_fingerprint,
)
from phydrax.nn.operator.data import (
    FunctionSamples,
    OperatorBatch,
    OperatorFieldBatch,
    OperatorOutputSpec,
    OperatorPrediction,
)
from phydrax.nn.operator.encoded import AbstractEncodedOperatorModel
from phydrax.nn.operator.layers._attention import _measure_attention_regularity
from phydrax.nn.operator.layers._pooling import (
    _AttentionOptions,
    _ChanneledAttentionOptions,
    _feature_norm,
    _feature_norm_regularity,
    _masked,
    _scaled_normal,
    AnchoredFieldDecoder,
    LatentTokenBlock,
)

from .....typing import PRNGKey


def _pooled_tokens_regularity(
    lift: Linear, attention: MeasureAwareAttention, /
) -> DerivativeRegularity | None:
    """Regularity of parameter tokens updated by attention to lifted samples."""
    return compose_regularity(
        lift._value_regularity(),
        sum_regularity((AFFINE, _measure_attention_regularity(attention))),
    )


def _query_decoder_regularity(
    tokens: DerivativeRegularity | None,
    query_lift: Linear,
    attention: MeasureAwareAttention,
    norm: eqx.nn.RMSNorm,
    projection: Linear,
    /,
) -> DerivativeRegularity | None:
    """Regularity of attending lifted query coordinates to encoded tokens."""
    query = query_lift._value_regularity()
    attended = compose_regularity(
        sum_regularity((tokens, query)), _measure_attention_regularity(attention)
    )
    return compose_regularity(
        sum_regularity((query, attended)),
        _feature_norm_regularity(norm),
        projection._value_regularity(),
    )


def _flatten_function_values(
    samples: FunctionSamples,
    case_shape: tuple[int, ...],
    channels: int,
    /,
) -> Array:
    if samples.values is None:
        raise ValueError("Operator source samples require values.")
    sample_shape = samples.sample_shape
    sample_ndim = len(sample_shape)
    count = prod(sample_shape)
    array = samples.values
    scalar_shape = case_shape + sample_shape
    if tuple(array.shape) == scalar_shape:
        values = array.reshape(case_shape + (count, 1))
    elif (
        array.ndim == len(case_shape) + sample_ndim + 1
        and tuple(array.shape[: len(case_shape)]) == case_shape
        and tuple(array.shape[len(case_shape) : -1]) == sample_shape
    ):
        values = array.reshape(case_shape + (count, array.shape[-1]))
    else:
        raise ValueError(
            f"Operator source values must have case/sample axes and at most one channel axis; got {array.shape}."
        )
    if values.shape[-1] != channels:
        raise ValueError(
            f"Expected {channels} source channels across value leaves; got {values.shape[-1]}."
        )
    return values


def _flatten_geometry(
    samples: FunctionSamples,
    case_shape: tuple[int, ...],
    /,
) -> tuple[Array, Array, Array]:
    count = prod(samples.sample_shape)
    coordinates = samples.coordinates_array(case_shape=case_shape, flatten=True)
    weights = samples.quadrature(case_shape=case_shape).reshape(case_shape + (count,))
    mask = samples.mask_array(case_shape=case_shape).reshape(case_shape + (count,))
    return coordinates, weights, mask


def _branch_input_channels(value: int | Literal["scalar"], /) -> int:
    if value == 0 and not isinstance(value, bool):
        return 0
    return _get_size(value)


def _extract_global_condition(
    batch: OperatorBatch,
    key_name: str,
    condition_dim: int,
    /,
) -> Array:
    cond_samples = batch.input(key_name)
    if not isinstance(cond_samples, FunctionSamples):
        raise TypeError(
            f"Global condition input {key_name!r} must be a FunctionSamples value."
        )
    if cond_samples.values is None:
        raise ValueError(f"Global condition input {key_name!r} has no values.")
    values = jnp.asarray(cond_samples.values)
    case_shape = batch.case_shape
    if tuple(values.shape) == case_shape + (1, condition_dim):
        return values.reshape(case_shape + (condition_dim,))
    if tuple(values.shape) == case_shape + (condition_dim,):
        return values
    if condition_dim == 1 and tuple(values.shape) in (case_shape, case_shape + (1,)):
        return values.reshape(case_shape + (1,))
    raise ValueError(
        f"Global condition input {key_name!r} must have shape "
        f"{case_shape + (1, condition_dim)} or {case_shape + (condition_dim,)}; "
        f"got {values.shape}."
    )


@final
class LatentTokenProcessor(StrictModule, ParameterOwner):
    """Shared fixed-cardinality latent processor used by UPT-style models.

    `dtype` selects the real floating dtype of every block parameter; `None`
    keeps JAX's default floating dtype.
    """

    blocks: tuple[LatentTokenBlock, ...]
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        width: int,
        depth: int,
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
        # Resolve an explicit parameter dtype before any key use.
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_width = positive_integer(width, "width")
        resolved_depth = positive_integer(depth, "depth")
        blocks = tuple(
            LatentTokenBlock(
                resolved_width,
                num_heads=num_heads,
                head_dim=head_dim,
                feed_forward_multiplier=feed_forward_multiplier,
                kernel=kernel,
                execution=execution,
                block_size=block_size,
                accumulation_dtype=accumulation_dtype,
                norm_eps=norm_eps,
                condition_dim=condition_dim,
                rotary=rotary,
                dtype=param_dtype,
                key=block_key,
            )
            for block_key in jr.split(key, resolved_depth)
        )
        self.blocks = blocks
        self.width = resolved_width
        self.depth = resolved_depth

    @overload
    def __call__(
        self,
        values: Array,
        weights: Array,
        mask: Array,
        /,
        *,
        coordinates: Array | None = None,
        condition: Array | None = None,
        return_layers: Literal[False] = False,
    ) -> Array: ...

    @overload
    def __call__(
        self,
        values: Array,
        weights: Array,
        mask: Array,
        /,
        *,
        coordinates: Array | None = None,
        condition: Array | None = None,
        return_layers: Literal[True],
    ) -> tuple[Array, tuple[Array, ...]]: ...

    def __call__(
        self,
        values: Array,
        weights: Array,
        mask: Array,
        /,
        *,
        coordinates: Array | None = None,
        condition: Array | None = None,
        return_layers: bool = False,
    ) -> Array | tuple[Array, tuple[Array, ...]]:
        hidden = values
        layers: list[Array] = []
        for block in self.blocks:
            hidden = block(
                hidden,
                weights,
                mask,
                coordinates=coordinates,
                condition=condition,
            )
            layers.append(hidden)
        if return_layers:
            return hidden, tuple(layers)
        return hidden

    def _value_regularity(self) -> DerivativeRegularity | None:
        return compose_regularity(*(block._value_regularity() for block in self.blocks))


@final
class UPT(AbstractEncodedOperatorModel):
    """Universal Physics Transformer with fixed latent tokens and query decoding.

    `dtype` selects the real floating dtype of every learned parameter: lifts,
    latent tokens, attention, processor, normalization and projection. It is a
    construction choice, not an input cast; `None` keeps JAX's default floating
    dtype.
    """

    operator_architecture = "UPT"

    source_lift: Linear
    latent_tokens: Array
    encoder_attention: MeasureAwareAttention
    processor: LatentTokenProcessor
    query_lift: Linear
    decoder_attention: MeasureAwareAttention
    decoder_norm: eqx.nn.RMSNorm
    projection: Linear
    source_key: str | None = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    coord_dim: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    num_tokens: int = eqx.field(static=True)
    in_size: int | Literal["scalar"] = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)

    # Flat keyword-only constructor surface keeps public UPT options explicit.
    def __init__(
        self,
        *,
        in_channels: int | Literal["scalar"],
        out_channels: int | Literal["scalar"],
        coord_dim: int,
        width: int = 128,
        num_tokens: int = 64,
        depth: int = 4,
        num_heads: int = 8,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        source_key: str | None = None,
        attention_kernel: AttentionKernel = "softmax",
        attention_execution: AttentionExecution = "auto",
        attention_block_size: int | None = None,
        accumulation_dtype: str = "input",
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        # Resolve an explicit parameter dtype before any key use.
        param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        resolved_in = _get_size(in_channels)
        resolved_out = _get_size(out_channels)
        resolved_coord_dim = positive_integer(coord_dim, "coord_dim")
        resolved_width = positive_integer(width, "width")
        resolved_num_tokens = positive_integer(num_tokens, "num_tokens")
        resolved_depth = positive_integer(depth, "depth")
        resolved_heads = positive_integer(num_heads, "num_heads")
        resolved_head_dim = (
            resolved_width // resolved_heads
            if head_dim is None
            else positive_integer(head_dim, "head_dim")
        )
        if head_dim is None and resolved_width % resolved_heads != 0:
            raise ValueError("UPT width must be divisible by num_heads.")
        resolved_ffn_mult = finite_real_scalar(
            feed_forward_multiplier, "feed_forward_multiplier"
        )
        if round(resolved_ffn_mult * resolved_width) <= 0:
            raise ValueError("feed_forward_multiplier must produce a positive width.")
        keys = jr.split(key, 8)
        attention_kwargs: _AttentionOptions = {
            "num_heads": resolved_heads,
            "head_dim": resolved_head_dim,
            "kernel": attention_kernel,
            "execution": attention_execution,
            "block_size": attention_block_size,
            "accumulation_dtype": accumulation_dtype,
            "dtype": param_dtype,
        }
        self.source_lift = Linear(
            in_size=resolved_in + resolved_coord_dim,
            out_size=resolved_width,
            activation=jnn.gelu,
            dtype=param_dtype,
            key=keys[0],
        )
        self.latent_tokens = _scaled_normal(
            keys[1], (resolved_num_tokens, resolved_width), param_dtype
        )
        self.encoder_attention = MeasureAwareAttention(
            source_channels=resolved_width,
            query_channels=resolved_width,
            out_channels=resolved_width,
            key=keys[2],
            **attention_kwargs,
        )
        self.processor = LatentTokenProcessor(
            resolved_width,
            resolved_depth,
            num_heads=resolved_heads,
            head_dim=resolved_head_dim,
            feed_forward_multiplier=resolved_ffn_mult,
            kernel=attention_kernel,
            execution=attention_execution,
            block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            dtype=param_dtype,
            key=keys[3],
        )
        self.query_lift = Linear(
            in_size=resolved_coord_dim,
            out_size=resolved_width,
            activation=jnn.gelu,
            dtype=param_dtype,
            key=keys[4],
        )
        self.decoder_attention = MeasureAwareAttention(
            source_channels=resolved_width,
            query_channels=resolved_width,
            out_channels=resolved_width,
            key=keys[5],
            **attention_kwargs,
        )
        self.decoder_norm = eqx.nn.RMSNorm(
            resolved_width, eps=1e-6, use_bias=False, dtype=param_dtype
        )
        self.projection = Linear(
            in_size=resolved_width,
            out_size=resolved_out,
            activation=None,
            dtype=param_dtype,
            key=keys[6],
        )
        self.source_key = source_key
        self.in_channels = resolved_in
        self.out_channels = resolved_out
        self.coord_dim = resolved_coord_dim
        self.width = resolved_width
        self.num_tokens = resolved_num_tokens
        self.in_size = in_channels
        self.out_size = out_channels

    def _source(self, batch: OperatorBatch, /) -> FunctionSamples:
        if self.source_key is not None:
            source = batch.input(self.source_key)
        elif len(batch.inputs) != 1:
            raise ValueError(
                "UPT requires source_key when OperatorBatch has multiple inputs."
            )
        else:
            source = next(iter(batch.inputs.values()))
        if not isinstance(source, FunctionSamples):
            raise TypeError("UPT requires FunctionSamples inputs.")
        return source

    def encode_inputs(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> EncodedOperatorState:
        del key
        source = self._source(batch)
        values = _flatten_function_values(source, batch.case_shape, self.in_channels)
        coordinates, weights, source_mask = _flatten_geometry(source, batch.case_shape)
        if coordinates.shape[-1] != self.coord_dim:
            raise ValueError(
                f"UPT expected coordinate dimension {self.coord_dim}; got {coordinates.shape[-1]}."
            )
        source_features = self.source_lift(
            jnp.concatenate((values, coordinates), axis=-1)
        )
        cases = prod(batch.case_shape) if batch.case_shape else 1
        source_count = source_features.shape[-2]
        flattened_source = source_features.reshape((cases, source_count, self.width))
        tokens = jnp.broadcast_to(
            self.latent_tokens, (cases, self.num_tokens, self.width)
        )
        token_mask = jnp.ones((cases, self.num_tokens), dtype=jnp.bool_)
        encoded = tokens + self.encoder_attention(
            flattened_source,
            tokens,
            weights.reshape((cases, source_count)),
            source_mask=source_mask.reshape((cases, source_count)),
            query_mask=token_mask,
        )
        token_weights = jnp.ones((cases, self.num_tokens), dtype=encoded.dtype)
        encoded, layers = self.processor(
            encoded,
            token_weights,
            token_mask,
            return_layers=True,
        )
        shape = batch.case_shape + (self.num_tokens,)
        layer_values = tuple(layer.reshape(shape + (self.width,)) for layer in layers)
        return EncodedOperatorState(
            kind="learned",
            values=encoded.reshape(shape + (self.width,)),
            coordinates=None,
            weights=token_weights.reshape(shape),
            mask=token_mask.reshape(shape),
            case_shape=batch.case_shape,
            schema_fingerprint=operator_context_fingerprint(
                source, case_shape=batch.case_shape
            ),
            layer_values=layer_values,
        )

    def decode_query(
        self,
        state: EncodedOperatorState,
        query: FunctionSamples,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        del key
        coordinates = query.coordinates_array(case_shape=state.case_shape, flatten=True)
        if coordinates.shape[-1] != self.coord_dim:
            raise ValueError(
                f"UPT expected query coordinate dimension {self.coord_dim}; got {coordinates.shape[-1]}."
            )
        cases = prod(state.case_shape) if state.case_shape else 1
        query_count = prod(query.sample_shape)
        query_mask = query.mask_array(case_shape=state.case_shape).reshape(
            (cases, query_count)
        )
        query_features = self.query_lift(coordinates).reshape(
            (cases, query_count, self.width)
        )
        source = state.values.reshape((cases, state.num_tokens, self.width))
        attended = self.decoder_attention(
            source,
            query_features,
            state.weights.reshape((cases, state.num_tokens)),
            source_mask=state.mask.reshape((cases, state.num_tokens)),
            query_mask=query_mask,
        )
        decoded = _feature_norm(self.decoder_norm, query_features + attended)
        output = _masked(self.projection(decoded), query_mask)
        shaped = output.reshape(
            state.case_shape + query.sample_shape + (self.out_channels,)
        )
        return shaped[..., 0] if self.out_size == "scalar" else shaped

    def __call__(
        self,
        x: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("UPT requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)

    def _value_regularity(self) -> DerivativeRegularity | None:
        encoded = compose_regularity(
            _pooled_tokens_regularity(self.source_lift, self.encoder_attention),
            self.processor._value_regularity(),
        )
        return _query_decoder_regularity(
            encoded,
            self.query_lift,
            self.decoder_attention,
            self.decoder_norm,
            self.projection,
        )


def _predict_abupt(
    model: ABUPT,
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


def _abupt_contract(model: ABUPT, /) -> ConfiguredOperatorContract:
    from phydrax.nn.operator.catalog import operator_architecture_contract

    contract = operator_architecture_contract("ABUPT")
    capabilities = contract.capabilities
    if model.global_condition_key is not None:
        capabilities = replace(
            capabilities,
            global_condition_sources=(model.global_condition_key,),
        )
    if any(channels == 0 for channels in model.input_channels.values()):
        if "geometry" not in capabilities.input_representations:
            capabilities = replace(
                capabilities,
                input_representations=("geometry",) + capabilities.input_representations,
            )
    if capabilities == contract.capabilities:
        return contract
    return replace(contract, capabilities=capabilities)


@dataclass(frozen=True, slots=True)
class _ABUPTBranchMaps:
    conditioning_names: tuple[str, ...]
    prediction_names: tuple[str, ...]
    input_channels: frozendict[str, int]
    coord_dims: frozendict[str, int]
    anchor_counts: frozendict[str, int]
    pre_depths: dict[str, int]
    default_output_branch: str
    out_size: int | Literal["scalar"]
    processor_groups: tuple[str, ...]
    interaction_groups: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ABUPTConfig:
    param_dtype: RealPrecisionDType | None
    maps: _ABUPTBranchMaps
    width: int
    depth: int
    decoder_depth: int
    num_heads: int
    head_dim: int
    feed_forward_multiplier: float
    query_chunk_size: int | None
    query_workspace_bytes: int
    condition_dim: int | None
    global_condition_key: str | None
    use_rotary: bool
    group_rotaries: dict[str, RotaryPositionEmbedding | None]
    interaction_rotaries: tuple[RotaryPositionEmbedding | None, ...]
    branch_rotaries: dict[str, RotaryPositionEmbedding | None]


@dataclass(frozen=True, slots=True)
class _ABUPTModules:
    source_lifts: tuple[Linear, ...]
    role_embeddings: Array
    pre_processors: tuple[LatentTokenProcessor | None, ...]
    self_processors: tuple[tuple[LatentTokenBlock, ...], ...]
    interaction_attention: tuple[MeasureAwareAttention, ...]
    decoders: tuple[AnchoredFieldDecoder, ...]


def _validate_abupt_anchors_and_pre_depths(
    conditioning_names: tuple[str, ...],
    anchor_counts: int | Mapping[str, int],
    pre_processor_depths: Mapping[str, int] | Sequence[tuple[str, int]],
    /,
) -> tuple[frozendict[str, int], dict[str, int]]:
    if isinstance(anchor_counts, Mapping):
        if set(anchor_counts) != set(conditioning_names):
            raise ValueError(
                "anchor_counts must cover every conditioning branch exactly."
            )
        resolved_anchors = {
            name: positive_integer(anchor_counts[name], f"anchor_counts[{name!r}]")
            for name in conditioning_names
        }
    else:
        anchor_count = positive_integer(anchor_counts, "anchor_counts")
        resolved_anchors = {name: anchor_count for name in conditioning_names}

    pre_depths = dict(pre_processor_depths)
    unknown_pre = set(pre_depths) - set(conditioning_names)
    if unknown_pre:
        raise ValueError(
            f"pre_processor_depths references unknown branches {sorted(unknown_pre)}."
        )
    resolved_pre_depths = {
        name: nonnegative_integer(
            pre_depths.get(name, 0), f"pre_processor_depths[{name!r}]"
        )
        for name in conditioning_names
    }
    return frozendict(resolved_anchors), resolved_pre_depths


def _validate_abupt_branch_maps(
    graph: OperatorBranchGraph,
    *,
    input_channels: Mapping[str, int | Literal["scalar"]],
    coord_dims: Mapping[str, int],
    anchor_counts: int | Mapping[str, int],
    pre_processor_depths: Mapping[str, int] | Sequence[tuple[str, int]],
    default_output_branch: str | None,
    depth: int,
) -> _ABUPTBranchMaps:
    conditioning_names = graph.conditioning_names
    prediction_names = graph.prediction_names
    if not conditioning_names:
        raise ValueError("ABUPT requires at least one conditioning branch.")
    if not prediction_names:
        raise ValueError("ABUPT requires at least one prediction branch.")
    if any(not graph.branch(name).conditions for name in prediction_names):
        raise ValueError(
            "ABUPT prediction branches must also condition so their anchors can decode."
        )
    if set(input_channels) != set(conditioning_names):
        raise ValueError("input_channels must cover every conditioning branch exactly.")
    if set(coord_dims) != set(conditioning_names):
        raise ValueError("coord_dims must cover every conditioning branch exactly.")
    resolved_anchors, resolved_pre_depths = _validate_abupt_anchors_and_pre_depths(
        conditioning_names, anchor_counts, pre_processor_depths
    )
    resolved_channels = frozendict(
        {
            name: _branch_input_channels(input_channels[name])
            for name in conditioning_names
        }
    )
    resolved_coord_dims = frozendict(
        {
            name: positive_integer(coord_dims[name], f"coord_dims[{name!r}]")
            for name in conditioning_names
        }
    )
    chosen_output = (
        prediction_names[0]
        if default_output_branch is None
        else str(default_output_branch)
    )
    if chosen_output not in prediction_names:
        raise ValueError("default_output_branch must be a prediction branch.")
    default_spec = graph.branch(chosen_output).output_spec
    if default_spec is None:
        raise ValueError("Default output branch requires an output_spec.")
    for interaction in graph.interactions:
        if interaction.stage >= depth:
            raise ValueError("Branch interaction stages must be smaller than depth.")
    processor_groups = tuple(
        dict.fromkeys(graph.branch(name).processor_group for name in conditioning_names)
    )
    interaction_groups = tuple(
        sorted({item.parameter_group for item in graph.interactions})
    )
    return _ABUPTBranchMaps(
        conditioning_names=conditioning_names,
        prediction_names=prediction_names,
        input_channels=resolved_channels,
        coord_dims=resolved_coord_dims,
        anchor_counts=resolved_anchors,
        pre_depths=resolved_pre_depths,
        default_output_branch=chosen_output,
        out_size=default_spec.channels,
        processor_groups=processor_groups,
        interaction_groups=interaction_groups,
    )


def _shared_coord_dim(
    dims: set[int],
    *,
    use_rotary: bool,
    error_message: str,
) -> int:
    if use_rotary and len(dims) != 1:
        raise ValueError(error_message)
    return next(iter(dims))


def _resolve_abupt_rotaries(
    graph: OperatorBranchGraph,
    maps: _ABUPTBranchMaps,
    *,
    use_rotary: bool,
    head_dim: int,
    param_dtype: RealPrecisionDType | None,
) -> tuple[
    dict[str, RotaryPositionEmbedding | None],
    tuple[RotaryPositionEmbedding | None, ...],
    dict[str, RotaryPositionEmbedding | None],
]:
    group_coord_dims = {
        group_name: _shared_coord_dim(
            {
                maps.coord_dims[name]
                for name in maps.conditioning_names
                if graph.branch(name).processor_group == group_name
            },
            use_rotary=use_rotary,
            error_message=(
                f"Processor group {group_name!r} with use_rotary=True requires "
                "matching coord_dims across member branches."
            ),
        )
        for group_name in maps.processor_groups
    }
    interaction_coord_dims = {
        group_name: _shared_coord_dim(
            {
                maps.coord_dims[endpoint]
                for item in graph.interactions
                if item.parameter_group == group_name
                for endpoint in (item.source, item.target)
            },
            use_rotary=use_rotary,
            error_message=(
                f"Interaction group {group_name!r} with use_rotary=True requires "
                "matching coord_dims across connected branches."
            ),
        )
        for group_name in maps.interaction_groups
    }

    rotary_cache: dict[int, RotaryPositionEmbedding] = {}

    def rotary_for(dim: int) -> RotaryPositionEmbedding | None:
        if not use_rotary:
            return None
        if dim not in rotary_cache:
            rotary_cache[dim] = RotaryPositionEmbedding(
                coord_dim=dim,
                head_dim=head_dim,
                dtype=param_dtype,
            )
        return rotary_cache[dim]

    group_rotaries = {
        group_name: rotary_for(group_coord_dims[group_name])
        for group_name in maps.processor_groups
    }
    interaction_rotaries = tuple(
        rotary_for(interaction_coord_dims[group_name])
        for group_name in maps.interaction_groups
    )
    branch_rotaries = {
        name: rotary_for(maps.coord_dims[name]) for name in maps.conditioning_names
    }
    return group_rotaries, interaction_rotaries, branch_rotaries


def _build_abupt_decoders(
    graph: OperatorBranchGraph,
    config: _ABUPTConfig,
    *,
    attention_kernel: AttentionKernel,
    attention_execution: AttentionExecution,
    attention_block_size: int | None,
    accumulation_dtype: str,
    keys: Iterator[PRNGKey],
) -> tuple[AnchoredFieldDecoder, ...]:
    maps = config.maps
    decoders: list[AnchoredFieldDecoder] = []
    for name in maps.prediction_names:
        output_spec = graph.branch(name).output_spec
        if output_spec is None:
            raise ValueError(f"Prediction branch {name!r} requires an output_spec.")
        decoders.append(
            AnchoredFieldDecoder(
                coord_dim=maps.coord_dims[name],
                width=config.width,
                out_size=output_spec.channels,
                depth=config.decoder_depth,
                num_heads=config.num_heads,
                head_dim=config.head_dim,
                feed_forward_multiplier=config.feed_forward_multiplier,
                kernel=attention_kernel,
                execution=attention_execution,
                block_size=attention_block_size,
                accumulation_dtype=accumulation_dtype,
                rotary=config.branch_rotaries[name],
                condition_dim=config.condition_dim,
                query_chunk_size=config.query_chunk_size,
                query_workspace_bytes=config.query_workspace_bytes,
                dtype=config.param_dtype,
                key=next(keys),
            )
        )
    return tuple(decoders)


def _validate_abupt_config(
    graph: OperatorBranchGraph,
    *,
    input_channels: Mapping[str, int | Literal["scalar"]],
    coord_dims: Mapping[str, int],
    anchor_counts: int | Mapping[str, int],
    default_output_branch: str | None,
    width: int,
    depth: int,
    decoder_depth: int,
    num_heads: int,
    head_dim: int | None,
    feed_forward_multiplier: float,
    query_chunk_size: int | None,
    query_workspace_bytes: int,
    use_rotary: bool,
    condition_dim: int | None,
    global_condition_key: str | None,
    pre_processor_depths: Mapping[str, int] | Sequence[tuple[str, int]],
    dtype: DTypeLike | None,
) -> _ABUPTConfig:
    param_dtype = None if dtype is None else real_precision_dtype_name(dtype)
    resolved_width = positive_integer(width, "width")
    resolved_depth = positive_integer(depth, "depth")
    resolved_decoder_depth = positive_integer(decoder_depth, "decoder_depth")
    resolved_heads = positive_integer(num_heads, "num_heads")
    resolved_head_dim = (
        resolved_width // resolved_heads
        if head_dim is None
        else positive_integer(head_dim, "head_dim")
    )
    if head_dim is None and resolved_width % resolved_heads != 0:
        raise ValueError("ABUPT width must be divisible by num_heads.")
    resolved_ffn_mult = finite_real_scalar(
        feed_forward_multiplier, "feed_forward_multiplier"
    )
    if round(resolved_ffn_mult * resolved_width) <= 0:
        raise ValueError("feed_forward_multiplier must produce a positive width.")
    resolved_chunk = (
        None
        if query_chunk_size is None
        else positive_integer(query_chunk_size, "query_chunk_size")
    )
    resolved_workspace = positive_integer(query_workspace_bytes, "query_workspace_bytes")
    resolved_condition_dim = (
        None
        if condition_dim is None
        else positive_integer(condition_dim, "condition_dim")
    )
    resolved_global_key = (
        None
        if global_condition_key is None
        else canonical_identifier(global_condition_key, "global_condition_key")
    )
    if resolved_global_key is not None and resolved_condition_dim is None:
        raise ValueError("global_condition_key requires condition_dim.")
    maps = _validate_abupt_branch_maps(
        graph,
        input_channels=input_channels,
        coord_dims=coord_dims,
        anchor_counts=anchor_counts,
        pre_processor_depths=pre_processor_depths,
        default_output_branch=default_output_branch,
        depth=resolved_depth,
    )
    rotary_enabled = bool(use_rotary)
    group_rotaries, interaction_rotaries, branch_rotaries = _resolve_abupt_rotaries(
        graph,
        maps,
        use_rotary=rotary_enabled,
        head_dim=resolved_head_dim,
        param_dtype=param_dtype,
    )
    return _ABUPTConfig(
        param_dtype=param_dtype,
        maps=maps,
        width=resolved_width,
        depth=resolved_depth,
        decoder_depth=resolved_decoder_depth,
        num_heads=resolved_heads,
        head_dim=resolved_head_dim,
        feed_forward_multiplier=resolved_ffn_mult,
        query_chunk_size=resolved_chunk,
        query_workspace_bytes=resolved_workspace,
        condition_dim=resolved_condition_dim,
        global_condition_key=resolved_global_key,
        use_rotary=rotary_enabled,
        group_rotaries=group_rotaries,
        interaction_rotaries=interaction_rotaries,
        branch_rotaries=branch_rotaries,
    )


def _build_abupt_modules(
    graph: OperatorBranchGraph,
    config: _ABUPTConfig,
    *,
    attention_kernel: AttentionKernel,
    attention_execution: AttentionExecution,
    attention_block_size: int | None,
    accumulation_dtype: str,
    key: PRNGKey,
) -> _ABUPTModules:
    maps = config.maps
    active_pre_count = sum(1 for d in maps.pre_depths.values() if d > 0)
    key_count = (
        len(maps.conditioning_names)
        + 1
        + active_pre_count
        + config.depth * len(maps.processor_groups)
        + len(maps.interaction_groups)
        + len(maps.prediction_names)
    )
    keys = iter(jr.split(key, key_count))
    source_lifts = tuple(
        Linear(
            in_size=maps.input_channels[name] + maps.coord_dims[name],
            out_size=config.width,
            activation=jnn.gelu,
            dtype=config.param_dtype,
            key=next(keys),
        )
        for name in maps.conditioning_names
    )
    role_embeddings = _scaled_normal(
        next(keys), (len(maps.conditioning_names), config.width), config.param_dtype
    )
    pre_processors = tuple(
        LatentTokenProcessor(
            config.width,
            maps.pre_depths[name],
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            feed_forward_multiplier=config.feed_forward_multiplier,
            kernel=attention_kernel,
            execution=attention_execution,
            block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            condition_dim=config.condition_dim,
            rotary=config.branch_rotaries[name],
            dtype=config.param_dtype,
            key=next(keys),
        )
        if maps.pre_depths[name] > 0
        else None
        for name in maps.conditioning_names
    )
    self_processors = tuple(
        tuple(
            LatentTokenBlock(
                config.width,
                num_heads=config.num_heads,
                head_dim=config.head_dim,
                feed_forward_multiplier=config.feed_forward_multiplier,
                kernel=attention_kernel,
                execution=attention_execution,
                block_size=attention_block_size,
                accumulation_dtype=accumulation_dtype,
                condition_dim=config.condition_dim,
                rotary=config.group_rotaries[group_name],
                dtype=config.param_dtype,
                key=next(keys),
            )
            for group_name in maps.processor_groups
        )
        for _ in range(config.depth)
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
        for _ in maps.interaction_groups
    )
    decoders = _build_abupt_decoders(
        graph,
        config,
        attention_kernel=attention_kernel,
        attention_execution=attention_execution,
        attention_block_size=attention_block_size,
        accumulation_dtype=accumulation_dtype,
        keys=keys,
    )
    return _ABUPTModules(
        source_lifts=source_lifts,
        role_embeddings=role_embeddings,
        pre_processors=pre_processors,
        self_processors=self_processors,
        interaction_attention=interaction_attention,
        decoders=decoders,
    )


@final
class ABUPT(AbstractEncodedOperatorModel):
    """Anchored-branched UPT with typed physical branches, shared processor groups, and chunked decoders.

    Branches sharing an `OperatorBranchSpec.processor_group` share one
    `LatentTokenBlock` per stage. Coordinate-only branches declare
    ``input_channels[name] == 0``. Multi-layer `AnchoredFieldDecoder` modules
    support hoisted KV caches, optional `RotaryPositionEmbedding`, optional
    `AdaLNZero` conditioning, and bounded-memory query chunking.

    `dtype` selects the real floating dtype of every learned parameter; `None`
    keeps JAX's default floating dtype.
    """

    operator_architecture = "ABUPT"
    _operator_prediction_builder: ClassVar = staticmethod(_predict_abupt)
    _operator_contract_builder: ClassVar = staticmethod(_abupt_contract)

    graph: OperatorBranchGraph
    input_channels: frozendict[str, int] = eqx.field(static=True)
    coord_dims: frozendict[str, int] = eqx.field(static=True)
    anchor_counts: frozendict[str, int] = eqx.field(static=True)
    source_lifts: tuple[Linear, ...]
    role_embeddings: Array
    pre_processors: tuple[LatentTokenProcessor | None, ...]
    processor_groups: tuple[str, ...] = eqx.field(static=True)
    self_processors: tuple[tuple[LatentTokenBlock, ...], ...]
    interaction_groups: tuple[str, ...] = eqx.field(static=True)
    interaction_attention: tuple[MeasureAwareAttention, ...]
    interaction_rotaries: tuple[RotaryPositionEmbedding | None, ...]
    decoders: tuple[AnchoredFieldDecoder, ...]
    conditioning_names: tuple[str, ...] = eqx.field(static=True)
    prediction_names: tuple[str, ...] = eqx.field(static=True)
    default_output_branch: str = eqx.field(static=True)
    global_condition_key: str | None = eqx.field(static=True)
    condition_dim: int | None = eqx.field(static=True)
    use_rotary: bool = eqx.field(static=True)
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    in_size: tuple[int, ...] = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)

    # Flat keyword-only constructor surface keeps public ABUPT options explicit.
    def __init__(
        self,
        graph: OperatorBranchGraph,
        /,
        *,
        input_channels: Mapping[str, int | Literal["scalar"]],
        coord_dims: Mapping[str, int],
        anchor_counts: int | Mapping[str, int] = 64,
        default_output_branch: str | None = None,
        width: int = 128,
        depth: int = 4,
        decoder_depth: int = 1,
        num_heads: int = 8,
        head_dim: int | None = None,
        feed_forward_multiplier: float = 4.0,
        attention_kernel: AttentionKernel = "softmax",
        attention_execution: AttentionExecution = "auto",
        attention_block_size: int | None = None,
        accumulation_dtype: str = "input",
        query_chunk_size: int | None = None,
        query_workspace_bytes: int = 4 * 1024 * 1024,
        use_rotary: bool = False,
        condition_dim: int | None = None,
        global_condition_key: str | None = None,
        pre_processor_depths: Mapping[str, int] | Sequence[tuple[str, int]] = (),
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        config = _validate_abupt_config(
            graph,
            input_channels=input_channels,
            coord_dims=coord_dims,
            anchor_counts=anchor_counts,
            default_output_branch=default_output_branch,
            width=width,
            depth=depth,
            decoder_depth=decoder_depth,
            num_heads=num_heads,
            head_dim=head_dim,
            feed_forward_multiplier=feed_forward_multiplier,
            query_chunk_size=query_chunk_size,
            query_workspace_bytes=query_workspace_bytes,
            use_rotary=use_rotary,
            condition_dim=condition_dim,
            global_condition_key=global_condition_key,
            pre_processor_depths=pre_processor_depths,
            dtype=dtype,
        )
        modules = _build_abupt_modules(
            graph,
            config,
            attention_kernel=attention_kernel,
            attention_execution=attention_execution,
            attention_block_size=attention_block_size,
            accumulation_dtype=accumulation_dtype,
            key=key,
        )
        maps = config.maps
        self.graph = graph
        self.input_channels = maps.input_channels
        self.coord_dims = maps.coord_dims
        self.anchor_counts = maps.anchor_counts
        self.source_lifts = modules.source_lifts
        self.role_embeddings = modules.role_embeddings
        self.pre_processors = modules.pre_processors
        self.processor_groups = maps.processor_groups
        self.self_processors = modules.self_processors
        self.interaction_groups = maps.interaction_groups
        self.interaction_attention = modules.interaction_attention
        self.interaction_rotaries = config.interaction_rotaries
        self.decoders = modules.decoders
        self.conditioning_names = maps.conditioning_names
        self.prediction_names = maps.prediction_names
        self.default_output_branch = maps.default_output_branch
        self.global_condition_key = config.global_condition_key
        self.condition_dim = config.condition_dim
        self.use_rotary = config.use_rotary
        self.width = config.width
        self.depth = config.depth
        self.in_size = tuple(
            maps.input_channels[name] for name in maps.conditioning_names
        )
        self.out_size = maps.out_size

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

    def _initial_branch_state(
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
                f"ABUPT branch {name!r} requires FunctionSamples; got {type(source).__name__}."
            )
        coordinates, weights, mask = _flatten_geometry(source, batch.case_shape)
        if coordinates.shape[-1] != self.coord_dims[name]:
            raise ValueError(
                f"ABUPT branch {name!r} expected coordinate dimension "
                f"{self.coord_dims[name]}; got {coordinates.shape[-1]}."
            )
        values: Array | None = None
        if self.input_channels[name] == 0:
            if source.values is not None:
                raise ValueError(
                    f"ABUPT coordinate-only branch {name!r} declared 0 input channels "
                    "and cannot consume source values."
                )
        else:
            values = _flatten_function_values(
                source, batch.case_shape, self.input_channels[name]
            )
        count = coordinates.shape[-2]
        anchors = self.anchor_counts[name]
        if anchors > count:
            raise ValueError(
                f"ABUPT branch {name!r} cannot choose {anchors} anchors from {count} points."
            )
        # Static anchor indices are host data; no floating index grid is traced.
        selected = np.rint(np.linspace(0, count - 1, anchors)).astype(np.int32)
        anchor_coordinates = jnp.take(coordinates, selected, axis=-2)
        anchor_weights = jnp.take(weights, selected, axis=-1)
        anchor_mask = jnp.take(mask, selected, axis=-1)
        safe_anchor_coords = _masked(anchor_coordinates, anchor_mask)
        if values is None:
            lift_input = safe_anchor_coords
        else:
            anchor_vals = _masked(jnp.take(values, selected, axis=-2), anchor_mask)
            lift_input = jnp.concatenate((anchor_vals, safe_anchor_coords), axis=-1)
        anchor_values = self.source_lifts[index](lift_input)
        anchor_values = anchor_values + jnp.broadcast_to(
            self.role_embeddings[index], anchor_values.shape
        )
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
        branches: dict[str, EncodedOperatorState] = {}
        for index, name in enumerate(self.conditioning_names):
            branch_state = self._initial_branch_state(batch, name, index)
            pre = self.pre_processors[index]
            if pre is not None:
                _, pre_layers = pre(
                    branch_state.values,
                    branch_state.weights,
                    branch_state.mask,
                    coordinates=branch_state.coordinates if self.use_rotary else None,
                    condition=resolved_condition,
                    return_layers=True,
                )
                branch_state = branch_state.replace_layers(
                    branch_state.layer_values + pre_layers
                )
            branches[name] = branch_state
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
        for stage, blocks in enumerate(self.self_processors):
            block_by_group = dict(zip(self.processor_groups, blocks, strict=True))
            replacements: dict[str, EncodedOperatorState] = {}
            for name in self.conditioning_names:
                branch = state.branch(name)
                block = block_by_group[self.graph.branch(name).processor_group]
                updated = block(
                    branch.values,
                    branch.weights,
                    branch.mask,
                    coordinates=branch.coordinates if self.use_rotary else None,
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
                f"Unknown ABUPT prediction branch {branch_name!r}; "
                f"expected {self.prediction_names}."
            )
        index = self.prediction_names.index(branch_name)
        branch = state.branch(branch_name)
        return self.decoders[index].project_context(
            branch.values,
            branch.coordinates,
            anchor_mask=branch.mask,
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
                f"Unknown ABUPT prediction branch {branch_name!r}; expected {self.prediction_names}."
            )
        index = self.prediction_names.index(branch_name)
        branch = state.branch(branch_name)
        coordinates = query.coordinates_array(case_shape=state.case_shape)
        if coordinates.shape[-1] != self.coord_dims[branch_name]:
            raise ValueError(
                f"ABUPT branch {branch_name!r} expected query coordinate dimension "
                f"{self.coord_dims[branch_name]}; got {coordinates.shape[-1]}."
            )
        query_mask = query.mask_array(case_shape=state.case_shape)
        resolved_condition = state.condition if condition is None else condition
        return self.decoders[index](
            branch.values,
            branch.weights,
            branch.mask,
            coordinates,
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
            raise ValueError("queries must cover every ABUPT prediction branch exactly.")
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
            raise TypeError("ABUPT requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)

    def _value_regularity(self) -> DerivativeRegularity | None:
        state = sum_regularity(lift._value_regularity() for lift in self.source_lifts)
        pre_regs = [
            pre._value_regularity() for pre in self.pre_processors if pre is not None
        ]
        if pre_regs:
            state = compose_regularity(state, sum_regularity(pre_regs))
        interaction_terms: list[DerivativeRegularity | None] = [AFFINE]
        for attention, rotary in zip(
            self.interaction_attention, self.interaction_rotaries, strict=True
        ):
            attn_reg = _measure_attention_regularity(attention)
            if rotary is not None:
                attn_reg = compose_regularity(rotary._value_regularity(), attn_reg)
            interaction_terms.append(attn_reg)
        interaction = sum_regularity(interaction_terms)
        for stage, blocks in enumerate(self.self_processors):
            state = compose_regularity(
                state,
                sum_regularity(block._value_regularity() for block in blocks),
                interaction if self.graph.interactions_at(stage) else AFFINE,
            )
        return sum_regularity(
            decoder._value_regularity(state) for decoder in self.decoders
        )


register_artifact_value(
    "phydrax.operator.layer:LatentTokenProcessor", LatentTokenProcessor
)


__all__ = [
    "ABUPT",
    "LatentTokenBlock",
    "LatentTokenProcessor",
    "UPT",
]
