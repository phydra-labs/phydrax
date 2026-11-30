"""The measure-aware attention family accepts an optional `DTypeLike` dtype."""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import assert_type

from phydrax.nn.layers import (
    attend_with_rotary,
    MeasureAwareAttention,
    RotaryPositionEmbedding,
)
from phydrax.nn.operator import (
    BranchedEncodedOperatorState,
    FunctionSamples,
    NURBSPatchSamples,
    OperatorBatch,
)
from phydrax.nn.operator.architectures import (
    CANTO,
    LatentTokenProcessor,
    NURBSPatchTokenizer,
    SpectralConvND,
    Transolver,
    UPT,
)
from phydrax.nn.operator.layers import (
    AdaLNZero,
    AnchoredFieldDecoder,
    OperatorAttention,
    PerceiverPool,
)


key = jax.random.key(0)

attention = MeasureAwareAttention(
    source_channels=2,
    query_channels=2,
    out_channels=2,
    num_heads=1,
    head_dim=2,
    dtype=jnp.float32,
    key=key,
)
assert_type(attention, MeasureAwareAttention)
assert_type(
    attention(
        jnp.ones((1, 3, 2), dtype=jnp.float32),
        jnp.ones((1, 2, 2), dtype=jnp.float32),
        jnp.ones((1, 3), dtype=jnp.float32),
    ),
    jax.Array,
)
assert_type(
    OperatorAttention(source_channels=2, dtype="float32", key=key), OperatorAttention
)
assert_type(
    LatentTokenProcessor(4, 1, num_heads=2, dtype=np.dtype("float32"), key=key),
    LatentTokenProcessor,
)
assert_type(
    SpectralConvND(in_channels=2, out_channels=2, n_modes=2, dtype=np.float32, key=key),
    SpectralConvND,
)
assert_type(UPT(in_channels=1, out_channels=1, coord_dim=1, dtype=None), UPT)
assert_type(Transolver(coord_dim=1, dtype=jnp.float32), Transolver)

rotary = RotaryPositionEmbedding(coord_dim=3, head_dim=8, dtype=jnp.float32)
assert_type(rotary, RotaryPositionEmbedding)
assert_type(rotary.rotated_dim, int)
assert_type(
    rotary.apply(
        jnp.ones((1, 4, 2, 8), dtype=jnp.float32),
        jnp.ones((1, 4, 3), dtype=jnp.float32),
    ),
    jax.Array,
)
rotary_attention = MeasureAwareAttention(
    source_channels=16,
    query_channels=16,
    out_channels=16,
    num_heads=2,
    head_dim=8,
    dtype=jnp.float32,
    key=key,
)
assert_type(
    attend_with_rotary(
        rotary_attention,
        jnp.ones((1, 4, 16), dtype=jnp.float32),
        jnp.ones((1, 3, 16), dtype=jnp.float32),
        jnp.ones((1, 4), dtype=jnp.float32),
        source_coordinates=jnp.ones((1, 4, 3), dtype=jnp.float32),
        query_coordinates=jnp.ones((1, 3, 3), dtype=jnp.float32),
        rotary=rotary,
    ),
    jax.Array,
)

modulation = AdaLNZero(condition_dim=2, width=16, dtype=np.float32, key=key)
assert_type(modulation, AdaLNZero)
assert_type(
    modulation(jnp.ones((1, 2), dtype=jnp.float32)),
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
)

pool = PerceiverPool(
    in_channels=4,
    width=8,
    num_latents=2,
    num_heads=2,
    dtype=np.float32,
    key=key,
)
assert_type(pool, PerceiverPool)
assert_type(
    pool(
        jnp.ones((1, 5, 4), dtype=jnp.float32),
        weights=jnp.ones((1, 5), dtype=jnp.float32),
        mask=jnp.ones((1, 5), dtype=jnp.bool_),
    ),
    jax.Array,
)

decoder = AnchoredFieldDecoder(
    coord_dim=3,
    width=16,
    out_size="scalar",
    depth=2,
    num_heads=2,
    rotary=rotary,
    condition_dim=2,
    query_chunk_size=4,
    dtype="float32",
    key=key,
)
assert_type(decoder, AnchoredFieldDecoder)
decoder_keys, decoder_values = decoder.project_context(
    jnp.ones((1, 4, 16), dtype=jnp.float32),
    jnp.ones((1, 4, 3), dtype=jnp.float32),
)
assert_type(decoder_keys, tuple[jax.Array, ...])
assert_type(decoder_values, tuple[jax.Array, ...])
assert_type(
    decoder(
        jnp.ones((1, 4, 16), dtype=jnp.float32),
        jnp.ones((1, 4), dtype=jnp.float32),
        jnp.ones((1, 4), dtype=jnp.bool_),
        jnp.ones((1, 5, 3), dtype=jnp.float32),
        jnp.ones((1, 5), dtype=jnp.bool_),
        anchor_coordinates=jnp.ones((1, 4, 3), dtype=jnp.float32),
        condition=jnp.ones((1, 2), dtype=jnp.float32),
        projected_keys=decoder_keys,
        projected_values=decoder_values,
    ),
    jax.Array,
)

patches = NURBSPatchSamples(
    control_points=jnp.zeros((2, 4, 3), dtype=jnp.float32),
    control_weights=jnp.ones((2, 4), dtype=jnp.float32),
    control_param_coords=jnp.zeros((2, 4, 2), dtype=jnp.float32),
    control_mask=jnp.ones((2, 4), dtype=jnp.bool_),
    knot_vectors=(
        jnp.zeros((2, 4), dtype=jnp.float32),
        jnp.zeros((2, 4), dtype=jnp.float32),
    ),
    knot_masks=(
        jnp.ones((2, 4), dtype=jnp.bool_),
        jnp.ones((2, 4), dtype=jnp.bool_),
    ),
    degrees=jnp.ones((2, 2), dtype=jnp.int32),
    patch_mask=jnp.ones((2,), dtype=jnp.bool_),
    patch_measure=jnp.ones((2,), dtype=jnp.float32),
    dtype=jnp.float32,
)
assert_type(patches, NURBSPatchSamples)
assert_type(
    patches.geometry_dtype,
    Literal[
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
assert_type(patches.centroids(), jax.Array)
assert_type(patches.weights(), jax.Array)
assert_type(patches.mask_array(), jax.Array)

tokenizer = NURBSPatchTokenizer(
    coord_dim=3,
    param_dim=2,
    width=12,
    num_heads=2,
    dtype=np.dtype("float32"),
    key=key,
)
assert_type(tokenizer, NURBSPatchTokenizer)
assert_type(tokenizer(patches), jax.Array)

canto = CANTO(
    coord_dim=3,
    param_dim=2,
    surface_out_channels="scalar",
    width=12,
    geometry_depth=1,
    physics_depth=1,
    decoder_depth=1,
    num_heads=2,
    dtype=jnp.float32,
    key=key,
)
assert_type(canto, CANTO)
assert_type(
    CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        num_heads=2,
        dtype=None,
    ),
    CANTO,
)
canto_query = FunctionSamples(
    values=None,
    coordinates=jnp.zeros((4, 3), dtype=jnp.float32),
    dtype=jnp.float32,
)
canto_batch = OperatorBatch(
    inputs={"geometry": patches},
    queries={"query": canto_query},
)
assert_type(canto(canto_batch), jax.Array)
canto_state = canto.encode_inputs(canto_batch)
assert_type(canto_state, BranchedEncodedOperatorState)
assert_type(canto.decode_query(canto_state, canto_query), jax.Array)
assert_type(
    canto.project_decoder_context(canto_state, "surface"),
    tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]],
)

MeasureAwareAttention(
    source_channels=2,
    query_channels=2,
    out_channels=2,
    num_heads=1,
    head_dim=2,
    dtype=32,  # ty: ignore[invalid-argument-type]
)
UPT(
    in_channels=1,
    out_channels=1,
    coord_dim=1,
    dtype=1.5,  # ty: ignore[invalid-argument-type]
)
RotaryPositionEmbedding(
    coord_dim=3,
    head_dim=8,
    dtype=32,  # ty: ignore[invalid-argument-type]
)
PerceiverPool(
    in_channels=4,
    width=8,
    num_latents=2,
    num_heads=2,
    dtype=32,  # ty: ignore[invalid-argument-type]
)
AnchoredFieldDecoder(
    coord_dim=3,
    width=16,
    out_size="scalar",
    num_heads=2,
    dtype=1.5,  # ty: ignore[invalid-argument-type]
)
NURBSPatchSamples(
    control_points=jnp.zeros((2, 4, 3), dtype=jnp.float32),
    control_weights=jnp.ones((2, 4), dtype=jnp.float32),
    control_param_coords=jnp.zeros((2, 4, 2), dtype=jnp.float32),
    control_mask=jnp.ones((2, 4), dtype=jnp.bool_),
    knot_vectors=(jnp.zeros((2, 4)), jnp.zeros((2, 4))),
    knot_masks=(jnp.ones((2, 4), dtype=jnp.bool_), jnp.ones((2, 4), dtype=jnp.bool_)),
    degrees=jnp.ones((2, 2), dtype=jnp.int32),
    patch_mask=jnp.ones((2,), dtype=jnp.bool_),
    dtype=1.5,  # ty: ignore[invalid-argument-type]
)
CANTO(
    coord_dim=3,
    param_dim=2,
    surface_out_channels="scalar",
    width=12,
    num_heads=2,
    dtype=1.5,  # ty: ignore[invalid-argument-type]
)
