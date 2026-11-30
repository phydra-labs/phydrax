#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for RoPE, AdaLNZero, PerceiverPool, and AnchoredFieldDecoder."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax.ein as ein
from phydrax._trainable import partition_parameters
from phydrax.nn._contracts import SMOOTH
from phydrax.nn.layers import (
    attend_with_rotary,
    MeasureAwareAttention,
    RotaryPositionEmbedding,
)
from phydrax.nn.operator.architectures import LatentTokenBlock
from phydrax.nn.operator.layers import (
    AdaLNZero,
    AnchoredFieldDecoder,
    PerceiverPool,
)
from tests._support.assertions import assert_no_float64_values


def test_rotary_1d_and_nd_norm_preservation_and_unrotated_remainder() -> None:
    rope_1d = RotaryPositionEmbedding(coord_dim=1, head_dim=6, dtype=jnp.float64)
    rope_3d = RotaryPositionEmbedding(coord_dim=3, head_dim=10, dtype=jnp.float64)
    assert rope_1d.pairs_per_axis == 3
    assert rope_1d.rotated_dim == 6
    assert rope_3d.pairs_per_axis == 1
    assert rope_3d.rotated_dim == 6
    assert rope_3d._value_regularity() == SMOOTH

    params, state, fixed = partition_parameters(rope_3d)
    assert not jax.tree.leaves(eqx.filter(params, eqx.is_array))
    assert not jax.tree.leaves(eqx.filter(state, eqx.is_array))
    assert len(jax.tree.leaves(eqx.filter(fixed, eqx.is_array))) == 1

    # 1D discrete indices (rank-1) and continuous 3D coordinates (rank-3).
    values_1d = jr.normal(jr.key(0), (2, 5, 3, 6), dtype=jnp.float64)
    idx_1d = jnp.arange(5, dtype=jnp.float64)
    rot_1d = rope_1d.apply(values_1d, idx_1d)
    assert jnp.allclose(
        jnp.linalg.norm(rot_1d, axis=-1),
        jnp.linalg.norm(values_1d, axis=-1),
        atol=1e-12,
    )

    values_3d = jr.normal(jr.key(1), (2, 4, 2, 10), dtype=jnp.float64)
    coords_3d = jr.normal(jr.key(2), (2, 4, 3), dtype=jnp.float64)
    rot_3d = rope_3d.apply(values_3d, coords_3d)
    assert jnp.allclose(
        jnp.linalg.norm(rot_3d, axis=-1),
        jnp.linalg.norm(values_3d, axis=-1),
        atol=1e-12,
    )
    # Trailing 10 - 6 = 4 channels remain bit-exact unrotated.
    assert jnp.array_equal(rot_3d[..., 6:], values_3d[..., 6:])

    with pytest.raises(ValueError, match="at least 2 \\* coord_dim"):
        RotaryPositionEmbedding(coord_dim=3, head_dim=4)


def test_rotary_exact_relative_translation_invariance_and_mask_safety() -> None:
    rope = RotaryPositionEmbedding(coord_dim=3, head_dim=8, dtype=jnp.float64)
    q = jr.normal(jr.key(10), (2, 4, 2, 8), dtype=jnp.float64)
    k = jr.normal(jr.key(11), (2, 5, 2, 8), dtype=jnp.float64)
    q_coords = jr.normal(jr.key(12), (2, 4, 3), dtype=jnp.float64)
    k_coords = jr.normal(jr.key(13), (2, 5, 3), dtype=jnp.float64)
    shift = jnp.asarray([1.7, -2.3, 0.9], dtype=jnp.float64)

    q_rot = rope.apply(q, q_coords)
    k_rot = rope.apply(k, k_coords)
    q_shifted = rope.apply(q, q_coords + shift)
    k_shifted = rope.apply(k, k_coords + shift)
    logits = ein.contract("bthd,bshd->bhts", q_rot, k_rot)
    shifted_logits = ein.contract("bthd,bshd->bhts", q_shifted, k_shifted)
    assert jnp.allclose(logits, shifted_logits, atol=1e-12, rtol=1e-12)

    # Masked coordinates containing NaN/inf stay finite with zero masked output & grad.
    attn = MeasureAwareAttention(
        source_channels=8,
        query_channels=8,
        out_channels=8,
        num_heads=1,
        head_dim=8,
        dtype=jnp.float64,
        key=jr.key(14),
    )
    src = jr.normal(jr.key(15), (1, 4, 8), dtype=jnp.float64)
    qry = jr.normal(jr.key(16), (1, 3, 8), dtype=jnp.float64)
    weights = jnp.asarray([[0.25, 0.25, 0.5, 1.0]], dtype=jnp.float64)
    src_mask = jnp.asarray([[True, True, True, False]])
    qry_mask = jnp.asarray([[True, True, False]])
    src_coords = jr.normal(jr.key(17), (1, 4, 3), dtype=jnp.float64)
    qry_coords = jr.normal(jr.key(18), (1, 3, 3), dtype=jnp.float64)
    corrupted_src_coords = src_coords.at[0, 3].set(jnp.nan)
    corrupted_qry_coords = qry_coords.at[0, 2].set(jnp.inf)

    clean = attend_with_rotary(
        attn,
        src,
        qry,
        weights,
        source_coordinates=src_coords,
        query_coordinates=qry_coords,
        rotary=rope,
        source_mask=src_mask,
        query_mask=qry_mask,
    )
    corrupted = attend_with_rotary(
        attn,
        src,
        qry,
        weights,
        source_coordinates=corrupted_src_coords,
        query_coordinates=corrupted_qry_coords,
        rotary=rope,
        source_mask=src_mask,
        query_mask=qry_mask,
    )
    assert bool(jnp.all(jnp.isfinite(corrupted)))
    assert jnp.array_equal(corrupted[0, 2], jnp.zeros((8,), dtype=jnp.float64))
    assert jnp.allclose(corrupted, clean, atol=1e-12)


@pytest.mark.strict_jax
def test_attend_with_rotary_kv_cache_parity_and_float32_higher_order_ad() -> None:
    rope = RotaryPositionEmbedding(coord_dim=2, head_dim=4, dtype=jnp.float32)
    attn = MeasureAwareAttention(
        source_channels=4,
        query_channels=4,
        out_channels=4,
        num_heads=1,
        head_dim=4,
        dtype=jnp.float32,
        key=jr.key(20),
    )
    src = jr.normal(jr.key(21), (2, 5, 4), dtype=jnp.float32)
    qry = jr.normal(jr.key(22), (2, 3, 4), dtype=jnp.float32)
    src_coords = jr.normal(jr.key(23), (2, 5, 2), dtype=jnp.float32)
    qry_coords = jr.normal(jr.key(24), (2, 3, 2), dtype=jnp.float32)
    weights = jnp.full((2, 5), 0.2, dtype=jnp.float32)
    src_mask = jnp.asarray(
        [[True, True, True, True, False], [True, True, True, False, False]]
    )
    qry_mask = jnp.asarray([[True, True, False], [True, True, True]])

    direct = attend_with_rotary(
        attn,
        src,
        qry,
        weights,
        source_coordinates=src_coords,
        query_coordinates=qry_coords,
        rotary=rope,
        source_mask=src_mask,
        query_mask=qry_mask,
    )
    k_proj, v_proj = attn.project_source(src)
    k_rot = rope.apply(k_proj, src_coords)
    cached = attend_with_rotary(
        attn,
        src,
        qry,
        weights,
        query_coordinates=qry_coords,
        rotary=rope,
        source_mask=src_mask,
        query_mask=qry_mask,
        projected_key=k_rot,
        projected_value=v_proj,
    )
    assert direct.dtype == jnp.float32
    assert jnp.allclose(direct, cached, atol=1e-7, rtol=1e-7)

    # Zero float64 in traced forward + 2nd-order coordinate Hessian.
    def eval_shifted(shift: jax.Array) -> jax.Array:
        return jnp.sum(
            attend_with_rotary(
                attn,
                src,
                qry,
                weights,
                source_coordinates=src_coords,
                query_coordinates=qry_coords + shift[None, None, :],
                rotary=rope,
                source_mask=src_mask,
                query_mask=qry_mask,
            )
        )

    shift_32 = jnp.asarray([0.1, -0.2], dtype=jnp.float32)
    hess_jaxpr, _, _ = eqx.filter_make_jaxpr(jax.hessian(eval_shifted))(shift_32)
    assert_no_float64_values(hess_jaxpr)
    hess_32 = jax.hessian(eval_shifted)(shift_32)

    attn_64 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
        attn,
    )
    rope_64 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
        rope,
    )

    def eval_shifted_64(shift: jax.Array) -> jax.Array:
        return jnp.sum(
            attend_with_rotary(
                attn_64,
                src.astype(jnp.float64),
                qry.astype(jnp.float64),
                weights.astype(jnp.float64),
                source_coordinates=src_coords.astype(jnp.float64),
                query_coordinates=qry_coords.astype(jnp.float64) + shift[None, None, :],
                rotary=rope_64,
                source_mask=src_mask,
                query_mask=qry_mask,
            )
        )

    hess_64 = jax.hessian(eval_shifted_64)(shift_32.astype(jnp.float64))
    assert hess_32.dtype == jnp.float32
    assert bool(jnp.any(hess_32 != 0.0))
    rel_err = float(
        jnp.linalg.norm(hess_32.astype(jnp.float64) - hess_64) / jnp.linalg.norm(hess_64)
    )
    assert rel_err <= 1e-4


@pytest.mark.strict_jax
def test_adaln_zero_initializes_identity_and_receives_nonzero_gate_gradients() -> None:
    mod = AdaLNZero(condition_dim=3, width=4, dtype=jnp.float32, key=jr.key(30))
    assert mod._value_regularity() == SMOOTH
    cond = jnp.asarray([[0.5, -1.2, 0.3], [-0.4, 0.8, 1.1]], dtype=jnp.float32)
    parts = mod(cond)
    assert len(parts) == 6
    for part in parts:
        assert part.dtype == jnp.float32
        assert jnp.array_equal(part, jnp.zeros((2, 4), dtype=jnp.float32))

    # A conditioned LatentTokenBlock initializes as an exact identity on active tokens.
    block = LatentTokenBlock(
        4,
        num_heads=2,
        feed_forward_multiplier=2.0,
        condition_dim=3,
        dtype=jnp.float32,
        key=jr.key(31),
    )
    tokens = jr.normal(jr.key(32), (2, 4, 4), dtype=jnp.float32)
    weights = jnp.full((2, 4), 0.25, dtype=jnp.float32)
    mask = jnp.asarray([[True, True, True, False], [True, True, False, False]])
    out = block(tokens, weights, mask, condition=cond)
    expected = tokens * mask[..., None].astype(jnp.float32)
    assert out.dtype == jnp.float32
    assert jnp.allclose(out, expected, atol=1e-7)

    # Step-1 gradients on AdaLNZero gate weights/biases are finite and non-zero.
    def loss_fn(candidate: LatentTokenBlock) -> jax.Array:
        pred = candidate(tokens, weights, mask, condition=cond)
        return jnp.sum((pred - 1.0) ** 2)

    grad_jaxpr, _, _ = eqx.filter_make_jaxpr(eqx.filter_grad(loss_fn))(block)
    assert_no_float64_values(grad_jaxpr)
    grad = eqx.filter_grad(loss_fn)(block)
    assert grad.modulation is not None
    weight_grad = jnp.asarray(grad.modulation.projection.weight)
    bias_grad = jnp.asarray(grad.modulation.projection.bias)
    assert bool(jnp.all(jnp.isfinite(weight_grad)))
    assert bool(jnp.all(jnp.isfinite(bias_grad)))
    assert bool(jnp.any(weight_grad != 0.0))
    assert bool(jnp.any(bias_grad != 0.0))


@pytest.mark.strict_jax
def test_perceiver_pool_masking_permutation_invariance_and_empty_support_ad() -> None:
    pool = PerceiverPool(
        in_channels=3,
        width=4,
        num_latents=2,
        depth=2,
        self_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        dtype=jnp.float32,
        key=jr.key(40),
    )
    assert pool._value_regularity() == SMOOTH
    values = jr.normal(jr.key(41), (2, 5, 3), dtype=jnp.float32)
    # Row 0: 3 active + 2 masked; Row 1: completely empty masked support.
    mask = jnp.asarray([[True, True, True, False, False], [False] * 5])
    weights = jnp.asarray([[0.2, 0.5, 0.3, 1.0, 1.0], [1.0] * 5], dtype=jnp.float32)

    out = pool(values, weights=weights, mask=mask)
    assert out.shape == (2, 2, 4)
    assert out.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out)))
    # Empty row evaluates to exact zeros.
    assert jnp.array_equal(out[1], jnp.zeros((2, 4), dtype=jnp.float32))

    # Changing masked slots leaves output identical.
    corrupted = values.at[0, 3:].set(1.0e5).at[1].set(-1.0e5)
    assert jnp.allclose(pool(corrupted, weights=weights, mask=mask), out, atol=1e-7)

    # Permuting source sequence leaves pooled latents invariant.
    perm = jnp.asarray([2, 4, 0, 3, 1])
    permuted = pool(values[:, perm, :], weights=weights[:, perm], mask=mask[:, perm])
    assert jnp.allclose(permuted, out, atol=1e-6, rtol=1e-6)

    # First- and second-order AD through empty row remain finite exact zeros with zero float64.
    def empty_row_scalar(scale: jax.Array) -> jax.Array:
        return jnp.sum(pool(values * scale, weights=weights, mask=mask)[1])

    scale_32 = jnp.asarray(1.0, dtype=jnp.float32)
    d2_jaxpr, _, _ = eqx.filter_make_jaxpr(jax.grad(jax.grad(empty_row_scalar)))(scale_32)
    assert_no_float64_values(d2_jaxpr)
    d1 = jax.grad(empty_row_scalar)(scale_32)
    d2 = jax.grad(jax.grad(empty_row_scalar))(scale_32)
    assert d1.dtype == jnp.float32 and d1 == 0.0
    assert d2.dtype == jnp.float32 and d2 == 0.0

    param_grad = eqx.filter_grad(
        lambda module: jnp.sum(module(values, weights=weights, mask=mask)[1])
    )(pool)
    for leaf in jax.tree.leaves(eqx.filter(param_grad, eqx.is_inexact_array)):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))
        assert not bool(jnp.any(leaf))


@pytest.mark.strict_jax
def test_anchored_field_decoder_multilayer_kv_cache_and_chunking_parity() -> None:
    rope = RotaryPositionEmbedding(coord_dim=2, head_dim=4, dtype=jnp.float32)
    base = AnchoredFieldDecoder(
        coord_dim=2,
        width=8,
        out_size=2,
        depth=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        rotary=rope,
        condition_dim=3,
        query_chunk_size=None,
        dtype=jnp.float32,
        key=jr.key(50),
    )
    chunked = AnchoredFieldDecoder(
        coord_dim=2,
        width=8,
        out_size=2,
        depth=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        rotary=rope,
        condition_dim=3,
        query_chunk_size=3,
        dtype=jnp.float32,
        key=jr.key(50),
    )
    assert base._value_regularity(SMOOTH) == SMOOTH

    anchors = jr.normal(jr.key(51), (2, 5, 8), dtype=jnp.float32)
    anchor_coords = jr.normal(jr.key(52), (2, 5, 2), dtype=jnp.float32)
    anchor_weights = jnp.full((2, 5), 0.2, dtype=jnp.float32)
    anchor_mask = jnp.asarray(
        [[True, True, True, True, False], [True, True, True, False, False]]
    )
    # Non-divisible query count 10 with chunk_size 3 -> 4 chunks (3, 3, 3, 1 tail).
    # Keep the last element active in every case so tail-clamping bugs are exposed.
    query_coords = jr.normal(jr.key(53), (2, 10, 2), dtype=jnp.float32)
    query_mask = (
        jnp.ones((2, 10), dtype=jnp.bool_).at[0, 5].set(False).at[1, 7:9].set(False)
    )
    cond = jr.normal(jr.key(54), (2, 3), dtype=jnp.float32)

    direct = base(
        anchors,
        anchor_weights,
        anchor_mask,
        query_coords,
        query_mask,
        anchor_coordinates=anchor_coords,
        condition=cond,
    )
    keys, vals = base.project_context(anchors, anchor_coords, anchor_mask=anchor_mask)
    cached = base(
        anchors,
        anchor_weights,
        anchor_mask,
        query_coords,
        query_mask,
        anchor_coordinates=anchor_coords,
        condition=cond,
        projected_keys=keys,
        projected_values=vals,
    )
    tiled = chunked(
        anchors,
        anchor_weights,
        anchor_mask,
        query_coords,
        query_mask,
        anchor_coordinates=anchor_coords,
        condition=cond,
    )
    assert direct.shape == (2, 10, 2)
    assert direct.dtype == jnp.float32
    assert jnp.allclose(cached, direct, atol=1e-6, rtol=1e-6)
    assert jnp.allclose(tiled, direct, atol=1e-6, rtol=1e-6)
    assert jnp.array_equal(tiled[0, 5], jnp.zeros((2,), dtype=jnp.float32))
    assert jnp.array_equal(tiled[1, 7:9], jnp.zeros((2, 2), dtype=jnp.float32))
    assert bool(jnp.any(tiled[:, -1] != 0.0))

    # Tiled and unchunked paths match in parameter and coordinate gradients with zero float64.
    def loss_for(dec: AnchoredFieldDecoder, q_coords: jax.Array) -> jax.Array:
        out = dec(
            anchors,
            anchor_weights,
            anchor_mask,
            q_coords,
            query_mask,
            anchor_coordinates=anchor_coords,
            condition=cond,
        )
        return jnp.sum(out**2)

    tiled_jaxpr, _, _ = eqx.filter_make_jaxpr(eqx.filter_grad(loss_for))(
        chunked, query_coords
    )
    assert_no_float64_values(tiled_jaxpr)
    grad_direct = eqx.filter_grad(loss_for)(base, query_coords)
    grad_tiled = eqx.filter_grad(loss_for)(chunked, query_coords)
    for left, right in zip(
        jax.tree.leaves(eqx.filter(grad_direct, eqx.is_inexact_array)),
        jax.tree.leaves(eqx.filter(grad_tiled, eqx.is_inexact_array)),
        strict=True,
    ):
        assert left.dtype == right.dtype == jnp.float32
        assert jnp.allclose(left, right, atol=1e-4, rtol=1e-4)

    qgrad_direct = jax.grad(lambda qc: loss_for(base, qc))(query_coords)
    qgrad_tiled = jax.grad(lambda qc: loss_for(chunked, qc))(query_coords)
    assert jnp.allclose(qgrad_direct, qgrad_tiled, atol=1e-4, rtol=1e-4)

    with pytest.raises(ValueError, match="query_chunk_size"):
        AnchoredFieldDecoder(
            coord_dim=2, width=8, out_size="scalar", num_heads=2, query_chunk_size=0
        )
    with pytest.raises(ValueError, match="query_workspace_bytes"):
        AnchoredFieldDecoder(
            coord_dim=2, width=8, out_size="scalar", num_heads=2, query_workspace_bytes=0
        )


def test_rotary_active_nan_propagation_dtype_rejection_odd_head_and_1d_rank2() -> None:
    rope_odd = RotaryPositionEmbedding(coord_dim=2, head_dim=5, dtype=jnp.float64)
    assert rope_odd.pairs_per_axis == 1
    assert rope_odd.rotated_dim == 4
    vals = jr.normal(jr.key(60), (2, 4, 2, 5), dtype=jnp.float64)
    coords = jr.normal(jr.key(61), (2, 4, 2), dtype=jnp.float64)
    rotated = rope_odd.apply(vals, coords)
    assert jnp.allclose(
        jnp.linalg.norm(rotated, axis=-1), jnp.linalg.norm(vals, axis=-1), atol=1e-12
    )
    assert jnp.array_equal(rotated[..., 4:], vals[..., 4:])

    # 1D rank-2 coordinates of shape (batch, tokens).
    rope_1d = RotaryPositionEmbedding(coord_dim=1, head_dim=4, dtype=jnp.float64)
    vals_1d = jr.normal(jr.key(62), (2, 5, 2, 4), dtype=jnp.float64)
    coords_rank2 = jr.normal(jr.key(63), (2, 5), dtype=jnp.float64)
    rot_rank2 = rope_1d.apply(vals_1d, coords_rank2)
    rot_rank3 = rope_1d.apply(vals_1d, coords_rank2[..., None])
    assert jnp.allclose(rot_rank2, rot_rank3, atol=1e-12)

    # Active NaN/Inf must propagate rather than being silently masked out.
    active_nan_coords = coords.at[0, 1, 0].set(jnp.nan)
    assert bool(jnp.any(jnp.isnan(rope_odd.apply(vals, active_nan_coords))))
    mask = jnp.ones((2, 4), dtype=jnp.bool_).at[0, 3].set(False)
    assert bool(jnp.any(jnp.isnan(rope_odd.apply(vals, active_nan_coords, mask=mask))))

    # Masked NaN/Inf is sanitized with finite primal and finite gradient.
    masked_nan_coords = coords.at[0, 3].set(jnp.nan)
    out_masked = rope_odd.apply(vals, masked_nan_coords, mask=mask)
    assert bool(jnp.all(jnp.isfinite(out_masked)))
    grad_coords = jax.grad(lambda c: jnp.sum(rope_odd.apply(vals, c, mask=mask) ** 2))(
        masked_nan_coords
    )
    assert bool(jnp.all(jnp.isfinite(grad_coords)))
    assert jnp.array_equal(grad_coords[0, 3], jnp.zeros((2,), dtype=jnp.float64))

    # Complex and bool coordinates are rejected.
    with pytest.raises(TypeError, match="real floating or integer"):
        rope_odd.apply(vals, coords.astype(jnp.complex128))
    with pytest.raises(TypeError, match="real floating or integer"):
        rope_odd.apply(vals, jnp.ones((2, 4, 2), dtype=jnp.bool_))


def test_latent_token_block_validation_masked_nan_and_all_false_ad() -> None:
    with pytest.raises(ValueError, match="num_heads"):
        LatentTokenBlock(4, num_heads=0)
    with pytest.raises(TypeError, match="num_heads"):
        LatentTokenBlock(4, num_heads=True)
    with pytest.raises(ValueError, match="norm_eps"):
        LatentTokenBlock(4, num_heads=2, norm_eps=float("nan"))
    with pytest.raises(ValueError, match="feed_forward_multiplier"):
        LatentTokenBlock(4, num_heads=2, feed_forward_multiplier=float("inf"))

    rope = RotaryPositionEmbedding(coord_dim=2, head_dim=4, dtype=jnp.float64)
    block = LatentTokenBlock(
        8,
        num_heads=2,
        feed_forward_multiplier=2.0,
        condition_dim=3,
        rotary=rope,
        dtype=jnp.float64,
        key=jr.key(70),
    )
    tokens = jr.normal(jr.key(71), (2, 4, 8), dtype=jnp.float64)
    coords = jr.normal(jr.key(72), (2, 4, 2), dtype=jnp.float64)
    weights = jnp.full((2, 4), 0.25, dtype=jnp.float64)
    mask = jnp.asarray([[True, True, True, False], [True, True, False, False]])
    cond = jr.normal(jr.key(73), (2, 3), dtype=jnp.float64)

    clean = block(tokens, weights, mask, coordinates=coords, condition=cond)
    nan_tokens = tokens.at[0, 3].set(jnp.nan).at[1, 2:].set(jnp.nan)
    nan_coords = coords.at[0, 3].set(jnp.nan).at[1, 2:].set(jnp.inf)
    nan_weights = weights.at[0, 3].set(jnp.nan)
    corrupted = block(
        nan_tokens, nan_weights, mask, coordinates=nan_coords, condition=cond
    )
    assert bool(jnp.all(jnp.isfinite(corrupted)))
    assert jnp.allclose(corrupted, clean, atol=1e-12)

    grad_inputs = jax.grad(
        lambda t, c: jnp.sum(
            block(t, nan_weights, mask, coordinates=c, condition=cond) ** 2
        ),
        argnums=(0, 1),
    )(nan_tokens, nan_coords)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_inputs)

    empty_mask = jnp.zeros((2, 4), dtype=jnp.bool_)
    empty_out = block(tokens, weights, empty_mask, coordinates=coords, condition=cond)
    assert jnp.array_equal(empty_out, jnp.zeros_like(tokens))
    empty_grad = eqx.filter_grad(
        lambda m: jnp.sum(
            m(tokens, weights, empty_mask, coordinates=coords, condition=cond) ** 2
        )
    )(block)
    for leaf in jax.tree.leaves(eqx.filter(empty_grad, eqx.is_inexact_array)):
        assert bool(jnp.all(jnp.isfinite(leaf)))
        assert not bool(jnp.any(leaf))


def test_perceiver_pool_non_floating_rejection_and_masked_nan_ad() -> None:
    pool = PerceiverPool(
        in_channels=3,
        width=4,
        num_latents=2,
        depth=1,
        self_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        dtype=jnp.float64,
        key=jr.key(80),
    )
    with pytest.raises(TypeError, match="floating dtype"):
        pool(jnp.ones((2, 4, 3), dtype=jnp.int32))

    values = jr.normal(jr.key(81), (2, 4, 3), dtype=jnp.float64)
    mask = jnp.asarray([[True, True, True, False], [True, True, False, False]])
    weights = jnp.full((2, 4), 0.25, dtype=jnp.float64)
    clean = pool(values, weights=weights, mask=mask)
    nan_values = values.at[0, 3].set(jnp.nan).at[1, 2:].set(jnp.nan)
    nan_weights = weights.at[0, 3].set(jnp.nan)
    corrupted = pool(nan_values, weights=nan_weights, mask=mask)
    assert bool(jnp.all(jnp.isfinite(corrupted)))
    assert jnp.allclose(corrupted, clean, atol=1e-12)
    grad_v = jax.grad(lambda v: jnp.sum(pool(v, weights=nan_weights, mask=mask) ** 2))(
        nan_values
    )
    assert bool(jnp.all(jnp.isfinite(grad_v)))


def test_anchored_field_decoder_masked_nan_and_all_false_mask_ad() -> None:
    rope = RotaryPositionEmbedding(coord_dim=2, head_dim=4, dtype=jnp.float64)
    decoder = AnchoredFieldDecoder(
        coord_dim=2,
        width=8,
        out_size=2,
        depth=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        rotary=rope,
        dtype=jnp.float64,
        key=jr.key(90),
    )
    anchors = jr.normal(jr.key(91), (2, 5, 8), dtype=jnp.float64)
    anchor_coords = jr.normal(jr.key(92), (2, 5, 2), dtype=jnp.float64)
    anchor_weights = jnp.full((2, 5), 0.2, dtype=jnp.float64)
    anchor_mask = jnp.asarray(
        [[True, True, True, True, False], [True, True, False, False, False]]
    )
    query_coords = jr.normal(jr.key(93), (2, 6, 2), dtype=jnp.float64)
    query_mask = jnp.ones((2, 6), dtype=jnp.bool_).at[0, 2].set(False).at[1, 4].set(False)

    clean = decoder(
        anchors,
        anchor_weights,
        anchor_mask,
        query_coords,
        query_mask,
        anchor_coordinates=anchor_coords,
    )
    nan_anchors = anchors.at[0, 4].set(jnp.nan).at[1, 2:].set(jnp.nan)
    nan_a_coords = anchor_coords.at[0, 4].set(jnp.nan).at[1, 2:].set(jnp.inf)
    nan_a_weights = anchor_weights.at[0, 4].set(jnp.nan)
    nan_q_coords = query_coords.at[0, 2].set(jnp.nan).at[1, 4].set(jnp.inf)

    direct_corrupted = decoder(
        nan_anchors,
        nan_a_weights,
        anchor_mask,
        nan_q_coords,
        query_mask,
        anchor_coordinates=nan_a_coords,
    )
    keys, vals = decoder.project_context(
        nan_anchors, nan_a_coords, anchor_mask=anchor_mask
    )
    cached_corrupted = decoder(
        nan_anchors,
        nan_a_weights,
        anchor_mask,
        nan_q_coords,
        query_mask,
        anchor_coordinates=nan_a_coords,
        projected_keys=keys,
        projected_values=vals,
    )
    assert bool(jnp.all(jnp.isfinite(direct_corrupted)))
    assert bool(jnp.all(jnp.isfinite(cached_corrupted)))
    assert jnp.allclose(direct_corrupted, clean, atol=1e-12)
    assert jnp.allclose(cached_corrupted, clean, atol=1e-12)

    grad_direct = jax.grad(
        lambda a, ac, qc: jnp.sum(
            decoder(a, nan_a_weights, anchor_mask, qc, query_mask, anchor_coordinates=ac)
            ** 2
        ),
        argnums=(0, 1, 2),
    )(nan_anchors, nan_a_coords, nan_q_coords)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_direct)

    # All-False anchor_mask yields finite query-residual output with zero anchor grads;
    # all-False query_mask yields exact zero outputs and exact zero parameter grads.
    empty_a_mask = jnp.zeros_like(anchor_mask)
    empty_q_mask = jnp.zeros_like(query_mask)

    out_empty_anchors = decoder(
        anchors,
        anchor_weights,
        empty_a_mask,
        query_coords,
        query_mask,
        anchor_coordinates=anchor_coords,
    )
    assert bool(jnp.all(jnp.isfinite(out_empty_anchors)))
    assert jnp.array_equal(out_empty_anchors[0, 2], jnp.zeros((2,), dtype=jnp.float64))
    assert jnp.array_equal(out_empty_anchors[1, 4], jnp.zeros((2,), dtype=jnp.float64))
    grad_empty_anchor_inputs = jax.grad(
        lambda a, ac: jnp.sum(
            decoder(
                a,
                anchor_weights,
                empty_a_mask,
                query_coords,
                query_mask,
                anchor_coordinates=ac,
            )
            ** 2
        ),
        argnums=(0, 1),
    )(anchors, anchor_coords)
    for g in grad_empty_anchor_inputs:
        assert bool(jnp.all(jnp.isfinite(g)))
        assert not bool(jnp.any(g))
    grad_empty_anchor_params = eqx.filter_grad(
        lambda m: jnp.sum(
            m(
                anchors,
                anchor_weights,
                empty_a_mask,
                query_coords,
                query_mask,
                anchor_coordinates=anchor_coords,
            )
            ** 2
        )
    )(decoder)
    for leaf in jax.tree.leaves(
        eqx.filter(grad_empty_anchor_params, eqx.is_inexact_array)
    ):
        assert bool(jnp.all(jnp.isfinite(leaf)))

    out_empty_queries = decoder(
        anchors,
        anchor_weights,
        anchor_mask,
        query_coords,
        empty_q_mask,
        anchor_coordinates=anchor_coords,
    )
    assert jnp.array_equal(out_empty_queries, jnp.zeros_like(clean))
    grad_empty_query_params = eqx.filter_grad(
        lambda m: jnp.sum(
            m(
                anchors,
                anchor_weights,
                anchor_mask,
                query_coords,
                empty_q_mask,
                anchor_coordinates=anchor_coords,
            )
            ** 2
        )
    )(decoder)
    for leaf in jax.tree.leaves(
        eqx.filter(grad_empty_query_params, eqx.is_inexact_array)
    ):
        assert bool(jnp.all(jnp.isfinite(leaf)))
        assert not bool(jnp.any(leaf))
