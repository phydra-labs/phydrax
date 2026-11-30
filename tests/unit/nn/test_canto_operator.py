#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for NURBSPatchSamples, NURBSPatchTokenizer, and CANTO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax.nn._contracts import SMOOTH
from phydrax.nn.operator import (
    CANTO,
    FunctionSamples,
    NURBSPatchSamples,
    NURBSPatchTokenizer,
    OperatorBatch,
    OperatorBranchGraph,
    OperatorBranchSpec,
    OperatorFieldBatch,
    OperatorFieldSpec,
    OperatorOutputSpec,
    OperatorQuerySpec,
    OperatorShardingPolicy,
    OperatorTargetBatch,
    OperatorTask,
    OperatorTrainingEvidence,
    pad_nurbs_patch_samples,
    slice_operator_batch,
    stack_operator_batches,
)
from phydrax.nn.operator.training import (
    fit_operator_normalization,
    load_trained_operator,
    OperatorDTypePolicy,
    save_operator_artifact,
    TrainedOperator,
)
from tests._support.assertions import assert_no_float64_values


def _make_nurbs_patches(
    *,
    case_shape: tuple[int, ...] = (),
    num_patches: int = 3,
    active_patches: int = 2,
    max_ctrl: int = 6,
    active_ctrl: int = 4,
    max_knots_u: int = 6,
    active_knots_u: int = 4,
    max_knots_v: int = 5,
    active_knots_v: int = 4,
    coord_dim: int = 3,
    patch_measure: Any = None,
    patch_centroids: Any = None,
    patch_features: Any = None,
    dtype: Any = jnp.float64,
    seed: int = 0,
) -> NURBSPatchSamples:
    keys = jr.split(jr.key(seed), 4)
    prefix = case_shape + (num_patches,)
    cp = jr.normal(keys[0], prefix + (max_ctrl, coord_dim), dtype=dtype)
    cw = jnp.ones(prefix + (max_ctrl,), dtype=dtype) + 0.5 * jax.nn.sigmoid(
        jr.normal(keys[1], prefix + (max_ctrl,), dtype=dtype)
    )
    cpc = jax.nn.sigmoid(jr.normal(keys[2], prefix + (max_ctrl, 2), dtype=dtype))
    ctrl_mask = jnp.broadcast_to(
        (jnp.arange(max_ctrl) < active_ctrl), prefix + (max_ctrl,)
    )
    patch_mask = jnp.broadcast_to((jnp.arange(num_patches) < active_patches), prefix)

    u_active = jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype)
    if active_knots_u > 4:
        u_active = jnp.linspace(0.0, 1.0, active_knots_u, dtype=dtype)
    kv_u = jnp.zeros(prefix + (max_knots_u,), dtype=dtype)
    kv_u = kv_u.at[..., :active_knots_u].set(u_active[:active_knots_u])
    km_u = jnp.broadcast_to(
        (jnp.arange(max_knots_u) < active_knots_u), prefix + (max_knots_u,)
    )

    v_active = jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype)
    if active_knots_v > 4:
        v_active = jnp.linspace(0.0, 1.0, active_knots_v, dtype=dtype)
    kv_v = jnp.zeros(prefix + (max_knots_v,), dtype=dtype)
    kv_v = kv_v.at[..., :active_knots_v].set(v_active[:active_knots_v])
    km_v = jnp.broadcast_to(
        (jnp.arange(max_knots_v) < active_knots_v), prefix + (max_knots_v,)
    )

    degrees = jnp.broadcast_to(jnp.asarray([1, 2], dtype=jnp.int32), prefix + (2,))
    if patch_measure is None:
        measure_vals = jnp.linspace(0.2, 1.4, num_patches, dtype=dtype)
        patch_measure = jnp.broadcast_to(measure_vals, prefix)

    return NURBSPatchSamples(
        control_points=cp,
        control_weights=cw,
        control_param_coords=cpc,
        control_mask=ctrl_mask,
        knot_vectors=(kv_u, kv_v),
        knot_masks=(km_u, km_v),
        degrees=degrees,
        patch_mask=patch_mask,
        patch_measure=patch_measure,
        patch_centroids=patch_centroids,
        patch_features=patch_features,
        dtype=dtype,
    )


def _point_query(
    *,
    case_shape: tuple[int, ...] = (),
    num_points: int = 7,
    coord_dim: int = 3,
    dtype: Any = jnp.float64,
    seed: int = 100,
) -> FunctionSamples:
    coords = jr.normal(jr.key(seed), case_shape + (num_points, coord_dim), dtype=dtype)
    mask = jnp.ones(case_shape + (num_points,), dtype=jnp.bool_).at[..., -1].set(False)
    return FunctionSamples(values=None, coordinates=coords, mask=mask, dtype=dtype)


def test_nurbs_patch_samples_properties_tracing_padding_slicing_and_stacking() -> None:
    samples = _make_nurbs_patches(case_shape=(2,), num_patches=3, active_patches=2)
    assert samples.geometry_dtype == "float64"
    assert samples.sample_shape == (3,)
    assert samples.geometry_case_shape == (2,)
    assert samples.has_physical_quadrature
    assert samples.mask_array().shape == (2, 3)
    assert samples.quadrature().shape == (2, 3)
    norm_w = samples.weights(normalized=True)
    assert jnp.allclose(jnp.sum(norm_w, axis=-1), jnp.ones((2,)))
    assert jnp.array_equal(norm_w[:, 2], jnp.zeros((2,)))
    centroids = samples.centroids()
    assert centroids.shape == (2, 3, 3)
    assert jnp.array_equal(centroids[:, 2], jnp.zeros((2, 3)))
    assert len(samples.geometry_fingerprint()) == 64

    # Tracing-safe construction inside jax.jit & jax.grad (no host sync).
    def build_and_sum(cp: jax.Array) -> jax.Array:
        traced = NURBSPatchSamples(
            control_points=cp,
            control_weights=samples.control_weights[0],
            control_param_coords=samples.control_param_coords[0],
            control_mask=samples.control_mask[0],
            knot_vectors=tuple(kv[0] for kv in samples.knot_vectors),
            knot_masks=tuple(km[0] for km in samples.knot_masks),
            degrees=samples.degrees[0],
            patch_mask=samples.patch_mask[0],
            patch_measure=samples.patch_measure[0]
            if samples.patch_measure is not None
            else None,
        )
        return jnp.sum(traced.centroids() ** 2)

    grad_cp = jax.jit(jax.grad(build_and_sum))(samples.control_points[0])
    assert grad_cp.shape == samples.control_points[0].shape
    assert bool(jnp.all(jnp.isfinite(grad_cp)))
    assert bool(jnp.any(grad_cp != 0.0))

    # Heterogeneous stacking auto-pads (num_patches, max_ctrl, max_knots).
    case_a = _make_nurbs_patches(
        num_patches=2,
        active_patches=2,
        max_ctrl=4,
        active_ctrl=4,
        max_knots_u=4,
        active_knots_u=4,
        max_knots_v=4,
        active_knots_v=4,
        seed=1,
    )
    case_b = _make_nurbs_patches(
        num_patches=4,
        active_patches=3,
        max_ctrl=6,
        active_ctrl=5,
        max_knots_u=7,
        active_knots_u=6,
        max_knots_v=5,
        active_knots_v=5,
        seed=2,
    )
    batch_a = OperatorBatch(
        inputs={"geometry": case_a},
        queries={"query": _point_query(num_points=4, seed=10)},
    )
    assert batch_a.nurbs_input("geometry") is case_a
    with pytest.raises(TypeError, match="FunctionSamples"):
        batch_a.function_input("geometry")
    fn_batch = OperatorBatch(
        inputs={"u": _point_query(num_points=4, seed=12)},
        queries={"query": _point_query(num_points=4, seed=10)},
    )
    assert isinstance(fn_batch.function_input("u"), FunctionSamples)
    with pytest.raises(TypeError, match="NURBSPatchSamples"):
        fn_batch.nurbs_input("u")
    batch_b = OperatorBatch(
        inputs={"geometry": case_b},
        queries={"query": _point_query(num_points=6, seed=11)},
    )
    stacked = stack_operator_batches((batch_a, batch_b))
    stacked_geo = stacked.input("geometry")
    assert isinstance(stacked_geo, NURBSPatchSamples)
    assert stacked.case_shape == (2,)
    assert stacked_geo.control_points.shape == (2, 4, 6, 3)
    assert tuple(kv.shape for kv in stacked_geo.knot_vectors) == ((2, 4, 7), (2, 4, 5))
    assert jnp.array_equal(
        stacked_geo.patch_mask[0], jnp.asarray([True, True, False, False])
    )
    sliced = slice_operator_batch(stacked, 0, axis=0)
    sliced_geo = sliced.input("geometry")
    assert isinstance(sliced_geo, NURBSPatchSamples)
    assert sliced_geo.control_points.shape == (4, 6, 3)
    assert jnp.allclose(sliced_geo.control_points[:2, :4], case_a.control_points)

    padded = pad_nurbs_patch_samples(case_a, num_patches=4, max_ctrl=6, max_knots=(7, 5))
    assert padded.control_points.shape == (4, 6, 3)
    assert jnp.allclose(padded.control_points, sliced_geo.control_points)


def test_nurbs_patch_tokenizer_gauge_padding_and_permutation_invariance() -> None:
    samples = _make_nurbs_patches(
        case_shape=(2,),
        num_patches=5,
        active_patches=4,
        max_ctrl=6,
        active_ctrl=4,
        max_knots_u=6,
        active_knots_u=4,
        max_knots_v=6,
        active_knots_v=4,
        seed=3,
    )
    tokenizer = NURBSPatchTokenizer(
        coord_dim=3,
        param_dim=2,
        width=8,
        mode="perceiver",
        control_latents=2,
        knot_latents=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        key=jr.key(10),
    )
    assert tokenizer._value_regularity() == SMOOTH
    base_tokens = tokenizer(samples)
    assert base_tokens.shape == (2, 5, 8)
    assert bool(jnp.all(jnp.isfinite(base_tokens)))
    assert jnp.array_equal(base_tokens[:, 4], jnp.zeros((2, 8)))

    # 1. Projective weight invariance: w -> lambda_p * w per patch.
    lam = jnp.asarray([[0.3, 4.5, 1.2, 9.7, 2.0], [7.1, 0.25, 3.3, 0.8, 1.0]])
    scaled_w = NURBSPatchSamples(
        control_points=samples.control_points,
        control_weights=samples.control_weights * lam[..., None],
        control_param_coords=samples.control_param_coords,
        control_mask=samples.control_mask,
        knot_vectors=samples.knot_vectors,
        knot_masks=samples.knot_masks,
        degrees=samples.degrees,
        patch_mask=samples.patch_mask,
        patch_measure=samples.patch_measure,
    )
    assert jnp.allclose(tokenizer(scaled_w), base_tokens, atol=1e-10, rtol=1e-10)

    # 2. Affine knot reparameterization invariance: u -> a * u + b.
    reparam_knots = (
        samples.knot_vectors[0] * 3.5 - 1.25,
        samples.knot_vectors[1] * 0.4 + 2.75,
    )
    reparam = NURBSPatchSamples(
        control_points=samples.control_points,
        control_weights=samples.control_weights,
        control_param_coords=samples.control_param_coords,
        control_mask=samples.control_mask,
        knot_vectors=reparam_knots,
        knot_masks=samples.knot_masks,
        degrees=samples.degrees,
        patch_mask=samples.patch_mask,
        patch_measure=samples.patch_measure,
    )
    assert jnp.allclose(tokenizer(reparam), base_tokens, atol=1e-10, rtol=1e-10)

    # 3. Trailing padding invariance (extra padded control & knot slots).
    padded = pad_nurbs_patch_samples(samples, num_patches=7, max_ctrl=9, max_knots=(9, 8))
    padded_tokens = tokenizer(padded)
    assert jnp.allclose(padded_tokens[:, :5], base_tokens, atol=1e-10, rtol=1e-10)
    assert jnp.array_equal(padded_tokens[:, 5:], jnp.zeros((2, 2, 8)))

    # 4. Control-point permutation invariance in perceiver mode.
    perm = jnp.asarray([3, 5, 1, 0, 4, 2])
    permuted = NURBSPatchSamples(
        control_points=samples.control_points[:, :, perm, :],
        control_weights=samples.control_weights[:, :, perm],
        control_param_coords=samples.control_param_coords[:, :, perm, :],
        control_mask=samples.control_mask[:, :, perm],
        knot_vectors=samples.knot_vectors,
        knot_masks=samples.knot_masks,
        degrees=samples.degrees,
        patch_mask=samples.patch_mask,
        patch_measure=samples.patch_measure,
    )
    assert jnp.allclose(tokenizer(permuted), base_tokens, atol=1e-10, rtol=1e-10)


def test_nurbs_patch_tokenizer_chunking_parity_with_active_tail() -> None:
    base_samples = _make_nurbs_patches(
        case_shape=(2,),
        num_patches=5,
        active_patches=5,
        max_ctrl=6,
        active_ctrl=4,
        max_knots_u=6,
        active_knots_u=4,
        max_knots_v=6,
        active_knots_v=4,
        seed=3,
    )
    # Mask interior patch 2 while keeping the final patch (tail chunk) active.
    interior_mask = jnp.ones((2, 5), dtype=jnp.bool_).at[:, 2].set(False)
    samples = NURBSPatchSamples(
        control_points=base_samples.control_points,
        control_weights=base_samples.control_weights,
        control_param_coords=base_samples.control_param_coords,
        control_mask=base_samples.control_mask,
        knot_vectors=base_samples.knot_vectors,
        knot_masks=base_samples.knot_masks,
        degrees=base_samples.degrees,
        patch_mask=interior_mask,
        patch_measure=base_samples.patch_measure,
    )
    tokenizer = NURBSPatchTokenizer(
        coord_dim=3,
        param_dim=2,
        width=8,
        mode="perceiver",
        control_latents=2,
        knot_latents=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        key=jr.key(10),
    )
    chunked = NURBSPatchTokenizer(
        coord_dim=3,
        param_dim=2,
        width=8,
        mode="perceiver",
        control_latents=2,
        knot_latents=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        patch_chunk_size=3,
        key=jr.key(10),
    )
    base_tokens = tokenizer(samples)
    chunk_tokens = chunked(samples)
    assert jnp.allclose(chunk_tokens, base_tokens, atol=1e-10, rtol=1e-10)
    assert jnp.array_equal(chunk_tokens[:, 2], jnp.zeros((2, 8)))
    assert bool(jnp.any(chunk_tokens[:, -1] != 0.0))

    g_base = eqx.filter_grad(lambda tok: jnp.sum(tok(samples) ** 2))(tokenizer)
    g_chunk = eqx.filter_grad(lambda tok: jnp.sum(tok(samples) ** 2))(chunked)
    for left, right in zip(
        jax.tree.leaves(eqx.filter(g_base, eqx.is_inexact_array)),
        jax.tree.leaves(eqx.filter(g_chunk, eqx.is_inexact_array)),
        strict=True,
    ):
        assert jnp.allclose(left, right, atol=1e-10, rtol=1e-10)

    def cp_loss(tok: NURBSPatchTokenizer, cp: jax.Array) -> jax.Array:
        cand = NURBSPatchSamples(
            control_points=cp,
            control_weights=samples.control_weights,
            control_param_coords=samples.control_param_coords,
            control_mask=samples.control_mask,
            knot_vectors=samples.knot_vectors,
            knot_masks=samples.knot_masks,
            degrees=samples.degrees,
            patch_mask=samples.patch_mask,
            patch_measure=samples.patch_measure,
        )
        return jnp.sum(tok(cand) ** 2)

    g_cp_base = jax.grad(lambda cp: cp_loss(tokenizer, cp))(samples.control_points)
    g_cp_chunk = jax.grad(lambda cp: cp_loss(chunked, cp))(samples.control_points)
    assert jnp.allclose(g_cp_base, g_cp_chunk, atol=1e-10, rtol=1e-10)


def test_nurbs_patch_tokenizer_fixed_grid_and_patch_features() -> None:
    feat_samples = _make_nurbs_patches(
        case_shape=(2,),
        num_patches=3,
        active_patches=2,
        max_ctrl=4,
        active_ctrl=4,
        max_knots_u=4,
        active_knots_u=4,
        max_knots_v=4,
        active_knots_v=4,
        patch_features=jr.normal(jr.key(11), (2, 3, 2)),
        seed=4,
    )
    fixed_tok = NURBSPatchTokenizer(
        coord_dim=3,
        param_dim=2,
        width=8,
        mode="fixed_grid",
        patch_feature_channels=2,
        fixed_control_count=4,
        fixed_knot_lengths=(4, 4),
        key=jr.key(12),
    )
    fixed_out = fixed_tok(feat_samples)
    assert fixed_out.shape == (2, 3, 8)
    assert jnp.array_equal(fixed_out[:, 2], jnp.zeros((2, 8)))
    assert fixed_tok._value_regularity() == SMOOTH


def test_nurbs_patch_tokenizer_non_trailing_knot_masks() -> None:
    base = _make_nurbs_patches(
        case_shape=(1,),
        num_patches=2,
        active_patches=2,
        max_ctrl=4,
        active_ctrl=4,
        max_knots_u=6,
        active_knots_u=4,
        max_knots_v=6,
        active_knots_v=4,
        seed=15,
    )
    # Spread the exact same 4 active knots across non-trailing indices [1, 2, 4, 5].
    u_vals = base.knot_vectors[0][..., :4]
    v_vals = base.knot_vectors[1][..., :4]
    scattered_u = (
        jnp.full((1, 2, 6), jnp.nan).at[..., jnp.asarray([1, 2, 4, 5])].set(u_vals)
    )
    scattered_v = (
        jnp.full((1, 2, 6), jnp.nan).at[..., jnp.asarray([0, 2, 3, 5])].set(v_vals)
    )
    mask_u = jnp.broadcast_to(
        jnp.asarray([False, True, True, False, True, True]), (1, 2, 6)
    )
    mask_v = jnp.broadcast_to(
        jnp.asarray([True, False, True, True, False, True]), (1, 2, 6)
    )
    scattered = NURBSPatchSamples(
        control_points=base.control_points,
        control_weights=base.control_weights,
        control_param_coords=base.control_param_coords,
        control_mask=base.control_mask,
        knot_vectors=(scattered_u, scattered_v),
        knot_masks=(mask_u, mask_v),
        degrees=base.degrees,
        patch_mask=base.patch_mask,
        patch_measure=base.patch_measure,
    )
    tokenizer = NURBSPatchTokenizer(
        coord_dim=3,
        param_dim=2,
        width=8,
        mode="perceiver",
        control_latents=2,
        knot_latents=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        key=jr.key(16),
    )
    base_out = tokenizer(base)
    scattered_out = tokenizer(scattered)
    assert bool(jnp.all(jnp.isfinite(scattered_out)))
    assert jnp.allclose(scattered_out, base_out, atol=1e-10, rtol=1e-10)
    grad_tok = eqx.filter_grad(lambda tok: jnp.sum(tok(scattered) ** 2))(tokenizer)
    for leaf in jax.tree.leaves(eqx.filter(grad_tok, eqx.is_inexact_array)):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_canto_surface_mode_kv_cache_and_chunking_parity() -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=4, active_patches=3, seed=20)
    # Keep the last query point active so non-divisible chunking (7, chunk 3) exercises the tail.
    surf_coords = jr.normal(jr.key(21), (2, 7, 3), dtype=jnp.float64)
    surf_mask = jnp.ones((2, 7), dtype=jnp.bool_).at[:, 2].set(False)
    surf_q = FunctionSamples(
        values=None, coordinates=surf_coords, mask=surf_mask, dtype=jnp.float64
    )

    surf_model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        query_chunk_size=None,
        key=jr.key(30),
    )
    surf_chunked = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=2,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        query_chunk_size=3,
        key=jr.key(30),
    )
    assert surf_model._value_regularity() == SMOOTH
    surf_batch = OperatorBatch(
        inputs={"geometry": nurbs}, queries={"query": surf_q}, case_axes=("case",)
    )
    eager = surf_model(surf_batch)
    compiled = eqx.filter_jit(lambda m, b: m(b))(surf_model, surf_batch)
    tiled = surf_chunked(surf_batch)
    assert eager.shape == (2, 7)
    assert bool(jnp.all(jnp.isfinite(eager)))
    assert jnp.array_equal(eager[:, 2], jnp.zeros((2,)))
    assert bool(jnp.any(eager[:, -1] != 0.0))
    assert jnp.allclose(compiled, eager, atol=1e-10)
    assert jnp.allclose(tiled, eager, atol=1e-10)

    state = surf_model.encode_inputs(surf_batch)
    assert state.branch("surface").kind == "parametric_patch"
    keys, vals = surf_model.project_decoder_context(state, "surface")
    cached = surf_model.decode_branch(
        state, "surface", surf_q, projected_keys=keys, projected_values=vals
    )
    assert jnp.allclose(cached, eager, atol=1e-10)

    grad_direct = eqx.filter_grad(lambda m: jnp.sum(m(surf_batch) ** 2))(surf_model)
    grad_tiled = eqx.filter_grad(lambda m: jnp.sum(m(surf_batch) ** 2))(surf_chunked)
    leaves_direct = jax.tree.leaves(eqx.filter(grad_direct, eqx.is_inexact_array))
    leaves_tiled = jax.tree.leaves(eqx.filter(grad_tiled, eqx.is_inexact_array))
    assert leaves_direct and all(
        bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves_direct
    )
    for left, right in zip(leaves_direct, leaves_tiled, strict=True):
        assert jnp.allclose(left, right, atol=1e-9, rtol=1e-9)

    def q_loss(model: CANTO, qc: jax.Array) -> jax.Array:
        q = FunctionSamples(
            values=None, coordinates=qc, mask=surf_mask, dtype=jnp.float64
        )
        return jnp.sum(
            model(
                OperatorBatch(
                    inputs={"geometry": nurbs}, queries={"query": q}, case_axes=("case",)
                )
            )
            ** 2
        )

    qg_direct = jax.grad(lambda qc: q_loss(surf_model, qc))(surf_coords)
    qg_tiled = jax.grad(lambda qc: q_loss(surf_chunked, qc))(surf_coords)
    assert jnp.allclose(qg_direct, qg_tiled, atol=1e-9, rtol=1e-9)


def test_canto_volume_only_mode() -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=4, active_patches=3, seed=20)
    vol_q = _point_query(case_shape=(2,), num_points=9, seed=22)
    vol_only = CANTO(
        coord_dim=3,
        param_dim=2,
        volume_out_channels=3,
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        key=jr.key(31),
    )
    vol_batch = OperatorBatch(
        inputs={"geometry": nurbs}, queries={"query": vol_q}, case_axes=("case",)
    )
    vol_out = vol_only(vol_batch)
    assert vol_out.shape == (2, 9, 3)
    assert jnp.array_equal(vol_out[:, -1], jnp.zeros((2, 3)))


def test_canto_coupled_surface_volume_mode() -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=4, active_patches=3, seed=20)
    surf_q = _point_query(case_shape=(2,), num_points=7, seed=21)
    vol_q = _point_query(case_shape=(2,), num_points=9, seed=22)
    vol_src = FunctionSamples(
        values=None,
        coordinates=jr.normal(jr.key(32), (2, 8, 3)),
        mask=jnp.ones((2, 8), dtype=jnp.bool_).at[1, 6:].set(False),
    )
    coupled = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        volume_out_channels=3,
        volume_source_key="volume_pts",
        volume_input_channels=0,
        volume_anchor_count=4,
        width=12,
        geometry_depth=1,
        physics_depth=2,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        key=jr.key(33),
    )
    assert len(coupled.physics_groups) == 1
    assert all(len(stage_blocks) == 1 for stage_blocks in coupled.physics_processors)
    coupled_batch = OperatorBatch(
        inputs={"geometry": nurbs, "volume_pts": vol_src},
        queries={"surface": surf_q, "volume": vol_q},
        case_axes=("case",),
    )
    pred = coupled.evaluate(coupled_batch)
    assert tuple(pred.fields) == ("surface", "volume")
    assert pred.field("surface").values.shape == (2, 7)
    assert pred.field("volume").values.shape == (2, 9, 3)
    assert jnp.array_equal(pred.field("surface").values[:, -1], jnp.zeros((2,)))
    assert jnp.array_equal(pred.field("volume").values[:, -1], jnp.zeros((2, 3)))


def test_canto_custom_graph_mode() -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=4, active_patches=3, seed=20)
    surf_q = _point_query(case_shape=(2,), num_points=7, seed=21)
    vol_q = _point_query(case_shape=(2,), num_points=9, seed=22)
    custom_graph = OperatorBranchGraph(
        (
            OperatorBranchSpec(
                "cad",
                role="conditioning",
                geometry_kind="nurbs_patches",
                source_name="geometry",
                processor_group="cad_shared",
            ),
            OperatorBranchSpec(
                "pressure",
                role="prediction",
                geometry_kind="surface",
                query_name="surface",
                output_spec=OperatorOutputSpec("scalar"),
                decoder_group="cad",
            ),
            OperatorBranchSpec(
                "velocity",
                role="prediction",
                geometry_kind="volume",
                query_name="volume",
                output_spec=OperatorOutputSpec(3),
                decoder_group="cad",
            ),
        )
    )
    custom_model = CANTO(
        coord_dim=3,
        param_dim=2,
        graph=custom_graph,
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        key=jr.key(34),
    )
    custom_batch = OperatorBatch(
        inputs={"geometry": nurbs},
        queries={"surface": surf_q, "volume": vol_q},
        case_axes=("case",),
    )
    custom_pred = custom_model.evaluate(custom_batch)
    assert tuple(custom_pred.fields) == ("pressure", "velocity")
    assert custom_pred.field("pressure").values.shape == (2, 7)
    assert custom_pred.field("velocity").values.shape == (2, 9, 3)


def test_canto_perceiver_compression_adaln_conditioning_and_measure_modes() -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=4, active_patches=3, seed=40)
    surf_q = _point_query(case_shape=(2,), num_points=5, seed=41)
    cond_samples = FunctionSamples(
        values=jnp.asarray([[[0.5, -1.0]], [[1.5, 0.25]]]),
        coordinates=jnp.zeros((1, 1)),
    )

    # Perceiver compression + AdaLNZero global conditioning.
    compressed = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        num_geometry_latents=3,
        use_rotary=True,
        condition_dim=2,
        global_condition_key="reynolds",
        key=jr.key(42),
    )
    assert compressed.operator_contract.capabilities.global_condition_sources == (
        "reynolds",
    )
    batch = OperatorBatch(
        inputs={"geometry": nurbs, "reynolds": cond_samples},
        queries={"query": surf_q},
        case_axes=("case",),
    )
    state = compressed.encode_inputs(batch)
    assert state.branch("surface").kind == "learned"
    assert state.branch("surface").num_tokens == 3
    assert state.branch("surface").coordinates is None
    out = compressed(batch)
    eval_pred = compressed.evaluate(batch)
    assert out.shape == (2, 5)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert jnp.allclose(eval_pred.field("surface").values, out, atol=1e-12)

    # Area vs uniform measure_mode sensitivity.
    area_model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        measure_mode="area",
        key=jr.key(43),
    )
    uniform_model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        measure_mode="uniform",
        key=jr.key(43),
    )
    nurbs_alt_measure = _make_nurbs_patches(
        case_shape=(2,),
        num_patches=4,
        active_patches=3,
        patch_measure=jnp.broadcast_to(jnp.asarray([10.0, 0.05, 0.2, 0.0]), (2, 4)),
        seed=40,
    )
    batch_a = OperatorBatch(
        inputs={"geometry": nurbs}, queries={"query": surf_q}, case_axes=("case",)
    )
    batch_b = OperatorBatch(
        inputs={"geometry": nurbs_alt_measure},
        queries={"query": surf_q},
        case_axes=("case",),
    )
    assert jnp.allclose(uniform_model(batch_a), uniform_model(batch_b), atol=1e-12)
    assert not jnp.allclose(area_model(batch_a), area_model(batch_b), atol=1e-6)


def test_canto_operator_task_trained_operator_policies_and_artifact_roundtrip(
    tmp_path: Path,
) -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=3, active_patches=2, seed=50)
    surf_q = _point_query(case_shape=(2,), num_points=6, seed=51)
    batch = OperatorBatch(
        inputs={"geometry": nurbs}, queries={"query": surf_q}, case_axes=("case",)
    )
    task = OperatorTask(
        "cad-surface-pressure",
        revision="1",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "geometry",
                channels=0,
                role="source",
                source_name="geometry",
                representation="geometry",
            ),
            OperatorFieldSpec(
                "surface",
                channels="scalar",
                role="target",
                query_name="query",
                dimension=phx.units.DIMENSIONLESS,
                scale=2.0,
                offset=1.0,
            ),
        ),
        queries=(
            OperatorQuerySpec(
                "query",
                geometry_kind="point_cloud",
                coordinate_components=("x", "y", "z"),
                coordinate_dimensions=(
                    phx.units.LENGTH,
                    phx.units.LENGTH,
                    phx.units.LENGTH,
                ),
            ),
        ),
    )
    task.validate_batch(batch)
    model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        key=jr.key(52),
    )
    target_batch = OperatorTargetBatch(
        {
            "surface": OperatorFieldBatch(
                jr.normal(jr.key(53), (2, 6)),
                query_name="query",
                spec=OperatorOutputSpec("scalar"),
            )
        },
        case_axes=("case",),
        case_shape=(2,),
    )
    normalization = fit_operator_normalization(
        batch,
        target_batch,
        normalize_coordinates=True,
        fields=task.fields,
    )
    port = task.field_by_name["surface"].value_port()
    trained = TrainedOperator(
        model,
        task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"surface": port},
        port_mapping=phx.PortMapping(outputs=((port.port_id, port.port_id),)),
        normalization=normalization,
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64", compute_dtype="float64"
        ),
    )
    prediction = trained.predict(batch).field("surface").values
    assert prediction.shape == (2, 6)
    assert bool(jnp.all(jnp.isfinite(prediction)))

    # Sharding policy handles NURBSPatchSamples cleanly.
    sharded = phx.nn.operator.shard_operator_batch(batch, OperatorShardingPolicy())
    assert isinstance(sharded.input("geometry"), NURBSPatchSamples)

    # Portable artifact save/load round-trip preserves exact predictions.
    dest = save_operator_artifact(tmp_path / "canto-artifact", trained)
    restored = load_trained_operator(dest)
    restored_pred = restored.predict(batch).field("surface").values
    assert restored.task_fingerprint == trained.task_fingerprint
    assert jnp.allclose(restored_pred, prediction, atol=1e-12)


@pytest.mark.strict_jax
def test_canto_float32_traces_without_float64_and_matches_float64() -> None:
    model_32 = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        dtype=jnp.float32,
        key=jr.key(60),
    )
    nurbs_32 = _make_nurbs_patches(
        case_shape=(2,), num_patches=3, active_patches=2, dtype=jnp.float32, seed=61
    )
    query_32 = _point_query(case_shape=(2,), num_points=5, dtype=jnp.float32, seed=62)
    batch_32 = OperatorBatch(
        inputs={"geometry": nurbs_32},
        queries={"query": query_32},
        case_axes=("case",),
    )

    def eval_forward(m: CANTO) -> jax.Array:
        return m(batch_32)

    def eval_loss(m: CANTO) -> jax.Array:
        return jnp.sum(m(batch_32) ** 2)

    forward_jaxpr, _, _ = eqx.filter_make_jaxpr(eval_forward)(model_32)
    assert_no_float64_values(forward_jaxpr)
    grad_jaxpr, _, _ = eqx.filter_make_jaxpr(eqx.filter_grad(eval_loss))(model_32)
    assert_no_float64_values(grad_jaxpr)

    out_32 = model_32(batch_32)
    assert out_32.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out_32)))

    model_64 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
        model_32,
    )
    nurbs_64 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
        nurbs_32,
    )
    query_64 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
        query_32,
    )
    batch_64 = OperatorBatch(
        inputs={"geometry": nurbs_64},
        queries={"query": query_64},
        case_axes=("case",),
    )
    out_64 = model_64(batch_64)
    rel_err = float(
        jnp.linalg.norm(out_32.astype(jnp.float64) - out_64) / jnp.linalg.norm(out_64)
    )
    assert rel_err <= 1e-4

    # Float32 parameter gradients also agree with float64 reference.
    grad_32 = eqx.filter_grad(eval_loss)(model_32)
    grad_64 = eqx.filter_grad(lambda m: jnp.sum(m(batch_64) ** 2))(model_64)
    g32_vec = jnp.concatenate(
        [
            leaf.astype(jnp.float64).ravel()
            for leaf in jax.tree.leaves(eqx.filter(grad_32, eqx.is_inexact_array))
        ]
    )
    g64_vec = jnp.concatenate(
        [
            leaf.ravel()
            for leaf in jax.tree.leaves(eqx.filter(grad_64, eqx.is_inexact_array))
        ]
    )
    assert float(jnp.linalg.norm(g32_vec - g64_vec) / jnp.linalg.norm(g64_vec)) <= 1e-3


def test_nurbs_patch_samples_masked_nan_weights_and_centroids_ad() -> None:
    clean = _make_nurbs_patches(
        case_shape=(2,),
        num_patches=3,
        active_patches=2,
        max_ctrl=5,
        active_ctrl=3,
        seed=70,
    )
    nan_cp = clean.control_points.at[:, :, 3:].set(jnp.nan).at[:, 2].set(jnp.nan)
    assert clean.patch_measure is not None
    nan_measure = clean.patch_measure.at[:, 2].set(jnp.nan)
    corrupted = NURBSPatchSamples(
        control_points=nan_cp,
        control_weights=clean.control_weights,
        control_param_coords=clean.control_param_coords,
        control_mask=clean.control_mask,
        knot_vectors=clean.knot_vectors,
        knot_masks=clean.knot_masks,
        degrees=clean.degrees,
        patch_mask=clean.patch_mask,
        patch_measure=nan_measure,
    )
    assert bool(jnp.all(jnp.isfinite(corrupted.weights(normalized=True))))
    assert jnp.allclose(
        corrupted.weights(normalized=True), clean.weights(normalized=True), atol=1e-12
    )
    assert bool(jnp.all(jnp.isfinite(corrupted.centroids())))
    assert jnp.allclose(corrupted.centroids(), clean.centroids(), atol=1e-12)

    grad_cp = jax.grad(
        lambda cp: jnp.sum(
            NURBSPatchSamples(
                control_points=cp,
                control_weights=clean.control_weights,
                control_param_coords=clean.control_param_coords,
                control_mask=clean.control_mask,
                knot_vectors=clean.knot_vectors,
                knot_masks=clean.knot_masks,
                degrees=clean.degrees,
                patch_mask=clean.patch_mask,
                patch_measure=nan_measure,
            ).centroids()
            ** 2
        )
    )(nan_cp)
    assert bool(jnp.all(jnp.isfinite(grad_cp)))

    explicit_centroids = clean.centroids()
    nan_centroids = explicit_centroids.at[:, 2].set(jnp.nan)
    with_explicit = NURBSPatchSamples(
        control_points=clean.control_points,
        control_weights=clean.control_weights,
        control_param_coords=clean.control_param_coords,
        control_mask=clean.control_mask,
        knot_vectors=clean.knot_vectors,
        knot_masks=clean.knot_masks,
        degrees=clean.degrees,
        patch_mask=clean.patch_mask,
        patch_measure=clean.patch_measure,
        patch_centroids=nan_centroids,
    )
    assert bool(jnp.all(jnp.isfinite(with_explicit.centroids())))
    assert jnp.allclose(with_explicit.centroids(), explicit_centroids, atol=1e-12)


def test_canto_masked_nan_primal_and_grad_direct_and_cached() -> None:
    nurbs = _make_nurbs_patches(
        case_shape=(2,),
        num_patches=4,
        active_patches=3,
        max_ctrl=5,
        active_ctrl=3,
        seed=71,
    )
    assert nurbs.patch_measure is not None
    nan_nurbs = NURBSPatchSamples(
        control_points=nurbs.control_points.at[:, :, 3:]
        .set(jnp.nan)
        .at[:, 3]
        .set(jnp.nan),
        control_weights=nurbs.control_weights,
        control_param_coords=nurbs.control_param_coords.at[:, :, 3:].set(jnp.nan),
        control_mask=nurbs.control_mask,
        knot_vectors=nurbs.knot_vectors,
        knot_masks=nurbs.knot_masks,
        degrees=nurbs.degrees,
        patch_mask=nurbs.patch_mask,
        patch_measure=nurbs.patch_measure.at[:, 3].set(jnp.nan),
    )
    vol_coords = jr.normal(jr.key(72), (2, 6, 3))
    vol_vals = jr.normal(jr.key(73), (2, 6))
    vol_mask = jnp.ones((2, 6), dtype=jnp.bool_).at[:, 4:].set(False)
    vol_clean = FunctionSamples(
        values=vol_vals, coordinates=vol_coords, mask=vol_mask, dtype=jnp.float64
    )
    vol_nan = FunctionSamples(
        values=vol_vals.at[:, 4:].set(jnp.nan),
        coordinates=vol_coords.at[:, 4:].set(jnp.nan),
        mask=vol_mask,
        dtype=jnp.float64,
    )
    q_coords = jr.normal(jr.key(74), (2, 5, 3))
    q_mask = jnp.ones((2, 5), dtype=jnp.bool_).at[:, 2].set(False)
    q_clean = FunctionSamples(
        values=None, coordinates=q_coords, mask=q_mask, dtype=jnp.float64
    )
    q_nan = FunctionSamples(
        values=None,
        coordinates=q_coords.at[:, 2].set(jnp.nan),
        mask=q_mask,
        dtype=jnp.float64,
    )

    model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        volume_out_channels=2,
        volume_source_key="vol",
        volume_input_channels="scalar",
        volume_anchor_count=4,
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        key=jr.key(75),
    )
    clean_batch = OperatorBatch(
        inputs={"geometry": nurbs, "vol": vol_clean},
        queries={"surface": q_clean, "volume": q_clean},
        case_axes=("case",),
    )
    nan_batch = OperatorBatch(
        inputs={"geometry": nan_nurbs, "vol": vol_nan},
        queries={"surface": q_nan, "volume": q_nan},
        case_axes=("case",),
    )
    clean_pred = model.evaluate(clean_batch)
    nan_pred = model.evaluate(nan_batch)
    for branch in ("surface", "volume"):
        assert bool(jnp.all(jnp.isfinite(nan_pred.field(branch).values)))
        assert jnp.allclose(
            nan_pred.field(branch).values, clean_pred.field(branch).values, atol=1e-10
        )

    state = model.encode_inputs(nan_batch)
    for branch in ("surface", "volume"):
        keys, vals = model.project_decoder_context(state, branch)
        cached = model.decode_branch(
            state, branch, q_nan, projected_keys=keys, projected_values=vals
        )
        assert bool(jnp.all(jnp.isfinite(cached)))
        assert jnp.allclose(cached, clean_pred.field(branch).values, atol=1e-10)

    grad = eqx.filter_grad(
        lambda m: (
            jnp.sum(m.evaluate(nan_batch).field("surface").values ** 2)
            + jnp.sum(m.evaluate(nan_batch).field("volume").values ** 2)
        )
    )(model)
    for leaf in jax.tree.leaves(eqx.filter(grad, eqx.is_inexact_array)):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_canto_all_false_mask_and_zero_patch_measure_ad() -> None:
    base = _make_nurbs_patches(case_shape=(2,), num_patches=3, active_patches=2, seed=80)
    surf_q = _point_query(case_shape=(2,), num_points=4, seed=81)
    empty_mask_nurbs = NURBSPatchSamples(
        control_points=base.control_points,
        control_weights=base.control_weights,
        control_param_coords=base.control_param_coords,
        control_mask=base.control_mask,
        knot_vectors=base.knot_vectors,
        knot_masks=base.knot_masks,
        degrees=base.degrees,
        patch_mask=jnp.zeros_like(base.patch_mask),
        patch_measure=base.patch_measure,
    )
    zero_area_nurbs = NURBSPatchSamples(
        control_points=base.control_points,
        control_weights=base.control_weights,
        control_param_coords=base.control_param_coords,
        control_mask=base.control_mask,
        knot_vectors=base.knot_vectors,
        knot_masks=base.knot_masks,
        degrees=base.degrees,
        patch_mask=base.patch_mask,
        patch_measure=jnp.zeros((2, 3)),
    )
    for num_latents in (None, 2):
        model = CANTO(
            coord_dim=3,
            param_dim=2,
            surface_out_channels="scalar",
            width=12,
            geometry_depth=1,
            physics_depth=1,
            decoder_depth=1,
            num_heads=2,
            feed_forward_multiplier=2.0,
            control_latents=2,
            knot_latents=1,
            num_geometry_latents=num_latents,
            measure_mode="area",
            key=jr.key(82),
        )
        for samples in (empty_mask_nurbs, zero_area_nurbs):
            batch = OperatorBatch(
                inputs={"geometry": samples},
                queries={"query": surf_q},
                case_axes=("case",),
            )
            state = model.encode_inputs(batch)
            if num_latents is not None:
                assert not bool(jnp.any(state.branch("surface").mask))
                assert jnp.array_equal(
                    state.branch("surface").values,
                    jnp.zeros_like(state.branch("surface").values),
                )
            out = model(batch)
            assert bool(jnp.all(jnp.isfinite(out)))
            assert jnp.array_equal(out[:, -1], jnp.zeros((2,)))
            grad = eqx.filter_grad(lambda m: jnp.sum(m(batch) ** 2))(model)
            for leaf in jax.tree.leaves(eqx.filter(grad, eqx.is_inexact_array)):
                assert bool(jnp.all(jnp.isfinite(leaf)))
            # Geometry tokenizer receives exact zero gradient when support has zero measure.
            for leaf in jax.tree.leaves(eqx.filter(grad.tokenizer, eqx.is_inexact_array)):
                assert not bool(jnp.any(leaf))


def test_canto_conditioned_encode_once_decode_many() -> None:
    nurbs = _make_nurbs_patches(case_shape=(2,), num_patches=3, active_patches=2, seed=85)
    surf_q = _point_query(case_shape=(2,), num_points=5, seed=86)
    cond_samples = FunctionSamples(
        values=jnp.asarray([[[0.4, -0.8]], [[1.2, 0.3]]]),
        coordinates=jnp.zeros((1, 1)),
    )
    model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        condition_dim=2,
        global_condition_key="reynolds",
        key=jr.key(87),
    )
    batch = OperatorBatch(
        inputs={"geometry": nurbs, "reynolds": cond_samples},
        queries={"query": surf_q},
        case_axes=("case",),
    )
    direct = model(batch)
    state = model.encode_inputs(batch)
    assert state.condition is not None
    decoded_query = model.decode_query(state, surf_q)
    decoded_queries = model.decode_queries(state, {"surface": surf_q})["surface"]
    decoded_branch = model.decode_branch(state, "surface", surf_q)
    assert jnp.allclose(decoded_query, direct, atol=1e-12)
    assert jnp.allclose(decoded_queries, direct, atol=1e-12)
    assert jnp.allclose(decoded_branch, direct, atol=1e-12)


def test_canto_dimensions_depths_and_rotary_variants() -> None:
    # coord_dim=4 with valid operator contract validation.
    nurbs_4d = _make_nurbs_patches(
        case_shape=(1,), num_patches=3, active_patches=2, coord_dim=4, seed=90
    )
    q_4d = _point_query(case_shape=(1,), num_points=4, coord_dim=4, seed=91)
    batch_4d = OperatorBatch(
        inputs={"geometry": nurbs_4d}, queries={"query": q_4d}, case_axes=("case",)
    )
    model_4d = CANTO(
        coord_dim=4,
        param_dim=2,
        surface_out_channels="scalar",
        width=16,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        key=jr.key(92),
    )
    assert model_4d.operator_contract.validate(batch_4d).runtime_accepted
    assert phx.nn.operator.validate_operator_architecture(
        "CANTO", batch_4d
    ).runtime_accepted
    assert model_4d(batch_4d).shape == (1, 4)

    # param_dim=1 and param_dim=3, plus geometry_depth=0, physics_depth=0, use_rotary=False.
    for param_dim, geo_d, phys_d, rotary in (
        (1, 0, 1, True),
        (3, 1, 0, False),
    ):
        prefix = (1, 2)
        cp = jr.normal(jr.key(93 + param_dim), prefix + (4, 3))
        cw = jnp.ones(prefix + (4,))
        cpc = jax.nn.sigmoid(jr.normal(jr.key(97 + param_dim), prefix + (4, param_dim)))
        cmask = jnp.ones(prefix + (4,), dtype=jnp.bool_)
        base_kv = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0, 1.0]), prefix + (4,))
        base_km = jnp.ones(prefix + (4,), dtype=jnp.bool_)
        samples = NURBSPatchSamples(
            control_points=cp,
            control_weights=cw,
            control_param_coords=cpc,
            control_mask=cmask,
            knot_vectors=(base_kv,) * param_dim,
            knot_masks=(base_km,) * param_dim,
            degrees=jnp.ones(prefix + (param_dim,), dtype=jnp.int32),
            patch_mask=jnp.ones(prefix, dtype=jnp.bool_),
            patch_measure=jnp.ones(prefix),
        )
        q_3d = _point_query(case_shape=(1,), num_points=4, coord_dim=3, seed=101)
        model = CANTO(
            coord_dim=3,
            param_dim=param_dim,
            surface_out_channels="scalar",
            width=12,
            geometry_depth=geo_d,
            physics_depth=phys_d,
            decoder_depth=1,
            num_heads=2,
            feed_forward_multiplier=2.0,
            control_latents=2,
            knot_latents=1,
            use_rotary=rotary,
            key=jr.key(102 + param_dim),
        )
        out = model(
            OperatorBatch(
                inputs={"geometry": samples}, queries={"query": q_3d}, case_axes=("case",)
            )
        )
        assert out.shape == (1, 4)
        assert bool(jnp.all(jnp.isfinite(out)))


def test_canto_rejects_mismatched_graph_arguments() -> None:
    custom_graph = OperatorBranchGraph(
        (
            OperatorBranchSpec(
                "cad",
                role="both",
                geometry_kind="nurbs_patches",
                source_name="geometry",
                query_name="query",
                output_spec=OperatorOutputSpec("scalar"),
            ),
        )
    )
    with pytest.raises(ValueError, match="input_channels and anchor_counts"):
        CANTO(
            surface_out_channels="scalar",
            input_channels={"surface": 0},
            width=12,
            num_heads=2,
        )
    with pytest.raises(ValueError, match="input_channels and anchor_counts"):
        CANTO(
            surface_out_channels="scalar",
            anchor_counts=8,
            width=12,
            num_heads=2,
        )
    for bad_kw in (
        {"volume_source_key": "vol"},
        {"surface_query_key": "surf_q"},
        {"volume_query_key": "vol_q"},
    ):
        with pytest.raises(ValueError, match="only valid when graph is None"):
            CANTO(graph=custom_graph, width=12, num_heads=2, **bad_kw)  # ty: ignore[invalid-argument-type]


def test_canto_bfloat16_forward_and_grad() -> None:
    model = CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        feed_forward_multiplier=2.0,
        control_latents=2,
        knot_latents=1,
        dtype=jnp.bfloat16,
        key=jr.key(110),
    )
    nurbs = _make_nurbs_patches(
        case_shape=(1,), num_patches=3, active_patches=2, dtype=jnp.bfloat16, seed=111
    )
    query = _point_query(
        case_shape=(1,), num_points=4, coord_dim=3, dtype=jnp.bfloat16, seed=112
    )
    batch = OperatorBatch(
        inputs={"geometry": nurbs}, queries={"query": query}, case_axes=("case",)
    )
    out = model(batch)
    assert out.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out)))
    grad = eqx.filter_grad(lambda m: jnp.sum(m(batch) ** 2))(model)
    for leaf in jax.tree.leaves(eqx.filter(grad, eqx.is_inexact_array)):
        assert leaf.dtype == jnp.bfloat16
        assert bool(jnp.all(jnp.isfinite(leaf)))
