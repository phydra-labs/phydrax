#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax import config
from phydrax._bvh import (
    _build_median_bvh,
    _MedianBVHLayout,
    bvh_nearest_items,
    bvh_overlap_pairs,
    bvh_overlap_pairs_host,
    BVHBuildKind,
    BVHBuildPolicy,
    point_select_leaf_items,
    prepare_bvh,
    ray_select_leaf_items,
    refit_packed_bvh_bounds,
)
from phydrax._meshcore import meshcore_available
from phydrax.execution import default_device


_KINDS = tuple(BVHBuildKind)


def _candidate_sets(indices: Any, valid: Any) -> Any:
    return tuple(
        frozenset(int(value) for value in row[row_valid])
        for row, row_valid in zip(indices, valid, strict=True)
    )


def _random_boxes(seed: int, count: int, dimension: int = 3, scale: float = 0.08) -> Any:
    rng = np.random.default_rng(seed)
    lower = rng.random((count, dimension))
    return lower, lower + scale * rng.random((count, dimension))


def _brute_pairs(
    first_lower: Any,
    first_upper: Any,
    second_lower: Any,
    second_upper: Any,
    touching: Any,
) -> Any:
    extent = np.minimum(first_upper[:, None], second_upper[None]) - np.maximum(
        first_lower[:, None], second_lower[None]
    )
    hit = np.all(extent >= 0.0 if touching else extent > 0.0, axis=-1)
    return np.argwhere(hit)


@pytest.mark.parametrize("forced_cpu", (False, True))
def test_packed_bvh_private_index_transfer_preserves_placement_and_inputs(
    forced_cpu: bool,
) -> None:
    lower, upper = _random_boxes(194, 37)
    expected_lower, expected_upper = lower.copy(), upper.copy()
    device = jax.devices("cpu")[0] if forced_cpu else None
    with default_device(device) if device is not None else nullcontext():
        bvh = prepare_bvh(lower, upper, dtype=jnp.float64)
        indices = (bvh.left, bvh.right, bvh.leaf_id, bvh.leaf_items, bvh.leaf_node)
        saved = tuple(np.asarray(value).copy() for value in indices)
        for value in indices:
            assert value.dtype == jnp.int32
            assert not value.weak_type
            assert not value.committed
            if forced_cpu:
                assert value.device == device
        lower[:] = -100.0
        upper[:] = 100.0
        assert np.array_equal(np.asarray(bvh.item_bbox_min), expected_lower)
        assert np.array_equal(np.asarray(bvh.item_bbox_max), expected_upper)
        for value, before in zip(indices, saved, strict=True):
            assert np.array_equal(np.asarray(value), before)


def test_packed_bvh_private_indices_follow_nonzero_default_cpu() -> None:
    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("Requires two CPU devices.")
    lower, upper = _random_boxes(196, 37)
    with default_device(devices[1]):
        bvh = prepare_bvh(lower, upper, dtype=jnp.float64)
        for value in (bvh.left, bvh.right, bvh.leaf_id, bvh.leaf_items, bvh.leaf_node):
            assert value.device == devices[1]
            assert not value.committed
            assert not value.weak_type


def test_packed_bvh_keeps_x64_disabled_float_warning() -> None:
    lower, upper = _random_boxes(195, 8)
    with config.context(config.NumericsConfig(enable_x64=False)):
        with pytest.warns(UserWarning, match="float64"):
            bvh = prepare_bvh(lower, upper, dtype=jnp.float64)
        assert bvh.bbox_min.dtype == jnp.float32
        assert bvh.left.dtype == jnp.int32


def test_packed_bvh_point_queries_match_bounds() -> None:
    lower = jnp.stack(
        (jnp.arange(8, dtype="float64"), jnp.zeros(8), jnp.zeros(8)), axis=-1
    )
    upper = lower + jnp.asarray((0.75, 1.0, 1.0))
    bvh = prepare_bvh(lower, upper, policy=BVHBuildPolicy(leaf_size=2))
    points = jnp.asarray(((0.25, 0.5, 0.5), (3.25, 0.5, 0.5), (7.25, 0.5, 0.5)))

    chunked = point_select_leaf_items(
        points,
        bvh=bvh,
        maximum_candidates=4,
        query_batch_capacity=1,
    )
    vectorized = point_select_leaf_items(
        points,
        bvh=bvh,
        maximum_candidates=4,
        query_batch_capacity=8,
    )

    assert _candidate_sets(*chunked[:2]) == _candidate_sets(*vectorized[:2])
    assert jnp.all(chunked[2])
    assert jnp.array_equal(chunked[2], vectorized[2])


def test_packed_bvh_ray_queries_preserve_closest_intersection() -> None:
    lower = jnp.asarray(((0.0, -1.0, -1.0), (2.0, -1.0, -1.0)))
    upper = jnp.asarray(((1.0, 1.0, 1.0), (3.0, 1.0, 1.0)))
    bvh = prepare_bvh(lower, upper, policy=BVHBuildPolicy(leaf_size=1))
    origins = jnp.asarray(((-1.0, 0.0, 0.0), (1.5, 0.0, 0.0)))
    directions = jnp.asarray(((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)))

    indices, valid, complete = ray_select_leaf_items(
        origins,
        directions,
        bvh=bvh,
        maximum_candidates=2,
        query_batch_capacity=1,
    )

    assert _candidate_sets(indices, valid) == (frozenset((0, 1)), frozenset((1,)))
    assert jnp.all(complete)
    for kind in _KINDS:
        for count in (1, 7, 300):
            lower, upper = _random_boxes(count, count)
            bvh = prepare_bvh(
                lower, upper, policy=BVHBuildPolicy(kind, leaf_size=4), dtype=jnp.float64
            )

            leaf_items = np.asarray(bvh.leaf_items)
            assert leaf_items.shape[1] == 4
            assert np.array_equal(np.sort(leaf_items[leaf_items >= 0]), np.arange(count))
            left = np.asarray(bvh.left)
            right = np.asarray(bvh.right)
            node_min = np.asarray(bvh.bbox_min)
            node_max = np.asarray(bvh.bbox_max)
            for level in range(bvh.max_depth):
                nodes = np.arange(bvh.level_offsets[level], bvh.level_offsets[level + 1])
                parents = nodes[left[nodes] >= 0]
                children = np.concatenate((left[parents], right[parents]))
                assert np.all(children >= bvh.level_offsets[level + 1])
                assert np.all(children < bvh.level_offsets[level + 2])
                for child in (left[parents], right[parents]):
                    assert np.all(node_min[parents] <= node_min[child])
                    assert np.all(node_max[parents] >= node_max[child])
            leaf_nodes = np.asarray(bvh.leaf_node)
            for leaf, node in enumerate(leaf_nodes):
                items = leaf_items[leaf][leaf_items[leaf] >= 0]
                assert np.all(node_min[node] <= lower[items])
                assert np.all(node_max[node] >= upper[items])


def test_packed_bvh_leaf_items_form_complete_partition_within_depth_bound() -> None:
    lower = np.zeros((40, 2))
    upper = np.ones((40, 2))
    bvh = prepare_bvh(
        lower, upper, policy=BVHBuildPolicy(BVHBuildKind.MORTON, leaf_size=3)
    )

    leaf_items = np.asarray(bvh.leaf_items)
    assert np.array_equal(np.sort(leaf_items[leaf_items >= 0]), np.arange(40))
    # Identical codes split by sorted position, so the tree stays balanced.
    assert bvh.max_depth <= 6


def test_packed_bvh_nearest_item_matches_brute_force() -> None:
    lower = np.asarray(((0.1, 1.0 / 3.0), (0.7, 2.0 / 3.0)))
    upper = lower + np.asarray((1.0e-9, 0.2))
    bvh = prepare_bvh(lower, upper, dtype=jnp.float32)

    assert np.all(np.asarray(bvh.item_bbox_min, dtype=np.float64) <= lower)
    assert np.all(np.asarray(bvh.item_bbox_max, dtype=np.float64) >= upper)
    for kind in _KINDS:
        rng = np.random.default_rng(3)
        points = rng.random((200, 3))
        points[:20] = points[100:120]
        queries = np.concatenate((rng.random((30, 3)), points[105:107]))
        bvh = prepare_bvh(
            points, points, policy=BVHBuildPolicy(kind, leaf_size=8), dtype=jnp.float64
        )

        result = bvh_nearest_items(bvh, queries, k=3, query_batch_capacity=8)

        distance = np.sum((queries[:, None] - points[None]) ** 2, axis=-1)
        expected = np.stack(
            [np.lexsort((np.arange(points.shape[0]), row))[:3] for row in distance]
        )
        assert np.array_equal(np.asarray(result.items), expected)
        np.testing.assert_allclose(
            np.asarray(result.distance_squared), np.take_along_axis(distance, expected, 1)
        )
        assert np.asarray(result.items)[-2:, :2].tolist() == [[5, 105], [6, 106]]


def test_packed_bvh_bounded_nearest_query_returns_exact_reference() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0)))
    bvh = prepare_bvh(points, points, dtype=jnp.float64)

    result = bvh_nearest_items(bvh, np.asarray((0.9, 0.0)), k=3)

    assert np.asarray(result.items).tolist() == [1, 0, -1]
    assert np.isinf(np.asarray(result.distance_squared)[2])
    for kind in _KINDS:
        lower, upper = _random_boxes(5, 150, scale=0.02)
        policy = BVHBuildPolicy(kind, leaf_size=4)
        bvh = prepare_bvh(lower, upper, policy=policy, dtype=jnp.float64)
        rng = np.random.default_rng(6)
        moved_lower = lower * np.asarray((1.5, 0.5, 1.0)) + 0.1 * rng.standard_normal(
            lower.shape
        )
        moved_upper = moved_lower + (upper - lower)
        queries = rng.random((25, 3))

        refitted = refit_packed_bvh_bounds(bvh, moved_lower, moved_upper)
        rebuilt = prepare_bvh(moved_lower, moved_upper, policy=policy, dtype=jnp.float64)

        first = bvh_nearest_items(refitted, queries, k=2)
        second = bvh_nearest_items(rebuilt, queries, k=2)
        assert np.array_equal(np.asarray(first.items), np.asarray(second.items))
        np.testing.assert_allclose(
            np.asarray(first.distance_squared), np.asarray(second.distance_squared)
        )
        np.testing.assert_allclose(np.asarray(refitted.bbox_min[0]), moved_lower.min(0))
        gradient = jax.grad(
            lambda values: refit_packed_bvh_bounds(bvh, values, values + 0.02).bbox_min[
                0, 0
            ]
        )(jnp.asarray(moved_lower))
        expected = np.zeros_like(moved_lower)
        expected[np.argmin(moved_lower[:, 0]), 0] = 1.0
        np.testing.assert_allclose(np.asarray(gradient), expected)


def test_packed_bvh_overlap_pairs_match_brute_force() -> None:
    for kind in _KINDS:
        for touching in (False, True):
            first_lower, first_upper = _random_boxes(11, 120)
            second_lower, second_upper = _random_boxes(12, 90)
            # Exactly touching boxes separate the strict and touching predicates.
            second_lower[:10] = (
                first_upper[:10] * np.asarray((1.0, 0.0, 0.0))
                + np.asarray((0.0, 1.0, 1.0)) * first_lower[:10]
            )
            second_upper[:10] = second_lower[:10] + 0.05
            expected = _brute_pairs(
                first_lower, first_upper, second_lower, second_upper, touching
            )
            first = prepare_bvh(
                first_lower,
                first_upper,
                policy=BVHBuildPolicy(kind, leaf_size=4),
                dtype=jnp.float64,
            )
            second = prepare_bvh(
                second_lower,
                second_upper,
                policy=BVHBuildPolicy(kind, leaf_size=5),
                dtype=jnp.float64,
            )

            host = np.stack(
                bvh_overlap_pairs_host(first, second, include_touching=touching), axis=1
            )
            device = bvh_overlap_pairs(
                first,
                second,
                capacity=expected.shape[0] + 3,
                include_touching=touching,
                traversal_width=8,
            )

            assert np.array_equal(host, expected)
            count = int(device.count)
            assert count == expected.shape[0] and not bool(device.overflow)
            assert int(np.sum(np.asarray(device.valid))) == count
            assert np.array_equal(
                np.stack(
                    (
                        np.asarray(device.first_items)[:count],
                        np.asarray(device.second_items)[:count],
                    ),
                    axis=1,
                ),
                expected,
            )


def test_packed_bvh_overlap_checks_capacity_and_routes() -> None:
    lower, upper = _random_boxes(21, 60, scale=0.3)
    bvh = prepare_bvh(lower, upper, policy=BVHBuildPolicy(leaf_size=4))
    expected = _brute_pairs(lower, upper, lower, upper, False)

    result = bvh_overlap_pairs(bvh, bvh, capacity=5)

    assert bool(result.overflow)
    # Pair counts beyond int32 must not wrap.
    assert result.count.dtype == jnp.int64
    assert int(result.count) == expected.shape[0]
    retained = np.stack(
        (np.asarray(result.first_items)[:5], np.asarray(result.second_items)[:5]),
        axis=1,
    )
    assert {tuple(row) for row in retained} <= {tuple(row) for row in expected}
    lower = np.asarray(((0.0, 0.0), (1.0 + 1.0e-3, 0.0), (5.0, 5.0)))
    upper = lower + 1.0
    bvh = prepare_bvh(lower, upper, dtype=jnp.float64)

    strict = bvh_overlap_pairs_host(bvh, bvh)
    padded = bvh_overlap_pairs_host(
        bvh, bvh, include_touching=True, absolute_tolerance=2.0e-3
    )

    assert np.stack(strict, axis=1).tolist() == [[0, 0], [1, 1], [2, 2]]
    assert np.stack(padded, axis=1).tolist() == [[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]]
    with pytest.raises(ValueError, match="include_touching"):
        bvh_overlap_pairs_host(bvh, bvh, absolute_tolerance=1.0e-3)


@pytest.mark.parametrize("dimension", (1, 2, 3, 6))
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_device_median_matches_host(dimension: int, dtype: type[np.floating]) -> None:
    leaf_size = 4
    for capacity in (1, leaf_size, leaf_size + 1, 2 * leaf_size - 1, 19):
        points = (
            np.random.default_rng(capacity)
            .normal(size=(capacity, dimension))
            .astype(dtype)
        )
        points[::3] = 0
        layout = _MedianBVHLayout(capacity, leaf_size)
        # Finite boxes, not only points, exercise the longest-node-box split.
        upper = points + np.asarray(0.25, dtype=dtype)
        actual = _build_median_bvh(layout, jnp.asarray(points), jnp.asarray(upper))
        expected = prepare_bvh(
            points, upper, policy=BVHBuildPolicy(leaf_size=leaf_size), dtype=dtype
        )
        for name in (
            "left",
            "right",
            "leaf_id",
            "leaf_items",
            "leaf_node",
            "bbox_min",
            "bbox_max",
            "item_bbox_min",
            "item_bbox_max",
        ):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
        assert actual.max_depth == expected.max_depth
        assert actual.level_offsets == expected.level_offsets
        assert actual.bbox_min.dtype == dtype


def test_device_median_masks_and_invalid_items() -> None:
    points = jnp.asarray(
        ((0.0, 0.0), (1.0, 1.0), (jnp.nan, 0.0), (2.0, 2.0), (3.0, 3.0)),
        dtype=jnp.float64,
    )
    layout = _MedianBVHLayout(5, 3)
    mask = jnp.asarray((True, False, True, True, False), dtype=jnp.bool_)
    tree = _build_median_bvh(layout, points, points, active_mask=mask)
    items = np.asarray(tree.leaf_items)
    np.testing.assert_array_equal(np.sort(items[items >= 0]), [0, 3])
    assert np.all(np.diff((items >= 0).astype(np.int32), axis=1) <= 0)
    empty = _build_median_bvh(
        layout, points, points, active_mask=jnp.zeros(5, dtype=jnp.bool_)
    )
    np.testing.assert_array_equal(empty.leaf_items, -np.ones((2, 3), dtype=np.int32))
    assert np.all(np.isposinf(empty.bbox_min))
    assert np.all(np.isneginf(empty.bbox_max))


def test_existing_nearest_distance_jvp() -> None:
    points = jnp.asarray([[0.0], [1.0]], dtype=jnp.float64)
    tree = prepare_bvh(
        points, points, dtype=jnp.float64, policy=BVHBuildPolicy(leaf_size=1)
    )
    query = jnp.asarray([0.9], dtype=jnp.float64)
    _, tangent = jax.jvp(
        lambda value: bvh_nearest_items(tree, value, k=2).distance_squared,
        (query,),
        (jnp.ones_like(query),),
    )
    np.testing.assert_allclose(tangent, [-0.2, 1.8])


@pytest.mark.meshcore
@pytest.mark.skipif(
    not meshcore_available(), reason="native phydrax-meshcore library is not available"
)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("leaf_size", (1, 3, 8))
@pytest.mark.parametrize("dimension", (1, 2, 3))
def test_native_build_matches_host_topology(
    monkeypatch: pytest.MonkeyPatch, kind: BVHBuildKind, leaf_size: int, dimension: int
) -> None:
    import phydrax._bvh as bvh_module

    rng = np.random.default_rng(11)
    # Repeated boxes and coincident centers exercise every tie break.
    lower = np.concatenate(
        (
            rng.standard_normal((300, dimension)),
            np.repeat(rng.standard_normal((20, dimension)), 6, axis=0),
        )
    )
    upper = lower + rng.uniform(0.0, 0.2, lower.shape)
    policy = BVHBuildPolicy(kind=kind, leaf_size=leaf_size, sah_bins=7)
    native = prepare_bvh(lower, upper, policy=policy, dtype=jnp.float64)
    monkeypatch.setattr(bvh_module, "meshcore_available", lambda: False)
    host = prepare_bvh(lower, upper, policy=policy, dtype=jnp.float64)
    for name in (
        "bbox_min",
        "bbox_max",
        "left",
        "right",
        "leaf_id",
        "leaf_items",
        "leaf_node",
        "item_bbox_min",
        "item_bbox_max",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(native, name)), np.asarray(getattr(host, name))
        )
    assert native.level_offsets == host.level_offsets
    assert native.max_depth == host.max_depth


@pytest.mark.strict_jax
def test_refit_packed_bvh_bounds_float32_outward_rounding_parity() -> None:
    base_lo = np.asarray(((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)), dtype=np.float64)
    base_hi = np.asarray(((1.0, 1.0, 1.0), (3.0, 3.0, 3.0)), dtype=np.float64)
    policy = BVHBuildPolicy(BVHBuildKind.SAH, leaf_size=1)
    bvh32 = prepare_bvh(base_lo, base_hi, policy=policy, dtype=jnp.float32)

    lo64 = np.asarray(
        ((1.0 - 1.0e-8, 0.1, 1.0 / 3.0), (2.0 - 1.0e-8, -1.0e-8, 5.0 - 1.0e-7)),
        dtype=np.float64,
    )
    hi64 = np.asarray(
        ((1.0 + 1.0e-8, 0.1 + 1.0e-8, 1.0 / 3.0 + 1.0e-8), (2.0 + 1.0e-8, 1.0e-8, 5.0)),
        dtype=np.float64,
    )
    rebuilt = prepare_bvh(lo64, hi64, policy=policy, dtype=jnp.float32)
    refitted_host = refit_packed_bvh_bounds(bvh32, lo64, hi64)
    refitted_jit = jax.jit(lambda lo, hi: refit_packed_bvh_bounds(bvh32, lo, hi))(
        jnp.asarray(lo64), jnp.asarray(hi64)
    )

    for refitted in (refitted_host, refitted_jit):
        assert refitted.bbox_min.dtype == jnp.float32
        assert refitted.bbox_max.dtype == jnp.float32
        encloses = np.all(
            np.asarray(refitted.item_bbox_min, dtype=np.float64) <= lo64
        ) and np.all(np.asarray(refitted.item_bbox_max, dtype=np.float64) >= hi64)
        assert bool(encloses)
        np.testing.assert_array_equal(
            np.asarray(refitted.item_bbox_min), np.asarray(rebuilt.item_bbox_min)
        )
        np.testing.assert_array_equal(
            np.asarray(refitted.item_bbox_max), np.asarray(rebuilt.item_bbox_max)
        )
        np.testing.assert_array_equal(
            np.asarray(refitted.bbox_min[0]), np.asarray(rebuilt.bbox_min[0])
        )
        np.testing.assert_array_equal(
            np.asarray(refitted.bbox_max[0]), np.asarray(rebuilt.bbox_max[0])
        )

    # Differentiability is preserved through float64 -> float32 outward rounding.
    grad_lo = jax.grad(
        lambda lo: (
            refit_packed_bvh_bounds(bvh32, lo, jnp.asarray(hi64))
            .bbox_min[0, 0]
            .astype(jnp.float64)
        )
    )(jnp.asarray(lo64))
    np.testing.assert_allclose(np.asarray(grad_lo)[0, 0], 1.0, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(grad_lo)[1, 0], 0.0, atol=1.0e-12)

    # Host invalid bounds raise ValueError; device inverted bounds fail closed to NaN.
    with pytest.raises(ValueError, match="item_bbox_min"):
        refit_packed_bvh_bounds(bvh32, hi64, lo64)
    with pytest.raises(ValueError, match="finite"):
        bad_lo = lo64.copy()
        bad_lo[0, 0] = np.nan
        refit_packed_bvh_bounds(bvh32, bad_lo, hi64)
    inv_dev = jax.jit(lambda lo, hi: refit_packed_bvh_bounds(bvh32, lo, hi))(
        jnp.asarray(hi64), jnp.asarray(lo64)
    )
    assert bool(jnp.all(jnp.isnan(inv_dev.item_bbox_min)))
    assert bool(jnp.all(jnp.isnan(inv_dev.item_bbox_max)))
