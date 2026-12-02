#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import numpy as np

from phydrax.geometry import (
    build_host_aabb_overlap_bvh,
    OverlapSearchStatus,
    OverlapTolerance,
    query_host_aabb_overlaps,
)


def _query(index: Any, lower: Any, upper: Any, **kwargs: Any) -> Any:
    return query_host_aabb_overlaps(
        index,
        np.asarray(lower, dtype=np.float64),
        np.asarray(upper, dtype=np.float64),
        **kwargs,
    )


def test_identity_and_containment_emit_source_and_target_ids() -> None:
    index = build_host_aabb_overlap_bvh(
        [[0.0, 0.0], [3.0, 3.0]],
        [[2.0, 2.0], [4.0, 4.0]],
        target_global_ids=[20, 10],
        target_local_ids=[7, 3],
    )
    assert index.target_global_ids.tolist() == [10, 20]
    assert index.target_local_ids.tolist() == [3, 7]
    result = _query(
        index,
        [[0.5, 0.5], [10.0, 10.0]],
        [[1.5, 1.5], [11.0, 11.0]],
        source_global_ids=[101, 102],
        source_local_ids=[5, 2],
    )
    assert result.status is OverlapSearchStatus.SUCCESS
    assert result.candidate_count == 1
    assert result.source_global_ids.tolist() == [101]
    assert result.target_global_ids.tolist() == [20]
    assert result.source_local_ids.tolist() == [5]
    assert result.target_local_ids.tolist() == [7]
    assert result.content_identity
    assert result.valid
    assert result.pairs.tolist() == [[5, 7]]
    (candidate,) = result.candidates
    assert (candidate.source_global_id, candidate.target_global_id) == (101, 20)
    assert (candidate.source_local_id, candidate.target_local_id) == (5, 7)


def test_touching_boxes_are_excluded_unless_zero_measure_is_requested() -> None:
    index = build_host_aabb_overlap_bvh([[0.0, 0.0]], [[1.0, 1.0]], target_global_ids=[4])
    lower = [[1.0, 0.0]]
    upper = [[2.0, 1.0]]
    excluded = _query(index, lower, upper)
    included = _query(index, lower, upper, include_zero_measure=True)
    assert excluded.candidate_count == 0
    assert included.candidate_count == 1
    assert excluded.content_identity != included.content_identity


def test_candidates_are_stably_sorted_and_permutation_invariant() -> None:
    index_a = build_host_aabb_overlap_bvh(
        [[0.0, 0.0], [0.0, 0.0]],
        [[3.0, 3.0], [2.0, 2.0]],
        target_global_ids=[30, 10],
        target_local_ids=[1, 8],
    )
    index_b = build_host_aabb_overlap_bvh(
        [[0.0, 0.0], [0.0, 0.0]],
        [[2.0, 2.0], [3.0, 3.0]],
        target_global_ids=[10, 30],
        target_local_ids=[8, 1],
    )
    lower = [[0.0, 0.0], [1.0, 1.0]]
    upper = [[1.5, 1.5], [2.5, 2.5]]
    kwargs = {"source_global_ids": [20, 5], "source_local_ids": [9, 2]}
    first = _query(index_a, lower, upper, **kwargs)
    second = _query(index_b, lower, upper, **kwargs)
    assert first.status is second.status is OverlapSearchStatus.SUCCESS
    expected = [(5, 10), (5, 30), (20, 10), (20, 30)]
    assert list(zip(first.source_global_ids, first.target_global_ids)) == expected
    assert np.array_equal(first.source_global_ids, second.source_global_ids)
    assert np.array_equal(first.target_global_ids, second.target_global_ids)
    assert first.content_identity == second.content_identity


def test_bvh_overlap_malformed_inputs_and_tolerance() -> None:
    index = build_host_aabb_overlap_bvh(
        [[0.0, 0.0]], [[1.0, 1.0]], target_global_ids=[1], absolute_tolerance=1e-10
    )
    result = _query(index, [[1.0 - 5e-12, 0.0]], [[2.0, 1.0]], source_global_ids=[2])
    assert result.candidate_count == 1

    tolerant_index = build_host_aabb_overlap_bvh(
        [[0.0, 0.0]],
        [[1.0, 1.0]],
        target_global_ids=[1],
        tolerance=OverlapTolerance(absolute=1e-8),
    )
    touching = _query(
        tolerant_index,
        [[1.0 + 5e-9, 0.0]],
        [[2.0, 1.0]],
        source_global_ids=[2],
        include_zero_measure=True,
    )
    assert touching.candidate_count == 1

    invalid_index = build_host_aabb_overlap_bvh(
        [[0.0, np.nan]], [[1.0, 1.0]], target_global_ids=[1]
    )
    assert invalid_index.status is OverlapSearchStatus.INVALID_BOUNDS
    invalid_index_result = _query(invalid_index, [[0.0, 0.0]], [[1.0, 1.0]])
    assert invalid_index_result.status is OverlapSearchStatus.INVALID_BOUNDS
    assert invalid_index_result.candidate_count == 0
    assert invalid_index_result.message == invalid_index.message

    malformed_query = _query(
        index,
        [[0.0, 0.0], [0.0, 0.0]],
        [[1.0, 1.0]],
        source_global_ids=[2, 3],
    )
    assert malformed_query.status is OverlapSearchStatus.INVALID_BOUNDS
    assert malformed_query.candidate_count == 0
    assert malformed_query.message
    assert malformed_query.source_global_ids.size == 0
    assert malformed_query.target_global_ids.size == 0
    assert malformed_query.source_local_ids.size == 0
    assert malformed_query.target_local_ids.size == 0


def test_repeated_queries_are_deterministic() -> None:
    index = build_host_aabb_overlap_bvh(
        [[-1.0, -1.0], [0.0, 0.0]],
        [[2.0, 2.0], [3.0, 3.0]],
        target_global_ids=[9, 3],
    )
    first = _query(index, [[0.5, 0.5]], [[2.5, 2.5]], source_global_ids=[77])
    second = _query(index, [[0.5, 0.5]], [[2.5, 2.5]], source_global_ids=[77])
    assert first.status is second.status is OverlapSearchStatus.SUCCESS
    assert first.content_identity == second.content_identity
    assert np.array_equal(first.source_global_ids, second.source_global_ids)
    assert np.array_equal(first.target_global_ids, second.target_global_ids)


def test_every_brute_force_candidate_is_returned_in_canonical_order() -> None:
    rng = np.random.default_rng(4)
    target_lower = np.round(rng.random((150, 3)) * 8.0) / 8.0
    target_upper = target_lower + np.round(rng.random((150, 3)) * 2.0) / 8.0 + 0.125
    source_lower = np.round(rng.random((120, 3)) * 8.0) / 8.0
    source_upper = source_lower + np.round(rng.random((120, 3)) * 2.0) / 8.0 + 0.125
    target_ids = rng.permutation(150) * 3 + 1
    source_ids = rng.permutation(120) * 5 + 2
    index = build_host_aabb_overlap_bvh(
        target_lower, target_upper, target_global_ids=target_ids, absolute_tolerance=1e-9
    )
    extent = np.minimum(source_upper[:, None], target_upper[None]) - np.maximum(
        source_lower[:, None], target_lower[None]
    )
    for zero_measure in (False, True):
        hit = np.all(extent >= -1e-9 if zero_measure else extent > 0.0, axis=-1)
        source, target = np.nonzero(hit)
        expected = sorted(zip(source_ids[source], target_ids[target], strict=True))
        result = _query(
            index,
            source_lower,
            source_upper,
            source_global_ids=source_ids,
            include_zero_measure=zero_measure,
        )
        assert result.status is OverlapSearchStatus.SUCCESS
        observed = list(
            zip(result.source_global_ids, result.target_global_ids, strict=True)
        )
        assert observed == expected
        assert result.candidate_count == len(expected)
