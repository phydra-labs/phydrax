"""Bounded, phase-separated native reduction, indexing, and contraction workloads.

Run unchanged through each installed wheel. Host references use the identical
rounded inputs; their preparation and all readback remain outside warm timings.
The ordinary-sum accuracy gate deliberately exposes the older serial reducer.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_paired_alternating,
    measure_repeated,
    measure_synchronized,
)
from phydrax import config, ein
from phydrax._polynomial import ProductGraphPlan
from phydrax.sparse import EdgeRelation, route_reduce


_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    capacity: int
    function: Callable[..., Array]
    inputs: tuple[NDArray[Any], ...]
    reference: NDArray[Any]
    absolute_tolerance: float
    relative_tolerance: float
    expected_dtype: np.dtype[Any] = np.dtype(np.float32)


def _sum(values: Array) -> Array:
    return jnp.sum(values, dtype=jnp.float32)


def _scatter(values: Array, index: Array, update: Array) -> Array:
    return values.at[index].set(update, mode="drop")


def _gather(values: Array, indices: Array) -> Array:
    return jax.lax.map(lambda index: values[index], indices)


def _direct_gather(values: Array, indices: Array) -> Array:
    return values[indices]


def _contraction(left: Array, coefficients: Array, right: Array, weights: Array) -> Array:
    first = ein.contract("...ui,oij->...uoj", left, coefficients)
    second = ein.contract("...uoj,...vj->...uvo", first, right)
    return ein.contract("...uvo,...uv->...uo", second, weights)


def _searchsorted_ui64(haystack: Array, queries: Array) -> Array:
    return jnp.searchsorted(haystack, queries, side="left")


def _batched_searchsorted_i32(cumulative_counts: Array, slot_queries: Array) -> Array:
    return jax.vmap(
        lambda row, queries: jnp.searchsorted(row, queries, side="right"),
        in_axes=(0, None),
    )(cumulative_counts, slot_queries)


def _two_key_sort_f32_i64(
    dist_sq: Array, source_ids: Array, slots: Array, valid: Array
) -> Array:
    _, _, sorted_slots, sorted_valid = jax.lax.sort(
        (dist_sq, source_ids, slots, valid),
        dimension=1,
        num_keys=2,
        is_stable=True,
    )
    return jnp.where(sorted_valid, sorted_slots, -sorted_slots - 1)


def _fp32_mantissa_gemm(lhs: Array, rhs: Array) -> Array:
    return lhs @ rhs


def _reduce_max_min_f32(values: Array) -> Array:
    return jnp.stack((jnp.max(values), jnp.min(values)))


def _batched_heun_512(state: Array, rates: Array) -> Array:
    dt = jnp.asarray(np.float32(1.0 / 512.0), dtype=jnp.float32)
    half_dt = jnp.asarray(np.float32(0.5 / 512.0), dtype=jnp.float32)

    def step(_index: int, current: Array) -> Array:
        slope_start = -rates * current
        predicted = current + dt * slope_start
        slope_end = -rates * predicted
        return current + half_dt * (slope_start + slope_end)

    return jax.lax.fori_loop(0, 512, step, state)


def _searchsorted_ui64_case() -> Case:
    rng = np.random.default_rng(101)
    max_u64 = np.uint64((1 << 64) - 1)
    above_53 = np.uint64(1 << 54) + np.arange(128, dtype=np.uint64)
    above_53[10:15] = above_53[10]
    above_53[60:64] = above_53[60]
    below_sign = np.uint64((1 << 63) - 1024) + rng.integers(
        0, 1024, size=128, dtype=np.uint64
    )
    below_sign[0] = np.uint64((1 << 63) - 1)
    above_sign = np.uint64(1 << 63) + np.arange(128, dtype=np.uint64)
    above_sign[20:25] = above_sign[20]
    high_morton = rng.integers(np.uint64(1 << 63), max_u64, size=128, dtype=np.uint64)
    high_morton[0] = np.uint64(1)
    high_morton[-1] = max_u64
    haystack = np.sort(np.concatenate((above_53, below_sign, above_sign, high_morton)))

    exact_hits = haystack[rng.integers(0, haystack.shape[0], size=1152)]
    minus_one = np.maximum(
        haystack[rng.integers(0, haystack.shape[0], size=768)], np.uint64(1)
    ) - np.uint64(1)
    plus_one = np.minimum(
        haystack[rng.integers(0, haystack.shape[0], size=768)],
        np.uint64((1 << 64) - 2),
    ) + np.uint64(1)
    random_queries = rng.integers(np.uint64(0), max_u64, size=768, dtype=np.uint64)
    random_queries[:5] = np.asarray(
        [0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64
    )
    flat_queries = np.concatenate((exact_hits, minus_one, plus_one, random_queries))
    rng.shuffle(flat_queries)
    queries = flat_queries.reshape((128, 27))
    reference = np.searchsorted(haystack, queries, side="left").astype(np.int32)
    return Case(
        "searchsorted-ui64",
        512,
        _searchsorted_ui64,
        (haystack, queries),
        reference,
        0.0,
        0.0,
        expected_dtype=np.dtype(np.int32),
    )


def _batched_searchsorted_i32_case() -> Case:
    rng = np.random.default_rng(102)
    # Include zero-count stencil cells so repeated cumulative counts exercise side="right".
    cell_counts = rng.integers(0, 32, size=(128, 27), dtype=np.int32)
    cell_counts[rng.random(size=(128, 27)) < 0.3] = np.int32(0)
    cumulative_counts = np.cumsum(cell_counts, axis=1, dtype=np.int32)
    slot_queries = np.arange(512, dtype=np.int32)
    reference = np.stack(
        [np.searchsorted(row, slot_queries, side="right") for row in cumulative_counts],
        axis=0,
    ).astype(np.int32)
    return Case(
        "batched-searchsorted-i32",
        512,
        _batched_searchsorted_i32,
        (cumulative_counts, slot_queries),
        reference,
        0.0,
        0.0,
        expected_dtype=np.dtype(np.int32),
    )


def _two_key_sort_f32_i64_case() -> Case:
    rng = np.random.default_rng(103)
    rows, width = 128, 512
    dist_sq = rng.integers(-4, 12, size=(rows, width), dtype=np.int32).astype(
        np.float32
    ) * np.float32(0.25)
    zero_mask = dist_sq == np.float32(0.0)
    neg_zero_mask = zero_mask & (rng.random(size=(rows, width)) < 0.5)
    dist_sq[neg_zero_mask] = np.float32(-0.0)

    positive_ids = np.int64(1 << 55) + rng.integers(
        0, 64, size=(rows, width // 2), dtype=np.int64
    )
    negative_ids = -np.int64(1 << 56) + rng.integers(
        0, 64, size=(rows, width // 2), dtype=np.int64
    )
    source_ids = np.concatenate((positive_ids, negative_ids), axis=1)
    # Force explicit -0.0/+0.0 canonicalization, >2**53 tie-breaking, and stability checks.
    base_id = np.int64(1 << 55)
    dist_sq[:, :8] = np.asarray(
        [-0.0, 0.0, -0.0, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32
    )
    source_ids[:, :8] = np.asarray(
        [
            base_id + 5,
            base_id + 1,
            base_id + 3,
            base_id + 3,
            base_id + 9,
            base_id + 9,
            base_id + 8,
            base_id + 8,
        ],
        dtype=np.int64,
    )
    slots = np.broadcast_to(np.arange(width, dtype=np.int32), (rows, width)).copy()
    valid = rng.random(size=(rows, width)) > 0.15

    reference = np.empty((rows, width), dtype=np.int32)
    for row in range(rows):
        row_dist = dist_sq[row]
        row_ids = source_ids[row]
        order = sorted(
            range(width),
            key=lambda col: (
                0.0 if float(row_dist[col]) == 0.0 else float(row_dist[col]),
                int(row_ids[col]),
                col,
            ),
        )
        for out_col, src_col in enumerate(order):
            slot = slots[row, src_col]
            reference[row, out_col] = slot if valid[row, src_col] else -slot - 1

    return Case(
        "two-key-sort-f32-i64",
        width,
        _two_key_sort_f32_i64,
        (dist_sq, source_ids, slots, valid),
        reference,
        0.0,
        0.0,
        expected_dtype=np.dtype(np.int32),
    )


def _segmented_sum_fixture() -> tuple[
    EdgeRelation, NDArray[np.float32], NDArray[np.float64], NDArray[np.float32]
]:
    edge_count = 64
    receiver_count = 8
    channel_count = 8
    source_indices = np.arange(edge_count, dtype=np.int32) % receiver_count
    target_indices = np.arange(edge_count, dtype=np.int32) % receiver_count
    valid = np.ones((edge_count,), dtype=np.bool_)
    valid[56:] = False
    values = np.zeros((edge_count, channel_count), dtype=np.float32)
    for receiver in range(receiver_count):
        for channel in range(channel_count):
            first_small = 1.0 + 0.125 * channel + 0.015625 * receiver
            second_small = 0.25 * (receiver + 1) + 0.0625 * channel
            sequence = (
                1e8,
                first_small,
                -1e8,
                1e8,
                second_small,
                -1e8,
                0.5,
                1e7,
            )
            for slot, entry in enumerate(sequence):
                values[slot * receiver_count + receiver, channel] = np.float32(entry)
    relation = EdgeRelation(
        source_indices,
        target_indices,
        source_size=receiver_count,
        target_size=receiver_count,
        valid=valid,
    )
    reference_f64 = np.zeros((receiver_count, channel_count), dtype=np.float64)
    reference_det_f32 = np.zeros((receiver_count, channel_count), dtype=np.float32)
    for edge in range(edge_count):
        if valid[edge]:
            receiver = int(target_indices[edge])
            reference_f64[receiver] += values[edge].astype(np.float64)
            reference_det_f32[receiver] = (
                reference_det_f32[receiver] + values[edge]
            ).astype(np.float32)
    return relation, values, reference_f64, reference_det_f32


def _segmented_sum_compensated_case() -> Case:
    relation, values, reference_f64, _ = _segmented_sum_fixture()

    def reduce_compensated(edge_values: Array) -> Array:
        return route_reduce(
            relation, edge_values, reduction="sum", accumulation="compensated"
        )

    return Case(
        "segmented-sum-compensated",
        64,
        reduce_compensated,
        (values,),
        reference_f64,
        1e-6,
        0.0,
    )


def _monomial_map_case() -> Case:
    plan = ProductGraphPlan.total_degree(15, 2, include_constant=True, maximum_nodes=136)
    rng = np.random.default_rng(105)
    variables = rng.normal(scale=0.5, size=(4, 2, 15)).astype(np.float32)
    variables[0, 0, :] = np.float32(0.0)
    cotangents = rng.normal(scale=0.5, size=(4, 2, len(plan.terms))).astype(np.float32)

    def monomial_value_and_grad(inputs: Array, weights: Array) -> Array:
        def objective(values: Array) -> Array:
            return jnp.sum(plan.evaluate(values) * weights, dtype=jnp.float32)

        value, gradient = jax.value_and_grad(objective)(inputs)
        return jnp.concatenate((value.reshape((1,)), gradient.reshape((-1,))), axis=0)

    variables_f64 = variables.astype(np.float64)
    cotangents_f64 = cotangents.astype(np.float64)
    monomials_ref = np.ones((4, 2, len(plan.terms)), dtype=np.float64)
    grad_ref = np.zeros_like(variables_f64)
    for term_index, term in enumerate(plan.terms):
        if term:
            monomials_ref[:, :, term_index] = np.prod(
                variables_f64[:, :, list(term)], axis=-1
            )
        for position, variable in enumerate(term):
            remaining = term[:position] + term[position + 1 :]
            factor_product = (
                np.prod(variables_f64[:, :, list(remaining)], axis=-1)
                if remaining
                else np.ones((4, 2), dtype=np.float64)
            )
            grad_ref[:, :, variable] += cotangents_f64[:, :, term_index] * factor_product
    value_ref = np.sum(monomials_ref * cotangents_f64, dtype=np.float64)
    reference = np.concatenate(
        (np.asarray([value_ref], dtype=np.float64), grad_ref.reshape((-1,)))
    )
    return Case(
        "monomial-map",
        plan.node_count,
        monomial_value_and_grad,
        (variables, cotangents),
        reference,
        2e-6,
        1e-5,
    )


def _fp32_mantissa_gemm_case() -> Case:
    size = 64
    bits = np.empty((size, size), dtype=np.uint32)
    for row in range(size):
        for col in range(size):
            mantissa = (
                1 << row if row < 23 else ((row * 257 + col * 131 + 1) & 0x007FFFFF)
            )
            sign = 0x80000000 if ((row + col) % 2 == 1) else 0
            bits[row, col] = np.uint32(sign | 0x3F800000 | mantissa)
    lhs = bits.view(np.float32)
    permutation = np.random.default_rng(106).permutation(size)
    rhs = np.zeros((size, size), dtype=np.float32)
    rhs[permutation, np.arange(size)] = np.float32(1.0)
    reference = lhs[:, permutation].copy()
    return Case(
        "fp32-mantissa-gemm",
        size,
        _fp32_mantissa_gemm,
        (lhs, rhs),
        reference,
        0.0,
        0.0,
    )


def _reduce_max_f32_case() -> Case:
    size = 1_048_576
    rng = np.random.default_rng(106)
    values = rng.uniform(-10.0, 10.0, size=size).astype(np.float32)
    values[::65_536] = np.float32(-0.0)
    values[-1] = np.float32(-0.0)
    values[786_433] = np.float32(42.5)
    reference = np.asarray([np.max(values), np.min(values)], dtype=np.float32)
    return Case(
        "reduce-max-f32",
        size,
        _reduce_max_min_f32,
        (values,),
        reference,
        0.0,
        0.0,
        expected_dtype=np.dtype(np.float32),
    )


def _segment_sum_512x8_comp_case() -> Case:
    receiver_count = 512
    degree = 8
    edge_count = receiver_count * degree
    channel_count = 8
    target_indices = np.repeat(np.arange(receiver_count, dtype=np.int32), degree)
    offsets = np.tile(np.arange(degree, dtype=np.int32), receiver_count)
    source_indices = (target_indices + offsets) % np.int32(receiver_count)
    valid = np.ones((edge_count,), dtype=np.bool_)

    rng = np.random.default_rng(107)
    small = rng.uniform(0.25, 2.0, size=(receiver_count, 4, channel_count)).astype(
        np.float32
    )
    grouped = np.empty((receiver_count, degree, channel_count), dtype=np.float32)
    grouped[:, 0, :] = np.float32(1e8)
    grouped[:, 1, :] = small[:, 0, :]
    grouped[:, 2, :] = np.float32(-1e8)
    grouped[:, 3, :] = np.float32(1e8)
    grouped[:, 4, :] = small[:, 1, :]
    grouped[:, 5, :] = np.float32(-1e8)
    grouped[:, 6, :] = small[:, 2, :]
    grouped[:, 7, :] = small[:, 3, :]
    values = grouped.reshape((edge_count, channel_count))

    relation = EdgeRelation(
        source_indices,
        target_indices,
        source_size=receiver_count,
        target_size=receiver_count,
        valid=valid,
    )
    reference = np.zeros((receiver_count, channel_count), dtype=np.float64)
    np.add.at(reference, target_indices, values.astype(np.float64))

    def reduce_compensated(edge_values: Array) -> Array:
        return route_reduce(
            relation, edge_values, reduction="sum", accumulation="compensated"
        )

    return Case(
        "segment-sum-512x8-comp",
        edge_count,
        reduce_compensated,
        (values,),
        reference,
        1e-5,
        1e-6,
        expected_dtype=np.dtype(np.float32),
    )


def _batched_heun_512_case() -> Case:
    batch_size = 2048
    width = 128
    steps = 512
    dt = np.float32(1.0 / steps)
    rng = np.random.default_rng(108)
    state = rng.normal(size=(batch_size, width)).astype(np.float32)
    rates = rng.uniform(0.5, 2.0, size=(batch_size, width)).astype(np.float32)
    dt_f64 = np.float64(dt)
    rates_f64 = rates.astype(np.float64)
    step_factor = (
        np.float64(1.0) - rates_f64 * dt_f64 + np.float64(0.5) * (rates_f64 * dt_f64) ** 2
    )
    reference = state.astype(np.float64) * (step_factor**steps)
    return Case(
        "batched-heun-512",
        batch_size,
        _batched_heun_512,
        (state, rates),
        reference,
        1e-4,
        1e-4,
        expected_dtype=np.dtype(np.float32),
    )


def _cases() -> list[Case]:
    cases = []
    for size in (1024, 65536, 1_000_001):
        values = np.full(size, np.float32(1e-8), dtype=np.float32)
        values[0] = np.float32(1)
        reference = np.asarray(values.sum(dtype=np.float64))
        cases.append(Case("ordinary-sum", size, _sum, (values,), reference, 2e-6, 0.0))
    for size in (32, 128, 512):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(size, 8)).astype(np.float32)
        update = rng.normal(size=8).astype(np.float32)
        index = np.asarray(size // 2, dtype=np.int64)
        expected = values.copy()
        expected[size // 2] = update
        cases.append(
            Case(
                "single-window-scatter",
                size,
                _scatter,
                (values, index, update),
                expected,
                0.0,
                0.0,
            )
        )
        indices = rng.integers(0, size, size=size, dtype=np.int64)
        cases.append(
            Case(
                "ordered-map-gather",
                size,
                _gather,
                (values, indices),
                values[indices],
                0.0,
                0.0,
            )
        )
    for lanes in (8, 64, 256):
        rng = np.random.default_rng(42)
        shapes = ((lanes, 8, 3), (3, 3, 3), (lanes, 1, 3), (lanes, 8, 1))
        inputs = tuple(rng.normal(size=shape).astype(np.float32) for shape in shapes)
        left, coefficients, right, weights = (
            value.astype(np.float64) for value in inputs
        )
        reference = np.empty((lanes, 8, 3), dtype=np.float64)
        # Independent host formula: three fixed output-irrep components.
        for component in range(3):
            first = left @ coefficients[component]
            paired = np.sum(
                first[:, :, None, :] * right[:, None, :, :], axis=-1, dtype=np.float64
            )
            reference[:, :, component] = np.sum(
                paired * weights, axis=-1, dtype=np.float64
            )
        cases.append(
            Case("weighted-uvu", lanes, _contraction, inputs, reference, 2e-6, 2e-5)
        )
    cases.extend(
        (
            _searchsorted_ui64_case(),
            _batched_searchsorted_i32_case(),
            _two_key_sort_f32_i64_case(),
            _segmented_sum_compensated_case(),
            _monomial_map_case(),
            _fp32_mantissa_gemm_case(),
            _reduce_max_f32_case(),
            _segment_sum_512x8_comp_case(),
            _batched_heun_512_case(),
        )
    )
    return cases


def _evaluate_accuracy(
    host: NDArray[Any],
    reference: NDArray[Any],
    absolute_tolerance: float,
    relative_tolerance: float,
) -> tuple[float, float, bool]:
    if host.shape != reference.shape:
        raise RuntimeError(
            f"Scientific output shape {host.shape} does not match reference shape "
            f"{reference.shape}."
        )
    if np.issubdtype(host.dtype, np.integer) and np.issubdtype(
        reference.dtype, np.integer
    ):
        mismatches = host != reference
        if np.any(mismatches):
            error = float(
                max(
                    abs(int(left) - int(right))
                    for left, right in zip(
                        host[mismatches].tolist(),
                        reference[mismatches].tolist(),
                        strict=True,
                    )
                )
            )
            exact_match = False
        else:
            error = 0.0
            exact_match = True
        bound = absolute_tolerance + relative_tolerance * float(
            np.max(np.abs(reference.astype(np.float64)), initial=0.0)
        )
        passed = (
            exact_match
            if absolute_tolerance == 0.0 and relative_tolerance == 0.0
            else error <= bound
        )
        return error, bound, passed

    all_finite = bool(np.all(np.isfinite(host)))
    error = float(
        np.max(
            np.abs(host.astype(np.float64) - reference.astype(np.float64)), initial=0.0
        )
    )
    bound = absolute_tolerance + relative_tolerance * float(
        np.max(np.abs(reference.astype(np.float64)), initial=0.0)
    )
    if (
        absolute_tolerance == 0.0
        and relative_tolerance == 0.0
        and host.dtype == np.float32
        and reference.dtype == np.float32
    ):
        bit_equal = bool(np.array_equal(host.view(np.uint32), reference.view(np.uint32)))
        return error, bound, all_finite and error == 0.0 and bit_equal
    return error, bound, all_finite and error <= bound


def _verify_output_contract(output: Array, expected_dtype: np.dtype[Any]) -> set[Any]:
    devices = output.devices()
    if len(devices) != 1 or next(iter(devices)).platform != jax.default_backend():
        raise RuntimeError("Scientific output escaped the selected backend.")
    expected = jnp.dtype(expected_dtype)
    if output.dtype != expected:
        raise RuntimeError(
            f"Scientific output changed the declared {expected} dtype "
            f"(got {output.dtype})."
        )
    return devices


def _measure(case: Case, repeats: int) -> dict[str, Any]:
    inputs, transfer = measure_synchronized(
        lambda: tuple(jax.device_put(value) for value in case.inputs)
    )
    compiled, compilation = measure_lower_and_compile(
        lambda: jax.jit(case.function).lower(*inputs), lambda lowered: lowered.compile()
    )
    first, first_seconds = measure_synchronized(lambda: compiled(*inputs))
    output, warm = measure_repeated(lambda: compiled(*inputs), warmup=1, repeats=repeats)
    host, readback = measure_host(lambda: np.asarray(output))
    _, ready_wait = measure_synchronized(lambda: output)
    devices = _verify_output_contract(output, case.expected_dtype)
    if np.issubdtype(case.reference.dtype, np.integer) and output.dtype != jnp.dtype(
        case.reference.dtype
    ):
        raise RuntimeError(
            f"Integer output dtype {output.dtype} does not match reference dtype "
            f"{case.reference.dtype}."
        )
    error, bound, passed = _evaluate_accuracy(
        host,
        case.reference,
        case.absolute_tolerance,
        case.relative_tolerance,
    )
    digest = hashlib.sha256()
    for value in case.inputs:
        digest.update(str((value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes(order="C"))
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="native-compiled-executable",
        unavailable_reason="Backend did not expose compiler cost or memory analysis.",
    )
    return {
        "case": case.name,
        "capacity": case.capacity,
        "input_sha256": digest.hexdigest(),
        "dtype": str(output.dtype),
        "devices": sorted(str(device) for device in devices),
        "passed": passed,
        "accuracy": {
            "maximum_absolute_error": error,
            "absolute_error_bound": bound,
            "reference": "independent NumPy host calculation on identical rounded inputs",
        },
        "timing": {
            "input_transfer_and_sync_seconds": transfer,
            "lowering_seconds": compilation.lowering_seconds,
            "compilation_seconds": compilation.compilation_seconds,
            "first_execution_and_sync_seconds": first_seconds,
            "warm_synchronized": warm.to_seconds_dict(),
            "output_readback_seconds": readback,
            "ready_result_wait_seconds": ready_wait,
        },
        "compiler": asdict(evidence),
        "logical_bytes": {
            "inputs": logical_array_bytes(inputs),
            "outputs": logical_array_bytes(output),
            "retained": logical_array_bytes(
                (inputs, first, output, case.inputs, case.reference, host)
            ),
        },
        "values": host.tolist(),
    }


def _paired_gather_comparison(repeats: int) -> dict[str, Any]:
    size = 512
    rng = np.random.default_rng(42)
    values = rng.normal(size=(size, 8)).astype(np.float32)
    indices = rng.integers(0, size, size=size, dtype=np.int64)
    reference = values[indices]
    dev_values, dev_indices = jax.device_put(values), jax.device_put(indices)
    compiled_ordered = jax.jit(_gather).lower(dev_values, dev_indices).compile()
    compiled_direct = jax.jit(_direct_gather).lower(dev_values, dev_indices).compile()

    def validate(name: str, output: Array) -> None:
        _verify_output_contract(output, np.dtype(np.float32))
        host = np.asarray(output)
        error, bound, passed = _evaluate_accuracy(host, reference, 0.0, 0.0)
        if not passed:
            raise ValueError(
                f"Paired gather route {name!r} failed exact check "
                f"(error={error}, bound={bound})."
            )

    _, paired = measure_paired_alternating(
        (
            ("ordered-map-gather", lambda: compiled_ordered(dev_values, dev_indices)),
            ("direct-gather", lambda: compiled_direct(dev_values, dev_indices)),
        ),
        warmup=1,
        repeats=repeats,
        validator=validate,
    )
    return {
        "comparison": "ordered-map-gather-vs-direct-gather",
        "capacity": size,
        "routes": list(paired.distributions.keys()),
        "passed": True,
        "paired": paired.to_dict(unit="seconds"),
    }


def _paired_segmented_sum_comparison(repeats: int) -> dict[str, Any]:
    relation, values, reference_f64, reference_det_f32 = _segmented_sum_fixture()
    dev_values = jax.device_put(values)
    compiled_deterministic = (
        jax.jit(
            lambda edge_values: route_reduce(
                relation, edge_values, reduction="sum", accumulation="deterministic"
            )
        )
        .lower(dev_values)
        .compile()
    )
    compiled_compensated = (
        jax.jit(
            lambda edge_values: route_reduce(
                relation, edge_values, reduction="sum", accumulation="compensated"
            )
        )
        .lower(dev_values)
        .compile()
    )

    def validate(name: str, output: Array) -> None:
        _verify_output_contract(output, np.dtype(np.float32))
        host = np.asarray(output)
        if name == "compensated":
            error, bound, passed = _evaluate_accuracy(host, reference_f64, 1e-6, 0.0)
        elif name == "deterministic":
            error, bound, passed = _evaluate_accuracy(host, reference_det_f32, 0.0, 0.0)
        else:
            raise ValueError(f"Unexpected paired route name: {name!r}.")
        if not passed:
            raise ValueError(
                f"Paired segmented-sum route {name!r} failed accuracy gate "
                f"(error={error}, bound={bound})."
            )

    _, paired = measure_paired_alternating(
        (
            ("deterministic", lambda: compiled_deterministic(dev_values)),
            ("compensated", lambda: compiled_compensated(dev_values)),
        ),
        warmup=1,
        repeats=repeats,
        validator=validate,
    )
    return {
        "comparison": "segmented-sum-deterministic-vs-compensated",
        "capacity": 64,
        "routes": list(paired.distributions.keys()),
        "passed": True,
        "paired": paired.to_dict(unit="seconds"),
    }


def run(repeats: int, *, compare_paired: bool = False) -> dict[str, Any]:
    if repeats < 1 or repeats > 100:
        raise ValueError("repeats must be between 1 and 100.")
    if not config.x64_enabled():
        raise ValueError("Exact integer indexing requires x64 enabled.")
    cases, preparation = measure_host(_cases)
    records = [_measure(case, repeats) for case in cases]
    report: dict[str, Any] = {
        "identity": capture_benchmark_identity(
            _ROOT, Path(__file__), records[0].keys()
        ).to_dict(),
        "environment": capture_environment().to_dict(),
        "host_input_and_reference_preparation_seconds": preparation,
        "scope": "Fixed bounded capacities; no CPU numerical fallback. Unknown compiler memory remains unknown.",
        "records": records,
        "passed": all(record["passed"] for record in records),
    }
    if compare_paired:
        paired_comparisons = [
            _paired_gather_comparison(repeats),
            _paired_segmented_sum_comparison(repeats),
        ]
        report["paired_comparisons"] = paired_comparisons
        report["passed"] = report["passed"] and all(
            comparison["passed"] for comparison in paired_comparisons
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compare-paired",
        action="store_true",
        help="Run alternating-order paired comparisons alongside individual micro cases.",
    )
    arguments = parser.parse_args()
    report = run(arguments.repeats, compare_paired=arguments.compare_paired)
    write_json_atomic(arguments.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
