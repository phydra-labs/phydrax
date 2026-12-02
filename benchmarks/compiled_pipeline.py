#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for compiled multi-stage execution pipelines.

Measures scaling over stage count and per-stage buffer size for
:class:`phydrax.execution.CompiledPipelinePlan`, separating:

1. Standalone affine-cost block planning before layout padding via
   :func:`phydrax.execution.plan_execution_block_size`.
2. Five-tier static arena layout of the admitted capacity via
   :func:`phydrax.execution.resolve_pipeline_buffer_plan`.
3. Pipeline admission, port copy-mode negotiation (``zero-copy`` vs
   ``staged-copy``), and warmup via
   :func:`phydrax.execution.prepare_compiled_pipeline`.
4. Stage-kernel and composed-chain JAX lowering, XLA compilation, compiler
   memory/cost analysis, and logical retained bytes.
5. Warmed steady-state execution of
   :func:`phydrax.execution.execute_compiled_pipeline` comparing negotiated
   ``zero-copy`` vs ``staged-copy`` edges with parity and
   :class:`~phydrax.execution.PipelineStepEvidence` verification.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._memory import fitted_scaling_exponent, host_allocation_peak
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_paired_alternating,
    measure_repeated,
)
from phydrax.execution import (
    BlockSizingObjective,
    BufferAddressContract,
    CompiledPipelinePlan,
    execute_compiled_pipeline,
    PIPELINE_ARENA_TIERS,
    PipelineStageSpec,
    PipelineStepEvidence,
    plan_execution_block_size,
    prepare_compiled_pipeline,
    resolve_pipeline_buffer_plan,
    ResourceRequest,
)


_DEFAULT_CANDIDATE_BLOCK_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the compiled pipeline benchmark."""

    stage_counts: tuple[int, ...]
    buffer_elements: tuple[int, ...]
    alignment_bytes: int
    candidate_block_sizes: tuple[int, ...]
    seed: int
    smoke: bool
    warmup: int
    repeats: int
    output_json: Path | None


def _compiler_record(compiled: _CompiledExecutable) -> dict[str, Any]:
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    return {
        "flops": evidence.flops,
        "bytes_accessed": evidence.bytes_accessed,
        "argument_bytes": evidence.argument_bytes,
        "output_bytes": evidence.output_bytes,
        "temporary_bytes": evidence.temporary_bytes,
        "generated_code_bytes": evidence.generated_code_bytes,
        "estimated_device_memory_bytes": evidence.estimated_device_memory_bytes,
        "unavailable_reason": evidence.unavailable_reason,
    }


def _affine_stage_kernel(x: Array, params: tuple[Array, Array]) -> Array:
    scale, bias = params
    return jnp.tanh(x * scale + bias) + jnp.asarray(0.25, dtype=x.dtype) * x


def _make_sequential_plan(
    stage_count: int,
    buffer_bytes: int,
    *,
    tag: str,
    staged_copy_edges: bool,
    stage_fn: Callable[[Any, Any], Any],
    alignment_bytes: int,
    candidate_block_sizes: tuple[int, ...],
    resources: ResourceRequest,
) -> CompiledPipelinePlan:
    output_contract = BufferAddressContract(
        provides_fixed_address=not staged_copy_edges,
        requires_fixed_address=False,
        alignment_bytes=alignment_bytes,
        memory_space="device",
    )
    input_contract = BufferAddressContract(
        provides_fixed_address=False,
        requires_fixed_address=True,
        alignment_bytes=alignment_bytes,
        memory_space="device",
    )
    stages = tuple(
        PipelineStageSpec(
            f"stage_{idx}",
            input_contract=input_contract,
            output_contract=output_contract,
            static_descriptor_bytes=128,
            dynamic_descriptor_bytes=64,
            device_tensor_bytes=buffer_bytes,
            estimated_latency_ns=5_000,
            per_item_device_bytes=max(64, buffer_bytes // 8),
            per_item_host_bytes=32,
            per_item_latency_ns=500,
            fn=stage_fn,
        )
        for idx in range(stage_count)
    )
    return CompiledPipelinePlan.sequential(
        f"pipeline_{tag}_s{stage_count}_b{buffer_bytes}",
        stages,
        execution_mode="eager-jax",
        default_alignment_bytes=alignment_bytes,
        block_size=1,
        resources=resources,
        candidate_block_sizes=candidate_block_sizes,
    )


def _measure_composed_chain_compile(
    stage_count: int,
    x: Array,
    scales: Array,
    biases: Array,
    *,
    explicit_stage_copy: bool,
    warmup: int,
    repeats: int,
) -> tuple[Array, dict[str, Any]]:
    def _chain(inp: Array, s_vec: Array, b_vec: Array) -> Array:
        cur = inp
        for idx in range(stage_count):
            cur = _affine_stage_kernel(cur, (s_vec[idx], b_vec[idx]))
            if explicit_stage_copy and idx + 1 < stage_count:
                cur = jnp.array(cur, copy=True)
        return cur

    jitted = jax.jit(_chain)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(x, scales, biases),
        lambda lowered: lowered.compile(),
    )
    out, execution = measure_repeated(
        lambda: compiled(x, scales, biases),
        warmup=warmup,
        repeats=repeats,
    )
    return out, {
        "explicit_stage_copy": explicit_stage_copy,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "input_logical_bytes": logical_array_bytes((x, scales, biases)),
        "output_logical_bytes": logical_array_bytes(out),
        "compiler": _compiler_record(compiled),
    }


def _benchmark_cell(
    stage_count: int,
    buffer_elements: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    buffer_bytes = buffer_elements * np.dtype(np.float64).itemsize
    rng = np.random.default_rng(config.seed + 97 * stage_count + buffer_elements)
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(buffer_elements,)), dtype=jnp.float64)
    scales_host = rng.uniform(0.85, 1.15, size=(stage_count,))
    biases_host = rng.uniform(-0.1, 0.1, size=(stage_count,))
    scales = jnp.asarray(scales_host, dtype=jnp.float64)
    biases = jnp.asarray(biases_host, dtype=jnp.float64)
    dynamic_params: dict[str, tuple[Array, Array]] = {
        f"stage_{idx}": (
            jnp.asarray(scales_host[idx], dtype=jnp.float64),
            jnp.asarray(biases_host[idx], dtype=jnp.float64),
        )
        for idx in range(stage_count)
    }

    # Pre-compile the per-stage kernel separately to isolate lowering/compilation cost.
    jitted_stage = jax.jit(_affine_stage_kernel)
    sample_params = dynamic_params["stage_0"]
    compiled_stage, stage_compilation = measure_lower_and_compile(
        lambda: jitted_stage.lower(x, sample_params),
        lambda lowered: lowered.compile(),
    )

    def _run_compiled_stage(arr: Any, params: Any) -> Any:
        return compiled_stage(arr, params)

    # Size budget so block sizing admits a non-trivial mid-range candidate cleanly.
    target_block = min(16, max(config.candidate_block_sizes))
    per_item_dev = max(64, buffer_bytes // 8)
    est_dev_at_target = stage_count * (
        128 + 64 + buffer_bytes + per_item_dev * target_block
    )
    # Keep the target capacity feasible even with high requested alignment.
    padding = config.alignment_bytes * stage_count
    max_device_bytes = est_dev_at_target * 5 // 4 + 3 * padding
    max_host_bytes = stage_count * (128 + 64 + 32 * target_block) * 2 + 2 * padding
    resources = ResourceRequest(
        cpu_cores=4,
        memory_bytes=max_device_bytes + max_host_bytes,
        maximum_device_bytes=max_device_bytes,
        maximum_host_bytes=max_host_bytes,
        maximum_step_latency_ns=50_000_000,
    )

    zero_plan = _make_sequential_plan(
        stage_count,
        buffer_bytes,
        tag="zero_copy",
        staged_copy_edges=False,
        stage_fn=_run_compiled_stage,
        alignment_bytes=config.alignment_bytes,
        candidate_block_sizes=config.candidate_block_sizes,
        resources=resources,
    )
    staged_plan = _make_sequential_plan(
        stage_count,
        buffer_bytes,
        tag="staged_copy",
        staged_copy_edges=True,
        stage_fn=_run_compiled_stage,
        alignment_bytes=config.alignment_bytes,
        candidate_block_sizes=config.candidate_block_sizes,
        resources=resources,
    )

    # 1. Pre-allocation block-size planning phase.
    stage_models = tuple(stage.to_resource_model() for stage in zero_plan.stages)
    objective = BlockSizingObjective(config.candidate_block_sizes, stage_models)
    (block_plan, block_plan_peak_bytes), block_plan_seconds = measure_host(
        lambda: host_allocation_peak(
            lambda: plan_execution_block_size(resources, objective)
        )
    )

    # Pipeline admission, port negotiation, layout, and warmup.
    zero_prepared, zero_prepare_seconds = measure_host(
        lambda: prepare_compiled_pipeline(
            zero_plan, warmup_inputs={"stage_0": x}, warmup_params=dynamic_params
        )
    )
    staged_prepared, staged_prepare_seconds = measure_host(
        lambda: prepare_compiled_pipeline(
            staged_plan, warmup_inputs={"stage_0": x}, warmup_params=dynamic_params
        )
    )

    admitted = zero_prepared.block_sizing_plan
    if admitted is None or admitted.block_size != staged_prepared.admitted_block_size:
        raise RuntimeError("Compared pipelines must admit the same block size.")

    requirements = tuple(
        req
        for stage in zero_plan.stages
        for req in stage.buffer_requirements(admitted.block_size)
    )
    (arena_plan, arena_peak_bytes), arena_plan_seconds = measure_host(
        lambda: host_allocation_peak(
            lambda: resolve_pipeline_buffer_plan(
                requirements, default_alignment_bytes=config.alignment_bytes
            )
        )
    )

    # 4. Warmed steady-state execute_compiled_pipeline: zero-copy vs staged-copy.
    zero_step_counter = [0]

    def _exec_zero() -> tuple[dict[str, Any], PipelineStepEvidence]:
        zero_step_counter[0] += 1
        return execute_compiled_pipeline(
            zero_prepared,
            {"stage_0": x},
            dynamic_params=dynamic_params,
            step_index=zero_step_counter[0],
        )

    staged_step_counter = [0]

    def _exec_staged() -> tuple[dict[str, Any], PipelineStepEvidence]:
        staged_step_counter[0] += 1
        return execute_compiled_pipeline(
            staged_prepared,
            {"stage_0": x},
            dynamic_params=dynamic_params,
            step_index=staged_step_counter[0],
        )

    sink_stage = f"stage_{stage_count - 1}"
    expected = np.asarray(x)
    for scale, bias in zip(scales_host, biases_host, strict=True):
        expected = np.tanh(expected * scale + bias) + 0.25 * expected

    def validate(name: str, result: tuple[dict[str, Any], PipelineStepEvidence]) -> None:
        outputs, evidence = result
        zero_edges = stage_count - 1 if name == "zero_copy" else 0
        if (evidence.zero_copy_edge_count, evidence.staged_copy_edge_count) != (
            zero_edges,
            stage_count - 1 - zero_edges,
        ):
            raise RuntimeError(f"Incorrect runtime copy evidence for {name}.")
        np.testing.assert_allclose(
            np.asarray(outputs[sink_stage]), expected, rtol=1e-12, atol=1e-12
        )

    outputs, paired = measure_paired_alternating(
        (("zero_copy", _exec_zero), ("staged_copy", _exec_staged)),
        warmup=config.warmup,
        repeats=config.repeats,
        validator=validate,
    )
    zero_outputs, zero_evidence = outputs["zero_copy"]
    staged_outputs, staged_evidence = outputs["staged_copy"]
    zero_exec = paired.distributions["zero_copy"]
    staged_exec = paired.distributions["staged_copy"]

    # 5. Whole-chain XLA lowering/compilation/compiler memory evidence for both modes.
    chain_zero_out, chain_zero_record = _measure_composed_chain_compile(
        stage_count,
        x,
        scales,
        biases,
        explicit_stage_copy=False,
        warmup=config.warmup,
        repeats=config.repeats,
    )
    chain_staged_out, chain_staged_record = _measure_composed_chain_compile(
        stage_count,
        x,
        scales,
        biases,
        explicit_stage_copy=True,
        warmup=config.warmup,
        repeats=config.repeats,
    )

    zero_sink = np.asarray(zero_outputs[sink_stage], dtype=np.float64)
    staged_sink = np.asarray(staged_outputs[sink_stage], dtype=np.float64)
    chain_zero_np = np.asarray(chain_zero_out, dtype=np.float64)
    chain_staged_np = np.asarray(chain_staged_out, dtype=np.float64)
    np.testing.assert_allclose(chain_zero_np, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(chain_staged_np, expected, rtol=1e-12, atol=1e-12)

    zero_med_ms = zero_exec.to_milliseconds_dict()["median_ms"]
    staged_med_ms = staged_exec.to_milliseconds_dict()["median_ms"]
    total_edge_bytes = (stage_count - 1) * buffer_bytes

    return {
        "stage_count": stage_count,
        "edge_count": stage_count - 1,
        "buffer_elements": buffer_elements,
        "buffer_bytes": buffer_bytes,
        "total_interstage_bytes": total_edge_bytes,
        "alignment_bytes": config.alignment_bytes,
        "preallocation_block_sizing": {
            "host_seconds": block_plan_seconds,
            "host_allocation_peak_bytes": block_plan_peak_bytes,
            "affine_model_block_size": block_plan.block_size,
            "admitted_block_size": admitted.block_size,
            "admitted_total_device_bytes": admitted.total_device_bytes,
            "admitted_total_host_bytes": admitted.total_host_bytes,
            "total_device_bytes": block_plan.total_device_bytes,
            "total_host_bytes": block_plan.total_host_bytes,
            "estimated_step_latency_ns": block_plan.estimated_step_latency_ns,
            "rejected_candidate_count": len(block_plan.rejected_candidates),
            "plan_id": block_plan.plan_id,
        },
        "five_tier_arena_layout": {
            "host_seconds": arena_plan_seconds,
            "host_allocation_peak_bytes": arena_peak_bytes,
            "slice_count": len(arena_plan.slices),
            "tier_bytes": {
                tier: arena_plan.tier_size(tier) for tier in PIPELINE_ARENA_TIERS
            },
            "dynamic_descriptor_capacity_bytes": arena_plan.dynamic_upload_bytes,
            "total_host_bytes": arena_plan.total_host_bytes,
            "total_device_bytes": arena_plan.total_device_bytes,
            "plan_id": arena_plan.plan_id,
        },
        "stage_kernel_compile": {
            "lowering_seconds": stage_compilation.lowering_seconds,
            "compilation_seconds": stage_compilation.compilation_seconds,
            "compiler": _compiler_record(compiled_stage),
        },
        "paired_execution": paired.to_dict(unit="milliseconds"),
        "pipeline_routes": {
            "zero_copy": {
                "prepared_id": zero_prepared.prepared_id,
                "host_prepare_seconds": zero_prepare_seconds,
                "zero_copy_edge_count": zero_prepared.zero_copy_edge_count,
                "staged_copy_edge_count": zero_prepared.staged_copy_edge_count,
                "execution": zero_exec.to_milliseconds_dict(),
                "last_step_status": zero_evidence.status,
                "last_step_overrun": zero_evidence.overrun,
                "dynamic_upload_bytes": zero_evidence.dynamic_upload_bytes,
                "input_logical_bytes": logical_array_bytes((x, dynamic_params)),
                "output_logical_bytes": logical_array_bytes(zero_outputs),
                "composed_xla_chain": chain_zero_record,
            },
            "staged_copy": {
                "prepared_id": staged_prepared.prepared_id,
                "host_prepare_seconds": staged_prepare_seconds,
                "zero_copy_edge_count": staged_prepared.zero_copy_edge_count,
                "staged_copy_edge_count": staged_prepared.staged_copy_edge_count,
                "execution": staged_exec.to_milliseconds_dict(),
                "last_step_status": staged_evidence.status,
                "last_step_overrun": staged_evidence.overrun,
                "dynamic_upload_bytes": staged_evidence.dynamic_upload_bytes,
                "input_logical_bytes": logical_array_bytes((x, dynamic_params)),
                "output_logical_bytes": logical_array_bytes(staged_outputs),
                "composed_xla_chain": chain_staged_record,
            },
        },
        "zero_copy_over_staged_speedup": (
            None
            if zero_med_ms is None or staged_med_ms is None or zero_med_ms <= 0.0
            else staged_med_ms / zero_med_ms
        ),
        "diagnostics": {
            "all_finite": bool(
                np.all(np.isfinite(zero_sink)) and np.all(np.isfinite(staged_sink))
            ),
            "zero_vs_staged_max_abs_diff": float(np.max(np.abs(zero_sink - staged_sink))),
            "pipeline_vs_composed_chain_max_abs_diff": float(
                np.max(np.abs(zero_sink - chain_zero_np))
            ),
            "composed_zero_vs_staged_max_abs_diff": float(
                np.max(np.abs(chain_zero_np - chain_staged_np))
            ),
            "zero_copy_negotiation_exact": (
                zero_prepared.zero_copy_edge_count == stage_count - 1
                and zero_prepared.staged_copy_edge_count == 0
            ),
            "staged_copy_negotiation_exact": (
                staged_prepared.staged_copy_edge_count == stage_count - 1
                and staged_prepared.zero_copy_edge_count == 0
            ),
        },
    }


def _capacity_scaling_summary(
    records: list[dict[str, Any]],
    config: BenchmarkConfig,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if len(config.buffer_elements) >= 2:
        largest_stages = max(config.stage_counts)
        subset = sorted(
            (r for r in records if r["stage_count"] == largest_stages),
            key=lambda item: int(item["buffer_bytes"]),
        )
        buf_bytes = [int(r["buffer_bytes"]) for r in subset]
        arena_dev = [
            int(r["five_tier_arena_layout"]["total_device_bytes"]) for r in subset
        ]
        if len(buf_bytes) >= 2 and all(v > 0 for v in arena_dev):
            summary["at_stage_count"] = largest_stages
            summary["arena_device_bytes_exponent_vs_buffer_bytes"] = (
                fitted_scaling_exponent(buf_bytes, arena_dev)
            )
    if len(config.stage_counts) >= 2:
        largest_buf = max(config.buffer_elements)
        subset_s = sorted(
            (r for r in records if r["buffer_elements"] == largest_buf),
            key=lambda item: int(item["stage_count"]),
        )
        stages = [int(r["stage_count"]) for r in subset_s]
        arena_dev_s = [
            int(r["five_tier_arena_layout"]["total_device_bytes"]) for r in subset_s
        ]
        if len(stages) >= 2 and all(v > 0 for v in arena_dev_s):
            summary["at_buffer_elements"] = largest_buf
            summary["arena_device_bytes_exponent_vs_stage_count"] = (
                fitted_scaling_exponent(stages, arena_dev_s)
            )
    return summary


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal single-capacity smoke sweep (2 stages, 1024 float64 elements).",
    )
    parser.add_argument(
        "--stage-counts",
        type=int,
        nargs="+",
        default=None,
        help="Pipeline stage counts (default: 2 for --smoke, else 2 4 8 16).",
    )
    parser.add_argument(
        "--buffer-elements",
        type=int,
        nargs="+",
        default=None,
        help="Per-stage float64 buffer lengths (default: 1024 for --smoke, else 1024 16384 262144).",
    )
    parser.add_argument("--alignment-bytes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    stage_counts = (
        ((2,) if args.smoke else (2, 4, 8, 16))
        if args.stage_counts is None
        else tuple(args.stage_counts)
    )
    buffer_elements = (
        ((1024,) if args.smoke else (1024, 16384, 262144))
        if args.buffer_elements is None
        else tuple(args.buffer_elements)
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not stage_counts or any(s < 2 for s in stage_counts):
        raise ValueError("stage_counts must contain integers >= 2.")
    if not buffer_elements or any(n < 16 for n in buffer_elements):
        raise ValueError("buffer_elements must contain integers >= 16.")
    if (
        args.alignment_bytes < 1
        or (args.alignment_bytes & (args.alignment_bytes - 1)) != 0
        or args.warmup < 0
        or repeats < 1
    ):
        raise ValueError(
            "alignment_bytes must be a positive power of two; warmup >= 0 and repeats >= 1 required."
        )
    return BenchmarkConfig(
        stage_counts=stage_counts,
        buffer_elements=buffer_elements,
        alignment_bytes=args.alignment_bytes,
        candidate_block_sizes=_DEFAULT_CANDIDATE_BLOCK_SIZES,
        seed=args.seed,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for stage_count in config.stage_counts:
        for buf_len in config.buffer_elements:
            records.append(_benchmark_cell(stage_count, buf_len, config))
    return {
        "benchmark": "compiled_pipeline",
        "smoke": config.smoke,
        "environment": capture_environment().to_dict(),
        "configuration": {
            "stage_counts": list(config.stage_counts),
            "buffer_elements": list(config.buffer_elements),
            "alignment_bytes": config.alignment_bytes,
            "candidate_block_sizes": list(config.candidate_block_sizes),
            "warmup": config.warmup,
            "repeats": config.repeats,
        },
        "capacity_scaling": _capacity_scaling_summary(records, config),
        "records": records,
    }


def main(argv: list[str] | None = None) -> None:
    config = _parse_args(argv)
    payload = run_benchmark(config)
    if config.output_json is not None:
        write_json_atomic(config.output_json, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
