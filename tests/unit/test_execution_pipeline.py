#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for pre-allocation block sizing, address negotiation, 5-tier arena,
compiled multi-stage pipelines, and coupling address-contract hooks."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.execution as pe
from phydrax._cuda_environment import CudaEnvironmentIssue
from phydrax._cuda_native import CudaNativeUnavailableError
from phydrax.execution import (
    BlockSizingObjective,
    BlockSizingPlan,
    BufferAddressContract,
    CompiledPipelinePlan,
    ConnectionCopyMode,
    execute_compiled_pipeline,
    ExecutionAdmissionError,
    MemoryBudgetError,
    negotiate_port_copy_mode,
    PIPELINE_ARENA_TIERS,
    PipelineArenaTier,
    PipelineBufferPlan,
    PipelineEdgeSpec,
    PipelineExecutionMode,
    PipelineStageSpec,
    PipelineStepEvidence,
    plan_execution_block_size,
    prepare_compiled_pipeline,
    PreparedCompiledPipeline,
    resolve_pipeline_buffer_plan,
    ResourceRequest,
    StageBufferRequirement,
    StageBufferSlice,
    StageResourceModel,
)
from phydrax.solver.coupling import (
    InterfaceEndpoint,
    InterfaceSource,
    SheetViewAttachment,
)


# ---------------------------------------------------------------------------
# Port address-stability negotiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provides_fixed", "requires_fixed", "expected"),
    [
        (False, False, "zero-copy"),
        (True, False, "zero-copy"),
        (True, True, "zero-copy"),
        (False, True, "staged-copy"),
    ],
    ids=[
        "neither-fixed",
        "upstream-fixed-only",
        "both-fixed",
        "downstream-requires-upstream-unfixed",
    ],
)
def test_negotiate_port_copy_mode_truth_table(
    provides_fixed: bool,
    requires_fixed: bool,
    expected: ConnectionCopyMode,
) -> None:
    upstream = BufferAddressContract(
        provides_fixed_address=provides_fixed,
        requires_fixed_address=False,
        alignment_bytes=128,
        memory_space="device",
    )
    downstream = BufferAddressContract(
        provides_fixed_address=False,
        requires_fixed_address=requires_fixed,
        alignment_bytes=128,
        memory_space="device",
    )
    assert negotiate_port_copy_mode(upstream, downstream) == expected


def test_negotiate_port_copy_mode_enforces_memory_space_and_alignment() -> None:
    device_fixed = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=False,
        alignment_bytes=128,
        memory_space="device",
    )
    host_pinned = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=False,
        alignment_bytes=128,
        memory_space="host-pinned",
    )
    host_plain = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=False,
        alignment_bytes=128,
        memory_space="host",
    )
    strict_align_device = BufferAddressContract(
        provides_fixed_address=False,
        requires_fixed_address=False,
        alignment_bytes=256,
        memory_space="device",
    )
    assert negotiate_port_copy_mode(device_fixed, host_pinned) == "staged-copy"
    assert negotiate_port_copy_mode(host_pinned, host_plain) == "staged-copy"
    assert negotiate_port_copy_mode(device_fixed, strict_align_device) == "staged-copy"
    assert negotiate_port_copy_mode(strict_align_device, device_fixed) == "zero-copy"


def test_buffer_address_contract_validation() -> None:
    with pytest.raises(ValueError, match="power of two"):
        BufferAddressContract(
            provides_fixed_address=True,
            requires_fixed_address=True,
            alignment_bytes=96,
        )
    with pytest.raises(TypeError, match="provides_fixed_address"):
        BufferAddressContract(
            provides_fixed_address=1,  # ty: ignore[invalid-argument-type]
            requires_fixed_address=False,
        )
    with pytest.raises(ValueError, match="memory_space"):
        BufferAddressContract(
            provides_fixed_address=False,
            requires_fixed_address=False,
            memory_space="unified",  # ty: ignore[invalid-argument-type]
        )


# ---------------------------------------------------------------------------
# Five-tier static bump arena layout
# ---------------------------------------------------------------------------


def test_five_tier_arena_alignment_and_non_overlap() -> None:
    requirements = (
        StageBufferRequirement(
            "s0", "static-desc", "static-desc-host", 40, alignment_bytes=128
        ),
        StageBufferRequirement(
            "s0", "static-desc", "static-desc-device", 40, alignment_bytes=128
        ),
        StageBufferRequirement(
            "s1", "static-desc", "static-desc-host", 12, alignment_bytes=256
        ),
        StageBufferRequirement(
            "s1", "static-desc", "static-desc-device", 12, alignment_bytes=256
        ),
        StageBufferRequirement(
            "s0", "dyn-desc", "dynamic-desc-host", 64, alignment_bytes=128
        ),
        StageBufferRequirement(
            "s0", "dyn-desc", "dynamic-desc-device", 64, alignment_bytes=128
        ),
        StageBufferRequirement(
            "s1", "dyn-desc", "dynamic-desc-host", 300, alignment_bytes=256
        ),
        StageBufferRequirement(
            "s1", "dyn-desc", "dynamic-desc-device", 300, alignment_bytes=256
        ),
        StageBufferRequirement(
            "s0", "tensor", "device-tensors", 1000, alignment_bytes=128
        ),
        StageBufferRequirement(
            "s1", "tensor", "device-tensors", 500, alignment_bytes=512
        ),
    )
    plan = resolve_pipeline_buffer_plan(requirements, default_alignment_bytes=128)
    assert isinstance(plan, PipelineBufferPlan)
    assert tuple(tier for tier, _ in plan.tier_bytes) == PIPELINE_ARENA_TIERS

    # Host and device descriptor tiers mirror each other offset-for-offset for single bulk DMA.
    for stage_id in ("s0", "s1"):
        host_dyn = plan.slice_for(stage_id, "dyn-desc", tier="dynamic-desc-host")
        dev_dyn = plan.slice_for(stage_id, "dyn-desc", tier="dynamic-desc-device")
        assert host_dyn.offset_bytes == dev_dyn.offset_bytes
        assert host_dyn.size_bytes == dev_dyn.size_bytes

    # Non-overlap and alignment invariants across every tier.
    for tier in PIPELINE_ARENA_TIERS:
        tier_size = plan.tier_size(tier)
        slices = plan.tier_slices(tier)
        for item in slices:
            assert item.offset_bytes % item.alignment_bytes == 0
            assert item.end_bytes <= tier_size
        positive = [item for item in slices if item.size_bytes > 0]
        for idx, first in enumerate(positive):
            for second in positive[idx + 1 :]:
                assert (
                    first.end_bytes <= second.offset_bytes
                    or second.end_bytes <= first.offset_bytes
                )

    s1_tensor = plan.slice_for("s1", "tensor", tier="device-tensors")
    assert s1_tensor.offset_bytes == 1024  # aligned up from 1000 to 512 boundary
    assert plan.tier_size("device-tensors") == 1536  # 1024 + 500 rounded up to 128
    assert plan.dynamic_upload_bytes == plan.tier_size("dynamic-desc-device")
    assert plan.total_host_bytes == (
        plan.tier_size("static-desc-host") + plan.tier_size("dynamic-desc-host")
    )
    assert plan.total_device_bytes == (
        plan.tier_size("static-desc-device")
        + plan.tier_size("dynamic-desc-device")
        + plan.tier_size("device-tensors")
    )


def test_five_tier_arena_zero_sized_tiers_stay_zero_bytes() -> None:
    plan = resolve_pipeline_buffer_plan(
        (
            StageBufferRequirement("s0", "empty-dyn", "dynamic-desc-host", 0),
            StageBufferRequirement("s0", "empty-dyn", "dynamic-desc-device", 0),
            StageBufferRequirement(
                "s0", "tensor", "device-tensors", 256, alignment_bytes=256
            ),
            StageBufferRequirement(
                "s0", "empty-after-tensor", "device-tensors", 0, alignment_bytes=1024
            ),
        ),
        default_alignment_bytes=128,
    )
    assert plan.tier_size("static-desc-host") == 0
    assert plan.tier_size("static-desc-device") == 0
    assert plan.tier_size("dynamic-desc-host") == 0
    assert plan.tier_size("dynamic-desc-device") == 0
    assert plan.dynamic_upload_bytes == 0
    assert plan.slice_for("s0", "empty-after-tensor").end_bytes <= 256
    assert plan.tier_size("device-tensors") == 256
    assert plan.slice_for("s0", "empty-dyn", tier="dynamic-desc-host").size_bytes == 0

    with pytest.raises(ValueError, match="Duplicate buffer requirement"):
        resolve_pipeline_buffer_plan(
            (
                StageBufferRequirement("s0", "dup", "device-tensors", 64),
                StageBufferRequirement("s0", "dup", "device-tensors", 64),
            )
        )


def test_arena_refuses_overlapping_or_out_of_tier_slices() -> None:
    first = StageBufferSlice("s0", "a", "device-tensors", 0, 144, 128)
    second = StageBufferSlice("s0", "b", "device-tensors", 128, 64, 128)
    with pytest.raises(ValueError, match="Overlapping buffer slices"):
        PipelineBufferPlan({"device-tensors": 256}, (first, second))
    with pytest.raises(ValueError, match="outside the aligned tier layout"):
        PipelineBufferPlan({"device-tensors": 128}, (first,))


# ---------------------------------------------------------------------------
# ResourceRequest fingerprint preservation & pre-allocation block sizing
# ---------------------------------------------------------------------------


def test_resource_request_preserves_legacy_fingerprint_without_latency() -> None:
    legacy_basic = ResourceRequest(cpu_cores=4, memory_bytes=16_384)
    assert "maximum_step_latency_ns" not in legacy_basic.to_payload()
    assert ResourceRequest.from_payload(legacy_basic.to_payload()).resource_id == (
        legacy_basic.resource_id
    )

    legacy_extended = ResourceRequest(
        cpu_cores=4,
        memory_bytes=16_384,
        maximum_device_bytes=8_192,
    )
    assert "maximum_step_latency_ns" not in legacy_extended.to_payload()
    assert ResourceRequest.from_payload(legacy_extended.to_payload()).resource_id == (
        legacy_extended.resource_id
    )

    timed = ResourceRequest(
        cpu_cores=4,
        memory_bytes=16_384,
        maximum_device_bytes=8_192,
        maximum_step_latency_ns=500_000,
    )
    assert timed.to_payload()["maximum_step_latency_ns"] == 500_000
    assert timed.resource_id != legacy_extended.resource_id
    restored = ResourceRequest.from_payload(timed.to_payload())
    assert restored == timed
    assert restored.resource_id == timed.resource_id

    with pytest.raises(ValueError, match="maximum_step_latency_ns"):
        ResourceRequest(cpu_cores=1, memory_bytes=1024, maximum_step_latency_ns=0)


def test_plan_execution_block_size_vram_and_latency_selection() -> None:
    stages = (
        StageResourceModel(
            "frontend",
            fixed_device_bytes=512,
            per_item_device_bytes=64,
            fixed_host_bytes=128,
            per_item_host_bytes=16,
            fixed_latency_ns=10_000,
            per_item_latency_ns=1_000,
        ),
        StageResourceModel(
            "detector",
            fixed_device_bytes=256,
            per_item_device_bytes=128,
            fixed_host_bytes=64,
            per_item_host_bytes=8,
            fixed_latency_ns=20_000,
            per_item_latency_ns=2_500,
        ),
    )
    objective = BlockSizingObjective((4, 8, 16, 32, 64), stages)

    # VRAM-tight: device_bytes(B) = 768 + 192 * B.
    # B=16 -> 3840 <= 4096; B=32 -> 6912 > 4096.
    vram_request = ResourceRequest(
        cpu_cores=2,
        memory_bytes=1_000_000,
        maximum_device_bytes=4_096,
    )
    vram_plan = plan_execution_block_size(vram_request, objective)
    assert isinstance(vram_plan, BlockSizingPlan)
    assert vram_plan.block_size == 16
    assert vram_plan.total_device_bytes == 3_840
    assert vram_plan.to_resource_evidence().per_device_peak_bytes == 3_840
    assert [cand for cand, _ in vram_plan.rejected_candidates] == [32, 64]

    # Latency-tight: latency_ns(B) = 30_000 + 3_500 * B.
    # B=8 -> 58_000 <= 60_000; B=16 -> 86_000 > 60_000.
    latency_request = ResourceRequest(
        cpu_cores=2,
        memory_bytes=1_000_000,
        maximum_device_bytes=1_000_000,
        maximum_step_latency_ns=60_000,
    )
    latency_plan = plan_execution_block_size(latency_request, objective)
    assert latency_plan.block_size == 8
    assert latency_plan.estimated_step_latency_ns == 58_000

    # Preference modes: lowest-latency picks B=4 deterministically.
    low_lat_obj = BlockSizingObjective((32, 16, 4, 8), stages, prefer="lowest-latency")
    assert plan_execution_block_size(latency_request, low_lat_obj).block_size == 4


def test_plan_execution_block_size_refuses_infeasible_memory_and_latency() -> None:
    stages = (
        StageResourceModel(
            "stage-a",
            fixed_device_bytes=2_048,
            per_item_device_bytes=256,
            fixed_latency_ns=100_000,
            per_item_latency_ns=10_000,
        ),
        StageResourceModel(
            "stage-b",
            fixed_device_bytes=1_024,
            per_item_device_bytes=128,
            fixed_latency_ns=50_000,
            per_item_latency_ns=5_000,
        ),
    )
    objective = BlockSizingObjective((8, 16), stages)

    # All candidates violate maximum_device_bytes -> MemoryBudgetError with stage breakdown.
    tiny_vram = ResourceRequest(
        cpu_cores=1, memory_bytes=65_536, maximum_device_bytes=1_024
    )
    with pytest.raises(MemoryBudgetError, match="stage-a.*stage-b") as mem_err:
        plan_execution_block_size(tiny_vram, objective)
    assert mem_err.value.budget == "maximum_device_bytes"
    assert mem_err.value.limit_bytes == 1_024
    assert mem_err.value.required_bytes == 2_048 + 1_024 + (256 + 128) * 8

    # Memory-feasible, latency-infeasible -> ExecutionAdmissionError with stage breakdown.
    tight_latency = ResourceRequest(
        cpu_cores=1,
        memory_bytes=65_536,
        maximum_device_bytes=32_768,
        maximum_step_latency_ns=50_000,
    )
    with pytest.raises(
        ExecutionAdmissionError, match="maximum_step_latency_ns.*stage-a.*stage-b"
    ):
        plan_execution_block_size(tight_latency, objective)


def test_stage_resource_model_custom_estimator_overrides_affine() -> None:
    model = StageResourceModel(
        "quadratic",
        device_bytes_estimator=lambda n: 128 * n * n,
        latency_ns_estimator=lambda n: 1_000 * n * n,
    )
    objective = BlockSizingObjective((2, 4, 8), (model,))
    req = ResourceRequest(cpu_cores=1, memory_bytes=100_000, maximum_device_bytes=3_000)
    plan = plan_execution_block_size(req, objective)
    assert plan.block_size == 4
    assert plan.total_device_bytes == 2_048


# ---------------------------------------------------------------------------
# Compiled pipeline spine: eager-jax, copy parity, budgets, fail-closed CUDA
# ---------------------------------------------------------------------------


def test_eager_jax_pipeline_zero_copy_vs_staged_copy_parity_and_identity() -> None:
    seen_inputs: dict[str, list[Any]] = {"zero": [], "staged": []}

    def make_plan(downstream_requires_fixed: bool, tag: str) -> CompiledPipelinePlan:
        def stage_a(x: Any, params: Any) -> Any:
            scale = 1.0 if params is None else params
            return x * scale + jnp.asarray(1.5, dtype=jnp.float64)

        def stage_b(x: Any, params: Any) -> Any:
            seen_inputs[tag].append(x)
            bias = 0.0 if params is None else params
            return jnp.square(x) + bias

        return CompiledPipelinePlan.sequential(
            f"chain-{tag}",
            (
                PipelineStageSpec(
                    "scale",
                    output_contract=BufferAddressContract(
                        provides_fixed_address=False,
                        requires_fixed_address=False,
                    ),
                    static_descriptor_bytes=64,
                    dynamic_descriptor_bytes=32,
                    device_tensor_bytes=512,
                    fn=stage_a,
                ),
                PipelineStageSpec(
                    "square",
                    input_contract=BufferAddressContract(
                        provides_fixed_address=False,
                        requires_fixed_address=downstream_requires_fixed,
                    ),
                    dynamic_descriptor_bytes=64,
                    device_tensor_bytes=512,
                    fn=stage_b,
                ),
            ),
            execution_mode="eager-jax",
        )

    x = jnp.asarray([1.0, -2.0, 3.0, 4.0], dtype=jnp.float64)
    params = {
        "scale": jnp.asarray(2.0, dtype=jnp.float64),
        "square": jnp.asarray(0.25, dtype=jnp.float64),
    }

    zero_prepared = prepare_compiled_pipeline(
        make_plan(False, "zero"), warmup_inputs={"scale": x}, warmup_params=params
    )
    staged_prepared = prepare_compiled_pipeline(
        make_plan(True, "staged"), warmup_inputs={"scale": x}, warmup_params=params
    )
    assert isinstance(zero_prepared, PreparedCompiledPipeline)
    assert zero_prepared.warmed_up is True
    assert zero_prepared.copy_mode_for("scale_to_square") == "zero-copy"
    assert staged_prepared.copy_mode_for("scale_to_square") == "staged-copy"
    assert zero_prepared.zero_copy_edge_count == 1
    assert staged_prepared.staged_copy_edge_count == 1

    zero_out, zero_ev = execute_compiled_pipeline(
        zero_prepared, {"scale": x}, dynamic_params=params, step_index=1
    )
    staged_out, staged_ev = execute_compiled_pipeline(
        staged_prepared, {"scale": x}, dynamic_params=params, step_index=1
    )

    assert isinstance(zero_ev, PipelineStepEvidence)
    assert zero_ev.execution_mode == "eager-jax"
    assert zero_ev.status == "ok"
    assert zero_ev.step_index == 1
    assert zero_ev.zero_copy_edge_count == 1
    assert zero_ev.staged_copy_edge_count == 0
    assert staged_ev.zero_copy_edge_count == 0
    assert staged_ev.staged_copy_edge_count == 1
    assert zero_ev.dynamic_upload_bytes == 0
    assert zero_ev.stage_order == ("scale", "square")

    np.testing.assert_allclose(
        np.asarray(zero_out["square"]),
        np.asarray(staged_out["square"]),
        rtol=0.0,
        atol=0.0,
    )
    # Zero-copy forwards the exact array object; staged-copy allocates a detached copy.
    assert seen_inputs["zero"][-1] is zero_out["scale"]
    assert seen_inputs["staged"][-1] is not staged_out["scale"]


def test_eager_jax_diamond_dag_and_budget_block_sizing() -> None:
    plan = CompiledPipelinePlan(
        "diamond",
        (
            PipelineStageSpec(
                "ingest",
                per_item_device_bytes=64,
                fn=lambda x, _: x * jnp.asarray(2.0, dtype=jnp.float64),
            ),
            PipelineStageSpec(
                "branch_left",
                per_item_device_bytes=64,
                fn=lambda x, _: x + jnp.asarray(1.0, dtype=jnp.float64),
            ),
            PipelineStageSpec(
                "branch_right",
                per_item_device_bytes=64,
                fn=lambda x, _: x - jnp.asarray(3.0, dtype=jnp.float64),
            ),
            PipelineStageSpec(
                "merge",
                per_item_device_bytes=64,
                fn=lambda d, _: d["left"] + d["right"],
            ),
        ),
        (
            PipelineEdgeSpec("e_left", "ingest", "branch_left"),
            PipelineEdgeSpec("e_right", "ingest", "branch_right"),
            PipelineEdgeSpec("e_merge_l", "branch_left", "merge", target_port="left"),
            PipelineEdgeSpec("e_merge_r", "branch_right", "merge", target_port="right"),
        ),
        resources=ResourceRequest(
            cpu_cores=2,
            memory_bytes=16_384,
            maximum_device_bytes=2_048,
        ),
        candidate_block_sizes=(4, 8, 16),
    )
    prepared = prepare_compiled_pipeline(plan)
    # 4 stages * 64 B/item = 256 B/item; B=8 -> 2048 B fits; B=16 -> 4096 B rejected.
    assert prepared.admitted_block_size == 8
    assert prepared.block_sizing_plan is not None
    assert prepared.block_sizing_plan.block_size == 8

    x = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)
    outputs, evidence = execute_compiled_pipeline(prepared, {"ingest": x})
    expected = (2.0 * x + 1.0) + (2.0 * x - 3.0)
    np.testing.assert_allclose(np.asarray(outputs["merge"]), np.asarray(expected))
    assert evidence.stage_order == ("ingest", "branch_left", "branch_right", "merge")


def test_compiled_pipeline_cycle_refused() -> None:
    s0 = PipelineStageSpec("a", fn=lambda x, _: x)
    s1 = PipelineStageSpec("b", fn=lambda x, _: x)
    with pytest.raises(ValueError, match="acyclic DAG"):
        CompiledPipelinePlan(
            "cyclic",
            (s0, s1),
            (
                PipelineEdgeSpec("ab", "a", "b"),
                PipelineEdgeSpec("ba", "b", "a"),
            ),
        )


@pytest.mark.parametrize("mode", ["cuda-stream", "cuda-graph"])
def test_cuda_pipeline_modes_fail_closed_when_companion_absent(
    monkeypatch: pytest.MonkeyPatch,
    mode: PipelineExecutionMode,
) -> None:
    def refuse_load(name: str) -> Any:
        raise CudaNativeUnavailableError(
            CudaEnvironmentIssue(
                code="companion-missing",
                severity="error",
                message=f"CUDA {name} companion is absent in test environment.",
            )
        )

    monkeypatch.setattr("phydrax._execution_pipeline.load_cuda_component", refuse_load)
    plan = CompiledPipelinePlan(
        f"cuda-{mode}",
        (PipelineStageSpec("copy", stage_kind="cuda-kernel", ffi_target="memcpy"),),
        execution_mode=mode,
    )
    with pytest.raises(
        ExecutionAdmissionError, match="graph_pipeline.*companion is absent"
    ):
        prepare_compiled_pipeline(plan)


@pytest.mark.parametrize("mode", ["cuda-stream", "cuda-graph"])
def test_native_pipeline_refuses_unbound_operations_before_loading(
    mode: PipelineExecutionMode,
) -> None:
    stages = (
        (PipelineStageSpec("jax", fn=lambda x, _: x + 1), "callbacks"),
        (PipelineStageSpec("missing", stage_kind="cuda-kernel"), "ffi_target='memcpy'"),
        (
            PipelineStageSpec(
                "external", stage_kind="cuda-kernel", ffi_target="arbitrary"
            ),
            "ffi_target='memcpy'",
        ),
        (
            PipelineStageSpec(
                "capture",
                stage_kind="captured-child-graph",
                ffi_target="memcpy",
                child_capture_fn=lambda stream: stream,
            ),
            "callbacks",
        ),
    )
    for stage, message in stages:
        plan = CompiledPipelinePlan("unbound", (stage,), execution_mode=mode)
        with pytest.raises(ExecutionAdmissionError, match=message):
            prepare_compiled_pipeline(plan)


def test_pipeline_selects_smaller_block_when_alignment_breaks_budget() -> None:
    plan = CompiledPipelinePlan.sequential(
        "aligned-budgets",
        (
            PipelineStageSpec("first", device_tensor_bytes=1, fn=lambda x, _: x),
            PipelineStageSpec("second", per_item_device_bytes=65, fn=lambda x, _: x),
        ),
        resources=ResourceRequest(
            cpu_cores=1, memory_bytes=256, maximum_device_bytes=256
        ),
        candidate_block_sizes=(1, 3),
    )
    prepared = prepare_compiled_pipeline(plan)
    assert prepared.admitted_block_size == 1
    sizing = prepared.block_sizing_plan
    assert sizing is not None
    assert sizing.total_device_bytes == prepared.buffer_plan.total_device_bytes == 256
    assert [size for size, _ in sizing.rejected_candidates] == [3]


def test_pipeline_routes_named_ports_and_refuses_unknown_inputs() -> None:
    plan = CompiledPipelinePlan(
        "named-ports",
        (
            PipelineStageSpec(
                "producer", fn=lambda x, _: {"double": x * 2, "triple": x * 3}
            ),
            PipelineStageSpec(
                "consumer", fn=lambda ports, params: ports["data"] + params
            ),
        ),
        (
            PipelineEdgeSpec(
                "route", "producer", "consumer", source_port="triple", target_port="data"
            ),
        ),
    )
    prepared = prepare_compiled_pipeline(plan)
    value = jnp.asarray(7, dtype=jnp.int32)
    outputs, _ = execute_compiled_pipeline(
        prepared, {"producer": value}, dynamic_params={"consumer": value}
    )
    np.testing.assert_equal(np.asarray(outputs["consumer"]), 28)
    with pytest.raises(KeyError, match="Unknown pipeline input stage"):
        execute_compiled_pipeline(prepared, {"producer": value, "typo": value})


def test_prepare_compiled_pipeline_refuses_budget_before_warmup() -> None:
    calls = 0

    def must_not_run(x: Any, _: Any) -> Any:
        nonlocal calls
        calls += 1
        return x

    plan = CompiledPipelinePlan(
        "overbudget",
        (
            PipelineStageSpec(
                "heavy",
                device_tensor_bytes=10_000,
                fn=must_not_run,
            ),
        ),
        resources=ResourceRequest(
            cpu_cores=1, memory_bytes=100_000, maximum_device_bytes=1_024
        ),
    )
    with pytest.raises(MemoryBudgetError, match="heavy"):
        prepare_compiled_pipeline(
            plan, warmup_inputs={"heavy": jnp.zeros((4,), dtype=jnp.float64)}
        )
    assert calls == 0


# ---------------------------------------------------------------------------
# Coupling interface endpoint address contract & execution facade exports
# ---------------------------------------------------------------------------


def test_interface_endpoint_address_contract_preserves_legacy_fingerprint() -> None:
    from phydrax.geometry.multiregion_surface import (
        multiregion_sheet_views,
        PreparedMultiRegionSurface,
        seed_double_bubble,
    )

    seed = seed_double_bubble(1.0, 0.8, ring_points=12)
    topology = seed.topology(seed.capacity_plan(resource_id="interface", headroom=1.25))
    state = seed.state(topology)
    prepared = PreparedMultiRegionSurface(topology, state)
    views = multiregion_sheet_views(prepared, state)
    wall = ("bubble-1", "bubble-2")
    attachment = SheetViewAttachment(views, wall)
    base_ep = InterfaceEndpoint("minus", attachment, fields={"value": "u"})
    explicit_none_ep = InterfaceEndpoint(
        "minus", attachment, fields={"value": "u"}, address_contract=None
    )
    assert base_ep.endpoint_id == explicit_none_ep.endpoint_id
    assert base_ep.address_contract is None

    contract = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=True,
        alignment_bytes=256,
        memory_space="device",
    )
    contracted_ep = InterfaceEndpoint(
        "minus", attachment, fields={"value": "u"}, address_contract=contract
    )
    assert contracted_ep.address_contract == contract
    assert contracted_ep.endpoint_id != base_ep.endpoint_id
    source = InterfaceSource.sheet_views(views, (wall,))
    assert source.source_id == views.views_id


def test_execution_facade_lazily_exports_wave3_symbols() -> None:
    expected = (
        "BlockSizingObjective",
        "BlockSizingPlan",
        "BlockSizingPreference",
        "BufferAddressContract",
        "CompiledPipelinePlan",
        "ConnectionCopyMode",
        "MemorySpaceKind",
        "PIPELINE_ARENA_TIERS",
        "PipelineArenaTier",
        "PipelineBufferPlan",
        "PipelineEdgeSpec",
        "PipelineExecutionMode",
        "PipelineStageKind",
        "PipelineStageSpec",
        "PipelineStepEvidence",
        "PipelineStepStatus",
        "PreparedCompiledPipeline",
        "StageBufferRequirement",
        "StageBufferSlice",
        "StageResourceEstimate",
        "StageResourceModel",
        "execute_compiled_pipeline",
        "negotiate_port_copy_mode",
        "plan_execution_block_size",
        "prepare_compiled_pipeline",
        "resolve_pipeline_buffer_plan",
    )
    for symbol in expected:
        assert symbol in pe.__all__
        assert hasattr(pe, symbol)
    assert tuple(pe.PIPELINE_ARENA_TIERS) == (
        "static-desc-host",
        "static-desc-device",
        "dynamic-desc-host",
        "dynamic-desc-device",
        "device-tensors",
    )
    assert isinstance(pe.PIPELINE_ARENA_TIERS[0], str)
    tiers: tuple[PipelineArenaTier, ...] = pe.PIPELINE_ARENA_TIERS
    assert len(tiers) == 5


def test_host_coupling_copy_mode_negotiation() -> None:
    import phydrax as phx
    from phydrax.solver.coupling._host_execution import (
        negotiate_host_coupling_copy_modes,
    )

    cpl = phx.solver.coupling
    space = phx.linalg.ArraySpace((2,), dtype=jnp.float64, space_id="host-copy-test")
    caps = cpl.CouplingSubsystemCapabilities(
        jit=True,
        differentiable=False,
        deterministic_replay=True,
        fixed_topology=True,
    )
    a = cpl.CallableCouplingSubsystem(
        lambda _w, s, _i, _a: cpl.CouplingSubsystemResult(
            s, (s,), successful=True, status=0
        ),
        subsystem_id="a",
        input_ports=(cpl.CouplingPort("a-in", "input", space, reference_scale=1.0),),
        output_ports=(cpl.CouplingPort("a-out", "output", space, reference_scale=1.0),),
        capabilities=caps,
    )
    b = cpl.CallableCouplingSubsystem(
        lambda _w, s, _i, _a: cpl.CouplingSubsystemResult(
            s, (s,), successful=True, status=0
        ),
        subsystem_id="b",
        input_ports=(cpl.CouplingPort("b-in", "input", space, reference_scale=1.0),),
        output_ports=(cpl.CouplingPort("b-out", "output", space, reference_scale=1.0),),
        capabilities=caps,
    )
    graph = cpl.CouplingGraph(
        (a, b),
        (
            cpl.CouplingExchange("a-to-b", "a-out", "b-in"),
            cpl.CouplingExchange("b-to-a", "b-out", "a-in"),
        ),
    )

    default_modes = dict(negotiate_host_coupling_copy_modes(graph))
    assert default_modes == {"a-to-b": "zero-copy", "b-to-a": "zero-copy"}

    overrides = {
        "a-out": BufferAddressContract(
            provides_fixed_address=False,
            requires_fixed_address=False,
            memory_space="device",
        ),
        "b-in": BufferAddressContract(
            provides_fixed_address=False,
            requires_fixed_address=True,
            memory_space="device",
        ),
        "b-out": BufferAddressContract(
            provides_fixed_address=True,
            requires_fixed_address=False,
            memory_space="device",
        ),
        "a-in": BufferAddressContract(
            provides_fixed_address=False,
            requires_fixed_address=True,
            memory_space="device",
        ),
    }
    negotiated = dict(negotiate_host_coupling_copy_modes(graph, overrides))
    assert negotiated == {"a-to-b": "staged-copy", "b-to-a": "zero-copy"}

    with pytest.raises(ValueError, match="unknown coupling ports"):
        negotiate_host_coupling_copy_modes(
            graph,
            {
                "missing-port": BufferAddressContract(
                    provides_fixed_address=True,
                    requires_fixed_address=False,
                )
            },
        )
