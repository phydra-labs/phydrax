"""Static typing contract for Wave 3 compiled pipelines, address negotiation, and block sizing."""

from __future__ import annotations

from typing import Any, assert_type

import jax.numpy as jnp

from phydrax.execution import (
    BlockSizingObjective,
    BlockSizingPlan,
    BufferAddressContract,
    CompiledPipelinePlan,
    ConnectionCopyMode,
    execute_compiled_pipeline,
    negotiate_port_copy_mode,
    PIPELINE_ARENA_TIERS,
    PipelineArenaTier,
    PipelineBufferPlan,
    PipelineEdgeSpec,
    PipelineStageSpec,
    PipelineStepEvidence,
    plan_execution_block_size,
    prepare_compiled_pipeline,
    PreparedCompiledPipeline,
    resolve_pipeline_buffer_plan,
    ResourceRequest,
    StageBufferRequirement,
    StageResourceModel,
)


def positive_contracts() -> None:
    req = ResourceRequest(
        cpu_cores=2,
        memory_bytes=65_536,
        maximum_device_bytes=16_384,
        maximum_step_latency_ns=500_000,
    )
    model = StageResourceModel(
        "s0",
        fixed_device_bytes=256,
        per_item_device_bytes=64,
        fixed_latency_ns=1_000,
        per_item_latency_ns=100,
    )
    objective = BlockSizingObjective((4, 8, 16), (model,), prefer="largest-feasible")
    sizing = plan_execution_block_size(req, objective)
    assert_type(sizing, BlockSizingPlan)

    upstream = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=False,
        alignment_bytes=128,
        memory_space="device",
    )
    downstream = BufferAddressContract(
        provides_fixed_address=False,
        requires_fixed_address=True,
        alignment_bytes=128,
        memory_space="device",
    )
    mode = negotiate_port_copy_mode(upstream, downstream)
    assert_type(mode, ConnectionCopyMode)

    tiers = PIPELINE_ARENA_TIERS
    assert_type(tiers, tuple[PipelineArenaTier, ...])
    buf_plan = resolve_pipeline_buffer_plan(
        (StageBufferRequirement("s0", "out", "device-tensors", 512),)
    )
    assert_type(buf_plan, PipelineBufferPlan)

    stage = PipelineStageSpec(
        "s0",
        input_contract=downstream,
        output_contract=upstream,
        fn=lambda x, _: x,
    )
    stage_b = PipelineStageSpec("s1", fn=lambda x, _: x)
    edge = PipelineEdgeSpec("e0", "s0", "s1")
    plan = CompiledPipelinePlan(
        "pipe",
        (stage, stage_b),
        (edge,),
        execution_mode="eager-jax",
        resources=req,
    )
    prepared = prepare_compiled_pipeline(plan)
    assert_type(prepared, PreparedCompiledPipeline)

    outputs, evidence = execute_compiled_pipeline(
        prepared, {"s0": jnp.zeros((4,), dtype=jnp.float64)}
    )
    assert_type(outputs, dict[str, Any])
    assert_type(evidence, PipelineStepEvidence)


def negative_contracts(
    contract: BufferAddressContract,
    req: ResourceRequest,
    objective: BlockSizingObjective,
) -> None:
    BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=False,
        memory_space="invalid",  # ty: ignore[invalid-argument-type]
    )
    negotiate_port_copy_mode(contract, "not-a-contract")  # ty: ignore[invalid-argument-type]
    StageBufferRequirement("s0", "buf", "bad-tier", 128)  # ty: ignore[invalid-argument-type]
    BlockSizingObjective((4,), (StageResourceModel("s0"),), prefer="bad")  # ty: ignore[invalid-argument-type]
    plan_execution_block_size("not-a-request", objective)  # ty: ignore[invalid-argument-type]
    CompiledPipelinePlan(
        "pipe",
        (PipelineStageSpec("s0"),),
        execution_mode="bad-mode",  # ty: ignore[invalid-argument-type]
    )
    prepare_compiled_pipeline("not-a-plan")  # ty: ignore[invalid-argument-type]
    execute_compiled_pipeline(req, {})  # ty: ignore[invalid-argument-type]
