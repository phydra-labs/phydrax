#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic compiled multi-stage execution pipeline spine.

Orchestrates the full static execution lifecycle:
  1. Stage and DAG construction with explicit port address contracts,
  2. Port copy-mode negotiation (zero-copy vs staged-copy),
  3. Pre-allocation block-size, memory, and step-latency budget admission,
  4. Five-tier aligned static arena layout resolution,
  5. Optional warmup (and child-graph capture under ``"cuda-graph"``), and
  6. Steady-state execution with explicit :class:`PipelineStepEvidence`.

``"eager-jax"`` runs deterministically on every JAX backend (CPU, Metal, CUDA,
ROCm, TPU). ``"cuda-stream"`` and ``"cuda-graph"`` admit strictly through the
native ``"graph_pipeline"`` CUDA companion and fail closed with
:class:`ExecutionAdmissionError` when unavailable.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._cuda_native import (
    cuda_partition_key,
    CudaNativeUnavailableError,
    load_cuda_component,
)
from ._execution_plan import (
    BufferAddressContract,
    ConnectionCopyMode,
    negotiate_port_copy_mode,
    PipelineBufferPlan,
    resolve_pipeline_buffer_plan,
    StageBufferRequirement,
)
from ._execution_resources import (
    BlockSizingObjective,
    BlockSizingPlan,
    BlockSizingPreference,
    ExecutionAdmissionError,
    MemoryBudgetError,
    plan_execution_block_size,
    ResourceRequest,
    StageResourceModel,
)
from ._fingerprint import canonical_fingerprint
from ._strict import StrictModule
from ._trainable import NonTrainableState
from ._validation import normalized_identifier
from .typing import checked, parse


type PipelineExecutionMode = Literal["eager-jax", "cuda-stream", "cuda-graph"]
"""Execution substrate for a compiled multi-stage pipeline."""

type PipelineStageKind = Literal["jax-callable", "cuda-kernel", "captured-child-graph"]
"""Execution binding kind of one pipeline stage."""

type PipelineStepStatus = Literal["ok", "overrun"]
"""Terminal status of one steady-state pipeline step."""


def _nonnegative_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative; got {value}.")
    return value


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}.")
    return value


def _power_of_two(value: int, name: str, /) -> int:
    positive = _positive_int(value, name)
    if (positive & (positive - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of two; got {value}.")
    return positive


def _default_address_contract() -> BufferAddressContract:
    return BufferAddressContract(
        provides_fixed_address=False,
        requires_fixed_address=False,
        alignment_bytes=128,
        memory_space="device",
    )


def _copy_leaf(leaf: Any, /) -> Any:
    if isinstance(leaf, Array):
        return jnp.array(leaf, copy=True)
    if isinstance(leaf, np.ndarray):
        return np.array(leaf, copy=True)
    return leaf


def _stage_copy_tree(value: Any, /) -> Any:
    return jax.tree.map(_copy_leaf, value)


@final
class PipelineStageSpec(StrictModule, NonTrainableState):
    """Declarative specification of one stage inside a compiled pipeline DAG."""

    stage_id: str = eqx.field(static=True)
    stage_kind: PipelineStageKind = eqx.field(static=True)
    input_contract: BufferAddressContract
    output_contract: BufferAddressContract
    static_descriptor_bytes: int = eqx.field(static=True)
    dynamic_descriptor_bytes: int = eqx.field(static=True)
    device_tensor_bytes: int = eqx.field(static=True)
    estimated_latency_ns: int = eqx.field(static=True)
    per_item_device_bytes: int = eqx.field(static=True)
    per_item_host_bytes: int = eqx.field(static=True)
    per_item_latency_ns: int = eqx.field(static=True)
    fn: Callable[[Any, Any], Any] | None
    ffi_target: str | None = eqx.field(static=True)
    child_capture_fn: Callable[[Any], Any] | None
    stage_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        stage_id: str,
        /,
        *,
        stage_kind: PipelineStageKind = "jax-callable",
        input_contract: BufferAddressContract | None = None,
        output_contract: BufferAddressContract | None = None,
        static_descriptor_bytes: int = 0,
        dynamic_descriptor_bytes: int = 0,
        device_tensor_bytes: int = 0,
        estimated_latency_ns: int = 0,
        per_item_device_bytes: int = 0,
        per_item_host_bytes: int = 0,
        per_item_latency_ns: int = 0,
        fn: Callable[[Any, Any], Any] | None = None,
        ffi_target: str | None = None,
        child_capture_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        stage = normalized_identifier(stage_id, "stage_id")
        kind = parse(stage_kind, PipelineStageKind, "stage_kind")
        in_contract = (
            _default_address_contract() if input_contract is None else input_contract
        )
        out_contract = (
            _default_address_contract() if output_contract is None else output_contract
        )
        if not isinstance(in_contract, BufferAddressContract):
            raise TypeError("input_contract must be BufferAddressContract or None.")
        if not isinstance(out_contract, BufferAddressContract):
            raise TypeError("output_contract must be BufferAddressContract or None.")
        static_desc = _nonnegative_int(static_descriptor_bytes, "static_descriptor_bytes")
        dynamic_desc = _nonnegative_int(
            dynamic_descriptor_bytes, "dynamic_descriptor_bytes"
        )
        device_bytes = _nonnegative_int(device_tensor_bytes, "device_tensor_bytes")
        latency = _nonnegative_int(estimated_latency_ns, "estimated_latency_ns")
        per_dev = _nonnegative_int(per_item_device_bytes, "per_item_device_bytes")
        per_host = _nonnegative_int(per_item_host_bytes, "per_item_host_bytes")
        per_lat = _nonnegative_int(per_item_latency_ns, "per_item_latency_ns")
        if fn is not None and not callable(fn):
            raise TypeError("fn must be callable or None.")
        if child_capture_fn is not None and not callable(child_capture_fn):
            raise TypeError("child_capture_fn must be callable or None.")
        target = (
            None
            if ffi_target is None
            else normalized_identifier(ffi_target, "ffi_target")
        )
        self.stage_id = stage
        self.stage_kind = kind
        self.input_contract = in_contract
        self.output_contract = out_contract
        self.static_descriptor_bytes = static_desc
        self.dynamic_descriptor_bytes = dynamic_desc
        self.device_tensor_bytes = device_bytes
        self.estimated_latency_ns = latency
        self.per_item_device_bytes = per_dev
        self.per_item_host_bytes = per_host
        self.per_item_latency_ns = per_lat
        self.fn = fn
        self.ffi_target = target
        self.child_capture_fn = child_capture_fn
        self.stage_fingerprint = canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": "pipeline-stage-spec",
            "stage_id": self.stage_id,
            "stage_kind": self.stage_kind,
            "input_contract": self.input_contract.contract_id,
            "output_contract": self.output_contract.contract_id,
            "static_descriptor_bytes": self.static_descriptor_bytes,
            "dynamic_descriptor_bytes": self.dynamic_descriptor_bytes,
            "device_tensor_bytes": self.device_tensor_bytes,
            "estimated_latency_ns": self.estimated_latency_ns,
            "per_item_device_bytes": self.per_item_device_bytes,
            "per_item_host_bytes": self.per_item_host_bytes,
            "per_item_latency_ns": self.per_item_latency_ns,
            "ffi_target": self.ffi_target,
        }

    def to_resource_model(self) -> StageResourceModel:
        return StageResourceModel(
            self.stage_id,
            fixed_device_bytes=(
                self.static_descriptor_bytes
                + self.dynamic_descriptor_bytes
                + self.device_tensor_bytes
            ),
            per_item_device_bytes=self.per_item_device_bytes,
            fixed_host_bytes=(
                self.static_descriptor_bytes + self.dynamic_descriptor_bytes
            ),
            per_item_host_bytes=self.per_item_host_bytes,
            fixed_latency_ns=self.estimated_latency_ns,
            per_item_latency_ns=self.per_item_latency_ns,
        )

    def buffer_requirements(
        self, block_size: int, /
    ) -> tuple[StageBufferRequirement, ...]:
        size = _positive_int(block_size, "block_size")
        desc_align = max(
            self.input_contract.alignment_bytes, self.output_contract.alignment_bytes
        )
        tensor_bytes = self.device_tensor_bytes + self.per_item_device_bytes * size
        reqs: list[StageBufferRequirement] = []
        if self.static_descriptor_bytes > 0:
            reqs.append(
                StageBufferRequirement(
                    self.stage_id,
                    "static-descriptor",
                    "static-desc-host",
                    self.static_descriptor_bytes,
                    alignment_bytes=desc_align,
                )
            )
            reqs.append(
                StageBufferRequirement(
                    self.stage_id,
                    "static-descriptor",
                    "static-desc-device",
                    self.static_descriptor_bytes,
                    alignment_bytes=desc_align,
                )
            )
        if self.dynamic_descriptor_bytes > 0:
            reqs.append(
                StageBufferRequirement(
                    self.stage_id,
                    "dynamic-descriptor",
                    "dynamic-desc-host",
                    self.dynamic_descriptor_bytes,
                    alignment_bytes=desc_align,
                )
            )
            reqs.append(
                StageBufferRequirement(
                    self.stage_id,
                    "dynamic-descriptor",
                    "dynamic-desc-device",
                    self.dynamic_descriptor_bytes,
                    alignment_bytes=desc_align,
                )
            )
        if tensor_bytes > 0:
            reqs.append(
                StageBufferRequirement(
                    self.stage_id,
                    "output-tensor",
                    "device-tensors",
                    tensor_bytes,
                    alignment_bytes=self.output_contract.alignment_bytes,
                )
            )
        return tuple(reqs)


@final
class PipelineEdgeSpec(StrictModule, NonTrainableState):
    """Directed dataflow edge between two stages of a compiled pipeline."""

    edge_id: str = eqx.field(static=True)
    source_stage_id: str = eqx.field(static=True)
    target_stage_id: str = eqx.field(static=True)
    source_port: str = eqx.field(static=True)
    target_port: str = eqx.field(static=True)
    edge_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        edge_id: str,
        source_stage_id: str,
        target_stage_id: str,
        /,
        *,
        source_port: str = "output",
        target_port: str = "input",
    ) -> None:
        eid = normalized_identifier(edge_id, "edge_id")
        src = normalized_identifier(source_stage_id, "source_stage_id")
        dst = normalized_identifier(target_stage_id, "target_stage_id")
        if src == dst:
            raise ValueError(
                f"Pipeline edge {eid!r} cannot connect stage {src!r} to itself."
            )
        src_port = normalized_identifier(source_port, "source_port")
        dst_port = normalized_identifier(target_port, "target_port")
        self.edge_id = eid
        self.source_stage_id = src
        self.target_stage_id = dst
        self.source_port = src_port
        self.target_port = dst_port
        self.edge_fingerprint = canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": "pipeline-edge-spec",
            "edge_id": self.edge_id,
            "source_stage_id": self.source_stage_id,
            "target_stage_id": self.target_stage_id,
            "source_port": self.source_port,
            "target_port": self.target_port,
        }


def _topological_stage_order(
    stages: tuple[PipelineStageSpec, ...],
    edges: tuple[PipelineEdgeSpec, ...],
    /,
) -> tuple[str, ...]:
    """Deterministic Kahn topological ordering preserving declaration priority."""
    order_index = {stage.stage_id: index for index, stage in enumerate(stages)}
    indegree: dict[str, int] = {stage.stage_id: 0 for stage in stages}
    outgoing: dict[str, list[str]] = {stage.stage_id: [] for stage in stages}
    for edge in edges:
        if edge.source_stage_id not in order_index:
            raise ValueError(
                f"Edge {edge.edge_id!r} references unknown source stage "
                f"{edge.source_stage_id!r}."
            )
        if edge.target_stage_id not in order_index:
            raise ValueError(
                f"Edge {edge.edge_id!r} references unknown target stage "
                f"{edge.target_stage_id!r}."
            )
        outgoing[edge.source_stage_id].append(edge.target_stage_id)
        indegree[edge.target_stage_id] += 1

    ready = deque(stage.stage_id for stage in stages if indegree[stage.stage_id] == 0)
    resolved: list[str] = []
    while ready:
        current = ready.popleft()
        resolved.append(current)
        newly_ready: list[str] = []
        for target in outgoing[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                newly_ready.append(target)
        newly_ready.sort(key=lambda sid: order_index[sid])
        ready.extend(newly_ready)

    if len(resolved) != len(stages):
        raise ValueError("CompiledPipelinePlan edges must form an acyclic DAG.")
    return tuple(resolved)


@final
class CompiledPipelinePlan(StrictModule, NonTrainableState):
    """Immutable compiled multi-stage execution pipeline plan."""

    pipeline_id: str = eqx.field(static=True)
    stages: tuple[PipelineStageSpec, ...]
    edges: tuple[PipelineEdgeSpec, ...]
    execution_mode: PipelineExecutionMode = eqx.field(static=True)
    default_alignment_bytes: int = eqx.field(static=True)
    block_size: int = eqx.field(static=True)
    resources: ResourceRequest | None = eqx.field(static=True)
    candidate_block_sizes: tuple[int, ...] = eqx.field(static=True)
    block_sizing_preference: BlockSizingPreference = eqx.field(static=True)
    green_context_sm_count: int | None = eqx.field(static=True)
    enable_device_conditional_graph: bool = eqx.field(static=True)
    enable_gdrcopy_status: bool = eqx.field(static=True)
    topological_order: tuple[str, ...] = eqx.field(static=True)
    plan_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        pipeline_id: str,
        stages: Sequence[PipelineStageSpec],
        edges: Sequence[PipelineEdgeSpec] = (),
        /,
        *,
        execution_mode: PipelineExecutionMode = "eager-jax",
        default_alignment_bytes: int = 128,
        block_size: int = 1,
        resources: ResourceRequest | None = None,
        candidate_block_sizes: Sequence[int] = (),
        block_sizing_preference: BlockSizingPreference = "largest-feasible",
        green_context_sm_count: int | None = None,
        enable_device_conditional_graph: bool = False,
        enable_gdrcopy_status: bool = False,
    ) -> None:
        pid = normalized_identifier(pipeline_id, "pipeline_id")
        stage_tuple = tuple(stages)
        if not stage_tuple or any(
            not isinstance(stage, PipelineStageSpec) for stage in stage_tuple
        ):
            raise TypeError(
                "stages must be a non-empty sequence of PipelineStageSpec values."
            )
        if len({stage.stage_id for stage in stage_tuple}) != len(stage_tuple):
            raise ValueError("Pipeline stage_id values must be unique.")
        edge_tuple = tuple(edges)
        if any(not isinstance(edge, PipelineEdgeSpec) for edge in edge_tuple):
            raise TypeError("edges must contain PipelineEdgeSpec values.")
        if len({edge.edge_id for edge in edge_tuple}) != len(edge_tuple):
            raise ValueError("Pipeline edge_id values must be unique.")
        target_ports = [(edge.target_stage_id, edge.target_port) for edge in edge_tuple]
        if len(set(target_ports)) != len(target_ports):
            raise ValueError(
                "At most one edge may target each (target_stage_id, target_port)."
            )
        mode = parse(execution_mode, PipelineExecutionMode, "execution_mode")
        alignment = _power_of_two(default_alignment_bytes, "default_alignment_bytes")
        bsize = _positive_int(block_size, "block_size")
        if resources is not None and not isinstance(resources, ResourceRequest):
            raise TypeError("resources must be ResourceRequest or None.")
        candidates = tuple(
            _positive_int(item, "candidate block size") for item in candidate_block_sizes
        )
        if len(set(candidates)) != len(candidates):
            raise ValueError("candidate_block_sizes must be unique.")
        pref = parse(
            block_sizing_preference, BlockSizingPreference, "block_sizing_preference"
        )
        green_sm = (
            None
            if green_context_sm_count is None
            else _positive_int(green_context_sm_count, "green_context_sm_count")
        )
        if not isinstance(enable_device_conditional_graph, bool):
            raise TypeError("enable_device_conditional_graph must be a bool.")
        if not isinstance(enable_gdrcopy_status, bool):
            raise TypeError("enable_gdrcopy_status must be a bool.")
        topo = _topological_stage_order(stage_tuple, edge_tuple)

        self.pipeline_id = pid
        self.stages = stage_tuple
        self.edges = edge_tuple
        self.execution_mode = mode
        self.default_alignment_bytes = alignment
        self.block_size = bsize
        self.resources = resources
        self.candidate_block_sizes = tuple(sorted(candidates))
        self.block_sizing_preference = pref
        self.green_context_sm_count = green_sm
        self.enable_device_conditional_graph = enable_device_conditional_graph
        self.enable_gdrcopy_status = enable_gdrcopy_status
        self.topological_order = topo
        self.plan_fingerprint = canonical_fingerprint(self.to_payload())

    @classmethod
    def sequential(
        cls,
        pipeline_id: str,
        stages: Sequence[PipelineStageSpec],
        /,
        *,
        execution_mode: PipelineExecutionMode = "eager-jax",
        default_alignment_bytes: int = 128,
        block_size: int = 1,
        resources: ResourceRequest | None = None,
        candidate_block_sizes: Sequence[int] = (),
        block_sizing_preference: BlockSizingPreference = "largest-feasible",
        green_context_sm_count: int | None = None,
        enable_device_conditional_graph: bool = False,
        enable_gdrcopy_status: bool = False,
    ) -> CompiledPipelinePlan:
        """Build a linear chain connecting consecutive stages in order."""
        stage_tuple = tuple(stages)
        edges = tuple(
            PipelineEdgeSpec(
                f"{stage_tuple[index].stage_id}_to_{stage_tuple[index + 1].stage_id}",
                stage_tuple[index].stage_id,
                stage_tuple[index + 1].stage_id,
            )
            for index in range(len(stage_tuple) - 1)
        )
        return cls(
            pipeline_id,
            stage_tuple,
            edges,
            execution_mode=execution_mode,
            default_alignment_bytes=default_alignment_bytes,
            block_size=block_size,
            resources=resources,
            candidate_block_sizes=candidate_block_sizes,
            block_sizing_preference=block_sizing_preference,
            green_context_sm_count=green_context_sm_count,
            enable_device_conditional_graph=enable_device_conditional_graph,
            enable_gdrcopy_status=enable_gdrcopy_status,
        )

    def stage(self, stage_id: str, /) -> PipelineStageSpec:
        for item in self.stages:
            if item.stage_id == stage_id:
                return item
        raise KeyError(f"Pipeline {self.pipeline_id!r} has no stage {stage_id!r}.")

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": "compiled-pipeline-plan",
            "pipeline_id": self.pipeline_id,
            "execution_mode": self.execution_mode,
            "default_alignment_bytes": self.default_alignment_bytes,
            "block_size": self.block_size,
            "resources": (None if self.resources is None else self.resources.resource_id),
            "candidate_block_sizes": list(self.candidate_block_sizes),
            "block_sizing_preference": self.block_sizing_preference,
            "green_context_sm_count": self.green_context_sm_count,
            "enable_device_conditional_graph": self.enable_device_conditional_graph,
            "enable_gdrcopy_status": self.enable_gdrcopy_status,
            "stages": [stage.stage_fingerprint for stage in self.stages],
            "edges": [edge.edge_fingerprint for edge in self.edges],
            "topological_order": list(self.topological_order),
        }


@final
class PipelineStepEvidence(StrictModule, NonTrainableState):
    """Consumer-visible evidence emitted by one compiled pipeline step."""

    execution_mode: PipelineExecutionMode = eqx.field(static=True)
    status: PipelineStepStatus = eqx.field(static=True)
    step_index: int = eqx.field(static=True)
    zero_copy_edge_count: int = eqx.field(static=True)
    staged_copy_edge_count: int = eqx.field(static=True)
    graph_replay_count: int = eqx.field(static=True)
    dynamic_upload_bytes: int = eqx.field(static=True)
    elapsed_ns: int = eqx.field(static=True)
    step_latency_budget_ns: int | None = eqx.field(static=True)
    overrun: bool = eqx.field(static=True)
    captured_child_graph_count: int = eqx.field(static=True)
    green_context_active: bool = eqx.field(static=True)
    gdrcopy_status_active: bool = eqx.field(static=True)
    stage_order: tuple[str, ...] = eqx.field(static=True)


@final
class PreparedCompiledPipeline(StrictModule, NonTrainableState):
    """Prepared, budget-admitted, arena-resolved compiled execution pipeline."""

    plan: CompiledPipelinePlan
    execution_mode: PipelineExecutionMode = eqx.field(static=True)
    admitted_block_size: int = eqx.field(static=True)
    block_sizing_plan: BlockSizingPlan | None
    edge_copy_modes: tuple[tuple[str, ConnectionCopyMode], ...] = eqx.field(static=True)
    buffer_plan: PipelineBufferPlan
    warmed_up: bool = eqx.field(static=True)
    captured_child_stages: tuple[str, ...] = eqx.field(static=True)
    cuda_component_hash: str | None = eqx.field(static=True)
    cuda_partition: int | None = eqx.field(static=True)
    cuda_handle_id: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    def copy_mode_for(self, edge_id: str, /) -> ConnectionCopyMode:
        for candidate, mode in self.edge_copy_modes:
            if candidate == edge_id:
                return mode
        raise KeyError(
            f"Prepared pipeline {self.plan.pipeline_id!r} has no edge {edge_id!r}."
        )

    @property
    def zero_copy_edge_count(self) -> int:
        return sum(1 for _, mode in self.edge_copy_modes if mode == "zero-copy")

    @property
    def staged_copy_edge_count(self) -> int:
        return sum(1 for _, mode in self.edge_copy_modes if mode == "staged-copy")


def _admit_execution_mode(plan: CompiledPipelinePlan, /) -> tuple[str | None, int | None]:
    match plan.execution_mode:
        case "eager-jax":
            missing = [stage.stage_id for stage in plan.stages if stage.fn is None]
            if missing:
                raise ExecutionAdmissionError(
                    "Pipeline mode 'eager-jax' requires a callable fn on every stage; "
                    f"missing on {missing!r}."
                )
            return None, None
        case "cuda-stream" | "cuda-graph":
            try:
                component = load_cuda_component("graph_pipeline")
            except CudaNativeUnavailableError as error:
                raise ExecutionAdmissionError(
                    f"Pipeline execution mode {plan.execution_mode!r} requires CUDA "
                    f"native component 'graph_pipeline': {error}"
                ) from error
            return component.build_hash, cuda_partition_key(plan.plan_fingerprint)
        case _:
            assert_never(plan.execution_mode)


def _negotiate_pipeline_edges(
    plan: CompiledPipelinePlan, /
) -> tuple[tuple[str, ConnectionCopyMode], ...]:
    stage_map = {stage.stage_id: stage for stage in plan.stages}
    return tuple(
        (
            edge.edge_id,
            negotiate_port_copy_mode(
                stage_map[edge.source_stage_id].output_contract,
                stage_map[edge.target_stage_id].input_contract,
            ),
        )
        for edge in plan.edges
    )


def _admit_budget_and_layout(
    plan: CompiledPipelinePlan, /
) -> tuple[int, BlockSizingPlan | None, PipelineBufferPlan]:
    block_sizing_plan: BlockSizingPlan | None = None
    admitted_block_size = plan.block_size
    if plan.resources is not None:
        candidates = (
            plan.candidate_block_sizes
            if plan.candidate_block_sizes
            else (plan.block_size,)
        )
        models = tuple(stage.to_resource_model() for stage in plan.stages)
        block_sizing_plan = plan_execution_block_size(
            plan.resources,
            BlockSizingObjective(candidates, models, prefer=plan.block_sizing_preference),
        )
        admitted_block_size = block_sizing_plan.block_size

    stage_map = {stage.stage_id: stage for stage in plan.stages}
    requirements: list[StageBufferRequirement] = []
    for stage_id in plan.topological_order:
        requirements.extend(stage_map[stage_id].buffer_requirements(admitted_block_size))
    buffer_plan = resolve_pipeline_buffer_plan(
        requirements, default_alignment_bytes=plan.default_alignment_bytes
    )
    if plan.resources is not None:
        _verify_arena_against_request(plan.resources, buffer_plan)
    return admitted_block_size, block_sizing_plan, buffer_plan


def _verify_arena_against_request(
    request: ResourceRequest, buffer_plan: PipelineBufferPlan, /
) -> None:
    if (
        request.maximum_device_bytes is not None
        and buffer_plan.total_device_bytes > request.maximum_device_bytes
    ):
        raise MemoryBudgetError(
            "maximum_device_bytes",
            buffer_plan.total_device_bytes,
            request.maximum_device_bytes,
            detail="aligned five-tier pipeline arena exceeds device memory cap",
        )
    if (
        request.maximum_host_bytes is not None
        and buffer_plan.total_host_bytes > request.maximum_host_bytes
    ):
        raise MemoryBudgetError(
            "maximum_host_bytes",
            buffer_plan.total_host_bytes,
            request.maximum_host_bytes,
            detail="aligned five-tier pipeline arena exceeds host memory cap",
        )
    combined = buffer_plan.total_device_bytes + buffer_plan.total_host_bytes
    if combined > request.memory_bytes:
        raise MemoryBudgetError(
            "memory_bytes",
            combined,
            request.memory_bytes,
            detail="aligned five-tier pipeline arena exceeds total memory cap",
        )


def _execute_eager_dag(
    plan: CompiledPipelinePlan,
    edge_copy_modes: Mapping[str, ConnectionCopyMode],
    inputs: Mapping[str, Any],
    dynamic_params: Mapping[str, Any] | None,
    /,
) -> dict[str, Any]:
    stage_map = {stage.stage_id: stage for stage in plan.stages}
    incoming_by_target: dict[str, list[PipelineEdgeSpec]] = {
        stage.stage_id: [] for stage in plan.stages
    }
    for edge in plan.edges:
        incoming_by_target[edge.target_stage_id].append(edge)

    outputs: dict[str, Any] = {}
    for stage_id in plan.topological_order:
        stage = stage_map[stage_id]
        if stage.fn is None:
            raise ExecutionAdmissionError(f"Stage {stage_id!r} has no eager callable fn.")
        stage_input = _gather_stage_input(
            stage_id, incoming_by_target[stage_id], edge_copy_modes, inputs, outputs
        )
        params = None if dynamic_params is None else dynamic_params.get(stage_id)
        outputs[stage_id] = stage.fn(stage_input, params)
    return outputs


def _gather_stage_input(
    stage_id: str,
    incoming: Sequence[PipelineEdgeSpec],
    edge_copy_modes: Mapping[str, ConnectionCopyMode],
    external_inputs: Mapping[str, Any],
    stage_outputs: Mapping[str, Any],
    /,
) -> Any:
    has_external = stage_id in external_inputs
    if not incoming:
        if not has_external:
            raise KeyError(
                f"Missing required external input for root stage {stage_id!r}."
            )
        return external_inputs[stage_id]

    transferred: list[tuple[str, Any]] = []
    for edge in incoming:
        raw_value = stage_outputs[edge.source_stage_id]
        mode = edge_copy_modes[edge.edge_id]
        match mode:
            case "zero-copy":
                value = raw_value
            case "staged-copy":
                value = _stage_copy_tree(raw_value)
            case _:
                assert_never(mode)
        transferred.append((edge.target_port, value))

    if len(transferred) == 1 and not has_external:
        return transferred[0][1]
    combined = dict(transferred)
    if has_external:
        combined["external"] = external_inputs[stage_id]
    return combined


def _pack_u8_payload(value: Any, /) -> tuple[Array, tuple[int, ...], np.dtype[Any]]:
    array = jnp.asarray(value)
    flat_bytes = jax.lax.bitcast_convert_type(array.reshape(-1), jnp.uint8).reshape(-1)
    return flat_bytes, array.shape, array.dtype


def _unpack_u8_payload(
    raw_bytes: Array, shape: tuple[int, ...], dtype: np.dtype[Any], /
) -> Array:
    itemsize = dtype.itemsize
    if itemsize == 1:
        return jax.lax.bitcast_convert_type(raw_bytes, dtype).reshape(shape)
    return jax.lax.bitcast_convert_type(raw_bytes.reshape(-1, itemsize), dtype).reshape(
        shape
    )


def _cuda_capture_child_graphs(
    plan: CompiledPipelinePlan,
    partition: int,
    warmup_inputs: Mapping[str, Any] | None,
    /,
) -> tuple[int, tuple[str, ...]]:
    child_stages = tuple(
        stage.stage_id
        for stage in plan.stages
        if stage.stage_kind == "captured-child-graph"
    )
    if not child_stages or warmup_inputs is None:
        return 0, child_stages
    root_id = plan.topological_order[0]
    if root_id not in warmup_inputs:
        return 0, child_stages
    payload_u8, _, _ = _pack_u8_payload(warmup_inputs[root_id])
    capture_call = jax.ffi.ffi_call(
        "phydrax_graph_pipeline_capture_child",
        (
            jax.ShapeDtypeStruct(payload_u8.shape, jnp.uint8),
            jax.ShapeDtypeStruct((2,), jnp.int64),
        ),
    )
    handle_id = 0
    for _ in child_stages:
        _, info = capture_call(
            payload_u8,
            partition=partition,
            handle_id=handle_id,
            alignment=plan.default_alignment_bytes,
        )
        handle_id = int(np.asarray(jax.device_get(info))[0])
    return handle_id, child_stages


def _execute_cuda_pipeline(
    prepared: PreparedCompiledPipeline,
    inputs: Mapping[str, Any],
    dynamic_params: Mapping[str, Any] | None,
    step_index: int,
    /,
) -> tuple[dict[str, Any], PipelineStepEvidence]:
    if prepared.cuda_component_hash is None or prepared.cuda_partition is None:
        raise ExecutionAdmissionError(
            f"Prepared pipeline {prepared.plan.pipeline_id!r} lacks an admitted "
            "CUDA 'graph_pipeline' component."
        )
    root_id = prepared.plan.topological_order[0]
    if root_id not in inputs:
        raise KeyError(f"Missing required pipeline input for stage {root_id!r}.")
    payload_u8, orig_shape, orig_dtype = _pack_u8_payload(inputs[root_id])
    if dynamic_params is not None and root_id in dynamic_params:
        desc_u8, _, _ = _pack_u8_payload(dynamic_params[root_id])
    else:
        desc_size = max(1, prepared.buffer_plan.dynamic_upload_bytes)
        desc_u8 = jnp.zeros((desc_size,), dtype=jnp.uint8)

    mode_code = 1 if prepared.execution_mode == "cuda-graph" else 0
    enable_gdrcopy = (
        1 if (prepared.plan.enable_gdrcopy_status and sys.platform == "linux") else 0
    )
    green_sm = (
        0
        if prepared.plan.green_context_sm_count is None
        else prepared.plan.green_context_sm_count
    )
    static_desc_bytes = prepared.buffer_plan.tier_size("static-desc-device")

    start_ns = time.perf_counter_ns()
    exec_call = jax.ffi.ffi_call(
        "phydrax_graph_pipeline_execute",
        (
            jax.ShapeDtypeStruct(payload_u8.shape, jnp.uint8),
            jax.ShapeDtypeStruct((4,), jnp.int64),
        ),
    )
    out_u8, metrics = exec_call(
        payload_u8,
        desc_u8,
        partition=prepared.cuda_partition,
        handle_id=prepared.cuda_handle_id,
        mode=mode_code,
        alignment=prepared.plan.default_alignment_bytes,
        green_ctx_sm_count=green_sm,
        enable_gdrcopy=enable_gdrcopy,
        static_desc_bytes=static_desc_bytes,
    )
    metrics_host = np.asarray(jax.device_get(metrics), dtype=np.int64)
    elapsed_ns = max(0, time.perf_counter_ns() - start_ns)

    restored = _unpack_u8_payload(out_u8, orig_shape, orig_dtype)
    outputs = {prepared.plan.topological_order[-1]: restored}
    budget = (
        None
        if prepared.plan.resources is None
        else prepared.plan.resources.maximum_step_latency_ns
    )
    overrun = budget is not None and elapsed_ns > budget
    status: PipelineStepStatus = "overrun" if overrun else "ok"
    return outputs, PipelineStepEvidence(
        execution_mode=prepared.execution_mode,
        status=status,
        step_index=step_index,
        zero_copy_edge_count=prepared.zero_copy_edge_count,
        staged_copy_edge_count=prepared.staged_copy_edge_count,
        graph_replay_count=int(metrics_host[0]),
        dynamic_upload_bytes=int(metrics_host[1]),
        elapsed_ns=elapsed_ns,
        step_latency_budget_ns=budget,
        overrun=overrun,
        captured_child_graph_count=len(prepared.captured_child_stages),
        green_context_active=bool(metrics_host[2]),
        gdrcopy_status_active=bool(metrics_host[3]),
        stage_order=prepared.plan.topological_order,
    )


@checked
def prepare_compiled_pipeline(
    plan: CompiledPipelinePlan,
    /,
    *,
    warmup_inputs: Mapping[str, Any] | None = None,
    warmup_params: Mapping[str, Any] | None = None,
) -> PreparedCompiledPipeline:
    """Admit backend, negotiate copy modes, check budgets, lay out arena, and warm up."""
    cuda_hash, partition = _admit_execution_mode(plan)
    edge_copy_modes = _negotiate_pipeline_edges(plan)
    admitted_block_size, block_sizing_plan, buffer_plan = _admit_budget_and_layout(plan)

    warmed_up = False
    captured_child_stages: tuple[str, ...] = ()
    cuda_handle_id = 0
    match plan.execution_mode:
        case "eager-jax":
            if warmup_inputs is not None:
                _execute_eager_dag(
                    plan, dict(edge_copy_modes), warmup_inputs, warmup_params
                )
                warmed_up = True
        case "cuda-stream":
            warmed_up = warmup_inputs is not None
        case "cuda-graph":
            if partition is None:
                raise ExecutionAdmissionError(
                    "CUDA graph pipeline preparation lacked a valid partition key."
                )
            cuda_handle_id, captured_child_stages = _cuda_capture_child_graphs(
                plan, partition, warmup_inputs
            )
            warmed_up = warmup_inputs is not None
        case _:
            assert_never(plan.execution_mode)

    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-compiled-pipeline",
            "plan": plan.plan_fingerprint,
            "execution_mode": plan.execution_mode,
            "admitted_block_size": admitted_block_size,
            "edge_copy_modes": [[eid, mode] for eid, mode in edge_copy_modes],
            "buffer_plan": buffer_plan.plan_id,
            "cuda_component_hash": cuda_hash,
        }
    )
    return PreparedCompiledPipeline(
        plan=plan,
        execution_mode=plan.execution_mode,
        admitted_block_size=admitted_block_size,
        block_sizing_plan=block_sizing_plan,
        edge_copy_modes=edge_copy_modes,
        buffer_plan=buffer_plan,
        warmed_up=warmed_up,
        captured_child_stages=captured_child_stages,
        cuda_component_hash=cuda_hash,
        cuda_partition=partition,
        cuda_handle_id=cuda_handle_id,
        prepared_id=prepared_id,
    )


@checked
def execute_compiled_pipeline(
    prepared: PreparedCompiledPipeline,
    inputs: Mapping[str, Any],
    /,
    *,
    dynamic_params: Mapping[str, Any] | None = None,
    step_index: int = 0,
) -> tuple[dict[str, Any], PipelineStepEvidence]:
    """Execute one steady-state step of a prepared compiled pipeline."""
    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping from stage IDs to stage inputs.")
    if dynamic_params is not None and not isinstance(dynamic_params, Mapping):
        raise TypeError("dynamic_params must be a mapping or None.")
    step = _nonnegative_int(step_index, "step_index")

    match prepared.execution_mode:
        case "eager-jax":
            start_ns = time.perf_counter_ns()
            outputs = _execute_eager_dag(
                prepared.plan, dict(prepared.edge_copy_modes), inputs, dynamic_params
            )
            elapsed_ns = max(0, time.perf_counter_ns() - start_ns)
            budget = (
                None
                if prepared.plan.resources is None
                else prepared.plan.resources.maximum_step_latency_ns
            )
            overrun = budget is not None and elapsed_ns > budget
            status: PipelineStepStatus = "overrun" if overrun else "ok"
            evidence = PipelineStepEvidence(
                execution_mode="eager-jax",
                status=status,
                step_index=step,
                zero_copy_edge_count=prepared.zero_copy_edge_count,
                staged_copy_edge_count=prepared.staged_copy_edge_count,
                graph_replay_count=0,
                dynamic_upload_bytes=prepared.buffer_plan.dynamic_upload_bytes,
                elapsed_ns=elapsed_ns,
                step_latency_budget_ns=budget,
                overrun=overrun,
                captured_child_graph_count=0,
                green_context_active=False,
                gdrcopy_status_active=False,
                stage_order=prepared.plan.topological_order,
            )
            return outputs, evidence
        case "cuda-stream" | "cuda-graph":
            return _execute_cuda_pipeline(prepared, inputs, dynamic_params, step)
        case _:
            assert_never(prepared.execution_mode)


__all__ = (
    "CompiledPipelinePlan",
    "PipelineEdgeSpec",
    "PipelineExecutionMode",
    "PipelineStageKind",
    "PipelineStageSpec",
    "PipelineStepEvidence",
    "PipelineStepStatus",
    "PreparedCompiledPipeline",
    "execute_compiled_pipeline",
    "prepare_compiled_pipeline",
)
