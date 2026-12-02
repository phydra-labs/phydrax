#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Plan and execute host-orchestrated JAX DAGs and native CUDA copy chains."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from threading import Lock
from types import TracebackType
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._cuda_native import (
    CudaNativeUnavailableError,
    load_cuda_component,
    release_cuda_entries,
    release_cuda_partition,
)
from ._execution_device import device_platform
from ._execution_plan import (
    BufferAddressContract,
    ConnectionCopyMode,
    negotiate_port_copy_mode,
    PipelineBufferPlan,
    resolve_pipeline_buffer_plan,
    StageBufferRequirement,
)
from ._execution_resources import (
    _plan_execution_block_size,
    BlockSizingObjective,
    BlockSizingPlan,
    BlockSizingPreference,
    ExecutionAdmissionError,
    ResourceRequest,
    StageResourceModel,
)
from ._fingerprint import canonical_fingerprint
from ._jax_context import inside_jax_transformation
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
        if dst_port == "external":
            raise ValueError(
                "Pipeline target port 'external' is reserved for external input."
            )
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

    ready = [index for index, stage in enumerate(stages) if indegree[stage.stage_id] == 0]
    resolved: list[str] = []
    while ready:
        current = stages[heappop(ready)].stage_id
        resolved.append(current)
        for target in outgoing[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                heappush(ready, order_index[target])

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


_CUDA_PARTITIONS = count(1)
_CUDA_COPY_TARGET = "memcpy"


@dataclass(eq=False, slots=True)
class _CudaPipeline:
    partition: int
    handle: int
    device: jax.Device
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    lock: Lock = field(default_factory=Lock)
    closed: bool = False
    replays: int = 0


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
    _cuda: _CudaPipeline | None = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    def close(self) -> None:
        """Release this prepared pipeline's native resources, if any."""
        cuda = self._cuda
        if cuda is not None:
            with cuda.lock:
                if not cuda.closed:
                    release_cuda_entries("graph_pipeline", cuda.partition, (cuda.handle,))
                    cuda.closed = True

    def __enter__(self) -> PreparedCompiledPipeline:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None:
        if exc is None:
            self.close()
        else:
            try:
                self.close()
            except Exception as cleanup:
                exc.add_note(f"Native pipeline cleanup failed: {cleanup}")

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


def _validate_native_route(
    plan: CompiledPipelinePlan,
    edge_copy_modes: tuple[tuple[str, ConnectionCopyMode], ...],
    /,
) -> tuple[str, int, tuple[str, ...]]:
    stage_map = {stage.stage_id: stage for stage in plan.stages}
    ordered_stages = tuple(stage_map[stage_id] for stage_id in plan.topological_order)
    expected = tuple(zip(plan.topological_order, plan.topological_order[1:]))
    actual = {(edge.source_stage_id, edge.target_stage_id) for edge in plan.edges}
    if (
        len(plan.edges) != len(expected)
        or actual != set(expected)
        or any(
            edge.source_port != "output" or edge.target_port != "input"
            for edge in plan.edges
        )
    ):
        raise ExecutionAdmissionError(
            "Native CUDA requires a linear chain of default ports."
        )
    if any(mode != "zero-copy" for _, mode in edge_copy_modes):
        raise ExecutionAdmissionError(
            "Native CUDA supports only zero-copy internal edges."
        )
    if (
        plan.green_context_sm_count is not None
        or plan.enable_device_conditional_graph
        or plan.enable_gdrcopy_status
    ):
        raise ExecutionAdmissionError(
            "Native copy pipelines do not support Green Context, conditional graphs, or GDRCopy status."
        )
    if plan.block_size != 1 or plan.candidate_block_sizes:
        raise ExecutionAdmissionError(
            "Native copy pipelines use one fixed warmup tensor, not block sizing."
        )
    if (
        ordered_stages[0].input_contract.requires_fixed_address
        or ordered_stages[-1].output_contract.provides_fixed_address
    ):
        raise ExecutionAdmissionError(
            "Native CUDA does not guarantee fixed XLA boundary addresses."
        )
    alignment = plan.default_alignment_bytes
    route: list[str] = []
    children: list[str] = []
    for stage in ordered_stages:
        if stage.fn is not None or stage.child_capture_fn is not None:
            raise ExecutionAdmissionError(
                f"Native CUDA cannot dispatch callbacks on stage {stage.stage_id!r}."
            )
        if stage.ffi_target != _CUDA_COPY_TARGET or stage.stage_kind == "jax-callable":
            raise ExecutionAdmissionError(
                f"Native CUDA stage {stage.stage_id!r} requires a native stage with ffi_target='memcpy'."
            )
        if (
            stage.static_descriptor_bytes
            or stage.dynamic_descriptor_bytes
            or stage.per_item_device_bytes
            or stage.per_item_host_bytes
            or stage.per_item_latency_ns
            or stage.device_tensor_bytes
        ):
            raise ExecutionAdmissionError(
                f"Native copy stage {stage.stage_id!r} takes no descriptors or declared buffers; "
                "its arena is sized from the warmup tensor."
            )
        for contract in (stage.input_contract, stage.output_contract):
            if contract.memory_space != "device":
                raise ExecutionAdmissionError("Native CUDA requires device-memory ports.")
            alignment = max(alignment, contract.alignment_bytes)
        if stage.stage_kind == "captured-child-graph":
            if plan.execution_mode != "cuda-graph":
                raise ExecutionAdmissionError(
                    "Captured child copies require execution_mode='cuda-graph'."
                )
            children.append(stage.stage_id)
            route.append("c")
        else:
            route.append("m")
    if alignment > 256:
        raise ExecutionAdmissionError(
            "Native CUDA arena alignment must not exceed 256 bytes."
        )
    return "".join(route), alignment, tuple(children)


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


def _eager_layout(
    plan: CompiledPipelinePlan, /
) -> tuple[int, BlockSizingPlan | None, PipelineBufferPlan]:
    stage_map = {stage.stage_id: stage for stage in plan.stages}
    stages = tuple(stage_map[stage_id] for stage_id in plan.topological_order)

    def layout(size: int) -> PipelineBufferPlan:
        return resolve_pipeline_buffer_plan(
            tuple(req for stage in stages for req in stage.buffer_requirements(size)),
            default_alignment_bytes=plan.default_alignment_bytes,
        )

    if plan.resources is None:
        if plan.candidate_block_sizes:
            raise ExecutionAdmissionError(
                "Candidate block sizes require a resource request."
            )
        return plan.block_size, None, layout(plan.block_size)

    models = tuple(stage.to_resource_model() for stage in stages)
    layouts: dict[int, PipelineBufferPlan] = {}

    def alignment_overhead(size: int) -> tuple[int, int]:
        buffer_plan = layout(size)
        layouts[size] = buffer_plan
        raw_device = sum(
            model.fixed_device_bytes + model.per_item_device_bytes * size
            for model in models
        )
        raw_host_arena = sum(model.fixed_host_bytes for model in models)
        return (
            buffer_plan.total_device_bytes - raw_device,
            buffer_plan.total_host_bytes - raw_host_arena,
        )

    sizing = _plan_execution_block_size(
        plan.resources,
        BlockSizingObjective(
            plan.candidate_block_sizes or (plan.block_size,),
            models,
            prefer=plan.block_sizing_preference,
        ),
        arena_overhead=alignment_overhead,
    )
    return sizing.block_size, sizing, layouts[sizing.block_size]


def _validate_inputs(
    plan: CompiledPipelinePlan,
    inputs: Mapping[str, Any],
    params: Mapping[str, Any] | None,
    /,
) -> None:
    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping from stage IDs to stage inputs.")
    if params is not None and not isinstance(params, Mapping):
        raise TypeError("dynamic parameters must be a mapping or None.")
    stage_ids = set(plan.topological_order)
    targets = {edge.target_stage_id for edge in plan.edges}
    for stage_id in inputs:
        if stage_id not in stage_ids:
            raise KeyError(f"Unknown pipeline input stage {stage_id!r}.")
    if params is not None:
        for stage_id in params:
            if stage_id not in stage_ids:
                raise KeyError(f"Unknown pipeline parameter stage {stage_id!r}.")
    for stage_id in plan.topological_order:
        if stage_id not in targets and stage_id not in inputs:
            raise KeyError(
                f"Missing required external input for root stage {stage_id!r}."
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
        return external_inputs[stage_id]

    transferred: list[tuple[str, Any]] = []
    for edge in incoming:
        raw_value = stage_outputs[edge.source_stage_id]
        if edge.source_port != "output":
            if not isinstance(raw_value, Mapping):
                raise TypeError(
                    f"Named source port {edge.source_port!r} on edge {edge.edge_id!r} "
                    "requires a mapping output."
                )
            raw_value = raw_value[edge.source_port]
        mode = edge_copy_modes[edge.edge_id]
        match mode:
            case "zero-copy":
                value = raw_value
            case "staged-copy":
                value = _stage_copy_tree(raw_value)
            case _:
                assert_never(mode)
        transferred.append((edge.target_port, value))

    if len(transferred) == 1 and transferred[0][0] == "input" and not has_external:
        return transferred[0][1]
    combined = dict(transferred)
    if has_external:
        combined["external"] = external_inputs[stage_id]
    return combined


def _native_payload(
    root_id: str, inputs: Mapping[str, Any], params: Mapping[str, Any] | None, /
) -> tuple[Array, jax.Device]:
    if params or set(inputs) != {root_id}:
        raise ExecutionAdmissionError(
            "Native CUDA requires only the root tensor and no parameters."
        )
    payload = inputs[root_id]
    if not isinstance(payload, Array):
        raise TypeError("Native CUDA requires a JAX array on a CUDA device.")
    if payload.size == 0 or not isinstance(payload.dtype, np.dtype):
        raise ValueError("Native CUDA requires a nonempty tensor with a standard dtype.")
    devices = payload.devices()
    if len(devices) != 1 or not payload.is_fully_addressable:
        raise ExecutionAdmissionError(
            "Native CUDA requires a single addressable CUDA device."
        )
    device = next(iter(devices))
    if device_platform(device) != "cuda":
        raise ExecutionAdmissionError("Native CUDA requires a CUDA-resident tensor.")
    return payload, device


def _cuda_call(
    payload: Array,
    partition: int,
    handle: int,
    graph: bool,
    /,
    *,
    alignment: int = 1,
    route: str = "",
) -> tuple[Array, Array]:
    call = jax.ffi.ffi_call(
        "phydrax_graph_pipeline_execute",
        (
            jax.ShapeDtypeStruct(payload.shape, payload.dtype),
            jax.ShapeDtypeStruct((int(handle == 0),), jnp.int32),
        ),
        has_side_effect=True,
    )
    output, token = call(
        payload,
        partition=np.int64(partition),
        handle_id=np.int64(handle),
        graph=np.int64(graph),
        alignment=np.int64(alignment),
        route=route,
    )
    return output, token


def _native_layout(
    plan: CompiledPipelinePlan, payload_bytes: int, alignment: int, /
) -> tuple[BlockSizingPlan | None, PipelineBufferPlan]:
    root = plan.topological_order[0]
    buffer_plan = resolve_pipeline_buffer_plan(
        (
            StageBufferRequirement(root, "input-tensor", "device-tensors", payload_bytes),
            *(
                StageBufferRequirement(
                    stage, "output-tensor", "device-tensors", payload_bytes
                )
                for stage in plan.topological_order
            ),
        ),
        default_alignment_bytes=alignment,
    )
    if plan.resources is None:
        return None, buffer_plan
    models = tuple(
        StageResourceModel(
            stage.stage_id,
            fixed_device_bytes=payload_bytes,
            fixed_latency_ns=stage.estimated_latency_ns,
        )
        for stage in plan.stages
    )
    return _plan_execution_block_size(
        plan.resources,
        BlockSizingObjective(
            (1,),
            models,
            shared_overhead_device_bytes=buffer_plan.total_device_bytes
            - len(models) * payload_bytes,
        ),
    ), buffer_plan


def _warm_up_cuda(
    payload: Array, device: jax.Device, graph: bool, alignment: int, route: str, /
) -> _CudaPipeline:
    partition = next(_CUDA_PARTITIONS)
    try:
        _, token = _cuda_call(
            payload, partition, 0, graph, alignment=alignment, route=route
        )
        handle = int(np.asarray(jax.device_get(token))[0])
    except Exception as error:
        try:
            release_cuda_partition("graph_pipeline", partition)
        except Exception as cleanup:
            error.add_note(f"Native pipeline cleanup failed: {cleanup}")
        raise ExecutionAdmissionError(
            f"Native CUDA pipeline warmup failed: {error}"
        ) from error
    return _CudaPipeline(partition, handle, device, payload.shape, payload.dtype)


def _execute_cuda_pipeline(
    prepared: PreparedCompiledPipeline,
    inputs: Mapping[str, Any],
    dynamic_params: Mapping[str, Any] | None,
    /,
) -> tuple[dict[str, Any], int]:
    cuda = prepared._cuda
    if cuda is None:
        raise RuntimeError("Native CUDA preparation has no resource owner.")
    payload, device = _native_payload(
        prepared.plan.topological_order[0], inputs, dynamic_params
    )
    if (device, payload.shape, payload.dtype) != (cuda.device, cuda.shape, cuda.dtype):
        raise ValueError(
            "Native CUDA execution requires the prepared device, shape, and dtype."
        )
    graph = prepared.execution_mode == "cuda-graph"
    with cuda.lock:
        if cuda.closed:
            raise ExecutionAdmissionError("The prepared CUDA pipeline is closed.")
        output, _ = _cuda_call(payload, cuda.partition, cuda.handle, graph)
        output.block_until_ready()
        if graph:
            cuda.replays += 1
        return {prepared.plan.topological_order[-1]: output}, cuda.replays


@checked
def prepare_compiled_pipeline(
    plan: CompiledPipelinePlan,
    /,
    *,
    warmup_inputs: Mapping[str, Any] | None = None,
    warmup_params: Mapping[str, Any] | None = None,
) -> PreparedCompiledPipeline:
    """Admit resources and prepare the chosen route; native CUDA requires warmup."""
    if inside_jax_transformation():
        raise TypeError("Pipeline preparation must run outside JAX transformations.")
    if warmup_inputs is None and warmup_params is not None:
        raise ValueError("warmup_params requires warmup_inputs.")
    if plan.resources is not None and plan.resources.memory_envelope == "certified":
        raise ExecutionAdmissionError(
            "Compiled pipelines provide declared budgets, not a certified memory envelope."
        )
    edge_copy_modes = _negotiate_pipeline_edges(plan)
    cuda_hash = None
    cuda = None
    captured_child_stages: tuple[str, ...] = ()
    match plan.execution_mode:
        case "eager-jax":
            for stage in plan.stages:
                if (
                    stage.stage_kind != "jax-callable"
                    or stage.fn is None
                    or stage.ffi_target is not None
                    or stage.child_capture_fn is not None
                ):
                    raise ExecutionAdmissionError(
                        f"Eager-JAX stage {stage.stage_id!r} requires only a JAX callable fn."
                    )
            admitted_block_size, block_sizing_plan, buffer_plan = _eager_layout(plan)
            if warmup_inputs is not None:
                _validate_inputs(plan, warmup_inputs, warmup_params)
                jax.block_until_ready(
                    _execute_eager_dag(
                        plan, dict(edge_copy_modes), warmup_inputs, warmup_params
                    )
                )
        case "cuda-stream" | "cuda-graph":
            route, alignment, captured_child_stages = _validate_native_route(
                plan, edge_copy_modes
            )
            try:
                cuda_hash = load_cuda_component("graph_pipeline").build_hash
            except CudaNativeUnavailableError as error:
                raise ExecutionAdmissionError(
                    f"Pipeline mode {plan.execution_mode!r} requires CUDA native component 'graph_pipeline': {error}"
                ) from error
            if warmup_inputs is None:
                raise ExecutionAdmissionError(
                    "Native CUDA preparation requires warmup_inputs."
                )
            _validate_inputs(plan, warmup_inputs, warmup_params)
            payload, device = _native_payload(
                plan.topological_order[0], warmup_inputs, warmup_params
            )
            block_sizing_plan, buffer_plan = _native_layout(
                plan, payload.nbytes, alignment
            )
            admitted_block_size = 1
            cuda = _warm_up_cuda(
                payload, device, plan.execution_mode == "cuda-graph", alignment, route
            )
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
            "cuda_shape": None if cuda is None else list(cuda.shape),
            "cuda_dtype": None if cuda is None else cuda.dtype.name,
        }
    )
    return PreparedCompiledPipeline(
        plan=plan,
        execution_mode=plan.execution_mode,
        admitted_block_size=admitted_block_size,
        block_sizing_plan=block_sizing_plan,
        edge_copy_modes=edge_copy_modes,
        buffer_plan=buffer_plan,
        warmed_up=warmup_inputs is not None,
        captured_child_stages=captured_child_stages,
        cuda_component_hash=cuda_hash,
        _cuda=cuda,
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
    """Execute a synchronous step and report wall-clock completion latency."""
    if inside_jax_transformation():
        raise TypeError("Pipeline steps must run outside JAX transformations.")
    _validate_inputs(prepared.plan, inputs, dynamic_params)
    step = _nonnegative_int(step_index, "step_index")
    start_ns = time.perf_counter_ns()
    match prepared.execution_mode:
        case "eager-jax":
            outputs = _execute_eager_dag(
                prepared.plan, dict(prepared.edge_copy_modes), inputs, dynamic_params
            )
            jax.block_until_ready(outputs)
            replays = 0
        case "cuda-stream" | "cuda-graph":
            outputs, replays = _execute_cuda_pipeline(prepared, inputs, dynamic_params)
        case _:
            assert_never(prepared.execution_mode)
    elapsed_ns = time.perf_counter_ns() - start_ns
    budget = (
        None
        if prepared.plan.resources is None
        else prepared.plan.resources.maximum_step_latency_ns
    )
    overrun = budget is not None and elapsed_ns > budget
    return outputs, PipelineStepEvidence(
        execution_mode=prepared.execution_mode,
        status="overrun" if overrun else "ok",
        step_index=step,
        zero_copy_edge_count=prepared.zero_copy_edge_count,
        staged_copy_edge_count=prepared.staged_copy_edge_count,
        graph_replay_count=replays,
        dynamic_upload_bytes=0,
        elapsed_ns=elapsed_ns,
        step_latency_budget_ns=budget,
        overrun=overrun,
        captured_child_graph_count=len(prepared.captured_child_stages),
        green_context_active=False,
        gdrcopy_status_active=False,
        stage_order=prepared.plan.topological_order,
    )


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
