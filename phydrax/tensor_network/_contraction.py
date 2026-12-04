#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from math import prod
from numbers import Integral
from time import perf_counter
from typing import assert_never, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from .._compute._contraction import (
    contraction_compute_available,
    tn_hypergraph_path,
)
from .._compute._runtime import ComputeStatus
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._precision import (
    precision_itemsize,
    PrecisionEvidenceEnvelope,
    PrecisionResolution,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..ein import contract, contract_path_shapes, get_symbol
from ..ein._contract import _ssa_to_linear
from ..typing import checked, parse
from ._contraction_provider import (
    ContractionExecutionPolicy,
    ContractionExecutor,
    ContractionPathPlanner,
)
from ._core import MatrixProductOperator, MatrixProductState
from ._precision import TensorNetworkPrecisionPolicy
from ._schedule import (
    build_contraction_schedule,
    ContractionSchedule,
    planner_search_state_bound,
    reverse_schedule_evidence,
    ReverseScheduleEvidence,
)
from ._topology import ContractionLeg, ContractionOperand, ContractionStructure


type ContractionOptimizer = Literal["greedy", "optimal", "hypergraph"]


class ContractionResourcePolicy(StrictModule):
    maximum_operand_elements: int = eqx.field(static=True)
    maximum_intermediate_elements: int = eqx.field(static=True)
    maximum_output_elements: int = eqx.field(static=True)
    maximum_workspace_bytes: int = eqx.field(static=True)
    maximum_flops: int = eqx.field(static=True)
    maximum_schedule_steps: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        /,
        *,
        maximum_operand_elements: int = 100_000_000,
        maximum_intermediate_elements: int = 100_000_000,
        maximum_output_elements: int = 100_000_000,
        maximum_workspace_bytes: int = 2**31,
        maximum_flops: int = 10**15,
        maximum_schedule_steps: int = 100_000,
    ) -> None:
        values = tuple(
            (
                maximum_operand_elements,
                maximum_intermediate_elements,
                maximum_output_elements,
                maximum_workspace_bytes,
                maximum_flops,
                maximum_schedule_steps,
            )
        )
        if any(
            not isinstance(value, Integral) or isinstance(value, bool) for value in values
        ):
            raise TypeError("Contraction resource limits must be integers.")
        if any(value < 1 for value in values):
            raise ValueError("Contraction resource limits must be positive.")
        self.maximum_operand_elements = values[0]
        self.maximum_intermediate_elements = values[1]
        self.maximum_output_elements = values[2]
        self.maximum_workspace_bytes = values[3]
        self.maximum_flops = values[4]
        self.maximum_schedule_steps = values[5]
        self.policy_id = canonical_fingerprint(
            {"kind": "contraction-resource-policy", "limits": values}
        )


class ContractionPlannerPolicy(StrictModule):
    maximum_search_states: int = eqx.field(static=True)
    maximum_planning_seconds: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        /,
        *,
        maximum_search_states: int = 250_000,
        maximum_planning_seconds: float = 30.0,
    ) -> None:
        states = positive_integer(maximum_search_states, "maximum_search_states")
        seconds = positive_finite_float(
            finite_real_scalar(maximum_planning_seconds, "maximum_planning_seconds"),
            "maximum_planning_seconds",
        )
        self.maximum_search_states = states
        self.maximum_planning_seconds = seconds
        self.policy_id = canonical_fingerprint(
            {
                "kind": "contraction-planner-policy",
                "maximum_search_states": states,
                "maximum_planning_seconds": seconds,
            }
        )


class ContractionCostEstimate(StrictModule):
    operand_elements: int = eqx.field(static=True)
    output_elements: int = eqx.field(static=True)
    largest_intermediate_elements: int = eqx.field(static=True)
    workspace_bytes: int = eqx.field(static=True)
    peak_live_elements: int = eqx.field(static=True)
    peak_live_bytes: int = eqx.field(static=True)
    estimated_flops: int = eqx.field(static=True)
    planner_search_bound: int = eqx.field(static=True)


class ContractionPlan(StrictModule):
    structure: ContractionStructure
    resources: ContractionResourcePolicy
    planner: ContractionPlannerPolicy
    precision: TensorNetworkPrecisionPolicy
    cost: ContractionCostEstimate
    schedule: ContractionSchedule
    equation: str = eqx.field(static=True)
    path: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    optimizer: str = eqx.field(static=True)
    dtype: str = eqx.field(static=True)
    exact: bool = eqx.field(static=True)
    claim: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    path_provenance: str = eqx.field(static=True)


class PreparedContraction(StrictModule):
    plan: ContractionPlan
    operands: tuple[Array, ...]
    numeric_version: Array
    prepared_id: str = eqx.field(static=True)
    operand_id: str = eqx.field(static=True)
    executor: ContractionExecutor


class ContractionExecutionEvidence(StrictModule):
    finite: Array
    accepted: Array
    precision_evidence: PrecisionEvidenceEnvelope = eqx.field(static=True)
    structure_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)
    replay_id: str = eqx.field(static=True)
    exact: bool = eqx.field(static=True)
    claim: str = eqx.field(static=True)
    peak_live_bytes: int = eqx.field(static=True)
    numeric_version: Array

    execution_id: str = eqx.field(static=True)
    provider: str = eqx.field(static=True)
    external_workspace_bound_bytes: int = eqx.field(static=True)
    external_cache_bound_bytes: int = eqx.field(static=True)
    vendor_host_bound_bytes: int | None = eqx.field(static=True)
    derivative_contract: str = eqx.field(static=True)


class ContractionResult(StrictModule):
    value: Array
    evidence: ContractionExecutionEvidence


class ReverseContractionResult(StrictModule):
    value: Array
    operand_cotangents: tuple[Array, ...]
    evidence: ContractionExecutionEvidence
    reverse_evidence: ReverseScheduleEvidence


class ContractionPlanCache(NonTrainableState):
    """Caller-owned, capacity-bounded host cache; no process-global cache exists."""

    def __init__(self, capacity: int = 32, /) -> None:
        if not isinstance(capacity, Integral) or isinstance(capacity, bool):
            raise TypeError("Contraction plan cache capacity must be an integer.")
        capacity_ = int(capacity)
        if capacity_ < 1:
            raise ValueError("Contraction plan cache capacity must be positive.")
        self.capacity = capacity_
        self._plans: OrderedDict[str, ContractionPlan] = OrderedDict()

    def lookup(self, key: str, /) -> ContractionPlan | None:
        return self._plans.get(str(key))

    @checked
    def store(self, key: str, plan: ContractionPlan, /) -> None:
        key_ = str(key)
        if key_ in self._plans:
            del self._plans[key_]
        elif len(self._plans) == self.capacity:
            self._plans.popitem(last=False)
        self._plans[key_] = plan

    def clear(self) -> None:
        self._plans.clear()

    def __len__(self) -> int:
        return len(self._plans)


def _hypergraph_contract_path(
    structure: ContractionStructure,
    equation: str,
    shapes: tuple[tuple[int, ...], ...],
    timeout: float,
    /,
) -> tuple[tuple[int, ...], ...]:
    deadline = perf_counter() + timeout
    if perf_counter() > deadline:
        raise TimeoutError("Contraction planning exceeded maximum_planning_seconds.")
    count = len(shapes)
    if count < 3:
        return (tuple(range(count)),)
    if contraction_compute_available():
        label_to_idx = {label: index for index, label in enumerate(structure.labels)}
        int64_max = int(np.iinfo(np.int64).max)
        if all(dim <= int64_max for dim in structure.dimensions):
            sizes = np.asarray(structure.dimensions, dtype=np.int64)
            offsets = np.empty((count + 1,), dtype=np.int64)
            offsets[0] = 0
            flat: list[int] = []
            for idx, operand in enumerate(structure.operands):
                flat.extend(label_to_idx[leg.label] for leg in operand.legs)
                offsets[idx + 1] = len(flat)
            in_labels = np.asarray(flat, dtype=np.int32)
            out_labels = np.asarray(
                [label_to_idx[label] for label in structure.outputs], dtype=np.int32
            )
            rem = deadline - perf_counter()
            if rem <= 0.0:
                raise TimeoutError(
                    "Contraction planning exceeded maximum_planning_seconds."
                )
            status, ssa_l, ssa_r, _, _ = tn_hypergraph_path(
                count,
                sizes,
                offsets,
                in_labels,
                out_labels,
                timeout_seconds=rem,
            )
            if status is ComputeStatus.TIMEOUT:
                raise TimeoutError(
                    "Contraction planning exceeded maximum_planning_seconds."
                )
            ssa_pairs = [
                (int(left), int(right))
                for left, right in zip(ssa_l.tolist(), ssa_r.tolist(), strict=True)
            ]
            return _ssa_to_linear(ssa_pairs, count, deadline=deadline)
    path, _ = contract_path_shapes(equation, shapes, optimize="greedy", deadline=deadline)
    return path


def _bounded_contract_path(
    equation: str,
    shapes: tuple[tuple[int, ...], ...],
    optimizer: Literal["greedy", "optimal"],
    timeout: float,
    /,
) -> tuple[tuple[int, ...], ...]:
    deadline = perf_counter() + timeout
    match optimizer:
        case "greedy" | "optimal":
            mode: Literal["greedy", "optimal"] = optimizer
        case _:
            assert_never(optimizer)
    path, _ = contract_path_shapes(equation, shapes, optimize=mode, deadline=deadline)
    return path


def _equation(structure: ContractionStructure, /) -> str:
    symbols = {label: get_symbol(index) for index, label in enumerate(structure.labels)}
    inputs = ",".join(
        "".join(symbols[leg.label] for leg in operand.legs)
        for operand in structure.operands
    )
    output = "".join(symbols[label] for label in structure.outputs)
    return f"{inputs}->{output}"


def _plan_cache_key(
    structure: ContractionStructure,
    resources: ContractionResourcePolicy,
    planner: ContractionPlannerPolicy,
    precision: TensorNetworkPrecisionPolicy,
    optimizer: str,
    dtype: str,
    path_identity: str,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "contraction-plan-request",
            "structure": structure.structure_id,
            "resources": resources.policy_id,
            "planner": planner.policy_id,
            "precision": precision.policy_id,
            "optimizer": optimizer,
            "dtype": dtype,
            "path_identity": path_identity,
        }
    )


def plan_contraction(
    structure: ContractionStructure,
    /,
    *,
    precision: TensorNetworkPrecisionPolicy | None = None,
    resources: ContractionResourcePolicy | None = None,
    planner: ContractionPlannerPolicy | None = None,
    cache: ContractionPlanCache | None = None,
    optimizer: str | None = None,
    dtype: str = "complex128",
    path: Sequence[Sequence[int]] | None = None,
    path_planner: ContractionPathPlanner | None = None,
) -> ContractionPlan:
    """Plan exactly, refusing search and execution resources before allocation."""

    if not isinstance(structure, ContractionStructure):
        raise TypeError("structure must be ContractionStructure.")
    precision_ = TensorNetworkPrecisionPolicy() if precision is None else precision
    resources_ = ContractionResourcePolicy() if resources is None else resources
    planner_ = ContractionPlannerPolicy() if planner is None else planner
    if not isinstance(precision_, TensorNetworkPrecisionPolicy):
        raise TypeError("precision must be TensorNetworkPrecisionPolicy or None.")
    if not isinstance(resources_, ContractionResourcePolicy):
        raise TypeError("resources must be ContractionResourcePolicy or None.")
    if not isinstance(planner_, ContractionPlannerPolicy):
        raise TypeError("planner must be ContractionPlannerPolicy or None.")
    if cache is not None and not isinstance(cache, ContractionPlanCache):
        raise TypeError("cache must be ContractionPlanCache or None.")
    if sum(value is not None for value in (optimizer, path, path_planner)) > 1:
        raise ValueError(
            "path, path_planner, and an explicit native optimizer are mutually exclusive."
        )
    if path_planner is not None and not isinstance(path_planner, ContractionPathPlanner):
        raise TypeError("path_planner must be ContractionPathPlanner or None.")
    optimizer_: ContractionOptimizer = parse(
        "greedy" if optimizer is None else optimizer,
        ContractionOptimizer,
        "optimizer",
    )
    imported_path = None if path is None else tuple(tuple(step) for step in path)
    path_identity = canonical_fingerprint(
        {
            "path": imported_path,
            "planner": None if path_planner is None else path_planner.planner_id,
        }
    )
    dtype_ = jnp.dtype(dtype).name
    if dtype_ not in ("float32", "float64", "complex64", "complex128"):
        raise TypeError(
            "Prepared contractions support real/complex 32/64-bit storage only."
        )
    contraction_dtype, accumulation_dtype = precision_.resolve_contraction(dtype_)
    output_dtype = accumulation_dtype
    if precision_.output_dtype is not None:
        output_dtype = str(
            jax.eval_shape(
                precision_.output, jax.ShapeDtypeStruct((), accumulation_dtype)
            ).dtype
        )
    key = _plan_cache_key(
        structure, resources_, planner_, precision_, optimizer_, dtype_, path_identity
    )
    if cache is not None:
        cached = cache.lookup(key)
        if cached is not None:
            return cached

    shapes = tuple(
        tuple(leg.dimension for leg in operand.legs) for operand in structure.operands
    )
    operand_elements = sum(prod(shape) for shape in shapes)
    output_elements = structure.output_elements
    if operand_elements > resources_.maximum_operand_elements:
        raise MemoryError("Contraction operands exceed maximum_operand_elements.")
    if output_elements > resources_.maximum_output_elements:
        raise MemoryError("Contraction output exceeds maximum_output_elements.")
    if imported_path is None and path_planner is None:
        match optimizer_:
            case "hypergraph":
                search_bound = 0 if len(shapes) <= 2 else 32 * len(shapes)
            case "greedy" | "optimal":
                search_bound = planner_search_state_bound(len(shapes), optimizer_)
            case _:
                assert_never(optimizer_)
    else:
        search_bound = 0
    if search_bound > planner_.maximum_search_states:
        raise RuntimeError(
            "Contraction planner search exceeds maximum_search_states before planning."
        )

    equation = _equation(structure)
    if imported_path is not None:
        path_ = imported_path
        source = "imported"
        provenance = path_identity
    elif path_planner is not None:
        from ._cutensornet import plan_cutensornet_path

        path_, build = plan_cutensornet_path(structure, contraction_dtype, path_planner)
        source = "cutensornet"
        provenance = canonical_fingerprint(
            {"request": path_planner.planner_id, "build": build}
        )
    else:
        match optimizer_:
            case "hypergraph":
                path_ = _hypergraph_contract_path(
                    structure,
                    equation,
                    shapes,
                    planner_.maximum_planning_seconds,
                )
            case "greedy" | "optimal":
                path_ = _bounded_contract_path(
                    equation,
                    shapes,
                    optimizer_,
                    planner_.maximum_planning_seconds,
                )
            case _:
                assert_never(optimizer_)
        source = optimizer_
        provenance = canonical_fingerprint(
            {"native_optimizer": optimizer_, "planner": planner_.policy_id}
        )
        if path_ and len(path_[-1]) == 1:
            path_ = path_[:-1]
    if len(path_) > resources_.maximum_schedule_steps:
        raise MemoryError("Contraction path exceeds maximum_schedule_steps.")
    schedule = build_contraction_schedule(
        structure,
        path_,
        dtype=contraction_dtype,
    )
    largest = max(
        (step.output_elements for step in schedule.steps), default=output_elements
    )
    flops = schedule.total_estimated_flops
    storage_operand_bytes = operand_elements * precision_itemsize(dtype_)
    output_bytes = output_elements * precision_itemsize(output_dtype)
    compute_itemsize = precision_itemsize(contraction_dtype)
    accumulation_itemsize = precision_itemsize(accumulation_dtype)
    live_bytes = schedule.peak_live_elements * accumulation_itemsize
    if compute_itemsize != accumulation_itemsize:
        # Each nonfinal result can overlap its narrower cast before the input
        # values and the wider result retire.
        for step in schedule.steps[:-1]:
            live_bytes = max(
                live_bytes,
                step.live_elements_before * compute_itemsize
                + step.output_elements * (accumulation_itemsize + compute_itemsize),
            )
    # The executor retains the original inputs and any precision-converted
    # input tuple for the whole replay, independent of logical SSA retirement.
    converted_operand_bytes = (
        operand_elements * compute_itemsize if contraction_dtype != dtype_ else 0
    )
    workspace_bytes = (
        storage_operand_bytes + converted_operand_bytes + live_bytes + output_bytes
    )
    if largest > resources_.maximum_intermediate_elements:
        raise MemoryError("Contraction path exceeds maximum_intermediate_elements.")
    if workspace_bytes > resources_.maximum_workspace_bytes:
        raise MemoryError("Contraction path exceeds maximum_workspace_bytes.")
    if flops > resources_.maximum_flops:
        raise MemoryError("Contraction path exceeds maximum_flops.")
    cost = ContractionCostEstimate(
        operand_elements,
        output_elements,
        largest,
        workspace_bytes,
        schedule.peak_live_elements,
        workspace_bytes,
        flops,
        search_bound,
    )
    plan_id = canonical_fingerprint(
        {
            "kind": "contraction-plan",
            "request": key,
            "equation": equation,
            "path": path_,
            "schedule": schedule.schedule_id,
            "path_provenance": provenance,
        }
    )
    plan = ContractionPlan(
        structure,
        resources_,
        planner_,
        precision_,
        cost,
        schedule,
        equation,
        path_,
        source,
        dtype_,
        True,
        "exact ordinary product-sum contraction",
        plan_id,
        provenance,
    )
    if cache is not None:
        cache.store(key, plan)
    return plan


def _validate_operands(
    plan: ContractionPlan, operands: Sequence[ArrayLike], /
) -> tuple[Array, ...]:
    arrays = tuple(jnp.asarray(value) for value in operands)
    if len(arrays) != len(plan.structure.operands):
        raise ValueError("Operand count differs from the contraction plan.")
    for array, specification in zip(arrays, plan.structure.operands, strict=True):
        expected = tuple(leg.dimension for leg in specification.legs)
        if array.shape != expected:
            raise ValueError(
                f"Operand {specification.operand_id!r} expected shape {expected}; got {array.shape}."
            )
        if str(array.dtype) != plan.dtype:
            raise TypeError("Operand dtype differs from the contraction plan.")
    plan.precision.validate_storage(arrays)
    return arrays


def _validate_execution_devices(
    operands: tuple[Array, ...], execution: ContractionExecutionPolicy, /
) -> None:
    if execution.provider == "native":
        return
    from .._execution_device import device_platform

    if any(
        device_platform(device) != "cuda"
        for operand in operands
        for device in operand.devices()
    ):
        raise ValueError(
            f"Explicit {execution.provider} contraction requires CUDA-resident operands; no transfer or native fallback is implicit."
        )


def prepare_contraction(
    plan: ContractionPlan,
    operands: Sequence[ArrayLike],
    /,
    *,
    execution: ContractionExecutionPolicy | None = None,
) -> PreparedContraction:
    if not isinstance(plan, ContractionPlan):
        raise TypeError("plan must be ContractionPlan.")
    arrays = _validate_operands(plan, operands)
    if any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(arrays)):
        raise TypeError(
            "Host content-addressed contraction preparation cannot accept traced operands."
        )
    from ._cutensor import prepare_executor

    policy = ContractionExecutionPolicy() if execution is None else execution
    if not isinstance(policy, ContractionExecutionPolicy):
        raise TypeError("execution must be ContractionExecutionPolicy or None.")
    _validate_execution_devices(arrays, policy)
    executor = prepare_executor(plan, policy)
    operand_id = canonical_fingerprint(
        {
            "kind": "contraction-operands",
            "plan": plan.plan_id,
            "values": array_tree_fingerprint(arrays),
        }
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-contraction",
            "plan": plan.plan_id,
            "operands": operand_id,
            "numeric_version": 0,
            "execution": executor.lowering_id,
        }
    )
    return PreparedContraction(
        plan,
        arrays,
        jnp.asarray(0, dtype=jnp.int32),
        prepared_id,
        operand_id,
        executor,
    )


def refresh_contraction(
    prepared: PreparedContraction,
    operands: Sequence[ArrayLike],
    /,
) -> PreparedContraction:
    if not isinstance(prepared, PreparedContraction):
        raise TypeError("prepared must be PreparedContraction.")
    arrays = _validate_operands(prepared.plan, operands)
    if any(
        isinstance(leaf, Tracer)
        for leaf in jax.tree.leaves((arrays, prepared.numeric_version))
    ):
        raise TypeError(
            "Host content-addressed contraction refresh cannot accept traced operands or versions."
        )
    _validate_execution_devices(arrays, prepared.executor.policy)
    version = prepared.numeric_version + 1
    operand_id = canonical_fingerprint(
        {
            "kind": "contraction-operands",
            "plan": prepared.plan.plan_id,
            "values": array_tree_fingerprint(arrays),
        }
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-contraction",
            "plan": prepared.plan.plan_id,
            "operands": operand_id,
            "numeric_version": int(version),
            "execution": prepared.executor.lowering_id,
        }
    )
    return PreparedContraction(
        prepared.plan,
        arrays,
        version,
        prepared_id,
        operand_id,
        prepared.executor,
    )


def execute_schedule(
    schedule: ContractionSchedule,
    operands: Sequence[Array],
    /,
    *,
    accumulation_dtype: str | None = None,
) -> Array:
    """Replay one admitted schedule without path search or backend switching."""

    if len(operands) != len(schedule.initial_value_ids):
        raise ValueError("Schedule operand count does not match initial SSA values.")
    if any(len(step.input_value_ids) > 2 for step in schedule.steps):
        raise ValueError(
            "Native schedule execution admits unary/binary SSA steps only; multi-input steps are not silently split."
        )
    value_ids = list(schedule.initial_value_ids)
    values = list(operands)
    for step in schedule.steps:
        positions = tuple(value_ids.index(value_id) for value_id in step.input_value_ids)
        selected = tuple(values[position] for position in positions)
        result = contract(
            step.equation,
            *selected,
            optimize=False,
            backend="jax",
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=accumulation_dtype,
        )
        if step is not schedule.steps[-1]:
            result = result.astype(schedule.dtype)
        for position in sorted(positions, reverse=True):
            value_ids.pop(position)
            values.pop(position)
        value_ids.append(step.output_value_id)
        values.append(result)
    if value_ids != [schedule.output_value_id]:
        raise RuntimeError(
            "Schedule replay did not produce its declared output SSA value."
        )
    return jnp.asarray(values[0], dtype=accumulation_dtype)


def _execution_evidence(
    prepared: PreparedContraction, output: Array, /
) -> ContractionExecutionEvidence:
    plan = prepared.plan
    finite = jnp.all(jnp.isfinite(output))
    parent_precision = plan.precision.evidence_for(prepared.operands, output_value=output)
    child_resolution = PrecisionResolution(
        plan.precision.request,
        f"phydrax-{prepared.executor.policy.provider}-contraction",
        parent_precision.observed,
    )
    child_precision = PrecisionEvidenceEnvelope(
        child_resolution, parent_precision.observed
    )
    # prepared_id already binds the host-side numeric version; the traced
    # numeric_version array is carried as dynamic evidence below.
    replay_id = canonical_fingerprint(
        {
            "kind": "contraction-replay",
            "schedule": plan.schedule.schedule_id,
            "prepared": prepared.prepared_id,
            "operands": prepared.operand_id,
            "execution": prepared.executor.lowering_id,
        }
    )
    return ContractionExecutionEvidence(
        finite,
        finite,
        plan.precision.evidence_for(
            prepared.operands, output_value=output, children={"executor": child_precision}
        ),
        plan.structure.structure_id,
        plan.plan_id,
        plan.schedule.schedule_id,
        prepared.prepared_id,
        replay_id,
        True,
        plan.claim,
        plan.cost.peak_live_bytes,
        prepared.numeric_version,
        prepared.executor.lowering_id,
        prepared.executor.policy.provider,
        prepared.executor.external_workspace_bound_bytes,
        prepared.executor.external_cache_bound_bytes,
        prepared.executor.vendor_host_bound_bytes,
        prepared.executor.derivative_contract,
    )


def execute_contraction(prepared: PreparedContraction, /) -> ContractionResult:
    if not isinstance(prepared, PreparedContraction):
        raise TypeError("prepared must be PreparedContraction.")
    plan = prepared.plan
    operands = plan.precision.contraction(prepared.operands)
    from ._cutensor import execute_executor

    value = execute_executor(plan, prepared.executor, operands)
    output = plan.precision.output(value)
    return ContractionResult(output, _execution_evidence(prepared, output))


def execute_contraction_reverse(
    prepared: PreparedContraction,
    /,
    *,
    cotangent: ArrayLike | None = None,
    rematerialization: str = "store",
) -> ReverseContractionResult:
    """Replay a differentiable reverse schedule with explicit retention evidence."""

    if not isinstance(prepared, PreparedContraction):
        raise TypeError("prepared must be PreparedContraction.")
    if rematerialization not in ("store", "rematerialize"):
        raise ValueError("rematerialization must be 'store' or 'rematerialize'.")
    plan = prepared.plan
    compute_dtype, accumulation_dtype = plan.precision.resolve_contraction(plan.dtype)
    output_probe = plan.precision.output(jnp.empty((), dtype=accumulation_dtype))
    operand_bytes = sum(
        operand.size * precision_itemsize(compute_dtype) for operand in prepared.operands
    )
    output_bytes = plan.cost.output_elements * precision_itemsize(str(output_probe.dtype))
    reverse = reverse_schedule_evidence(
        plan.schedule,
        rematerialization=rematerialization,
        operand_bytes=operand_bytes,
        output_bytes=output_bytes,
        intermediate_dtype=accumulation_dtype,
    )
    reverse_peak = (
        reverse.reverse_peak_bytes
        + prepared.executor.normalization_bytes
        + prepared.executor.external_cache_bound_bytes
    )
    if reverse_peak > plan.resources.maximum_workspace_bytes:
        raise MemoryError(
            "Reverse contraction exceeds maximum_workspace_bytes before allocation."
        )

    def contraction(*operands: Array) -> Array:
        converted = plan.precision.contraction(operands)
        from ._cutensor import execute_executor

        return plan.precision.output(execute_executor(plan, prepared.executor, converted))

    replay = (
        jax.checkpoint(contraction)
        if rematerialization == "rematerialize"
        else contraction
    )
    value, pullback = jax.vjp(replay, *prepared.operands)
    cotangent_ = jnp.ones_like(value) if cotangent is None else jnp.asarray(cotangent)
    if cotangent_.shape != value.shape:
        raise ValueError("cotangent shape must equal the contraction output shape.")
    gradients = tuple(pullback(cotangent_))
    return ReverseContractionResult(
        value,
        gradients,
        _execution_evidence(prepared, value),
        reverse,
    )


def prepare_mps_inner_contraction(
    left: MatrixProductState,
    right: MatrixProductState,
    /,
    *,
    resources: ContractionResourcePolicy | None = None,
    execution: ContractionExecutionPolicy | None = None,
) -> PreparedContraction:
    if left.physical_dimensions != right.physical_dimensions:
        raise ValueError("MPS physical dimensions must match.")
    if left.precision.policy_id != right.precision.policy_id:
        raise ValueError("MPS precision policies must match.")
    operands = []
    arrays = []
    for site, (first, second) in enumerate(zip(left.tensors, right.tensors, strict=True)):
        operands.extend(
            (
                ContractionOperand(
                    f"bra-{site}",
                    (
                        ContractionLeg(f"bra-bond-{site}", first.shape[0]),
                        ContractionLeg(f"physical-{site}", first.shape[1]),
                        ContractionLeg(f"bra-bond-{site + 1}", first.shape[2]),
                    ),
                ),
                ContractionOperand(
                    f"ket-{site}",
                    (
                        ContractionLeg(f"ket-bond-{site}", second.shape[0]),
                        ContractionLeg(f"physical-{site}", second.shape[1]),
                        ContractionLeg(f"ket-bond-{site + 1}", second.shape[2]),
                    ),
                ),
            )
        )
        arrays.extend((jnp.conj(first), second))
    for name in ("bra", "ket"):
        operands.extend(
            (
                ContractionOperand(
                    f"{name}-left-boundary",
                    (ContractionLeg(f"{name}-bond-0", 1),),
                ),
                ContractionOperand(
                    f"{name}-right-boundary",
                    (ContractionLeg(f"{name}-bond-{left.site_count}", 1),),
                ),
            )
        )
        arrays.extend((jnp.ones((1,), dtype=left.tensors[0].dtype),) * 2)
    structure = ContractionStructure(tuple(operands), ())
    plan = plan_contraction(
        structure,
        precision=left.precision,
        resources=resources,
        dtype=str(left.tensors[0].dtype),
    )
    return prepare_contraction(plan, tuple(arrays), execution=execution)


def prepare_mpo_inner_contraction(
    left: MatrixProductOperator,
    right: MatrixProductOperator,
    /,
    *,
    resources: ContractionResourcePolicy | None = None,
    execution: ContractionExecutionPolicy | None = None,
) -> PreparedContraction:
    if (
        left.output_dimensions != right.output_dimensions
        or left.input_dimensions != right.input_dimensions
    ):
        raise ValueError("MPO dimensions must match.")
    if left.precision.policy_id != right.precision.policy_id:
        raise ValueError("MPO precision policies must match.")
    operands = []
    arrays = []
    for site, (first, second) in enumerate(zip(left.tensors, right.tensors, strict=True)):
        operands.extend(
            (
                ContractionOperand(
                    f"left-{site}",
                    (
                        ContractionLeg(f"left-bond-{site}", first.shape[0]),
                        ContractionLeg(f"output-{site}", first.shape[1]),
                        ContractionLeg(f"input-{site}", first.shape[2]),
                        ContractionLeg(f"left-bond-{site + 1}", first.shape[3]),
                    ),
                ),
                ContractionOperand(
                    f"right-{site}",
                    (
                        ContractionLeg(f"right-bond-{site}", second.shape[0]),
                        ContractionLeg(f"output-{site}", second.shape[1]),
                        ContractionLeg(f"input-{site}", second.shape[2]),
                        ContractionLeg(f"right-bond-{site + 1}", second.shape[3]),
                    ),
                ),
            )
        )
        arrays.extend((jnp.conj(first), second))
    for name in ("left", "right"):
        operands.extend(
            (
                ContractionOperand(
                    f"{name}-left-boundary",
                    (ContractionLeg(f"{name}-bond-0", 1),),
                ),
                ContractionOperand(
                    f"{name}-right-boundary",
                    (ContractionLeg(f"{name}-bond-{left.site_count}", 1),),
                ),
            )
        )
        arrays.extend((jnp.ones((1,), dtype=left.tensors[0].dtype),) * 2)
    structure = ContractionStructure(tuple(operands), ())
    plan = plan_contraction(
        structure,
        precision=left.precision,
        resources=resources,
        dtype=str(left.tensors[0].dtype),
    )
    return prepare_contraction(plan, tuple(arrays), execution=execution)


__all__ = [
    "ContractionCostEstimate",
    "ContractionExecutionEvidence",
    "ContractionLeg",
    "ContractionOperand",
    "ContractionPlan",
    "ContractionPlanCache",
    "ContractionPlannerPolicy",
    "ContractionResourcePolicy",
    "ContractionResult",
    "ContractionStructure",
    "PreparedContraction",
    "ReverseContractionResult",
    "execute_contraction",
    "execute_contraction_reverse",
    "execute_schedule",
    "plan_contraction",
    "prepare_contraction",
    "prepare_mpo_inner_contraction",
    "prepare_mps_inner_contraction",
    "refresh_contraction",
]
