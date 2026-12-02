#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Logical decomposition, placement, provider binding, and plan resolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, assert_never, final, get_args, Literal

import equinox as eqx

from ._execution_resources import (
    DeterminismScope,
    DeviceResource,
    DistributionMode,
    ExecutionAdmissionError,
    ExecutionGroupSpec,
    ExecutionPolicy,
    ExecutionResourceEvidence,
    RecoveryPolicy,
    ResourceInventory,
    ResourceRequest,
)
from ._fingerprint import canonical_fingerprint
from ._strict import StrictModule
from ._trainable import NonTrainableState
from ._validation import normalized_identifier
from .axes import AxisKey
from .typing import checked, parse


type MemorySpaceKind = Literal["device", "host-pinned", "host"]
"""Memory space hosting a stage port's buffer."""

type ConnectionCopyMode = Literal["zero-copy", "staged-copy"]
"""Resolved transport mode across one pipeline or coupling edge."""

type PipelineArenaTier = Literal[
    "static-desc-host",
    "static-desc-device",
    "dynamic-desc-host",
    "dynamic-desc-device",
    "device-tensors",
]
"""Five-tier static bump arena tiers for compiled pipelines."""

PIPELINE_ARENA_TIERS: tuple[PipelineArenaTier, ...] = get_args(
    PipelineArenaTier.__value__
)


def _identifier(value: str, name: str) -> str:
    return normalized_identifier(value, name)


def _identifiers(values: Sequence[str], name: str) -> tuple[str, ...]:
    normalized = tuple(_identifier(value, name) for value in values)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} values must be unique")
    return normalized


class LogicalAxisKind(str, Enum):
    """Scientific coupling class of a logical execution axis."""

    INDEPENDENT = "independent"
    ADDITIVE = "additive"
    SPATIAL = "spatial"
    MODEL = "model"
    POPULATION = "population"
    SEQUENCE = "sequence"


class PlacementKind(str, Enum):
    """Ownership state of a value under one execution plan."""

    REPLICATED = "replicated"
    PARTITIONED = "partitioned"
    PARTIAL = "partial"
    RANK_LOCAL = "rank_local"


@dataclass(frozen=True, slots=True)
class LogicalAxis:
    name: str
    size: int
    kind: LogicalAxisKind
    minimum_local_size: int = 1
    allow_padding: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _identifier(self.name, "logical axis"))
        object.__setattr__(self, "kind", LogicalAxisKind(self.kind))
        if self.size <= 0:
            raise ValueError("logical axis size must be positive")
        if self.minimum_local_size <= 0:
            raise ValueError("minimum_local_size must be positive")
        if self.minimum_local_size > self.size:
            raise ValueError("minimum_local_size cannot exceed axis size")

    @property
    def axis_key(self) -> AxisKey:
        return AxisKey("execution", self.name)

    def to_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "size": self.size,
            "kind": self.kind.value,
            "minimum_local_size": self.minimum_local_size,
            "allow_padding": self.allow_padding,
        }


@dataclass(frozen=True, slots=True)
class AxisBinding:
    logical_axis: str
    mesh_axes: tuple[str, ...]

    def __init__(self, logical_axis: str, mesh_axes: Sequence[str]) -> None:
        object.__setattr__(
            self, "logical_axis", _identifier(logical_axis, "logical_axis")
        )
        object.__setattr__(self, "mesh_axes", _identifiers(mesh_axes, "mesh axis"))

    @property
    def axis_key(self) -> AxisKey:
        return AxisKey("execution", self.logical_axis)

    def to_payload(self) -> dict[str, object]:
        return {
            "logical_axis": self.logical_axis,
            "mesh_axes": list(self.mesh_axes),
        }


@dataclass(frozen=True, slots=True)
class ValuePlacement:
    """Serializable semantic placement of one input, state, or output value."""

    name: str
    kind: PlacementKind
    logical_axes: tuple[str, ...] = ()
    mesh_axes: tuple[str | None, ...] = ()
    global_shape: tuple[int, ...] | None = None
    dtype: str | None = None
    authoritative_process: int | None = None

    def __init__(
        self,
        name: str,
        kind: PlacementKind,
        *,
        logical_axes: Sequence[str] = (),
        mesh_axes: Sequence[str | None] = (),
        global_shape: Sequence[int] | None = None,
        dtype: str | None = None,
        authoritative_process: int | None = None,
    ) -> None:
        logical = _identifiers(logical_axes, "logical axis")
        mesh = tuple(
            None if axis is None else _identifier(axis, "mesh axis") for axis in mesh_axes
        )
        shape = None if global_shape is None else tuple(global_shape)
        if shape is not None and any(size < 0 for size in shape):
            raise ValueError("global_shape dimensions must be non-negative")
        if shape is not None and mesh and len(shape) != len(mesh):
            raise ValueError("mesh_axes must have one entry per global dimension")
        if authoritative_process is not None and authoritative_process < 0:
            raise ValueError("authoritative_process must be non-negative")
        object.__setattr__(self, "name", _identifier(name, "value placement name"))
        object.__setattr__(self, "kind", PlacementKind(kind))
        object.__setattr__(self, "logical_axes", logical)
        object.__setattr__(self, "mesh_axes", mesh)
        object.__setattr__(self, "global_shape", shape)
        object.__setattr__(
            self,
            "dtype",
            None if dtype is None else _identifier(dtype, "dtype"),
        )
        object.__setattr__(self, "authoritative_process", authoritative_process)

    def to_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "logical_axes": list(self.logical_axes),
            "mesh_axes": list(self.mesh_axes),
            "global_shape": None
            if self.global_shape is None
            else list(self.global_shape),
            "dtype": self.dtype,
            "authoritative_process": self.authoritative_process,
        }


@dataclass(frozen=True, slots=True)
class ProviderBinding:
    role: str
    provider_id: str
    capability_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _identifier(self.role, "provider role"))
        object.__setattr__(
            self, "provider_id", _identifier(self.provider_id, "provider_id")
        )
        object.__setattr__(
            self,
            "capability_id",
            _identifier(self.capability_id, "capability_id"),
        )

    def to_payload(self) -> dict[str, str]:
        return {
            "role": self.role,
            "provider_id": self.provider_id,
            "capability_id": self.capability_id,
        }


@dataclass(frozen=True, slots=True)
class ExecutionRequirements:
    """Scientific and transformation requirements declared by one owner."""

    owner_id: str
    logical_axes: tuple[LogicalAxis, ...] = ()
    operations: tuple[str, ...] = ()
    dtypes: tuple[str, ...] = ()
    transformations: tuple[str, ...] = ()
    requires_process_local_input: bool = False
    allows_distributed_output: bool = True

    def __init__(
        self,
        owner_id: str,
        *,
        logical_axes: Sequence[LogicalAxis] = (),
        operations: Sequence[str] = (),
        dtypes: Sequence[str] = (),
        transformations: Sequence[str] = (),
        requires_process_local_input: bool = False,
        allows_distributed_output: bool = True,
    ) -> None:
        axes = tuple(logical_axes)
        if len({axis.name for axis in axes}) != len(axes):
            raise ValueError("logical axis names must be unique")
        object.__setattr__(self, "owner_id", _identifier(owner_id, "owner_id"))
        object.__setattr__(self, "logical_axes", axes)
        object.__setattr__(self, "operations", _identifiers(operations, "operation"))
        object.__setattr__(self, "dtypes", _identifiers(dtypes, "dtype"))
        object.__setattr__(
            self,
            "transformations",
            _identifiers(transformations, "transformation"),
        )
        object.__setattr__(
            self,
            "requires_process_local_input",
            bool(requires_process_local_input),
        )
        object.__setattr__(
            self,
            "allows_distributed_output",
            bool(allows_distributed_output),
        )

    @property
    def requirements_id(self) -> str:
        return canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "owner_id": self.owner_id,
            "logical_axes": [axis.to_payload() for axis in self.logical_axes],
            "operations": list(self.operations),
            "dtypes": list(self.dtypes),
            "transformations": list(self.transformations),
            "requires_process_local_input": self.requires_process_local_input,
            "allows_distributed_output": self.allows_distributed_output,
        }


@dataclass(frozen=True, slots=True)
class ExecutionCandidate:
    """One complete owner-approved decomposition and provider strategy."""

    name: str
    requirements_id: str
    group: ExecutionGroupSpec
    axis_bindings: tuple[AxisBinding, ...] = ()
    value_placements: tuple[ValuePlacement, ...] = ()
    providers: tuple[ProviderBinding, ...] = ()
    priority: int = 0
    estimated_memory_bytes: int = 0
    estimated_communication_bytes: int = 0
    resource_evidence: ExecutionResourceEvidence | None = None
    rejection_reasons: tuple[str, ...] = ()

    def __init__(
        self,
        name: str,
        requirements_id: str,
        group: ExecutionGroupSpec,
        *,
        axis_bindings: Sequence[AxisBinding] = (),
        value_placements: Sequence[ValuePlacement] = (),
        providers: Sequence[ProviderBinding] = (),
        priority: int = 0,
        estimated_memory_bytes: int = 0,
        estimated_communication_bytes: int = 0,
        resource_evidence: ExecutionResourceEvidence | None = None,
        rejection_reasons: Sequence[str] = (),
    ) -> None:
        bindings = tuple(axis_bindings)
        placements = tuple(value_placements)
        providers_ = tuple(providers)
        if len({binding.logical_axis for binding in bindings}) != len(bindings):
            raise ValueError("logical axes may be bound only once")
        if len({placement.name for placement in placements}) != len(placements):
            raise ValueError("value placement names must be unique")
        if len({provider.role for provider in providers_}) != len(providers_):
            raise ValueError("provider roles must be unique")
        if estimated_memory_bytes < 0 or estimated_communication_bytes < 0:
            raise ValueError("execution estimates must be non-negative")
        if resource_evidence is not None and not isinstance(
            resource_evidence, ExecutionResourceEvidence
        ):
            raise TypeError("resource_evidence must be ExecutionResourceEvidence or None")
        object.__setattr__(self, "name", _identifier(name, "candidate name"))
        object.__setattr__(
            self,
            "requirements_id",
            _identifier(requirements_id, "requirements_id"),
        )
        object.__setattr__(self, "group", group)
        object.__setattr__(self, "axis_bindings", bindings)
        object.__setattr__(self, "value_placements", placements)
        object.__setattr__(self, "providers", providers_)
        object.__setattr__(self, "priority", int(priority))
        object.__setattr__(self, "estimated_memory_bytes", estimated_memory_bytes)
        object.__setattr__(
            self,
            "estimated_communication_bytes",
            estimated_communication_bytes,
        )
        object.__setattr__(self, "resource_evidence", resource_evidence)
        object.__setattr__(
            self,
            "rejection_reasons",
            tuple(
                str(reason).strip() for reason in rejection_reasons if str(reason).strip()
            ),
        )

    @property
    def candidate_id(self) -> str:
        return canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "requirements_id": self.requirements_id,
            "group": self.group.to_payload(),
            "axis_bindings": [binding.to_payload() for binding in self.axis_bindings],
            "value_placements": [
                placement.to_payload() for placement in self.value_placements
            ],
            "providers": [provider.to_payload() for provider in self.providers],
            "priority": self.priority,
            "estimated_memory_bytes": self.estimated_memory_bytes,
            "estimated_communication_bytes": self.estimated_communication_bytes,
        }
        if self.resource_evidence is not None:
            payload["resource_evidence"] = self.resource_evidence.to_payload()
        return payload


def _group_from_payload(value: Mapping[str, Any]) -> ExecutionGroupSpec:
    return ExecutionGroupSpec(
        value["group_id"],
        value["process_indices"],
        tuple(tuple(key) for key in value["device_keys"]),
        mesh_axes=tuple(tuple(axis) for axis in value.get("mesh_axes", ())),
        parent_group_id=value.get("parent_group_id"),
        process_host_ids=tuple(
            tuple(record) for record in value.get("process_host_ids", ())
        ),
    )


def _axis_binding_from_payload(value: Mapping[str, Any]) -> AxisBinding:
    return AxisBinding(value["logical_axis"], value["mesh_axes"])


def _value_placement_from_payload(value: Mapping[str, Any]) -> ValuePlacement:
    return ValuePlacement(
        value["name"],
        PlacementKind(value["kind"]),
        logical_axes=value.get("logical_axes", ()),
        mesh_axes=value.get("mesh_axes", ()),
        global_shape=value.get("global_shape"),
        dtype=value.get("dtype"),
        authoritative_process=value.get("authoritative_process"),
    )


def _provider_binding_from_payload(value: Mapping[str, Any]) -> ProviderBinding:
    return ProviderBinding(
        value["role"],
        value["provider_id"],
        value["capability_id"],
    )


def _resource_evidence_from_payload(
    value: Mapping[str, Any] | None,
    /,
) -> ExecutionResourceEvidence | None:
    return None if value is None else ExecutionResourceEvidence.from_payload(value)


def _matching_accelerators(
    devices: Sequence[DeviceResource],
    request: ResourceRequest,
    /,
) -> tuple[DeviceResource, ...]:
    admitted: list[DeviceResource] = []
    for device in devices:
        if device.platform == "cpu":
            continue
        if (
            request.accelerator_platform is not None
            and device.platform != request.accelerator_platform
        ):
            continue
        if (
            request.accelerator_vendor is not None
            and device.vendor != request.accelerator_vendor
        ):
            continue
        if request.minimum_accelerator_memory_bytes is not None and (
            device.memory_bytes is None
            or device.memory_bytes < request.minimum_accelerator_memory_bytes
        ):
            continue
        admitted.append(device)
    return tuple(admitted)


def _require_resource_budget(
    reasons: list[str],
    maximum: int | None,
    components: Sequence[int | None],
    name: str,
    /,
) -> None:
    if maximum is None:
        return
    if any(value is None for value in components):
        reasons.append(f"candidate lacks required {name} evidence")
        return
    total = sum(value for value in components if value is not None)
    if total > maximum:
        reasons.append(f"candidate {name} exceeds the request")


def _require_capabilities(
    reasons: list[str],
    required: Sequence[str],
    available: Sequence[str] | None,
    name: str,
    /,
) -> None:
    if not required:
        return
    if available is None:
        reasons.append(f"candidate lacks required {name} evidence")
        return
    missing = sorted(set(required).difference(available))
    if missing:
        reasons.append(f"candidate lacks required {name}: {', '.join(missing)}")


def _known_total(values: Sequence[int | None], /) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _require_certified_host_memory(
    reasons: list[str],
    footprint: int,
    inventory: ResourceInventory,
    group: ExecutionGroupSpec,
    /,
) -> None:
    # Available memory is a per-host quantity; processes sharing a host share
    # one measurement, and every host in the placement needs its own.
    inventory_hosts = dict(inventory.process_host_ids)
    processes_by_host: dict[str, list[int]] = {}
    for process in group.process_indices:
        if process in inventory_hosts:
            host = inventory_hosts[process]
        elif len(group.process_indices) == 1:
            host = f"process-{process}"
        else:
            reasons.append("certified memory envelope lacks the process host mapping")
            return
        processes_by_host.setdefault(host, []).append(process)
    samples = {sample.process_index: sample for sample in inventory.host_memory}
    for host in sorted(processes_by_host):
        available = tuple(
            samples[process].host_available.value_bytes
            for process in processes_by_host[host]
            if process in samples
            and samples[process].host_available.value_bytes is not None
        )
        if not available:
            reasons.append(
                f"certified memory envelope lacks measured available memory on {host}"
            )
        elif footprint > min(value for value in available if value is not None):
            reasons.append(
                f"candidate per-host memory exceeds measured available memory on {host}"
            )


def _require_certified_device_memory(
    reasons: list[str],
    footprint: int | None,
    inventory: ResourceInventory,
    group: ExecutionGroupSpec,
    /,
) -> None:
    # Host-platform devices draw on host memory, which the host check covers.
    samples = {sample.key: sample for sample in inventory.device_memory}
    for device in inventory.devices:
        if device.key not in group.device_keys or device.platform == "cpu":
            continue
        if footprint is None:
            reasons.append("certified memory envelope lacks per-device memory evidence")
            return
        sample = samples.get(device.key)
        headroom = None if sample is None else sample.allocator_headroom_bytes
        if headroom is None:
            reasons.append(
                "certified memory envelope lacks measured allocator headroom on "
                f"device {device.key}"
            )
        elif footprint > headroom:
            reasons.append(
                f"candidate per-device memory exceeds allocator headroom on {device.key}"
            )


def _require_certified_memory(
    reasons: list[str],
    inventory: ResourceInventory,
    candidate: ExecutionCandidate,
    /,
) -> None:
    """Admit only placements whose declared footprint fits measured capacity."""

    evidence = candidate.resource_evidence
    if evidence is None:
        reasons.append("certified memory envelope lacks candidate resource evidence")
        return
    match evidence.memory_basis:
        case "declared" | "compiler_analysis":
            pass
        case "sampled":
            reasons.append(
                "certified memory envelope cannot use a sampled peak as an upper bound"
            )
            return
        case "provider_estimate":
            reasons.append(
                "certified memory envelope cannot use a provider estimate as an upper bound"
            )
            return
        case _:
            assert_never(evidence.memory_basis)
    host_footprint = _known_total(
        (evidence.per_host_peak_bytes, evidence.per_host_reserve_bytes)
    )
    if host_footprint is None:
        reasons.append("certified memory envelope lacks per-host memory evidence")
    else:
        _require_certified_host_memory(
            reasons, host_footprint, inventory, candidate.group
        )
    _require_certified_device_memory(
        reasons,
        _known_total((evidence.per_device_peak_bytes, evidence.per_device_reserve_bytes)),
        inventory,
        candidate.group,
    )


def _require_host_count(
    reasons: list[str],
    requested: int,
    inventory: ResourceInventory,
    group: ExecutionGroupSpec,
    /,
) -> None:
    processes = group.process_indices
    inventory_hosts = dict(inventory.process_host_ids)
    group_hosts = dict(group.process_host_ids)
    if inventory_hosts and group_hosts:
        if any(inventory_hosts[process] != group_hosts[process] for process in processes):
            reasons.append("candidate host mapping does not match the inventory")
            return
        host_count = len({group_hosts[process] for process in processes})
    elif len(processes) == 1:
        host_count = 1
    else:
        reasons.append("candidate lacks required multi-process host mapping evidence")
        return
    if host_count < requested:
        reasons.append("candidate has fewer distinct hosts than requested")


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Immutable backend, placement, numerical-policy, and allocation identity."""

    execution_plan_id: str
    backend: str
    precision_policy_id: str
    solver_policy_id: str
    device_mesh_id: str | None = None
    reduction_policy_id: str | None = None
    cache_key: str | None = None
    policy_id: str | None = None
    requirements_id: str | None = None
    inventory_id: str | None = None
    group: ExecutionGroupSpec | None = None
    axis_bindings: tuple[AxisBinding, ...] = ()
    value_placements: tuple[ValuePlacement, ...] = ()
    providers: tuple[ProviderBinding, ...] = ()
    determinism: DeterminismScope = DeterminismScope.LOGICAL
    recovery: RecoveryPolicy = RecoveryPolicy.FAIL_FAST
    topology_epoch: int = 0
    decision_evidence: tuple[str, ...] = ()
    resource_evidence: ExecutionResourceEvidence | None = None
    plan_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        identifiers = (
            ("execution_plan_id", self.execution_plan_id),
            ("backend", self.backend),
            ("precision_policy_id", self.precision_policy_id),
            ("solver_policy_id", self.solver_policy_id),
        )
        for name, value in identifiers:
            object.__setattr__(self, name, _identifier(value, name))
        for name in (
            "device_mesh_id",
            "reduction_policy_id",
            "cache_key",
            "policy_id",
            "requirements_id",
            "inventory_id",
        ):
            value = object.__getattribute__(self, name)
            if value is not None:
                object.__setattr__(self, name, _identifier(value, name))
        if self.resource_evidence is not None and not isinstance(
            self.resource_evidence, ExecutionResourceEvidence
        ):
            raise TypeError("resource_evidence must be ExecutionResourceEvidence or None")
        if self.topology_epoch < 0:
            raise ValueError("topology_epoch must be non-negative")
        payload = self.to_payload(include_fingerprint=False)
        object.__setattr__(self, "plan_fingerprint", canonical_fingerprint(payload))

    def to_payload(self, *, include_fingerprint: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "kind": "execution-plan",
            "execution_plan_id": self.execution_plan_id,
            "backend": self.backend,
            "precision_policy_id": self.precision_policy_id,
            "solver_policy_id": self.solver_policy_id,
            "device_mesh_id": self.device_mesh_id,
            "reduction_policy_id": self.reduction_policy_id,
            "cache_key": self.cache_key,
        }
        extended = (
            self.policy_id is not None
            or self.requirements_id is not None
            or self.inventory_id is not None
            or self.group is not None
            or bool(self.axis_bindings)
            or bool(self.value_placements)
            or bool(self.providers)
            or self.resource_evidence is not None
            or self.determinism is not DeterminismScope.LOGICAL
            or self.recovery is not RecoveryPolicy.FAIL_FAST
            or self.topology_epoch != 0
            or bool(self.decision_evidence)
        )
        if extended:
            payload.update(
                {
                    "policy_id": self.policy_id,
                    "requirements_id": self.requirements_id,
                    "inventory_id": self.inventory_id,
                    "group": None if self.group is None else self.group.to_payload(),
                    "axis_bindings": [
                        binding.to_payload() for binding in self.axis_bindings
                    ],
                    "value_placements": [
                        placement.to_payload() for placement in self.value_placements
                    ],
                    "providers": [provider.to_payload() for provider in self.providers],
                    "determinism": self.determinism.value,
                    "recovery": self.recovery.value,
                    "topology_epoch": self.topology_epoch,
                    "decision_evidence": list(self.decision_evidence),
                }
            )
            if self.resource_evidence is not None:
                payload["resource_evidence"] = self.resource_evidence.to_payload()
        if include_fingerprint:
            payload["plan_fingerprint"] = self.plan_fingerprint
        return payload

    @classmethod
    def from_payload(cls, value: Mapping[str, Any]) -> ExecutionPlan:
        if not isinstance(value, Mapping):
            raise TypeError("Execution plan payload must be a mapping.")
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Execution plan payload field names must be strings.")
        allowed = {
            "kind",
            "execution_plan_id",
            "backend",
            "precision_policy_id",
            "solver_policy_id",
            "device_mesh_id",
            "reduction_policy_id",
            "cache_key",
            "policy_id",
            "requirements_id",
            "inventory_id",
            "group",
            "axis_bindings",
            "value_placements",
            "providers",
            "determinism",
            "recovery",
            "topology_epoch",
            "decision_evidence",
            "resource_evidence",
            "plan_fingerprint",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(
                f"Execution plan payload has unknown fields {sorted(unknown)!r}."
            )
        if value.get("kind") != "execution-plan":
            raise ValueError("Execution plan payload kind must be 'execution-plan'.")
        expected_fingerprint = value.get("plan_fingerprint")
        if not isinstance(expected_fingerprint, str) or not expected_fingerprint:
            raise ValueError("Execution plan payload requires plan_fingerprint.")
        topology_epoch = value.get("topology_epoch", 0)
        if isinstance(topology_epoch, bool) or not isinstance(topology_epoch, int):
            raise TypeError("Execution plan topology_epoch must be an integer.")
        decision_evidence = value.get("decision_evidence", ())
        if not isinstance(decision_evidence, (tuple, list)) or any(
            not isinstance(item, str) for item in decision_evidence
        ):
            raise TypeError("Execution plan decision_evidence must contain strings.")
        group_payload = value.get("group")
        group = None if group_payload is None else _group_from_payload(group_payload)
        plan = cls(
            value["execution_plan_id"],
            value["backend"],
            value["precision_policy_id"],
            value["solver_policy_id"],
            device_mesh_id=value.get("device_mesh_id"),
            reduction_policy_id=value.get("reduction_policy_id"),
            cache_key=value.get("cache_key"),
            policy_id=value.get("policy_id"),
            requirements_id=value.get("requirements_id"),
            inventory_id=value.get("inventory_id"),
            group=group,
            axis_bindings=tuple(
                _axis_binding_from_payload(item)
                for item in value.get("axis_bindings", ())
            ),
            value_placements=tuple(
                _value_placement_from_payload(item)
                for item in value.get("value_placements", ())
            ),
            providers=tuple(
                _provider_binding_from_payload(item)
                for item in value.get("providers", ())
            ),
            resource_evidence=_resource_evidence_from_payload(
                value.get("resource_evidence")
            ),
            determinism=DeterminismScope(
                value.get("determinism", DeterminismScope.LOGICAL.value)
            ),
            recovery=RecoveryPolicy(
                value.get("recovery", RecoveryPolicy.FAIL_FAST.value)
            ),
            topology_epoch=topology_epoch,
            decision_evidence=tuple(decision_evidence),
        )
        if expected_fingerprint != plan.plan_fingerprint:
            raise ValueError("Execution plan fingerprint does not match its payload.")
        return plan


def resolve_execution_plan(
    policy: ExecutionPolicy,
    inventory: ResourceInventory,
    candidates: Sequence[ExecutionCandidate],
    *,
    precision_policy_id: str,
    solver_policy_id: str,
    reduction_policy_id: str | None = None,
) -> ExecutionPlan:
    """Choose one complete candidate before execution begins."""

    candidates_ = tuple(candidates)
    if not candidates_:
        raise ExecutionAdmissionError("the execution owner supplied no candidates")

    inventory_keys = {device.key for device in inventory.devices}
    eligible: list[ExecutionCandidate] = []
    rejected: list[str] = []
    for candidate in candidates_:
        reasons = list(candidate.rejection_reasons)
        if not set(candidate.group.device_keys).issubset(inventory_keys):
            reasons.append("candidate group references unavailable devices")
        if any(
            process >= inventory.process_count
            for process in candidate.group.process_indices
        ):
            reasons.append("candidate group references unavailable processes")
        if policy.distribution is DistributionMode.SINGLE and (
            candidate.group.device_count != 1 or len(candidate.group.process_indices) != 1
        ):
            reasons.append("single execution policy requires one process and device")
        if policy.distribution is DistributionMode.DISTRIBUTED and (
            candidate.group.device_count == 1
            and len(candidate.group.process_indices) == 1
        ):
            reasons.append("distributed policy requires a multi-resource candidate")
        provider_ids = {provider.provider_id for provider in candidate.providers}
        if policy.strict_providers and not provider_ids.intersection(
            policy.provider_preferences
        ):
            reasons.append("candidate does not use a required provider")
        request = policy.resources
        if request is not None:
            _require_host_count(reasons, request.host_count, inventory, candidate.group)
            if len(candidate.group.process_indices) < request.process_count:
                reasons.append("candidate has fewer processes than requested")
            candidate_devices = tuple(
                device
                for device in inventory.devices
                if device.key in candidate.group.device_keys
            )
            accelerator_count = len(_matching_accelerators(candidate_devices, request))
            if accelerator_count < request.accelerator_count:
                reasons.append(
                    "candidate has fewer qualifying accelerators than requested"
                )
            if candidate.estimated_memory_bytes > request.memory_bytes:
                reasons.append("candidate memory estimate exceeds the request")
            evidence = candidate.resource_evidence
            _require_resource_budget(
                reasons,
                request.maximum_device_bytes,
                (None,)
                if evidence is None
                else (
                    evidence.per_device_peak_bytes,
                    evidence.per_device_reserve_bytes,
                ),
                "per-device memory",
            )
            _require_resource_budget(
                reasons,
                request.maximum_host_bytes,
                (None,)
                if evidence is None
                else (
                    evidence.per_host_peak_bytes,
                    evidence.per_host_reserve_bytes,
                ),
                "per-host memory",
            )
            for maximum, component, name in (
                (
                    request.maximum_compilation_cache_bytes,
                    None if evidence is None else evidence.compilation_cache_bytes,
                    "compilation/cache memory",
                ),
                (
                    request.maximum_halo_collective_bytes,
                    None if evidence is None else evidence.halo_collective_bytes,
                    "halo/collective bytes",
                ),
                (
                    request.maximum_checkpoint_staging_bytes,
                    None if evidence is None else evidence.checkpoint_staging_bytes,
                    "checkpoint staging bytes",
                ),
                (
                    request.maximum_output_backlog_bytes,
                    None if evidence is None else evidence.output_backlog_bytes,
                    "output backlog bytes",
                ),
            ):
                _require_resource_budget(reasons, maximum, (component,), name)
            _require_capabilities(
                reasons,
                request.required_dtypes,
                None if evidence is None else evidence.dtypes,
                "dtypes",
            )
            _require_capabilities(
                reasons,
                request.required_backends,
                None if evidence is None else evidence.backends,
                "backends",
            )
            _require_capabilities(
                reasons,
                request.required_collectives,
                None if evidence is None else evidence.collectives,
                "collectives",
            )
            match request.memory_envelope:
                case "declared":
                    pass
                case "certified":
                    _require_certified_memory(reasons, inventory, candidate)
                case _:
                    assert_never(request.memory_envelope)
        if reasons:
            rejected.append(f"{candidate.name}: {'; '.join(reasons)}")
        else:
            eligible.append(candidate)

    if not eligible:
        details = " | ".join(rejected)
        raise ExecutionAdmissionError(f"no execution candidate admitted: {details}")

    def candidate_score(candidate: ExecutionCandidate) -> tuple[int, int, int, int]:
        provider_ids = tuple(provider.provider_id for provider in candidate.providers)
        preference = len(policy.provider_preferences)
        for index, provider in enumerate(policy.provider_preferences):
            if provider in provider_ids:
                preference = index
                break
        return (
            preference,
            candidate.priority,
            candidate.estimated_communication_bytes,
            candidate.estimated_memory_bytes,
        )

    selected = min(eligible, key=candidate_score)
    providers = selected.providers
    backend = providers[0].provider_id if providers else "jax-native"
    return ExecutionPlan(
        selected.candidate_id,
        backend,
        _identifier(precision_policy_id, "precision_policy_id"),
        _identifier(solver_policy_id, "solver_policy_id"),
        device_mesh_id=selected.group.group_id,
        reduction_policy_id=reduction_policy_id,
        policy_id=policy.policy_id,
        requirements_id=selected.requirements_id,
        inventory_id=inventory.inventory_id,
        group=selected.group,
        axis_bindings=selected.axis_bindings,
        value_placements=selected.value_placements,
        providers=providers,
        resource_evidence=selected.resource_evidence,
        determinism=policy.determinism,
        recovery=policy.recovery,
        decision_evidence=(f"selected {selected.name}", *rejected),
    )


def _power_of_two_alignment(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of two; got {value}.")
    return value


def _nonnegative_bytes(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative; got {value}.")
    return value


def _align_up(offset: int, alignment: int, /) -> int:
    mask = alignment - 1
    return (offset + mask) & ~mask


@final
class BufferAddressContract(StrictModule, NonTrainableState):
    """Port address-stability, alignment, and memory-space contract.

    Used by :func:`negotiate_port_copy_mode` to determine whether an upstream
    port can feed a downstream port zero-copy or must stage through a fixed
    destination buffer.
    """

    provides_fixed_address: bool = eqx.field(static=True)
    requires_fixed_address: bool = eqx.field(static=True)
    alignment_bytes: int = eqx.field(static=True)
    memory_space: MemorySpaceKind = eqx.field(static=True)
    contract_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        provides_fixed_address: bool,
        requires_fixed_address: bool,
        alignment_bytes: int = 128,
        memory_space: MemorySpaceKind = "device",
    ) -> None:
        if not isinstance(provides_fixed_address, bool):
            raise TypeError("provides_fixed_address must be a bool.")
        if not isinstance(requires_fixed_address, bool):
            raise TypeError("requires_fixed_address must be a bool.")
        alignment = _power_of_two_alignment(alignment_bytes, "alignment_bytes")
        space = parse(memory_space, MemorySpaceKind, "memory_space")
        self.provides_fixed_address = provides_fixed_address
        self.requires_fixed_address = requires_fixed_address
        self.alignment_bytes = alignment
        self.memory_space = space
        self.contract_id = canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": "buffer-address-contract",
            "provides_fixed_address": self.provides_fixed_address,
            "requires_fixed_address": self.requires_fixed_address,
            "alignment_bytes": self.alignment_bytes,
            "memory_space": self.memory_space,
        }


@checked
def negotiate_port_copy_mode(
    upstream: BufferAddressContract,
    downstream: BufferAddressContract,
    /,
) -> ConnectionCopyMode:
    """Resolve zero-copy vs staged-copy across one directed port connection.

    Zero-copy is admitted iff:
      1. Both ports inhabit the same ``memory_space``,
      2. Upstream alignment is at least downstream's required alignment, and
      3. ``(not downstream.requires_fixed_address) or upstream.provides_fixed_address``.
    """
    if upstream.memory_space != downstream.memory_space:
        return "staged-copy"
    if upstream.alignment_bytes < downstream.alignment_bytes:
        return "staged-copy"
    if (not downstream.requires_fixed_address) or upstream.provides_fixed_address:
        return "zero-copy"
    return "staged-copy"


@final
class StageBufferRequirement(StrictModule, NonTrainableState):
    """Named allocation requirement inside one of the five pipeline arena tiers."""

    stage_id: str = eqx.field(static=True)
    buffer_name: str = eqx.field(static=True)
    tier: PipelineArenaTier = eqx.field(static=True)
    size_bytes: int = eqx.field(static=True)
    alignment_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        stage_id: str,
        buffer_name: str,
        tier: PipelineArenaTier,
        size_bytes: int,
        /,
        *,
        alignment_bytes: int = 128,
    ) -> None:
        self.stage_id = _identifier(stage_id, "stage_id")
        self.buffer_name = _identifier(buffer_name, "buffer_name")
        self.tier = parse(tier, PipelineArenaTier, "tier")
        self.size_bytes = _nonnegative_bytes(size_bytes, "size_bytes")
        self.alignment_bytes = _power_of_two_alignment(alignment_bytes, "alignment_bytes")

    def to_payload(self) -> dict[str, object]:
        return {
            "stage_id": self.stage_id,
            "buffer_name": self.buffer_name,
            "tier": self.tier,
            "size_bytes": self.size_bytes,
            "alignment_bytes": self.alignment_bytes,
        }


@final
class StageBufferSlice(StrictModule, NonTrainableState):
    """Resolved static aligned slice inside one arena tier."""

    stage_id: str = eqx.field(static=True)
    buffer_name: str = eqx.field(static=True)
    tier: PipelineArenaTier = eqx.field(static=True)
    offset_bytes: int = eqx.field(static=True)
    size_bytes: int = eqx.field(static=True)
    alignment_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        stage_id: str,
        buffer_name: str,
        tier: PipelineArenaTier,
        offset_bytes: int,
        size_bytes: int,
        alignment_bytes: int,
        /,
    ) -> None:
        stage = _identifier(stage_id, "stage_id")
        buf = _identifier(buffer_name, "buffer_name")
        tier_ = parse(tier, PipelineArenaTier, "tier")
        offset = _nonnegative_bytes(offset_bytes, "offset_bytes")
        size = _nonnegative_bytes(size_bytes, "size_bytes")
        alignment = _power_of_two_alignment(alignment_bytes, "alignment_bytes")
        if offset % alignment != 0:
            raise ValueError(
                f"offset_bytes ({offset}) must be aligned to {alignment} bytes."
            )
        self.stage_id = stage
        self.buffer_name = buf
        self.tier = tier_
        self.offset_bytes = offset
        self.size_bytes = size
        self.alignment_bytes = alignment

    @property
    def end_bytes(self) -> int:
        return self.offset_bytes + self.size_bytes

    def to_payload(self) -> dict[str, object]:
        return {
            "stage_id": self.stage_id,
            "buffer_name": self.buffer_name,
            "tier": self.tier,
            "offset_bytes": self.offset_bytes,
            "size_bytes": self.size_bytes,
            "alignment_bytes": self.alignment_bytes,
        }


@final
class PipelineBufferPlan(StrictModule, NonTrainableState):
    """Deterministic five-tier static bump arena layout for a compiled pipeline."""

    tier_bytes: tuple[tuple[PipelineArenaTier, int], ...] = eqx.field(static=True)
    slices: tuple[StageBufferSlice, ...]
    default_alignment_bytes: int = eqx.field(static=True)
    total_host_bytes: int = eqx.field(static=True)
    total_device_bytes: int = eqx.field(static=True)
    dynamic_upload_bytes: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        tier_bytes: Mapping[PipelineArenaTier, int],
        slices: Sequence[StageBufferSlice],
        /,
        *,
        default_alignment_bytes: int = 128,
    ) -> None:
        alignment = _power_of_two_alignment(
            default_alignment_bytes, "default_alignment_bytes"
        )
        tier_map = dict.fromkeys(PIPELINE_ARENA_TIERS, 0)
        for key, size in tier_bytes.items():
            tier = parse(key, PipelineArenaTier, "tier")
            tier_map[tier] = _nonnegative_bytes(size, f"tier {tier!r} bytes")
        canonical_tiers = tuple(tier_map.items())
        slice_tuple = tuple(slices)
        if any(not isinstance(item, StageBufferSlice) for item in slice_tuple):
            raise TypeError("slices must contain StageBufferSlice values.")
        by_tier: dict[PipelineArenaTier, list[StageBufferSlice]] = {
            tier: [] for tier in PIPELINE_ARENA_TIERS
        }
        seen: set[tuple[str, str, PipelineArenaTier]] = set()
        for item in slice_tuple:
            key = (item.stage_id, item.buffer_name, item.tier)
            if key in seen:
                raise ValueError(f"Duplicate buffer requirement for {key!r}.")
            seen.add(key)
            if item.alignment_bytes < alignment or item.end_bytes > tier_map[item.tier]:
                raise ValueError(
                    f"Buffer slice {key!r} is outside the aligned tier layout."
                )
            if item.size_bytes:
                by_tier[item.tier].append(item)
        for tier, items in by_tier.items():
            end = 0
            for item in sorted(items, key=lambda item: item.offset_bytes):
                if item.offset_bytes < end:
                    raise ValueError(f"Overlapping buffer slices in tier {tier!r}.")
                end = item.end_bytes
        host_bytes = tier_map["static-desc-host"] + tier_map["dynamic-desc-host"]
        device_bytes = (
            tier_map["static-desc-device"]
            + tier_map["dynamic-desc-device"]
            + tier_map["device-tensors"]
        )
        self.tier_bytes = canonical_tiers
        self.slices = slice_tuple
        self.default_alignment_bytes = alignment
        self.total_host_bytes = host_bytes
        self.total_device_bytes = device_bytes
        self.dynamic_upload_bytes = tier_map["dynamic-desc-device"]
        self.plan_id = canonical_fingerprint(self.to_payload())

    def tier_size(self, tier: PipelineArenaTier, /) -> int:
        target = parse(tier, PipelineArenaTier, "tier")
        for candidate, size in self.tier_bytes:
            if candidate == target:
                return size
        raise KeyError(f"Unknown pipeline arena tier {target!r}.")

    def tier_slices(self, tier: PipelineArenaTier, /) -> tuple[StageBufferSlice, ...]:
        target = parse(tier, PipelineArenaTier, "tier")
        return tuple(item for item in self.slices if item.tier == target)

    def slice_for(
        self,
        stage_id: str,
        buffer_name: str,
        /,
        *,
        tier: PipelineArenaTier | None = None,
    ) -> StageBufferSlice:
        stage = _identifier(stage_id, "stage_id")
        buf = _identifier(buffer_name, "buffer_name")
        tier_ = None if tier is None else parse(tier, PipelineArenaTier, "tier")
        matches = tuple(
            item
            for item in self.slices
            if item.stage_id == stage
            and item.buffer_name == buf
            and (tier_ is None or item.tier == tier_)
        )
        if not matches:
            raise KeyError(
                f"No buffer slice for stage {stage!r}, buffer {buf!r}, tier {tier_!r}."
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous buffer slice lookup for stage {stage!r}, buffer {buf!r}; "
                "specify tier explicitly."
            )
        return matches[0]

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": "pipeline-buffer-plan",
            "default_alignment_bytes": self.default_alignment_bytes,
            "tier_bytes": [[tier, size] for tier, size in self.tier_bytes],
            "slices": [item.to_payload() for item in self.slices],
        }


def resolve_pipeline_buffer_plan(
    requirements: Sequence[StageBufferRequirement],
    /,
    *,
    default_alignment_bytes: int = 128,
) -> PipelineBufferPlan:
    """Resolve deterministic, power-of-two aligned non-overlapping arena offsets.

    Assigns monotonic offsets independently within each of the five arena tiers
    (``static-desc-host``, ``static-desc-device``, ``dynamic-desc-host``,
    (``"static-desc-host"``, ``"static-desc-device"``, ``"dynamic-desc-host"``,
    ``"dynamic-desc-device"``, ``"device-tensors"``). Empty slices have offset zero
    and consume no capacity or alignment padding.
    """
    default_alignment = _power_of_two_alignment(
        default_alignment_bytes, "default_alignment_bytes"
    )
    reqs = tuple(requirements)
    if any(not isinstance(req, StageBufferRequirement) for req in reqs):
        raise TypeError("requirements must contain StageBufferRequirement values.")

    cursors: dict[PipelineArenaTier, int] = {tier: 0 for tier in PIPELINE_ARENA_TIERS}
    slices: list[StageBufferSlice] = []
    for req in reqs:
        alignment = max(default_alignment, req.alignment_bytes)
        offset = _align_up(cursors[req.tier], alignment) if req.size_bytes else 0
        if req.size_bytes > 0:
            cursors[req.tier] = offset + req.size_bytes
        slices.append(
            StageBufferSlice(
                req.stage_id,
                req.buffer_name,
                req.tier,
                offset,
                req.size_bytes,
                alignment,
            )
        )
    tier_totals: dict[PipelineArenaTier, int] = {
        tier: _align_up(cursor, default_alignment) if cursor > 0 else 0
        for tier, cursor in cursors.items()
    }
    return PipelineBufferPlan(
        tier_totals,
        slices,
        default_alignment_bytes=default_alignment,
    )


__all__ = (
    "AxisBinding",
    "BufferAddressContract",
    "ConnectionCopyMode",
    "ExecutionAdmissionError",
    "ExecutionCandidate",
    "ExecutionPlan",
    "ExecutionRequirements",
    "LogicalAxis",
    "LogicalAxisKind",
    "MemorySpaceKind",
    "PIPELINE_ARENA_TIERS",
    "PipelineArenaTier",
    "PipelineBufferPlan",
    "PlacementKind",
    "ProviderBinding",
    "StageBufferRequirement",
    "StageBufferSlice",
    "ValuePlacement",
    "negotiate_port_copy_mode",
    "resolve_execution_plan",
    "resolve_pipeline_buffer_plan",
)
