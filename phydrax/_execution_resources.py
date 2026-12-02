#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Provider-neutral resource requests, inventories, and allocations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx

from ._execution_sampling import DeviceMemorySample, HostMemorySample
from ._fingerprint import canonical_fingerprint
from ._strict import StrictModule
from ._trainable import NonTrainableState
from ._validation import normalized_identifier
from .typing import checked, parse


MemoryEnvelope: TypeAlias = Literal["declared", "certified"]
"""`declared` checks ceilings against owner estimates; `certified` also requires
measured available host memory and device allocator headroom for the placement."""

ResourceMemoryBasis: TypeAlias = Literal[
    "declared", "compiler_analysis", "sampled", "provider_estimate"
]
"""Peak-byte provenance; samples and vendor estimates are not allocation bounds."""

type BlockSizingPreference = Literal[
    "largest-feasible", "lowest-latency", "smallest-memory"
]
"""Deterministic selection criterion among feasible candidate block sizes."""


def _identifier(value: str, name: str) -> str:
    return normalized_identifier(value, name)


def _identifiers(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{name} values must be a sequence of strings")
    normalized = tuple(sorted(_identifier(value, name) for value in values))
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} values must be unique")
    return normalized


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _optional_byte_count(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _optional_positive_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _process_host_records(
    values: Mapping[int, str] | Sequence[tuple[int, str]],
    name: str,
    /,
) -> tuple[tuple[int, str], ...]:
    items = values.items() if isinstance(values, Mapping) else values
    records = tuple(
        sorted(
            (int(process), _identifier(host, f"{name} host ID"))
            for process, host in items
        )
    )
    if len({process for process, _ in records}) != len(records):
        raise ValueError(f"{name} process indices must be unique")
    return records


class ExecutionAdmissionError(RuntimeError):
    """No owner-approved execution candidate satisfies policy and resources."""


class MemoryBudgetError(MemoryError):
    """Preflight refusal: an operation's admitted bytes exceed a declared budget.

    ``budget`` names the owner's byte-cap parameter; ``required_bytes`` is the
    owner's admission estimate for the refused work and ``limit_bytes`` the cap.
    """

    budget: str
    required_bytes: int
    limit_bytes: int
    detail: str | None

    def __init__(
        self,
        budget: str,
        required_bytes: int,
        limit_bytes: int,
        /,
        *,
        detail: str | None = None,
    ) -> None:
        name = _identifier(budget, "budget")
        for value, label in (
            (required_bytes, "required_bytes"),
            (limit_bytes, "limit_bytes"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{label} must be an integer.")
            if value < 0:
                raise ValueError(f"{label} must be non-negative.")
        if detail is not None and not isinstance(detail, str):
            raise TypeError("detail must be a string or None.")
        self.budget = name
        self.required_bytes = required_bytes
        self.limit_bytes = limit_bytes
        self.detail = detail
        message = (
            f"{name} admits {limit_bytes} bytes; the operation requires {required_bytes}."
        )
        if detail:
            message = f"{message} {detail}"
        super().__init__(message)


class DistributionMode(str, Enum):
    """How an operation may use the initialized resource allocation."""

    SINGLE = "single"
    AUTO = "auto"
    DISTRIBUTED = "distributed"


class DeterminismScope(str, Enum):
    """Reproducibility contract requested from an execution plan."""

    LOGICAL = "logical"
    TOPOLOGY = "topology"
    BITWISE = "bitwise"


class RecoveryPolicy(str, Enum):
    """Failure boundary for an execution group."""

    FAIL_FAST = "fail_fast"
    CHECKPOINT_RESTART = "checkpoint_restart"


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    """Total resources and fail-closed component budgets for one allocation."""

    cpu_cores: int
    memory_bytes: int
    accelerator_count: int = 0
    host_count: int = 1
    process_count: int = 1
    accelerator_platform: str | None = None
    accelerator_vendor: str | None = None
    minimum_accelerator_memory_bytes: int | None = None
    exclusive: bool = True
    maximum_device_bytes: int | None = None
    maximum_host_bytes: int | None = None
    maximum_compilation_cache_bytes: int | None = None
    maximum_halo_collective_bytes: int | None = None
    maximum_checkpoint_staging_bytes: int | None = None
    maximum_output_backlog_bytes: int | None = None
    required_dtypes: tuple[str, ...] = ()
    required_backends: tuple[str, ...] = ()
    required_collectives: tuple[str, ...] = ()
    memory_envelope: MemoryEnvelope = "declared"
    maximum_step_latency_ns: int | None = None

    def __post_init__(self) -> None:
        parse(self.memory_envelope, MemoryEnvelope, "memory_envelope")
        if self.cpu_cores <= 0:
            raise ValueError("cpu_cores must be positive")
        if self.memory_bytes <= 0:
            raise ValueError("memory_bytes must be positive")
        if self.accelerator_count < 0:
            raise ValueError("accelerator_count must be non-negative")
        if self.host_count <= 0:
            raise ValueError("host_count must be positive")
        if self.process_count < self.host_count:
            raise ValueError("process_count must be at least host_count")
        if self.accelerator_platform is not None:
            object.__setattr__(
                self,
                "accelerator_platform",
                _identifier(self.accelerator_platform, "accelerator_platform"),
            )
        if self.accelerator_vendor is not None:
            object.__setattr__(
                self,
                "accelerator_vendor",
                _identifier(self.accelerator_vendor, "accelerator_vendor"),
            )
        if (
            self.minimum_accelerator_memory_bytes is not None
            and self.minimum_accelerator_memory_bytes <= 0
        ):
            raise ValueError("minimum_accelerator_memory_bytes must be positive")
        accelerator_constraints = (
            self.accelerator_platform is not None
            or self.accelerator_vendor is not None
            or self.minimum_accelerator_memory_bytes is not None
        )
        if self.accelerator_count == 0 and accelerator_constraints:
            raise ValueError("accelerator constraints require accelerator_count > 0")
        for name in (
            "maximum_device_bytes",
            "maximum_host_bytes",
            "maximum_compilation_cache_bytes",
            "maximum_halo_collective_bytes",
            "maximum_checkpoint_staging_bytes",
            "maximum_output_backlog_bytes",
        ):
            object.__setattr__(
                self,
                name,
                _optional_byte_count(object.__getattribute__(self, name), name),
            )
        object.__setattr__(
            self,
            "maximum_step_latency_ns",
            _optional_positive_int(
                self.maximum_step_latency_ns, "maximum_step_latency_ns"
            ),
        )
        object.__setattr__(
            self,
            "required_dtypes",
            _identifiers(self.required_dtypes, "required dtype"),
        )
        object.__setattr__(
            self,
            "required_backends",
            _identifiers(self.required_backends, "required backend"),
        )
        object.__setattr__(
            self,
            "required_collectives",
            _identifiers(self.required_collectives, "required collective"),
        )

    @property
    def resource_id(self) -> str:
        return canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "cpu_cores": self.cpu_cores,
            "memory_bytes": self.memory_bytes,
            "accelerator_count": self.accelerator_count,
            "host_count": self.host_count,
            "process_count": self.process_count,
            "accelerator_platform": self.accelerator_platform,
            "accelerator_vendor": self.accelerator_vendor,
            "minimum_accelerator_memory_bytes": (self.minimum_accelerator_memory_bytes),
            "exclusive": self.exclusive,
        }
        if (
            self.maximum_device_bytes is not None
            or self.maximum_host_bytes is not None
            or self.maximum_compilation_cache_bytes is not None
            or self.maximum_halo_collective_bytes is not None
            or self.maximum_checkpoint_staging_bytes is not None
            or self.maximum_output_backlog_bytes is not None
            or self.required_dtypes
            or self.required_backends
            or self.required_collectives
            or self.memory_envelope != "declared"
            or self.maximum_step_latency_ns is not None
        ):
            payload.update(
                {
                    "maximum_device_bytes": self.maximum_device_bytes,
                    "maximum_host_bytes": self.maximum_host_bytes,
                    "maximum_compilation_cache_bytes": (
                        self.maximum_compilation_cache_bytes
                    ),
                    "maximum_halo_collective_bytes": (self.maximum_halo_collective_bytes),
                    "maximum_checkpoint_staging_bytes": (
                        self.maximum_checkpoint_staging_bytes
                    ),
                    "maximum_output_backlog_bytes": (self.maximum_output_backlog_bytes),
                    "required_dtypes": list(self.required_dtypes),
                    "required_backends": list(self.required_backends),
                    "required_collectives": list(self.required_collectives),
                }
            )
            if self.memory_envelope != "declared":
                payload["memory_envelope"] = self.memory_envelope
            if self.maximum_step_latency_ns is not None:
                payload["maximum_step_latency_ns"] = self.maximum_step_latency_ns
        return payload

    @classmethod
    def from_payload(cls, value: Mapping[str, Any], /) -> ResourceRequest:
        return cls(
            value["cpu_cores"],
            value["memory_bytes"],
            accelerator_count=value.get("accelerator_count", 0),
            host_count=value.get("host_count", 1),
            process_count=value.get("process_count", 1),
            accelerator_platform=value.get("accelerator_platform"),
            accelerator_vendor=value.get("accelerator_vendor"),
            minimum_accelerator_memory_bytes=value.get(
                "minimum_accelerator_memory_bytes"
            ),
            exclusive=value.get("exclusive", True),
            maximum_device_bytes=value.get("maximum_device_bytes"),
            maximum_host_bytes=value.get("maximum_host_bytes"),
            maximum_compilation_cache_bytes=value.get("maximum_compilation_cache_bytes"),
            maximum_halo_collective_bytes=value.get("maximum_halo_collective_bytes"),
            maximum_checkpoint_staging_bytes=value.get(
                "maximum_checkpoint_staging_bytes"
            ),
            maximum_output_backlog_bytes=value.get("maximum_output_backlog_bytes"),
            required_dtypes=tuple(value.get("required_dtypes", ())),
            required_backends=tuple(value.get("required_backends", ())),
            required_collectives=tuple(value.get("required_collectives", ())),
            memory_envelope=value.get("memory_envelope", "declared"),
            maximum_step_latency_ns=value.get("maximum_step_latency_ns"),
        )


@dataclass(frozen=True, slots=True)
class ExecutionResourceEvidence:
    """Candidate memory/storage estimates and explicitly attested capabilities.

    ``memory_basis`` distinguishes owner-declared capacity bounds, XLA compiled
    analysis, samples, and vendor estimates. Neither samples nor vendor estimates
    certify an allocation bound, including preparation and hidden host storage.
    Live measurements (RSS, allocator counters) belong to `ResourceInventory`.
    """

    per_device_peak_bytes: int | None = None
    per_device_reserve_bytes: int | None = None
    per_host_peak_bytes: int | None = None
    per_host_reserve_bytes: int | None = None
    compilation_cache_bytes: int | None = None
    halo_collective_bytes: int | None = None
    checkpoint_staging_bytes: int | None = None
    output_backlog_bytes: int | None = None
    dtypes: tuple[str, ...] = ()
    backends: tuple[str, ...] = ()
    collectives: tuple[str, ...] = ()
    memory_basis: ResourceMemoryBasis = "declared"

    def __post_init__(self) -> None:
        parse(self.memory_basis, ResourceMemoryBasis, "memory_basis")
        for name in (
            "per_device_peak_bytes",
            "per_device_reserve_bytes",
            "per_host_peak_bytes",
            "per_host_reserve_bytes",
            "compilation_cache_bytes",
            "halo_collective_bytes",
            "checkpoint_staging_bytes",
            "output_backlog_bytes",
        ):
            object.__setattr__(
                self,
                name,
                _optional_byte_count(object.__getattribute__(self, name), name),
            )
        object.__setattr__(self, "dtypes", _identifiers(self.dtypes, "dtype"))
        object.__setattr__(self, "backends", _identifiers(self.backends, "backend"))
        object.__setattr__(
            self,
            "collectives",
            _identifiers(self.collectives, "collective"),
        )

    @property
    def evidence_id(self) -> str:
        return canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "per_device_peak_bytes": self.per_device_peak_bytes,
            "per_device_reserve_bytes": self.per_device_reserve_bytes,
            "per_host_peak_bytes": self.per_host_peak_bytes,
            "per_host_reserve_bytes": self.per_host_reserve_bytes,
            "compilation_cache_bytes": self.compilation_cache_bytes,
            "halo_collective_bytes": self.halo_collective_bytes,
            "checkpoint_staging_bytes": self.checkpoint_staging_bytes,
            "output_backlog_bytes": self.output_backlog_bytes,
            "dtypes": list(self.dtypes),
            "backends": list(self.backends),
            "collectives": list(self.collectives),
            "memory_basis": self.memory_basis,
        }

    @classmethod
    def from_payload(
        cls,
        value: Mapping[str, Any],
        /,
    ) -> ExecutionResourceEvidence:
        return cls(
            per_device_peak_bytes=value.get("per_device_peak_bytes"),
            per_device_reserve_bytes=value.get("per_device_reserve_bytes"),
            per_host_peak_bytes=value.get("per_host_peak_bytes"),
            per_host_reserve_bytes=value.get("per_host_reserve_bytes"),
            compilation_cache_bytes=value.get("compilation_cache_bytes"),
            halo_collective_bytes=value.get("halo_collective_bytes"),
            checkpoint_staging_bytes=value.get("checkpoint_staging_bytes"),
            output_backlog_bytes=value.get("output_backlog_bytes"),
            dtypes=tuple(value.get("dtypes", ())),
            backends=tuple(value.get("backends", ())),
            collectives=tuple(value.get("collectives", ())),
            memory_basis=value.get("memory_basis", "declared"),
        )


@dataclass(frozen=True, slots=True)
class DeviceResource:
    """Serializable description of one JAX-visible device."""

    process_index: int
    device_id: int
    local_device_id: int | None
    platform: str
    kind: str
    memory_bytes: int | None = None
    vendor: str | None = None

    def __post_init__(self) -> None:
        if self.process_index < 0 or self.device_id < 0:
            raise ValueError("process_index and device_id must be non-negative")
        if self.local_device_id is not None and self.local_device_id < 0:
            raise ValueError("local_device_id must be non-negative")
        if self.memory_bytes is not None and (
            isinstance(self.memory_bytes, bool)
            or not isinstance(self.memory_bytes, int)
            or self.memory_bytes <= 0
        ):
            raise ValueError("memory_bytes must be a positive integer or None")
        object.__setattr__(self, "platform", _identifier(self.platform, "platform"))
        object.__setattr__(self, "kind", _identifier(self.kind, "kind"))
        if self.vendor is not None:
            object.__setattr__(self, "vendor", _identifier(self.vendor, "vendor"))

    @property
    def key(self) -> tuple[int, int]:
        return (self.process_index, self.device_id)

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "process_index": self.process_index,
            "device_id": self.device_id,
            "local_device_id": self.local_device_id,
            "platform": self.platform,
            "kind": self.kind,
        }
        if self.memory_bytes is not None:
            payload["memory_bytes"] = self.memory_bytes
        if self.vendor is not None:
            payload["vendor"] = self.vendor
        return payload


@dataclass(frozen=True, slots=True)
class ResourceInventory:
    """Observed resources in one initialized JAX runtime.

    ``host_memory`` and ``device_memory`` are timestamped observations used by
    certified memory admission. They are evidence, not identity, so they are
    excluded from ``inventory_id`` and ``to_payload``.
    """

    process_count: int
    process_index: int
    devices: tuple[DeviceResource, ...]
    process_host_ids: tuple[tuple[int, str], ...]
    host_memory: tuple[HostMemorySample, ...]
    device_memory: tuple[DeviceMemorySample, ...]

    def __init__(
        self,
        process_count: int,
        process_index: int,
        devices: Sequence[DeviceResource],
        *,
        process_host_ids: Mapping[int, str] | Sequence[tuple[int, str]] = (),
        host_memory: Sequence[HostMemorySample] = (),
        device_memory: Sequence[DeviceMemorySample] = (),
    ) -> None:
        devices_ = tuple(devices)
        hosts = _process_host_records(process_host_ids, "inventory")
        host_samples = tuple(host_memory)
        device_samples = tuple(device_memory)
        if process_count <= 0:
            raise ValueError("process_count must be positive")
        if not 0 <= process_index < process_count:
            raise ValueError("process_index must be in [0, process_count)")
        if not devices_:
            raise ValueError("devices cannot be empty")
        if len({device.key for device in devices_}) != len(devices_):
            raise ValueError("device resources must have unique process/device keys")
        if any(device.process_index >= process_count for device in devices_):
            raise ValueError("device process_index exceeds process_count")
        if hosts and tuple(process for process, _ in hosts) != tuple(
            range(process_count)
        ):
            raise ValueError(
                "inventory process_host_ids must map every process exactly once"
            )
        if any(not isinstance(sample, HostMemorySample) for sample in host_samples):
            raise TypeError("host_memory must contain HostMemorySample values")
        if len({sample.process_index for sample in host_samples}) != len(
            host_samples
        ) or any(sample.process_index >= process_count for sample in host_samples):
            raise ValueError("host_memory processes must be unique inventory processes")
        if any(not isinstance(sample, DeviceMemorySample) for sample in device_samples):
            raise TypeError("device_memory must contain DeviceMemorySample values")
        device_keys = {device.key for device in devices_}
        if len({sample.key for sample in device_samples}) != len(device_samples) or any(
            sample.key not in device_keys for sample in device_samples
        ):
            raise ValueError("device_memory keys must be unique inventory devices")
        object.__setattr__(self, "process_count", process_count)
        object.__setattr__(self, "process_index", process_index)
        object.__setattr__(self, "devices", devices_)
        object.__setattr__(self, "process_host_ids", hosts)
        object.__setattr__(
            self,
            "host_memory",
            tuple(sorted(host_samples, key=lambda sample: sample.process_index)),
        )
        object.__setattr__(
            self,
            "device_memory",
            tuple(sorted(device_samples, key=lambda sample: sample.key)),
        )

    @property
    def inventory_id(self) -> str:
        return canonical_fingerprint(self.to_payload())

    @property
    def platforms(self) -> tuple[str, ...]:
        return tuple(sorted({device.platform for device in self.devices}))

    @property
    def local_devices(self) -> tuple[DeviceResource, ...]:
        return tuple(
            device
            for device in self.devices
            if device.process_index == self.process_index
        )

    def to_payload(self) -> dict[str, object]:
        devices: list[dict[str, object]] = []
        for device in self.devices:
            record: dict[str, object] = {
                "process_index": device.process_index,
                "device_id": device.device_id,
                "platform": device.platform,
                "kind": device.kind,
            }
            if device.memory_bytes is not None:
                record["memory_bytes"] = device.memory_bytes
            if device.vendor is not None:
                record["vendor"] = device.vendor
            devices.append(record)
        payload: dict[str, object] = {
            "process_count": self.process_count,
            "devices": devices,
        }
        if self.process_host_ids:
            payload["process_host_ids"] = [
                [process, host] for process, host in self.process_host_ids
            ]
        return payload


@dataclass(frozen=True, slots=True)
class ExecutionGroupSpec:
    """Serializable process/device reservation for one coupled computation."""

    group_id: str
    process_indices: tuple[int, ...]
    device_keys: tuple[tuple[int, int], ...]
    mesh_axes: tuple[tuple[str, int], ...] = ()
    parent_group_id: str | None = None
    process_host_ids: tuple[tuple[int, str], ...] = ()

    def __init__(
        self,
        group_id: str,
        process_indices: Sequence[int],
        device_keys: Sequence[tuple[int, int]],
        *,
        mesh_axes: Sequence[tuple[str, int]] = (),
        parent_group_id: str | None = None,
        process_host_ids: Mapping[int, str] | Sequence[tuple[int, str]] = (),
    ) -> None:
        group = _identifier(group_id, "group_id")
        processes = tuple(process_indices)
        devices = tuple((int(process), int(device)) for process, device in device_keys)
        axes = tuple(
            (_identifier(name, "mesh axis"), int(size)) for name, size in mesh_axes
        )
        hosts = _process_host_records(process_host_ids, "group")
        if not processes or len(set(processes)) != len(processes):
            raise ValueError("process_indices must be non-empty and unique")
        if min(processes) < 0:
            raise ValueError("process_indices must be non-negative")
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("device_keys must be non-empty and unique")
        if any(process not in processes for process, _ in devices):
            raise ValueError("every device must belong to a group process")
        if len({name for name, _ in axes}) != len(axes):
            raise ValueError("mesh axis names must be unique")
        if any(size <= 0 for _, size in axes):
            raise ValueError("mesh axis sizes must be positive")
        mesh_size = 1
        for _, size in axes:
            mesh_size *= size
        if axes and mesh_size != len(devices):
            raise ValueError("mesh axis product must equal the number of devices")
        if hosts and tuple(process for process, _ in hosts) != tuple(sorted(processes)):
            raise ValueError("group process_host_ids must map every group process")
        object.__setattr__(self, "group_id", group)
        object.__setattr__(self, "process_indices", processes)
        object.__setattr__(self, "device_keys", devices)
        object.__setattr__(self, "mesh_axes", axes)
        object.__setattr__(self, "process_host_ids", hosts)
        object.__setattr__(
            self,
            "parent_group_id",
            None
            if parent_group_id is None
            else _identifier(parent_group_id, "parent_group_id"),
        )

    @property
    def device_count(self) -> int:
        return len(self.device_keys)

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "group_id": self.group_id,
            "process_indices": list(self.process_indices),
            "device_keys": [list(key) for key in self.device_keys],
            "mesh_axes": [[name, size] for name, size in self.mesh_axes],
            "parent_group_id": self.parent_group_id,
        }
        if self.process_host_ids:
            payload["process_host_ids"] = [
                [process, host] for process, host in self.process_host_ids
            ]
        return payload


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """User intent resolved against owner-supplied execution candidates."""

    distribution: DistributionMode = DistributionMode.SINGLE
    resources: ResourceRequest | None = None
    provider_preferences: tuple[str, ...] = ()
    strict_providers: bool = False
    determinism: DeterminismScope = DeterminismScope.LOGICAL
    recovery: RecoveryPolicy = RecoveryPolicy.FAIL_FAST
    maximum_gather_bytes: int | None = None

    def __init__(
        self,
        distribution: DistributionMode = DistributionMode.SINGLE,
        *,
        resources: ResourceRequest | None = None,
        provider_preferences: Sequence[str] = (),
        strict_providers: bool = False,
        determinism: DeterminismScope = DeterminismScope.LOGICAL,
        recovery: RecoveryPolicy = RecoveryPolicy.FAIL_FAST,
        maximum_gather_bytes: int | None = None,
    ) -> None:
        providers = tuple(
            _identifier(provider, "provider preference")
            for provider in provider_preferences
        )
        if len(set(providers)) != len(providers):
            raise ValueError("provider_preferences must be unique")
        if strict_providers and not providers:
            raise ValueError("strict_providers requires provider_preferences")
        if maximum_gather_bytes is not None and maximum_gather_bytes < 0:
            raise ValueError("maximum_gather_bytes must be non-negative")
        object.__setattr__(self, "distribution", DistributionMode(distribution))
        object.__setattr__(self, "resources", resources)
        object.__setattr__(self, "provider_preferences", providers)
        object.__setattr__(self, "strict_providers", bool(strict_providers))
        object.__setattr__(self, "determinism", DeterminismScope(determinism))
        object.__setattr__(self, "recovery", RecoveryPolicy(recovery))
        object.__setattr__(self, "maximum_gather_bytes", maximum_gather_bytes)

    @classmethod
    def single(cls) -> ExecutionPolicy:
        return cls(DistributionMode.SINGLE)

    @classmethod
    def auto(
        cls,
        *,
        resources: ResourceRequest | None = None,
        provider_preferences: Sequence[str] = (),
        determinism: DeterminismScope = DeterminismScope.LOGICAL,
        recovery: RecoveryPolicy = RecoveryPolicy.FAIL_FAST,
        maximum_gather_bytes: int | None = None,
    ) -> ExecutionPolicy:
        return cls(
            DistributionMode.AUTO,
            resources=resources,
            provider_preferences=provider_preferences,
            determinism=determinism,
            recovery=recovery,
            maximum_gather_bytes=maximum_gather_bytes,
        )

    @property
    def policy_id(self) -> str:
        return canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "distribution": self.distribution.value,
            "resources": None if self.resources is None else self.resources.to_payload(),
            "provider_preferences": list(self.provider_preferences),
            "strict_providers": self.strict_providers,
            "determinism": self.determinism.value,
            "recovery": self.recovery.value,
            "maximum_gather_bytes": self.maximum_gather_bytes,
        }


@final
class StageResourceEstimate(StrictModule, NonTrainableState):
    """Per-stage pre-allocation memory and latency estimate at one block size."""

    stage_id: str = eqx.field(static=True)
    device_bytes: int = eqx.field(static=True)
    host_bytes: int = eqx.field(static=True)
    latency_ns: int = eqx.field(static=True)

    def __init__(
        self,
        stage_id: str,
        device_bytes: int,
        host_bytes: int,
        latency_ns: int,
        /,
    ) -> None:
        self.stage_id = _identifier(stage_id, "stage_id")
        self.device_bytes = _nonnegative_int(device_bytes, "device_bytes")
        self.host_bytes = _nonnegative_int(host_bytes, "host_bytes")
        self.latency_ns = _nonnegative_int(latency_ns, "latency_ns")

    def to_payload(self) -> dict[str, object]:
        return {
            "stage_id": self.stage_id,
            "device_bytes": self.device_bytes,
            "host_bytes": self.host_bytes,
            "latency_ns": self.latency_ns,
        }


@final
class StageResourceModel(StrictModule, NonTrainableState):
    """Pre-allocation memory and step-latency model for one pipeline stage.

    By default, device bytes, host bytes, and latency follow affine models
    ``fixed + per_item * block_size``. Supplying an explicit estimator callable
    overrides the corresponding affine formula for non-linear stage scaling.
    """

    stage_id: str = eqx.field(static=True)
    fixed_device_bytes: int = eqx.field(static=True)
    per_item_device_bytes: int = eqx.field(static=True)
    fixed_host_bytes: int = eqx.field(static=True)
    per_item_host_bytes: int = eqx.field(static=True)
    fixed_latency_ns: int = eqx.field(static=True)
    per_item_latency_ns: int = eqx.field(static=True)
    device_bytes_estimator: Callable[[int], int] | None
    host_bytes_estimator: Callable[[int], int] | None
    latency_ns_estimator: Callable[[int], int] | None

    def __init__(
        self,
        stage_id: str,
        /,
        *,
        fixed_device_bytes: int = 0,
        per_item_device_bytes: int = 0,
        fixed_host_bytes: int = 0,
        per_item_host_bytes: int = 0,
        fixed_latency_ns: int = 0,
        per_item_latency_ns: int = 0,
        device_bytes_estimator: Callable[[int], int] | None = None,
        host_bytes_estimator: Callable[[int], int] | None = None,
        latency_ns_estimator: Callable[[int], int] | None = None,
    ) -> None:
        stage = _identifier(stage_id, "stage_id")
        fixed_dev = _nonnegative_int(fixed_device_bytes, "fixed_device_bytes")
        per_dev = _nonnegative_int(per_item_device_bytes, "per_item_device_bytes")
        fixed_host = _nonnegative_int(fixed_host_bytes, "fixed_host_bytes")
        per_host = _nonnegative_int(per_item_host_bytes, "per_item_host_bytes")
        fixed_lat = _nonnegative_int(fixed_latency_ns, "fixed_latency_ns")
        per_lat = _nonnegative_int(per_item_latency_ns, "per_item_latency_ns")
        for label, estimator in (
            ("device_bytes_estimator", device_bytes_estimator),
            ("host_bytes_estimator", host_bytes_estimator),
            ("latency_ns_estimator", latency_ns_estimator),
        ):
            if estimator is not None and not callable(estimator):
                raise TypeError(f"{label} must be callable or None.")
        self.stage_id = stage
        self.fixed_device_bytes = fixed_dev
        self.per_item_device_bytes = per_dev
        self.fixed_host_bytes = fixed_host
        self.per_item_host_bytes = per_host
        self.fixed_latency_ns = fixed_lat
        self.per_item_latency_ns = per_lat
        self.device_bytes_estimator = device_bytes_estimator
        self.host_bytes_estimator = host_bytes_estimator
        self.latency_ns_estimator = latency_ns_estimator

    def estimate(self, block_size: int, /) -> StageResourceEstimate:
        size = _positive_int(block_size, "block_size")
        device_bytes = (
            _nonnegative_int(
                self.device_bytes_estimator(size),
                f"stage {self.stage_id!r} device_bytes_estimator result",
            )
            if self.device_bytes_estimator is not None
            else self.fixed_device_bytes + self.per_item_device_bytes * size
        )
        host_bytes = (
            _nonnegative_int(
                self.host_bytes_estimator(size),
                f"stage {self.stage_id!r} host_bytes_estimator result",
            )
            if self.host_bytes_estimator is not None
            else self.fixed_host_bytes + self.per_item_host_bytes * size
        )
        latency_ns = (
            _nonnegative_int(
                self.latency_ns_estimator(size),
                f"stage {self.stage_id!r} latency_ns_estimator result",
            )
            if self.latency_ns_estimator is not None
            else self.fixed_latency_ns + self.per_item_latency_ns * size
        )
        return StageResourceEstimate(self.stage_id, device_bytes, host_bytes, latency_ns)


@final
class BlockSizingObjective(StrictModule, NonTrainableState):
    """Pre-allocation block-sizing search space and stage cost models."""

    candidate_block_sizes: tuple[int, ...] = eqx.field(static=True)
    stages: tuple[StageResourceModel, ...]
    prefer: BlockSizingPreference = eqx.field(static=True)
    shared_overhead_device_bytes: int = eqx.field(static=True)
    shared_overhead_host_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        candidate_block_sizes: Sequence[int],
        stages: Sequence[StageResourceModel],
        /,
        *,
        prefer: BlockSizingPreference = "largest-feasible",
        shared_overhead_device_bytes: int = 0,
        shared_overhead_host_bytes: int = 0,
    ) -> None:
        if isinstance(candidate_block_sizes, (str, bytes)):
            raise TypeError("candidate_block_sizes must be a sequence of integers.")
        raw_sizes = tuple(
            _positive_int(size, "candidate block size") for size in candidate_block_sizes
        )
        if not raw_sizes:
            raise ValueError("candidate_block_sizes must be non-empty.")
        if len(set(raw_sizes)) != len(raw_sizes):
            raise ValueError("candidate_block_sizes must be unique.")
        stage_models = tuple(stages)
        if not stage_models:
            raise ValueError("stages must be non-empty.")
        if any(not isinstance(stage, StageResourceModel) for stage in stage_models):
            raise TypeError("stages must contain StageResourceModel instances.")
        if len({stage.stage_id for stage in stage_models}) != len(stage_models):
            raise ValueError("stage_id values must be unique across stages.")
        prefer_ = parse(prefer, BlockSizingPreference, "prefer")
        shared_dev = _nonnegative_int(
            shared_overhead_device_bytes, "shared_overhead_device_bytes"
        )
        shared_host = _nonnegative_int(
            shared_overhead_host_bytes, "shared_overhead_host_bytes"
        )
        self.candidate_block_sizes = tuple(sorted(raw_sizes))
        self.stages = stage_models
        self.prefer = prefer_
        self.shared_overhead_device_bytes = shared_dev
        self.shared_overhead_host_bytes = shared_host


@final
class BlockSizingPlan(StrictModule, NonTrainableState):
    """Admitted fixed-capacity block size and its per-stage resource budget proof."""

    block_size: int = eqx.field(static=True)
    total_device_bytes: int = eqx.field(static=True)
    total_host_bytes: int = eqx.field(static=True)
    total_memory_bytes: int = eqx.field(static=True)
    estimated_step_latency_ns: int = eqx.field(static=True)
    stage_estimates: tuple[StageResourceEstimate, ...]
    rejected_candidates: tuple[tuple[int, str], ...] = eqx.field(static=True)
    prefer: BlockSizingPreference = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        block_size: int,
        total_device_bytes: int,
        total_host_bytes: int,
        estimated_step_latency_ns: int,
        stage_estimates: Sequence[StageResourceEstimate],
        /,
        *,
        rejected_candidates: Sequence[tuple[int, str]] = (),
        prefer: BlockSizingPreference = "largest-feasible",
    ) -> None:
        size = _positive_int(block_size, "block_size")
        dev = _nonnegative_int(total_device_bytes, "total_device_bytes")
        host = _nonnegative_int(total_host_bytes, "total_host_bytes")
        latency = _nonnegative_int(estimated_step_latency_ns, "estimated_step_latency_ns")
        estimates = tuple(stage_estimates)
        if not estimates or any(
            not isinstance(item, StageResourceEstimate) for item in estimates
        ):
            raise TypeError(
                "stage_estimates must be a non-empty sequence of StageResourceEstimate."
            )
        prefer_ = parse(prefer, BlockSizingPreference, "prefer")
        rejected = tuple(
            (_positive_int(cand, "rejected block size"), str(reason))
            for cand, reason in rejected_candidates
        )
        self.block_size = size
        self.total_device_bytes = dev
        self.total_host_bytes = host
        self.total_memory_bytes = dev + host
        self.estimated_step_latency_ns = latency
        self.stage_estimates = estimates
        self.rejected_candidates = rejected
        self.prefer = prefer_
        self.plan_id = canonical_fingerprint(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": "block-sizing-plan",
            "block_size": self.block_size,
            "total_device_bytes": self.total_device_bytes,
            "total_host_bytes": self.total_host_bytes,
            "total_memory_bytes": self.total_memory_bytes,
            "estimated_step_latency_ns": self.estimated_step_latency_ns,
            "stage_estimates": [stage.to_payload() for stage in self.stage_estimates],
            "prefer": self.prefer,
        }

    def to_resource_evidence(
        self, /, *, memory_basis: ResourceMemoryBasis = "declared"
    ) -> ExecutionResourceEvidence:
        return ExecutionResourceEvidence(
            per_device_peak_bytes=self.total_device_bytes,
            per_device_reserve_bytes=0,
            per_host_peak_bytes=self.total_host_bytes,
            per_host_reserve_bytes=0,
            memory_basis=memory_basis,
        )


@dataclass(frozen=True, slots=True)
class _CandidateEvaluation:
    block_size: int
    device_bytes: int
    host_bytes: int
    total_memory_bytes: int
    latency_ns: int
    stage_estimates: tuple[StageResourceEstimate, ...]
    memory_violation: tuple[str, int, int] | None
    latency_violation: tuple[int, int] | None

    @property
    def feasible(self) -> bool:
        return self.memory_violation is None and self.latency_violation is None

    def rejection_summary(self) -> str:
        parts: list[str] = []
        if self.memory_violation is not None:
            budget, required, limit = self.memory_violation
            parts.append(f"{budget} requires {required} B > {limit} B")
        if self.latency_violation is not None:
            required_ns, limit_ns = self.latency_violation
            parts.append(
                f"maximum_step_latency_ns requires {required_ns} ns > {limit_ns} ns"
            )
        return "; ".join(parts)


def _format_stage_breakdown(evaluation: _CandidateEvaluation, /) -> str:
    entries = ", ".join(
        f"{stage.stage_id}(dev={stage.device_bytes}B, host={stage.host_bytes}B, "
        f"lat={stage.latency_ns}ns)"
        for stage in evaluation.stage_estimates
    )
    return f"block_size={evaluation.block_size} stages=[{entries}]"


def _evaluate_block_candidate(
    request: ResourceRequest,
    objective: BlockSizingObjective,
    block_size: int,
    arena_overhead: Callable[[int], tuple[int, int]] | None,
    /,
) -> _CandidateEvaluation:
    estimates = tuple(stage.estimate(block_size) for stage in objective.stages)
    extra_device, extra_host = (
        (0, 0) if arena_overhead is None else arena_overhead(block_size)
    )
    device_bytes = (
        extra_device
        + objective.shared_overhead_device_bytes
        + sum(stage.device_bytes for stage in estimates)
    )
    host_bytes = (
        extra_host
        + objective.shared_overhead_host_bytes
        + sum(stage.host_bytes for stage in estimates)
    )
    total_memory_bytes = device_bytes + host_bytes
    latency_ns = sum(stage.latency_ns for stage in estimates)
    memory_violation: tuple[str, int, int] | None = None
    if (
        request.maximum_device_bytes is not None
        and device_bytes > request.maximum_device_bytes
    ):
        memory_violation = (
            "maximum_device_bytes",
            device_bytes,
            request.maximum_device_bytes,
        )
    elif (
        request.maximum_host_bytes is not None and host_bytes > request.maximum_host_bytes
    ):
        memory_violation = ("maximum_host_bytes", host_bytes, request.maximum_host_bytes)
    elif total_memory_bytes > request.memory_bytes:
        memory_violation = ("memory_bytes", total_memory_bytes, request.memory_bytes)
    latency_violation: tuple[int, int] | None = None
    if (
        request.maximum_step_latency_ns is not None
        and latency_ns > request.maximum_step_latency_ns
    ):
        latency_violation = (latency_ns, request.maximum_step_latency_ns)
    return _CandidateEvaluation(
        block_size=block_size,
        device_bytes=device_bytes,
        host_bytes=host_bytes,
        total_memory_bytes=total_memory_bytes,
        latency_ns=latency_ns,
        stage_estimates=estimates,
        memory_violation=memory_violation,
        latency_violation=latency_violation,
    )


def _select_feasible_candidate(
    feasible: Sequence[_CandidateEvaluation],
    prefer: BlockSizingPreference,
    /,
) -> _CandidateEvaluation:
    match prefer:
        case "largest-feasible":
            return max(
                feasible,
                key=lambda item: (
                    item.block_size,
                    -item.latency_ns,
                    -item.total_memory_bytes,
                ),
            )
        case "lowest-latency":
            return min(
                feasible,
                key=lambda item: (
                    item.latency_ns,
                    item.total_memory_bytes,
                    -item.block_size,
                ),
            )
        case "smallest-memory":
            return min(
                feasible,
                key=lambda item: (
                    item.total_memory_bytes,
                    item.latency_ns,
                    -item.block_size,
                ),
            )
        case _:
            assert_never(prefer)


@checked
def plan_execution_block_size(
    request: ResourceRequest,
    objective: BlockSizingObjective,
    /,
) -> BlockSizingPlan:
    """Select the optimal fixed-capacity block size before allocating memory.

    Evaluates every candidate block size against ``request`` memory ceilings
    (``maximum_device_bytes``, ``maximum_host_bytes``, ``memory_bytes``) and
    step-latency ceiling (``maximum_step_latency_ns``). Raises
    :class:`MemoryBudgetError` when no candidate fits memory budgets or
    :class:`ExecutionAdmissionError` when memory-feasible candidates all exceed
    the step latency budget, reporting exact per-stage breakdowns.
    """
    return _plan_execution_block_size(request, objective)


def _plan_execution_block_size(
    request: ResourceRequest,
    objective: BlockSizingObjective,
    /,
    *,
    arena_overhead: Callable[[int], tuple[int, int]] | None = None,
) -> BlockSizingPlan:
    evaluations = tuple(
        _evaluate_block_candidate(request, objective, size, arena_overhead)
        for size in objective.candidate_block_sizes
    )
    feasible = tuple(item for item in evaluations if item.feasible)
    rejected = tuple(
        (item.block_size, item.rejection_summary())
        for item in evaluations
        if not item.feasible
    )
    if feasible:
        selected = _select_feasible_candidate(feasible, objective.prefer)
        return BlockSizingPlan(
            selected.block_size,
            selected.device_bytes,
            selected.host_bytes,
            selected.latency_ns,
            selected.stage_estimates,
            rejected_candidates=rejected,
            prefer=objective.prefer,
        )
    memory_only_ok = tuple(item for item in evaluations if item.memory_violation is None)
    if memory_only_ok:
        fastest = min(memory_only_ok, key=lambda item: (item.latency_ns, item.block_size))
        breakdown = _format_stage_breakdown(fastest)
        raise ExecutionAdmissionError(
            "No candidate block size satisfies maximum_step_latency_ns="
            f"{request.maximum_step_latency_ns} ns; fastest memory-feasible candidate "
            f"requires {fastest.latency_ns} ns ({breakdown})."
        )
    smallest = min(
        evaluations, key=lambda item: (item.total_memory_bytes, item.block_size)
    )
    if smallest.memory_violation is None:
        raise RuntimeError("Infeasible block-sizing candidate lacked memory violation.")
    budget, required, limit = smallest.memory_violation
    raise MemoryBudgetError(
        budget, required, limit, detail=_format_stage_breakdown(smallest)
    )


__all__ = (
    "BlockSizingObjective",
    "BlockSizingPlan",
    "BlockSizingPreference",
    "DeterminismScope",
    "DeviceResource",
    "DistributionMode",
    "ExecutionAdmissionError",
    "ExecutionGroupSpec",
    "ExecutionPolicy",
    "ExecutionResourceEvidence",
    "MemoryBudgetError",
    "MemoryEnvelope",
    "RecoveryPolicy",
    "ResourceInventory",
    "ResourceMemoryBasis",
    "ResourceRequest",
    "StageResourceEstimate",
    "StageResourceModel",
    "plan_execution_block_size",
)
