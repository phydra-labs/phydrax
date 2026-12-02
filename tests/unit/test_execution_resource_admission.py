#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import jax
import pytest

from phydrax._execution_device import device_vendor
from phydrax._execution_plan import (
    ExecutionAdmissionError,
    ExecutionCandidate,
    ExecutionRequirements,
    resolve_execution_plan,
)
from phydrax._execution_resources import (
    DeviceResource,
    DistributionMode,
    ExecutionGroupSpec,
    ExecutionPolicy,
    ExecutionResourceEvidence,
    ResourceInventory,
    ResourceRequest,
)


def _candidate(
    inventory: ResourceInventory,
    *,
    evidence: ExecutionResourceEvidence | None = None,
    name: str = "candidate",
) -> ExecutionCandidate:
    device = inventory.devices[0]
    requirements = ExecutionRequirements("resource-admission")
    return ExecutionCandidate(
        name,
        requirements.requirements_id,
        ExecutionGroupSpec("root", (device.process_index,), (device.key,)),
        resource_evidence=evidence,
    )


def _resolve(
    inventory: ResourceInventory,
    candidate: ExecutionCandidate,
    request: ResourceRequest,
) -> Any:
    return resolve_execution_plan(
        ExecutionPolicy(DistributionMode.SINGLE, resources=request),
        inventory,
        (candidate,),
        precision_policy_id="float64",
        solver_policy_id="bounded",
    )


def test_amd_selection_preserves_generic_gpu_inventory_identity() -> None:
    inventory = ResourceInventory(
        1,
        0,
        (DeviceResource(0, 0, 0, "gpu", "AMD Instinct MI300X", vendor="amd"),),
    )
    original = inventory.to_payload()
    identity = inventory.inventory_id
    request = ResourceRequest(1, 4_096, accelerator_count=1, accelerator_vendor="amd")
    plan = _resolve(inventory, _candidate(inventory), request)
    assert plan.group is not None
    assert plan.group.device_keys == ((0, 0),)
    assert inventory.to_payload() == original
    assert inventory.inventory_id == identity
    assert inventory.devices[0].platform == "gpu"
    assert ResourceRequest.from_payload(request.to_payload()).accelerator_vendor == "amd"
    with pytest.raises(ExecutionAdmissionError):
        _resolve(
            inventory,
            _candidate(inventory),
            ResourceRequest(1, 4_096, accelerator_count=1, accelerator_vendor="nvidia"),
        )
    with pytest.raises(ExecutionAdmissionError):
        _resolve(
            inventory,
            _candidate(inventory),
            ResourceRequest(1, 4_096, accelerator_count=1, accelerator_platform="rocm"),
        )


@pytest.mark.parametrize("certified", [False, True], ids=["declared", "certified"])
def test_provider_memory_estimates_do_not_certify_allocation_bounds(
    certified: bool,
) -> None:
    inventory = ResourceInventory(1, 0, (DeviceResource(0, 0, 0, "cpu", "cpu"),))
    evidence = ExecutionResourceEvidence(
        per_device_peak_bytes=256,
        per_device_reserve_bytes=0,
        per_host_peak_bytes=512,
        per_host_reserve_bytes=0,
        memory_basis="provider_estimate",
    )
    request = ResourceRequest(
        1,
        4096,
        maximum_device_bytes=1024,
        maximum_host_bytes=1024,
        memory_envelope="certified" if certified else "declared",
    )
    candidate = _candidate(inventory, evidence=evidence)
    if certified:
        with pytest.raises(
            ExecutionAdmissionError, match="provider estimate as an upper bound"
        ):
            _resolve(inventory, candidate, request)
    else:
        plan = _resolve(inventory, candidate, request)
        assert plan.resource_evidence == evidence
        restored = type(plan).from_payload(plan.to_payload())
        assert restored.resource_evidence == evidence
        assert restored.plan_fingerprint == plan.plan_fingerprint


def test_resource_admission_resolves_single_eligible_device() -> None:
    inventory = ResourceInventory(
        1,
        0,
        (
            DeviceResource(
                0,
                0,
                0,
                "gpu",
                "accelerator",
                memory_bytes=16_384,
                vendor="nvidia",
            ),
        ),
    )
    request = ResourceRequest(
        1,
        32_768,
        accelerator_count=1,
        accelerator_platform="gpu",
        accelerator_vendor="nvidia",
        minimum_accelerator_memory_bytes=8_192,
    )

    plan = _resolve(inventory, _candidate(inventory), request)

    assert plan.group is not None
    assert plan.group.device_count == 1


def test_resource_admission_rejects_missing_per_device_memory() -> None:
    inventory = ResourceInventory(1, 0, (DeviceResource(0, 0, 0, "cpu", "cpu"),))
    request = ResourceRequest(1, 4_096, maximum_device_bytes=2_048)

    with pytest.raises(
        ExecutionAdmissionError, match="lacks required per-device memory evidence"
    ):
        _resolve(inventory, _candidate(inventory), request)


def test_resource_admission_preserves_device_budget_evidence() -> None:
    inventory = ResourceInventory(1, 0, (DeviceResource(0, 0, 0, "cpu", "cpu"),))
    evidence = ExecutionResourceEvidence(
        per_device_peak_bytes=1_000,
        per_device_reserve_bytes=100,
        per_host_peak_bytes=1_200,
        per_host_reserve_bytes=200,
        compilation_cache_bytes=300,
        halo_collective_bytes=400,
        checkpoint_staging_bytes=500,
        output_backlog_bytes=600,
        dtypes=("float64",),
        backends=("jax",),
        collectives=("all-reduce",),
    )
    request = ResourceRequest(
        1,
        8_192,
        maximum_device_bytes=1_100,
        maximum_host_bytes=1_400,
        maximum_compilation_cache_bytes=300,
        maximum_halo_collective_bytes=400,
        maximum_checkpoint_staging_bytes=500,
        maximum_output_backlog_bytes=600,
        required_dtypes=("float64",),
        required_backends=("jax",),
        required_collectives=("all-reduce",),
    )

    plan = _resolve(inventory, _candidate(inventory, evidence=evidence), request)

    assert plan.resource_evidence == evidence


def test_execution_plan_fingerprint_and_payload_bind_resource_evidence() -> None:
    inventory = ResourceInventory(1, 0, (DeviceResource(0, 0, 0, "cpu", "cpu"),))
    first_evidence = ExecutionResourceEvidence(output_backlog_bytes=64)
    second_evidence = ExecutionResourceEvidence(output_backlog_bytes=65)
    first = _candidate(inventory, evidence=first_evidence)
    second = _candidate(inventory, evidence=second_evidence)
    request = ResourceRequest(1, 4_096, maximum_output_backlog_bytes=128)

    first_plan = _resolve(inventory, first, request)
    second_plan = _resolve(inventory, second, request)
    restored = type(first_plan).from_payload(first_plan.to_payload())
    restored_request = ResourceRequest.from_payload(request.to_payload())
    different_request = ResourceRequest(1, 4_096, maximum_output_backlog_bytes=127)

    assert first.candidate_id != second.candidate_id
    assert first_plan.execution_plan_id == first.candidate_id
    assert first_plan.plan_fingerprint != second_plan.plan_fingerprint
    assert restored.plan_fingerprint == first_plan.plan_fingerprint
    assert restored.resource_evidence == first_evidence
    assert restored_request.resource_id == request.resource_id
    assert different_request.resource_id != request.resource_id


def test_resource_admission_does_not_invent_evidence_for_unrestricted_request() -> None:
    inventory = ResourceInventory(1, 0, (DeviceResource(0, 0, 0, "cpu", "cpu"),))

    plan = _resolve(
        inventory,
        _candidate(inventory),
        ResourceRequest(cpu_cores=1, memory_bytes=1_024),
    )

    assert plan.resource_evidence is None


def test_distributed_resource_admission_rejects_insufficient_distinct_hosts() -> None:
    hosts = tuple((process, "node-a") for process in range(4))
    inventory = ResourceInventory(
        4,
        0,
        tuple(DeviceResource(process, process, 0, "cpu", "cpu") for process in range(4)),
        process_host_ids=hosts,
    )

    with pytest.raises(ExecutionAdmissionError, match="fewer distinct hosts"):
        _resolve_distributed_hosts(
            inventory,
            _distributed_host_candidate(inventory, hosts),
        )


def _distributed_host_candidate(
    inventory: ResourceInventory,
    process_host_ids: Any = (),
) -> ExecutionCandidate:
    requirements = ExecutionRequirements("distributed-host-admission")
    return ExecutionCandidate(
        "distributed-hosts",
        requirements.requirements_id,
        ExecutionGroupSpec(
            "distributed-root",
            tuple(range(inventory.process_count)),
            tuple(device.key for device in inventory.devices),
            process_host_ids=process_host_ids,
        ),
    )


def _resolve_distributed_hosts(
    inventory: ResourceInventory,
    candidate: ExecutionCandidate,
) -> Any:
    return resolve_execution_plan(
        ExecutionPolicy(
            DistributionMode.DISTRIBUTED,
            resources=ResourceRequest(
                4,
                8_192,
                host_count=2,
                process_count=4,
            ),
        ),
        inventory,
        (candidate,),
        precision_policy_id="float64",
        solver_policy_id="bounded",
    )


def test_distributed_execution_payload_preserves_host_mapping() -> None:
    hosts = (
        (0, "node-a"),
        (1, "node-a"),
        (2, "node-b"),
        (3, "node-b"),
    )
    inventory = ResourceInventory(
        4,
        0,
        tuple(DeviceResource(process, process, 0, "cpu", "cpu") for process in range(4)),
        process_host_ids=hosts,
    )

    plan = _resolve_distributed_hosts(
        inventory,
        _distributed_host_candidate(inventory, hosts),
    )
    restored = type(plan).from_payload(plan.to_payload())

    assert plan.group is not None
    assert plan.group.process_host_ids == hosts
    assert restored.group == plan.group


def test_distributed_resource_admission_rejects_missing_host_mapping() -> None:
    inventory = ResourceInventory(
        4,
        0,
        tuple(DeviceResource(process, process, 0, "cpu", "cpu") for process in range(4)),
    )

    with pytest.raises(ExecutionAdmissionError, match="host mapping evidence"):
        _resolve_distributed_hosts(
            inventory,
            _distributed_host_candidate(inventory),
        )


@pytest.mark.parametrize(
    ("platform", "client", "runtime", "vendor"),
    [
        ("gpu", "gpu", "cuda 13040", "nvidia"),
        ("gpu", "cuda", "", "nvidia"),
        ("gpu", "gpu", "rocm 60300", "amd"),
        ("oneapi", "oneapi", "SYCL", "intel"),
        ("gpu", "oneapi", "", "intel"),
        ("gpu", "gpu", "SYCL 0.11.2", "intel"),
        ("gpu", "gpu", "oneapi 0.11.2", "intel"),
        ("xpu", "xpu", "", None),
        ("cpu", "cpu", "SYCL", None),
        ("gpu", "gpu", "", None),
        ("tpu", "tpu", "", "google"),
        ("cpu", "cpu", "", None),
        ("mps", "mps", "phydrax-metal 0.2.2 source", "apple"),
        ("mps", "mps", "foreign-plugin", None),
    ],
    ids=(
        "cuda-runtime",
        "cuda-client",
        "rocm-runtime",
        "oneapi-platform",
        "oneapi-client",
        "sycl-runtime",
        "oneapi-runtime",
        "unsupported-xpu",
        "cpu-not-intel-gpu",
        "unknown-gpu",
        "tpu",
        "cpu",
        "apple-runtime",
        "unknown-mps",
    ),
)
def test_accelerator_vendor_comes_from_the_loaded_runtime(
    platform: str, client: str, runtime: str, vendor: str | None
) -> None:
    # A generic JAX "gpu" device is only attributed to a vendor by its runtime.
    device = SimpleNamespace(
        platform=platform,
        device_kind="accelerator",
        client=SimpleNamespace(platform=client, platform_version=runtime),
    )
    assert device_vendor(cast(jax.Device, device)) == vendor
