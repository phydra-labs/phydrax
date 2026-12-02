#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from phydrax.discretization.spectral._qualification import (
    distributed_spectral_candidate_profiles,
    distributed_spectral_support_tuples,
)
from phydrax.lifecycle._resolved_run import ResolvedRunSpec
from phydrax.qualification._evidence import (
    ForecastResourceRecord,
    ObservedResourceRecord,
    QualificationEvidence,
    SupportDependency,
)
from phydrax.qualification._reference import ReferenceArtifactManifest
from phydrax.qualification._registry import SupportTuple
from tools import (
    compressible_dns_qualification as compressible,
    distributed_execution_qualification as distributed,
    incompressible_commercial_qualification as incompressible,
    reacting_flow_qualification as reacting,
)
from tools._commercial_qualification import (
    canonical_json,
    GATE_CATEGORIES,
    GateDefinition,
    verify_candidate_artifact,
)


def _request(capability: Any, definition: Any) -> Any:
    if capability == distributed.CAPABILITY:
        support = next(
            value
            for value in distributed_spectral_support_tuples()
            if dict(value.attributes)["route"] == definition.route
        )
        profile_id = distributed_spectral_candidate_profiles()[0].profile_id
    else:
        support = SupportTuple(
            capability,
            {"route": definition.route, "method": f"{definition.route}-test-method"},
        )
        profile_id = f"{capability}.qualified-provider"
    dependency = SupportDependency(profile_id, support.support_tuple_id)
    scientific = (dependency,) if definition.dependency_scope == "scientific" else ()
    deployment = (dependency,) if definition.dependency_scope == "deployment" else ()
    run_spec = ResolvedRunSpec(
        scientific,
        deployment,
        release_index_id="release-index-test",
        profile_ids=(dependency.profile_id,),
        trust_policy_id="trust-policy-test",
        valid_at=20,
        valid_from=10,
        valid_until=30,
        prepared_configuration_id=f"prepared-{definition.route}",
        precision_policy_id="precision-f64",
        resource_policy_id="resource-test",
        checkpoint_policy_id="checkpoint-test",
        output_policy_id="output-test",
        repository_id="repository-test",
        scheduler_id="scheduler-test",
        auth_policy_id="auth-test",
    )
    return {
        "support_tuple": support,
        "support_dependency": dependency,
        "resolved_run_spec": run_spec,
        "evidence_context": {
            "build_id": "build-test",
            "environment_id": "environment-test",
            "backend": "cpu-test",
            "topology": "single-process-test",
            "precision": "float64",
            "reduction": "deterministic-tree",
            "replay_id": "replay-test",
            "reviewer_id": "reviewer-test",
            "issued_at": 12,
            "expires_at": 28,
        },
        "observations": {gate.name: True for gate in definition.gates},
    }


def _serialized_request(request: Any) -> Any:
    result = dict(request)
    result["support_tuple"] = request["support_tuple"].to_record()
    result["support_dependency"] = request["support_dependency"].to_record()
    result["resolved_run_spec"] = request["resolved_run_spec"].to_record()
    return result


def _gate(artifact: Any, category: Any, name: Any) -> Any:
    return next(value for value in artifact["gates"][category] if value["name"] == name)


def test_flow_qualification_catalog_preserves_route_and_gate_inventory() -> None:
    assert set(incompressible.ROUTES) == {
        "weighted-pressure",
        "open-pressure",
        "mapped-pressure",
        "ale-pressure",
        "immersed-pressure",
        "mac-controller",
        "ou-fluid",
    }
    assert set(distributed.ROUTES) == {
        "slab-roundtrip",
        "pencil-roundtrip",
        "padded-dealias",
        "channel-horizontal",
        "global-reductions",
        "scale-resource",
        "multi-host",
    }
    channel_gates = {gate.name for gate in distributed.ROUTES["channel-horizontal"].gates}
    assert {
        "channel-execution",
        "channel-horizontal-layout",
        "channel-horizontal-partition",
        "channel-atomic-zero-mode",
        "precision-policy",
        "payload-admission",
        "process-qualified-topology",
        "declared-resource",
        "compiler-memory",
        "no-host-gather",
        "physical-multi-device",
    } == channel_gates
    assert {
        "forward-reference",
        "inverse-reference",
        "directional-jvp",
        "hilbert-adjoint",
        "stage-identity",
    }.isdisjoint(channel_gates)
    assert any(
        symbol.endswith("DistributedSpectralExecutionPlan.execute_channel")
        for symbol in distributed.ROUTES["channel-horizontal"].private_api_symbols
    )
    full_complex_gates = {
        "forward-reference",
        "inverse-reference",
        "directional-jvp",
        "hilbert-adjoint",
        "stage-identity",
    }
    assert full_complex_gates <= {
        gate.name for gate in distributed.ROUTES["slab-roundtrip"].gates
    }
    assert full_complex_gates <= {
        gate.name for gate in distributed.ROUTES["pencil-roundtrip"].gates
    }
    assert set(compressible.ROUTES) == {
        "smooth-dgsem",
        "smooth-fv",
        "forcing",
        "budgets",
        "favre-statistics",
        "boundaries",
        "sponge",
        "imex",
        "all-speed",
        "boundary-layer",
        "slow-growth",
        "shock",
        "material",
    }
    assert set(reacting.ROUTES) == {
        "thermodynamics",
        "transport",
        "mechanism",
        "state",
        "strang",
        "imex",
        "cantera-boundary",
        "low-mach",
        "statistics",
        "equilibrium",
        "equilibrium-jumps",
        "cema",
        "low-mach-spatial",
        "reacting-production",
        "learned-chemistry",
    }


def test_flow_qualification_candidate_binds_evidence_and_status() -> None:
    definition = incompressible.ROUTES["mac-controller"]
    request = _request(incompressible.CAPABILITY, definition)
    artifact = incompressible.produce_candidate("mac-controller", request)

    verify_candidate_artifact(artifact)
    # ty: ignore[invalid-argument-type]
    assert tuple(artifact["gates"]) == GATE_CATEGORIES
    # ty: ignore[invalid-argument-type]
    assert tuple(artifact["qualification_evidence"]) == GATE_CATEGORIES
    # ty: ignore[unresolved-attribute]
    assert {criterion["kind"] for criterion in artifact["criteria"].values()} == {
        "commercial-route-criterion"
    }
    # ty: ignore[invalid-argument-type]
    dependency = SupportDependency.from_record(artifact["support_dependency"])
    # ty: ignore[invalid-argument-type]
    run_spec = ResolvedRunSpec.from_record(artifact["resolved_run_spec"])
    for category in GATE_CATEGORIES:
        evidence = QualificationEvidence.from_record(
            # ty: ignore[not-subscriptable]
            artifact["qualification_evidence"][category]
        )
        assert dependency.dependency_id in evidence.subject_ids
        assert run_spec.spec_id in evidence.subject_ids
        assert evidence.evidence_kind == category

    other_support = SupportTuple(
        incompressible.CAPABILITY,
        {"route": "mac-controller", "method": "different-method"},
    )
    bad_request = dict(request)
    bad_request["support_dependency"] = SupportDependency(
        request["support_dependency"].profile_id,
        other_support.support_tuple_id,
    )
    with pytest.raises(ValueError, match="exact SupportTuple"):
        incompressible.produce_candidate("mac-controller", bad_request)


def test_flow_qualification_candidate_reports_failed_open_pressure_residual() -> None:
    definition = incompressible.ROUTES["open-pressure"]
    failed_request = _request(incompressible.CAPABILITY, definition)
    failed_request["observations"]["open-pressure-residual"] = False
    failed = incompressible.produce_candidate("open-pressure", failed_request)

    inconclusive_request = _request(incompressible.CAPABILITY, definition)
    del inconclusive_request["observations"]["open-pressure-residual"]
    inconclusive = incompressible.produce_candidate("open-pressure", inconclusive_request)

    assert failed["status"] == "failed"
    assert _gate(failed, "scientific", "open-pressure-residual")["outcome"] == "failed"
    assert inconclusive["status"] == "inconclusive"
    assert (
        _gate(inconclusive, "scientific", "open-pressure-residual")["outcome"]
        == "inconclusive"
    )
    assert not inconclusive["failed_reasons"]


def test_serialization_and_metric_identity_are_deterministic_and_content_derived(
    tmp_path: Any,
) -> None:
    definition = incompressible.ROUTES["weighted-pressure"]
    request = _request(incompressible.CAPABILITY, definition)
    request["observations"]["weighted-residual"] = {
        "value": 1.0e-12,
        "comparison": "less-than-or-equal",
        "target": 1.0e-9,
        "quantity": "weighted-pressure-residual",
    }

    left = incompressible.produce_candidate("weighted-pressure", request)
    same = incompressible.produce_candidate("weighted-pressure", request)
    changed_request = dict(request)
    changed_request["observations"] = dict(request["observations"])
    changed_request["observations"]["weighted-residual"] = {
        "value": 2.0e-12,
        "comparison": "less-than-or-equal",
        "target": 1.0e-9,
        "quantity": "weighted-pressure-residual",
    }
    changed = incompressible.produce_candidate("weighted-pressure", changed_request)

    assert left == same
    assert canonical_json(left) == canonical_json(same)
    assert left["artifact_id"] == same["artifact_id"]
    assert left["artifact_id"] != changed["artifact_id"]
    assert (
        # ty: ignore[not-subscriptable]
        left["metrics"]["weighted-residual"]["metric_id"]
        # ty: ignore[not-subscriptable]
        != changed["metrics"]["weighted-residual"]["metric_id"]
    )

    input_path = tmp_path / "request.json"
    output_path = tmp_path / "candidate.json"
    input_path.write_text(json.dumps(_serialized_request(request)))
    incompressible.main(
        [
            "weighted-pressure",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )
    assert json.loads(output_path.read_text()) == left
    verify_candidate_artifact(json.loads(output_path.read_text()))
    assert output_path.read_text().endswith("\n")


def test_flow_qualification_rejects_inadmissible_timing_measurements() -> None:
    with pytest.raises(ValueError, match="Timing measurements"):
        GateDefinition(
            "wall-clock-seconds",
            "scientific",
            "Wall-clock timing is not scientific validation.",
        )

    definition = incompressible.ROUTES["weighted-pressure"]
    request = _request(incompressible.CAPABILITY, definition)
    request["observations"]["weighted-residual"] = {
        "value": 0.001,
        "comparison": "less-than-or-equal",
        "target": 1.0,
        "quantity": "elapsed-seconds",
    }
    with pytest.raises(ValueError, match="Timing measurements"):
        incompressible.produce_candidate("weighted-pressure", request)


def test_compressible_flow_evidence_cannot_inherit_dns_claim() -> None:
    definition = compressible.ROUTES["smooth-dgsem"]
    request = _request(compressible.CAPABILITY, definition)
    artifact = compressible.produce_candidate("smooth-dgsem", request)

    verify_candidate_artifact(artifact)
    # ty: ignore[not-subscriptable]
    application = artifact["extra"]["application_route_evidence"]
    assert artifact["dns_claimed"] is False
    assert artifact["inherits_dns"] is False
    # ty: ignore[not-subscriptable]
    assert artifact["extra"]["dns_support_inherited"] is False
    assert application["dns_claimed"] is False
    assert application["signed"] is False
    assert application["released"] is False

    claimed = dict(request)
    claimed["dns_claimed"] = True
    with pytest.raises(ValueError, match="cannot claim or inherit DNS"):
        compressible.produce_candidate("smooth-dgsem", claimed)
    for commercial, uncertainty, error, reason in (
        (False, {"state": 0.01}, PermissionError, "commercial-use-not-permitted"),
        (True, None, ValueError, "unquantified uncertainty"),
    ):
        payload = b"governed-reference"
        manifest = ReferenceArtifactManifest(
            "restricted-reference.bin",
            checksum_algorithm="sha256",
            checksum=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
            license_id="restricted-test-license",
            commercial_use_permitted=commercial,
            redistribution_permitted=False,
            training_use_permitted=False,
            export_permitted=False,
            export_classification="restricted",
            nondimensionalization={"length": 1.0},
            uncertainty=uncertainty,
            lineage_ids=("reference-lineage-test",),
        )
        definition = compressible.ROUTES["material"]
        request = _request(compressible.CAPABILITY, definition)

        with pytest.raises(error, match=reason):
            compressible.produce_candidate(
                "material",
                request,
                reference_manifest=manifest,
                reference_payload=payload,
            )


def test_distributed_flow_qualification_refuses_missing_or_unqualified_devices() -> None:
    slab_definition = distributed.ROUTES["slab-roundtrip"]
    absent_request = _request(distributed.CAPABILITY, slab_definition)
    absent = distributed.produce_candidate("slab-roundtrip", absent_request)
    assert absent["status"] == "inconclusive"
    assert (
        _gate(absent, "operational", "physical-multi-device")["outcome"] == "inconclusive"
    )

    simulated_request = _request(distributed.CAPABILITY, slab_definition)
    simulated_request["availability"] = {
        "observed": True,
        "provider_available": True,
        "device_count": 8,
        "simulated": True,
    }
    simulated = distributed.produce_candidate("slab-roundtrip", simulated_request)
    assert simulated["status"] == "inconclusive"
    assert (
        "simulation-is-not-qualification"
        in _gate(simulated, "operational", "physical-multi-device")["reason"]
    )

    forced_request = _request(distributed.CAPABILITY, slab_definition)
    forced_request["availability"] = {
        "observed": True,
        "provider_available": True,
        "device_count": 4,
        "forced": True,
        "physical": False,
        "process_count": 1,
        "process_qualified": True,
        "simulated": False,
    }
    forced = distributed.produce_candidate("slab-roundtrip", forced_request)
    assert forced["status"] == "inconclusive"
    assert (
        "forced-device-is-not-qualification"
        in _gate(forced, "operational", "physical-multi-device")["reason"]
    )

    inherited_request = _request(distributed.CAPABILITY, slab_definition)
    support = inherited_request["support_tuple"]
    inherited_request["support_dependency"] = SupportDependency(
        "pic.distributed.profile",
        support.support_tuple_id,
    )
    with pytest.raises(ValueError, match="cannot inherit"):
        distributed.produce_candidate("slab-roundtrip", inherited_request)

    multi_host_definition = distributed.ROUTES["multi-host"]
    same_host_request = _request(distributed.CAPABILITY, multi_host_definition)
    same_host_request["availability"] = {
        "observed": True,
        "provider_available": True,
        "device_count": 4,
        "host_count": 1,
        "physical": True,
        "process_count": 2,
        "process_qualified": True,
        "same_host": True,
        "simulated": False,
    }
    same_host = distributed.produce_candidate("multi-host", same_host_request)
    assert same_host["status"] == "inconclusive"
    assert (
        "same-host-is-not-qualification"
        in _gate(same_host, "operational", "physical-multi-host")["reason"]
    )


def test_reacting_flow_qualification_marks_unavailable_provider_inconclusive() -> None:
    cantera_definition = reacting.ROUTES["cantera-boundary"]
    cantera_request = _request(reacting.CAPABILITY, cantera_definition)
    cantera = reacting.produce_candidate("cantera-boundary", cantera_request)
    assert cantera["status"] == "inconclusive"
    assert _gate(cantera, "operational", "cantera-provider")["outcome"] == "inconclusive"


def test_reacting_flow_qualification_binds_observed_resource_evidence() -> None:
    definition = distributed.ROUTES["scale-resource"]
    request = _request(distributed.CAPABILITY, definition)
    context = request["evidence_context"]
    if not isinstance(context, dict):
        raise TypeError("Qualification evidence context must be a dictionary.")
    build_id = context["build_id"]
    environment_id = context["environment_id"]
    backend = context["backend"]
    topology = context["topology"]
    if not all(
        isinstance(value, str) for value in (build_id, environment_id, backend, topology)
    ):
        raise TypeError("Qualification evidence context identities must be strings.")
    observed = ObservedResourceRecord(
        "distributed-scale-test",
        build_id,
        environment_id,
        backend=backend,
        topology=topology,
        measurements={"device_bytes": 1024.0, "global_cells": 4096.0},
        observed_at=12,
        raw_artifact_ids=("raw-resource-test",),
    )
    forecast = ForecastResourceRecord(
        "distributed-scale-test",
        build_id,
        environment_id,
        backend=backend,
        topology=topology,
        estimates={"device_bytes": 2048.0},
        uncertainty_bounds={"device_bytes": (1536.0, 2560.0)},
        forecast_model_id="forecast-model-test",
        source_record_ids=(observed.record_id,),
        issued_at=12,
        expires_at=28,
    )
    request["observed_resource_records"] = (observed,)
    request["forecast_resource_records"] = (forecast,)
    request["availability"] = {
        "observed": True,
        "provider_available": True,
        "device_count": 2,
        "physical": True,
        "process_count": 1,
        "process_qualified": True,
        "simulated": False,
    }

    artifact = distributed.produce_candidate("scale-resource", request)
    performance = QualificationEvidence.from_record(
        # ty: ignore[not-subscriptable]
        artifact["qualification_evidence"]["performance"]
    )
    assert artifact["status"] == "passed"
    assert performance.observed_resource_record_ids == (observed.record_id,)
    assert performance.forecast_resource_record_ids == (forecast.record_id,)
    extra = artifact["extra"]
    if not isinstance(extra, dict):
        raise TypeError("Qualification extra evidence must be a dictionary.")
    assert extra["les_evidence_inherited"] is False
    assert extra["pic_evidence_inherited"] is False


def test_reacting_flow_qualification_candidate_binds_gate_artifact_identity() -> None:
    definition = reacting.ROUTES["statistics"]
    request = _request(reacting.CAPABILITY, definition)
    artifact = reacting.produce_candidate("statistics", request)
    candidate = reacting.assemble_profile((artifact,))

    assert candidate["qualification_artifact_ids"] == [artifact["artifact_id"]]
    assert candidate["signed"] is False
    assert candidate["release_ready"] is False
    assert "signature" not in candidate
    # ty: ignore[not-subscriptable]
    assert candidate["profile"]["released"] is False
    # ty: ignore[not-subscriptable]
    assert candidate["profile"]["release_evidence"] == []
    assert candidate["candidate_id"]
    assert "schema" not in artifact
    assert "schema_version" not in artifact
    assert "version" not in artifact
