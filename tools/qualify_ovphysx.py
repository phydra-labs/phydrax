#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Qualify Phydrax physics against the optional ``ovphysx`` DLPack oracle.

Qualification tiers are strictly separated by law equivalence:

* ``smooth-kinematics-parity``: aligned step-by-step trajectory comparison with
  exact first-divergence detection only for declared smooth law-equivalent
  objects (such as analytical free-fall under matched gravity and timestep).
* ``different-law-invariants-only``: refuses trajectory parity claims when
  solver or contact laws differ (``law_equivalent=False``), verifying only
  physical invariants and zero-copy DLPack transfer evidence.
* ``invalid_requests``: explicitly verifies refusal of mismatched-law
  trajectory parity, automatic differentiation (``jvp``/``vjp``), and
  ``float64`` coordinate requests.

A missing ``ovphysx`` provider never silently passes: it returns
``status="provider-unavailable"`` and exits with code 2 after writing any
requested report atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never, get_args, Literal

import jax
import numpy as np

from benchmarks._io import write_json_atomic
from benchmarks._runtime import capture_benchmark_identity, capture_environment
from phydrax import config as pxconfig
from phydrax._fingerprint import canonical_fingerprint
from phydrax._jax_config import x64_enabled
from phydrax.applications.robotics._backend import (
    RoboticsOperation,
    RoboticsOperationRequirement,
)
from phydrax.applications.robotics._ovphysx import (
    compare_aligned_trajectories,
    ovphysx_availability,
    OVPHYSX_ORACLE_PROFILE,
    OVPhysXDeviceKind,
    OVPhysXDLPackTransferPolicy,
    OVPhysXOracleAdapter,
    OVPhysXStepEvidence,
)
from phydrax.qualification import QualificationRuntimeIdentity
from phydrax.typing import parse


type OVPhysXQualificationTier = Literal[
    "smooth-kinematics-parity",
    "different-law-invariants-only",
]
type OVPhysXQualificationTierSelection = Literal[
    "all",
    "smooth-kinematics-parity",
    "different-law-invariants-only",
]
type OVPhysXInvalidClaimKind = Literal[
    "trajectory-parity",
    "automatic-differentiation",
    "float64-coordinates",
]
type AdapterFactory = Callable[
    [Path, Mapping[str, Any], OVPhysXDLPackTransferPolicy],
    OVPhysXOracleAdapter,
]

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = _ROOT / "tests" / "fixtures" / "usd_physics" / "manifest.json"


def _source_sha256(path: Path, /) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(name: str, passed: bool, /, **values: object) -> dict[str, object]:
    return {"quantity": name, "passed": bool(passed), **values}


def _selected_tiers(
    tier: OVPhysXQualificationTierSelection, /
) -> tuple[OVPhysXQualificationTier, ...]:
    match tier:
        case "all":
            return get_args(OVPhysXQualificationTier.__value__)
        case "smooth-kinematics-parity":
            return ("smooth-kinematics-parity",)
        case "different-law-invariants-only":
            return ("different-law-invariants-only",)
        case _:
            assert_never(tier)


def _runtime_evidence() -> dict[str, object]:
    """Bind observed source, environment, topology, and precision identity."""
    environment = capture_environment()
    identity = capture_benchmark_identity(
        _ROOT,
        Path(__file__),
        ("fixtures", "invalid_requests", "runtime_identity"),
    )
    settings = pxconfig.snapshot()
    topology = canonical_fingerprint(
        {
            "kind": "ovphysx-qualification-execution-topology",
            "process_count": jax.process_count(),
            "local_device_count": jax.local_device_count(),
            "devices": [device.to_dict() for device in environment.devices],
        }
    )
    precision = canonical_fingerprint(
        {
            "kind": "ovphysx-qualification-execution-precision",
            "x64_enabled": environment.x64_enabled,
            "default_float_dtype": environment.default_float_dtype,
            "matmul_precision": settings.matmul_precision,
            "dtype_promotion": settings.dtype_promotion,
            "rank_promotion": settings.rank_promotion,
        }
    )
    runtime = QualificationRuntimeIdentity(
        identity.fingerprint,
        environment.fingerprint,
        environment.backend,
        topology,
        precision,
    )
    return {
        "identity": identity.to_dict(),
        "environment": environment.to_dict(),
        "runtime_identity": dict(runtime.to_record()),
        "runtime_identity_verified": True,
        "dependency_lock_attestation": "not-claimed",
    }


def _verify_fixture_hash(
    spec: Mapping[str, Any], fixture_root: Path, /
) -> tuple[Path, str | None, bool]:
    path = fixture_root / str(spec["file"])
    if not path.is_file():
        return path, None, False
    observed = _source_sha256(path)
    return path, observed, observed == str(spec["source_sha256"])


def _native_freefall_trajectory(
    spec: Mapping[str, Any],
    object_names: Sequence[str],
    steps: int,
    /,
) -> dict[str, np.ndarray]:
    """Analytical free-fall reference kinematics matching USD initial conditions."""
    dt = float(spec["dt_s"])
    gravity = np.asarray(spec["gravity_m_per_s2"], dtype=np.float64)
    times = (np.arange(1, steps + 1, dtype=np.float64) * dt)[:, None, None]
    positions_init = np.stack(
        [
            np.asarray(spec["initial_positions_m"][name], dtype=np.float64)
            for name in object_names
        ],
        axis=0,
    )[None, :, :]
    velocities_init = np.stack(
        [
            np.asarray(spec["initial_velocities_m_per_s"][name], dtype=np.float64)
            for name in object_names
        ],
        axis=0,
    )[None, :, :]
    g_view = gravity[None, None, :]
    positions = positions_init + velocities_init * times + 0.5 * g_view * (times**2)
    velocities = velocities_init + g_view * times
    return {
        "position": positions.astype(np.float32),
        "linearVelocity": velocities.astype(np.float32),
    }


def _transfer_summary(evidences: Sequence[OVPhysXStepEvidence], /) -> dict[str, object]:
    h2d = sum(
        int(np.asarray(item.transfer_evidence.host_to_device_bytes)) for item in evidences
    )
    d2h = sum(
        int(np.asarray(item.transfer_evidence.device_to_host_bytes)) for item in evidences
    )
    syncs = sum(
        int(np.asarray(item.transfer_evidence.synchronization_count))
        for item in evidences
    )
    all_ok = all(bool(np.asarray(item.successful)) for item in evidences)
    return {
        "step_count": len(evidences),
        "all_steps_successful": all_ok,
        "transport": "dlpack",
        "host_to_device_bytes": h2d,
        "device_to_host_bytes": d2h,
        "synchronization_count": syncs,
        "zero_copy": h2d == 0 and d2h == 0,
    }


def _smooth_kinematics_parity_tier(
    spec: Mapping[str, Any],
    oracle_rollout: Mapping[str, Any],
    evidences: Sequence[OVPhysXStepEvidence],
    tolerances: Mapping[str, float],
    steps: int,
    /,
) -> dict[str, object]:
    law = spec["law"]
    if not bool(law["smooth_kinematics_law_equivalent"]):
        return {
            "status": "refused",
            "reason": "fixture declares smooth_kinematics_law_equivalent=False",
            "comparisons": {},
        }
    all_objects = tuple(str(name) for name in spec["object_names"])
    smooth_objects = tuple(str(name) for name in spec["smooth_parity_objects"])
    indices = [all_objects.index(name) for name in smooth_objects]
    native_traj = _native_freefall_trajectory(spec, smooth_objects, steps)
    oracle_pos = np.asarray(oracle_rollout["position"], dtype=np.float32)[:, indices, :]
    oracle_vel = np.asarray(oracle_rollout["linearVelocity"], dtype=np.float32)[
        :, indices, :
    ]
    pos_cmp = compare_aligned_trajectories(
        {"position": native_traj["position"]},
        {"position": oracle_pos},
        law_equivalent=True,
        abs_tol=float(tolerances["position_m"]),
        rel_tol=float(tolerances["relative"]),
        object_names=smooth_objects,
    )
    vel_cmp = compare_aligned_trajectories(
        {"linearVelocity": native_traj["linearVelocity"]},
        {"linearVelocity": oracle_vel},
        law_equivalent=True,
        abs_tol=float(tolerances["linear_velocity_m_per_s"]),
        rel_tol=float(tolerances["relative"]),
        object_names=smooth_objects,
    )
    transfers = _transfer_summary(evidences)
    passed = (
        pos_cmp.matched
        and vel_cmp.matched
        and bool(transfers["all_steps_successful"])
        and bool(transfers["zero_copy"])
    )
    return {
        "status": "passed" if passed else "failed",
        "law_equivalent": True,
        "object_names": list(smooth_objects),
        "comparisons": {
            "position": pos_cmp.to_record(),
            "linearVelocity": vel_cmp.to_record(),
        },
        "transfer_evidence": transfers,
    }


def _pendulum_invariants(
    spec: Mapping[str, Any],
    positions: np.ndarray,
    velocities: np.ndarray,
    tolerances: Mapping[str, float],
    /,
) -> list[dict[str, object]]:
    pendulum = spec.get("pendulum")
    if not isinstance(pendulum, Mapping):
        return []
    all_objects = tuple(str(name) for name in spec["object_names"])
    bob_idx = all_objects.index(str(pendulum["bob_object"]))
    anchor = np.asarray(pendulum["anchor_m"], dtype=np.float64)
    tether_len = float(pendulum["tether_length_m"])
    gravity = np.asarray(spec["gravity_m_per_s2"], dtype=np.float64)
    bob_pos = positions[:, bob_idx, :]
    bob_vel = velocities[:, bob_idx, :]
    rel_pos = bob_pos - anchor[None, :]
    radii = np.linalg.norm(rel_pos, axis=-1)
    max_tether_err = float(np.max(np.abs(radii - tether_len), initial=0.0))
    ke = 0.5 * np.sum(bob_vel**2, axis=-1)
    pe = -np.sum(rel_pos * gravity[None, :], axis=-1)
    energy = ke + pe
    init_rel = (
        np.asarray(
            spec["initial_positions_m"][str(pendulum["bob_object"])], dtype=np.float64
        )
        - anchor
    )
    init_vel = np.asarray(
        spec["initial_velocities_m_per_s"][str(pendulum["bob_object"])],
        dtype=np.float64,
    )
    e0 = float(0.5 * np.sum(init_vel**2) - np.dot(init_rel, gravity))
    scale = max(float(np.linalg.norm(gravity)) * tether_len, 1.0)
    energy_drift = float(np.max(np.abs(energy - e0), initial=0.0)) / scale
    return [
        _check(
            "pendulum-tether-length-bounded",
            math.isfinite(max_tether_err)
            and max_tether_err <= float(tolerances["tether_length_m"]),
            max_tether_error_m=max_tether_err,
            tolerance_m=float(tolerances["tether_length_m"]),
        ),
        _check(
            "pendulum-energy-bounded",
            math.isfinite(energy_drift)
            and energy_drift <= float(tolerances["energy_relative"]),
            relative_energy_drift=energy_drift,
            tolerance=float(tolerances["energy_relative"]),
        ),
    ]


def _different_law_invariants_tier(
    spec: Mapping[str, Any],
    oracle_rollout: Mapping[str, Any],
    evidences: Sequence[OVPhysXStepEvidence],
    tolerances: Mapping[str, float],
    steps: int,
    /,
) -> dict[str, object]:
    all_objects = tuple(str(name) for name in spec["object_names"])
    positions = np.asarray(oracle_rollout["position"], dtype=np.float64)
    velocities = np.asarray(oracle_rollout["linearVelocity"], dtype=np.float64)
    native_placeholder = _native_freefall_trajectory(spec, all_objects, steps)
    refusal = compare_aligned_trajectories(
        native_placeholder,
        {"position": positions, "linearVelocity": velocities},
        law_equivalent=False,
        abs_tol=float(tolerances["position_m"]),
        rel_tol=float(tolerances["relative"]),
        object_names=all_objects,
    )
    transfers = _transfer_summary(evidences)
    finite_state = bool(
        np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))
    )
    gravity = np.asarray(spec["gravity_m_per_s2"], dtype=np.float64)
    g_norm = float(np.linalg.norm(gravity))
    g_dir = gravity / g_norm if g_norm > 0.0 else np.asarray([0.0, 0.0, -1.0])
    freefall_idx = all_objects.index(str(spec["smooth_parity_objects"][0]))
    init_p = np.asarray(
        spec["initial_positions_m"][all_objects[freefall_idx]], dtype=np.float64
    )
    descent = float(np.dot(positions[-1, freefall_idx] - init_p, g_dir))
    checks: list[dict[str, object]] = [
        _check(
            "trajectory-parity-explicitly-refused",
            refusal.refused and "trajectories" in refusal.not_compared,
        ),
        _check(
            "all-steps-successful-and-finite",
            bool(transfers["all_steps_successful"]) and finite_state,
        ),
        _check(
            "zero-copy-dlpack-transfer",
            bool(transfers["zero_copy"]),
            host_to_device_bytes=transfers["host_to_device_bytes"],
            device_to_host_bytes=transfers["device_to_host_bytes"],
        ),
        _check(
            "freefall-gravity-aligned-descent",
            math.isfinite(descent) and descent > 0.0,
            displacement_along_gravity_m=descent,
        ),
    ]
    checks.extend(_pendulum_invariants(spec, positions, velocities, tolerances))
    passed = all(bool(item["passed"]) for item in checks)
    return {
        "status": "passed" if passed else "failed",
        "law": {
            "native": str(spec["law"]["native"]),
            "provider": str(spec["law"]["provider"]),
            "law_equivalent": False,
        },
        "invariants": checks,
        "transfer_evidence": transfers,
        "trajectory_parity_refusal": refusal.to_record(),
        "not_compared": list(refusal.not_compared),
        "reason_not_compared": refusal.reason,
    }


@dataclass(frozen=True, slots=True)
class _InvalidRequestOutcome:
    fixture: str
    tier: str
    claim: str
    refused: bool
    record: dict[str, object]


def _evaluate_invalid_request(
    request: Mapping[str, Any],
    specs: Mapping[str, Mapping[str, Any]],
    tolerances: Mapping[str, float],
    /,
) -> _InvalidRequestOutcome:
    fixture_name = str(request["fixture"])
    tier_name = str(request["tier"])
    claim = parse(request["requested_claim"], OVPhysXInvalidClaimKind, "requested_claim")
    expected_reason = str(request["reason"])
    spec = specs[fixture_name]
    match claim:
        case "trajectory-parity":
            objects = tuple(str(name) for name in spec["object_names"])
            probe = {
                "position": np.zeros((2, len(objects), 3), dtype=np.float32),
                "linearVelocity": np.zeros((2, len(objects), 3), dtype=np.float32),
            }
            comparison = compare_aligned_trajectories(
                probe,
                probe,
                law_equivalent=bool(request["law_equivalent"]),
                abs_tol=float(tolerances["position_m"]),
                rel_tol=float(tolerances["relative"]),
                object_names=objects,
            )
            refused = comparison.refused and bool(comparison.not_compared)
            record: dict[str, object] = {
                "fixture": fixture_name,
                "tier": tier_name,
                "requested_claim": claim,
                "expected_reason": expected_reason,
                "status": "refused" if refused else "unexpectedly-admitted",
                "reason": comparison.reason,
                "not_compared": list(comparison.not_compared),
                "passed": refused,
            }
            return _InvalidRequestOutcome(fixture_name, tier_name, claim, refused, record)
        case "automatic-differentiation":
            operation = parse(
                request["requested_operation"], RoboticsOperation, "requested_operation"
            )
            negotiation = OVPHYSX_ORACLE_PROFILE.negotiate(
                (RoboticsOperationRequirement(operation),)
            )
            refused = not negotiation.accepted
            reason = (
                negotiation.rejections[0].reason
                if negotiation.rejections
                else "unexpectedly accepted"
            )
            record = {
                "fixture": fixture_name,
                "tier": tier_name,
                "requested_claim": claim,
                "requested_operation": operation,
                "expected_reason": expected_reason,
                "status": "refused" if refused else "unexpectedly-admitted",
                "reason": reason,
                "passed": refused,
            }
            return _InvalidRequestOutcome(fixture_name, tier_name, claim, refused, record)
        case "float64-coordinates":
            requested_dtype = str(request["requested_dtype"])
            negotiation = OVPHYSX_ORACLE_PROFILE.negotiate(
                (RoboticsOperationRequirement("step", dtype=requested_dtype),)
            )
            refused = not negotiation.accepted
            reason = (
                negotiation.rejections[0].reason
                if negotiation.rejections
                else "unexpectedly accepted"
            )
            record = {
                "fixture": fixture_name,
                "tier": tier_name,
                "requested_claim": claim,
                "requested_dtype": requested_dtype,
                "expected_reason": expected_reason,
                "status": "refused" if refused else "unexpectedly-admitted",
                "reason": reason,
                "passed": refused,
            }
            return _InvalidRequestOutcome(fixture_name, tier_name, claim, refused, record)
        case _:
            assert_never(claim)


def evaluate_invalid_requests(
    manifest: Mapping[str, Any], /
) -> list[_InvalidRequestOutcome]:
    """Verify every deliberately invalid parity/AD/dtype request is refused."""
    specs = {str(spec["name"]): spec for spec in manifest["fixtures"]}
    tolerances = manifest["tolerances"]["float32"]
    return [
        _evaluate_invalid_request(request, specs, tolerances)
        for request in manifest["invalid_requests"]
    ]


def _default_adapter_factory(
    fixture_path: Path,
    spec: Mapping[str, Any],
    policy: OVPhysXDLPackTransferPolicy,
    /,
) -> OVPhysXOracleAdapter:
    return OVPhysXOracleAdapter.from_usd_file(
        fixture_path,
        object_names=tuple(str(name) for name in spec["object_names"]),
        dt=float(spec["dt_s"]),
        transfer_policy=policy,
        attributes=tuple(str(attr) for attr in spec["attributes"]),
        expected_sha256=str(spec["source_sha256"]),
    )


def _qualify_live_fixture(
    spec: Mapping[str, Any],
    fixture_path: Path,
    source_hash: str | None,
    hash_matches: bool,
    selected: tuple[OVPhysXQualificationTier, ...],
    tolerances: Mapping[str, float],
    policy: OVPhysXDLPackTransferPolicy,
    factory: AdapterFactory,
    *,
    smoke: bool,
) -> tuple[dict[str, object], list[str]]:
    name = str(spec["name"])
    steps = int(spec["smoke_steps"]) if smoke else int(spec["steps"])
    fixture_record: dict[str, object] = {
        "fixture": name,
        "file": str(spec["file"]),
        "source_sha256": source_hash,
        "expected_source_sha256": str(spec["source_sha256"]),
        "source_sha256_matches_manifest": hash_matches,
        "steps": steps,
        "dt_s": float(spec["dt_s"]),
    }
    failures: list[str] = []
    if not hash_matches:
        failures.append(f"{name}:source-hash")
        fixture_record["tiers"] = {}
        fixture_record["status"] = "source-hash-mismatch"
        return fixture_record, failures
    adapter = factory(fixture_path, spec, policy)
    try:
        rollout, evidences = adapter.rollout(steps, dt=float(spec["dt_s"]))
        fixture_record["identity"] = {
            "stage_id": adapter.stage_id,
            "adapter_id": adapter.adapter_id,
            "provider_version": adapter.provider_version,
            "policy_id": adapter.transfer_policy.policy_id,
        }
    finally:
        adapter.release()
    declared_tiers = tuple(
        parse(item, OVPhysXQualificationTier, "tier") for item in spec["tiers"]
    )
    tiers: dict[str, dict[str, object]] = {}
    for tier_name in declared_tiers:
        if tier_name not in selected:
            continue
        match tier_name:
            case "smooth-kinematics-parity":
                tier_record = _smooth_kinematics_parity_tier(
                    spec, rollout, evidences, tolerances, steps
                )
            case "different-law-invariants-only":
                tier_record = _different_law_invariants_tier(
                    spec, rollout, evidences, tolerances, steps
                )
            case _:
                assert_never(tier_name)
        tiers[tier_name] = tier_record
        if tier_record["status"] != "passed":
            failures.append(f"{name}:{tier_name}")
    fixture_record["tiers"] = tiers
    fixture_record["status"] = "failed" if failures else "passed"
    return fixture_record, failures


def qualify(
    manifest_path: Path = DEFAULT_MANIFEST,
    /,
    *,
    smoke: bool = False,
    tier: OVPhysXQualificationTierSelection = "all",
    device: OVPhysXDeviceKind = "cpu",
    adapter_factory: AdapterFactory | None = None,
) -> dict[str, object]:
    """Run ``ovphysx`` qualification tiers; missing provider never silently passes."""
    parsed_tier = parse(tier, OVPhysXQualificationTierSelection, "tier")
    parsed_device = parse(device, OVPhysXDeviceKind, "device")
    if not isinstance(smoke, bool):
        raise TypeError("smoke must be a bool.")
    resolved_manifest = manifest_path.expanduser().resolve(strict=True)
    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    fixture_root = resolved_manifest.parent
    selected = _selected_tiers(parsed_tier)
    availability = ovphysx_availability()
    provider_ready = adapter_factory is not None or availability.available
    report: dict[str, object] = {
        "kind": "ovphysx-qualification",
        "manifest": str(resolved_manifest.relative_to(_ROOT))
        if resolved_manifest.is_relative_to(_ROOT)
        else str(resolved_manifest),
        "manifest_sha256": _source_sha256(resolved_manifest),
        "smoke": smoke,
        "selected_tiers": list(selected),
        "device": parsed_device,
        "jax": {
            "backend": jax.default_backend(),
            "x64": x64_enabled(),
            "devices": [f"{dev.platform}:{dev.id}" for dev in jax.devices()],
        },
        "ovphysx": {
            "available": availability.available,
            "reason": availability.reason,
            "requirement": availability.requirement,
            "versions": [list(item) for item in availability.versions],
            "injected_oracle": adapter_factory is not None,
        },
    }
    report.update(_runtime_evidence())
    invalid_outcomes = evaluate_invalid_requests(manifest)
    report["invalid_requests"] = [item.record for item in invalid_outcomes]
    failed: list[str] = [
        f"{item.fixture}:invalid-{item.claim}"
        for item in invalid_outcomes
        if not item.refused
    ]
    tolerances = manifest["tolerances"]["float32"]
    policy = OVPhysXDLPackTransferPolicy(device=parsed_device)
    fixtures_records: list[dict[str, object]] = []
    if not provider_ready:
        for spec in manifest["fixtures"]:
            _, source_hash, hash_matches = _verify_fixture_hash(spec, fixture_root)
            if not hash_matches:
                failed.append(f"{spec['name']}:source-hash")
            fixtures_records.append(
                {
                    "fixture": str(spec["name"]),
                    "file": str(spec["file"]),
                    "source_sha256": source_hash,
                    "expected_source_sha256": str(spec["source_sha256"]),
                    "source_sha256_matches_manifest": hash_matches,
                    "status": "provider-unavailable"
                    if hash_matches
                    else "source-hash-mismatch",
                    "tiers": {
                        tier_name: {
                            "status": "provider-unavailable",
                            "reason": availability.reason,
                        }
                        for tier_name in selected
                        if tier_name in spec["tiers"]
                    },
                }
            )
        report["fixtures"] = fixtures_records
        report["failed"] = failed
        report["status"] = "failed" if failed else "provider-unavailable"
        return report

    factory = _default_adapter_factory if adapter_factory is None else adapter_factory
    for spec in manifest["fixtures"]:
        fixture_path, source_hash, hash_matches = _verify_fixture_hash(spec, fixture_root)
        record, fixture_failures = _qualify_live_fixture(
            spec,
            fixture_path,
            source_hash,
            hash_matches,
            selected,
            tolerances,
            policy,
            factory,
            smoke=smoke,
        )
        fixtures_records.append(record)
        failed.extend(fixture_failures)
    report["fixtures"] = fixtures_records
    report["failed"] = failed
    report["status"] = "failed" if failed else "qualified-evaluated-tiers"
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Qualify Phydrax physics against the optional ovphysx DLPack oracle."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--tier",
        type=str,
        default="all",
        choices=get_args(OVPhysXQualificationTierSelection.__value__),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=get_args(OVPhysXDeviceKind.__value__),
    )
    arguments = parser.parse_args(argv)
    report = qualify(
        arguments.manifest.resolve(),
        smoke=bool(arguments.smoke),
        tier=parse(arguments.tier, OVPhysXQualificationTierSelection, "tier"),
        device=parse(arguments.device, OVPhysXDeviceKind, "device"),
    )
    if arguments.output is not None:
        print(write_json_atomic(arguments.output, report))
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["status"] == "provider-unavailable":
        raise SystemExit(2)
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
