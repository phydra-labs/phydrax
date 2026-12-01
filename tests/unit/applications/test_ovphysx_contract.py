#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit contract tests for the optional ``ovphysx`` DLPack qualification oracle.

All tests in this module run and pass without ``ovphysx`` installed.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax import config as pxconfig
from phydrax.applications.robotics._backend import (
    ROBOTICS_OPERATIONS,
    RoboticsOperationRequirement,
)
from phydrax.applications.robotics._ovphysx import (
    _build_live_ovphysx_runners,
    _extract_live_attribute_buffer,
    _infer_ovphysx_attribute_shape,
    _resolve_usd_field_shapes,
    compare_aligned_trajectories,
    ovphysx_availability,
    OVPHYSX_BACKEND_CAPABILITIES,
    OVPHYSX_ORACLE_PROFILE,
    OVPhysXDLPackTransferPolicy,
    OVPhysXOracleAdapter,
    OVPhysXStepEvidence,
)
from phydrax.backends._types import BackendAvailability, BackendUnavailableError
from tools.qualify_ovphysx import DEFAULT_MANIFEST, main as qualify_main, qualify


def _aligned_buffer(values: np.ndarray, *, misalignment_bytes: int = 0) -> np.ndarray:
    """Allocate a read-only NumPy buffer offset by ``misalignment_bytes`` from 64B."""
    contiguous = np.ascontiguousarray(values)
    raw = np.empty(contiguous.nbytes + 128, dtype=np.uint8)
    start = (-raw.ctypes.data) % 64 + misalignment_bytes
    view = (
        raw[start : start + contiguous.nbytes]
        .view(contiguous.dtype)
        .reshape(contiguous.shape)
    )
    view[...] = contiguous
    view.setflags(write=False)
    return view


class _WrappedDLPackProducer:
    """Minimal external DLPack producer exposing only __dlpack__ and __dlpack_device__."""

    def __init__(
        self,
        buffer: np.ndarray,
        *,
        device_override: tuple[int, int] | None = None,
    ) -> None:
        self._buffer = buffer
        self._device_override = device_override

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self._buffer.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        if self._device_override is not None:
            return self._device_override
        return self._buffer.__dlpack_device__()


class _NoDLPackObject:
    """Plain host object that does not export __dlpack__."""

    def __init__(self, values: list[float]) -> None:
        self.values = values


def _make_aligned_adapter(
    *,
    calls: list[str] | None = None,
    gravity_z: float = -9.81,
    diverge_step: int | None = None,
) -> OVPhysXOracleAdapter:
    step_counter = [0]
    dt_default = 1.0 / 60.0
    objects = ("/World/FreefallBall", "/World/PendulumBob")

    def _state_at(step: int, dt: float) -> dict[str, Any]:
        t = float(step) * dt
        ball_pos = np.asarray([0.0, 0.0, 2.0 + 0.5 * gravity_z * t * t], dtype=np.float32)
        ball_vel = np.asarray([0.0, 0.0, gravity_z * t], dtype=np.float32)
        if diverge_step is not None and step == diverge_step:
            ball_pos = ball_pos + np.asarray([0.0, 0.0, 0.25], dtype=np.float32)
        # Integrate exact nonlinear pendulum starting from horizontal (2, 0, 2) with L=1.
        theta = 0.5 * math.pi
        theta_dot = 0.0
        substeps = max(1, step * 50)
        h = t / float(substeps) if step > 0 else 0.0
        g_mag = abs(gravity_z)
        for _ in range(substeps if step > 0 else 0):
            theta_dot -= g_mag * math.sin(theta) * h
            theta += theta_dot * h
        bob_pos = np.asarray(
            [1.0 + math.sin(theta), 0.0, 2.0 - math.cos(theta)],
            dtype=np.float32,
        )
        bob_vel = np.asarray(
            [math.cos(theta) * theta_dot, 0.0, math.sin(theta) * theta_dot],
            dtype=np.float32,
        )
        pos = _aligned_buffer(np.stack([ball_pos, bob_pos], axis=0))
        vel = _aligned_buffer(np.stack([ball_vel, bob_vel], axis=0))
        return {
            "position": _WrappedDLPackProducer(pos),
            "linearVelocity": _WrappedDLPackProducer(vel),
        }

    def read_runner() -> Mapping[str, Any]:
        if calls is not None:
            calls.append("read")
        return _state_at(step_counter[0], dt_default)

    def step_runner(
        step_dt: float, inputs: Mapping[str, Any] | None
    ) -> Mapping[str, Any]:
        del inputs
        if calls is not None:
            calls.append("step")
        step_counter[0] += 1
        return _state_at(step_counter[0], step_dt)

    return OVPhysXOracleAdapter(
        step_runner=step_runner,
        read_runner=read_runner,
        field_shapes={"position": (2, 3), "linearVelocity": (2, 3)},
        object_names=objects,
        stage_id="usd-sha256:synthetic-test-stage",
        provider_version="0.8.0-synthetic",
        dt=dt_default,
        transfer_policy=OVPhysXDLPackTransferPolicy(device="cpu"),
    )


def test_ovphysx_availability_reports_missing_provider_without_eager_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "ovphysx" not in sys.modules
    monkeypatch.setattr(
        "phydrax.backends._availability.importlib.util.find_spec",
        lambda module: None,
    )

    availability = ovphysx_availability()

    assert not availability.available
    assert availability.backend == "ovphysx"
    assert availability.capabilities == OVPHYSX_BACKEND_CAPABILITIES
    assert availability.capabilities.coordinate_dtypes == ("float32",)
    assert "not installed" in availability.reason
    with pytest.raises(BackendUnavailableError, match="ovphysx"):
        availability.require("robotics.step")

    fixture_path = DEFAULT_MANIFEST.parent / "pendulum_freefall.usda"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        OVPhysXOracleAdapter.from_usd_file(
            fixture_path,
            object_names=("/World/FreefallBall",),
            expected_sha256="0" * 64,
        )
    with pytest.raises(BackendUnavailableError, match="ovphysx"):
        OVPhysXOracleAdapter.from_usd_file(
            fixture_path,
            object_names=("/World/FreefallBall",),
        )


def test_ovphysx_oracle_profile_declares_non_differentiable_float32_capabilities() -> (
    None
):
    assert OVPHYSX_ORACLE_PROFILE.backend == "ovphysx"
    assert (
        tuple(cap.operation for cap in OVPHYSX_ORACLE_PROFILE.operations)
        == ROBOTICS_OPERATIONS
    )
    assert all(
        cap.differentiability == "none" for cap in OVPHYSX_ORACLE_PROFILE.operations
    )
    assert {
        cap.operation for cap in OVPHYSX_ORACLE_PROFILE.operations if cap.supported
    } == {"step", "sensors"}
    assert OVPHYSX_ORACLE_PROFILE.capability("step").dtypes == ("float32",)
    assert OVPHYSX_ORACLE_PROFILE.capability("sensors").dtypes == ("float32",)
    assert not OVPHYSX_ORACLE_PROFILE.capability("jvp").supported
    assert not OVPHYSX_ORACLE_PROFILE.capability("vjp").supported
    assert not OVPHYSX_ORACLE_PROFILE.capability("jit").supported
    assert not OVPHYSX_ORACLE_PROFILE.capability("vmap").supported

    OVPHYSX_ORACLE_PROFILE.require(
        (
            RoboticsOperationRequirement("step", device="cpu", dtype="float32"),
            RoboticsOperationRequirement("sensors", device="gpu", dtype="float32"),
        )
    )
    with pytest.raises(BackendUnavailableError, match="automatic differentiation"):
        OVPHYSX_ORACLE_PROFILE.require((RoboticsOperationRequirement("jvp"),))
    with pytest.raises(BackendUnavailableError, match="automatic differentiation"):
        OVPHYSX_ORACLE_PROFILE.require((RoboticsOperationRequirement("vjp"),))
    with pytest.raises(BackendUnavailableError, match="differentiability"):
        OVPHYSX_ORACLE_PROFILE.require(
            (
                RoboticsOperationRequirement(
                    "step", minimum_differentiability="conditional"
                ),
            )
        )
    with pytest.raises(BackendUnavailableError, match="float64"):
        OVPHYSX_ORACLE_PROFILE.require(
            (RoboticsOperationRequirement("step", dtype="float64"),)
        )


def test_dlpack_transfer_policy_enforces_zero_copy_and_refuses_invalid_buffers() -> None:
    with pytest.raises(ValueError, match="transport='dlpack'"):
        OVPhysXDLPackTransferPolicy(transport="copy")
    with pytest.raises(ValueError, match="allow_copy=False"):
        OVPhysXDLPackTransferPolicy(allow_copy=True)
    with pytest.raises(ValueError, match="coordinate dtypes"):
        OVPhysXDLPackTransferPolicy(dtype=np.float64)
    with pytest.raises(ValueError, match="device"):
        # ty: ignore[invalid-argument-type]
        OVPhysXDLPackTransferPolicy(device="tpu")

    policy = OVPhysXDLPackTransferPolicy(device="cpu")
    aligned = _aligned_buffer(
        np.asarray([[1.0, 2.0, 3.0], [-4.0, 5.5, 6.25]], dtype=np.float32)
    )
    adopted, evidence = policy.import_array(
        _WrappedDLPackProducer(aligned),
        name="position",
        expected_shape=(2, 3),
    )
    assert isinstance(adopted, jax.Array)
    assert adopted.dtype == jnp.float32
    assert adopted.shape == (2, 3)
    assert adopted.unsafe_buffer_pointer() == aligned.ctypes.data
    assert int(np.asarray(evidence.host_to_device_bytes)) == 0
    assert int(np.asarray(evidence.device_to_host_bytes)) == 0
    assert int(np.asarray(evidence.synchronization_count)) == 0

    borrowed_host, export_evidence = policy.export_dlpack_host(
        adopted, name="position", expected_shape=(2, 3)
    )
    assert borrowed_host.ctypes.data == aligned.ctypes.data
    assert int(np.asarray(export_evidence.device_to_host_bytes)) == 0

    with pytest.raises(TypeError, match="__dlpack__"):
        policy.import_array([1.0, 2.0, 3.0], name="position")
    with pytest.raises(TypeError, match="__dlpack__"):
        policy.import_array(_NoDLPackObject([1.0, 2.0]), name="position")

    wrong_f64 = _aligned_buffer(np.ones((2, 3), dtype=np.float64))
    with (
        pxconfig.context(pxconfig.NumericsConfig(enable_x64=False)),
        pytest.raises(TypeError, match="dtype float32"),
    ):
        policy.import_array(wrong_f64, name="position", expected_shape=(2, 3))

    wrong_i32 = _aligned_buffer(np.ones((2, 3), dtype=np.int32))
    with pytest.raises(TypeError, match="dtype float32"):
        policy.import_array(wrong_i32, name="position", expected_shape=(2, 3))

    with pytest.raises(ValueError, match="shape"):
        policy.import_array(aligned, name="position", expected_shape=(3, 3))

    nonfinite_nan = _aligned_buffer(
        np.asarray([[1.0, np.nan, 3.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    )
    with pytest.raises(ValueError, match="non-finite"):
        policy.import_array(nonfinite_nan, name="position", expected_shape=(2, 3))

    nonfinite_inf = _aligned_buffer(
        np.asarray([[1.0, np.inf, 3.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    )
    with pytest.raises(ValueError, match="non-finite"):
        policy.import_array(nonfinite_inf, name="position", expected_shape=(2, 3))

    misaligned = _aligned_buffer(np.ones((2, 3), dtype=np.float32), misalignment_bytes=4)
    with pytest.raises(ValueError, match="copy"):
        policy.import_array(misaligned, name="position", expected_shape=(2, 3))

    fake_cuda = _WrappedDLPackProducer(aligned, device_override=(2, 0))
    with pytest.raises(ValueError, match="non-CPU"):
        policy.import_array(fake_cuda, name="position", expected_shape=(2, 3))


def test_adapter_executes_eagerly_and_refuses_jit_vmap_grad_jvp_and_vjp() -> None:
    calls: list[str] = []
    adapter = _make_aligned_adapter(calls=calls)

    assert adapter.derivative_support.route == "none"
    assert len(adapter.derivative_support.alternatives) > 0

    state0, read_ev, read_transfer = adapter.read_state()
    assert state0["position"].dtype == jnp.float32
    assert bool(np.asarray(read_ev.successful))
    assert int(np.asarray(read_transfer.device_to_host_bytes)) == 0

    state1, step_ev = adapter.step(step_index=0)
    assert isinstance(step_ev, OVPhysXStepEvidence)
    assert step_ev.transport == "dlpack"
    assert bool(np.asarray(step_ev.successful))
    assert state1["position"].shape == (2, 3)

    rollout, evidences = adapter.rollout(3)
    assert rollout["position"].shape == (3, 2, 3)
    assert len(evidences) == 3

    calls.clear()
    sample = jnp.ones((2, 3), dtype=jnp.float32)
    tangent = jnp.ones((2, 3), dtype=jnp.float32)
    batched = jnp.ones((4, 2, 3), dtype=jnp.float32)

    with pytest.raises(TypeError, match="JAX transformations"):
        jax.jit(lambda x: adapter.step(inputs={"position": x})[0]["position"])(sample)
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.jit(adapter.read_state)()
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.vmap(lambda x: adapter.step(inputs={"position": x})[0]["position"])(batched)
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.grad(lambda x: jnp.sum(adapter.step(inputs={"position": x})[0]["position"]))(
            sample
        )
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.jvp(
            lambda x: adapter.step(inputs={"position": x})[0]["position"],
            (sample,),
            (tangent,),
        )
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.vjp(lambda x: adapter.step(inputs={"position": x})[0]["position"], sample)
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.grad(
            lambda x: jnp.sum(adapter.transfer_policy.import_array(x, name="position")[0])
        )(sample)

    assert calls == []


def test_compare_aligned_trajectories_detects_exact_first_divergence() -> None:
    steps = 8
    objects = ("/World/FreefallBall", "/World/PendulumBob")
    base_pos = np.arange(steps * 2 * 3, dtype=np.float32).reshape(steps, 2, 3) * 0.1
    base_vel = np.arange(steps * 2 * 3, dtype=np.float32).reshape(steps, 2, 3) * -0.05
    native = {"position": base_pos, "linearVelocity": base_vel}
    oracle_match = {
        "position": base_pos + np.float32(1e-6),
        "linearVelocity": base_vel - np.float32(1e-6),
    }

    matched = compare_aligned_trajectories(
        native,
        oracle_match,
        law_equivalent=True,
        abs_tol=1e-4,
        rel_tol=1e-4,
        object_names=objects,
    )
    assert matched.status == "matched"
    assert matched.matched
    assert not matched.refused
    assert matched.compared_steps == steps
    assert matched.first_divergence is None
    assert matched.not_compared == ()

    oracle_div = {
        "position": base_pos.copy(),
        "linearVelocity": base_vel.copy(),
    }
    oracle_div["position"][4, 1, 2] += np.float32(0.02)
    oracle_div["linearVelocity"][6, 0, 0] += np.float32(5.0)

    diverged = compare_aligned_trajectories(
        native,
        oracle_div,
        law_equivalent=True,
        abs_tol=1e-4,
        rel_tol=1e-4,
        object_names=objects,
    )
    assert diverged.status == "diverged"
    assert not diverged.matched
    assert diverged.compared_steps == steps
    assert diverged.first_divergence is not None
    assert diverged.first_divergence.step_index == 4
    assert diverged.first_divergence.object_name == "/World/PendulumBob"
    assert diverged.first_divergence.field_name == "position"
    assert diverged.first_divergence.component_index == (2,)
    assert diverged.first_divergence.reason == "tolerance-exceeded"
    assert math.isclose(diverged.first_divergence.absolute_error, 0.02, rel_tol=1e-3)
    assert diverged.max_absolute_error is not None
    assert diverged.max_absolute_error >= 4.9

    oracle_nan = {"position": base_pos.copy(), "linearVelocity": base_vel.copy()}
    oracle_nan["linearVelocity"][2, 0, 1] = np.float32(np.nan)
    nan_cmp = compare_aligned_trajectories(
        native,
        oracle_nan,
        law_equivalent=True,
        abs_tol=1e-4,
        rel_tol=1e-4,
        object_names=objects,
    )
    assert nan_cmp.status == "diverged"
    assert nan_cmp.first_divergence is not None
    assert nan_cmp.first_divergence.step_index == 2
    assert nan_cmp.first_divergence.object_name == "/World/FreefallBall"
    assert nan_cmp.first_divergence.field_name == "linearVelocity"
    assert nan_cmp.first_divergence.component_index == (1,)
    assert nan_cmp.first_divergence.reason == "nonfinite-value"
    # Ensure strict JSON serialization succeeds (no bare NaN/Inf).
    json.dumps(nan_cmp.to_record(), allow_nan=False)


def test_compare_aligned_trajectories_refuses_mismatched_laws() -> None:
    objects = ("/World/FreefallBall", "/World/PendulumBob")
    native = {
        "position": np.zeros((5, 2, 3), dtype=np.float32),
        "linearVelocity": np.zeros((5, 2, 3), dtype=np.float32),
    }
    oracle_different_len = {
        "position": np.zeros((3, 2, 3), dtype=np.float32),
        "linearVelocity": np.zeros((3, 2, 3), dtype=np.float32),
    }

    refused = compare_aligned_trajectories(
        native,
        oracle_different_len,
        law_equivalent=False,
        abs_tol=1e-4,
        rel_tol=1e-4,
        object_names=objects,
    )
    assert refused.status == "refused"
    assert refused.refused
    assert not refused.law_equivalent
    assert refused.compared_steps == 0
    assert refused.first_divergence is None
    assert refused.max_absolute_error is None
    assert refused.max_relative_error is None
    assert "trajectories" in refused.not_compared
    assert "contact-forces" in refused.not_compared
    assert "impulses" in refused.not_compared
    assert "position" in refused.not_compared
    assert "linearVelocity" in refused.not_compared


def test_qualify_ovphysx_unavailable_provider_exits_2_and_verifies_invalid_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "phydrax.backends._availability.importlib.util.find_spec",
        lambda module: None,
    )
    output_path = tmp_path / "ovphysx_report.json"

    with pytest.raises(SystemExit) as exit_info:
        qualify_main(
            [
                "--smoke",
                "--tier",
                "all",
                "--output",
                str(output_path),
            ]
        )
    assert exit_info.value.code == 2
    assert output_path.is_file()

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["kind"] == "ovphysx-qualification"
    assert report["status"] == "provider-unavailable"
    assert report["smoke"] is True
    assert report["selected_tiers"] == [
        "smooth-kinematics-parity",
        "different-law-invariants-only",
    ]
    assert report["ovphysx"]["available"] is False
    assert report["runtime_identity_verified"] is True
    assert report["runtime_identity"]["identity_id"]
    assert report["identity"]["fingerprint"]
    assert report["environment"]["fingerprint"]
    assert len(report["fixtures"]) == 1
    assert report["fixtures"][0]["source_sha256_matches_manifest"] is True
    assert report["fixtures"][0]["status"] == "provider-unavailable"
    assert report["failed"] == []

    invalid = report["invalid_requests"]
    assert len(invalid) >= 3
    assert all(item["status"] == "refused" and item["passed"] is True for item in invalid)
    claims = {item["requested_claim"] for item in invalid}
    assert {
        "trajectory-parity",
        "automatic-differentiation",
        "float64-coordinates",
    } <= claims

    smooth_only = qualify(DEFAULT_MANIFEST, smoke=True, tier="smooth-kinematics-parity")
    assert smooth_only["selected_tiers"] == ["smooth-kinematics-parity"]
    assert smooth_only["status"] == "provider-unavailable"


def test_qualify_ovphysx_verifies_pinned_hashes_and_strict_tiers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "phydrax.backends._availability.importlib.util.find_spec",
        lambda module: None,
    )
    tampered_manifest = tmp_path / "manifest.json"
    tampered_usd = tmp_path / "pendulum_freefall.usda"
    tampered_manifest.write_text(
        DEFAULT_MANIFEST.read_text(encoding="utf-8"), encoding="utf-8"
    )
    tampered_usd.write_text("#usda 1.0\n# tampered fixture\n", encoding="utf-8")

    tampered_report: dict[str, Any] = qualify(tampered_manifest, smoke=True)
    assert tampered_report["status"] == "failed"
    assert "pendulum_freefall:source-hash" in tampered_report["failed"]
    assert tampered_report["fixtures"][0]["source_sha256_matches_manifest"] is False

    # Run full tier logic against an injected zero-copy DLPack oracle adapter.
    def _matching_factory(
        fixture_path: Path,
        spec: Mapping[str, Any],
        policy: OVPhysXDLPackTransferPolicy,
    ) -> OVPhysXOracleAdapter:
        del fixture_path, spec, policy
        return _make_aligned_adapter()

    passed_report: dict[str, Any] = qualify(
        DEFAULT_MANIFEST,
        smoke=True,
        tier="all",
        adapter_factory=_matching_factory,
    )
    assert passed_report["status"] == "qualified-evaluated-tiers", passed_report["failed"]
    fixture = passed_report["fixtures"][0]
    assert fixture["source_sha256_matches_manifest"] is True
    smooth = fixture["tiers"]["smooth-kinematics-parity"]
    assert smooth["status"] == "passed"
    assert smooth["comparisons"]["position"]["status"] == "matched"
    assert smooth["comparisons"]["linearVelocity"]["status"] == "matched"
    assert smooth["transfer_evidence"]["zero_copy"] is True

    diff_law = fixture["tiers"]["different-law-invariants-only"]
    assert diff_law["status"] == "passed"
    assert diff_law["trajectory_parity_refusal"]["status"] == "refused"
    assert "trajectories" in diff_law["not_compared"]

    def _diverging_factory(
        fixture_path: Path,
        spec: Mapping[str, Any],
        policy: OVPhysXDLPackTransferPolicy,
    ) -> OVPhysXOracleAdapter:
        del fixture_path, spec, policy
        return _make_aligned_adapter(diverge_step=3)

    failed_report: dict[str, Any] = qualify(
        DEFAULT_MANIFEST,
        smoke=True,
        tier="smooth-kinematics-parity",
        adapter_factory=_diverging_factory,
    )
    assert failed_report["status"] == "failed"
    assert "pendulum_freefall:smooth-kinematics-parity" in failed_report["failed"]
    pos_cmp = failed_report["fixtures"][0]["tiers"]["smooth-kinematics-parity"][
        "comparisons"
    ]["position"]
    assert pos_cmp["status"] == "diverged"
    assert pos_cmp["first_divergence"]["step_index"] == 2
    assert pos_cmp["first_divergence"]["object_name"] == "/World/FreefallBall"


def test_from_usd_file_attribute_shape_inference_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _infer_ovphysx_attribute_shape("orientation", 3) == (3, 4)
    assert _infer_ovphysx_attribute_shape("quaternion", 2) == (2, 4)
    assert _infer_ovphysx_attribute_shape("physics:orientation", 2) == (2, 4)
    assert _infer_ovphysx_attribute_shape("position", 4) == (4, 3)
    assert _infer_ovphysx_attribute_shape("linearVelocity", 4) == (4, 3)
    assert _infer_ovphysx_attribute_shape("mass", 4) == (4,)
    assert _infer_ovphysx_attribute_shape("jointPosition", 5) == (5,)
    assert _infer_ovphysx_attribute_shape("pose", 2) == (2, 7)
    assert _infer_ovphysx_attribute_shape("wrench", 2) == (2, 6)

    resolved = _resolve_usd_field_shapes(
        ("position", "orientation", "mass", "customField"),
        2,
        {"customField": (2, 5)},
    )
    assert resolved == {
        "position": (2, 3),
        "orientation": (2, 4),
        "mass": (2,),
        "customField": (2, 5),
    }

    with pytest.raises(ValueError, match="Unknown ovphysx attribute width"):
        _resolve_usd_field_shapes(("unknownAttr",), 2, None)
    with pytest.raises(ValueError, match="not present in attributes"):
        _resolve_usd_field_shapes(("position",), 2, {"other": (2, 3)})

    def _fake_runners(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any, str]:
        del args, kwargs
        return (
            lambda dt, inputs: {},
            lambda: {},
            lambda: None,
            "0.8.0-mock",
        )

    monkeypatch.setattr(
        "phydrax.applications.robotics._ovphysx._build_live_ovphysx_runners",
        _fake_runners,
    )
    fixture_path = DEFAULT_MANIFEST.parent / "pendulum_freefall.usda"
    adapter = OVPhysXOracleAdapter.from_usd_file(
        fixture_path,
        object_names=("/World/FreefallBall", "/World/PendulumBob"),
        attributes=("position", "orientation", "mass", "customSensor"),
        field_shapes={"customSensor": (2, 6)},
    )
    assert dict(adapter.field_shapes) == {
        "position": (2, 3),
        "orientation": (2, 4),
        "mass": (2,),
        "customSensor": (2, 6),
    }


def test_cuda_dlpack_import_records_truthful_finiteness_sync_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arr_np = _aligned_buffer(np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32))
    cuda_producer = _WrappedDLPackProducer(arr_np, device_override=(2, 0))
    adopted_jax = jnp.asarray(arr_np, dtype=jnp.float32)

    def _mock_from_dlpack(producer: Any, *, copy: bool = False) -> jax.Array:
        assert producer is cuda_producer
        assert copy is False
        return adopted_jax

    monkeypatch.setattr(
        "phydrax.applications.robotics._ovphysx.jnp.from_dlpack", _mock_from_dlpack
    )

    policy_checked = OVPhysXDLPackTransferPolicy(device="cuda", require_finite=True)
    out_checked, ev_checked = policy_checked.import_array(
        cuda_producer, name="position", expected_shape=(1, 3)
    )
    assert out_checked.shape == (1, 3)
    assert int(np.asarray(ev_checked.host_to_device_bytes)) == 0
    assert int(np.asarray(ev_checked.device_to_host_bytes)) == 1
    assert int(np.asarray(ev_checked.synchronization_count)) == 1

    policy_unchecked = OVPhysXDLPackTransferPolicy(device="cuda", require_finite=False)
    out_unchecked, ev_unchecked = policy_unchecked.import_array(
        cuda_producer, name="position", expected_shape=(1, 3)
    )
    assert out_unchecked.shape == (1, 3)
    assert int(np.asarray(ev_unchecked.host_to_device_bytes)) == 0
    assert int(np.asarray(ev_unchecked.device_to_host_bytes)) == 0
    assert int(np.asarray(ev_unchecked.synchronization_count)) == 0


class _FakeTensorRow:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def numpy(self) -> np.ndarray:
        return self._data


class _FakeLiveTensor:
    def __init__(self, data: np.ndarray) -> None:
        self._data = _aligned_buffer(data)

    def __getitem__(self, idx: int) -> _FakeTensorRow:
        return _FakeTensorRow(self._data[idx])

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self._data.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._data.__dlpack_device__()


class _FakeGroup:
    def __init__(self, prim_list: list[str], tensor: _FakeLiveTensor) -> None:
        self.is_delete = False
        self.is_array = False
        self.prim_list = prim_list
        self.tensors = [tensor]


class _FakeReadContext:
    def __init__(self, groups: list[_FakeGroup]) -> None:
        self.groups = groups
        self.closed = False

    def __enter__(self) -> _FakeReadContext:
        return self

    def __exit__(self, *args: Any) -> None:
        del args
        self.closed = True


class _FakePathDictionary:
    def __init__(self, stage: Any) -> None:
        del stage

    def __enter__(self) -> _FakePathDictionary:
        return self

    def __exit__(self, *args: Any) -> None:
        del args

    def get_path_strings(self, prim_list: list[str]) -> list[str]:
        return list(prim_list)


class _FakeOvStageMod:
    PathDictionary = _FakePathDictionary


class _FakeTypesMod:
    class SimObjectType:
        RIGID_BODY = "rigid_body"

    class ObjectScope:
        ALL = "all"


class _FakePhysXReader:
    def __init__(self, groups: list[_FakeGroup]) -> None:
        self._groups = groups

    def read_sync(self, *args: Any, **kwargs: Any) -> _FakeReadContext:
        del args, kwargs
        return _FakeReadContext(self._groups)


def test_extract_live_attribute_buffer_enforces_zero_copy_honesty() -> None:
    objs = ("/World/A", "/World/B")
    vals_a = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    vals_b = np.asarray([[4.0, 5.0, 6.0]], dtype=np.float32)
    vals_ab = np.concatenate([vals_a, vals_b], axis=0)

    # 1. Contiguous matching order succeeds zero-copy under allow_copy=False.
    aligned_tensor = _FakeLiveTensor(vals_ab)
    open_ctx: list[Any] = []
    buf, ev = _extract_live_attribute_buffer(
        _FakePhysXReader([_FakeGroup(["/World/A", "/World/B"], aligned_tensor)]),
        object(),
        _FakeOvStageMod,
        _FakeTypesMod,
        objs,
        "position",
        open_ctx,
        allow_copy=False,
    )
    assert buf is aligned_tensor
    assert int(np.asarray(ev.host_to_device_bytes)) == 0
    assert int(np.asarray(ev.device_to_host_bytes)) == 0
    assert int(np.asarray(ev.synchronization_count)) == 0

    # 2. Multi-group / out-of-order buffers MUST fail closed under allow_copy=False.
    split_groups = [
        _FakeGroup(["/World/B"], _FakeLiveTensor(vals_b)),
        _FakeGroup(["/World/A"], _FakeLiveTensor(vals_a)),
    ]
    with pytest.raises(ValueError, match="allow_copy=False"):
        _extract_live_attribute_buffer(
            _FakePhysXReader(split_groups),
            object(),
            _FakeOvStageMod,
            _FakeTypesMod,
            objs,
            "position",
            [],
            allow_copy=False,
        )

    # 3. Under explicit allow_copy=True, records truthful non-zero copy & sync evidence.
    copied, copy_ev = _extract_live_attribute_buffer(
        _FakePhysXReader(split_groups),
        object(),
        _FakeOvStageMod,
        _FakeTypesMod,
        objs,
        "position",
        [],
        allow_copy=True,
    )
    np.testing.assert_allclose(copied, vals_ab)
    assert int(np.asarray(copy_ev.device_to_host_bytes)) == copied.nbytes
    assert int(np.asarray(copy_ev.synchronization_count)) == 2


def test_build_live_ovphysx_runners_releases_handles_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeStage:
        def __init__(self, name: str) -> None:
            del name
            events.append("stage.init")

        def advance_write_floor(self, *, ordinal: int) -> Any:
            del ordinal
            raise KeyboardInterrupt("simulated interrupt")

        def destroy(self) -> None:
            events.append("stage.destroy")

    class _FakePhysX:
        def __init__(self) -> None:
            events.append("physx.init")

        def is_stage_attached(self, stage: Any) -> bool:
            del stage
            return True

        def detach_ovstage(self) -> str:
            events.append("physx.detach")
            return "detach_task"

        def wait_task(self, task: Any) -> None:
            events.append(f"wait:{task}")

        def destroy(self) -> None:
            events.append("physx.destroy")

    class _FakeOvStagePop:
        DEFAULT_TIME = 0.0

        @staticmethod
        def open_usd_with_desc(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            events.append("open_usd")

    class _FakeOvStage:
        Stage = _FakeStage
        population = _FakeOvStagePop

    class _FakePop:
        @staticmethod
        def physics_population_descs(*, rendering: bool) -> list[str]:
            del rendering
            return []

    class _FakeOvPhysX:
        __version__ = "0.8.0-mock"
        PhysX = _FakePhysX

    monkeypatch.setattr(
        "phydrax.applications.robotics._ovphysx._import_stage_runner_modules",
        lambda avail: (_FakeOvPhysX, _FakeOvStage, _FakePop, _FakeTypesMod),
    )
    avail = BackendAvailability(
        capabilities=OVPHYSX_BACKEND_CAPABILITIES,
        available=True,
        requirement="ovphysx",
        reason="mocked",
    )
    fixture_path = DEFAULT_MANIFEST.parent / "pendulum_freefall.usda"
    with pytest.raises(KeyboardInterrupt):
        _build_live_ovphysx_runners(
            fixture_path, ("/World/FreefallBall",), ("position",), avail
        )
    assert events == [
        "physx.init",
        "stage.init",
        "open_usd",
        "physx.detach",
        "wait:detach_task",
        "stage.destroy",
        "physx.destroy",
    ]
