from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.export._tensorrt as trt_mod
from phydrax.backends import BackendUnavailableError
from phydrax.execution import (
    BufferAddressContract,
    CompiledPipelinePlan,
    execute_compiled_pipeline,
    negotiate_port_copy_mode,
    PipelineStageSpec,
    prepare_compiled_pipeline,
)
from phydrax.export import (
    ComplexBoundaryMetadata,
    ComplexBoundarySlot,
    load_tensorrt,
    PrecisionEvidenceEnvelope,
    prepare_tensorrt_mlir,
    save_tensorrt,
    tensorrt_availability,
    TensorRTArtifactManifest,
    TensorRTExecutable,
    TensorRTExportPolicy,
    TensorRTPluginBinding,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fixture_manifest(
    *,
    engine_bytes: bytes = b"fake-trt-plan-bytes",
    sm_arch: str = "sm_89",
    cpu_arch: str | None = None,
    plugin_digests: tuple[tuple[str, str], ...] = (),
) -> TensorRTArtifactManifest:
    engine_sha = _sha256(engine_bytes)
    in_slot = ComplexBoundarySlot(
        logical_index=0,
        logical_name="x",
        is_complex=False,
        logical_dtype="float32",
        component_dtype="float32",
        shape=(4,),
        lowered_indices=(0,),
        lowered_names=("x",),
    )
    out_slot = ComplexBoundarySlot(
        logical_index=0,
        logical_name="y",
        is_complex=False,
        logical_dtype="float32",
        component_dtype="float32",
        shape=(4,),
        lowered_indices=(0,),
        lowered_names=("y",),
    )
    complex_meta = ComplexBoundaryMetadata(
        mode="split-real-imag",
        input_slots=(in_slot,),
        output_slots=(out_slot,),
        single_output=True,
    )
    precision = PrecisionEvidenceEnvelope(
        target_name="tensorrt",
        allowed_dtypes=(
            "float16",
            "bfloat16",
            "float32",
            "int32",
            "bool",
            "int8",
            "uint8",
        ),
        observed_dtypes=("float32",),
        rejected_dtypes=(),
        admitted=True,
    )
    return TensorRTArtifactManifest(
        artifact_id="trt-fixture-artifact",
        engine_file=f"engine-{engine_sha[:16]}.plan",
        engine_sha256=engine_sha,
        sm_arch=sm_arch,
        cpu_arch=platform.machine().lower() if cpu_arch is None else cpu_arch,
        tensorrt_version="10.8.0",
        mlir_tensorrt_version="0.5.0",
        plugin_digests=plugin_digests,
        input_signature=(("x", (4,), "float32"),),
        output_signature=(("y", (4,), "float32"),),
        complex_boundary=complex_meta,
        precision_envelope=precision,
        strongly_typed=True,
        builder_opt_level=3,
        function_name="rf_filter",
        validation_ok=True,
        maximum_absolute_errors=(1e-5,),
        maximum_relative_errors=(1e-4,),
    )


def _write_bundle(
    root: Path,
    manifest: TensorRTArtifactManifest,
    engine_bytes: bytes,
) -> tuple[Path, str]:
    bundle = root / "engine.phxtrt"
    bundle.mkdir()
    manifest_bytes = manifest.manifest_bytes()
    (bundle / manifest.engine_file).write_bytes(engine_bytes)
    (bundle / "manifest.json").write_bytes(manifest_bytes)
    return bundle, _sha256(manifest_bytes)


def test_tensorrt_policy_and_plugin_binding_contracts(tmp_path: Path) -> None:
    dso_file = tmp_path / "libcustom_rf.so"
    dso_bytes = b"\x7fELF-mock-plugin-bytes"
    dso_file.write_bytes(dso_bytes)
    dso_sha = _sha256(dso_bytes)

    binding = TensorRTPluginBinding(
        custom_call_target="rf_bvh_trace",
        dso_path=dso_file,
        dso_sha256=dso_sha,
        plugin_name="RfBvhTracePlugin",
        plugin_namespace="phydrax",
        creator_func="create_rf_bvh_plugin",
        creator_params={"max_bounces": 3, "tol": 1e-4},
        backend_config_key="mode=coherent",
    )
    binding.verify_dso_file()
    assert binding.creator_params_dict() == {"max_bounces": 3, "tol": 1e-4}
    restored_binding = TensorRTPluginBinding.from_dict(
        json.loads(json.dumps(binding.to_dict()))
    )
    assert restored_binding == binding

    policy = TensorRTExportPolicy(
        strongly_typed=True,
        builder_opt_level=2,
        allow_fp16=True,
        allow_bf16=False,
        workspace_limit_bytes=1024 * 1024,
        complex_boundary="split-real-imag",
        plugin_bindings=(binding,),
        target_sm_arch="sm_90a",
    )
    assert "float32" in policy.allowed_dtypes()
    assert "float16" in policy.allowed_dtypes()
    assert "bfloat16" not in policy.allowed_dtypes()
    assert "float64" not in policy.allowed_dtypes()
    assert "int64" not in policy.allowed_dtypes()
    assert policy.plugin_digests() == ((str(dso_file), dso_sha),)

    # Validation refusals.
    with pytest.raises(ValueError, match="SHA-256"):
        TensorRTPluginBinding(
            custom_call_target="op",
            dso_path=dso_file,
            dso_sha256="not-a-sha",
            plugin_name="P",
        )
    with pytest.raises(ValueError, match=r"\[0, 5\]"):
        TensorRTExportPolicy(builder_opt_level=6)
    with pytest.raises(ValueError, match="positive"):
        TensorRTExportPolicy(workspace_limit_bytes=0)
    with pytest.raises(ValueError, match="SM architecture"):
        TensorRTExportPolicy(target_sm_arch="hopper")
    with pytest.raises(ValueError, match="expected one of"):
        TensorRTExportPolicy(complex_boundary="invalid")  # ty: ignore[invalid-argument-type]


def test_tensorrt_manifest_canonical_round_trip_and_binding_identity() -> None:
    manifest = _fixture_manifest()
    payload = manifest.to_dict()
    # Zero schema-version fields permitted by Phydrax policy.
    assert not any("schema" in key or "version" == key for key in payload)
    restored = TensorRTArtifactManifest.from_dict(json.loads(json.dumps(payload)))
    assert restored == manifest

    binding = manifest.binding_identity()
    assert binding.semantic_id
    assert binding.numeric_revision_id
    assert binding.executable_signature_id

    forged = dict(payload)
    forged["extra_field"] = 123
    with pytest.raises(ValueError, match="not canonical"):
        TensorRTArtifactManifest.from_dict(forged)


def test_prepare_tensorrt_mlir_refuses_fp64_int64_and_complex128() -> None:
    def scale(x: jax.Array) -> jax.Array:
        return x * jnp.asarray(2.0, dtype=x.dtype)

    # float64 input explicitly refused.
    with pytest.raises(ValueError, match=r"float64.*silent narrowing"):
        prepare_tensorrt_mlir(scale, inputs=(jnp.ones((4,), dtype=jnp.float64),))

    # int64 input explicitly refused.
    with pytest.raises(ValueError, match=r"int64.*silent narrowing"):
        prepare_tensorrt_mlir(
            lambda idx: idx + jnp.asarray(1, dtype=jnp.int64),
            inputs=(jnp.arange(4, dtype=jnp.int64),),
        )

    # complex128 splits into float64 components and is explicitly refused.
    with pytest.raises(ValueError, match=r"float64.*silent narrowing"):
        prepare_tensorrt_mlir(scale, inputs=(jnp.ones((4,), dtype=jnp.complex128),))

    # complex64 is admitted under split-real-imag and refused under refuse.
    prepared = prepare_tensorrt_mlir(
        lambda z: z * jnp.asarray(1.0 + 2.0j, dtype=jnp.complex64),
        inputs=(jnp.ones((4,), dtype=jnp.complex64),),
        policy=TensorRTExportPolicy(complex_boundary="split-real-imag"),
    )
    assert prepared.precision_envelope.admitted is True
    assert prepared.complex_boundary.has_complex_inputs is True
    assert prepared.complex_boundary.has_complex_outputs is True

    with pytest.raises(ValueError, match="refuse"):
        prepare_tensorrt_mlir(
            lambda z: z * jnp.asarray(1.0 + 2.0j, dtype=jnp.complex64),
            inputs=(jnp.ones((4,), dtype=jnp.complex64),),
            policy=TensorRTExportPolicy(complex_boundary="refuse"),
        )

    # Hidden internal complex64 is also refused under complex_boundary="refuse",
    # and hidden internal float64 is refused under complex_boundary="split-real-imag".
    with pytest.raises(ValueError, match="complex64"):
        prepare_tensorrt_mlir(
            lambda x: jnp.real(x.astype(jnp.complex64) * jnp.complex64(1.0 + 1.0j)),
            inputs=(jnp.ones((4,), dtype=jnp.float32),),
            policy=TensorRTExportPolicy(complex_boundary="refuse"),
        )
    with pytest.raises(ValueError, match="float64"):
        prepare_tensorrt_mlir(
            lambda x: (x.astype(jnp.float64) * jnp.float64(2.0)).astype(jnp.float32),
            inputs=(jnp.ones((4,), dtype=jnp.float32),),
            policy=TensorRTExportPolicy(complex_boundary="split-real-imag"),
        )


def test_load_tensorrt_refuses_tampered_manifest_engine_plugin_sm_and_cpu(
    tmp_path: Path,
) -> None:
    dso_file = tmp_path / "libplugin.so"
    dso_bytes = b"trusted-plugin-binary"
    dso_file.write_bytes(dso_bytes)
    dso_sha = _sha256(dso_bytes)

    engine_bytes = b"serialized-tensorrt-plan-v0"
    manifest = _fixture_manifest(
        engine_bytes=engine_bytes,
        sm_arch="sm_89",
        plugin_digests=((str(dso_file), dso_sha),),
    )
    bundle, manifest_pin = _write_bundle(tmp_path, manifest, engine_bytes)

    # 1) Malformed pin refused.
    with pytest.raises(ValueError, match="SHA-256"):
        load_tensorrt(bundle, trusted_manifest_sha256="short")

    # 2) Wrong manifest pin -> PermissionError.
    with pytest.raises(PermissionError, match="trusted pin"):
        load_tensorrt(bundle, trusted_manifest_sha256="0" * 64)

    # 3) Tampered engine bytes -> ValueError checksum mismatch.
    (bundle / manifest.engine_file).write_bytes(b"corrupted-engine-bytes")
    with pytest.raises(ValueError, match="engine checksum mismatch"):
        load_tensorrt(bundle, trusted_manifest_sha256=manifest_pin)
    (bundle / manifest.engine_file).write_bytes(engine_bytes)

    # 4) Tampered plugin DSO -> ValueError BEFORE TensorRT runtime is touched.
    dso_file.write_bytes(b"tampered-plugin-binary")
    with pytest.raises(ValueError, match="DSO SHA-256 mismatch"):
        load_tensorrt(bundle, trusted_manifest_sha256=manifest_pin)
    dso_file.write_bytes(dso_bytes)

    # 5) SM architecture mismatch -> ValueError.
    with pytest.raises(ValueError, match="SM architecture mismatch"):
        load_tensorrt(
            bundle,
            trusted_manifest_sha256=manifest_pin,
            expected_sm_arch="sm_90",
        )

    # 6) CPU architecture mismatch -> ValueError.
    wrong_cpu_dir = tmp_path / "wrong_cpu"
    wrong_cpu_dir.mkdir()
    wrong_cpu_manifest = _fixture_manifest(
        engine_bytes=engine_bytes,
        sm_arch="sm_89",
        cpu_arch="riscv64_invalid_host",
    )
    wrong_cpu_bundle, wrong_cpu_pin = _write_bundle(
        wrong_cpu_dir, wrong_cpu_manifest, engine_bytes
    )
    with pytest.raises(ValueError, match="CPU architecture mismatch"):
        load_tensorrt(wrong_cpu_bundle, trusted_manifest_sha256=wrong_cpu_pin)

    # 7) Extra file in bundle -> ValueError.
    (bundle / "rogue.bin").write_bytes(b"sneaky")
    with pytest.raises(ValueError, match="inventory|exceeds"):
        load_tensorrt(bundle, trusted_manifest_sha256=manifest_pin)
    (bundle / "rogue.bin").unlink()

    # 8) When all checks pass and phydrax[tensorrt] is absent, fail closed cleanly.
    if not tensorrt_availability().available:
        with pytest.raises(BackendUnavailableError, match="tensorrt"):
            load_tensorrt(
                bundle,
                trusted_manifest_sha256=manifest_pin,
                expected_sm_arch="sm_89",
            )


def test_save_tensorrt_fails_closed_when_provider_absent(tmp_path: Path) -> None:
    if tensorrt_availability().available:
        pytest.skip("TensorRT provider is installed on this host.")
    with pytest.raises(BackendUnavailableError, match="tensorrt"):
        save_tensorrt(
            lambda x: x + jnp.asarray(1.0, dtype=x.dtype),
            tmp_path / "model.phxtrt",
            inputs=(jnp.ones((4,), dtype=jnp.float32),),
        )
    assert not (tmp_path / "model.phxtrt").exists()


def test_tensorrt_end_to_end_mocked_publication_complex64_and_pipeline_integration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def complex_rotator(iq: jax.Array, phase: jax.Array) -> jax.Array:
        rot = jnp.cos(phase) + jnp.complex64(1j) * jnp.sin(phase)
        return iq * rot

    iq = jnp.asarray(
        [1.0 - 0.5j, -2.0 + 1.5j, 0.25 + 0.75j, 0.0 - 1.0j], dtype=jnp.complex64
    )
    phase = jnp.asarray(0.4, dtype=jnp.float32)

    fake_engine = b"mock-compiled-trt-engine-for-complex-rotator"
    captured_streams: list[Any] = []

    def fake_compile(prepared: Any, /) -> tuple[bytes, str, str, str | None]:
        assert prepared.precision_envelope.admitted is True
        assert prepared.complex_boundary.has_complex_inputs is True
        return fake_engine, "sm_90", "10.8.0", "0.5.0"

    def fake_deserialize(
        manifest: TensorRTArtifactManifest, engine_bytes: bytes, /
    ) -> tuple[Any, Any]:
        assert engine_bytes == fake_engine

        def runner(lowered: Any) -> tuple[np.ndarray, ...]:
            re_in, im_in, ph = lowered
            c = np.cos(ph, dtype=np.float32)
            s = np.sin(ph, dtype=np.float32)
            re_out = (re_in * c - im_in * s).astype(np.float32)
            im_out = (re_in * s + im_in * c).astype(np.float32)
            return (re_out, im_out)

        def capturer(stream: Any) -> dict[str, Any]:
            captured_streams.append(stream)
            return {"captured_stream": stream, "engine_sha256": manifest.engine_sha256}

        return runner, capturer

    monkeypatch.setattr(trt_mod, "_compile_mlir_tensorrt", fake_compile)
    monkeypatch.setattr(trt_mod, "_deserialize_tensorrt_engine", fake_deserialize)

    destination = tmp_path / "rotator.phxtrt"
    result = save_tensorrt(
        complex_rotator,
        destination,
        inputs=(iq, phase),
        input_names=("iq", "phase"),
        output_names=("rotated",),
        policy=TensorRTExportPolicy(
            strongly_typed=True,
            builder_opt_level=3,
            target_sm_arch="sm_90",
        ),
        validate=True,
        domain_contract={"domain": "rf-front-end", "op": "phase-rotate"},
    )
    assert result.manifest.validation_ok is True
    assert result.manifest.sm_arch == "sm_90"
    assert result.manifest.complex_boundary.mode == "split-real-imag"

    executable = load_tensorrt(
        destination,
        trusted_manifest_sha256=result.manifest_sha256,
        expected_sm_arch="sm_90",
    )
    assert isinstance(executable, TensorRTExecutable)
    assert executable.capabilities.tier == "compiled-inference"
    assert executable.capabilities.host_only is False
    assert executable.capabilities.jit is False

    # Execute & verify parity with JAX primal.
    actual = executable.execute((np.asarray(iq), np.asarray(phase)))
    expected = np.asarray(complex_rotator(iq, phase))
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.dtype(np.complex64)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    # Calling inside jax.jit must fail closed with TypeError.
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.jit(lambda x: executable.execute((x, np.asarray(phase))))(iq)

    # Child-graph capture hook integration.
    capture_receipt = executable.capture_child_graph(0xCAFE)
    assert capture_receipt["captured_stream"] == 0xCAFE
    assert captured_streams == [0xCAFE]
    with pytest.raises(ValueError, match="non-None"):
        executable.capture_child_graph(None)

    # Wave 3 CompiledPipelinePlan & BufferAddressContract zero-copy negotiation!
    upstream_contract = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=False,
        alignment_bytes=256,
        memory_space="device",
    )
    assert (
        negotiate_port_copy_mode(upstream_contract, executable.address_contract)
        == "zero-copy"
    )
    producer = PipelineStageSpec(
        "prepare_iq",
        output_contract=upstream_contract,
        fn=lambda x, _: x,
    )
    trt_stage = executable.to_pipeline_stage("trt_rotate", estimated_latency_ns=5_000)
    plan = CompiledPipelinePlan.sequential("rf_pipe", (producer, trt_stage))
    prepared = prepare_compiled_pipeline(plan)
    assert prepared.zero_copy_edge_count == 1
    outputs, evidence = execute_compiled_pipeline(
        prepared,
        {"prepare_iq": (np.asarray(iq), np.asarray(phase))},
    )
    assert evidence.status == "ok"
    np.testing.assert_allclose(outputs["trt_rotate"], expected, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(
    not tensorrt_availability().available,
    reason="Optional phydrax[tensorrt] provider is not installed or no CUDA device.",
)
def test_tensorrt_live_compile_and_execute_parity(tmp_path: Path) -> None:
    def affine(x: jax.Array) -> jax.Array:
        return jnp.tanh(
            x * jnp.asarray(1.5, dtype=jnp.float32) + jnp.asarray(0.25, dtype=jnp.float32)
        )

    x = jnp.asarray([0.1, -0.4, 0.8, -1.2], dtype=jnp.float32)
    result = phx.export.save_tensorrt(
        affine,
        tmp_path / "live.phxtrt",
        inputs=(x,),
        validate=True,
    )
    loaded = phx.export.load_tensorrt(
        result.path,
        trusted_manifest_sha256=result.manifest_sha256,
        expected_sm_arch=result.manifest.sm_arch,
    )
    out = loaded.execute((np.asarray(x),))
    np.testing.assert_allclose(out, np.asarray(affine(x)), rtol=1e-2, atol=1e-3)
