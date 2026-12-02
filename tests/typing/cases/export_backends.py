"""Static typing contract for Wave 7 StableHLO AST, GPU-IREE, and MLIR-TensorRT export."""

from __future__ import annotations

from pathlib import Path
from typing import assert_type

import jax
import jax.numpy as jnp

from phydrax._identity import ArtifactBindingIdentity
from phydrax._model._component import ExecutionCapabilities
from phydrax.export import (
    admit_export_dtypes,
    ComplexBoundaryAdapter,
    ComplexBoundaryMetadata,
    ComplexBoundaryMode,
    export_stablehlo_module,
    ExportTensorSpec,
    IREEExportPolicy,
    IREERuntimeDriver,
    IREETargetBackend,
    load_tensorrt,
    PrecisionEvidenceEnvelope,
    prepare_tensorrt_mlir,
    PreparedTensorRTProgram,
    rewrite_custom_calls_to_opaque_plugins,
    save_tensorrt,
    TensorRTArtifactManifest,
    TensorRTExecutable,
    TensorRTExportPolicy,
    TensorRTExportResult,
    TensorRTPluginBinding,
    wrap_complex_boundary,
)


def positive_contracts(path: Path, manifest: TensorRTArtifactManifest) -> None:
    backend: IREETargetBackend = "cuda"
    driver: IREERuntimeDriver = "cuda"
    iree_policy = IREEExportPolicy(target_backend=backend, runtime_driver=driver)
    assert_type(iree_policy.target_backend, IREETargetBackend)
    assert_type(iree_policy.runtime_driver, IREERuntimeDriver)
    assert_type(iree_policy.execution_capabilities, ExecutionCapabilities)

    mode: ComplexBoundaryMode = "split-real-imag"
    fn = lambda x: x + jnp.asarray(1.0, dtype=jnp.float32)
    x = jnp.ones((4,), dtype=jnp.float32)

    exported = export_stablehlo_module(fn, (x,))
    assert_type(exported, jax.export.Exported)

    adapter = wrap_complex_boundary(fn, (x,), mode)
    assert_type(adapter, ComplexBoundaryAdapter)
    assert_type(adapter.metadata, ComplexBoundaryMetadata)

    spec = ExportTensorSpec("x", (4,), jnp.float32, role="input")
    envelope = admit_export_dtypes((spec,), ("float32",), target_name="tensorrt")
    assert_type(envelope, PrecisionEvidenceEnvelope)

    binding = TensorRTPluginBinding(
        custom_call_target="rf_op",
        dso_path="/tmp/libop.so",
        dso_sha256="a" * 64,
        plugin_name="RfOpPlugin",
    )
    rewritten = rewrite_custom_calls_to_opaque_plugins(exported.mlir_module(), (binding,))
    assert_type(rewritten, str)

    trt_policy = TensorRTExportPolicy(
        strongly_typed=True,
        builder_opt_level=2,
        complex_boundary=mode,
        plugin_bindings=(binding,),
        target_sm_arch="sm_90",
    )
    prepared = prepare_tensorrt_mlir(fn, inputs=(x,), policy=trt_policy)
    assert_type(prepared, PreparedTensorRTProgram)

    result = save_tensorrt(fn, path, inputs=(x,), policy=trt_policy)
    assert_type(result, TensorRTExportResult)

    loaded = load_tensorrt(path, trusted_manifest_sha256="0" * 64)
    assert_type(loaded, TensorRTExecutable)
    assert_type(manifest.binding_identity(), ArtifactBindingIdentity)


def negative_contracts(path: Path) -> None:
    x = jnp.ones((4,), dtype=jnp.float32)
    fn = lambda v: v

    IREEExportPolicy(target_backend="tpu")  # ty: ignore[invalid-argument-type]
    IREEExportPolicy(runtime_driver="rocm-bad")  # ty: ignore[invalid-argument-type]
    wrap_complex_boundary(fn, (x,), "drop-imag")  # ty: ignore[invalid-argument-type]
    ExportTensorSpec("x", (4,), jnp.float32, role="unknown")  # ty: ignore[invalid-argument-type]
    TensorRTExportPolicy(complex_boundary="cast-real")  # ty: ignore[invalid-argument-type]
    prepare_tensorrt_mlir(fn, inputs=(x,), policy="not-a-policy")  # ty: ignore[invalid-argument-type]
    save_tensorrt(fn, path, inputs=(x,), policy="not-a-policy")  # ty: ignore[invalid-argument-type]
