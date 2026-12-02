#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional MLIR-TensorRT compiled inference export backend.

Compiles deterministic JAX inference boundaries to pinned MLIR-TensorRT
executor bundles. A serialized executor is not a standalone TensorRT plan:
it can contain TensorRT engines, CUDA kernels and host code. The Phydrax
adapter takes and returns host arrays and does not expose CUDA graph capture.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, assert_never, final

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from phydrax.domain import DomainFunction

from .._document_resource import decode_json_resource
from .._execution_pipeline import PipelineStageSpec
from .._execution_plan import BufferAddressContract
from .._external_resource import bounded_resource_from_bytes, ResourceLimits
from .._fingerprint import canonical_fingerprint
from .._host_io import open_regular_file
from .._identity import (
    ArtifactBindingIdentity,
    ExecutableSignature,
    NumericRevision,
    SemanticProvenance,
)
from .._jax_context import inside_jax_transformation
from .._model._component import ExecutionCapabilities
from .._publication import publish_resource_set, ResourceSetPublicationReceipt
from .._resource_set import open_bounded_resource_set, ResourceSetLimits
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..backends._availability import (
    distribution_versions,
    import_backend_module,
    probe_backend,
)
from ..backends._types import BackendAvailability, BackendCapabilities
from ..typing import checked, parse
from ._inference import make_inference_export_callable
from ._stablehlo_mlir import (
    _normalize_export_input,
    admit_export_dtypes,
    canonical_dtype_name,
    canonical_json_bytes,
    collect_mlir_tensor_specs,
    ComplexBoundaryMetadata,
    ComplexBoundaryMode,
    ComplexBoundarySlot,
    export_stablehlo_module,
    ExportTensorSpec,
    PrecisionEvidenceEnvelope,
    rewrite_custom_calls_to_opaque_plugins,
    wrap_complex_boundary,
)


_TENSORRT_ARTIFACT_FORMAT = "phydrax-mlir-tensorrt-executable"
_MLIR_TENSORRT_VERSION = "0.4.9.dev20260218+cuda13.trt1013"
_TENSORRT_VERSION = "10.13.3.9.post1"
_PROVIDER_REQUIREMENT = "install phydrax[tensorrt] and provide a CUDA 13-capable driver"
_PROVIDER_DISTRIBUTIONS = (
    "mlir-tensorrt-compiler",
    "mlir-tensorrt-runtime",
    "tensorrt-cu13-libs",
)
_PROVIDER_MODULES = ("mlir_tensorrt.compiler.api", "mlir_tensorrt.runtime.api")
_SCALAR_CODES = {
    "bool": "i1",
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "int8": "i8",
    "int32": "i32",
    "uint8": "ui8",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SM_ARCH_RE = re.compile(r"^sm_[0-9]{2,3}$")
_BASE_TENSORRT_DTYPES: tuple[str, ...] = (
    "bool",
    "float32",
    "int8",
    "int32",
    "uint8",
)


TENSORRT_CAPABILITIES = BackendCapabilities(
    backend="tensorrt",
    problem_kinds=("compiled-inference",),
    execution="device",
    host_only=False,
    supports_matrix_free=False,
    supports_assembled=False,
    coordinate_dtypes=("float16", "bfloat16", "float32", "complex64"),
)


def _cuda_sm_arch() -> str:
    """Read the provider's CUDA device zero, independently of JAX placement."""
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    major = ctypes.c_int()
    minor = ctypes.c_int()
    for name, args in (
        ("cuInit", (0,)),
        ("cuDeviceGet", (ctypes.byref(device), 0)),
        ("cuDeviceGetAttribute", (ctypes.byref(major), 75, device)),
        ("cuDeviceGetAttribute", (ctypes.byref(minor), 76, device)),
    ):
        status = getattr(driver, name)(*args)
        if status != 0:
            raise RuntimeError(f"CUDA {name} failed with error {status}.")
    return f"sm_{major.value}{minor.value}"


def _load_provider_library(distribution: str, soname: str, /) -> None:
    package = importlib.metadata.distribution(distribution)
    library = next((file for file in package.files or () if file.name == soname), None)
    if library is None:
        raise RuntimeError(f"The {distribution} distribution contains no {soname}.")
    ctypes.CDLL(str(package.locate_file(library)), mode=ctypes.RTLD_GLOBAL)


def tensorrt_availability() -> BackendAvailability:
    """Probe the matched compiler, runtime, TensorRT libraries and CUDA device."""
    distributions = (*_PROVIDER_DISTRIBUTIONS, "apache-tvm-ffi", "nvidia-cuda-runtime")
    versions = distribution_versions(distributions)
    found = dict(versions)
    if sys.platform != "linux" or platform.machine().lower() not in ("aarch64", "x86_64"):
        reason = "NVIDIA's pinned MLIR-TensorRT wheels require Linux x86_64 or aarch64."
    elif tuple(found.get(name) for name in _PROVIDER_DISTRIBUTIONS) != (
        _MLIR_TENSORRT_VERSION,
        _MLIR_TENSORRT_VERSION,
        _TENSORRT_VERSION,
    ):
        reason = (
            f"requires matched MLIR-TensorRT {_MLIR_TENSORRT_VERSION} compiler/runtime "
            f"and TensorRT CUDA 13 libraries {_TENSORRT_VERSION}; found {found}."
        )
    else:
        try:
            _load_provider_library("apache-tvm-ffi", "libtvm_ffi.so")
            _load_provider_library("nvidia-cuda-runtime", "libcudart.so.13")
            _load_provider_library("tensorrt-cu13-libs", "libnvinfer.so.10")
            _cuda_sm_arch()
        except (ImportError, OSError, RuntimeError) as error:
            reason = str(error)
        else:
            for module in _PROVIDER_MODULES:
                availability = probe_backend(
                    TENSORRT_CAPABILITIES,
                    module=module,
                    requirement=_PROVIDER_REQUIREMENT,
                    distributions=distributions,
                )
                if not availability.available:
                    return availability
            return availability
    return BackendAvailability(
        capabilities=TENSORRT_CAPABILITIES,
        available=False,
        requirement=_PROVIDER_REQUIREMENT,
        reason=reason,
        versions=versions,
    )


def import_tensorrt() -> tuple[ModuleType, ModuleType]:
    """Import the admitted NVIDIA compiler and executor Python APIs."""
    availability = tensorrt_availability()
    compiler, runtime = _PROVIDER_MODULES
    return (
        import_backend_module(availability, "compiled-inference", compiler),
        import_backend_module(availability, "compiled-inference", runtime),
    )


@contextmanager
def _snapshot_plugin_dsos(
    digests: Sequence[tuple[str, str]], /
) -> Generator[dict[str, str], None, None]:
    """Bind each DSO digest to the private bytes that the native loader reads."""
    if not digests:
        yield {}
        return
    with tempfile.TemporaryDirectory(prefix="phydrax-tensorrt-") as directory:
        snapshots = {}
        for index, (path, expected) in enumerate(digests):
            snapshot = Path(directory) / f"plugin-{index}.so"
            digest = hashlib.sha256()
            with open_regular_file(path) as source, snapshot.open("xb") as output:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"TensorRT plugin DSO SHA-256 mismatch for {path!r}.")
            snapshots[path] = str(snapshot)
        yield snapshots


def _sha256_bytes(value: bytes, /) -> str:
    return hashlib.sha256(value).hexdigest()


def _validate_sha256(value: Any, name: str, /) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a 64-character lowercase SHA-256 hex digest.")
    return value


def _validate_sm_arch(value: Any, name: str, /) -> str:
    if not isinstance(value, str) or _SM_ARCH_RE.fullmatch(value) is None:
        raise ValueError(
            f"{name} must be a canonical CUDA SM architecture (e.g. 'sm_89', 'sm_90'); "
            f"got {value!r}."
        )
    return value


def _validate_nonempty_str(value: Any, name: str, /) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes.")
    return value.strip()


def _freeze_creator_value(value: Any, path: str, /) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite.")
        return value
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError(f"{path} cannot contain NUL bytes.")
        return value
    if isinstance(value, Mapping):
        entries: list[tuple[str, Any]] = []
        for raw_key, raw_item in value.items():
            key = _validate_nonempty_str(raw_key, f"{path} key")
            entries.append((key, _freeze_creator_value(raw_item, f"{path}.{key}")))
        entries.sort(key=lambda pair: pair[0])
        return tuple(entries)
    if isinstance(value, (tuple, list)):
        return tuple(
            _freeze_creator_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"Unsupported TensorRT plugin creator_params type at {path}: "
        f"{type(value).__name__}."
    )


def _thaw_creator_value(value: Any, /) -> Any:
    if isinstance(value, tuple):
        if value and all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in value
        ):
            return {key: _thaw_creator_value(item) for key, item in value}
        return [_thaw_creator_value(item) for item in value]
    return value


def _normalize_creator_params(
    creator_params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
    /,
) -> tuple[tuple[str, Any], ...]:
    if creator_params is None:
        return ()
    if isinstance(creator_params, Mapping):
        raw_items = tuple(creator_params.items())
    else:
        raw_items = tuple(creator_params)
    entries: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for pair in raw_items:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(
                "creator_params must be a mapping or sequence of (name, value) pairs."
            )
        key = _validate_nonempty_str(pair[0], "creator_params key")
        if key in seen:
            raise ValueError(f"Duplicate creator_params key {key!r}.")
        seen.add(key)
        entries.append((key, _freeze_creator_value(pair[1], f"creator_params[{key!r}]")))
    entries.sort(key=lambda item: item[0])
    return tuple(entries)


def _verify_file_sha256(path_str: str, expected_sha256: str, label: str, /) -> None:
    resolved = Path(path_str).expanduser()
    if not resolved.exists():
        raise ValueError(f"{label} DSO file does not exist: {path_str!r}.")
    try:
        with open_regular_file(resolved) as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
    except (OSError, ValueError) as error:
        raise ValueError(f"{label} DSO file cannot be opened safely: {error}") from error
    if observed != expected_sha256:
        raise ValueError(
            f"{label} DSO SHA-256 mismatch for {path_str!r}: "
            f"expected {expected_sha256}, observed {observed}."
        )


@final
class TensorRTPluginBinding(StrictModule, NonTrainableState):
    """Cryptographically pinned mapping from ``stablehlo.custom_call`` to a TRT plugin."""

    custom_call_target: str = eqx.field(static=True)
    dso_path: str = eqx.field(static=True)
    dso_sha256: str = eqx.field(static=True)
    plugin_name: str = eqx.field(static=True)
    plugin_version: str = eqx.field(static=True)
    plugin_namespace: str = eqx.field(static=True)
    creator_func: str = eqx.field(static=True)
    creator_params: tuple[tuple[str, Any], ...] = eqx.field(static=True)
    backend_config_key: str | None = eqx.field(static=True)
    binding_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        custom_call_target: str,
        dso_path: str | Path,
        dso_sha256: str,
        plugin_name: str,
        plugin_version: str = "1",
        plugin_namespace: str = "",
        creator_func: str = "getPluginCreator",
        creator_params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        backend_config_key: str | None = None,
    ) -> None:
        target = _validate_nonempty_str(custom_call_target, "custom_call_target")
        dso = str(
            Path(_validate_nonempty_str(str(dso_path), "dso_path"))
            .expanduser()
            .absolute()
        )
        sha = _validate_sha256(dso_sha256, "dso_sha256")
        name = _validate_nonempty_str(plugin_name, "plugin_name")
        version = _validate_nonempty_str(plugin_version, "plugin_version")
        if not isinstance(plugin_namespace, str) or "\x00" in plugin_namespace:
            raise ValueError("plugin_namespace must be a string without NUL bytes.")
        creator = _validate_nonempty_str(creator_func, "creator_func")
        params = _normalize_creator_params(creator_params)
        key = (
            None
            if backend_config_key is None
            else _validate_nonempty_str(backend_config_key, "backend_config_key")
        )
        self.custom_call_target = target
        self.dso_path = dso
        self.dso_sha256 = sha
        self.plugin_name = name
        self.plugin_version = version
        self.plugin_namespace = plugin_namespace
        self.creator_func = creator
        self.creator_params = params
        self.backend_config_key = key
        self.binding_id = canonical_fingerprint(self.to_dict())

    def creator_params_dict(self) -> dict[str, Any]:
        return {key: _thaw_creator_value(value) for key, value in self.creator_params}

    def verify_dso_file(self) -> None:
        """Verify that ``dso_path`` is a regular file matching ``dso_sha256``."""
        _verify_file_sha256(
            self.dso_path,
            self.dso_sha256,
            f"TensorRT plugin {self.plugin_name!r}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "custom_call_target": self.custom_call_target,
            "dso_path": self.dso_path,
            "dso_sha256": self.dso_sha256,
            "plugin_name": self.plugin_name,
            "plugin_version": self.plugin_version,
            "plugin_namespace": self.plugin_namespace,
            "creator_func": self.creator_func,
            "creator_params": self.creator_params_dict(),
            "backend_config_key": self.backend_config_key,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> TensorRTPluginBinding:
        expected = {
            "custom_call_target",
            "dso_path",
            "dso_sha256",
            "plugin_version",
            "plugin_name",
            "plugin_namespace",
            "creator_func",
            "creator_params",
            "backend_config_key",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "TensorRTPluginBinding fields are not canonical; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        return cls(
            custom_call_target=str(value["custom_call_target"]),
            dso_path=str(value["dso_path"]),
            dso_sha256=str(value["dso_sha256"]),
            plugin_name=str(value["plugin_name"]),
            plugin_version=str(value["plugin_version"]),
            plugin_namespace=str(value["plugin_namespace"]),
            creator_func=str(value["creator_func"]),
            creator_params=value["creator_params"],
            backend_config_key=(
                None
                if value["backend_config_key"] is None
                else str(value["backend_config_key"])
            ),
        )


def _validate_plugin_binding_set(
    bindings: Sequence[TensorRTPluginBinding], /
) -> tuple[TensorRTPluginBinding, ...]:
    resolved = tuple(bindings)
    if any(not isinstance(item, TensorRTPluginBinding) for item in resolved):
        raise TypeError("plugin_bindings must contain TensorRTPluginBinding values.")
    seen_pairs: set[tuple[str, str | None]] = set()
    by_target: dict[str, list[str | None]] = {}
    dso_digests: dict[str, str] = {}
    for binding in resolved:
        pair = (binding.custom_call_target, binding.backend_config_key)
        if pair in seen_pairs:
            raise ValueError(
                f"Duplicate TensorRTPluginBinding for target={pair[0]!r}, "
                f"backend_config_key={pair[1]!r}."
            )
        seen_pairs.add(pair)
        by_target.setdefault(binding.custom_call_target, []).append(
            binding.backend_config_key
        )
        prior_sha = dso_digests.get(binding.dso_path)
        if prior_sha is not None and prior_sha != binding.dso_sha256:
            raise ValueError(
                f"Conflicting dso_sha256 digests declared for {binding.dso_path!r}."
            )
        dso_digests[binding.dso_path] = binding.dso_sha256
    for target, keys in by_target.items():
        if any(k is None for k in keys) and any(k is not None for k in keys):
            raise ValueError(
                f"Ambiguous plugin_bindings for target {target!r}: cannot mix "
                "backend_config_key=None and keyed bindings."
            )
    return tuple(
        sorted(
            resolved,
            key=lambda item: (
                item.custom_call_target,
                "" if item.backend_config_key is None else item.backend_config_key,
                item.plugin_name,
            ),
        )
    )


@final
class TensorRTExportPolicy(StrictModule, NonTrainableState):
    """Static MLIR-TensorRT precision, optimization, complex, and plugin policy."""

    strongly_typed: bool = eqx.field(static=True)
    builder_opt_level: int = eqx.field(static=True)
    allow_fp16: bool = eqx.field(static=True)
    allow_bf16: bool = eqx.field(static=True)
    workspace_limit_bytes: int | None = eqx.field(static=True)
    complex_boundary: ComplexBoundaryMode = eqx.field(static=True)
    plugin_bindings: tuple[TensorRTPluginBinding, ...] = eqx.field(static=True)
    target_sm_arch: str | None = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        strongly_typed: bool = True,
        builder_opt_level: int = 0,
        allow_fp16: bool = True,
        allow_bf16: bool = True,
        workspace_limit_bytes: int | None = None,
        complex_boundary: ComplexBoundaryMode = "split-real-imag",
        plugin_bindings: Sequence[TensorRTPluginBinding] = (),
        target_sm_arch: str | None = None,
    ) -> None:
        if not isinstance(strongly_typed, bool):
            raise TypeError("strongly_typed must be a bool.")
        if not strongly_typed:
            raise ValueError(
                "TensorRT export requires strongly_typed=True to preserve dtypes."
            )
        if isinstance(builder_opt_level, bool) or not isinstance(builder_opt_level, int):
            raise TypeError("builder_opt_level must be an integer.")
        if not (0 <= builder_opt_level <= 5):
            raise ValueError(
                f"builder_opt_level must be in [0, 5]; got {builder_opt_level}."
            )
        if not isinstance(allow_fp16, bool):
            raise TypeError("allow_fp16 must be a bool.")
        if not isinstance(allow_bf16, bool):
            raise TypeError("allow_bf16 must be a bool.")
        if workspace_limit_bytes is not None:
            if isinstance(workspace_limit_bytes, bool) or not isinstance(
                workspace_limit_bytes, int
            ):
                raise TypeError("workspace_limit_bytes must be a positive int or None.")
            if workspace_limit_bytes <= 0:
                raise ValueError("workspace_limit_bytes must be positive.")
        parsed_complex = parse(complex_boundary, ComplexBoundaryMode, "complex_boundary")
        validated_bindings = _validate_plugin_binding_set(plugin_bindings)
        sm_arch = (
            None
            if target_sm_arch is None
            else _validate_sm_arch(target_sm_arch, "target_sm_arch")
        )
        self.strongly_typed = strongly_typed
        self.builder_opt_level = builder_opt_level
        self.allow_fp16 = allow_fp16
        self.allow_bf16 = allow_bf16
        self.workspace_limit_bytes = workspace_limit_bytes
        self.complex_boundary = parsed_complex
        self.plugin_bindings = validated_bindings
        self.target_sm_arch = sm_arch
        self.policy_id = canonical_fingerprint(
            {
                "kind": "tensorrt-export-policy",
                "strongly_typed": strongly_typed,
                "builder_opt_level": builder_opt_level,
                "allow_fp16": allow_fp16,
                "allow_bf16": allow_bf16,
                "workspace_limit_bytes": workspace_limit_bytes,
                "complex_boundary": parsed_complex,
                "plugin_bindings": [binding.binding_id for binding in validated_bindings],
                "target_sm_arch": sm_arch,
            }
        )

    def allowed_dtypes(self) -> tuple[str, ...]:
        """Exact lowered dtypes admitted by TensorRT under this policy (never fp64/i64)."""
        dtypes = list(_BASE_TENSORRT_DTYPES)
        if self.allow_fp16:
            dtypes.append("float16")
        if self.allow_bf16:
            dtypes.append("bfloat16")
        return tuple(sorted(dtypes))

    def plugin_digests(self) -> tuple[tuple[str, str], ...]:
        """Canonical sorted ``(dso_path, dso_sha256)`` pairs across all bindings."""
        unique = {
            binding.dso_path: binding.dso_sha256 for binding in self.plugin_bindings
        }
        return tuple(sorted(unique.items()))


@final
class PreparedTensorRTProgram(StrictModule, NonTrainableState):
    """Host-portable lowered, dtype-admitted, plugin-rewritten MLIR program for TRT."""

    mlir_text: str = eqx.field(static=True)
    function_name: str = eqx.field(static=True)
    input_signature: tuple[tuple[str, tuple[int, ...], str], ...] = eqx.field(static=True)
    output_signature: tuple[tuple[str, tuple[int, ...], str], ...] = eqx.field(
        static=True
    )
    complex_boundary: ComplexBoundaryMetadata
    precision_envelope: PrecisionEvidenceEnvelope
    policy: TensorRTExportPolicy
    program_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        mlir_text: str,
        function_name: str,
        input_signature: tuple[tuple[str, tuple[int, ...], str], ...],
        output_signature: tuple[tuple[str, tuple[int, ...], str], ...],
        complex_boundary: ComplexBoundaryMetadata,
        precision_envelope: PrecisionEvidenceEnvelope,
        policy: TensorRTExportPolicy,
    ) -> None:
        text = _validate_nonempty_str(mlir_text, "mlir_text")
        fn_name = _validate_nonempty_str(function_name, "function_name")
        self.mlir_text = text
        self.function_name = fn_name
        self.input_signature = input_signature
        self.output_signature = output_signature
        self.complex_boundary = complex_boundary
        self.precision_envelope = precision_envelope
        self.policy = policy
        self.program_id = canonical_fingerprint(
            {
                "kind": "prepared-tensorrt-program",
                "mlir_sha256": _sha256_bytes(text.encode("utf-8")),
                "function_name": fn_name,
                "complex_boundary": complex_boundary.metadata_id,
                "precision_envelope": precision_envelope.envelope_id,
                "policy": policy.policy_id,
            }
        )


def _normalize_signature_entries(
    entries: Sequence[Any],
    role: str,
    /,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    normalized: list[tuple[str, tuple[int, ...], str]] = []
    seen_names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            raise TypeError(
                f"TensorRT manifest {role}_signature entries must be (name, shape, dtype)."
            )
        name = _validate_nonempty_str(entry[0], f"{role}_signature name")
        if name in seen_names:
            raise ValueError(f"Duplicate {role}_signature name {name!r}.")
        seen_names.add(name)
        raw_shape = entry[1]
        if not isinstance(raw_shape, (tuple, list)) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
            for dim in raw_shape
        ):
            raise ValueError(f"Invalid shape for {role}_signature {name!r}.")
        dtype = canonical_dtype_name(entry[2])
        normalized.append((name, tuple(raw_shape), dtype))
    if not normalized:
        raise ValueError(f"TensorRT manifest {role}_signature must be non-empty.")
    return tuple(normalized)


def _normalize_plugin_digests(entries: Sequence[Any], /) -> tuple[tuple[str, str], ...]:
    pairs: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise TypeError(
                "plugin_digests entries must be (dso_path, dso_sha256) pairs."
            )
        path = _validate_nonempty_str(entry[0], "plugin_digests dso_path")
        if not Path(path).is_absolute():
            raise ValueError("plugin_digests DSO paths must be absolute.")
        digest = _validate_sha256(entry[1], "plugin_digests dso_sha256")
        prior = pairs.get(path)
        if prior is not None and prior != digest:
            raise ValueError(f"Conflicting plugin_digests entries for {path!r}.")
        pairs[path] = digest
    return tuple(sorted(pairs.items()))


def _normalize_validation_errors(
    validation_ok: bool | None,
    abs_errors: Sequence[float] | None,
    rel_errors: Sequence[float] | None,
    output_count: int,
    /,
) -> tuple[bool | None, tuple[float, ...] | None, tuple[float, ...] | None]:
    if validation_ok is None:
        if abs_errors is not None or rel_errors is not None:
            raise ValueError(
                "TensorRT manifest validation errors require validation_ok to be set."
            )
        return None, None, None
    if not isinstance(validation_ok, bool):
        raise TypeError("validation_ok must be bool or None.")
    if abs_errors is None or rel_errors is None:
        raise ValueError(
            "TensorRT manifest requires maximum_absolute_errors and "
            "maximum_relative_errors when validation_ok is set."
        )
    abs_tuple = tuple(float(value) for value in abs_errors)
    rel_tuple = tuple(float(value) for value in rel_errors)
    if len(abs_tuple) != output_count or len(rel_tuple) != output_count:
        raise ValueError(
            "TensorRT manifest validation errors must describe every logical output."
        )
    if any(not math.isfinite(val) or val < 0.0 for val in (*abs_tuple, *rel_tuple)):
        raise ValueError(
            "TensorRT manifest validation errors must be finite and non-negative."
        )
    return validation_ok, abs_tuple, rel_tuple


@final
class TensorRTArtifactManifest(StrictModule, NonTrainableState):
    """Immutable, cryptographically bound TensorRT engine manifest."""

    format: str = eqx.field(static=True)
    artifact_id: str = eqx.field(static=True)
    engine_file: str = eqx.field(static=True)
    engine_sha256: str = eqx.field(static=True)
    sm_arch: str = eqx.field(static=True)
    cpu_arch: str = eqx.field(static=True)
    tensorrt_version: str = eqx.field(static=True)
    mlir_tensorrt_version: str | None = eqx.field(static=True)
    plugin_digests: tuple[tuple[str, str], ...] = eqx.field(static=True)
    input_signature: tuple[tuple[str, tuple[int, ...], str], ...] = eqx.field(static=True)
    output_signature: tuple[tuple[str, tuple[int, ...], str], ...] = eqx.field(
        static=True
    )
    complex_boundary: ComplexBoundaryMetadata
    precision_envelope: PrecisionEvidenceEnvelope
    strongly_typed: bool = eqx.field(static=True)
    builder_opt_level: int = eqx.field(static=True)
    function_name: str = eqx.field(static=True)
    validation_ok: bool | None = eqx.field(static=True)
    maximum_absolute_errors: tuple[float, ...] | None = eqx.field(static=True)
    maximum_relative_errors: tuple[float, ...] | None = eqx.field(static=True)
    domain_contract: str | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        format: str = _TENSORRT_ARTIFACT_FORMAT,
        artifact_id: str,
        engine_file: str,
        engine_sha256: str,
        sm_arch: str,
        cpu_arch: str,
        tensorrt_version: str,
        mlir_tensorrt_version: str | None = None,
        plugin_digests: Sequence[tuple[str, str]] = (),
        input_signature: Sequence[tuple[str, Sequence[int], str]],
        output_signature: Sequence[tuple[str, Sequence[int], str]],
        complex_boundary: ComplexBoundaryMetadata,
        precision_envelope: PrecisionEvidenceEnvelope,
        strongly_typed: bool = True,
        builder_opt_level: int = 0,
        function_name: str = "main",
        validation_ok: bool | None = None,
        maximum_absolute_errors: Sequence[float] | None = None,
        maximum_relative_errors: Sequence[float] | None = None,
        domain_contract: str | None = None,
    ) -> None:
        if format != _TENSORRT_ARTIFACT_FORMAT:
            raise ValueError(
                f"Artifact format must be {_TENSORRT_ARTIFACT_FORMAT!r}; got {format!r}."
            )
        aid = _validate_nonempty_str(artifact_id, "artifact_id")
        efile = _validate_nonempty_str(engine_file, "engine_file")
        if "/" in efile or "\\" in efile or not efile.endswith(".rtexe"):
            raise ValueError(f"Invalid MLIR-TensorRT executor filename {efile!r}.")
        esha = _validate_sha256(engine_sha256, "engine_sha256")
        sm = _validate_sm_arch(sm_arch, "sm_arch")
        cpu = _validate_nonempty_str(cpu_arch, "cpu_arch").lower()
        trt_ver = _validate_nonempty_str(tensorrt_version, "tensorrt_version")
        mlir_ver = (
            None
            if mlir_tensorrt_version is None
            else _validate_nonempty_str(mlir_tensorrt_version, "mlir_tensorrt_version")
        )
        digests = _normalize_plugin_digests(plugin_digests)
        in_sig = _normalize_signature_entries(input_signature, "input")
        out_sig = _normalize_signature_entries(output_signature, "output")
        for role, signature, slots in (
            ("input", in_sig, complex_boundary.input_slots),
            ("output", out_sig, complex_boundary.output_slots),
        ):
            if signature != tuple(
                (slot.logical_name, slot.shape, slot.logical_dtype) for slot in slots
            ):
                raise ValueError(
                    f"TensorRT {role} signature differs from its boundary metadata."
                )
        if any(
            slot.component_dtype not in precision_envelope.observed_dtypes
            for slot in (*complex_boundary.input_slots, *complex_boundary.output_slots)
        ):
            raise ValueError("TensorRT precision evidence omits a boundary dtype.")
        if not precision_envelope.admitted:
            raise ValueError(
                "TensorRTArtifactManifest requires an admitted PrecisionEvidenceEnvelope."
            )
        if not isinstance(strongly_typed, bool):
            raise TypeError("strongly_typed must be a bool.")
        if isinstance(builder_opt_level, bool) or not isinstance(builder_opt_level, int):
            raise TypeError("builder_opt_level must be an integer.")
        if not (0 <= builder_opt_level <= 5):
            raise ValueError("builder_opt_level must be in [0, 5].")
        fn_name = _validate_nonempty_str(function_name, "function_name")
        val_ok, abs_errs, rel_errs = _normalize_validation_errors(
            validation_ok, maximum_absolute_errors, maximum_relative_errors, len(out_sig)
        )
        if domain_contract is not None and not isinstance(domain_contract, str):
            raise TypeError("domain_contract must be a canonical JSON string or None.")
        self.format = format
        self.artifact_id = aid
        self.engine_file = efile
        self.engine_sha256 = esha
        self.sm_arch = sm
        self.cpu_arch = cpu
        self.tensorrt_version = trt_ver
        self.mlir_tensorrt_version = mlir_ver
        self.plugin_digests = digests
        self.input_signature = in_sig
        self.output_signature = out_sig
        self.complex_boundary = complex_boundary
        self.precision_envelope = precision_envelope
        self.strongly_typed = strongly_typed
        self.builder_opt_level = builder_opt_level
        self.function_name = fn_name
        self.validation_ok = val_ok
        self.maximum_absolute_errors = abs_errs
        self.maximum_relative_errors = rel_errs
        self.domain_contract = domain_contract

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "artifact_id": self.artifact_id,
            "engine_file": self.engine_file,
            "engine_sha256": self.engine_sha256,
            "sm_arch": self.sm_arch,
            "cpu_arch": self.cpu_arch,
            "tensorrt_version": self.tensorrt_version,
            "mlir_tensorrt_version": self.mlir_tensorrt_version,
            "plugin_digests": [[path, sha] for path, sha in self.plugin_digests],
            "input_signature": [
                [name, list(shape), dtype] for name, shape, dtype in self.input_signature
            ],
            "output_signature": [
                [name, list(shape), dtype] for name, shape, dtype in self.output_signature
            ],
            "complex_boundary": self.complex_boundary.to_dict(),
            "precision_envelope": self.precision_envelope.to_dict(),
            "strongly_typed": self.strongly_typed,
            "builder_opt_level": self.builder_opt_level,
            "function_name": self.function_name,
            "validation_ok": self.validation_ok,
            "maximum_absolute_errors": (
                None
                if self.maximum_absolute_errors is None
                else list(self.maximum_absolute_errors)
            ),
            "maximum_relative_errors": (
                None
                if self.maximum_relative_errors is None
                else list(self.maximum_relative_errors)
            ),
            "domain_contract": self.domain_contract,
        }

    def manifest_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def manifest_sha256(self) -> str:
        return _sha256_bytes(self.manifest_bytes())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> TensorRTArtifactManifest:
        expected = {
            "format",
            "artifact_id",
            "engine_file",
            "engine_sha256",
            "sm_arch",
            "cpu_arch",
            "tensorrt_version",
            "mlir_tensorrt_version",
            "plugin_digests",
            "input_signature",
            "output_signature",
            "complex_boundary",
            "precision_envelope",
            "strongly_typed",
            "builder_opt_level",
            "function_name",
            "validation_ok",
            "maximum_absolute_errors",
            "maximum_relative_errors",
            "domain_contract",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "TensorRT manifest fields are not canonical; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        if value["format"] != _TENSORRT_ARTIFACT_FORMAT:
            raise ValueError("Artifact is not a Phydrax TensorRT inference bundle.")
        raw_complex = value["complex_boundary"]
        raw_precision = value["precision_envelope"]
        if not isinstance(raw_complex, Mapping) or not isinstance(raw_precision, Mapping):
            raise TypeError(
                "complex_boundary and precision_envelope must be JSON objects."
            )
        return cls(
            format=str(value["format"]),
            artifact_id=str(value["artifact_id"]),
            engine_file=str(value["engine_file"]),
            engine_sha256=str(value["engine_sha256"]),
            sm_arch=str(value["sm_arch"]),
            cpu_arch=str(value["cpu_arch"]),
            tensorrt_version=str(value["tensorrt_version"]),
            mlir_tensorrt_version=(
                None
                if value["mlir_tensorrt_version"] is None
                else str(value["mlir_tensorrt_version"])
            ),
            plugin_digests=tuple(
                (str(pair[0]), str(pair[1])) for pair in value["plugin_digests"]
            ),
            input_signature=tuple(
                (str(item[0]), tuple(item[1]), str(item[2]))
                for item in value["input_signature"]
            ),
            output_signature=tuple(
                (str(item[0]), tuple(item[1]), str(item[2]))
                for item in value["output_signature"]
            ),
            complex_boundary=ComplexBoundaryMetadata.from_dict(raw_complex),
            precision_envelope=PrecisionEvidenceEnvelope.from_dict(raw_precision),
            strongly_typed=value["strongly_typed"],
            builder_opt_level=value["builder_opt_level"],
            function_name=str(value["function_name"]),
            validation_ok=value["validation_ok"],
            maximum_absolute_errors=value["maximum_absolute_errors"],
            maximum_relative_errors=value["maximum_relative_errors"],
            domain_contract=(
                None
                if value["domain_contract"] is None
                else str(value["domain_contract"])
            ),
        )

    def binding_identity(self) -> ArtifactBindingIdentity:
        """Return the cryptographic ``ArtifactBindingIdentity`` for this engine."""
        resource_ids = {"engine": self.engine_sha256}
        for index, (_, digest) in enumerate(self.plugin_digests):
            resource_ids[f"plugin_{index}"] = digest
        semantic = SemanticProvenance(
            {
                "kind": "tensorrt-inference-executable",
                "artifact_id": self.artifact_id,
                "function_name": self.function_name,
                "input_names": [name for name, _, _ in self.input_signature],
                "output_names": [name for name, _, _ in self.output_signature],
                "complex_boundary_id": self.complex_boundary.metadata_id,
                "precision_envelope_id": self.precision_envelope.envelope_id,
            },
            resource_ids=resource_ids,
        )
        names = tuple(f"input:{name}" for name, _, _ in self.input_signature) + tuple(
            f"output:{name}" for name, _, _ in self.output_signature
        )
        shapes = tuple(shape for _, shape, _ in self.input_signature) + tuple(
            shape for _, shape, _ in self.output_signature
        )
        dtypes = tuple(dtype for _, _, dtype in self.input_signature) + tuple(
            dtype for _, _, dtype in self.output_signature
        )
        backend_facts: dict[str, str] = {
            "sm_arch": self.sm_arch,
            "cpu_arch": self.cpu_arch,
            "tensorrt_version": self.tensorrt_version,
            "complex_boundary_mode": self.complex_boundary.mode,
            "strongly_typed": str(self.strongly_typed),
            "builder_opt_level": str(self.builder_opt_level),
        }
        if self.mlir_tensorrt_version is not None:
            backend_facts["mlir_tensorrt_version"] = self.mlir_tensorrt_version
        return ArtifactBindingIdentity(
            semantic,
            NumericRevision(
                semantic,
                {
                    "engine_sha256": self.engine_sha256,
                    "precision_envelope_id": self.precision_envelope.envelope_id,
                },
            ),
            ExecutableSignature(
                shapes=tuple(zip(names, shapes, strict=True)),
                dtypes=tuple(zip(names, dtypes, strict=True)),
                backend_facts=backend_facts,
            ),
        )


@final
class TensorRTExportResult(StrictModule, NonTrainableState):
    """Published TensorRT bundle, manifest, manifest SHA-256 pin, and receipt."""

    path: Path = eqx.field(static=True)
    manifest: TensorRTArtifactManifest
    manifest_sha256: str = eqx.field(static=True)
    publication: ResourceSetPublicationReceipt | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        path: Path,
        manifest: TensorRTArtifactManifest,
        manifest_sha256: str,
        publication: ResourceSetPublicationReceipt | None = None,
    ) -> None:
        pin = _validate_sha256(manifest_sha256, "manifest_sha256")
        self.path = path
        self.manifest = manifest
        self.manifest_sha256 = pin
        self.publication = publication


def _tensorrt_address_contract() -> BufferAddressContract:
    return BufferAddressContract(
        provides_fixed_address=False,
        requires_fixed_address=False,
        alignment_bytes=1,
        memory_space="host",
    )


def _estimate_tensor_bytes(
    signature: Sequence[tuple[str, tuple[int, ...], str]], /
) -> int:
    total = 0
    for _, shape, dtype_name in signature:
        count = 1
        for extent in shape:
            count *= extent
        total += count * jnp.dtype(dtype_name).itemsize
    return total


@final
class TensorRTExecutable:
    """Loaded MLIR-TensorRT executable with a strict eager host-array ABI."""

    capabilities: ExecutionCapabilities = ExecutionCapabilities(
        "compiled-inference", host_only=False, jit=False, vmap=False
    )

    @checked
    def __init__(
        self,
        manifest: TensorRTArtifactManifest,
        runner: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]],
        /,
    ) -> None:
        self.manifest = manifest
        self.binding = manifest.binding_identity()
        self.address_contract = _tensorrt_address_contract()
        self._runner = runner

    def execute(self, inputs: Sequence[Any], /) -> np.ndarray | tuple[np.ndarray, ...]:
        """Execute synchronously on concrete inputs with complex boundary adaptation."""
        if inside_jax_transformation() or any(
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree_util.tree_leaves(inputs)
        ):
            raise TypeError(
                "Compiled TensorRT executable cannot run inside JAX transformations "
                "(jit, vmap, grad, jvp, vjp); call it eagerly with concrete values."
            )
        lowered_inputs = self.manifest.complex_boundary.split_inputs(inputs)
        raw_outputs = tuple(self._runner(lowered_inputs))
        return self.manifest.complex_boundary.rejoin_outputs(raw_outputs)

    def __call__(self, *args: Any) -> np.ndarray | tuple[np.ndarray, ...]:
        return self.execute(args)

    def to_pipeline_stage(
        self,
        stage_id: str,
        /,
        *,
        estimated_latency_ns: int = 0,
    ) -> PipelineStageSpec:
        """Adapt this executable to the eager pipeline, not native CUDA replay."""
        tensor_bytes = _estimate_tensor_bytes(
            self.manifest.input_signature
        ) + _estimate_tensor_bytes(self.manifest.output_signature)

        def stage_fn(stage_input: Any, dynamic_params: Any) -> Any:
            del dynamic_params
            args = stage_input if isinstance(stage_input, tuple) else (stage_input,)
            return self.execute(args)

        return PipelineStageSpec(
            stage_id,
            input_contract=self.address_contract,
            output_contract=self.address_contract,
            device_tensor_bytes=tensor_bytes,
            estimated_latency_ns=estimated_latency_ns,
            fn=stage_fn,
        )


def _build_boundary_admission_specs(
    metadata: ComplexBoundaryMetadata,
    out_avals: Sequence[Any],
    /,
) -> tuple[ExportTensorSpec, ...]:
    specs: list[ExportTensorSpec] = []
    for slot in metadata.input_slots:
        for lowered_name in slot.lowered_names:
            specs.append(
                ExportTensorSpec(
                    lowered_name, slot.shape, slot.component_dtype, role="input"
                )
            )
    lowered_out_names = [
        name for slot in metadata.output_slots for name in slot.lowered_names
    ]
    for name, aval in zip(lowered_out_names, out_avals, strict=True):
        specs.append(ExportTensorSpec(name, tuple(aval.shape), aval.dtype, role="output"))
    return tuple(specs)


def _allowed_ir_dtypes(policy: TensorRTExportPolicy, /) -> tuple[str, ...]:
    """Dtypes admitted inside StableHLO IR prior to TensorRT complex lowering."""
    boundary_allowed = policy.allowed_dtypes()
    match policy.complex_boundary:
        case "refuse":
            return boundary_allowed
        case "split-real-imag":
            # Complex intermediates may use MLIR-TensorRT's non-TensorRT backends.
            # The vendor compiler must still accept the resulting program.
            return tuple(sorted((*boundary_allowed, "complex64")))
        case _:
            assert_never(policy.complex_boundary)


@checked
def prepare_tensorrt_mlir(
    function: Callable[..., Any] | DomainFunction,
    /,
    *,
    inputs: Sequence[Any],
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    policy: TensorRTExportPolicy | None = None,
) -> PreparedTensorRTProgram:
    """Lower, adapt complex boundaries, admit dtypes, and rewrite plugins via MLIR AST."""
    policy_ = TensorRTExportPolicy() if policy is None else policy
    input_arrays = tuple(_normalize_export_input(value) for value in inputs)
    if not input_arrays:
        raise ValueError("TensorRT export requires at least one input specification.")
    export_function = make_inference_export_callable(
        function,
        key=None,
        preprocess=None,
        postprocess=None,
        vectorize=False,
    )
    adapter = wrap_complex_boundary(
        export_function,
        input_arrays,
        policy_.complex_boundary,
        input_names=input_names,
        output_names=output_names,
    )
    disabled_checks = tuple(
        jax.export.DisabledSafetyCheck.custom_call(target)
        for target in sorted(
            {binding.custom_call_target for binding in policy_.plugin_bindings}
        )
    )
    exported = export_stablehlo_module(
        adapter.wrapped_fn,
        adapter.lowered_inputs,
        disabled_checks=disabled_checks,
        platforms=("cpu",),
    )
    raw_mlir = exported.mlir_module()
    boundary_specs = _build_boundary_admission_specs(adapter.metadata, exported.out_avals)
    admit_export_dtypes(
        boundary_specs,
        policy_.allowed_dtypes(),
        target_name="tensorrt-boundary",
    )
    ir_specs = (*boundary_specs, *collect_mlir_tensor_specs(raw_mlir))
    precision_envelope = admit_export_dtypes(
        ir_specs,
        _allowed_ir_dtypes(policy_),
        target_name="tensorrt",
    )
    rewritten_mlir = rewrite_custom_calls_to_opaque_plugins(
        raw_mlir, policy_.plugin_bindings
    )
    input_signature = tuple(
        (slot.logical_name, slot.shape, slot.logical_dtype)
        for slot in adapter.metadata.input_slots
    )
    output_signature = tuple(
        (slot.logical_name, slot.shape, slot.logical_dtype)
        for slot in adapter.metadata.output_slots
    )
    return PreparedTensorRTProgram(
        mlir_text=rewritten_mlir,
        function_name=exported.fun_name,
        input_signature=input_signature,
        output_signature=output_signature,
        complex_boundary=adapter.metadata,
        precision_envelope=precision_envelope,
        policy=policy_,
    )


def _compiler_flags_for_policy(policy: TensorRTExportPolicy, /) -> list[str]:
    flags = [
        f"--tensorrt-builder-opt-level={policy.builder_opt_level}",
        "--tensorrt-strongly-typed=true",
        "--force-entrypoints-return-allocs",
    ]
    if policy.workspace_limit_bytes is not None:
        flags.append(
            f"--tensorrt-workspace-memory-pool-limit={policy.workspace_limit_bytes}"
        )
    return flags


def _require_sm_arch(expected: str | None, /) -> str:
    observed = _cuda_sm_arch()
    if expected is not None and observed != expected:
        raise ValueError(
            f"TensorRT SM architecture mismatch: expected {expected!r}, "
            f"CUDA device zero is {observed!r}."
        )
    return observed


def _lowered_layout(
    slots: Sequence[ComplexBoundarySlot], /
) -> tuple[tuple[tuple[int, ...], str], ...]:
    return tuple(
        (slot.shape, _SCALAR_CODES[slot.component_dtype])
        for slot in slots
        for _ in slot.lowered_indices
    )


def _require_executable_abi(
    compiler: ModuleType, executable: Any, boundary: ComplexBoundaryMetadata, /
) -> tuple[tuple[str, ...], tuple[tuple[tuple[int, ...], str], ...]]:
    signature = executable.get_signature("main")
    inputs = _lowered_layout(boundary.input_slots)
    outputs = _lowered_layout(boundary.output_slots)
    if signature.get_num_input_args() != len(
        inputs
    ) or signature.get_num_results() != len(outputs):
        raise ValueError("MLIR-TensorRT executable arity differs from the exported ABI.")
    spaces = []
    for role, specs, type_at in (
        ("input", inputs, signature.get_arg),
        ("output", outputs, signature.get_result),
    ):
        for index, (shape, dtype) in enumerate(specs):
            memref = compiler.MemRefType(type_at(index))
            if tuple(memref.shape) != shape or memref.dtype.name != dtype:
                raise ValueError(
                    f"MLIR-TensorRT {role} {index} shape or dtype differs from the exported ABI."
                )
            space = memref.address_space.name
            if space not in ("host", "pinned_host", "device"):
                raise ValueError(
                    f"Unsupported MLIR-TensorRT {role} address space {space!r}."
                )
            if role == "input":
                if space == "pinned_host":
                    raise ValueError(
                        "The MLIR-TensorRT adapter cannot bind pinned-host inputs."
                    )
                spaces.append(space)
    return tuple(spaces), outputs


def _compile_mlir_tensorrt(
    prepared: PreparedTensorRTProgram, /
) -> tuple[bytes, str, str, str]:
    """Compile to NVIDIA's serialized executor, including its reflected ABI."""
    flags = _compiler_flags_for_policy(prepared.policy)
    compiler, _ = import_tensorrt()
    sm_arch = _require_sm_arch(prepared.policy.target_sm_arch)
    ir = importlib.import_module("mlir_tensorrt.compiler.ir")
    with (
        _snapshot_plugin_dsos(prepared.policy.plugin_digests()) as plugins,
        ir.Context() as context,
    ):
        module = ir.Module.parse(prepared.mlir_text)
        if plugins:

            def pin_plugin(operation: Any) -> Any:
                if operation.name == "tensorrt.opaque_plugin":
                    source = ir.StringAttr(operation.attributes["dso_path"]).value
                    operation.attributes["dso_path"] = ir.StringAttr.get(plugins[source])
                return ir.WalkResult.ADVANCE

            module.operation.walk(pin_plugin)
        client = compiler.CompilerClient(context)
        client.get_pipeline(flags).run(module.operation)
        executable = compiler.translate_mlir_to_executable(module.operation)
        _require_executable_abi(compiler, executable, prepared.complex_boundary)
        executable_bytes = executable.serialize()
    return executable_bytes, sm_arch, _TENSORRT_VERSION, _MLIR_TENSORRT_VERSION


def _deserialize_tensorrt_executable(
    manifest: TensorRTArtifactManifest,
    engine_bytes: bytes,
    plugin_paths: Sequence[str],
    /,
) -> Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]]:
    """Load a pinned NVIDIA executor and construct its host-array adapter."""
    compiler, runtime = import_tensorrt()
    _require_sm_arch(manifest.sm_arch)
    if (
        manifest.tensorrt_version != _TENSORRT_VERSION
        or manifest.mlir_tensorrt_version != _MLIR_TENSORRT_VERSION
    ):
        raise ValueError("TensorRT artifact provider versions differ from this runtime.")
    executable = compiler.Executable(engine_bytes)
    input_spaces, output_layout = _require_executable_abi(
        compiler, executable, manifest.complex_boundary
    )
    for dso_path in plugin_paths:
        ctypes.CDLL(dso_path, mode=ctypes.RTLD_GLOBAL)

    client = runtime.RuntimeClient()
    device = client.get_devices()[0]
    stream = device.stream
    options = runtime.RuntimeSessionOptions(num_devices=1, device_id=0)
    session = runtime.RuntimeSession(client, options, executable)
    lock = threading.Lock()

    def run_sync(inputs: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
        with lock:
            arguments = []
            host_results = []
            try:
                for value, space in zip(inputs, input_spaces, strict=True):
                    dtype = value.dtype.name
                    storage = value.view(np.uint16) if dtype == "bfloat16" else value
                    arguments.append(
                        client.create_memref(
                            storage,
                            dtype=getattr(runtime.ScalarTypeCode, _SCALAR_CODES[dtype]),
                            device=device if space == "device" else None,
                            stream=stream,
                        )
                    )
                results = session.execute_function(
                    "main", in_args=arguments, stream=stream
                )
                for output, (shape, dtype) in zip(results, output_layout, strict=True):
                    if tuple(output.shape) != shape or output.dtype.name != dtype:
                        raise RuntimeError(
                            "MLIR-TensorRT runtime output violates the exported ABI."
                        )
                    host_results.append(
                        client.copy_to_host(output, stream=stream)
                        if output.address_space.name == "device"
                        else output
                    )
            finally:
                stream.sync()
            return tuple(
                np.from_dlpack(output).copy()
                if dtype == "ui8"
                else np.asarray(output).view(jnp.dtype("bfloat16")).copy()
                if dtype == "bf16"
                else np.asarray(output).copy()
                for output, (_, dtype) in zip(host_results, output_layout, strict=True)
            )

    return run_sync


def _validate_tensorrt_parity(
    export_function: Callable[..., Any],
    executable: TensorRTExecutable,
    input_arrays: tuple[Any, ...],
    output_signature: tuple[tuple[str, tuple[int, ...], str], ...],
    rtol: float,
    atol: float,
    /,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    native_result = export_function(*input_arrays)
    native_outputs = (
        native_result if isinstance(native_result, tuple) else (native_result,)
    )
    deployed_result = executable.execute(
        tuple(np.asarray(value) for value in input_arrays)
    )
    deployed_outputs = (
        deployed_result if isinstance(deployed_result, tuple) else (deployed_result,)
    )
    if len(native_outputs) != len(output_signature) or len(deployed_outputs) != len(
        output_signature
    ):
        raise RuntimeError("TensorRT output arity mismatch during parity validation.")
    abs_errors: list[float] = []
    rel_errors: list[float] = []
    for index, (
        (name, expected_shape, expected_dtype),
        native_val,
        deployed_val,
    ) in enumerate(zip(output_signature, native_outputs, deployed_outputs, strict=True)):
        native = np.asarray(native_val)
        deployed = np.asarray(deployed_val)
        if tuple(native.shape) != expected_shape:
            raise RuntimeError(f"Native output {index} ({name!r}) shape changed.")
        if canonical_dtype_name(native.dtype) != expected_dtype:
            raise RuntimeError(f"Native output {index} ({name!r}) dtype changed.")
        if expected_dtype in ("float16", "bfloat16"):
            native = native.astype(np.float32)
            deployed = deployed.astype(np.float32)
        if np.issubdtype(native.dtype, np.inexact):
            absolute = np.abs(native - deployed)
            scale = np.maximum(np.abs(native), np.finfo(native.real.dtype).tiny)
            ok = bool(np.allclose(native, deployed, rtol=rtol, atol=atol))
        else:
            native_f = native.astype(np.float64)
            deployed_f = deployed.astype(np.float64)
            absolute = np.abs(native_f - deployed_f)
            scale = np.maximum(np.abs(native_f), np.finfo(np.float64).tiny)
            ok = bool(np.array_equal(native, deployed))
        max_abs = float(np.max(absolute, initial=0.0))
        max_rel = float(np.max(absolute / scale, initial=0.0))
        abs_errors.append(max_abs)
        rel_errors.append(max_rel)
        if not ok:
            raise RuntimeError(
                f"TensorRT output {index} ({name!r}) failed native parity: "
                f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}."
            )
    return tuple(abs_errors), tuple(rel_errors)


def _build_manifest(
    prepared: PreparedTensorRTProgram,
    engine_bytes: bytes,
    sm_arch: str,
    tensorrt_version: str,
    mlir_tensorrt_version: str | None,
    contract_json: str | None,
    *,
    validation_ok: bool | None = None,
    maximum_absolute_errors: tuple[float, ...] | None = None,
    maximum_relative_errors: tuple[float, ...] | None = None,
) -> TensorRTArtifactManifest:
    engine_sha256 = _sha256_bytes(engine_bytes)
    cpu_arch = platform.machine().lower()
    plugin_digests = prepared.policy.plugin_digests()
    artifact_payload: dict[str, Any] = {
        "format": _TENSORRT_ARTIFACT_FORMAT,
        "engine_sha256": engine_sha256,
        "sm_arch": sm_arch,
        "cpu_arch": cpu_arch,
        "tensorrt_version": tensorrt_version,
        "mlir_tensorrt_version": mlir_tensorrt_version,
        "plugin_digests": [[p, s] for p, s in plugin_digests],
        "input_signature": [[n, list(s), d] for n, s, d in prepared.input_signature],
        "output_signature": [[n, list(s), d] for n, s, d in prepared.output_signature],
        "complex_boundary": prepared.complex_boundary.metadata_id,
        "precision_envelope": prepared.precision_envelope.envelope_id,
        "strongly_typed": prepared.policy.strongly_typed,
        "builder_opt_level": prepared.policy.builder_opt_level,
        "function_name": prepared.function_name,
    }
    if contract_json is not None:
        artifact_payload["domain_contract"] = contract_json
    return TensorRTArtifactManifest(
        format=_TENSORRT_ARTIFACT_FORMAT,
        artifact_id=canonical_fingerprint(artifact_payload),
        engine_file=f"program-{engine_sha256[:16]}.rtexe",
        engine_sha256=engine_sha256,
        sm_arch=sm_arch,
        cpu_arch=cpu_arch,
        tensorrt_version=tensorrt_version,
        mlir_tensorrt_version=mlir_tensorrt_version,
        plugin_digests=plugin_digests,
        input_signature=prepared.input_signature,
        output_signature=prepared.output_signature,
        complex_boundary=prepared.complex_boundary,
        precision_envelope=prepared.precision_envelope,
        strongly_typed=prepared.policy.strongly_typed,
        builder_opt_level=prepared.policy.builder_opt_level,
        function_name=prepared.function_name,
        validation_ok=validation_ok,
        maximum_absolute_errors=maximum_absolute_errors,
        maximum_relative_errors=maximum_relative_errors,
        domain_contract=contract_json,
    )


@checked
def save_tensorrt(
    function: Callable[..., Any] | DomainFunction,
    path: str | Path,
    /,
    *,
    inputs: Sequence[Any],
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    policy: TensorRTExportPolicy | None = None,
    validate: bool = True,
    rtol: float = 1.0e-2,
    atol: float = 1.0e-3,
    domain_contract: Mapping[str, Any] | None = None,
) -> TensorRTExportResult:
    """Lower, precision-admit, plugin-rewrite, compile, validate, and publish a TRT bundle."""
    if not isinstance(validate, bool):
        raise TypeError("validate must be a bool.")
    if not math.isfinite(float(rtol)) or float(rtol) < 0.0:
        raise ValueError("rtol must be finite and non-negative.")
    if not math.isfinite(float(atol)) or float(atol) < 0.0:
        raise ValueError("atol must be finite and non-negative.")
    contract_json = (
        None
        if domain_contract is None
        else json.dumps(
            dict(domain_contract),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    policy_ = TensorRTExportPolicy() if policy is None else policy
    input_arrays = tuple(_normalize_export_input(value) for value in inputs)
    if not input_arrays or any(
        isinstance(value, jax.ShapeDtypeStruct) for value in input_arrays
    ):
        raise ValueError(
            "TensorRT export requires at least one concrete input array and no abstract inputs."
        )
    prepared = prepare_tensorrt_mlir(
        function,
        inputs=input_arrays,
        input_names=input_names,
        output_names=output_names,
        policy=policy_,
    )
    engine_bytes, sm_arch, trt_version, mlir_version = _compile_mlir_tensorrt(prepared)
    provisional = _build_manifest(
        prepared,
        engine_bytes,
        sm_arch,
        trt_version,
        mlir_version,
        contract_json,
    )
    validation_ok: bool | None = None
    max_abs_errors: tuple[float, ...] | None = None
    max_rel_errors: tuple[float, ...] | None = None
    if validate:
        with _snapshot_plugin_dsos(provisional.plugin_digests) as plugins:
            runner = _deserialize_tensorrt_executable(
                provisional, engine_bytes, tuple(plugins.values())
            )
        executable = TensorRTExecutable(provisional, runner)
        export_function = make_inference_export_callable(
            function,
            key=None,
            preprocess=None,
            postprocess=None,
            vectorize=False,
        )
        max_abs_errors, max_rel_errors = _validate_tensorrt_parity(
            export_function,
            executable,
            input_arrays,
            prepared.output_signature,
            float(rtol),
            float(atol),
        )
        validation_ok = True
    manifest = _build_manifest(
        prepared,
        engine_bytes,
        sm_arch,
        trt_version,
        mlir_version,
        contract_json,
        validation_ok=validation_ok,
        maximum_absolute_errors=max_abs_errors,
        maximum_relative_errors=max_rel_errors,
    )
    manifest_bytes = manifest.manifest_bytes()
    destination = Path(path)
    publication = publish_resource_set(
        destination,
        {
            manifest.engine_file: engine_bytes,
            "manifest.json": manifest_bytes,
        },
        limits=ResourceSetLimits(
            max_total_bytes=4 * 1024 * 1024 * 1024,
            max_member_bytes=4 * 1024 * 1024 * 1024,
            max_members=2,
            max_depth=1,
        ),
        mode="atomic_replace",
    )
    return TensorRTExportResult(
        path=destination,
        manifest=manifest,
        manifest_sha256=_sha256_bytes(manifest_bytes),
        publication=publication,
    )


def load_tensorrt(
    path: str | Path,
    /,
    *,
    trusted_manifest_sha256: str,
    expected_sm_arch: str | None = None,
) -> TensorRTExecutable:
    """Verify manifest, engine, plugin DSOs, and SM arch before loading TensorRT."""
    pin = _validate_sha256(trusted_manifest_sha256, "trusted_manifest_sha256")
    expected_sm = (
        None
        if expected_sm_arch is None
        else _validate_sm_arch(expected_sm_arch, "expected_sm_arch")
    )
    source = Path(path).expanduser().absolute()
    with open_bounded_resource_set(
        source.name,
        trusted_root=source.parent,
        limits=ResourceSetLimits(
            max_total_bytes=4 * 1024 * 1024 * 1024,
            max_member_bytes=4 * 1024 * 1024 * 1024,
            max_members=2,
            max_depth=1,
        ),
    ) as bundle:
        member_names = {member.relative_path for member in bundle.manifest.members}
        if "manifest.json" not in member_names:
            raise ValueError("TensorRT artifact manifest is missing.")
        manifest_bytes = bundle.read_member(
            "manifest.json", maximum_bytes=16 * 1024 * 1024
        )
        observed_manifest_sha256 = _sha256_bytes(manifest_bytes)
        if observed_manifest_sha256 != pin:
            raise PermissionError(
                "TensorRT manifest is not authorized by the caller-supplied trusted pin."
            )
        manifest_resource = bounded_resource_from_bytes(
            manifest_bytes,
            limits=ResourceLimits(16 * 1024 * 1024, 64, 100_000, 100_000, 0),
            source_path="manifest.json",
        )
        decoded = decode_json_resource(manifest_resource).value
        if not isinstance(decoded, Mapping):
            raise TypeError("TensorRT manifest JSON must contain an object.")
        manifest = TensorRTArtifactManifest.from_dict(decoded)
        if member_names != {"manifest.json", manifest.engine_file}:
            raise ValueError("TensorRT artifact bundle inventory changed.")
        engine_bytes = bundle.read_member(manifest.engine_file)
    observed_engine_sha256 = _sha256_bytes(engine_bytes)
    if observed_engine_sha256 != manifest.engine_sha256:
        raise ValueError("TensorRT engine checksum mismatch.")
    if expected_sm is not None and manifest.sm_arch != expected_sm:
        raise ValueError(
            f"TensorRT engine SM architecture mismatch: manifest declares "
            f"{manifest.sm_arch!r}, expected {expected_sm!r}."
        )
    host_cpu = platform.machine().lower()
    if manifest.cpu_arch != host_cpu:
        raise ValueError(
            f"TensorRT engine CPU architecture mismatch: manifest declares "
            f"{manifest.cpu_arch!r}, host is {host_cpu!r}."
        )
    with _snapshot_plugin_dsos(manifest.plugin_digests) as plugins:
        runner = _deserialize_tensorrt_executable(
            manifest, engine_bytes, tuple(plugins.values())
        )
    return TensorRTExecutable(manifest, runner)


__all__ = [
    "PreparedTensorRTProgram",
    "TENSORRT_CAPABILITIES",
    "TensorRTArtifactManifest",
    "TensorRTExecutable",
    "TensorRTExportPolicy",
    "TensorRTExportResult",
    "TensorRTPluginBinding",
    "import_tensorrt",
    "load_tensorrt",
    "prepare_tensorrt_mlir",
    "save_tensorrt",
    "tensorrt_availability",
]
