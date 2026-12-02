#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import statistics
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypeVar

import jax
import jaxlib
import numpy as np

import phydrax
from phydrax import config as pxconfig
from phydrax._execution_device import device_platform, device_vendor
from phydrax._fingerprint import canonical_fingerprint
from phydrax._jax_indexing_frontend import frontend_index_patch_identity


_T = TypeVar("_T")
_Lowered = TypeVar("_Lowered")
_Compiled = TypeVar("_Compiled")
_DurationUnit = Literal["seconds", "milliseconds"]
_PACKAGE_SEPARATOR = re.compile(r"[-_.]+")
_PERFORMANCE_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NPROC",
    "NCCL_NVLS_ENABLE",
    "NCCL_P2P_DISABLE",
    "NCCL_LAUNCH_ORDER_IMPLICIT",
    "NCCL_LAUNCH_RACE_FATAL",
    "UCX_MEMTYPE_CACHE",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "XLA_FLAGS",
    "JAX_PLATFORMS",
    "JAX_PLATFORM_NAME",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "JAX_COMPILATION_CACHE_DIR",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_CLIENT_MEM_FRACTION",
    "JAX_CUDA_VISIBLE_DEVICES",
    "CUDA_MODULE_LOADING",
    "CUDA_CACHE_PATH",
    "CUDA_CACHE_MAXSIZE",
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "ROCM_PATH",
    "HIP_PATH",
    "LLVM_PATH",
    "HIP_DEVICE_LIB_PATH",
    "LD_LIBRARY_PATH",
    "HSA_OVERRIDE_GFX_VERSION",
    "HSA_ENABLE_SDMA",
    "NCCL_DEBUG",
    "NCCL_SOCKET_IFNAME",
    "NCCL_IB_DISABLE",
    "PHYDRAX_LOCAL_DEVICE_IDS",
)
_SOURCE_BUILD_DIRECTORIES = ("phydrax", "native")
_SOURCE_BUILD_FILES = ("pyproject.toml", "uv.lock")
_IGNORED_SOURCE_PARTS = (
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".ty_cache",
    "build",
    "dist",
)


@dataclass(frozen=True, slots=True)
class BenchmarkIdentity:
    """Content identity for code and evidence interpreted by a benchmark record."""

    source_build_fingerprint: str
    benchmark_driver_fingerprint: str
    evidence_fields: tuple[str, ...]
    evidence_schema_signature: str
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "source_build_fingerprint": self.source_build_fingerprint,
            "benchmark_driver_fingerprint": self.benchmark_driver_fingerprint,
            "evidence_schema": {
                "fields": list(self.evidence_fields),
                "signature": self.evidence_schema_signature,
            },
        }


class CompilerMemoryAnalysis(Protocol):
    argument_size_in_bytes: int
    output_size_in_bytes: int
    temp_size_in_bytes: int
    generated_code_size_in_bytes: int


@dataclass(frozen=True, slots=True)
class DurationDistribution:
    """Finite nonnegative timing samples with derived robust summaries."""

    samples_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        samples = tuple(float(value) for value in self.samples_seconds)
        if any(not math.isfinite(value) or value < 0.0 for value in samples):
            raise ValueError("Duration samples must be finite and nonnegative.")
        object.__setattr__(self, "samples_seconds", samples)

    @property
    def count(self) -> int:
        return len(self.samples_seconds)

    @property
    def minimum_seconds(self) -> float | None:
        return None if not self.samples_seconds else min(self.samples_seconds)

    @property
    def median_seconds(self) -> float | None:
        return (
            None if not self.samples_seconds else statistics.median(self.samples_seconds)
        )

    @property
    def mean_seconds(self) -> float | None:
        return (
            None if not self.samples_seconds else statistics.fmean(self.samples_seconds)
        )

    @property
    def population_std_seconds(self) -> float | None:
        return (
            None if not self.samples_seconds else statistics.pstdev(self.samples_seconds)
        )

    @property
    def maximum_seconds(self) -> float | None:
        return None if not self.samples_seconds else max(self.samples_seconds)

    def to_dict(self, /, *, unit: _DurationUnit = "seconds") -> dict[str, Any]:
        """Serialize with field names and values in one explicit unit."""
        if unit == "seconds":
            scale = 1.0
            suffix = "seconds"
        elif unit == "milliseconds":
            scale = 1_000.0
            suffix = "ms"
        else:
            raise ValueError("Duration unit must be 'seconds' or 'milliseconds'.")
        samples = [scale * value for value in self.samples_seconds]
        if not samples:
            minimum = median = mean = deviation = maximum = None
        else:
            minimum = min(samples)
            median = statistics.median(samples)
            mean = statistics.fmean(samples)
            deviation = statistics.pstdev(samples)
            maximum = max(samples)
        return {
            "count": len(samples),
            f"samples_{suffix}": samples,
            f"min_{suffix}": minimum,
            f"median_{suffix}": median,
            f"mean_{suffix}": mean,
            f"std_{suffix}": deviation,
            f"max_{suffix}": maximum,
        }

    def to_seconds_dict(self) -> dict[str, Any]:
        return self.to_dict(unit="seconds")

    def to_milliseconds_dict(self) -> dict[str, Any]:
        return self.to_dict(unit="milliseconds")


@dataclass(frozen=True, slots=True)
class PairedBenchmarkResult:
    """Alternating-order paired benchmark timings and validation evidence."""

    order_schedule: tuple[tuple[str, ...], ...]
    distributions: Mapping[str, DurationDistribution]
    settle_seconds: float
    validated_samples: int

    def __post_init__(self) -> None:
        if not isinstance(self.distributions, Mapping):
            raise TypeError(
                "distributions must be a mapping of entry names to DurationDistribution."
            )
        normalized_distributions: dict[str, DurationDistribution] = {}
        for name, distribution in self.distributions.items():
            _validate_entry_name(name)
            if not isinstance(distribution, DurationDistribution):
                raise TypeError(
                    f"Distribution for {name!r} must be a DurationDistribution."
                )
            normalized_distributions[name] = distribution
        if len(normalized_distributions) < 2:
            raise ValueError("PairedBenchmarkResult requires at least two distributions.")
        expected_names = set(normalized_distributions)
        if isinstance(self.order_schedule, (str, bytes)) or not isinstance(
            self.order_schedule, Sequence
        ):
            raise TypeError(
                "order_schedule must be a sequence of per-trial entry-name tuples."
            )
        schedule_items: list[tuple[str, ...]] = []
        for trial_order in self.order_schedule:
            if isinstance(trial_order, (str, bytes)) or not isinstance(
                trial_order, Sequence
            ):
                raise TypeError(
                    "Each trial in order_schedule must be a sequence of entry names."
                )
            trial_tuple = tuple(trial_order)
            if (
                len(trial_tuple) != len(normalized_distributions)
                or any(not isinstance(name, str) for name in trial_tuple)
                or set(trial_tuple) != expected_names
            ):
                raise ValueError(
                    "Each trial in order_schedule must be a permutation of the entry names."
                )
            schedule_items.append(trial_tuple)
        schedule = tuple(schedule_items)
        settle = _validate_settle_seconds(self.settle_seconds)
        _validate_nonnegative_exact_int(self.validated_samples, "validated_samples")
        object.__setattr__(self, "order_schedule", schedule)
        object.__setattr__(
            self, "distributions", MappingProxyType(normalized_distributions)
        )
        object.__setattr__(self, "settle_seconds", settle)

    def to_dict(self, *, unit: _DurationUnit = "seconds") -> dict[str, Any]:
        """Serialize schedule, distributions in one explicit unit, settle time, and count."""
        if unit not in ("seconds", "milliseconds"):
            raise ValueError("Duration unit must be 'seconds' or 'milliseconds'.")
        return {
            "order_schedule": [list(order) for order in self.order_schedule],
            "distributions": {
                name: distribution.to_dict(unit=unit)
                for name, distribution in self.distributions.items()
            },
            "settle_seconds": self.settle_seconds,
            "validated_samples": self.validated_samples,
        }


@dataclass(frozen=True, slots=True)
class CompilationTiming:
    """Host lowering and executable compilation durations."""

    lowering_seconds: float
    compilation_seconds: float

    def __post_init__(self) -> None:
        values = (float(self.lowering_seconds), float(self.compilation_seconds))
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("Compilation timings must be finite and nonnegative.")
        object.__setattr__(self, "lowering_seconds", values[0])
        object.__setattr__(self, "compilation_seconds", values[1])


@dataclass(frozen=True, slots=True)
class CompilerEvidence:
    """Compiler-estimated operations and executable memory, not vendor allocations.

    External-provider workspace and resident state require separate provider
    evidence; known XLA buffer sizes do not certify a total allocation bound.
    """

    flops: int | None
    bytes_accessed: int | None
    argument_bytes: int | None
    output_bytes: int | None
    temporary_bytes: int | None
    generated_code_bytes: int | None
    source: str
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("Compiler evidence source must be non-empty.")
        values = (
            self.flops,
            self.bytes_accessed,
            self.argument_bytes,
            self.output_bytes,
            self.temporary_bytes,
            self.generated_code_bytes,
        )
        if any(
            value is not None
            and (isinstance(value, bool) or not isinstance(value, int) or value < 0)
            for value in values
        ):
            raise ValueError(
                "Compiler evidence values must be nonnegative integers or None."
            )
        if all(value is None for value in values) and not self.unavailable_reason:
            raise ValueError("Unavailable compiler evidence requires a reason.")

    @property
    def estimated_device_memory_bytes(self) -> int | None:
        """Compiler-estimated arguments, outputs, and temporaries resident on device."""
        values = (self.argument_bytes, self.output_bytes, self.temporary_bytes)
        if any(value is None for value in values):
            return None
        return sum(value for value in values if value is not None)


@dataclass(frozen=True, slots=True)
class DeviceEnvironment:
    platform: str
    kind: str
    normalized_platform: str
    vendor: str | None
    runtime_version: str
    process_index: int
    device_id: int
    local_hardware_id: int | None

    def __post_init__(self) -> None:
        if not self.platform or not self.kind:
            raise ValueError("Device platform and kind must be non-empty.")

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "platform": self.platform,
            "kind": self.kind,
            "normalized_platform": self.normalized_platform,
            "vendor": self.vendor,
            "runtime_version": self.runtime_version,
            "process_index": self.process_index,
            "device_id": self.device_id,
            "local_hardware_id": self.local_hardware_id,
        }


@dataclass(frozen=True, slots=True)
class RuntimeEnvironment:
    """Comparison-relevant software, hardware, and execution configuration.

    Device platforms retain JAX's raw spelling alongside normalized vendor/runtime
    evidence. Local hardware IDs are unavailable for remote processes. Installed
    ROCm package provenance does not imply which shared libraries were loaded;
    the client runtime version and library-search environment remain separate.
    These fields intentionally participate in the campaign environment identity,
    never in execution resource inventory identities.
    """

    python_version: str
    phydrax_version: str
    numpy_version: str
    jax_version: str
    jaxlib_version: str
    platform: str
    machine: str
    processor: str
    logical_cpus: int
    backend: str
    x64_enabled: bool
    default_float_dtype: str
    devices: tuple[DeviceEnvironment, ...]
    performance_environment: tuple[tuple[str, str | None], ...]
    package_fingerprint: str
    rocm_packages: tuple[tuple[str, str], ...]
    frontend_index_patch: tuple[tuple[str, str], ...] | None
    fingerprint: str
    windows_cuda_runtime: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "python_version": self.python_version,
            "phydrax_version": self.phydrax_version,
            "platform": self.platform,
            "machine": self.machine,
            "processor": self.processor,
            "logical_cpus": self.logical_cpus,
            "numpy_version": self.numpy_version,
            "jaxlib_version": self.jaxlib_version,
            "default_float_dtype": self.default_float_dtype,
            "package_fingerprint": self.package_fingerprint,
            "rocm_packages": dict(self.rocm_packages),
            "windows_cuda_runtime": (
                None
                if self.windows_cuda_runtime is None
                else json.loads(self.windows_cuda_runtime)
            ),
            "frontend_index_patch": (
                None
                if self.frontend_index_patch is None
                else dict(self.frontend_index_patch)
            ),
            "jax": {
                "version": self.jax_version,
                "backend": self.backend,
                "x64_enabled": self.x64_enabled,
                "devices": [device.to_dict() for device in self.devices],
            },
            "performance_environment": dict(self.performance_environment),
        }


def _collect_array_leaves(
    item: Any, arrays: list[jax.Array | np.ndarray], seen: set[int]
) -> None:
    """Avoid a recursive closure whose self-cycle retains device buffers."""
    identifier = id(item)
    if identifier in seen:
        return
    seen.add(identifier)
    if isinstance(item, (jax.Array, np.ndarray)):
        arrays.append(item)
        return
    if isinstance(item, Mapping):
        for nested in item.values():
            _collect_array_leaves(nested, arrays, seen)
        return
    if isinstance(item, (list, tuple)):
        for nested in item:
            _collect_array_leaves(nested, arrays, seen)
        return
    leaves = jax.tree.leaves(item)
    if not (len(leaves) == 1 and leaves[0] is item):
        for leaf in leaves:
            _collect_array_leaves(leaf, arrays, seen)
        return
    if is_dataclass(item) and not isinstance(item, type):
        for field in fields(item):
            _collect_array_leaves(object.__getattribute__(item, field.name), arrays, seen)


def _array_leaves(value: Any, /) -> tuple[jax.Array | np.ndarray, ...]:
    arrays: list[jax.Array | np.ndarray] = []
    _collect_array_leaves(value, arrays, set())
    return tuple(arrays)


def synchronize(value: _T, /) -> _T:
    """Block every JAX array reachable through an acyclic PyTree or dataclass graph."""
    for leaf in _array_leaves(value):
        if isinstance(leaf, jax.Array):
            leaf.block_until_ready()
    return value


def measure_host(operation: Callable[[], _T], /) -> tuple[_T, float]:
    """Measure guaranteed host-only work without a device synchronization step."""
    started = time.perf_counter_ns()
    value = operation()
    return value, (time.perf_counter_ns() - started) / 1_000_000_000.0


def measure_synchronized(
    operation: Callable[[], _T],
    /,
    *,
    synchronizer: Callable[[_T], object] = synchronize,
) -> tuple[_T, float]:
    """Measure one operation through full result synchronization."""
    started = time.perf_counter_ns()
    value = operation()
    synchronizer(value)
    return value, (time.perf_counter_ns() - started) / 1_000_000_000.0


def measure_repeated(
    operation: Callable[[], _T],
    /,
    *,
    warmup: int,
    repeats: int,
    synchronizer: Callable[[_T], object] = synchronize,
) -> tuple[_T, DurationDistribution]:
    """Run synchronized warmups and retain every synchronized steady sample."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive.")
    for _ in range(warmup):
        synchronizer(operation())
    result, elapsed = measure_synchronized(operation, synchronizer=synchronizer)
    samples = [elapsed]
    for _ in range(repeats - 1):
        result, elapsed = measure_synchronized(operation, synchronizer=synchronizer)
        samples.append(elapsed)
    return result, DurationDistribution(tuple(samples))


def _validate_entry_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError("Entry name must be a string.")
    if not name or name.strip() != name:
        raise ValueError(f"Entry name must be a non-empty stripped string; got {name!r}.")
    return name


def _validate_nonnegative_exact_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer.")
    if value < 0:
        raise ValueError(f"{field} must be nonnegative.")
    return value


def _validate_positive_exact_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer.")
    if value < 1:
        raise ValueError(f"{field} must be positive.")
    return value


def _validate_settle_seconds(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("settle_seconds must be a finite nonnegative real number.")
    settle = float(value)
    if not math.isfinite(settle) or settle < 0.0:
        raise ValueError("settle_seconds must be finite and nonnegative.")
    return settle


def _validate_paired_entries[T](
    entries: Sequence[tuple[str, Callable[[], T]]],
) -> tuple[tuple[str, Callable[[], T]], ...]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise TypeError("entries must be a sequence of (name, operation) pairs.")
    if len(entries) < 2:
        raise ValueError("entries must contain at least two named operations.")
    normalized: list[tuple[str, Callable[[], T]]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("Each entry must be a (name, operation) pair.")
        raw_name, operation = entry
        name = _validate_entry_name(raw_name)
        if name in seen:
            raise ValueError(f"Duplicate entry name: {name!r}.")
        if not callable(operation):
            raise TypeError(f"Operation for entry {name!r} must be callable.")
        seen.add(name)
        normalized.append((name, operation))
    return tuple(normalized)


def measure_paired_alternating[T](
    entries: Sequence[tuple[str, Callable[[], T]]],
    *,
    warmup: int = 1,
    repeats: int = 5,
    settle_seconds: float = 0.0,
    synchronizer: Callable[[T], object] = synchronize,
    validator: Callable[[str, T], None] | None = None,
) -> tuple[dict[str, T], PairedBenchmarkResult]:
    """Run synchronized paired trials rotating entry order on each repeat.

    Warmup rounds execute entries in input order before measured trials and are
    excluded from the returned timing distributions. When ``validator`` is
    provided, it runs outside the timed interval on every warmup and measured
    output and fails fast on the first error.
    """
    normalized = _validate_paired_entries(entries)
    warmup_rounds = _validate_nonnegative_exact_int(warmup, "warmup")
    repeat_count = _validate_positive_exact_int(repeats, "repeats")
    settle = _validate_settle_seconds(settle_seconds)
    if not callable(synchronizer):
        raise TypeError("synchronizer must be callable.")
    if validator is not None and not callable(validator):
        raise TypeError("validator must be callable or None.")

    for _ in range(warmup_rounds):
        for name, operation in normalized:
            output = operation()
            synchronizer(output)
            if validator is not None:
                validator(name, output)

    entry_count = len(normalized)
    samples: dict[str, list[float]] = {name: [] for name, _ in normalized}
    latest_by_name: dict[str, T] = {}
    order_schedule: list[tuple[str, ...]] = []
    validated_samples = 0

    for trial in range(repeat_count):
        order = tuple(
            normalized[(trial + slot) % entry_count] for slot in range(entry_count)
        )
        order_schedule.append(tuple(name for name, _ in order))
        for name, operation in order:
            if settle > 0.0:
                time.sleep(settle)
            started = time.perf_counter()
            output = operation()
            synchronizer(output)
            elapsed = time.perf_counter() - started
            if validator is not None:
                validator(name, output)
                validated_samples += 1
            samples[name].append(elapsed)
            latest_by_name[name] = output

    last_outputs = {name: latest_by_name[name] for name, _ in normalized}
    distributions = {
        name: DurationDistribution(tuple(samples[name])) for name, _ in normalized
    }
    return last_outputs, PairedBenchmarkResult(
        order_schedule=tuple(order_schedule),
        distributions=distributions,
        settle_seconds=settle,
        validated_samples=validated_samples,
    )


def measure_lower_and_compile(
    lower: Callable[[], _Lowered],
    compile: Callable[[_Lowered], _Compiled],
    /,
) -> tuple[_Compiled, CompilationTiming]:
    """Measure lowering and compilation as separate host phases."""
    lowered, lowering_seconds = measure_host(lower)
    compiled, compilation_seconds = measure_host(lambda: compile(lowered))
    return compiled, CompilationTiming(lowering_seconds, compilation_seconds)


def compiler_evidence(
    cost_analysis: Mapping[str, float] | None,
    memory_analysis: CompilerMemoryAnalysis | None,
    /,
    *,
    source: str,
    unavailable_reason: str | None = None,
    opaque_custom_calls: bool = False,
) -> CompilerEvidence:
    """Retain unknown costs without discarding independently known XLA memory.

    ``opaque_custom_calls`` invalidates aggregate arithmetic and traffic totals,
    including positive totals, but does not turn compiler buffer sizes into
    estimates of external vendor workspace.
    """
    if opaque_custom_calls:
        # Unknown per-call costs accumulate and can be masked by known work.
        # Even a positive aggregate cannot certify opaque arithmetic or traffic.
        reason = (
            "Opaque custom-call arithmetic and traffic are absent from XLA cost totals"
        )
        unavailable_reason = (
            f"{unavailable_reason}; {reason}" if unavailable_reason else reason
        )
        cost_analysis = None
    flops = _analysis_integer(cost_analysis, "flops")
    bytes_accessed = _analysis_integer(cost_analysis, "bytes accessed")
    unknown_fields = tuple(
        key
        for key, value in (("flops", flops), ("bytes accessed", bytes_accessed))
        if value is None and cost_analysis is not None and key in cost_analysis
    )
    if unknown_fields:
        reason = (
            "XLA HloCostAnalysis reports the -1 unknown custom-call cost sentinel for "
            + ", ".join(unknown_fields)
        )
        unavailable_reason = (
            f"{unavailable_reason}; {reason}" if unavailable_reason else reason
        )
    if memory_analysis is None:
        argument_bytes = output_bytes = temporary_bytes = generated_code_bytes = None
    else:
        argument_bytes = int(memory_analysis.argument_size_in_bytes)
        output_bytes = int(memory_analysis.output_size_in_bytes)
        temporary_bytes = int(memory_analysis.temp_size_in_bytes)
        generated_code_bytes = int(memory_analysis.generated_code_size_in_bytes)
    return CompilerEvidence(
        flops=flops,
        bytes_accessed=bytes_accessed,
        argument_bytes=argument_bytes,
        output_bytes=output_bytes,
        temporary_bytes=temporary_bytes,
        generated_code_bytes=generated_code_bytes,
        source=source,
        unavailable_reason=(
            unavailable_reason
            if flops is None or bytes_accessed is None or memory_analysis is None
            else None
        ),
    )


def logical_array_bytes(value: Any, /) -> int:
    """Return unique logical JAX/NumPy array payload bytes in an object graph."""
    return sum(leaf.nbytes for leaf in _array_leaves(value))


def source_build_fingerprint(project_root: Path, /) -> str:
    """Fingerprint the current package source and repository build inputs."""
    root = _repository_root(project_root)
    required = tuple(root / name for name in _SOURCE_BUILD_FILES)
    if any(not path.is_file() for path in required):
        raise FileNotFoundError(
            "Source/build identity requires pyproject.toml and uv.lock."
        )
    paths = list(required)
    for directory_name in _SOURCE_BUILD_DIRECTORIES:
        directory = root / directory_name
        if not directory.exists():
            continue
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Source/build input must be a directory: {directory}"
            )
        candidates = (
            directory.rglob("*.py")
            if directory_name == "phydrax"
            else directory.rglob("*")
        )
        paths.extend(
            path
            for path in candidates
            if path.is_file()
            and not any(
                part in _IGNORED_SOURCE_PARTS
                for part in path.relative_to(directory).parts
            )
            and path.suffix not in {".pyc", ".pyo"}
        )
    return canonical_fingerprint(
        {
            "kind": "phydrax-current-source-build",
            "files": _file_records(root, paths),
        }
    )


def _installed_record_paths(
    distribution: importlib.metadata.Distribution, root: Path
) -> dict[str, Path]:
    record_text = distribution.read_text("RECORD")
    if not record_text:
        raise FileNotFoundError(
            "Installed build identity requires wheel RECORD metadata."
        )
    paths: dict[str, Path] = {}
    for row in csv.reader(io.StringIO(record_text), strict=True):
        if len(row) != 3 or not row[0]:
            raise ValueError("Malformed installed wheel RECORD row.")
        name = row[0]
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or PureWindowsPath(name).drive
            or "\\" in name
            or ".." in relative.parts
            or relative.as_posix() != name
        ):
            raise ValueError(f"Installed wheel RECORD path escapes its root: {name!r}")
        if name in paths:
            raise ValueError(f"Duplicate installed wheel RECORD path: {name!r}")
        location = distribution.locate_file(name)
        if not isinstance(location, (str, os.PathLike)):
            raise TypeError(f"Installed wheel record is not a filesystem path: {name}")
        path = Path(location)
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Installed wheel RECORD path escapes its root: {name!r}")
        if not path.is_relative_to(root):
            raise ValueError(
                f"Installed wheel RECORD path is not a rooted file: {name!r}"
            )
        if "__pycache__" not in relative.parts and path.suffix not in {".pyc", ".pyo"}:
            if not path.exists():
                raise FileNotFoundError(f"Installed wheel RECORD file is missing: {name}")
            if not resolved.is_file():
                raise ValueError(f"Installed wheel RECORD path is not a file: {name!r}")
        paths[name] = path
    return paths


def installed_build_fingerprint() -> str:
    """Hash the imported Phydrax wheel's RECORD-owned installed bytes.

    This identity does not use a checkout or lockfile. Editable installs, unowned
    imports, missing wheel metadata, and paths escaping the installation root
    are errors. RECORD, installer provenance, and generated bytecode are not
    content inputs, so installation prefixes do not change build identity.
    """
    distribution = importlib.metadata.distribution("phydrax")
    location = distribution.locate_file("")
    if not isinstance(location, (str, os.PathLike)):
        raise TypeError("Installed build identity requires a filesystem installation.")
    root = Path(location).resolve(strict=True)
    paths = _installed_record_paths(distribution, root)

    records = [
        name
        for name in paths
        if len(PurePosixPath(name).parts) == 2
        and PurePosixPath(name).parent.suffix == ".dist-info"
        and PurePosixPath(name).name == "RECORD"
    ]
    if len(records) != 1:
        raise ValueError("Installed build identity requires one owned wheel RECORD.")
    record_name = records[0]
    metadata_directory = PurePosixPath(record_name).parent
    for filename in ("RECORD", "METADATA", "WHEEL"):
        name = (metadata_directory / filename).as_posix()
        if name not in paths:
            raise FileNotFoundError(
                f"Installed wheel metadata is not RECORD-owned: {name}"
            )
        text = distribution.read_text(filename)
        if not text or paths[name].read_text(encoding="utf-8") != text:
            raise ValueError(
                f"Installed wheel metadata does not match its RECORD: {name}"
            )
    if (
        _PACKAGE_SEPARATOR.sub("-", distribution.metadata["Name"] or "").lower()
        != "phydrax"
        or not distribution.metadata["Version"]
    ):
        raise ValueError("Installed wheel METADATA requires Phydrax name and version.")
    direct_url = distribution.read_text("direct_url.json")
    if direct_url is not None:
        name = (metadata_directory / "direct_url.json").as_posix()
        if name not in paths or paths[name].read_text(encoding="utf-8") != direct_url:
            raise ValueError("Installed wheel direct_url.json is not RECORD-owned.")
        if json.loads(direct_url).get("dir_info", {}).get("editable", False):
            raise ValueError(
                "Installed build identity does not accept editable installs."
            )
    installer_files = {
        (metadata_directory / filename).as_posix()
        for filename in ("RECORD", "INSTALLER", "REQUESTED", "direct_url.json")
    }

    specification = phydrax.__spec__
    origin = None if specification is None else specification.origin
    core = paths.get("phydrax/__init__.py")
    if (
        origin is None
        or core is None
        or Path(origin).resolve(strict=True) != core.resolve(strict=True)
        or phydrax.__file__ is None
        or Path(phydrax.__file__).resolve(strict=True) != core.resolve(strict=True)
    ):
        raise ValueError(
            "Imported Phydrax core is not owned by the installed wheel RECORD."
        )
    return canonical_fingerprint(
        {
            "kind": "phydrax-installed-wheel-build",
            "files": _file_records(
                root,
                (
                    path
                    for name, path in paths.items()
                    if name not in installer_files
                    and "__pycache__" not in PurePosixPath(name).parts
                    and path.suffix not in {".pyc", ".pyo"}
                ),
            ),
        }
    )


def _driver_source_paths(root: Path, initial: Iterable[Path], /) -> tuple[Path, ...]:
    """Follow first-party scientific imports without executing their modules.

    Local/lazy imports and example oracles are source dependencies too. Package
    and native kernels remain owned by ``source_build_fingerprint``.
    """
    pending = list(initial)
    visited: set[Path] = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        package = path.relative_to(root).parent.parts
        for depth in range(1, len(package) + 1):
            initializer = root.joinpath(*package[:depth], "__init__.py")
            if initializer.is_file():
                pending.append(initializer)
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            modules: tuple[str, ...]
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = (
                    ".".join(package[: len(package) - node.level + 1])
                    if node.level
                    else ""
                )
                module = ".".join(part for part in (prefix, node.module) if part)
                modules = (module, *(f"{module}.{alias.name}" for alias in node.names))
            else:
                continue
            for module in modules:
                parts = module.split(".")
                if parts[0] not in ("benchmarks", "examples"):
                    continue
                module_path = root.joinpath(*parts)
                candidates = (module_path.with_suffix(".py"), module_path / "__init__.py")
                pending.extend(
                    candidate for candidate in candidates if candidate.is_file()
                )
    return tuple(sorted(visited, key=lambda path: path.relative_to(root).as_posix()))


def benchmark_driver_fingerprint(project_root: Path, driver_path: Path, /) -> str:
    """Fingerprint a driver, runtime harness, and imported scientific/oracle sources."""
    root = _repository_root(project_root)
    driver = driver_path.resolve()
    try:
        driver.relative_to(root)
    except ValueError as error:
        raise ValueError("Benchmark driver must be within the project root.") from error
    runtime = root / "benchmarks" / "_runtime.py"
    paths = tuple(dict.fromkeys((driver, runtime)))
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError(
            "Benchmark-driver identity requires the driver and benchmarks/_runtime.py."
        )
    return canonical_fingerprint(
        {
            "kind": "phydrax-benchmark-driver",
            "files": _file_records(root, _driver_source_paths(root, paths)),
        }
    )


def capture_benchmark_identity(
    project_root: Path,
    driver_path: Path,
    evidence_fields: Iterable[str],
    /,
) -> BenchmarkIdentity:
    """Capture source, driver, and serialized evidence-schema identity."""
    if isinstance(evidence_fields, (str, bytes)):
        raise TypeError("Evidence fields must be an iterable of field names.")
    normalized_fields = tuple(sorted(evidence_fields))
    if (
        not normalized_fields
        or any(not isinstance(name, str) or not name for name in normalized_fields)
        or len(set(normalized_fields)) != len(normalized_fields)
    ):
        raise ValueError("Evidence fields must be unique non-empty strings.")
    schema_signature = canonical_fingerprint(
        {
            "kind": "benchmark-evidence-field-set",
            "fields": list(normalized_fields),
        }
    )
    identity = {
        "source_build_fingerprint": source_build_fingerprint(project_root),
        "benchmark_driver_fingerprint": benchmark_driver_fingerprint(
            project_root, driver_path
        ),
        "evidence_schema": {
            "fields": list(normalized_fields),
            "signature": schema_signature,
        },
    }
    return BenchmarkIdentity(
        source_build_fingerprint=identity["source_build_fingerprint"],
        benchmark_driver_fingerprint=identity["benchmark_driver_fingerprint"],
        evidence_fields=normalized_fields,
        evidence_schema_signature=schema_signature,
        fingerprint=canonical_fingerprint(identity),
    )


def validate_benchmark_record(
    record: Mapping[str, Any], expected: BenchmarkIdentity, /
) -> None:
    """Reject a stored record that does not describe the current executable evidence."""
    identity = record.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("Benchmark record is missing its identity.")
    expected_identity = expected.to_dict()
    if set(identity) != set(expected_identity):
        raise ValueError(
            "Benchmark identity field set does not match the current schema."
        )
    evidence_schema = identity["evidence_schema"]
    if not isinstance(evidence_schema, Mapping) or set(evidence_schema) != {
        "fields",
        "signature",
    }:
        raise ValueError("Benchmark evidence-schema field set is invalid.")
    if identity["source_build_fingerprint"] != expected.source_build_fingerprint:
        raise ValueError(
            "Benchmark record source/build fingerprint does not match current sources."
        )
    if identity["benchmark_driver_fingerprint"] != expected.benchmark_driver_fingerprint:
        raise ValueError(
            "Benchmark record driver fingerprint does not match the current driver."
        )
    if (
        evidence_schema["fields"] != list(expected.evidence_fields)
        or evidence_schema["signature"] != expected.evidence_schema_signature
    ):
        raise ValueError(
            "Benchmark record evidence field set/signature does not match current evidence."
        )
    if identity["fingerprint"] != expected.fingerprint:
        raise ValueError(
            "Benchmark record identity fingerprint does not match current evidence."
        )
    cases = record.get("cases")
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        raise ValueError("Benchmark record cases must be a sequence.")
    expected_fields = set(expected.evidence_fields)
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"Benchmark case {index} must be a mapping.")
        evidence = case.get("last_step_evidence")
        if not isinstance(evidence, Mapping) or set(evidence) != expected_fields:
            raise ValueError(
                f"Benchmark case {index} evidence field set does not match "
                "the recorded schema."
            )


def _repository_root(project_root: Path, /) -> Path:
    if not isinstance(project_root, Path):
        raise TypeError("Project root must be a pathlib.Path.")
    root = project_root.resolve()
    if not root.is_dir() or not (root / "phydrax").is_dir():
        raise FileNotFoundError(
            "Project root must be a directory containing the phydrax package."
        )
    return root


def _file_records(root: Path, paths: Iterable[Path], /) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(
        set(paths), key=lambda candidate: candidate.relative_to(root).as_posix()
    ):
        before = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise RuntimeError(f"Source/build input changed while hashing: {path}")
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": after.st_size,
                "sha256": digest,
            }
        )
    return records


def installed_package_fingerprint() -> str:
    """Fingerprint normalized installed distribution names and versions."""
    packages: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        raw_name = distribution.metadata["Name"]
        if not raw_name:
            continue
        name = _PACKAGE_SEPARATOR.sub("-", raw_name).lower()
        version = distribution.version
        if name in packages and packages[name] != version:
            raise ValueError(
                f"Installed distribution {name!r} has conflicting versions "
                f"{packages[name]!r} and {version!r}."
            )
        packages[name] = version
    return canonical_fingerprint(sorted(packages.items()))


def _windows_cuda_provenance() -> dict[str, Any] | None:
    """Observe owned runtime metadata and effective options, never infer defaults."""
    if platform.system() != "Windows":
        return None
    try:
        importlib.metadata.version("phydrax-cuda13-pjrt")
    except importlib.metadata.PackageNotFoundError:
        return None
    from phydrax_cuda13_pjrt.plugin import bootstrap_state
    from phydrax_cuda13_pjrt.runtime import installation_record

    installed = installation_record()
    state = bootstrap_state()
    identity = None
    if state.status == "registered":
        from phydrax_cuda13_pjrt.runtime import runtime_identity

        identity = runtime_identity()._asdict()
    return {
        "distribution": installed.distribution,
        "version": installed.version,
        "cuda_major": installed.cuda_major,
        "jax_version": installed.jax_version,
        "jaxlib_version": installed.jaxlib_version,
        "build_id": installed.build_id,
        "manifest_path": str(installed.manifest_path),
        "runtime_identity": identity,
        "assets": [
            {
                "path": str(asset.path),
                "sha256": asset.sha256,
                "size": asset.size,
                "role": asset.role,
            }
            for asset in installed.assets
        ],
        "capabilities": list(installed.capabilities),
        "issues": list(installed.issues),
        "bootstrap_status": state.status,
        "bootstrap_error": state.error,
        "effective_allocator": state.allocator,
        "effective_preallocate": state.preallocate,
    }


def capture_environment() -> RuntimeEnvironment:
    """Capture deterministic comparison-relevant runtime evidence."""
    devices = tuple(
        sorted(
            (
                DeviceEnvironment(
                    device.platform,
                    device.device_kind,
                    device_platform(device),
                    device_vendor(device),
                    device.client.platform_version,
                    device.process_index,
                    device.id,
                    device.local_hardware_id
                    if device.process_index == jax.process_index()
                    else None,
                )
                for device in jax.devices()
            ),
            key=lambda device: (device.process_index, device.device_id),
        )
    )
    performance_environment = tuple(
        (key, os.environ.get(key)) for key in _PERFORMANCE_ENVIRONMENT_KEYS
    )
    python_version = platform.python_version()
    phydrax_version = importlib.metadata.version("phydrax")
    package_fingerprint = installed_package_fingerprint()
    # SDK distribution families and the HIP client's packed runtime version are
    # separate provenance: ROCm 10 wheels can report a HIP 7 runtime version.
    rocm_packages = tuple(
        sorted(
            (
                _PACKAGE_SEPARATOR.sub("-", distribution.metadata["Name"]).lower(),
                distribution.version,
            )
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"]
            and _PACKAGE_SEPARATOR.sub("-", distribution.metadata["Name"])
            .lower()
            .startswith(("jax-rocm", "rocm", "phydrax-rocm"))
        )
    )
    backend = jax.default_backend()
    x64_enabled = bool(pxconfig.x64_enabled())
    default_float_dtype = str(jax.dtypes.canonicalize_dtype(np.float64))
    patch_identity = frontend_index_patch_identity()
    frontend_index_patch = (
        None if patch_identity is None else tuple(sorted(patch_identity.items()))
    )
    windows_cuda = _windows_cuda_provenance()
    evidence = {
        "python_version": python_version,
        "phydrax_version": phydrax_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count() or 1,
        "numpy_version": np.__version__,
        "jaxlib_version": jaxlib.__version__,
        "default_float_dtype": default_float_dtype,
        "package_fingerprint": package_fingerprint,
        "rocm_packages": dict(rocm_packages),
        "frontend_index_patch": patch_identity,
        "windows_cuda_runtime": windows_cuda,
        "jax": {
            "version": jax.__version__,
            "backend": backend,
            "x64_enabled": x64_enabled,
            "devices": [device.to_dict() for device in devices],
        },
        "performance_environment": dict(performance_environment),
    }
    return RuntimeEnvironment(
        python_version=python_version,
        phydrax_version=phydrax_version,
        numpy_version=np.__version__,
        jax_version=jax.__version__,
        jaxlib_version=jaxlib.__version__,
        platform=evidence["platform"],
        machine=evidence["machine"],
        processor=evidence["processor"],
        logical_cpus=evidence["logical_cpus"],
        backend=backend,
        x64_enabled=x64_enabled,
        default_float_dtype=default_float_dtype,
        devices=devices,
        performance_environment=performance_environment,
        package_fingerprint=package_fingerprint,
        rocm_packages=rocm_packages,
        frontend_index_patch=frontend_index_patch,
        windows_cuda_runtime=(
            None
            if windows_cuda is None
            else json.dumps(windows_cuda, sort_keys=True, allow_nan=False)
        ),
        fingerprint=canonical_fingerprint(evidence),
    )


def _analysis_integer(analysis: Mapping[str, float] | None, key: str, /) -> int | None:
    if analysis is None or key not in analysis:
        return None
    value = float(analysis[key])
    # HandleCustomCall explicitly uses -1 for work it cannot model, not zero.
    # https://github.com/openxla/xla/blob/main/xla/service/hlo_cost_analysis.cc
    if value == -1.0:
        return None
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"Compiler analysis field {key!r} must be finite and nonnegative."
        )
    return round(value)


__all__ = [
    "BenchmarkIdentity",
    "CompilationTiming",
    "CompilerEvidence",
    "DeviceEnvironment",
    "DurationDistribution",
    "PairedBenchmarkResult",
    "RuntimeEnvironment",
    "benchmark_driver_fingerprint",
    "capture_benchmark_identity",
    "capture_environment",
    "compiler_evidence",
    "installed_build_fingerprint",
    "installed_package_fingerprint",
    "logical_array_bytes",
    "measure_host",
    "measure_lower_and_compile",
    "measure_paired_alternating",
    "measure_repeated",
    "measure_synchronized",
    "source_build_fingerprint",
    "synchronize",
    "validate_benchmark_record",
]
