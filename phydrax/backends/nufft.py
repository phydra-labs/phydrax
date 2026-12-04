#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional runtime-loaded ``finufft`` / ``cufinufft`` NUFFT provider."""

from __future__ import annotations

import importlib
import importlib.util
import math
from types import ModuleType
from typing import Any

import numpy as np

from ._availability import (
    import_backend_module,
    module_native_libraries,
    probe_backend,
)
from ._types import (
    AbstractExternalBackend,
    BackendAvailability,
    BackendCapabilities,
    BackendDistributionCapabilities,
)


NUFFT_CAPABILITIES = BackendCapabilities(
    backend="finufft",
    problem_kinds=(
        "spectral.nufft.type1",
        "spectral.nufft.type2",
        "spectral.nufft.type3",
    ),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("float32", "float64"),
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=False,
)

CUFINUFFT_CAPABILITIES = BackendCapabilities(
    backend="cufinufft",
    problem_kinds=(
        "spectral.nufft.type1",
        "spectral.nufft.type2",
        "spectral.nufft.type3",
    ),
    execution="device",
    host_only=False,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("float32", "float64"),
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=False,
    distribution=BackendDistributionCapabilities(
        array_model="global",
        scopes=("single_device",),
        platforms=("cuda",),
        transformations=("jit",),
    ),
)

_FINUFFT_REQUIREMENT = "install phydrax[nufft]"
_CUFINUFFT_REQUIREMENT = "install phydrax[nufft] with cufinufft on a CUDA JAX runtime"
_SOURCE_AXES = ("x", "y", "z")
_TARGET_AXES = ("s", "t", "u")
_TWO_PI = 2.0 * math.pi


def nufft_availability() -> BackendAvailability:
    """Probe CPU ``finufft`` lazily without importing it at package import."""
    return probe_backend(
        NUFFT_CAPABILITIES,
        module="finufft",
        requirement=_FINUFFT_REQUIREMENT,
        distributions=("finufft",),
    )


def cufinufft_availability() -> BackendAvailability:
    """Probe GPU ``cufinufft`` lazily while respecting the CUDA environment gate."""
    return probe_backend(
        CUFINUFFT_CAPABILITIES,
        module="cufinufft",
        requirement=_CUFINUFFT_REQUIREMENT,
        distributions=("cufinufft",),
        device_platform="cuda",
        cuda_libraries=lambda: module_native_libraries("cufinufft"),
    )


class FINUFFTBackend(AbstractExternalBackend):
    """Lazy host FINUFFT inspection boundary."""

    @property
    def name(self) -> str:
        return "finufft"

    @property
    def capabilities(self) -> BackendCapabilities:
        return NUFFT_CAPABILITIES

    def availability(self, /) -> BackendAvailability:
        return nufft_availability()


class CuFINUFFTBackend(AbstractExternalBackend):
    """Lazy CUDA cuFINUFFT inspection boundary."""

    @property
    def name(self) -> str:
        return "cufinufft"

    @property
    def capabilities(self) -> BackendCapabilities:
        return CUFINUFFT_CAPABILITIES

    def availability(self, /) -> BackendAvailability:
        return cufinufft_availability()


def require_finufft(capability: str = "spectral.nufft.type1", /) -> ModuleType:
    """Import ``finufft`` or raise ``BackendUnavailableError`` for ``capability``."""
    return import_backend_module(nufft_availability(), capability, "finufft")


def require_cufinufft(capability: str = "spectral.nufft.type1", /) -> ModuleType:
    """Import ``cufinufft`` or raise ``BackendUnavailableError`` for ``capability``."""
    return import_backend_module(cufinufft_availability(), capability, "cufinufft")


def resolve_nufft_module(
    capability: str, /, *, prefer_gpu: bool = False
) -> tuple[ModuleType, bool]:
    """Select ``cufinufft`` on CUDA when available, otherwise require ``finufft``."""
    if prefer_gpu:
        gpu_availability = cufinufft_availability()
        if gpu_availability.available:
            return (
                import_backend_module(gpu_availability, capability, "cufinufft"),
                True,
            )
    return require_finufft(capability), False


def _precision_dtypes(
    complex_dtype: np.dtype[Any], /
) -> tuple[np.dtype[Any], np.dtype[Any], str]:
    resolved = np.dtype(complex_dtype)
    if resolved == np.dtype(np.complex64):
        return np.dtype(np.float32), np.dtype(np.complex64), "complex64"
    if resolved == np.dtype(np.complex128):
        return np.dtype(np.float64), np.dtype(np.complex128), "complex128"
    raise TypeError(f"FINUFFT requires complex64 or complex128; got {resolved.name}.")


def _wrap_periodic(points: np.ndarray, real_dtype: np.dtype[Any], /) -> np.ndarray:
    shifted = np.asarray(points, dtype=real_dtype) + real_dtype.type(math.pi)
    wrapped = np.mod(shifted, real_dtype.type(_TWO_PI)) - real_dtype.type(math.pi)
    return np.ascontiguousarray(wrapped, dtype=real_dtype)


def _prepare_device_transfer(
    arrays: tuple[np.ndarray, ...], use_gpu: bool, /
) -> tuple[tuple[Any, ...], ModuleType | None]:
    if not use_gpu or importlib.util.find_spec("cupy") is None:
        return arrays, None
    cupy = importlib.import_module("cupy")
    return tuple(cupy.asarray(array) for array in arrays), cupy


def _coord_kwargs(
    points: np.ndarray,
    axis_names: tuple[str, ...],
    real_dtype: np.dtype[Any],
    use_gpu: bool,
    /,
) -> tuple[dict[str, Any], ModuleType | None]:
    dimension = points.shape[1]
    columns = tuple(
        np.ascontiguousarray(points[:, axis], dtype=real_dtype)
        for axis in range(dimension)
    )
    transferred, cupy = _prepare_device_transfer(columns, use_gpu)
    return (
        {axis_names[axis]: transferred[axis] for axis in range(dimension)},
        cupy,
    )


def execute_nufft_type1(
    points: np.ndarray,
    strengths: np.ndarray,
    /,
    *,
    mode_shape: tuple[int, ...],
    sign: int,
    centered: bool,
    tolerance: float,
    prefer_gpu: bool = False,
) -> np.ndarray:
    """Execute FINUFFT/cuFINUFFT Type-1 transform with trailing payload batching."""
    real_dtype, complex_dtype, dtype_name = _precision_dtypes(strengths.dtype)
    payload = strengths.shape[1:]
    n_trans = math.prod(payload)
    point_count = points.shape[0]
    if n_trans == 0 or point_count == 0:
        return np.zeros((*mode_shape, *payload), dtype=complex_dtype)
    module, use_gpu = resolve_nufft_module("spectral.nufft.type1", prefer_gpu=prefer_gpu)
    wrapped = _wrap_periodic(points, real_dtype)
    coords, cupy = _coord_kwargs(wrapped, _SOURCE_AXES, real_dtype, use_gpu)
    flat = np.asarray(strengths, dtype=complex_dtype).reshape((point_count, n_trans))
    batched = (
        np.ascontiguousarray(flat[:, 0], dtype=complex_dtype)
        if n_trans == 1
        else np.ascontiguousarray(flat.T, dtype=complex_dtype)
    )
    (device_data,), _ = _prepare_device_transfer((batched,), use_gpu)
    modeord = 0 if centered else 1
    plan = module.Plan(
        1,
        mode_shape,
        n_trans=n_trans,
        eps=float(tolerance),
        isign=sign,
        dtype=dtype_name,
        modeord=modeord,
    )
    plan.setpts(**coords)
    raw = plan.execute(device_data)
    host = np.asarray(cupy.asnumpy(raw) if cupy is not None else raw, dtype=complex_dtype)
    if n_trans == 1:
        return np.ascontiguousarray(host.reshape((*mode_shape, *payload)))
    reordered = np.moveaxis(host.reshape((n_trans, *mode_shape)), 0, -1)
    return np.ascontiguousarray(reordered.reshape((*mode_shape, *payload)))


def execute_nufft_type2(
    points: np.ndarray,
    coefficients: np.ndarray,
    /,
    *,
    mode_shape: tuple[int, ...],
    sign: int,
    centered: bool,
    tolerance: float,
    prefer_gpu: bool = False,
) -> np.ndarray:
    """Execute FINUFFT/cuFINUFFT Type-2 transform with trailing payload batching."""
    real_dtype, complex_dtype, dtype_name = _precision_dtypes(coefficients.dtype)
    dimension = len(mode_shape)
    payload = coefficients.shape[dimension:]
    n_trans = math.prod(payload)
    point_count = points.shape[0]
    if n_trans == 0 or point_count == 0:
        return np.zeros((point_count, *payload), dtype=complex_dtype)
    module, use_gpu = resolve_nufft_module("spectral.nufft.type2", prefer_gpu=prefer_gpu)
    wrapped = _wrap_periodic(points, real_dtype)
    coords, cupy = _coord_kwargs(wrapped, _SOURCE_AXES, real_dtype, use_gpu)
    values = np.asarray(coefficients, dtype=complex_dtype).reshape((*mode_shape, n_trans))
    batched = (
        np.ascontiguousarray(values[..., 0], dtype=complex_dtype)
        if n_trans == 1
        else np.ascontiguousarray(np.moveaxis(values, -1, 0), dtype=complex_dtype)
    )
    (device_data,), _ = _prepare_device_transfer((batched,), use_gpu)
    modeord = 0 if centered else 1
    plan = module.Plan(
        2,
        mode_shape,
        n_trans=n_trans,
        eps=float(tolerance),
        isign=sign,
        dtype=dtype_name,
        modeord=modeord,
    )
    plan.setpts(**coords)
    raw = plan.execute(device_data)
    host = np.asarray(cupy.asnumpy(raw) if cupy is not None else raw, dtype=complex_dtype)
    if n_trans == 1:
        return np.ascontiguousarray(host.reshape((point_count, *payload)))
    reordered = np.moveaxis(host.reshape((n_trans, point_count)), 0, -1)
    return np.ascontiguousarray(reordered.reshape((point_count, *payload)))


def execute_nufft_type3(
    sources: np.ndarray,
    strengths: np.ndarray,
    targets: np.ndarray,
    /,
    *,
    sign: int,
    tolerance: float,
    prefer_gpu: bool = False,
) -> np.ndarray:
    """Execute FINUFFT/cuFINUFFT Type-3 transform with trailing payload batching."""
    real_dtype, complex_dtype, dtype_name = _precision_dtypes(strengths.dtype)
    dimension = sources.shape[1]
    source_count = sources.shape[0]
    target_count = targets.shape[0]
    payload = strengths.shape[1:]
    n_trans = math.prod(payload)
    if n_trans == 0 or source_count == 0 or target_count == 0:
        return np.zeros((target_count, *payload), dtype=complex_dtype)
    module, use_gpu = resolve_nufft_module("spectral.nufft.type3", prefer_gpu=prefer_gpu)
    src_coords, cupy = _coord_kwargs(sources, _SOURCE_AXES, real_dtype, use_gpu)
    tgt_coords, _ = _coord_kwargs(targets, _TARGET_AXES, real_dtype, use_gpu)
    flat = np.asarray(strengths, dtype=complex_dtype).reshape((source_count, n_trans))
    batched = (
        np.ascontiguousarray(flat[:, 0], dtype=complex_dtype)
        if n_trans == 1
        else np.ascontiguousarray(flat.T, dtype=complex_dtype)
    )
    (device_data,), _ = _prepare_device_transfer((batched,), use_gpu)
    plan = module.Plan(
        3,
        dimension,
        n_trans=n_trans,
        eps=float(tolerance),
        isign=sign,
        dtype=dtype_name,
    )
    plan.setpts(**src_coords, **tgt_coords)
    raw = plan.execute(device_data)
    host = np.asarray(cupy.asnumpy(raw) if cupy is not None else raw, dtype=complex_dtype)
    if n_trans == 1:
        return np.ascontiguousarray(host.reshape((target_count, *payload)))
    reordered = np.moveaxis(host.reshape((n_trans, target_count)), 0, -1)
    return np.ascontiguousarray(reordered.reshape((target_count, *payload)))


__all__ = [
    "CUFINUFFT_CAPABILITIES",
    "CuFINUFFTBackend",
    "FINUFFTBackend",
    "NUFFT_CAPABILITIES",
    "cufinufft_availability",
    "execute_nufft_type1",
    "execute_nufft_type2",
    "execute_nufft_type3",
    "nufft_availability",
    "require_cufinufft",
    "require_finufft",
    "resolve_nufft_module",
]
