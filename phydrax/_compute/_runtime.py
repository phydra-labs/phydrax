#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Core native compute loader, C ABI registry, LP64 BLAS dispatch, and CPU XLA FFI."""

from __future__ import annotations

import ctypes
import functools
import importlib
import importlib.metadata
import importlib.util
import threading
from collections.abc import Callable, Mapping
from enum import IntEnum
from pathlib import Path
from typing import Any, final

import numpy as np

from .._config_environment import LIBRARY_ENVIRONMENT
from .._config_state import library_input


class ComputeUnavailableError(ImportError):
    """The native compute library is not installed or cannot be loaded."""


class ComputeError(RuntimeError):
    """The native compute library refused a call for resource or internal reasons."""

    def __init__(self, status: ComputeStatus, message: str, /) -> None:
        super().__init__(f"{message} (compute status {status.name})")
        self.status = status


class ComputeStatus(IntEnum):
    """Call status codes of the unified compute C ABI."""

    OK = 0
    INVALID_ARGUMENT = 1
    NONFINITE_INPUT = 2
    RANGE_ERROR = 3
    DEGENERATE_INPUT = 4
    INVALID_INPUT = 5
    CAPACITY_EXCEEDED = 6
    UNRESOLVED = 7
    TIMEOUT = 8
    INTERNAL_ERROR = 9
    ALLOCATION_FAILURE = 10
    INDEX_RANGE_ERROR = 11
    NOT_INITIALIZED = 12


_P = ctypes.c_void_p
_I32 = ctypes.c_int32
_I64 = ctypes.c_int64

_ParallelChunkCallback = ctypes.CFUNCTYPE(_I32, _P, _I64, _I64, _I64)

_LOAD_LOCK = threading.Lock()
_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {}

_FFI_REGISTER_LOCK = threading.Lock()
_REGISTERED_FFI_TARGETS: dict[str, int] = {}

_PYCAPSULE_GET_NAME: Any = ctypes.pythonapi.PyCapsule_GetName
_PYCAPSULE_GET_NAME.restype = ctypes.c_char_p
_PYCAPSULE_GET_NAME.argtypes = (ctypes.py_object,)

_PYCAPSULE_GET_POINTER: Any = ctypes.pythonapi.PyCapsule_GetPointer
_PYCAPSULE_GET_POINTER.restype = ctypes.c_void_p
_PYCAPSULE_GET_POINTER.argtypes = (ctypes.py_object, ctypes.c_char_p)


class _PhxBlasTable(ctypes.Structure):
    """Mirror of ``struct phx_blas_table`` in ``phx_compute_base.h``."""

    _fields_ = (
        ("spotrf_", _P),
        ("dpotrf_", _P),
        ("cpotrf_", _P),
        ("zpotrf_", _P),
        ("strsm_", _P),
        ("dtrsm_", _P),
        ("ctrsm_", _P),
        ("ztrsm_", _P),
        ("ssyrk_", _P),
        ("dsyrk_", _P),
        ("cherk_", _P),
        ("zherk_", _P),
        ("sgemm_", _P),
        ("dgemm_", _P),
        ("cgemm_", _P),
        ("zgemm_", _P),
        ("dgeqp3_", _P),
        ("zgeqp3_", _P),
    )


_LAPACK_CAPSULES: tuple[tuple[str, str], ...] = (
    ("spotrf_", "spotrf"),
    ("dpotrf_", "dpotrf"),
    ("cpotrf_", "cpotrf"),
    ("zpotrf_", "zpotrf"),
    ("dgeqp3_", "dgeqp3"),
    ("zgeqp3_", "zgeqp3"),
)

_BLAS_CAPSULES: tuple[tuple[str, str], ...] = (
    ("strsm_", "strsm"),
    ("dtrsm_", "dtrsm"),
    ("ctrsm_", "ctrsm"),
    ("ztrsm_", "ztrsm"),
    ("ssyrk_", "ssyrk"),
    ("dsyrk_", "dsyrk"),
    ("cherk_", "cherk"),
    ("zherk_", "zherk"),
    ("sgemm_", "sgemm"),
    ("dgemm_", "dgemm"),
    ("cgemm_", "cgemm"),
    ("zgemm_", "zgemm"),
)


def register_signatures(signatures: Mapping[str, tuple[Any, tuple[Any, ...]]], /) -> None:
    """Register native compute C ABI entry-point signatures into the central loader."""
    with _LOAD_LOCK:
        for name, signature in signatures.items():
            existing = _SIGNATURES.get(name)
            if existing is not None and existing != signature:
                raise ValueError(
                    f"Conflicting compute C ABI signature registration for {name!r}."
                )
            _SIGNATURES[name] = signature


def _library_input_compute() -> str:
    return (library_input("compute") or "").strip()


def _library_location(configured: str, /) -> Path | str:
    """Return the library path, or the reason it is unavailable."""
    env_key = LIBRARY_ENVIRONMENT["compute"]
    if configured:
        path = Path(configured)
        if not path.is_file():
            return f"{env_key} names a missing compute library: {configured!r}."
        return path
    if importlib.util.find_spec("phydrax_compute") is None:
        return (
            "The compute library is unavailable: install the optional "
            "'phydrax[compute]' extra or set "
            f"{env_key} to libphydrax_compute."
        )
    try:
        path = Path(importlib.import_module("phydrax_compute").library_path())
    except (ImportError, OSError, AttributeError) as error:
        return f"The packaged compute library is unavailable: {error}"
    if not path.is_file():
        return f"The packaged compute library is missing: {str(path)!r}."
    return path


@final
class ComputeLibrary:
    """Loaded native compute shared library with typed C entry points and FFI metadata."""

    __slots__ = (
        "_functions",
        "_library",
        "_lock",
        "blas_registered",
        "build_hash",
        "ffi_handlers",
        "has_xla_ffi",
        "path",
        "version",
    )

    def __init__(
        self,
        library: ctypes.CDLL,
        functions: Mapping[str, Callable[..., object]],
        path: Path,
        version: str,
        build_hash: str,
        *,
        has_xla_ffi: bool,
        blas_registered: bool,
        ffi_handlers: tuple[tuple[str, int], ...],
    ) -> None:
        self._library = library
        self._functions: dict[str, Any] = dict(functions)
        self._lock = threading.Lock()
        self.path = path
        self.version = version
        self.build_hash = build_hash
        self.has_xla_ffi = has_xla_ffi
        self.blas_registered = blas_registered
        self.ffi_handlers = ffi_handlers

    def __getitem__(self, name: str, /) -> Any:
        existing = self._functions.get(name)
        if existing is not None:
            return existing
        with _LOAD_LOCK:
            signature = _SIGNATURES.get(name)
        if signature is None:
            raise KeyError(name)
        with self._lock:
            existing = self._functions.get(name)
            if existing is not None:
                return existing
            try:
                function = self._library[name]
            except AttributeError as error:
                raise ComputeUnavailableError(
                    f"compute library {str(self.path)!r} lacks C ABI symbol {name!r}; "
                    "install the phydrax-compute release of this phydrax."
                ) from error
            restype, argtypes = signature
            function.restype = restype
            function.argtypes = argtypes
            self._functions[name] = function
            return function


def _identity_text(
    function: Callable[[], object], symbol: str, path: Path, /
) -> tuple[str | None, str | None]:
    """Decode one required non-null ASCII identity string, or return its error."""
    raw = function()
    if not isinstance(raw, bytes):
        return None, f"compute library {str(path)!r} returned null from {symbol}."
    try:
        value = raw.decode("ascii")
    except UnicodeDecodeError:
        return None, f"compute library {str(path)!r} returned non-ASCII {symbol}."
    if not value:
        return None, f"compute library {str(path)!r} returned an empty {symbol}."
    return value, None


def _extract_capsule_pointer(capi: Mapping[str, object], symbol: str, /) -> int | str:
    capsule = capi.get(symbol)
    if capsule is None:
        return f"SciPy Cython C API lacks required symbol {symbol!r}."
    name = _PYCAPSULE_GET_NAME(capsule)
    if not isinstance(name, bytes):
        return f"SciPy Cython capsule for {symbol!r} has no valid signature name."
    pointer = _PYCAPSULE_GET_POINTER(capsule, name)
    if not pointer:
        return f"SciPy Cython capsule for {symbol!r} returned a null pointer."
    return int(pointer)


def _build_scipy_blas_table() -> _PhxBlasTable | str:
    """Extract LP64 BLAS/LAPACK C function pointers from SciPy Cython capsules."""
    try:
        cython_blas: Any = importlib.import_module("scipy.linalg.cython_blas")
        cython_lapack: Any = importlib.import_module("scipy.linalg.cython_lapack")
    except ImportError as error:
        return f"SciPy Cython BLAS/LAPACK capsules are unavailable: {error}"

    blas_capi = cython_blas.__pyx_capi__
    lapack_capi = cython_lapack.__pyx_capi__
    pointers: dict[str, int] = {}
    for field_name, symbol in _LAPACK_CAPSULES:
        extracted = _extract_capsule_pointer(lapack_capi, symbol)
        if isinstance(extracted, str):
            return extracted
        pointers[field_name] = extracted
    for field_name, symbol in _BLAS_CAPSULES:
        extracted = _extract_capsule_pointer(blas_capi, symbol)
        if isinstance(extracted, str):
            return extracted
        pointers[field_name] = extracted
    return _PhxBlasTable(**pointers)


def _discover_ffi_handlers(
    functions: Mapping[str, Any], path: Path, /
) -> tuple[tuple[str, int], ...] | str:
    count = int(functions["phx_compute_ffi_handler_count"]())
    if count < 0:
        return f"compute library {str(path)!r} reported a negative FFI handler count."
    handlers: list[tuple[str, int]] = []
    for index in range(count):
        raw_name = functions["phx_compute_ffi_handler_name"](index)
        raw_ptr = functions["phx_compute_ffi_handler_ptr"](index)
        if not isinstance(raw_name, bytes) or not raw_ptr:
            return (
                f"compute library {str(path)!r} returned an invalid FFI handler "
                f"entry at index {index}."
            )
        try:
            name = raw_name.decode("ascii")
        except UnicodeDecodeError:
            return (
                f"compute library {str(path)!r} returned a non-ASCII FFI handler "
                f"name at index {index}."
            )
        handlers.append((name, int(raw_ptr)))
    return tuple(handlers)


_BASE_SIGNATURE_NAMES: frozenset[str] = frozenset(
    (
        "phx_compute_version",
        "phx_compute_build_hash",
        "phx_compute_self_test",
        "phx_compute_has_xla_ffi",
        "phx_compute_ffi_handler_count",
        "phx_compute_ffi_handler_name",
        "phx_compute_ffi_handler_ptr",
        "phx_compute_register_blas_table",
        "phx_compute_blas_registered",
        "phx_compute_parallel_for",
    )
)


def _bind(library: ctypes.CDLL, path: Path, /) -> ComputeLibrary | str:
    """Bind C ABI symbols, verify release/FP arithmetic, and register SciPy BLAS."""
    functions: dict[str, Any] = {}
    missing: list[str] = []
    with _LOAD_LOCK:
        registered_signatures = tuple(_SIGNATURES.items())
    for name, (restype, argtypes) in registered_signatures:
        # ctypes reports an unresolved symbol only as AttributeError.
        try:
            function = library[name]
        except AttributeError:
            if name in _BASE_SIGNATURE_NAMES:
                missing.append(name)
            continue
        function.restype = restype
        function.argtypes = argtypes
        functions[name] = function
    if missing:
        return (
            f"compute library {str(path)!r} lacks C ABI symbols "
            f"{', '.join(missing)}; install the phydrax-compute release of this phydrax."
        )

    version, error = _identity_text(
        functions["phx_compute_version"], "phx_compute_version", path
    )
    if error is not None or version is None:
        return error or f"compute library {str(path)!r} returned an invalid version."

    build_hash, error = _identity_text(
        functions["phx_compute_build_hash"], "phx_compute_build_hash", path
    )
    if error is not None or build_hash is None:
        return error or f"compute library {str(path)!r} returned an invalid build hash."
    if len(build_hash) != 64 or any(
        character not in "0123456789abcdef" for character in build_hash
    ):
        return (
            f"compute library {str(path)!r} returned an invalid phx_compute_build_hash."
        )

    try:
        required = importlib.metadata.version("phydrax")
    except importlib.metadata.PackageNotFoundError:
        return (
            "The compute release cannot be verified: phydrax distribution "
            "metadata is not installed."
        )
    if version != required:
        return (
            f"compute library {str(path)!r} is release {version}, but phydrax "
            f"{required} requires phydrax-compute=={required}."
        )

    failed_check = _I32(0)
    if functions["phx_compute_self_test"](ctypes.byref(failed_check)):
        reasons = {
            1: "binary64 rounding is not to nearest even",
            2: "a product and a sum are fused into one operation",
            3: "subnormal numbers are flushed to zero",
            4: "Threefry2x32 reference vector differs from its recorded bits",
        }
        reason = reasons.get(
            failed_check.value, "the deterministic arithmetic self-test failed"
        )
        return (
            f"compute library {str(path)!r} fails its deterministic arithmetic "
            f"self-test: {reason}."
        )

    table = _build_scipy_blas_table()
    if isinstance(table, str):
        return f"compute library {str(path)!r} BLAS initialization failed: {table}"
    blas_status = ComputeStatus(
        functions["phx_compute_register_blas_table"](ctypes.byref(table))
    )
    if blas_status is not ComputeStatus.OK:
        return (
            f"compute library {str(path)!r} rejected the SciPy LP64 BLAS/LAPACK "
            f"dispatch table ({blas_status.name})."
        )
    blas_registered = bool(functions["phx_compute_blas_registered"]())

    has_xla_ffi = bool(functions["phx_compute_has_xla_ffi"]())
    discovered = _discover_ffi_handlers(functions, path)
    if isinstance(discovered, str):
        return discovered

    return ComputeLibrary(
        library,
        functions,
        path,
        version,
        build_hash,
        has_xla_ffi=has_xla_ffi,
        blas_registered=blas_registered,
        ffi_handlers=discovered,
    )


@functools.cache
def _resolve(configured: str, /) -> ComputeLibrary | str:
    location = _library_location(configured)
    if isinstance(location, str):
        return location
    # ctypes reports every loader failure as OSError; it is the only signal.
    try:
        library = ctypes.CDLL(str(location))
    except OSError as error:
        return f"compute library {str(location)!r} cannot be loaded: {error}"
    return _bind(library, location)


def _current() -> ComputeLibrary | str:
    return _resolve(_library_input_compute())


def compute_available() -> bool:
    """Whether the native compute library can be loaded."""
    return not isinstance(_current(), str)


def load_compute() -> ComputeLibrary:
    """Return the loaded compute library or raise :class:`ComputeUnavailableError`."""
    resolved = _current()
    if isinstance(resolved, str):
        raise ComputeUnavailableError(resolved)
    return resolved


def _load_library() -> ComputeLibrary:
    """Load compute while honoring monkeypatches on ``phydrax._compute.load_compute``."""
    from .. import _compute

    override = _compute.load_compute
    if override is load_compute:
        return load_compute()
    resolved = override()
    if isinstance(resolved, ComputeLibrary):
        return resolved
    raise TypeError("phydrax._compute.load_compute must return a ComputeLibrary.")


def compute_identity() -> str:
    """Library release and source build hash: ``phydrax-compute <release> <sha256>``."""
    library = _load_library()
    return f"phydrax-compute {library.version} {library.build_hash}"


def register_cpu_ffi_targets() -> tuple[str, ...]:
    """Register every exported CPU XLA FFI target with JAX (idempotent, thread-safe)."""
    library = _load_library()
    if not library.has_xla_ffi or not library.ffi_handlers:
        return ()
    import jax.ffi

    with _FFI_REGISTER_LOCK:
        for name, pointer in library.ffi_handlers:
            if _REGISTERED_FFI_TARGETS.get(name) == pointer:
                continue
            jax.ffi.register_ffi_target(
                name,
                jax.ffi.pycapsule(ctypes.c_void_p(pointer)),
                platform="cpu",
            )
            _REGISTERED_FFI_TARGETS[name] = pointer
    return tuple(name for name, _ in library.ffi_handlers)


_CALLER_INPUT_STATUSES = frozenset(
    (
        ComputeStatus.NONFINITE_INPUT,
        ComputeStatus.RANGE_ERROR,
        ComputeStatus.DEGENERATE_INPUT,
        ComputeStatus.INVALID_ARGUMENT,
        ComputeStatus.INVALID_INPUT,
    )
)


def _raise_for_call(
    status: int,
    operation: str,
    /,
    *,
    contracts: Mapping[ComputeStatus, str] | None = None,
) -> None:
    """Raise the error a native compute call status reports."""
    code = ComputeStatus(status)
    contract = None if contracts is None else contracts.get(code)
    match code:
        case ComputeStatus.OK:
            return
        case _ if contract is not None:
            message = f"{operation}: {contract}"
            if code in _CALLER_INPUT_STATUSES:
                raise ValueError(message)
            if code is ComputeStatus.INDEX_RANGE_ERROR:
                raise OverflowError(message)
            raise ComputeError(code, message)
        case ComputeStatus.NONFINITE_INPUT:
            raise ValueError(f"{operation}: inputs must be finite.")
        case ComputeStatus.RANGE_ERROR:
            raise ValueError(f"{operation}: input value out of supported range.")
        case ComputeStatus.DEGENERATE_INPUT:
            raise ValueError(f"{operation}: input is numerically degenerate.")
        case ComputeStatus.INVALID_ARGUMENT | ComputeStatus.INVALID_INPUT:
            raise ValueError(f"{operation}: invalid input ({code.name}).")
        case ComputeStatus.CAPACITY_EXCEEDED:
            raise ComputeError(code, f"{operation}: caller output buffer is too small")
        case ComputeStatus.INDEX_RANGE_ERROR:
            raise OverflowError(
                f"{operation}: native index representation is insufficient."
            )
        case ComputeStatus.TIMEOUT:
            raise ComputeError(code, f"{operation}: native operation timed out")
        case ComputeStatus.NOT_INITIALIZED:
            raise ComputeError(code, f"{operation}: native state is not initialized")
        case (
            ComputeStatus.UNRESOLVED
            | ComputeStatus.ALLOCATION_FAILURE
            | ComputeStatus.INTERNAL_ERROR
        ):
            raise ComputeError(code, f"{operation}: native operation did not complete")
        case _:
            raise ValueError(f"Unknown compute status {status}.")


def _int32_argument(value: object, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    result = int(value)
    bounds = np.iinfo(np.int32)
    if result < bounds.min or result > bounds.max:
        raise OverflowError(f"{name} exceeds the native int32 range.")
    return result


def _nonnegative_capacity(value: object, name: str, maximum: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    capacity = int(value)
    if capacity < 0:
        raise ValueError(f"{name} must be nonnegative.")
    if capacity > maximum:
        raise OverflowError(f"{name} exceeds the native index range.")
    return capacity


def parallel_for(
    count: int,
    body: Callable[[int, int, int], ComputeStatus | int | None],
    /,
    *,
    chunk_size: int = 64,
    parallelism: int = 1,
) -> ComputeStatus:
    """Run disjoint indexed chunks through the native compute worker pool.

    A forked child that inherited a worker pool returns ``INTERNAL_ERROR``
    without calling ``body``. Inline-only parent calls do not create a pool.
    """
    if not callable(body):
        raise TypeError("body must be callable.")
    int64_max = int(np.iinfo(np.int64).max)
    item_count = _nonnegative_capacity(count, "count", int64_max)
    chunk_extent = _nonnegative_capacity(chunk_size, "chunk_size", int64_max)
    if chunk_extent == 0:
        raise ValueError("chunk_size must be positive.")
    workers = _int32_argument(parallelism, "parallelism")
    if workers <= 0:
        raise ValueError("parallelism must be positive.")

    callback_errors: dict[int, BaseException] = {}

    def dispatch(_context: object, begin: int, end: int, chunk_index: int) -> int:
        try:
            result = body(begin, end, chunk_index)
            if result is None:
                return int(ComputeStatus.OK)
            if isinstance(result, bool) or not isinstance(result, (int, np.integer)):
                raise TypeError("parallel callback must return None or a compute status.")
            return int(ComputeStatus(int(result)))
        except BaseException as exc:
            callback_errors.setdefault(chunk_index, exc)
            return int(ComputeStatus.INTERNAL_ERROR)

    native_callback = _ParallelChunkCallback(dispatch)
    status = ComputeStatus(
        _load_library()["phx_compute_parallel_for"](
            item_count, chunk_extent, workers, native_callback, None
        )
    )
    if callback_errors:
        raise callback_errors[min(callback_errors)]
    return status


register_signatures(
    {
        "phx_compute_version": (ctypes.c_char_p, ()),
        "phx_compute_build_hash": (ctypes.c_char_p, ()),
        "phx_compute_self_test": (_I32, (ctypes.POINTER(_I32),)),
        "phx_compute_has_xla_ffi": (_I32, ()),
        "phx_compute_ffi_handler_count": (_I64, ()),
        "phx_compute_ffi_handler_name": (ctypes.c_char_p, (_I64,)),
        "phx_compute_ffi_handler_ptr": (_P, (_I64,)),
        "phx_compute_register_blas_table": (_I32, (_P,)),
        "phx_compute_blas_registered": (_I32, ()),
        "phx_compute_parallel_for": (
            _I32,
            (_I64, _I64, _I32, _ParallelChunkCallback, _P),
        ),
    }
)


__all__ = [
    "ComputeError",
    "ComputeLibrary",
    "ComputeStatus",
    "ComputeUnavailableError",
    "compute_available",
    "compute_identity",
    "load_compute",
    "parallel_for",
    "register_cpu_ffi_targets",
    "register_signatures",
]
