#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Core native meshcore loader, C ABI registry, and array marshaling."""

from __future__ import annotations

import ctypes
import functools
import importlib
import importlib.metadata
import importlib.util
import sys
import threading
from collections.abc import Callable, Mapping
from enum import IntEnum
from pathlib import Path
from typing import Any, final

import numpy as np

from .._config_environment import LIBRARY_ENVIRONMENT
from .._config_state import library_input


class MeshcoreUnavailableError(ImportError):
    """The native meshcore library is not installed or cannot be loaded."""


class MeshcoreError(RuntimeError):
    """The native meshcore library refused a call for resource or internal reasons."""

    def __init__(self, status: MeshcoreStatus, message: str, /) -> None:
        super().__init__(f"{message} (meshcore status {status.name})")
        self.status = status


class MeshcoreStatus(IntEnum):
    """Call and item status codes of the meshcore C ABI."""

    OK = 0
    INVALID_ARGUMENT = 1
    NONFINITE_INPUT = 2
    RANGE_ERROR = 3
    DEGENERATE_INPUT = 4
    INVALID_INPUT = 5
    CAPACITY_EXCEEDED = 6
    CONSTRAINT_INTERSECTION = 7
    UNRESOLVED = 8
    INTERNAL_ERROR = 9
    ALLOCATION_FAILURE = 10
    INDEX_RANGE_ERROR = 11
    STALE_GENERATION = 12
    IO_FAILURE = 13


_P = ctypes.c_void_p


_I32 = ctypes.c_int32


_I64 = ctypes.c_int64


_U64 = ctypes.c_uint64


_INTP_MAX = int(np.iinfo(np.intp).max)


_F64 = ctypes.c_double


_ParallelChunkCallback = ctypes.CFUNCTYPE(_I32, _P, _I64, _I64, _I64)


_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {}
_SIGNATURES_LOCK = threading.Lock()


def register_signatures(signatures: Mapping[str, tuple[Any, tuple[Any, ...]]], /) -> None:
    """Register native C ABI entry-point signatures into the central loader."""
    with _SIGNATURES_LOCK:
        for name, signature in signatures.items():
            existing = _SIGNATURES.get(name)
            if existing is not None and existing != signature:
                raise ValueError(
                    f"Conflicting meshcore C ABI signature registration for {name!r}."
                )
            _SIGNATURES[name] = signature


def _library_location(configured: str, /) -> Path | str:
    """Return the library path, or the reason it is unavailable."""

    if configured:
        path = Path(configured)
        if not path.is_file():
            return f"{LIBRARY_ENVIRONMENT['meshcore']} names a missing meshcore library: {configured!r}."
        return path
    if importlib.util.find_spec("phydrax_meshcore") is None:
        return (
            "The meshcore library is unavailable: install the optional "
            "'phydrax[meshcore]' extra or set "
            f"{LIBRARY_ENVIRONMENT['meshcore']} to libphydrax_meshcore."
        )
    try:
        path = Path(importlib.import_module("phydrax_meshcore").library_path())
    except (ImportError, OSError, AttributeError) as error:
        return f"The packaged meshcore library is unavailable: {error}"
    if not path.is_file():
        return f"The packaged meshcore library is missing: {str(path)!r}."
    return path


@final
class MeshcoreLibrary:
    """Loaded meshcore shared library with typed C entry points."""

    __slots__ = (
        "_functions",
        "_interval_capability_error",
        "_interval_capability_lock",
        "_interval_program_opcodes",
        "_implicit_face_proposals",
        "_implicit_face_proposals_checked",
        "_implicit_face_proposals_lock",
        "_library",
        "_lock",
        "build_hash",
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
        /,
    ) -> None:
        self._library = library
        self._functions: dict[str, Callable[..., object]] = dict(functions)
        self._lock = threading.Lock()
        self.path = path
        self.version = version
        self.build_hash = build_hash
        self._interval_program_opcodes: frozenset[int] | None = None
        self._interval_capability_error: str | None = None
        self._interval_capability_lock = threading.Lock()
        self._implicit_face_proposals: Any = None
        self._implicit_face_proposals_checked = False
        self._implicit_face_proposals_lock = threading.Lock()

    def __getitem__(self, name: str, /) -> Any:
        cached = self._functions.get(name)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._functions.get(name)
            if cached is not None:
                return cached
            with _SIGNATURES_LOCK:
                signature = _SIGNATURES.get(name)
            if signature is None:
                raise KeyError(name)
            restype, argtypes = signature
            try:
                function = self._library[name]
            except AttributeError as error:
                raise MeshcoreUnavailableError(
                    f"meshcore library {str(self.path)!r} lacks required symbol {name!r}."
                ) from error
            function.restype = restype
            function.argtypes = argtypes
            self._functions[name] = function
            return function

    def implicit_face_proposals(self, /) -> Any:
        """Resolve the optional proposal entry once for this loaded library."""
        if self._implicit_face_proposals_checked:
            return self._implicit_face_proposals
        with self._implicit_face_proposals_lock:
            if not self._implicit_face_proposals_checked:
                # ctypes reports a missing exported symbol as AttributeError.
                try:
                    function = self._library["phx_mc_implicit_face_proposals"]
                except AttributeError:
                    function = None
                if function is not None:
                    function.restype = _I32
                    function.argtypes = (_P, _I64, _P, _P, _I64, _P, _P, _P)
                self._implicit_face_proposals = function
                self._implicit_face_proposals_checked = True
            return self._implicit_face_proposals

    def interval_program_capabilities(self, /) -> frozenset[int]:
        """Read the required interval opcode capability mask once on first use."""
        if (cached := self._interval_program_opcodes) is not None:
            return cached
        with self._interval_capability_lock:
            if (cached := self._interval_program_opcodes) is not None:
                return cached
            if (error := self._interval_capability_error) is not None:
                raise MeshcoreUnavailableError(error)
            try:
                function = self._library["phx_mc_interval_program_capabilities"]
            except AttributeError as error:
                message = (
                    f"meshcore library {str(self.path)!r} lacks the required "
                    "phx_mc_interval_program_capabilities C ABI symbol."
                )
                self._interval_capability_error = message
                raise MeshcoreUnavailableError(message) from error
            function.restype = _I32
            function.argtypes = (_P,)
            mask_array = np.zeros((1,), dtype=np.uint64)
            status = function(mask_array.ctypes.data)
            _raise_for_call(status, "interval_program_capabilities")
            mask = int(mask_array[0])
            opcodes = frozenset(opcode for opcode in range(1, 64) if mask & (1 << opcode))
            self._interval_program_opcodes = opcodes
            return opcodes


def _identity_text(function: Callable[[], object], symbol: str, path: Path, /) -> Any:
    """Decode one required non-null ASCII identity string, or return its error."""

    raw = function()
    if not isinstance(raw, bytes):
        return None, f"meshcore library {str(path)!r} returned null from {symbol}."
    try:
        value = raw.decode("ascii")
    except UnicodeDecodeError:
        return None, f"meshcore library {str(path)!r} returned non-ASCII {symbol}."
    if not value:
        return None, f"meshcore library {str(path)!r} returned an empty {symbol}."
    return value, None


def _bind(library: ctypes.CDLL, path: Path, /) -> MeshcoreLibrary | str:
    """Bind every C ABI entry point and verify the release, or return the reason."""

    functions = {}
    missing = []
    with _SIGNATURES_LOCK:
        registered = tuple(_SIGNATURES.items())
    for name, (restype, argtypes) in registered:
        # ctypes reports an unresolved symbol only as AttributeError.
        try:
            function = library[name]
        except AttributeError:
            missing.append(name)
            continue
        function.restype = restype
        function.argtypes = argtypes
        functions[name] = function
    if missing:
        return (
            f"meshcore library {str(path)!r} lacks C ABI symbols "
            f"{', '.join(missing)}; install the phydrax-meshcore release of this phydrax."
        )
    version, error = _identity_text(functions["phx_mc_version"], "phx_mc_version", path)
    if error is not None:
        return error
    build_hash, error = _identity_text(
        functions["phx_mc_build_hash"], "phx_mc_build_hash", path
    )
    if error is not None:
        return error
    if len(build_hash) != 64 or any(
        character not in "0123456789abcdef" for character in build_hash
    ):
        return f"meshcore library {str(path)!r} returned an invalid phx_mc_build_hash."
    try:
        required = importlib.metadata.version("phydrax")
    except importlib.metadata.PackageNotFoundError:
        return (
            "The meshcore release cannot be verified: phydrax distribution "
            "metadata is not installed."
        )
    if version != required:
        return (
            f"meshcore library {str(path)!r} is release {version}, but phydrax "
            f"{required} requires phydrax-meshcore=={required}."
        )
    # The deterministic binary64 kernels give one result per input only under
    # the arithmetic they assume; a library without it is not this release.
    failed_check = _I32(0)
    if functions["phx_mc_deterministic_float_self_test"](ctypes.byref(failed_check)):
        reasons = {
            1: "binary64 rounding is not to nearest even",
            2: "a product and a sum are fused into one operation",
            3: "subnormal numbers are flushed to zero",
            4: "a kernel result differs from its recorded bits",
        }
        reason = reasons.get(failed_check.value, "the floating-point mode cannot be set")
        return (
            f"meshcore library {str(path)!r} fails its deterministic arithmetic "
            f"self-test: {reason}."
        )
    return MeshcoreLibrary(library, functions, path, version, build_hash)


@functools.cache
def _resolve(configured: str, /) -> MeshcoreLibrary | str:
    location = _library_location(configured)
    if isinstance(location, str):
        return location
    # ctypes reports every loader failure as OSError; it is the only signal.
    try:
        library = ctypes.CDLL(str(location))
    except OSError as error:
        return f"meshcore library {str(location)!r} cannot be loaded: {error}"
    return _bind(library, location)


def _current() -> MeshcoreLibrary | str:
    return _resolve((library_input("meshcore") or "").strip())


def meshcore_available() -> bool:
    """Whether the native meshcore library can be loaded."""

    return not isinstance(_current(), str)


def load_meshcore() -> MeshcoreLibrary:
    """Return the loaded meshcore library or raise :class:`MeshcoreUnavailableError`."""

    resolved = _current()
    if isinstance(resolved, str):
        raise MeshcoreUnavailableError(resolved)
    return resolved


def _load_library() -> MeshcoreLibrary:
    """Load meshcore while honoring monkeypatches on ``phydrax._meshcore.load_meshcore``."""
    package = sys.modules.get("phydrax._meshcore")
    if package is not None:
        override = getattr(package, "load_meshcore", None)
        if callable(override) and override is not load_meshcore:
            resolved = override()
            if isinstance(resolved, MeshcoreLibrary):
                return resolved
            raise TypeError(
                "phydrax._meshcore.load_meshcore must return a MeshcoreLibrary."
            )
    return load_meshcore()


def meshcore_identity() -> str:
    """Library release and source build hash: ``phydrax-meshcore <release> <sha256>``."""

    library = _load_library()
    return f"phydrax-meshcore {library.version} {library.build_hash}"


def meshcore_exact_domain() -> tuple[int, int]:
    """Binary exponent range ``(minimum, maximum)`` of exactly handled coordinates.

    Coordinates must be zero or have magnitude in ``[2**minimum, 2**maximum]``;
    weights use the doubled range.
    """

    library = _load_library()
    minimum = np.zeros((1,), dtype=np.int32)
    maximum = np.zeros((1,), dtype=np.int32)
    library["phx_mc_exact_domain"](minimum.ctypes.data, maximum.ctypes.data)
    return int(minimum[0]), int(maximum[0])


def _real_array(value: object, name: str, /) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == np.dtype(np.float64):
        return np.ascontiguousarray(array)
    if np.issubdtype(array.dtype, np.bool_) or not (
        np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be a real floating or integer array.")
    if np.issubdtype(array.dtype, np.integer) and np.any(
        (array > 2**53) | (array < -(2**53))
    ):
        raise ValueError(f"{name} integer values must be exactly representable.")
    return np.ascontiguousarray(array, dtype=np.float64)


def _index_array(value: object, name: str, /) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must be an integer array.")
    return array


def _points(value: object, name: str, width: int, /) -> np.ndarray:
    array = _real_array(value, name)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape (n, {width}).")
    return array


def _batched_points(
    arrays: tuple[object, ...], names: tuple[str, ...], width: int, /
) -> tuple[tuple[np.ndarray, ...], tuple[int, ...]]:
    converted = tuple(
        _real_array(value, name) for value, name in zip(arrays, names, strict=True)
    )
    for array, name in zip(converted, names, strict=True):
        if array.ndim < 1 or array.shape[-1] != width:
            raise ValueError(f"{name} must have shape (..., {width}).")
    leading = np.broadcast_shapes(*(array.shape[:-1] for array in converted))
    flat = tuple(
        np.ascontiguousarray(
            np.broadcast_to(array, leading + (width,)).reshape((-1, width)),
            dtype=np.float64,
        )
        for array in converted
    )
    return flat, leading


# Statuses that reject the caller's input; they raise ``ValueError``.
_CALLER_INPUT_STATUSES = frozenset(
    (
        MeshcoreStatus.NONFINITE_INPUT,
        MeshcoreStatus.RANGE_ERROR,
        MeshcoreStatus.DEGENERATE_INPUT,
        MeshcoreStatus.INVALID_ARGUMENT,
        MeshcoreStatus.INVALID_INPUT,
        MeshcoreStatus.CONSTRAINT_INTERSECTION,
    )
)


def _raise_for_call(
    status: int,
    operation: str,
    /,
    *,
    contracts: Mapping[MeshcoreStatus, str] | None = None,
) -> None:
    """Raise the error a native call status reports.

    The default texts state each status's library-wide contract. A call site
    whose kernel returns a status for a different contract (for example a
    certified error bound in place of the coordinate domain) names it through
    ``contracts``; the exception type stays the status's.
    """
    code = MeshcoreStatus(status)
    contract = None if contracts is None else contracts.get(code)
    match code:
        case MeshcoreStatus.OK:
            return
        case _ if contract is not None:
            message = f"{operation}: {contract}"
            if code in _CALLER_INPUT_STATUSES:
                raise ValueError(message)
            if code is MeshcoreStatus.INDEX_RANGE_ERROR:
                raise OverflowError(message)
            raise MeshcoreError(code, message)
        case MeshcoreStatus.NONFINITE_INPUT:
            raise ValueError(f"{operation}: inputs must be finite.")
        case MeshcoreStatus.RANGE_ERROR:
            raise ValueError(
                f"{operation}: coordinates must be zero or have magnitude in "
                "[2**-120, 2**120] (weights [2**-240, 2**240]) for exact evaluation."
            )
        case MeshcoreStatus.DEGENERATE_INPUT:
            raise ValueError(f"{operation}: the distinct points do not span the space.")
        case MeshcoreStatus.INVALID_ARGUMENT | MeshcoreStatus.INVALID_INPUT:
            raise ValueError(f"{operation}: invalid input ({code.name}).")
        case MeshcoreStatus.CONSTRAINT_INTERSECTION:
            raise ValueError(
                f"{operation}: constraint segments cross in their interiors."
            )
        case MeshcoreStatus.CAPACITY_EXCEEDED:
            raise MeshcoreError(code, f"{operation}: caller output buffer is too small")
        case MeshcoreStatus.INDEX_RANGE_ERROR:
            raise OverflowError(
                f"{operation}: native index representation is insufficient."
            )
        case MeshcoreStatus.STALE_GENERATION:
            raise MeshcoreError(code, f"{operation}: mesh generation is stale")
        case MeshcoreStatus.IO_FAILURE:
            raise MeshcoreError(code, f"{operation}: native scratch storage failed")
        case (
            MeshcoreStatus.UNRESOLVED
            | MeshcoreStatus.ALLOCATION_FAILURE
            | MeshcoreStatus.INTERNAL_ERROR
        ):
            raise MeshcoreError(code, f"{operation}: native operation did not complete")
        case _:
            raise ValueError(f"Unknown meshcore status {status}.")


def _native_integer_array(value: object, name: str, dtype: np.dtype, /) -> np.ndarray:
    array = _index_array(value, name)
    # Values already of the native dtype are in its range by construction.
    if array.dtype != dtype and array.size:
        bounds = np.iinfo(dtype)
        if array.dtype.kind == "u":
            if np.any(array > bounds.max):
                raise OverflowError(f"{name} exceeds the native integer range.")
        elif np.any(array < bounds.min) or np.any(array > bounds.max):
            raise OverflowError(f"{name} exceeds the native integer range.")
    return np.ascontiguousarray(array, dtype=dtype)


def graph_partition(
    offsets: object,
    neighbors: object,
    edge_weights: object,
    vertex_weights: object,
    part_targets: object,
    part_capacities: object,
    /,
    *,
    require_nonempty: bool,
    refinement_passes: int,
) -> np.ndarray:
    """Partition a symmetric weighted CSR graph without work quotas."""

    csr_offsets = _native_integer_array(offsets, "offsets", np.dtype(np.int64))
    adjacent = _native_integer_array(neighbors, "neighbors", np.dtype(np.int32))
    edges = _native_integer_array(edge_weights, "edge_weights", np.dtype(np.int64))
    vertices = _native_integer_array(vertex_weights, "vertex_weights", np.dtype(np.int64))
    targets = _native_integer_array(part_targets, "part_targets", np.dtype(np.int64))
    capacities = _native_integer_array(
        part_capacities, "part_capacities", np.dtype(np.int64)
    )
    if vertices.ndim != 1:
        raise ValueError("vertex_weights must have shape (n,).")
    vertex_count = vertices.shape[0]
    if (
        csr_offsets.shape != (vertex_count + 1,)
        or adjacent.ndim != 1
        or edges.shape != adjacent.shape
        or targets.ndim != 1
        or capacities.shape != targets.shape
    ):
        raise ValueError("CSR and partition weight arrays have incompatible shapes.")
    if not isinstance(require_nonempty, bool):
        raise TypeError("require_nonempty must be a bool.")
    if isinstance(refinement_passes, bool) or not isinstance(
        refinement_passes, (int, np.integer)
    ):
        raise TypeError("refinement_passes must be an integer.")
    passes = int(refinement_passes)
    if passes < 0 or passes > np.iinfo(np.int32).max:
        raise ValueError("refinement_passes must lie in the native int32 range.")
    parts = np.empty((vertex_count,), dtype=np.int32)
    library = _load_library()
    status = library["phx_mc_graph_partition"](
        vertex_count,
        adjacent.size,
        csr_offsets.ctypes.data,
        adjacent.ctypes.data,
        edges.ctypes.data,
        vertices.ctypes.data,
        targets.size,
        targets.ctypes.data,
        capacities.ctypes.data,
        1 if require_nonempty else 0,
        passes,
        parts.ctypes.data,
    )
    _raise_for_call(status, "graph_partition")
    return parts


def _int32_argument(value: object, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    result = int(value)
    bounds = np.iinfo(np.int32)
    if result < bounds.min or result > bounds.max:
        raise OverflowError(f"{name} exceeds the native int32 range.")
    return result


def parallel_for(
    count: int,
    body: Callable[[int, int, int], MeshcoreStatus | int | None],
    /,
    *,
    chunk_size: int = 64,
    parallelism: int = 1,
) -> MeshcoreStatus:
    """Run disjoint indexed chunks through the native process-wide worker pool.

    ``body(begin, end, chunk_index)`` may return ``None`` or a meshcore status.
    All chunks finish before the first non-OK status in chunk order is returned.
    Python exceptions raised by the callback are re-raised after native workers
    have joined.
    """

    if not callable(body):
        raise TypeError("body must be callable.")
    item_count = _nonnegative_capacity(count, "count", np.iinfo(np.int64).max)
    chunk_extent = _nonnegative_capacity(chunk_size, "chunk_size", np.iinfo(np.int64).max)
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
                return int(MeshcoreStatus.OK)
            if isinstance(result, bool) or not isinstance(result, (int, np.integer)):
                raise TypeError(
                    "parallel callback must return None or a meshcore status."
                )
            return int(MeshcoreStatus(int(result)))
        except BaseException as exc:
            callback_errors.setdefault(chunk_index, exc)
            return int(MeshcoreStatus.INTERNAL_ERROR)

    native_callback = _ParallelChunkCallback(dispatch)
    status = MeshcoreStatus(
        _load_library()["phx_mc_parallel_for"](
            item_count, chunk_extent, workers, native_callback, None
        )
    )
    if callback_errors:
        raise callback_errors[min(callback_errors)]
    return status


def _flag_array(value: object, name: str, dtype: np.dtype, /) -> np.ndarray:
    """Convert a boolean or integer flag bank to a contiguous native byte array."""
    array = np.asarray(value)
    if np.issubdtype(array.dtype, np.bool_):
        return np.ascontiguousarray(array, dtype=dtype)
    return _native_integer_array(array, name, dtype)


def _validate_csr_offsets(
    offsets: np.ndarray,
    owner_count: int,
    target_count: int,
    name: str,
    /,
    *,
    exact_end: bool = False,
) -> None:
    if offsets.shape != (owner_count + 1,):
        raise ValueError(f"{name} must have shape ({owner_count + 1},).")
    if int(offsets[0]) != 0 or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(f"{name} must start at zero and be nondecreasing.")
    end = int(offsets[-1])
    if exact_end:
        if end != target_count:
            raise ValueError(f"{name} must end at {target_count}, got {end}.")
    elif end > target_count:
        raise ValueError(
            f"{name} terminal offset {end} exceeds buffer length {target_count}."
        )


def _data_pointer(array: np.ndarray | None, /) -> int:
    if array is None or array.size == 0:
        return 0
    return int(array.ctypes.data)


def _nonnegative_capacity(value: object, name: str, maximum: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    capacity = int(value)
    if capacity < 0:
        raise ValueError(f"{name} must be nonnegative.")
    if capacity > maximum:
        raise OverflowError(f"{name} exceeds the native index range.")
    return capacity


def _tet_mesh_identity_pointer(
    identity_bound: int, buffer: ctypes.Array[ctypes.c_char] | None, /
) -> _P | None:
    if not identity_bound:
        return None
    if buffer is None:
        raise RuntimeError("Bound TetMesh identity lost its UTF-8 buffer.")
    return ctypes.cast(buffer, _P)


def _tet_mesh_uint64(value: object, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    result = int(value)
    if not 0 <= result <= np.iinfo(np.uint64).max:
        raise OverflowError(f"{name} exceeds uint64.")
    return result


def _require_tet_mesh_global_ids(values: object, count: int, name: str, /) -> np.ndarray:
    bank = _tet_mesh_global_ids(values, count, name)
    if bank is None:
        raise ValueError(f"{name} must not be None.")
    return bank


def _tet_mesh_global_ids(
    values: object | None, count: int, name: str, /
) -> np.ndarray | None:
    if values is None:
        return None
    raw = np.asarray(values)
    if raw.shape != (count,) or raw.dtype.kind not in "iu":
        raise TypeError(
            f"{name} must be a one-dimensional integer identity bank of length {count}."
        )
    if raw.dtype.kind == "i" and np.any(raw < 0):
        raise ValueError(f"{name} must contain nonnegative global identities.")
    ids = np.ascontiguousarray(raw, dtype=np.uint64)
    if np.any(ids == np.iinfo(np.uint64).max) or np.unique(ids).size != count:
        raise ValueError(
            f"{name} must contain unique IDs other than reserved UINT64_MAX."
        )
    ids.setflags(write=False)
    return ids


def _tet_mesh_pointer(array: np.ndarray | None, /) -> int | None:
    """Address of a C-contiguous bank; the caller keeps ``array`` alive.

    C reads a bank densely from its first element, so a strided view (a
    column of a row bank, say) would be read as interleaved values: it is
    refused rather than copied (a copy here would die before the call).
    """
    if array is None or array.size == 0:
        return None
    if not array.flags.c_contiguous:
        raise ValueError("Native banks must be C-contiguous arrays.")
    return int(array.ctypes.data)


BVH_BUILD_MEDIAN = 0


BVH_BUILD_SAH = 1


BVH_BUILD_MORTON = 2


def bvh_build(
    kind: int,
    lower: np.ndarray,
    upper: np.ndarray,
    codes: np.ndarray | None,
    leaf_size: int,
    sah_bins: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Level-ordered BVH topology over item boxes (``phx_mc_bvh_build``).

    Returns the item order and, per node in breadth-first level order, its
    item range ``[start, stop)`` and children (``-1`` at leaves), with the
    node offsets of every level. ``codes`` (uint64 per item) are required
    for ``BVH_BUILD_MORTON`` and unused otherwise.
    """
    low = np.ascontiguousarray(lower, dtype=np.float64)
    high = np.ascontiguousarray(upper, dtype=np.float64)
    if low.ndim != 2 or high.shape != low.shape:
        raise ValueError("lower and upper must share shape (items, dimension).")
    count, dimension = low.shape
    keys = None if codes is None else np.ascontiguousarray(codes, dtype=np.uint64)
    if keys is not None and keys.shape != (count,):
        raise ValueError("codes must hold one value per item.")
    capacity = max(2 * count - 1, 1)
    order = np.empty((count,), dtype=np.int64)
    start, stop, left, right = (np.empty((capacity,), dtype=np.int64) for _ in range(4))
    level_offsets = np.empty((capacity + 1,), dtype=np.int64)
    node_count, level_count = _I64(), _I64()
    status = _load_library()["phx_mc_bvh_build"](
        kind,
        count,
        dimension,
        low.ctypes.data,
        high.ctypes.data,
        None if keys is None else keys.ctypes.data,
        leaf_size,
        sah_bins,
        order.ctypes.data,
        start.ctypes.data,
        stop.ctypes.data,
        left.ctypes.data,
        right.ctypes.data,
        level_offsets.ctypes.data,
        ctypes.addressof(node_count),
        ctypes.addressof(level_count),
    )
    _raise_for_call(status, "bvh_build")
    nodes = int(node_count.value)
    return (
        order,
        start[:nodes],
        stop[:nodes],
        left[:nodes],
        right[:nodes],
        level_offsets[: int(level_count.value) + 1],
    )


def invert_small_matrices(matrices: np.ndarray, /) -> np.ndarray:
    """Compute binary64 partial-pivoting inverses for (count, d, d), 1 <= d <= 6."""
    arr = np.ascontiguousarray(matrices, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError("matrices must have shape (count, dim, dim).")
    count, dim = arr.shape[0], arr.shape[1]
    if dim < 1 or dim > 6:
        raise ValueError(f"invert_small_matrices supports 1 <= dim <= 6; got {dim}.")
    out = np.empty_like(arr)
    if count == 0:
        return out
    library = _load_library()
    _raise_for_call(
        library["phx_mc_invert_small_matrices"](
            count, dim, arr.ctypes.data, out.ctypes.data
        ),
        "invert_small_matrices",
    )
    return out


def _nonnegative_int32_argument(value: object, name: str, /) -> int:
    result = _int32_argument(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative.")
    return result


register_signatures(
    {
        "phx_mc_version": (ctypes.c_char_p, ()),
        "phx_mc_build_hash": (ctypes.c_char_p, ()),
        "phx_mc_exact_domain": (None, (_P, _P)),
        "phx_mc_symmetric_polynomial_minors": (
            _I32,
            (_I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32),
        ),
        "phx_mc_polynomial_jacobian_integrals": (
            _I32,
            (_I64, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _I32, _I32),
        ),
        "phx_mc_basis_jacobian_integrals": (
            _I32,
            (
                _I64,
                _I32,
                _I32,
                _I64,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _I32,
                _I32,
            ),
        ),
        "phx_mc_symmetric_polynomial_verdicts": (
            _I32,
            (_I64, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _I32, _I32),
        ),
        "phx_mc_invert_small_matrices": (_I32, (_I64, _I32, _P, _P)),
        "phx_mc_graph_partition": (
            _I32,
            (_I64, _I64, _P, _P, _P, _P, _I32, _P, _P, _I32, _I32, _P),
        ),
        "phx_mc_parallel_for": (_I32, (_I64, _I64, _I32, _ParallelChunkCallback, _P)),
        "phx_mc_interval_simplex_restrict": (
            _I32,
            (_I32, _I32, _I64, _P, _P, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_interval_basis_bounds": (
            _I32,
            (_I64, _I64, _I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_interval_bernstein_restrict": (
            _I32,
            (_I64, _I32, _I64, _P, _P, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_interval_multiply": (_I32, (_I64, _P, _P, _P, _P, _P, _P)),
        "phx_mc_interval_sum": (_I32, (_I64, _P, _P, _P, _P, _I32, _P, _P)),
        "phx_mc_interval_elementary": (_I32, (_I32, _I64, _P, _P, _P, _P, _I32)),
        "phx_mc_bernstein_controls": (
            _I32,
            (_I64, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32),
        ),
        "phx_mc_simplex_bernstein_blossoms": (
            _I32,
            (_I64, _I32, _P, _P, _P, _P, _P, _P, _P, _I32, _I32),
        ),
        "phx_mc_bernstein_bisect": (
            _I32,
            (_I64, _I64, _I32, _I32, _P, _I32, _I32, _P, _P, _P, _P, _P, _I32, _I32),
        ),
        "phx_mc_separation_screen": (
            _I32,
            (_I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_bvh_build": (
            _I32,
            (_I32, _I64, _I32, _P, _P, _P, _I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_bvh_pair_stream_create": (
            _I32,
            (_P, _P, _I32, _I32, _F64, _F64, _I64, _I64, _I32, _P),
        ),
        "phx_mc_bvh_pair_stream_next": (_I32, (_P, _I64, _I64, _P, _P, _P, _P)),
        "phx_mc_bvh_pair_stream_free": (None, (_P,)),
        "phx_mc_bvh_query_nearest_triangles": (
            _I32,
            (_P, _I64, _P, _P, _I64, _P, _I32, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_bvh_query_signed_distance": (
            _I32,
            (_P, _I64, _P, _P, _P, _I64, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_bvh_query_winding": (
            _I32,
            (_P, _I64, _P, _P, _I32, _P, _I64, _P, _P, _F64, _I64, _P, _P, _I32),
        ),
        "phx_mc_affine_tet_locator_prepare": (_I32, (_P, _I64, _P, _P, _F64, _P)),
        "phx_mc_affine_tet_locator_free": (None, (_P,)),
        "phx_mc_affine_tet_locator_query": (
            _I32,
            (_P, _P, _I64, _P, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_bvh_query_rays": (
            _I32,
            (
                _P,
                _I64,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _P,
                _I32,
                _I32,
                _I32,
                _F64,
                _F64,
                _F64,
                _F64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _I32,
            ),
        ),
        "phx_mc_implicit_contours": (
            _I32,
            (_I64, _I64, *(_P,) * 7, _F64, *(_P,) * 4),
        ),
        "phx_mc_deterministic_float_self_test": (_I32, (ctypes.POINTER(_I32),)),
    }
)
