#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Native FMI 2.0 Co-Simulation shared-library loader over Python ctypes.

Standard-library only so ``phydrax._external_worker`` can execute this loader
directly without importing ``phydrax`` or initializing JAX.
"""

from __future__ import annotations

import ctypes
import os
import platform as platform_module
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal


fmi2Component = ctypes.c_void_p
fmi2ComponentEnvironment = ctypes.c_void_p
fmi2FMUstate = ctypes.c_void_p
fmi2ValueReference = ctypes.c_uint32
fmi2Real = ctypes.c_double
fmi2Integer = ctypes.c_int32
# FMI 2.0 C ABI defines `typedef int fmi2Boolean;`, never C99 `_Bool`.
fmi2Boolean = ctypes.c_int32
fmi2String = ctypes.c_char_p
fmi2Status = ctypes.c_int32
fmi2Type = ctypes.c_int32
fmi2StatusKind = ctypes.c_int32

FMI2_OK: Final[int] = 0
FMI2_WARNING: Final[int] = 1
FMI2_DISCARD: Final[int] = 2
FMI2_ERROR: Final[int] = 3
FMI2_FATAL: Final[int] = 4
FMI2_PENDING: Final[int] = 5

FMI2_MODEL_EXCHANGE: Final[int] = 0
FMI2_CO_SIMULATION: Final[int] = 1

FMI2_DO_STEP_STATUS: Final[int] = 0
FMI2_PENDING_STATUS: Final[int] = 1
FMI2_LAST_SUCCESSFUL_TIME: Final[int] = 2
FMI2_TERMINATED: Final[int] = 3

# Fixed 5-argument logger callback is ABI-safe across Apple ARM64, SysV AMD64,
# and Win64 because callers pass fixed args in registers/stack and clean up
# variadic arguments; ignoring extra arguments never reads a varargs list.
_LOGGER_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    fmi2ComponentEnvironment,
    ctypes.c_void_p,
    fmi2Status,
    ctypes.c_void_p,
    ctypes.c_void_p,
)


def _noop_logger(
    environment: int | None,
    instance_name: int | None,
    status: int,
    category: int | None,
    message: int | None,
) -> None:
    del environment, instance_name, status, category, message


class _FMI2CallbackFunctions(ctypes.Structure):
    _fields_ = [
        ("logger", _LOGGER_CALLBACK_TYPE),
        ("allocateMemory", ctypes.c_void_p),
        ("freeMemory", ctypes.c_void_p),
        ("stepFinished", ctypes.c_void_p),
        ("componentEnvironment", fmi2ComponentEnvironment),
    ]


class FMICallError(RuntimeError):
    """A native call failed or did not return the expected kind of result."""

    function: str
    status: int

    def __init__(self, function: str, status: int, detail: str = "") -> None:
        self.function = function
        self.status = status
        suffix = f": {detail}" if detail else ""
        super().__init__(f"{function} failed with FMI2 status {status}{suffix}.")


def fmi_platform_candidates(
    system: str | None = None,
    machine: str | None = None,
) -> tuple[str, ...]:
    """Return ordered FMI binary subdirectories: FMI 2.0.2+ first, then legacy 2.0."""
    sys_name = (sys.platform if system is None else system).lower()
    raw_arch = (platform_module.machine() if machine is None else machine).lower()
    if raw_arch in ("arm64", "aarch64"):
        arch = "aarch64"
    elif raw_arch in ("x86_64", "amd64"):
        arch = "x86_64"
    elif raw_arch in ("i386", "i686", "x86"):
        arch = "x86"
    else:
        raise ValueError(
            f"Unsupported FMI host architecture {raw_arch!r} on {sys_name!r}."
        )

    if sys_name == "darwin":
        if arch == "aarch64":
            return ("aarch64-darwin", "darwin64")
        if arch == "x86_64":
            return ("x86_64-darwin", "darwin64")
    elif sys_name.startswith("linux"):
        if arch == "x86_64":
            return ("x86_64-linux", "linux64")
        if arch == "aarch64":
            return ("aarch64-linux", "linux64")
        if arch == "x86":
            return ("x86-linux", "linux32")
    elif sys_name in ("win32", "windows"):
        if arch == "x86_64":
            return ("x86_64-windows", "win64")
        if arch == "aarch64":
            return ("aarch64-windows", "win64")
        if arch == "x86":
            return ("x86-windows", "win32")
    raise ValueError(f"Unsupported FMI host platform ({sys_name!r}, {arch!r}).")


def fmi_host_platform(
    system: str | None = None,
    machine: str | None = None,
) -> str:
    """Return the canonical FMI 2.0.2/2.0.4 ``<arch>-<os>`` identifier for this host."""
    return fmi_platform_candidates(system=system, machine=machine)[0]


def _library_extension(system: str | None = None) -> str:
    sys_name = (sys.platform if system is None else system).lower()
    if sys_name == "darwin":
        return ".dylib"
    if sys_name.startswith("linux"):
        return ".so"
    if sys_name in ("win32", "windows"):
        return ".dll"
    raise ValueError(f"Unsupported FMI host platform {sys_name!r}.")


def resolve_fmu_binary(
    unzip_directory: str | Path,
    model_identifier: str,
    /,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> tuple[str, Path, str]:
    """Locate the host shared library inside an unpacked FMU directory."""
    root = Path(unzip_directory).resolve(strict=True)
    ext = _library_extension(system)
    candidates = fmi_platform_candidates(system=system, machine=machine)
    filename = f"{model_identifier}{ext}"
    for candidate in candidates:
        relpath = f"binaries/{candidate}/{filename}"
        path = root / "binaries" / candidate / filename
        if path.is_symlink():
            raise ValueError(f"FMU binary {relpath!r} must not be a symbolic link.")
        if path.is_file():
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ValueError(f"FMU binary {relpath!r} escapes the unpacked root.")
            return candidate, resolved, relpath
    searched = ", ".join(f"binaries/{name}/{filename}" for name in candidates)
    raise FileNotFoundError(
        f"No host-compatible FMI 2.0 binary found for {model_identifier!r}; "
        f"searched: {searched}."
    )


def _libc_memory_callbacks() -> tuple[ctypes.CDLL, int, int]:
    if sys.platform == "win32":
        try:
            libc = ctypes.CDLL("ucrtbase")
        except OSError:
            libc = ctypes.CDLL("msvcrt")
    else:
        libc = ctypes.CDLL(None)
    calloc_addr = ctypes.cast(libc["calloc"], ctypes.c_void_p).value
    free_addr = ctypes.cast(libc["free"], ctypes.c_void_p).value
    if calloc_addr is None or free_addr is None:
        raise RuntimeError("Unable to resolve C runtime calloc/free symbols.")
    return libc, calloc_addr, free_addr


def _bind_symbol(
    lib: ctypes.CDLL,
    name: str,
    argtypes: list[Any],
    restype: Any,
) -> Any:
    symbol = lib[name]
    symbol.argtypes = argtypes
    symbol.restype = restype
    return symbol


class FMI2CoSimulationLibrary:
    """Direct ctypes wrapper for one FMI 2.0 Co-Simulation shared library."""

    unzip_directory: Path
    model_identifier: str
    guid: str
    instance_name: str
    platform: str
    binary_path: Path
    binary_relpath: str
    can_get_set_state: bool
    fmi_version: str
    _libc: ctypes.CDLL
    _logger_callback: Any
    _callbacks: _FMI2CallbackFunctions
    _dll_dir: Any
    _lib: ctypes.CDLL | None
    _component: ctypes.c_void_p | None
    phase: (
        Literal[
            "instantiated",
            "initialized",
            "pending",
            "discarded",
            "canceled",
            "error",
            "fatal",
            "terminated",
        ]
        | None
    )

    def __init__(
        self,
        unzip_directory: str | Path,
        model_identifier: str,
        guid: str,
        *,
        instance_name: str = "phydrax",
        can_get_set_state: bool = False,
    ) -> None:
        self.unzip_directory = Path(unzip_directory).resolve(strict=True)
        self.model_identifier = model_identifier
        self.guid = guid
        self.instance_name = instance_name
        self.can_get_set_state = can_get_set_state
        self.platform, self.binary_path, self.binary_relpath = resolve_fmu_binary(
            self.unzip_directory, model_identifier
        )
        self._libc, calloc_addr, free_addr = _libc_memory_callbacks()
        # Keep callback trampoline and struct alive for the entire FMU lifetime.
        self._logger_callback = _LOGGER_CALLBACK_TYPE(_noop_logger)
        self._callbacks = _FMI2CallbackFunctions(
            self._logger_callback,
            calloc_addr,
            free_addr,
            None,
            None,
        )
        self._dll_dir = None
        self._lib = None
        self._component = None
        self.phase = None

        if sys.platform == "win32":
            self._dll_dir = os.add_dll_directory(str(self.binary_path.parent))
            try:
                lib = ctypes.CDLL(str(self.binary_path))
            except Exception:
                self._dll_dir.close()
                self._dll_dir = None
                raise
        else:
            lib = ctypes.CDLL(str(self.binary_path), mode=ctypes.RTLD_LOCAL)
        self._lib = lib

        try:
            self._bind_symbols(lib)
            types_platform = self._fmi2GetTypesPlatform()
            if types_platform != b"default":
                raise ValueError(
                    f"Unsupported FMI2 types platform {types_platform!r}; expected b'default'."
                )
            version = self._fmi2GetVersion()
            if version != b"2.0":
                raise ValueError(f"Unsupported FMI version {version!r}; expected b'2.0'.")
            self.fmi_version = version.decode("ascii")
        except Exception:
            self.free_library()
            raise

    def _bind_symbols(self, lib: ctypes.CDLL) -> None:
        vr_ptr = ctypes.POINTER(fmi2ValueReference)
        self._fmi2GetTypesPlatform = _bind_symbol(
            lib, "fmi2GetTypesPlatform", [], fmi2String
        )
        self._fmi2GetVersion = _bind_symbol(lib, "fmi2GetVersion", [], fmi2String)
        self._fmi2Instantiate = _bind_symbol(
            lib,
            "fmi2Instantiate",
            [
                fmi2String,
                fmi2Type,
                fmi2String,
                fmi2String,
                ctypes.POINTER(_FMI2CallbackFunctions),
                fmi2Boolean,
                fmi2Boolean,
            ],
            fmi2Component,
        )
        self._fmi2FreeInstance = _bind_symbol(
            lib, "fmi2FreeInstance", [fmi2Component], None
        )
        self._fmi2SetupExperiment = _bind_symbol(
            lib,
            "fmi2SetupExperiment",
            [
                fmi2Component,
                fmi2Boolean,
                fmi2Real,
                fmi2Real,
                fmi2Boolean,
                fmi2Real,
            ],
            fmi2Status,
        )
        self._fmi2EnterInitializationMode = _bind_symbol(
            lib, "fmi2EnterInitializationMode", [fmi2Component], fmi2Status
        )
        self._fmi2ExitInitializationMode = _bind_symbol(
            lib, "fmi2ExitInitializationMode", [fmi2Component], fmi2Status
        )
        self._fmi2Terminate = _bind_symbol(
            lib, "fmi2Terminate", [fmi2Component], fmi2Status
        )
        self._fmi2GetReal = _bind_symbol(
            lib,
            "fmi2GetReal",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2Real)],
            fmi2Status,
        )
        self._fmi2SetReal = _bind_symbol(
            lib,
            "fmi2SetReal",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2Real)],
            fmi2Status,
        )
        self._fmi2GetInteger = _bind_symbol(
            lib,
            "fmi2GetInteger",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2Integer)],
            fmi2Status,
        )
        self._fmi2SetInteger = _bind_symbol(
            lib,
            "fmi2SetInteger",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2Integer)],
            fmi2Status,
        )
        self._fmi2GetBoolean = _bind_symbol(
            lib,
            "fmi2GetBoolean",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2Boolean)],
            fmi2Status,
        )
        self._fmi2SetBoolean = _bind_symbol(
            lib,
            "fmi2SetBoolean",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2Boolean)],
            fmi2Status,
        )
        self._fmi2GetString = _bind_symbol(
            lib,
            "fmi2GetString",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2String)],
            fmi2Status,
        )
        self._fmi2SetString = _bind_symbol(
            lib,
            "fmi2SetString",
            [fmi2Component, vr_ptr, ctypes.c_size_t, ctypes.POINTER(fmi2String)],
            fmi2Status,
        )
        self._fmi2DoStep = _bind_symbol(
            lib,
            "fmi2DoStep",
            [fmi2Component, fmi2Real, fmi2Real, fmi2Boolean],
            fmi2Status,
        )
        self._fmi2CancelStep = _bind_symbol(
            lib, "fmi2CancelStep", [fmi2Component], fmi2Status
        )
        self._fmi2GetRealStatus = _bind_symbol(
            lib,
            "fmi2GetRealStatus",
            [fmi2Component, fmi2StatusKind, ctypes.POINTER(fmi2Real)],
            fmi2Status,
        )
        self._fmi2GetBooleanStatus = _bind_symbol(
            lib,
            "fmi2GetBooleanStatus",
            [fmi2Component, fmi2StatusKind, ctypes.POINTER(fmi2Boolean)],
            fmi2Status,
        )
        self._fmi2GetFMUstate: Any = None
        self._fmi2SetFMUstate: Any = None
        self._fmi2FreeFMUstate: Any = None
        if self.can_get_set_state:
            self._fmi2GetFMUstate = _bind_symbol(
                lib,
                "fmi2GetFMUstate",
                [fmi2Component, ctypes.POINTER(fmi2FMUstate)],
                fmi2Status,
            )
            self._fmi2SetFMUstate = _bind_symbol(
                lib,
                "fmi2SetFMUstate",
                [fmi2Component, fmi2FMUstate],
                fmi2Status,
            )
            self._fmi2FreeFMUstate = _bind_symbol(
                lib,
                "fmi2FreeFMUstate",
                [fmi2Component, ctypes.POINTER(fmi2FMUstate)],
                fmi2Status,
            )

    @property
    def abandoned(self) -> bool:
        """Unusable native instance; its code and callbacks must remain loaded."""
        return self.phase in ("fatal", "pending")

    def _require_component(self) -> ctypes.c_void_p:
        if self.phase == "fatal":
            raise RuntimeError("FMU entered fatal state; further calls are forbidden.")
        if self._component is None:
            raise RuntimeError("FMU component is not instantiated.")
        return self._component

    def _check_status(self, function: str, status: int, *, step: bool = False) -> int:
        if status in (FMI2_OK, FMI2_WARNING):
            return status
        if step:
            if status == FMI2_DISCARD:
                self.phase = "discarded"
                return status
            if status == FMI2_PENDING:
                self.phase = "pending"
                return status
        if status == FMI2_ERROR:
            self.phase = "error"
        elif status != FMI2_DISCARD:
            # Fatal and unrecognized return codes give no safe calling sequence.
            self.phase = "fatal"
        raise FMICallError(function, status)

    def instantiate(self, *, visible: bool = False, logging_on: bool = False) -> None:
        if self._lib is None:
            raise RuntimeError("FMU shared library has been unloaded.")
        if self._component is not None:
            raise RuntimeError("FMU component is already instantiated.")
        resource_uri = (self.unzip_directory / "resources").resolve().as_uri()
        raw_component = self._fmi2Instantiate(
            self.instance_name.encode("utf-8"),
            FMI2_CO_SIMULATION,
            self.guid.encode("utf-8"),
            resource_uri.encode("utf-8"),
            ctypes.byref(self._callbacks),
            1 if visible else 0,
            1 if logging_on else 0,
        )
        if raw_component is None:
            raise FMICallError(
                "fmi2Instantiate", FMI2_ERROR, "FMU returned a NULL component"
            )
        self._component = ctypes.c_void_p(raw_component)
        self.phase = "instantiated"

    def setup_experiment(
        self,
        *,
        tolerance: float | None = None,
        start_time: float = 0.0,
        stop_time: float | None = None,
    ) -> int:
        component = self._require_component()
        status = int(
            self._fmi2SetupExperiment(
                component,
                1 if tolerance is not None else 0,
                0.0 if tolerance is None else float(tolerance),
                float(start_time),
                1 if stop_time is not None else 0,
                0.0 if stop_time is None else float(stop_time),
            )
        )
        return self._check_status("fmi2SetupExperiment", status)

    def enter_initialization_mode(self) -> int:
        status = int(self._fmi2EnterInitializationMode(self._require_component()))
        return self._check_status("fmi2EnterInitializationMode", status)

    def exit_initialization_mode(self) -> int:
        status = int(self._fmi2ExitInitializationMode(self._require_component()))
        self._check_status("fmi2ExitInitializationMode", status)
        self.phase = "initialized"
        return status

    def terminate(self) -> None:
        if self.phase in ("initialized", "discarded"):
            status = int(self._fmi2Terminate(self._require_component()))
            self._check_status("fmi2Terminate", status)
            self.phase = "terminated"

    def free_instance(self) -> None:
        if self._component is not None and not self.abandoned:
            self._fmi2FreeInstance(self._component)
            self._component = None
            self.phase = None

    def free_library(self) -> None:
        if self.abandoned:
            return
        if self._component is not None:
            raise RuntimeError("Free the FMI component before unloading its library.")
        lib, self._lib = self._lib, None
        try:
            if lib is not None:
                if sys.platform == "win32":
                    from _ctypes import FreeLibrary

                    FreeLibrary(lib._handle)
                else:
                    from _ctypes import dlclose

                    dlclose(lib._handle)
        finally:
            dll_dir, self._dll_dir = self._dll_dir, None
            if dll_dir is not None:
                dll_dir.close()

    def get_real(self, vr: Sequence[int]) -> list[float]:
        component = self._require_component()
        count = len(vr)
        if count == 0:
            return []
        refs = (fmi2ValueReference * count)(*vr)
        values = (fmi2Real * count)()
        status = int(self._fmi2GetReal(component, refs, count, values))
        self._check_status("fmi2GetReal", status)
        return [float(values[i]) for i in range(count)]

    def set_real(self, vr: Sequence[int], values: Sequence[float]) -> None:
        component = self._require_component()
        count = len(vr)
        if count != len(values):
            raise ValueError("Value reference and value counts must match.")
        if count == 0:
            return
        refs = (fmi2ValueReference * count)(*vr)
        buf = (fmi2Real * count)(*(float(v) for v in values))
        status = int(self._fmi2SetReal(component, refs, count, buf))
        self._check_status("fmi2SetReal", status)

    def get_integer(self, vr: Sequence[int]) -> list[int]:
        component = self._require_component()
        count = len(vr)
        if count == 0:
            return []
        refs = (fmi2ValueReference * count)(*vr)
        values = (fmi2Integer * count)()
        status = int(self._fmi2GetInteger(component, refs, count, values))
        self._check_status("fmi2GetInteger", status)
        return [int(values[i]) for i in range(count)]

    def set_integer(self, vr: Sequence[int], values: Sequence[int]) -> None:
        component = self._require_component()
        count = len(vr)
        if count != len(values):
            raise ValueError("Value reference and value counts must match.")
        if count == 0:
            return
        refs = (fmi2ValueReference * count)(*vr)
        buf = (fmi2Integer * count)(*(int(v) for v in values))
        status = int(self._fmi2SetInteger(component, refs, count, buf))
        self._check_status("fmi2SetInteger", status)

    def get_boolean(self, vr: Sequence[int]) -> list[bool]:
        component = self._require_component()
        count = len(vr)
        if count == 0:
            return []
        refs = (fmi2ValueReference * count)(*vr)
        values = (fmi2Boolean * count)()
        status = int(self._fmi2GetBoolean(component, refs, count, values))
        self._check_status("fmi2GetBoolean", status)
        return [bool(values[i]) for i in range(count)]

    def set_boolean(self, vr: Sequence[int], values: Sequence[bool]) -> None:
        component = self._require_component()
        count = len(vr)
        if count != len(values):
            raise ValueError("Value reference and value counts must match.")
        if count == 0:
            return
        refs = (fmi2ValueReference * count)(*vr)
        buf = (fmi2Boolean * count)(*(1 if v else 0 for v in values))
        status = int(self._fmi2SetBoolean(component, refs, count, buf))
        self._check_status("fmi2SetBoolean", status)

    def get_string(self, vr: Sequence[int]) -> list[str]:
        component = self._require_component()
        count = len(vr)
        if count == 0:
            return []
        refs = (fmi2ValueReference * count)(*vr)
        values = (fmi2String * count)()
        status = int(self._fmi2GetString(component, refs, count, values))
        self._check_status("fmi2GetString", status)
        decoded: list[str] = []
        for index in range(count):
            raw = values[index]
            if raw is None:
                raise FMICallError(
                    "fmi2GetString", FMI2_ERROR, "FMU returned a NULL string pointer"
                )
            decoded.append(raw.decode("utf-8"))
        return decoded

    def set_string(self, vr: Sequence[int], values: Sequence[str | bytes]) -> None:
        component = self._require_component()
        count = len(vr)
        if count != len(values):
            raise ValueError("Value reference and value counts must match.")
        if count == 0:
            return
        # Retain encoded byte buffers in a local list across the C call so the
        # char* pointers in `buf` stay alive for the entire duration of fmi2SetString.
        encoded: list[bytes] = []
        for value in values:
            raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
            if b"\x00" in raw:
                raise ValueError("FMI string values must not contain NUL bytes.")
            encoded.append(raw)
        refs = (fmi2ValueReference * count)(*vr)
        buf = (fmi2String * count)(*encoded)
        status = int(self._fmi2SetString(component, refs, count, buf))
        self._check_status("fmi2SetString", status)

    def do_step(
        self,
        current_time: float,
        step_size: float,
        *,
        no_set_fmu_state_prior: bool = True,
    ) -> int:
        component = self._require_component()
        status = int(
            self._fmi2DoStep(
                component,
                float(current_time),
                float(step_size),
                1 if no_set_fmu_state_prior else 0,
            )
        )
        return self._check_status("fmi2DoStep", status, step=True)

    def cancel_step(self) -> None:
        if self.phase != "pending":
            raise RuntimeError("No pending FMI step to cancel.")
        status = int(self._fmi2CancelStep(self._require_component()))
        try:
            self._check_status("fmi2CancelStep", status)
        except FMICallError:
            # Failed cancellation does not establish that asynchronous work stopped.
            self.phase = "fatal"
            raise
        self.phase = "canceled"

    def get_real_status(self, kind: int) -> float:
        value = fmi2Real(float("nan"))
        status = int(
            self._fmi2GetRealStatus(
                self._require_component(), fmi2StatusKind(kind), ctypes.byref(value)
            )
        )
        self._check_status("fmi2GetRealStatus", status)
        return float(value.value)

    def get_boolean_status(self, kind: int) -> bool:
        value = fmi2Boolean(-1)
        status = int(
            self._fmi2GetBooleanStatus(
                self._require_component(), fmi2StatusKind(kind), ctypes.byref(value)
            )
        )
        self._check_status("fmi2GetBooleanStatus", status)
        if value.value not in (0, 1):
            raise FMICallError(
                "fmi2GetBooleanStatus", status, "invalid Boolean status value"
            )
        return bool(value.value)

    def get_fmu_state(self) -> ctypes.c_void_p:
        if self._fmi2GetFMUstate is None:
            raise ValueError("FMU state operations were not advertised.")
        state = fmi2FMUstate(None)
        status = int(
            self._fmi2GetFMUstate(self._require_component(), ctypes.byref(state))
        )
        self._check_status("fmi2GetFMUstate", status)
        if state.value is None:
            raise FMICallError(
                "fmi2GetFMUstate", FMI2_ERROR, "FMU returned a NULL state handle"
            )
        return state

    def set_fmu_state(self, state: ctypes.c_void_p) -> None:
        if self._fmi2SetFMUstate is None:
            raise ValueError("FMU state operations were not advertised.")
        status = int(self._fmi2SetFMUstate(self._require_component(), state))
        self._check_status("fmi2SetFMUstate", status)
        if self.phase in ("error", "canceled", "discarded"):
            self.phase = "initialized"

    def free_fmu_state(self, state: ctypes.c_void_p) -> None:
        if self._fmi2FreeFMUstate is None:
            raise ValueError("FMU state operations were not advertised.")
        if self.abandoned or state.value is None:
            return
        status = int(
            self._fmi2FreeFMUstate(self._require_component(), ctypes.byref(state))
        )
        self._check_status("fmi2FreeFMUstate", status)


__all__ = [
    "FMI2_CO_SIMULATION",
    "FMI2_DISCARD",
    "FMI2_DO_STEP_STATUS",
    "FMI2_ERROR",
    "FMI2_FATAL",
    "FMI2_LAST_SUCCESSFUL_TIME",
    "FMI2_MODEL_EXCHANGE",
    "FMI2_OK",
    "FMI2_PENDING",
    "FMI2_PENDING_STATUS",
    "FMI2_TERMINATED",
    "FMI2_WARNING",
    "FMI2CoSimulationLibrary",
    "FMICallError",
    "fmi2Boolean",
    "fmi2Component",
    "fmi2ComponentEnvironment",
    "fmi2FMUstate",
    "fmi2Integer",
    "fmi2Real",
    "fmi2Status",
    "fmi2StatusKind",
    "fmi2String",
    "fmi2Type",
    "fmi2ValueReference",
    "fmi_host_platform",
    "fmi_platform_candidates",
    "resolve_fmu_binary",
]
