#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Standalone native worker: standard library until the selected engine opens.

Executed by filename, deliberately without importing phydrax or initializing JAX.
The parent owns typed records, JAX host guards and canonical artifact identities.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import socket
import stat
import struct
import sys
import time
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


_DEFAULT_BYTES = 64 * 1024 * 1024
_ERROR_PACKET_BYTES = 8 * 1024


def _relative_path(name: str) -> str:
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or ":" in name
        or path.is_absolute()
        or any(p in ("", ".", "..") for p in name.split("/"))
        or len(path.parts) > 32
    ):
        raise ValueError(f"Expected a bounded relative POSIX file path, got {name!r}.")
    return str(path)


def _digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _package_identity(distribution: str, expected_version: str | None) -> dict[str, Any]:
    package = importlib.metadata.distribution(distribution)
    version = package.version
    if expected_version is not None and expected_version != version:
        raise ValueError(
            f"Expected {distribution} {expected_version}, installed {version}."
        )
    # Identify actual Python/native implementation bytes, not just the declared
    # release or an unchanged RECORD beside a locally modified installation.
    implementation = {}
    for file in package.files or ():
        name = str(file)
        if name.endswith((".py", ".so", ".dylib", ".dll", ".pyd")) or ".so." in name:
            implementation[name] = _digest_file(Path(str(package.locate_file(file))))
    record = package.read_text("RECORD")
    return {
        "package": distribution,
        "version": version,
        "build_evidence": {
            "version": version,
            "implementation": implementation,
            "record": record or "distribution has no RECORD",
        },
    }


def _validate_packet(value: Any, maximum: int, /) -> None:
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("External runtime message limit must be a positive integer.")
    maximum_nodes = min(maximum, 1_000_000)
    nodes = 0
    text_bytes = 0
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        nodes += 1
        if nodes > maximum_nodes:
            raise ValueError("External runtime response exceeds its cardinality limit.")
        if depth > 64:
            raise ValueError("External runtime response exceeds its nesting limit.")
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, int):
            if item.bit_length() > maximum * 3:
                raise ValueError("External runtime integer exceeds its message limit.")
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("External runtime response contains a non-finite value.")
            continue
        if isinstance(item, str):
            text_bytes += len(item.encode("utf-8"))
            if text_bytes > maximum:
                raise ValueError("External runtime text exceeds its message limit.")
            continue
        if isinstance(item, Mapping):
            if len(item) > maximum_nodes - nodes:
                raise ValueError(
                    "External runtime response exceeds its cardinality limit."
                )
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError("External runtime response keys must be strings.")
                pending.append((key, depth + 1))
                pending.append((child, depth + 1))
            continue
        if isinstance(item, (list, tuple)):
            if len(item) > maximum_nodes - nodes:
                raise ValueError(
                    "External runtime response exceeds its cardinality limit."
                )
            pending.extend((child, depth + 1) for child in item)
            continue
        raise TypeError(
            f"External runtime response contains unsupported {type(item).__name__}."
        )


def _send_packet(
    connection: socket.socket, value: Any, maximum: int = _DEFAULT_BYTES
) -> None:
    _validate_packet(value, maximum)
    data = bytearray()
    encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    for text in encoder.iterencode(value):
        chunk = text.encode("utf-8")
        if len(data) > maximum - len(chunk):
            raise ValueError("External runtime response exceeds the message limit.")
        data.extend(chunk)
    connection.sendall(struct.pack("!Q", len(data)) + data)


def _receive_packet(
    connection: socket.socket,
    maximum: int,
    *,
    include_size: bool = False,
) -> Any:
    timeout = connection.gettimeout()
    deadline = None if timeout is None else time.monotonic() + timeout

    def receive(count: int) -> bytes:
        parts = bytearray()
        while len(parts) < count:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("External runtime response exceeded its deadline.")
                connection.settimeout(remaining)
            block = connection.recv(min(count - len(parts), 65536))
            if not block:
                raise EOFError("External runtime closed its control connection.")
            parts.extend(block)
        return bytes(parts)

    length = struct.unpack("!Q", receive(8))[0]
    if length > maximum:
        raise ValueError("External runtime response exceeds the message limit.")
    payload = json.loads(receive(length))
    return (payload, length) if include_size else payload


def _archive_members(
    archive: zipfile.ZipFile, max_unpacked_bytes: int, max_files: int
) -> tuple[zipfile.ZipInfo, ...]:
    members = tuple(archive.infolist())
    if not members or len(members) > max_files:
        raise ValueError("FMU archive member count is outside the configured bound.")
    total = 0
    seen = set()
    for item in members:
        name = item.filename[:-1] if item.is_dir() else item.filename
        name = _relative_path(name)
        if name in seen:
            raise ValueError(f"Duplicate FMU archive member {name!r}.")
        seen.add(name)
        mode = item.external_attr >> 16
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError("FMU archive links and special files are forbidden.")
        if item.flag_bits & 1:
            raise ValueError("Encrypted FMU archives are unsupported.")
        if item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("FMU archives must use stored or deflated members.")
        total += item.file_size
        if (
            total > max_unpacked_bytes
            or item.file_size > max(1, item.compress_size) * 1000
        ):
            raise ValueError(
                "FMU archive exceeds the unpacked-byte/compression-ratio limit."
            )
    if "modelDescription.xml" not in seen:
        raise ValueError("FMU archive lacks modelDescription.xml.")
    return members


class _FMIRecoverableError(RuntimeError):
    """A refusal or native failure that leaves a legal route to recovery."""


def _send_failure(
    connection: socket.socket, failure: BaseException, *, recoverable: bool = False
) -> None:
    # Exceptions are detached as bounded text, never pickled vendor objects.
    error = f"{type(failure).__name__}: {failure}"
    for note in getattr(failure, "__notes__", ()):
        error += f"\n{note}"
    # With raw control characters removed, JSON escaping at most doubles the
    # payload bytes (quotes, backslashes, newlines), leaving room for framing.
    error = "".join(c if c >= " " or c in "\n\r\t" else "?" for c in error)
    error = error.encode("utf-8", errors="replace")[:4000].decode(
        "utf-8", errors="ignore"
    )
    packet = {"ok": False, "error": error}
    if recoverable:
        packet["recoverable"] = True
    _send_packet(connection, packet, _ERROR_PACKET_BYTES)


def _worker_main(descriptor: int) -> None:
    """Child-only dispatch. Native imports and mutable vendor handles stay here."""
    connection = socket.socket(fileno=descriptor)
    handler = None
    maximum_response_bytes = _DEFAULT_BYTES
    try:
        request = _receive_packet(connection, _DEFAULT_BYTES)
        maximum_response_bytes = request["maximum_response_bytes"]
        if type(maximum_response_bytes) is not int or maximum_response_bytes <= 0:
            raise ValueError(
                "External runtime response limit must be a positive integer."
            )
        payload = request["payload"]
        kind = payload["kind"]
        if kind == "fmi":
            handler = _FMIWorker()
        elif kind == "helics":
            handler = _HELICSWorker()
        elif kind == "opendss":
            handler = _OpenDSSWorker()
        else:
            raise ValueError(f"Unknown runtime kind {kind!r}.")
        _send_packet(
            connection,
            {"ok": True, "value": handler.open(payload["config"])},
            maximum_response_bytes,
        )
        while True:
            request = _receive_packet(connection, _DEFAULT_BYTES)
            if request["maximum_response_bytes"] != maximum_response_bytes:
                raise ValueError(
                    "External runtime response limit changed during the session."
                )
            operation = request["operation"]
            if operation == "close":
                handler.close()
                handler = None
                _send_packet(
                    connection,
                    {"ok": True, "value": None},
                    maximum_response_bytes,
                )
                break
            operation_payload = request["payload"]
            if kind == "opendss":
                expected_limits = {
                    "max_bytes": maximum_response_bytes,
                    "max_items": max(1, min(1_000_000, maximum_response_bytes // 16)),
                }
                if operation_payload.get("response_limits") != expected_limits:
                    raise ValueError(
                        "OpenDSS response limits differ from the transport budget."
                    )
            try:
                result = handler.call(operation, operation_payload)
            except _FMIRecoverableError as failure:
                _send_failure(connection, failure, recoverable=True)
                continue
            _send_packet(
                connection,
                {"ok": True, "value": result},
                maximum_response_bytes,
            )
    except BaseException as failure:
        if isinstance(handler, _FMIWorker):
            try:
                handler.close()
            except Exception as cleanup:
                failure.add_note(f"Native cleanup also failed: {cleanup}")
                for note in getattr(cleanup, "__notes__", ()):
                    failure.add_note(note)
        try:
            _send_failure(connection, failure)
        finally:
            if handler is not None and not isinstance(handler, _FMIWorker):
                handler.close()
    finally:
        connection.close()
        if isinstance(handler, _FMIWorker) and handler.abandoned:
            # Do not run interpreter/native finalizers while an abandoned FMU
            # may still hold pointers into this process (e.g. a failed cancel).
            os._exit(1)


class _OpenDSSWorker:
    def __init__(self) -> None:
        self.engine: Any = None

    def open(self, config: Mapping[str, Any]) -> dict[str, Any]:
        module = importlib.import_module("opendssdirect")
        identity = _package_identity("opendssdirect.py", config["expected_version"])
        native = _package_identity("dss-python-backend", None)
        binding = _package_identity("dss-python", None)
        identity["build_evidence"] = {
            "direct": identity["build_evidence"],
            "binding": binding["build_evidence"],
            "native": native["build_evidence"],
        }
        identity["native_package_version"] = native["version"]
        self.engine = module.dss.NewContext()
        self.engine.Basic.AllowChangeDir(False)
        self.engine.Basic.DataPath(str(Path.cwd()))
        identity["engine_version"] = self.engine.Basic.Version()
        return identity

    def call(self, operation: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if operation != "run":
            raise ValueError(f"Unsupported OpenDSS operation {operation!r}.")
        response_limits = payload["response_limits"]
        if not isinstance(response_limits, Mapping) or set(response_limits) != {
            "max_bytes",
            "max_items",
        }:
            raise ValueError("OpenDSS response limits must be canonical.")
        maximum_bytes = response_limits["max_bytes"]
        maximum_items = response_limits["max_items"]
        if (
            type(maximum_bytes) is not int
            or maximum_bytes <= 0
            or type(maximum_items) is not int
            or maximum_items <= 0
        ):
            raise ValueError("OpenDSS response limits must be positive integers.")
        remaining_bytes = maximum_bytes
        remaining_items = maximum_items

        def account(items: int, bytes_: int, owner: str, /) -> None:
            nonlocal remaining_bytes, remaining_items
            if (
                type(items) is not int
                or items < 0
                or type(bytes_) is not int
                or bytes_ < 0
            ):
                raise ValueError(f"OpenDSS returned an invalid {owner} count.")
            if items > remaining_items:
                raise ValueError(
                    f"OpenDSS {owner} exceeds the response cardinality limit."
                )
            if bytes_ > remaining_bytes:
                raise ValueError(f"OpenDSS {owner} exceeds the response byte limit.")
            remaining_items -= items
            remaining_bytes -= bytes_

        dss = self.engine
        for command in payload["commands"]:
            dss.Text.Command(command)
            number = dss.Error.Number()
            if number:
                raise RuntimeError(f"OpenDSS error {number}: {dss.Error.Description()}")
        if dss.Basic.NumCircuits() != 1:
            raise ValueError("The command sequence must create exactly one circuit.")
        bus_count = dss.Circuit.NumBuses()
        node_count = dss.Circuit.NumNodes()
        element_count = dss.Circuit.NumCktElements()
        if any(
            type(count) is not int or count < 0
            for count in (bus_count, node_count, element_count)
        ):
            raise ValueError("OpenDSS returned invalid circuit cardinality.")
        account(
            bus_count + 4 * node_count + element_count + 5,
            (3 * node_count + 4) * 32,
            "circuit collections",
        )
        element_names = dss.Circuit.AllElementNames()
        bus_names = dss.Circuit.AllBusNames()
        node_names = dss.Circuit.AllNodeNames()
        name_collections = (element_names, bus_names, node_names)
        if (
            len(element_names) != element_count
            or len(bus_names) != bus_count
            or len(node_names) != node_count
            or any(
                not isinstance(name, str) for names in name_collections for name in names
            )
        ):
            raise ValueError("OpenDSS collection cardinality changed during extraction.")
        account(
            0,
            sum(
                len(name.encode("utf-8")) for names in name_collections for name in names
            ),
            "collection names",
        )

        elements = []
        for name in element_names:
            dss.Circuit.SetActiveElement(name)
            terminal_count = dss.CktElement.NumTerminals()
            conductor_count = dss.CktElement.NumConductors()
            if (
                type(terminal_count) is not int
                or terminal_count < 0
                or type(conductor_count) is not int
                or conductor_count < 0
                or (
                    terminal_count and conductor_count > remaining_items // terminal_count
                )
            ):
                raise ValueError("OpenDSS returned invalid element cardinality.")
            power_count = terminal_count * conductor_count
            account(2 * power_count, 2 * power_count * 32, "element powers")
            powers = dss.CktElement.Powers()
            if len(powers) != 2 * power_count:
                raise ValueError(
                    "OpenDSS element-power cardinality changed during extraction."
                )
            elements.append(
                [
                    name,
                    terminal_count,
                    conductor_count,
                    list(zip(powers[::2], powers[1::2])),
                ]
            )

        volts = dss.Circuit.AllBusVolts()
        voltage_pu = dss.Circuit.AllBusMagPu()
        total_power = dss.Circuit.TotalPower()
        losses = dss.Circuit.Losses()
        if (
            len(volts) != 2 * node_count
            or len(voltage_pu) != node_count
            or len(total_power) != 2
            or len(losses) != 2
        ):
            raise ValueError("OpenDSS numeric cardinality changed during extraction.")
        return {
            "converged": bool(dss.Solution.Converged()),
            "bus_names": bus_names,
            "node_names": node_names,
            "node_voltages": list(zip(volts[::2], volts[1::2])),
            "node_voltages_pu": voltage_pu,
            "total_power": total_power,
            "losses": losses,
            "element_powers": elements,
        }

    def close(self) -> None:
        if self.engine is not None:
            self.engine.Basic.ClearAll()
            self.engine = None


class _FMIWorker:
    def __init__(self) -> None:
        self.fmu: Any = None
        self.loader: Any
        self.inputs_set = False
        self.reportable_discard = False
        self.states: dict[int, tuple[Any, float, float | None, bool]] = {}
        self.next_state = 0
        self.step_size: float | None = None

    def open(self, config: Mapping[str, Any]) -> dict[str, Any]:
        import importlib.util

        worker_path = Path(__file__).resolve()
        loader_path = worker_path.parent / "interchange" / "fmi" / "_ctypes_loader.py"
        spec = importlib.util.spec_from_file_location(
            "_phydrax_fmi_ctypes_loader", loader_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Unable to load native FMI2 ctypes loader from {loader_path}."
            )
        loader_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = loader_module
        spec.loader.exec_module(loader_module)
        self.loader = loader_module

        self.model = config["description"]
        self.variables = {
            variable["name"]: variable for variable in self.model["variables"]
        }
        destination = Path("unpacked")
        destination.mkdir()
        with zipfile.ZipFile("model.fmu") as archive:
            members = _archive_members(
                archive, config["max_unpacked_bytes"], config["max_files"]
            )
            remaining = config["max_unpacked_bytes"]
            for member in members:
                path = destination / member.filename
                if member.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, path.open("xb") as target:
                    while block := source.read(min(65536, remaining + 1)):
                        remaining -= len(block)
                        if remaining < 0:
                            raise ValueError(
                                "FMU extraction exceeded unpacked-byte limit."
                            )
                        target.write(block)
        self.fmu = loader_module.FMI2CoSimulationLibrary(
            destination.resolve(),
            self.model["model_identifier"],
            self.model["guid"],
            instance_name="phydrax",
            can_get_set_state=bool(self.model["can_get_set_state"]),
        )
        self.fmu.instantiate()
        self.time = config["start_time"]
        self.stop_time = config["stop_time"]
        self.fmu.setup_experiment(start_time=self.time, stop_time=self.stop_time)
        starts = config["start_values"]
        self._set(
            {
                name: value
                for name, value in starts.items()
                if self.variables[name]["causality"] == "parameter"
            }
        )
        self.fmu.enter_initialization_mode()
        self._set(
            {
                name: value
                for name, value in starts.items()
                if self.variables[name]["causality"] == "input"
            }
        )
        self.fmu.exit_initialization_mode()
        self.inputs_set = False
        return {
            "provider": "phydrax-fmi2",
            "version": self.fmu.fmi_version,
            "platform": self.fmu.platform,
            "binary_path": self.fmu.binary_relpath,
            "build_evidence": {
                "fmi_version": self.fmu.fmi_version,
                "worker_sha256": _digest_file(worker_path),
                "loader_sha256": _digest_file(loader_path),
                "binary_path": self.fmu.binary_relpath,
                "binary_sha256": _digest_file(self.fmu.binary_path),
                "platform": self.fmu.platform,
            },
        }

    def _set(self, values: Mapping[str, Any]) -> None:
        for name, value in values.items():
            self.inputs_set = True
            variable = self.variables[name]
            reference = (variable["value_reference"],)
            if variable["type"] == "Real":
                self.fmu.set_real(reference, (value,))
            elif variable["type"] in ("Integer", "Enumeration"):
                self.fmu.set_integer(reference, (value,))
            elif variable["type"] == "Boolean":
                self.fmu.set_boolean(reference, (value,))
            else:
                self.fmu.set_string(reference, (value,))

    def _get(self, names: Sequence[str]) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name in names:
            variable = self.variables[name]
            reference = (variable["value_reference"],)
            if variable["type"] == "Real":
                value: Any = self.fmu.get_real(reference)[0]
            elif variable["type"] in ("Integer", "Enumeration"):
                value = self.fmu.get_integer(reference)[0]
            elif variable["type"] == "Boolean":
                value = self.fmu.get_boolean(reference)[0]
            else:
                value = self.fmu.get_string(reference)[0]
            values[name] = value
        return values

    def call(self, operation: str, payload: Mapping[str, Any]) -> Any:
        loader = self.loader
        try:
            return self._call(operation, payload)
        except loader.FMICallError as failure:
            if not self.fmu.abandoned and (
                self.states
                or (
                    failure.status == loader.FMI2_DISCARD
                    and self.fmu.phase == "initialized"
                )
            ):
                refusal = _FMIRecoverableError(str(failure))
                for note in getattr(failure, "__notes__", ()):
                    refusal.add_note(note)
                raise refusal from failure
            raise

    def _call(self, operation: str, payload: Mapping[str, Any]) -> Any:
        phase = self.fmu.phase
        if phase in ("discarded", "canceled", "error") and not (
            operation in ("restore_state", "free_state")
            or (operation == "get" and self.reportable_discard and phase == "discarded")
        ):
            raise _FMIRecoverableError(
                "Restore a saved FMU state before continuing after a failed step or call."
            )
        if operation == "set":
            self._set(payload["values"])
            return None
        if operation == "get":
            if self.inputs_set:
                raise _FMIRecoverableError(
                    "FMI Co-Simulation requires a step between setting and getting values."
                )
            return self._get(payload["names"])
        if operation == "advance":
            return self._advance(payload["target_time"])
        if operation in ("save_state", "restore_state", "free_state"):
            if not self.model["can_get_set_state"]:
                raise ValueError("FMU state operations were not advertised.")
            if operation == "save_state":
                if len(self.states) >= 64:
                    raise _FMIRecoverableError(
                        "At most 64 live native FMU states are permitted."
                    )
                token = self.next_state
                self.next_state += 1
                self.states[token] = (
                    self.fmu.get_fmu_state(),
                    self.time,
                    self.step_size,
                    self.inputs_set,
                )
                return token
            token = payload["token"]
            if token not in self.states:
                raise _FMIRecoverableError("The FMI state token is no longer live.")
            state, reached, step_size, inputs_set = self.states[token]
            if operation == "restore_state":
                self.fmu.set_fmu_state(state)
                self.time, self.step_size = reached, step_size
                self.reportable_discard = False
                self.inputs_set = inputs_set
                return reached
            try:
                self.fmu.free_fmu_state(state)
            finally:
                if state.value is None:
                    del self.states[token]
            return None
        raise ValueError(f"Unsupported FMI operation {operation!r}.")

    def _advance(self, target: float) -> dict[str, Any]:
        step_size = target - self.time
        step_end = self.time + step_size
        if step_end > target and math.isfinite(step_size):
            # The native endpoint is a double addition, not the input target.
            # Round the step down if subtracting the target would overshoot it.
            step_size = math.nextafter(step_size, 0.0)
            step_end = self.time + step_size
        if (
            not math.isfinite(step_size)
            or not self.time < step_end <= target
            or (self.stop_time is not None and target > self.stop_time)
        ):
            raise _FMIRecoverableError(
                "FMI step is outside the active experiment interval."
            )
        if (
            not self.model["variable_step"]
            and self.step_size is not None
            and not math.isclose(step_size, self.step_size, rel_tol=1e-12, abs_tol=0)
        ):
            raise _FMIRecoverableError(
                "The FMU does not advertise variable communication step sizes."
            )
        loader = self.loader
        self.inputs_set = False
        status = self.fmu.do_step(
            self.time,
            step_size,
            no_set_fmu_state_prior=not any(
                saved_time < self.time for _, saved_time, _, _ in self.states.values()
            ),
        )
        if status == loader.FMI2_PENDING:
            failure = loader.FMICallError(
                "fmi2DoStep", status, "asynchronous steps are not supported"
            )
            try:
                self.fmu.cancel_step()
            except loader.FMICallError as cancellation:
                failure.add_note(
                    f"Canceling the pending step also failed: {cancellation}"
                )
            raise failure
        if status in (loader.FMI2_OK, loader.FMI2_WARNING):
            reached, terminated = step_end, False
            self.step_size = step_size
            status_name = "ok" if status == loader.FMI2_OK else "warning"
        else:  # discard
            status_name = "discard"
            reached = self.fmu.get_real_status(loader.FMI2_LAST_SUCCESSFUL_TIME)
            if not math.isfinite(reached) or not self.time <= reached <= step_end:
                message = "FMU returned an invalid lastSuccessfulTime after discard."
                if self.states:
                    raise _FMIRecoverableError(message)
                raise ValueError(message)
            terminated = self.fmu.get_boolean_status(loader.FMI2_TERMINATED)
            self.reportable_discard = True
        self.time = reached
        return {
            "reached_time": reached,
            "status": status_name,
            "early_return": reached < target,
            "terminated": terminated,
        }

    @property
    def abandoned(self) -> bool:
        return self.fmu is not None and self.fmu.abandoned

    def close(self) -> None:
        fmu = self.fmu
        if fmu is None or fmu.abandoned:
            return
        failures = []
        for state, _, _, _ in self.states.values():
            if fmu.abandoned:
                break
            try:
                fmu.free_fmu_state(state)
            except Exception as failure:
                failures.append(failure)
        self.states.clear()
        for cleanup in (fmu.terminate, fmu.free_instance, fmu.free_library):
            if fmu.abandoned:
                break
            try:
                cleanup()
            except Exception as failure:
                failures.append(failure)
        if not fmu.abandoned:
            self.fmu = None
        if failures:
            first, *rest = failures
            for failure in rest:
                first.add_note(f"Additional FMI teardown failure: {failure}")
            raise first


class _HELICSWorker:
    def __init__(self) -> None:
        self.library: Any = None
        self.broker = None
        self.federate = None
        self.info = None
        self.mode = "created"
        self.received = set()
        self.time = 0.0

    def open(self, config: Mapping[str, Any]) -> dict[str, str]:
        h = importlib.import_module("helics")
        self.library = h
        identity = _package_identity("helics", config["expected_version"])
        if identity["version"].split(".")[0] != "3":
            raise ValueError("This adapter declares only the HELICS3 value-federate API.")
        broker_address = config["broker"]
        port_option = "" if config["core_type"] == "ipc" else " --useosport"
        if broker_address is None:
            try:
                self.broker = h.helicsCreateBroker(
                    config["core_type"],
                    "phydrax-" + uuid.uuid4().hex,
                    f"--federates={config['federate_count']}" + port_option,
                )
            except h.HelicsException as failure:
                raise RuntimeError(
                    f"HELICS broker creation failed: {failure}"
                ) from failure
            broker_address = h.helicsBrokerGetAddress(self.broker)
        self.info = h.helicsCreateFederateInfo()
        h.helicsFederateInfoSetCoreTypeFromString(self.info, config["core_type"])
        h.helicsFederateInfoSetCoreInitString(self.info, "--federates=1" + port_option)
        h.helicsFederateInfoSetBroker(self.info, broker_address)
        h.helicsFederateInfoSetTimeProperty(
            self.info, h.HELICS_PROPERTY_TIME_DELTA, config["time_delta"]
        )
        try:
            self.federate = h.helicsCreateValueFederate(config["name"], self.info)
        except h.HelicsException as failure:
            raise RuntimeError(
                f"HELICS federate creation failed for broker {broker_address!r}: {failure}"
            ) from failure
        h.helicsFederateInfoFree(self.info)
        self.info = None
        types = {
            "double": h.HELICS_DATA_TYPE_DOUBLE,
            "integer": h.HELICS_DATA_TYPE_INT,
            "boolean": h.HELICS_DATA_TYPE_BOOLEAN,
            "string": h.HELICS_DATA_TYPE_STRING,
            "complex": h.HELICS_DATA_TYPE_COMPLEX,
            "vector": h.HELICS_DATA_TYPE_VECTOR,
        }
        self.types = types
        self.publications = {}
        self.inputs = {}
        for channel in config["publications"]:
            handle = h.helicsFederateRegisterGlobalPublication(
                self.federate, channel["name"], types[channel["type"]], channel["unit"]
            )
            self.publications[channel["name"]] = (channel, handle)
        for channel in config["subscriptions"]:
            handle = h.helicsFederateRegisterInput(
                self.federate, channel["name"], types[channel["type"]], channel["unit"]
            )
            h.helicsInputAddTarget(handle, channel["target"])
            h.helicsInputSetOption(handle, h.HELICS_HANDLE_OPTION_CONNECTION_REQUIRED, 1)
            h.helicsInputSetOption(
                handle, h.HELICS_HANDLE_OPTION_SINGLE_CONNECTION_ONLY, 1
            )
            h.helicsInputSetOption(handle, h.HELICS_HANDLE_OPTION_STRICT_TYPE_CHECKING, 1)
            self.inputs[channel["name"]] = (channel, handle)
        identity["broker_address"] = broker_address
        identity["native_version"] = h.helicsGetVersion()
        return identity

    def call(self, operation: str, payload: Mapping[str, Any]) -> Any:
        h, federate = self.library, self.federate
        if operation == "enter_async":
            h.helicsFederateEnterExecutingModeAsync(federate)
            self.mode = "entering"
        elif operation == "enter_complete":
            h.helicsFederateEnterExecutingModeComplete(federate)
            self.mode = "executing"
            for channel, handle in self.inputs.values():
                if (
                    h.helicsInputGetOption(handle, h.HELICS_HANDLE_OPTION_CONNECTIONS)
                    != 1
                ):
                    raise ValueError(
                        f"HELICS input {channel['name']!r} requires exactly one publisher."
                    )
                if (
                    h.helicsInputGetPublicationDataType(handle)
                    != self.types[channel["type"]]
                ):
                    raise ValueError(
                        f"HELICS input {channel['name']!r} publication type differs."
                    )
                if h.helicsInputGetInjectionUnits(handle) != channel["unit"]:
                    raise ValueError(
                        f"HELICS input {channel['name']!r} requires exact units; implicit conversion is disabled."
                    )
            self.time = h.helicsFederateGetCurrentTime(federate)
            return self.time
        elif operation == "publish":
            for name, value in payload["values"].items():
                channel, handle = self.publications[name]
                kind = channel["type"]
                if kind == "double":
                    h.helicsPublicationPublishDouble(handle, value)
                elif kind == "integer":
                    h.helicsPublicationPublishInteger(handle, value)
                elif kind == "boolean":
                    h.helicsPublicationPublishBoolean(handle, value)
                elif kind == "string":
                    h.helicsPublicationPublishString(handle, value)
                elif kind == "complex":
                    h.helicsPublicationPublishComplex(handle, *value)
                else:
                    h.helicsPublicationPublishVector(handle, value)
        elif operation == "time_async":
            self.requested_time = payload["target_time"]
            h.helicsFederateRequestTimeAsync(federate, self.requested_time)
            self.mode = "advancing"
        elif operation == "time_complete":
            granted = h.helicsFederateRequestTimeComplete(federate)
            terminated = granted == h.HELICS_TIME_MAXTIME
            if (
                not math.isfinite(granted)
                or granted < self.time
                or (not terminated and granted > self.requested_time)
            ):
                raise ValueError(
                    "HELICS returned a grant outside the requested monotone interval."
                )
            self.time = granted
            self.mode = "terminated" if terminated else "executing"
            return {"time": granted, "terminated": terminated}
        elif operation == "read":
            result = []
            for name in payload["names"]:
                channel, handle = self.inputs[name]
                updated = h.helicsInputIsUpdated(handle)
                if updated:
                    self.received.add(name)
                received = name in self.received
                value, update_time = None, None
                if received:
                    update_time = h.helicsInputLastUpdateTime(handle)
                    kind = channel["type"]
                    if kind == "double":
                        value = h.helicsInputGetDouble(handle)
                    elif kind == "integer":
                        value = h.helicsInputGetInteger(handle)
                    elif kind == "boolean":
                        value = h.helicsInputGetBoolean(handle)
                    elif kind == "string":
                        if h.helicsInputGetStringSize(handle) > 1024 * 1024:
                            raise ValueError("HELICS string exceeds 1 MiB.")
                        value = h.helicsInputGetString(handle)
                    elif kind == "complex":
                        value = h.helicsInputGetComplex(handle)
                        value = [value.real, value.imag]
                    else:
                        if h.helicsInputGetVectorSize(handle) > 65536:
                            raise ValueError("HELICS vector exceeds 65536 entries.")
                        value = h.helicsInputGetVector(handle)
                result.append(
                    {
                        "channel": name,
                        "value": value,
                        "last_update_time": update_time,
                        "updated": updated,
                        "has_value": received,
                    }
                )
            return result
        else:
            raise ValueError(f"Unsupported HELICS operation {operation!r}.")
        return None

    def close(self) -> None:
        if self.library is None:
            return
        h = self.library
        try:
            if self.federate is not None:
                federate, self.federate = self.federate, None
                try:
                    h.helicsFederateFinalize(federate)
                finally:
                    h.helicsFederateFree(federate)
        finally:
            try:
                if self.info is not None:
                    h.helicsFederateInfoFree(self.info)
                    self.info = None
            finally:
                if self.broker is not None:
                    broker, self.broker = self.broker, None
                    try:
                        h.helicsBrokerDisconnect(broker)
                    finally:
                        h.helicsBrokerFree(broker)


if __name__ == "__main__":
    _worker_main(int(sys.argv[1]))
