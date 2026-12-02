#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unshipped developer-only Apple Silicon GPU/DRAM profiler via libIOReport.

This tool builds and drives `tools/metal_ioreport_probe.cpp`, a standalone
weak-linked `libIOReport` probe that samples system-wide Apple Silicon counters
(`Energy Model`, `GPU Stats`, and `AMC Stats`). Because `libIOReport` counters
are system-wide and not process-isolated, profiling runs alternating
`(idle, active)` / `(active, idle)` paired windows across trials and classifies
the workload from active-minus-idle counter deltas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import select
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, IO, Literal, NamedTuple


IOREPORT_SCOPE = "system_wide_apple_silicon_counters"
DEFAULT_COMPILER = Path("/usr/bin/clang++")
PROBE_SOURCE = Path(__file__).resolve().with_name("metal_ioreport_probe.cpp")
_METER_REPLY_SECONDS = 30.0
_METER_REPLY_BYTES = 4 * 1024 * 1024

type BottleneckClassification = Literal[
    "gpu_starved_host_sync",
    "dram_bandwidth_bound",
    "gpu_compute_active",
    "unavailable",
]
type WindowPhase = Literal["idle", "active"]

# Metal companion switches refused by the qualified execution policy
# (see native/metal/patches/11-fixed-runtime-policy.patch).
POLICY_REFUSED_ENV_VARS: frozenset[str] = frozenset(
    {
        "JAX_MPS_ASYNC_DISPATCH",
        "MPS_NO_COMPILE",
        "JAX_MPS_CACHE_LIMIT_BYTES",
        "MPS_PROFILE",
        "JAX_MPS_GPU_CAPTURE",
        "MTL_CAPTURE_ENABLED",
        "JAX_MPS_GPU_CAPTURE_DISPATCHES",
        "JAX_MPS_DUMP_OPTIMIZED_IR",
        "MLX_DISABLE_COMPILE",
        "MLX_METAL_GPU_ARCH",
        "MLX_METAL_FAST_SYNCH",
        "MLX_ENABLE_TF32",
    }
)

GPU_ACTIVE_DELTA_RESIDENCY_THRESHOLD: float = 0.15
DRAM_BANDWIDTH_BOUND_DELTA_GBPS: float = 50.0

_INACTIVE_GPU_STATES: frozenset[str] = frozenset({"OFF", "IDLE"})

_ENERGY_UNIT_TO_MJ: dict[str, float] = {
    "J": 1_000.0,
    "mJ": 1.0,
    "uJ": 1e-3,
    "\u00b5J": 1e-3,
    "\u03bcJ": 1e-3,
    "nJ": 1e-6,
}

_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "B": 1,
    "KB": 1_000,
    "KiB": 1_024,
    "MB": 1_000_000,
    "MiB": 1_024 * 1_024,
    "GB": 1_000_000_000,
    "GiB": 1_024 * 1_024 * 1_024,
}

_DRAM_COUNTER_PAIRS: tuple[tuple[str, str], ...] = (
    ("GFX DCS RD", "GFX DCS WR"),
    ("GPU DCS RD", "GPU DCS WR"),
    ("DCS RD", "DCS WR"),
)


@dataclass(frozen=True, slots=True)
class IOReportChannel:
    """One system-wide Apple Silicon libIOReport counter channel."""

    group: str
    subgroup: str
    name: str
    format: int
    unit: str
    value: int | None = None
    states: tuple[tuple[str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": self.format,
            "group": self.group,
            "name": self.name,
            "subgroup": self.subgroup,
            "unit": self.unit,
        }
        if self.value is not None:
            payload["value"] = self.value
        if self.states:
            payload["states"] = {state: ticks for state, ticks in self.states}
        return payload


@dataclass(frozen=True, slots=True)
class IOReportWindowSample:
    """Summarized system-wide Apple Silicon GPU/DRAM telemetry for one window."""

    available: bool
    scope: str
    not_process_isolated: bool
    elapsed_seconds: float | None
    gpu_active_residency: float | None
    gpu_energy_mj: float | None
    gpu_power_watts: float | None
    dram_read_bytes: int | None
    dram_write_bytes: int | None
    raw_channels: tuple[IOReportChannel, ...]
    unavailable_reason: str | None = None
    gpu_residency_unavailable_reason: str | None = None
    gpu_energy_unavailable_reason: str | None = None
    dram_unavailable_reason: str | None = None
    gpu_energy_channel: str | None = None
    dram_read_channel: str | None = None
    dram_write_channel: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "dram_read_bytes": self.dram_read_bytes,
            "dram_read_channel": self.dram_read_channel,
            "dram_unavailable_reason": self.dram_unavailable_reason,
            "dram_write_bytes": self.dram_write_bytes,
            "dram_write_channel": self.dram_write_channel,
            "elapsed_seconds": self.elapsed_seconds,
            "gpu_active_residency": self.gpu_active_residency,
            "gpu_energy_channel": self.gpu_energy_channel,
            "gpu_energy_mj": self.gpu_energy_mj,
            "gpu_energy_unavailable_reason": self.gpu_energy_unavailable_reason,
            "gpu_power_watts": self.gpu_power_watts,
            "gpu_residency_unavailable_reason": self.gpu_residency_unavailable_reason,
            "not_process_isolated": self.not_process_isolated,
            "raw_channels": [channel.to_dict() for channel in self.raw_channels],
            "scope": self.scope,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True, slots=True)
class IOReportProfileReport:
    """Paired alternating idle/active Apple Silicon profiling report."""

    command: tuple[str, ...]
    probe_binary: str
    scope: str
    not_process_isolated: bool
    trials: int
    settle_seconds: float
    idle_seconds: float
    schedule: tuple[tuple[WindowPhase, WindowPhase], ...]
    active_windows: tuple[IOReportWindowSample, ...]
    idle_windows: tuple[IOReportWindowSample, ...]
    classification: BottleneckClassification
    mean_active_gpu_residency: float | None
    mean_idle_gpu_residency: float | None
    delta_gpu_residency: float | None
    mean_active_gpu_power_watts: float | None
    mean_idle_gpu_power_watts: float | None
    delta_gpu_power_watts: float | None
    mean_active_dram_bandwidth_gbps: float | None
    mean_idle_dram_bandwidth_gbps: float | None
    delta_dram_bandwidth_gbps: float | None
    unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_windows": [window.to_dict() for window in self.active_windows],
            "classification": self.classification,
            "command": list(self.command),
            "delta_dram_bandwidth_gbps": self.delta_dram_bandwidth_gbps,
            "delta_gpu_power_watts": self.delta_gpu_power_watts,
            "delta_gpu_residency": self.delta_gpu_residency,
            "idle_seconds": self.idle_seconds,
            "idle_windows": [window.to_dict() for window in self.idle_windows],
            "mean_active_dram_bandwidth_gbps": self.mean_active_dram_bandwidth_gbps,
            "mean_active_gpu_power_watts": self.mean_active_gpu_power_watts,
            "mean_active_gpu_residency": self.mean_active_gpu_residency,
            "mean_idle_dram_bandwidth_gbps": self.mean_idle_dram_bandwidth_gbps,
            "mean_idle_gpu_power_watts": self.mean_idle_gpu_power_watts,
            "mean_idle_gpu_residency": self.mean_idle_gpu_residency,
            "not_process_isolated": self.not_process_isolated,
            "probe_binary": self.probe_binary,
            "schedule": [list(pair) for pair in self.schedule],
            "scope": self.scope,
            "settle_seconds": self.settle_seconds,
            "trials": self.trials,
            "unavailable_reason": self.unavailable_reason,
        }


def build_probe_binary(build_dir: Path, *, compiler: Path = DEFAULT_COMPILER) -> Path:
    """Compile `tools/metal_ioreport_probe.cpp` into `build_dir` if not already fresh."""
    if sys.platform != "darwin":
        raise RuntimeError(
            "Apple Silicon libIOReport probe requires macOS (darwin); "
            f"current platform is {sys.platform!r}."
        )
    if not compiler.is_file():
        raise FileNotFoundError(
            f"C++ compiler not found at {compiler}; "
            "cannot build metal_ioreport_probe.cpp."
        )
    if not PROBE_SOURCE.is_file():
        raise FileNotFoundError(f"libIOReport probe source not found at {PROBE_SOURCE}.")

    source_hash = hashlib.sha256(PROBE_SOURCE.read_bytes()).hexdigest()
    build_dir.mkdir(parents=True, exist_ok=True)
    output_binary = build_dir / f"metal_ioreport_probe_{source_hash[:16]}"
    if output_binary.is_file() and os.access(output_binary, os.X_OK):
        return output_binary

    staged_binary = build_dir / f".{output_binary.name}.{os.getpid()}.tmp"
    compile_cmd = [
        str(compiler),
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-framework",
        "CoreFoundation",
        "-weak-lIOReport",
        str(PROBE_SOURCE),
        "-o",
        str(staged_binary),
    ]
    result = subprocess.run(
        compile_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if staged_binary.exists():
            staged_binary.unlink()
        raise RuntimeError(
            f"Failed to compile {PROBE_SOURCE} (exit {result.returncode}):\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    os.replace(staged_binary, output_binary)
    return output_binary


def list_ioreport_channels(probe_binary: Path) -> dict[str, Any]:
    """Invoke `probe_binary --list-channels` and return its parsed JSON payload."""
    if not probe_binary.is_file():
        raise FileNotFoundError(f"Probe binary not found at {probe_binary}.")
    result = subprocess.run(
        [str(probe_binary), "--list-channels"],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Probe --list-channels failed (exit {result.returncode}):\n"
            f"stderr:\n{result.stderr}"
        )
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise ValueError(
            "Probe --list-channels must emit a JSON object; "
            f"got {type(payload).__name__}."
        )
    return payload


def _parse_optional_positive_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def _parse_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"Channel field {field!r} must be an integer; got {raw!r}.")
    return raw


def _parse_channel(raw: Mapping[str, Any]) -> IOReportChannel:
    group = str(raw.get("group", ""))
    subgroup = str(raw.get("subgroup", ""))
    name = str(raw.get("name", ""))
    fmt = _parse_int(raw.get("format", 0), "format")
    unit = str(raw.get("unit", ""))

    value_raw = raw.get("value")
    value: int | None = None
    if value_raw is not None:
        value = _parse_int(value_raw, "value")

    states_raw = raw.get("states")
    states: tuple[tuple[str, int], ...] = ()
    if states_raw is not None:
        if not isinstance(states_raw, Mapping):
            raise TypeError(
                f"Channel {name!r} states must be a mapping; "
                f"got {type(states_raw).__name__}."
            )
        states = tuple(
            (str(state_name), _parse_int(ticks, f"states[{state_name!r}]"))
            for state_name, ticks in states_raw.items()
        )

    return IOReportChannel(
        group=group,
        subgroup=subgroup,
        name=name,
        format=fmt,
        unit=unit,
        value=value,
        states=states,
    )


def _find_gpu_state_channel(
    channels: Sequence[IOReportChannel],
) -> IOReportChannel | None:
    for channel in channels:
        if (
            channel.group == "GPU Stats"
            and channel.subgroup == "GPU Performance States"
            and channel.name == "GPUPH"
            and channel.format == 2
        ):
            return channel
    return None


def _extract_gpu_residency(
    channels: Sequence[IOReportChannel],
) -> tuple[float | None, str | None]:
    channel = _find_gpu_state_channel(channels)
    if channel is None or not channel.states:
        return (
            None,
            "GPU Performance States (GPUPH) state-residency channel absent",
        )
    if any(ticks < 0 for _, ticks in channel.states):
        return (
            None,
            "GPU Performance States (GPUPH) reported negative residency ticks",
        )
    total_ticks = sum(ticks for _, ticks in channel.states)
    if total_ticks == 0:
        return (
            None,
            "GPU Performance States (GPUPH) reported zero total residency ticks",
        )
    active_ticks = sum(
        ticks
        for state_name, ticks in channel.states
        if state_name.strip().upper() not in _INACTIVE_GPU_STATES
    )
    return active_ticks / total_ticks, None


def _find_gpu_energy_channel(
    channels: Sequence[IOReportChannel],
) -> IOReportChannel | None:
    for preferred_name in ("GPU Energy", "GPU0"):
        for channel in channels:
            if (
                channel.group == "Energy Model"
                and channel.name == preferred_name
                and channel.format == 1
            ):
                return channel
    return None


def _extract_gpu_energy(
    channels: Sequence[IOReportChannel],
    elapsed_seconds: float | None,
) -> tuple[float | None, float | None, str | None, str | None]:
    channel = _find_gpu_energy_channel(channels)
    if channel is None or channel.value is None:
        return None, None, None, "Energy Model GPU energy channel absent"
    unit_scale = _ENERGY_UNIT_TO_MJ.get(channel.unit)
    if unit_scale is None:
        return (
            None,
            None,
            channel.name,
            f"Unsupported GPU energy unit label {channel.unit!r} on {channel.name!r}",
        )
    if channel.value < 0:
        return (
            None,
            None,
            channel.name,
            f"Negative GPU energy delta ({channel.value} {channel.unit}) on {channel.name!r}",
        )
    energy_mj = float(channel.value) * unit_scale
    if elapsed_seconds is None:
        return (
            energy_mj,
            None,
            channel.name,
            "Elapsed window duration missing or non-positive; cannot compute GPU power",
        )
    power_watts = (energy_mj * 1e-3) / elapsed_seconds
    return energy_mj, power_watts, channel.name, None


def _scale_bytes(channel: IOReportChannel) -> tuple[int | None, str | None]:
    if channel.value is None:
        return None, f"AMC Stats channel {channel.name!r} has no scalar value"
    multiplier = _BYTE_UNIT_MULTIPLIERS.get(channel.unit)
    if multiplier is None:
        return (
            None,
            f"Unsupported DRAM byte unit label {channel.unit!r} on {channel.name!r}",
        )
    if channel.value < 0:
        return (
            None,
            f"Negative DRAM counter delta ({channel.value} {channel.unit}) "
            f"on {channel.name!r}",
        )
    return channel.value * multiplier, None


def _extract_dram_bytes(
    channels: Sequence[IOReportChannel],
) -> tuple[int | None, int | None, str | None, str | None, str | None]:
    amc_by_name: dict[str, IOReportChannel] = {}
    for channel in channels:
        if channel.group != "AMC Stats" or channel.format != 1:
            continue
        if channel.subgroup == "Perf Counters" or channel.name not in amc_by_name:
            amc_by_name[channel.name] = channel

    for read_name, write_name in _DRAM_COUNTER_PAIRS:
        read_ch = amc_by_name.get(read_name)
        write_ch = amc_by_name.get(write_name)
        if read_ch is None or write_ch is None:
            continue
        read_bytes, read_err = _scale_bytes(read_ch)
        write_bytes, write_err = _scale_bytes(write_ch)
        if read_err is not None or write_err is not None:
            reason = "; ".join(msg for msg in (read_err, write_err) if msg is not None)
            return None, None, read_name, write_name, reason
        return read_bytes, write_bytes, read_name, write_name, None

    return (
        None,
        None,
        None,
        None,
        "AMC Stats DRAM read/write channels (GFX DCS RD/WR or DCS RD/WR) absent",
    )


def summarize_gpu_window(sample: Mapping[str, Any]) -> IOReportWindowSample:
    """Summarize one raw JSON window emitted by `metal_ioreport_probe --meter`."""
    scope = sample.get("scope", IOREPORT_SCOPE)
    not_process_isolated = sample.get("not_process_isolated", True)
    available = sample.get("available")
    if not isinstance(available, bool) or not isinstance(not_process_isolated, bool):
        raise TypeError("IOReport availability and isolation fields must be booleans.")
    if scope != IOREPORT_SCOPE or not not_process_isolated:
        raise ValueError(
            "IOReport windows must identify system-wide, non-isolated counters."
        )
    elapsed_seconds = _parse_optional_positive_float(sample.get("elapsed_seconds"))

    raw_list = sample.get("channels", ())
    if not isinstance(raw_list, Sequence) or isinstance(raw_list, str | bytes):
        raise TypeError(
            f"Sample 'channels' must be a sequence; got {type(raw_list).__name__}."
        )
    channels = []
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            raise TypeError("IOReport channel must be an object.")
        channels.append(_parse_channel(entry))
    parsed_channels = tuple(channels)

    if not available:
        reason = str(
            sample.get("unavailable_reason") or "libIOReport window sample unavailable"
        )
        return IOReportWindowSample(
            available=False,
            scope=scope,
            not_process_isolated=not_process_isolated,
            elapsed_seconds=elapsed_seconds,
            gpu_active_residency=None,
            gpu_energy_mj=None,
            gpu_power_watts=None,
            dram_read_bytes=None,
            dram_write_bytes=None,
            raw_channels=parsed_channels,
            unavailable_reason=reason,
            gpu_residency_unavailable_reason=reason,
            gpu_energy_unavailable_reason=reason,
            dram_unavailable_reason=reason,
        )

    gpu_residency, residency_reason = _extract_gpu_residency(parsed_channels)
    gpu_energy_mj, gpu_power_watts, energy_ch, energy_reason = _extract_gpu_energy(
        parsed_channels, elapsed_seconds
    )
    dram_read_bytes, dram_write_bytes, dram_rd_ch, dram_wr_ch, dram_reason = (
        _extract_dram_bytes(parsed_channels)
    )

    reasons = [
        reason
        for reason in (residency_reason, energy_reason, dram_reason)
        if reason is not None
    ]
    combined_reason = "; ".join(reasons) if reasons else None

    return IOReportWindowSample(
        available=True,
        scope=scope,
        not_process_isolated=not_process_isolated,
        elapsed_seconds=elapsed_seconds,
        gpu_active_residency=gpu_residency,
        gpu_energy_mj=gpu_energy_mj,
        gpu_power_watts=gpu_power_watts,
        dram_read_bytes=dram_read_bytes,
        dram_write_bytes=dram_write_bytes,
        raw_channels=parsed_channels,
        unavailable_reason=combined_reason,
        gpu_residency_unavailable_reason=residency_reason,
        gpu_energy_unavailable_reason=energy_reason,
        dram_unavailable_reason=dram_reason,
        gpu_energy_channel=energy_ch,
        dram_read_channel=dram_rd_ch,
        dram_write_channel=dram_wr_ch,
    )


class _PairedMean(NamedTuple):
    active: float | None
    idle: float | None
    delta: float | None


def _paired_mean(
    active: Sequence[IOReportWindowSample],
    idle: Sequence[IOReportWindowSample],
    metric: Callable[[IOReportWindowSample], float | None],
) -> _PairedMean:
    if len(active) != len(idle):
        return _PairedMean(None, None, None)
    total_active = total_idle = difference = 0.0
    count = 0
    for a, b in zip(active, idle, strict=True):
        if not a.available or not b.available:
            continue
        x, y = metric(a), metric(b)
        if x is not None and y is not None:
            total_active += x
            total_idle += y
            difference += x - y
            count += 1
    return (
        _PairedMean(total_active / count, total_idle / count, difference / count)
        if count
        else _PairedMean(None, None, None)
    )


def _window_dram_bandwidth_gbps(window: IOReportWindowSample) -> float | None:
    if (
        not window.available
        or window.dram_read_bytes is None
        or window.dram_write_bytes is None
        or window.elapsed_seconds is None
        or window.elapsed_seconds <= 0.0
    ):
        return None
    total_bytes = window.dram_read_bytes + window.dram_write_bytes
    return total_bytes / (window.elapsed_seconds * 1e9)


def classify_bottleneck(
    active: Sequence[IOReportWindowSample],
    idle: Sequence[IOReportWindowSample],
) -> BottleneckClassification:
    """Classify workload execution regime from paired active and idle windows."""
    residency = _paired_mean(active, idle, lambda w: w.gpu_active_residency)
    bandwidth = _paired_mean(active, idle, _window_dram_bandwidth_gbps)
    return _classify_deltas(residency.delta, bandwidth.delta)


def _classify_deltas(
    residency: float | None, bandwidth: float | None
) -> BottleneckClassification:
    if residency is None:
        return "unavailable"
    if residency < GPU_ACTIVE_DELTA_RESIDENCY_THRESHOLD:
        return "gpu_starved_host_sync"
    if bandwidth is not None and bandwidth >= DRAM_BANDWIDTH_BOUND_DELTA_GBPS:
        return "dram_bandwidth_bound"
    return "gpu_compute_active"


def _prepare_command_env(env: Mapping[str, str] | None) -> dict[str, str]:
    if env is not None:
        refused = sorted(POLICY_REFUSED_ENV_VARS.intersection(env))
        if refused:
            raise ValueError(
                "Refused to pass policy-disallowed Metal environment switch(es): "
                + ", ".join(refused)
            )
    merged = {
        key: value
        for key, value in os.environ.items()
        if key not in POLICY_REFUSED_ENV_VARS
    }
    if env is not None:
        merged.update(env)
    return merged


class _MeterSession:
    """Persistent stdin/stdout pipe controller for `metal_ioreport_probe --meter`."""

    def __init__(self, probe_binary: Path) -> None:
        self._probe_binary = probe_binary
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> _MeterSession:
        if not self._probe_binary.is_file():
            raise FileNotFoundError(f"Probe binary not found at {self._probe_binary}.")
        self._proc = subprocess.Popen(
            [str(self._probe_binary), "--meter"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Diagnostics go to the caller; an unread stderr pipe can block the meter.
            stderr=None,
            bufsize=0,
        )
        return self

    def _require_pipes(
        self,
    ) -> tuple[subprocess.Popen[bytes], IO[bytes], IO[bytes]]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Meter session is not active.")
        return proc, proc.stdin, proc.stdout

    def _exchange(self, command: bytes, limit: int) -> bytearray:
        _, stdin, stdout = self._require_pipes()
        stdin.write(command + b"\n")
        stdin.flush()
        reply = bytearray()
        deadline = time.monotonic() + _METER_REPLY_SECONDS
        while len(reply) < limit:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stdout], [], [], remaining)[0]:
                raise TimeoutError(f"Meter timed out replying to {command!r}.")
            part = os.read(stdout.fileno(), min(65536, limit - len(reply)))
            if not part:
                raise RuntimeError(f"Meter closed stdout before completing {command!r}.")
            reply.extend(part)
            if b"\n" in part:
                if part.find(b"\n") != len(part) - 1:
                    raise ValueError("Meter sent unsolicited data after its response.")
                return reply
        raise ValueError(f"Meter response to {command!r} exceeded {limit} bytes.")

    def start_window(self) -> None:
        response = self._exchange(b"START", 64)
        if response.strip() != b"OK":
            raise RuntimeError(f"Expected 'OK' from probe after START, got {response!r}.")

    def stop_window(self) -> dict[str, Any]:
        payload = json.loads(self._exchange(b"STOP", _METER_REPLY_BYTES))
        if not isinstance(payload, dict):
            raise ValueError(
                "Probe --meter STOP must emit a JSON object; "
                f"got {type(payload).__name__}."
            )
        return payload

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.write(b"QUIT\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=5.0)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        self.close()


def _run_workload(
    command: tuple[str, ...], env: Mapping[str, str], /
) -> tuple[int, bytes]:
    """Continuously drain the process; only its final 64 KiB are diagnostic."""
    with subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as proc:
        if proc.stdout is None:
            raise RuntimeError("Profiled command has no diagnostic stream.")
        previous = final = b""
        while chunk := proc.stdout.read(65536):
            previous, final = final, chunk
        code = proc.wait()
        return code, (previous + final)[-65536:] if code else b""


def profile_command(
    command: Sequence[str],
    *,
    build_dir: Path,
    trials: int = 3,
    settle_seconds: float = 0.15,
    idle_seconds: float = 0.25,
    env: Mapping[str, str] | None = None,
    probe_binary: Path | None = None,
) -> IOReportProfileReport:
    """Profile `command` with alternating `(idle, active)` / `(active, idle)` windows."""
    command_tuple = tuple(command)
    if not command_tuple:
        raise ValueError("command must be a non-empty sequence of arguments.")
    if trials < 1:
        raise ValueError(f"trials must be >= 1; got {trials}.")
    if not math.isfinite(settle_seconds) or settle_seconds < 0.0:
        raise ValueError(
            f"settle_seconds must be a finite value >= 0; got {settle_seconds!r}."
        )
    if not math.isfinite(idle_seconds) or idle_seconds <= 0.0:
        raise ValueError(
            f"idle_seconds must be a finite value > 0; got {idle_seconds!r}."
        )

    command_env = _prepare_command_env(env)
    resolved_probe = (
        probe_binary if probe_binary is not None else build_probe_binary(build_dir)
    )

    active_windows: list[IOReportWindowSample] = []
    idle_windows: list[IOReportWindowSample] = []
    schedule: list[tuple[WindowPhase, WindowPhase]] = []

    with _MeterSession(resolved_probe) as meter:
        for trial in range(trials):
            slot_phases: list[WindowPhase] = []
            for slot in range(2):
                phase: WindowPhase = "idle" if (trial + slot) % 2 == 0 else "active"
                slot_phases.append(phase)
                if settle_seconds > 0.0:
                    time.sleep(settle_seconds)
                if phase == "idle":
                    meter.start_window()
                    time.sleep(idle_seconds)
                    raw_window = meter.stop_window()
                    idle_windows.append(summarize_gpu_window(raw_window))
                else:
                    meter.start_window()
                    code, tail = _run_workload(command_tuple, command_env)
                    raw_window = meter.stop_window()
                    if code:
                        diagnostic = tail.decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"Profiled command failed with exit code {code}: {command_tuple!r}\nFinal output:\n{diagnostic}"
                        )
                    active_windows.append(summarize_gpu_window(raw_window))
            schedule.append((slot_phases[0], slot_phases[1]))

    active_tuple = tuple(active_windows)
    idle_tuple = tuple(idle_windows)
    residency = _paired_mean(active_tuple, idle_tuple, lambda w: w.gpu_active_residency)
    power = _paired_mean(active_tuple, idle_tuple, lambda w: w.gpu_power_watts)
    bandwidth = _paired_mean(active_tuple, idle_tuple, _window_dram_bandwidth_gbps)
    classification = _classify_deltas(residency.delta, bandwidth.delta)

    unique_reasons: list[str] = []
    for window in (*active_tuple, *idle_tuple):
        if window.unavailable_reason and window.unavailable_reason not in unique_reasons:
            unique_reasons.append(window.unavailable_reason)
    unavailable_reason = "; ".join(unique_reasons) if unique_reasons else None

    return IOReportProfileReport(
        command=command_tuple,
        probe_binary=str(resolved_probe),
        scope=IOREPORT_SCOPE,
        not_process_isolated=True,
        trials=trials,
        settle_seconds=settle_seconds,
        idle_seconds=idle_seconds,
        schedule=tuple(schedule),
        active_windows=active_tuple,
        idle_windows=idle_tuple,
        classification=classification,
        mean_active_gpu_residency=residency.active,
        mean_idle_gpu_residency=residency.idle,
        delta_gpu_residency=residency.delta,
        mean_active_gpu_power_watts=power.active,
        mean_idle_gpu_power_watts=power.idle,
        delta_gpu_power_watts=power.delta,
        mean_active_dram_bandwidth_gbps=bandwidth.active,
        mean_idle_dram_bandwidth_gbps=bandwidth.idle,
        delta_dram_bandwidth_gbps=bandwidth.delta,
        unavailable_reason=unavailable_reason,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Developer-only Apple Silicon libIOReport GPU/DRAM profiler "
            "(system-wide counters, not process-isolated)."
        )
    )
    parser.add_argument(
        "--list-channels",
        action="store_true",
        help="List available Energy Model, GPU Stats, and AMC Stats channels and exit.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path(".tmp/metal-ioreport"),
        help="Directory for caching the compiled metal_ioreport_probe binary.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of paired idle/active trials to execute (default: 3).",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=0.15,
        help="Settling pause before each metered window in seconds (default: 0.15).",
    )
    parser.add_argument(
        "--idle-seconds",
        type=float,
        default=0.25,
        help="Duration of each idle baseline window in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write canonical JSON output.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to profile after '--'.",
    )
    return parser


def _write_json_output(payload: Mapping[str, Any], output_path: Path | None) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Apple Silicon libIOReport profiling."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]

    if args.list_channels:
        if command:
            parser.error("--list-channels does not accept a command to profile.")
        probe_binary = build_probe_binary(args.build_dir)
        channels_payload = list_ioreport_channels(probe_binary)
        _write_json_output(channels_payload, args.output)
        return 0

    if not command:
        parser.error("Provide --list-channels or a command after '--'.")

    report = profile_command(
        command,
        build_dir=args.build_dir,
        trials=args.trials,
        settle_seconds=args.settle_seconds,
        idle_seconds=args.idle_seconds,
    )
    _write_json_output(report.to_dict(), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
