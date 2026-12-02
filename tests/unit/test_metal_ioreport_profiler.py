#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tools import profile_metal_ioreport as profiler


def _write_executable_script(path: Path, body: str) -> Path:
    script = f"#!{sys.executable}\n{body}"
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_window_sample(
    *,
    available: bool = True,
    elapsed_seconds: float | None = 0.25,
    gpu_active_residency: float | None = 0.1,
    gpu_energy_mj: float | None = 100.0,
    gpu_power_watts: float | None = 0.4,
    dram_read_bytes: int | None = 1_000_000_000,
    dram_write_bytes: int | None = 500_000_000,
    unavailable_reason: str | None = None,
) -> profiler.IOReportWindowSample:
    return profiler.IOReportWindowSample(
        available=available,
        scope=profiler.IOREPORT_SCOPE,
        not_process_isolated=True,
        elapsed_seconds=elapsed_seconds,
        gpu_active_residency=gpu_active_residency,
        gpu_energy_mj=gpu_energy_mj,
        gpu_power_watts=gpu_power_watts,
        dram_read_bytes=dram_read_bytes,
        dram_write_bytes=dram_write_bytes,
        raw_channels=(),
        unavailable_reason=unavailable_reason,
    )


def test_list_ioreport_channels_parses_available_payload(tmp_path: Path) -> None:
    expected = {
        "available": True,
        "scope": profiler.IOREPORT_SCOPE,
        "not_process_isolated": True,
        "channels": [
            {
                "group": "Energy Model",
                "subgroup": "",
                "name": "GPU Energy",
                "format": 1,
                "unit": "nJ",
            },
            {
                "group": "GPU Stats",
                "subgroup": "GPU Performance States",
                "name": "GPUPH",
                "format": 2,
                "unit": "24Mticks",
            },
            {
                "group": "AMC Stats",
                "subgroup": "Perf Counters",
                "name": "GFX DCS RD",
                "format": 1,
                "unit": "B",
            },
        ],
    }
    probe = _write_executable_script(
        tmp_path / "mock_probe",
        f"import json, sys\n"
        f"assert sys.argv[1:] == ['--list-channels']\n"
        f"print(json.dumps({expected!r}))\n",
    )
    observed = profiler.list_ioreport_channels(probe)
    assert observed == expected


def test_unavailable_library_payload_never_fabricates_zeros(tmp_path: Path) -> None:
    reason = "libIOReport symbols unavailable on this host"
    unavailable_payload = {
        "available": False,
        "unavailable_reason": reason,
        "scope": profiler.IOREPORT_SCOPE,
        "not_process_isolated": True,
        "channels": [],
    }
    probe = _write_executable_script(
        tmp_path / "mock_unavailable_probe",
        f"import json\nprint(json.dumps({unavailable_payload!r}))\n",
    )
    listed = profiler.list_ioreport_channels(probe)
    assert listed["available"] is False
    assert listed["unavailable_reason"] == reason
    assert listed["not_process_isolated"] is True
    assert listed["channels"] == []

    summary = profiler.summarize_gpu_window(
        {**unavailable_payload, "elapsed_seconds": 0.25}
    )
    assert summary.available is False
    assert summary.unavailable_reason == reason
    assert summary.gpu_active_residency is None
    assert summary.gpu_energy_mj is None
    assert summary.gpu_power_watts is None
    assert summary.dram_read_bytes is None
    assert summary.dram_write_bytes is None
    assert summary.gpu_residency_unavailable_reason == reason
    assert summary.gpu_energy_unavailable_reason == reason
    assert summary.dram_unavailable_reason == reason


def test_list_ioreport_channels_refuses_missing_or_failing_probe(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Probe binary not found"):
        profiler.list_ioreport_channels(tmp_path / "does_not_exist")

    failing_probe = _write_executable_script(
        tmp_path / "failing_probe",
        "import sys\nsys.stderr.write('boom\\n')\nsys.exit(3)\n",
    )
    with pytest.raises(RuntimeError, match="exit 3"):
        profiler.list_ioreport_channels(failing_probe)


@pytest.mark.parametrize(
    ("unit", "raw_value", "expected_mj", "expected_watts"),
    [
        pytest.param("mJ", 500, 500.0, 2.0, id="millijoules"),
        pytest.param("uJ", 500_000, 500.0, 2.0, id="microjoules-ascii"),
        pytest.param("\u00b5J", 500_000, 500.0, 2.0, id="microjoules-micro-sign"),
        pytest.param("nJ", 500_000_000, 500.0, 2.0, id="nanojoules-m1-max"),
        pytest.param("J", 2, 2_000.0, 8.0, id="joules"),
    ],
)
def test_summarize_gpu_window_converts_energy_units_to_mj_and_watts(
    unit: str,
    raw_value: int,
    expected_mj: float,
    expected_watts: float,
) -> None:
    sample: dict[str, Any] = {
        "available": True,
        "scope": profiler.IOREPORT_SCOPE,
        "not_process_isolated": True,
        "elapsed_seconds": 0.25,
        "channels": [
            {
                "group": "Energy Model",
                "subgroup": "",
                "name": "GPU Energy",
                "format": 1,
                "unit": unit,
                "value": raw_value,
            },
            {
                "group": "GPU Stats",
                "subgroup": "GPU Performance States",
                "name": "GPUPH",
                "format": 2,
                "unit": "24Mticks",
                "states": {"OFF": 1_000, "P1": 3_000},
            },
            {
                "group": "AMC Stats",
                "subgroup": "Perf Counters",
                "name": "GFX DCS RD",
                "format": 1,
                "unit": "B",
                "value": 1024,
            },
            {
                "group": "AMC Stats",
                "subgroup": "Perf Counters",
                "name": "GFX DCS WR",
                "format": 1,
                "unit": "B",
                "value": 2048,
            },
        ],
    }
    summary = profiler.summarize_gpu_window(sample)
    assert summary.available is True
    assert summary.unavailable_reason is None
    assert summary.gpu_energy_channel == "GPU Energy"
    assert summary.gpu_energy_mj == pytest.approx(expected_mj)
    assert summary.gpu_power_watts == pytest.approx(expected_watts)
    assert summary.gpu_active_residency == pytest.approx(0.75)
    assert summary.dram_read_bytes == 1024
    assert summary.dram_write_bytes == 2048


def test_summarize_gpu_window_refuses_unknown_energy_unit_without_assuming_mj() -> None:
    sample: dict[str, Any] = {
        "available": True,
        "scope": profiler.IOREPORT_SCOPE,
        "not_process_isolated": True,
        "elapsed_seconds": 0.25,
        "channels": [
            {
                "group": "Energy Model",
                "subgroup": "",
                "name": "GPU Energy",
                "format": 1,
                "unit": "ergs",
                "value": 12345,
            },
        ],
    }
    summary = profiler.summarize_gpu_window(sample)
    assert summary.gpu_energy_mj is None
    assert summary.gpu_power_watts is None
    assert summary.gpu_energy_unavailable_reason is not None
    assert "ergs" in summary.gpu_energy_unavailable_reason
    assert summary.unavailable_reason is not None


def test_summarize_gpu_window_excludes_off_and_idle_states_from_active_residency() -> (
    None
):
    sample: dict[str, Any] = {
        "available": True,
        "scope": profiler.IOREPORT_SCOPE,
        "not_process_isolated": True,
        "elapsed_seconds": 0.5,
        "channels": [
            {
                "group": "GPU Stats",
                "subgroup": "GPU Performance States",
                "name": "GPUPH",
                "format": 2,
                "unit": "24Mticks",
                "states": {
                    "OFF": 300,
                    "IDLE": 200,
                    "Idle": 100,
                    "P1": 150,
                    "P5": 250,
                },
            }
        ],
    }
    summary = profiler.summarize_gpu_window(sample)
    assert summary.gpu_active_residency == pytest.approx(400 / 1000)
    assert summary.gpu_residency_unavailable_reason is None


def test_summarize_gpu_window_all_off_ticks_reports_measured_zero_residency() -> None:
    sample: dict[str, Any] = {
        "available": True,
        "scope": profiler.IOREPORT_SCOPE,
        "not_process_isolated": True,
        "elapsed_seconds": 0.25,
        "channels": [
            {
                "group": "GPU Stats",
                "subgroup": "GPU Performance States",
                "name": "GPUPH",
                "format": 2,
                "unit": "24Mticks",
                "states": {"OFF": 6_000_000, "P1": 0, "P2": 0},
            }
        ],
    }
    summary = profiler.summarize_gpu_window(sample)
    assert summary.gpu_active_residency == 0.0
    assert summary.gpu_residency_unavailable_reason is None


@pytest.mark.parametrize(
    ("channels", "reason_substring"),
    [
        pytest.param([], "absent", id="missing-gpuph"),
        pytest.param(
            [
                {
                    "group": "GPU Stats",
                    "subgroup": "GPU Performance States",
                    "name": "GPUPH",
                    "format": 2,
                    "unit": "24Mticks",
                    "states": {"OFF": 0, "IDLE": 0, "P1": 0},
                }
            ],
            "zero total",
            id="zero-total-ticks",
        ),
        pytest.param(
            [
                {
                    "group": "GPU Stats",
                    "subgroup": "GPU Performance States",
                    "name": "GPUPH",
                    "format": 2,
                    "unit": "24Mticks",
                    "states": {"OFF": 100, "P1": -5},
                }
            ],
            "negative",
            id="negative-ticks",
        ),
    ],
)
def test_summarize_gpu_window_reports_none_and_reason_for_missing_or_zero_residency(
    channels: list[dict[str, Any]],
    reason_substring: str,
) -> None:
    summary = profiler.summarize_gpu_window(
        {
            "available": True,
            "scope": profiler.IOREPORT_SCOPE,
            "not_process_isolated": True,
            "elapsed_seconds": 0.25,
            "channels": channels,
        }
    )
    assert summary.gpu_active_residency is None
    assert summary.gpu_residency_unavailable_reason is not None
    assert reason_substring in summary.gpu_residency_unavailable_reason
    assert summary.unavailable_reason is not None


def test_summarize_gpu_window_dram_selection_and_missing_amc_no_zero_fabrication() -> (
    None
):
    with_both = profiler.summarize_gpu_window(
        {
            "available": True,
            "scope": profiler.IOREPORT_SCOPE,
            "not_process_isolated": True,
            "elapsed_seconds": 0.25,
            "channels": [
                {
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "DCS RD",
                    "format": 1,
                    "unit": "B",
                    "value": 9_000,
                },
                {
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "DCS WR",
                    "format": 1,
                    "unit": "B",
                    "value": 8_000,
                },
                {
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "GFX DCS RD",
                    "format": 1,
                    "unit": "B",
                    "value": 3_000,
                },
                {
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "GFX DCS WR",
                    "format": 1,
                    "unit": "B",
                    "value": 1_500,
                },
            ],
        }
    )
    assert with_both.dram_read_bytes == 3_000
    assert with_both.dram_write_bytes == 1_500
    assert with_both.dram_read_channel == "GFX DCS RD"
    assert with_both.dram_write_channel == "GFX DCS WR"
    assert with_both.dram_unavailable_reason is None

    fallback_dcs = profiler.summarize_gpu_window(
        {
            "available": True,
            "scope": profiler.IOREPORT_SCOPE,
            "not_process_isolated": True,
            "elapsed_seconds": 0.25,
            "channels": [
                {
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "DCS RD",
                    "format": 1,
                    "unit": "KiB",
                    "value": 4,
                },
                {
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "DCS WR",
                    "format": 1,
                    "unit": "KiB",
                    "value": 2,
                },
            ],
        }
    )
    assert fallback_dcs.dram_read_bytes == 4_096
    assert fallback_dcs.dram_write_bytes == 2_048
    assert fallback_dcs.dram_read_channel == "DCS RD"
    assert fallback_dcs.dram_write_channel == "DCS WR"

    missing_amc = profiler.summarize_gpu_window(
        {
            "available": True,
            "scope": profiler.IOREPORT_SCOPE,
            "not_process_isolated": True,
            "elapsed_seconds": 0.25,
            "channels": [],
        }
    )
    assert missing_amc.dram_read_bytes is None
    assert missing_amc.dram_write_bytes is None
    assert missing_amc.dram_unavailable_reason is not None
    assert "AMC Stats" in missing_amc.dram_unavailable_reason


@pytest.mark.parametrize(
    ("active", "idle", "expected"),
    [
        pytest.param(
            [_make_window_sample(gpu_active_residency=0.08)],
            [_make_window_sample(gpu_active_residency=0.05)],
            "gpu_starved_host_sync",
            id="starved-low-baseline",
        ),
        pytest.param(
            [_make_window_sample(gpu_active_residency=0.72)],
            [_make_window_sample(gpu_active_residency=0.70)],
            "gpu_starved_host_sync",
            id="starved-busy-desktop-baseline",
        ),
        pytest.param(
            [
                _make_window_sample(
                    elapsed_seconds=0.25,
                    gpu_active_residency=0.85,
                    dram_read_bytes=30_000_000_000,
                    dram_write_bytes=10_000_000_000,
                )
            ],
            [
                _make_window_sample(
                    elapsed_seconds=0.25,
                    gpu_active_residency=0.10,
                    dram_read_bytes=2_000_000_000,
                    dram_write_bytes=500_000_000,
                )
            ],
            "dram_bandwidth_bound",
            id="dram-bandwidth-bound",
        ),
        pytest.param(
            [
                _make_window_sample(
                    elapsed_seconds=0.25,
                    gpu_active_residency=0.90,
                    dram_read_bytes=2_500_000_000,
                    dram_write_bytes=1_000_000_000,
                )
            ],
            [
                _make_window_sample(
                    elapsed_seconds=0.25,
                    gpu_active_residency=0.10,
                    dram_read_bytes=2_000_000_000,
                    dram_write_bytes=500_000_000,
                )
            ],
            "gpu_compute_active",
            id="gpu-compute-active",
        ),
        pytest.param(
            [
                _make_window_sample(
                    gpu_active_residency=0.80,
                    dram_read_bytes=None,
                    dram_write_bytes=None,
                )
            ],
            [
                _make_window_sample(
                    gpu_active_residency=0.05,
                    dram_read_bytes=None,
                    dram_write_bytes=None,
                )
            ],
            "gpu_compute_active",
            id="gpu-compute-active-without-amc",
        ),
        pytest.param(
            [_make_window_sample(available=False, gpu_active_residency=None)],
            [_make_window_sample(available=False, gpu_active_residency=None)],
            "unavailable",
            id="unavailable-samples",
        ),
        pytest.param(
            [_make_window_sample(gpu_active_residency=None)],
            [_make_window_sample(gpu_active_residency=0.10)],
            "unavailable",
            id="unavailable-missing-active-residency",
        ),
        pytest.param(
            [],
            [_make_window_sample(gpu_active_residency=0.10)],
            "unavailable",
            id="unavailable-empty-active",
        ),
    ],
)
def test_classify_bottleneck_covers_all_four_outcomes(
    active: list[profiler.IOReportWindowSample],
    idle: list[profiler.IOReportWindowSample],
    expected: profiler.BottleneckClassification,
) -> None:
    assert profiler.classify_bottleneck(active, idle) == expected


def test_profile_command_alternates_idle_and_active_windows_over_persistent_meter(
    tmp_path: Path,
) -> None:
    events_log = tmp_path / "events.log"
    pid_log = tmp_path / "probe_pids.log"

    mock_probe = _write_executable_script(
        tmp_path / "mock_meter_probe",
        f"""
import json, os, sys
from pathlib import Path

assert sys.argv[1:] == ["--meter"]
events_path = Path({str(events_log)!r})
pid_path = Path({str(pid_log)!r})
with pid_path.open("a", encoding="utf-8") as fh:
    fh.write(f"{{os.getpid()}}\\n")

window_index = 0
for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "START":
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write(f"START:{{window_index}}\\n")
        sys.stdout.write("OK\\n")
        sys.stdout.flush()
    elif cmd == "STOP":
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write(f"STOP:{{window_index}}\\n")
        seen_cmd = False
        lines = events_path.read_text(encoding="utf-8").splitlines()
        start_marker = f"START:{{window_index}}"
        start_pos = lines.index(start_marker)
        seen_cmd = any(entry == "CMD" for entry in lines[start_pos:])
        active_ticks = 9_000_000 if seen_cmd else 1_000_000
        off_ticks = 1_000_000 if seen_cmd else 9_000_000
        energy_nj = 2_500_000_000 if seen_cmd else 250_000_000
        dram_rd = 1_500_000_000 if seen_cmd else 1_000_000_000
        dram_wr = 500_000_000 if seen_cmd else 400_000_000
        payload = {{
            "available": True,
            "scope": {profiler.IOREPORT_SCOPE!r},
            "not_process_isolated": True,
            "elapsed_seconds": 0.25,
            "channels": [
                {{
                    "group": "Energy Model",
                    "subgroup": "",
                    "name": "GPU Energy",
                    "format": 1,
                    "unit": "nJ",
                    "value": energy_nj,
                }},
                {{
                    "group": "GPU Stats",
                    "subgroup": "GPU Performance States",
                    "name": "GPUPH",
                    "format": 2,
                    "unit": "24Mticks",
                    "states": {{"OFF": off_ticks, "P1": active_ticks}},
                }},
                {{
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "GFX DCS RD",
                    "format": 1,
                    "unit": "B",
                    "value": dram_rd,
                }},
                {{
                    "group": "AMC Stats",
                    "subgroup": "Perf Counters",
                    "name": "GFX DCS WR",
                    "format": 1,
                    "unit": "B",
                    "value": dram_wr,
                }},
            ],
        }}
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()
        window_index += 1
    elif cmd == "QUIT":
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write("QUIT\\n")
        sys.exit(0)
""",
    )

    workload = [
        sys.executable,
        "-c",
        f"from pathlib import Path; "
        f"Path({str(events_log)!r}).open('a', encoding='utf-8').write('CMD\\n')",
    ]

    report = profiler.profile_command(
        workload,
        build_dir=tmp_path,
        trials=3,
        settle_seconds=0.0,
        idle_seconds=0.01,
        probe_binary=mock_probe,
    )

    assert report.schedule == (
        ("idle", "active"),
        ("active", "idle"),
        ("idle", "active"),
    )
    assert len(pid_log.read_text(encoding="utf-8").splitlines()) == 1
    assert events_log.read_text(encoding="utf-8").splitlines() == [
        "START:0",
        "STOP:0",
        "START:1",
        "CMD",
        "STOP:1",
        "START:2",
        "CMD",
        "STOP:2",
        "START:3",
        "STOP:3",
        "START:4",
        "STOP:4",
        "START:5",
        "CMD",
        "STOP:5",
        "QUIT",
    ]
    assert report.classification == "gpu_compute_active"
    assert report.mean_active_gpu_residency == pytest.approx(0.9)
    assert report.mean_idle_gpu_residency == pytest.approx(0.1)
    assert report.delta_gpu_residency == pytest.approx(0.8)
    assert report.mean_active_gpu_power_watts == pytest.approx(10.0)
    assert report.mean_idle_gpu_power_watts == pytest.approx(1.0)
    assert report.delta_gpu_power_watts == pytest.approx(9.0)
    assert report.unavailable_reason is None
    assert json.loads(json.dumps(report.to_dict()))["schedule"] == [
        ["idle", "active"],
        ["active", "idle"],
        ["idle", "active"],
    ]


def test_profile_command_refuses_and_strips_policy_disallowed_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_env_path = tmp_path / "observed_env.json"
    mock_probe = _write_executable_script(
        tmp_path / "mock_meter_env_probe",
        f"""
import json, sys
for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "START":
        sys.stdout.write("OK\\n")
        sys.stdout.flush()
    elif cmd == "STOP":
        payload = {{
            "available": True,
            "scope": {profiler.IOREPORT_SCOPE!r},
            "not_process_isolated": True,
            "elapsed_seconds": 0.1,
            "channels": [],
        }}
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()
    elif cmd == "QUIT":
        sys.exit(0)
""",
    )
    workload = [
        sys.executable,
        "-c",
        f"import json, os; from pathlib import Path; "
        f"Path({str(observed_env_path)!r}).write_text(json.dumps(dict(os.environ)))",
    ]

    with pytest.raises(ValueError, match="MTL_CAPTURE_ENABLED"):
        profiler.profile_command(
            workload,
            build_dir=tmp_path,
            trials=1,
            settle_seconds=0.0,
            idle_seconds=0.01,
            env={"MTL_CAPTURE_ENABLED": "1"},
            probe_binary=mock_probe,
        )

    monkeypatch.setenv("MTL_CAPTURE_ENABLED", "1")
    monkeypatch.setenv("JAX_MPS_ASYNC_DISPATCH", "1")
    profiler.profile_command(
        workload,
        build_dir=tmp_path,
        trials=1,
        settle_seconds=0.0,
        idle_seconds=0.01,
        env={"PHYDRAX_TEST_MARKER": "preserved"},
        probe_binary=mock_probe,
    )
    child_env = json.loads(observed_env_path.read_text(encoding="utf-8"))
    assert "MTL_CAPTURE_ENABLED" not in child_env
    assert "JAX_MPS_ASYNC_DISPATCH" not in child_env
    assert child_env["PHYDRAX_TEST_MARKER"] == "preserved"


def test_profile_command_fails_on_nonzero_command_and_closes_meter_cleanly(
    tmp_path: Path,
) -> None:
    quit_marker = tmp_path / "quit_seen"
    mock_probe = _write_executable_script(
        tmp_path / "mock_meter_fail_probe",
        f"""
import json, sys
from pathlib import Path
for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "START":
        sys.stdout.write("OK\\n")
        sys.stdout.flush()
    elif cmd == "STOP":
        payload = {{
            "available": True,
            "scope": {profiler.IOREPORT_SCOPE!r},
            "not_process_isolated": True,
            "elapsed_seconds": 0.1,
            "channels": [],
        }}
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()
    elif cmd == "QUIT":
        Path({str(quit_marker)!r}).write_text("quit", encoding="utf-8")
        sys.exit(0)
""",
    )
    with pytest.raises(RuntimeError, match="exit code 7"):
        profiler.profile_command(
            [sys.executable, "-c", "import sys; sys.exit(7)"],
            build_dir=tmp_path,
            trials=1,
            settle_seconds=0.0,
            idle_seconds=0.01,
            probe_binary=mock_probe,
        )
    assert quit_marker.is_file()


def test_build_probe_binary_refuses_non_darwin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(profiler.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="requires macOS"):
        profiler.build_probe_binary(tmp_path)


def test_build_probe_binary_refuses_missing_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(profiler.sys, "platform", "darwin")
    missing_compiler = tmp_path / "missing_clang++"
    with pytest.raises(FileNotFoundError, match="C\\+\\+ compiler not found"):
        profiler.build_probe_binary(tmp_path, compiler=missing_compiler)


def test_build_probe_binary_reuses_fresh_cached_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(profiler.sys, "platform", "darwin")
    fake_compiler = _write_executable_script(tmp_path / "fake_clang++", "import sys\n")
    source_hash = hashlib.sha256(profiler.PROBE_SOURCE.read_bytes()).hexdigest()
    cached = tmp_path / f"metal_ioreport_probe_{source_hash[:16]}"
    cached.write_bytes(b"#!/bin/sh\n")
    cached.chmod(0o755)

    def _unexpected_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"Expected cached binary reuse; ran {args!r} {kwargs!r}")

    monkeypatch.setattr(profiler.subprocess, "run", _unexpected_run)
    observed = profiler.build_probe_binary(tmp_path, compiler=fake_compiler)
    assert observed == cached


def test_cli_list_channels_and_profile_write_json_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_probe = _write_executable_script(
        tmp_path / "cli_mock_probe",
        f"""
import json, sys
if sys.argv[1:] == ["--list-channels"]:
    print(json.dumps({{
        "available": True,
        "scope": {profiler.IOREPORT_SCOPE!r},
        "not_process_isolated": True,
        "channels": [
            {{
                "group": "GPU Stats",
                "subgroup": "GPU Performance States",
                "name": "GPUPH",
                "format": 2,
                "unit": "24Mticks",
            }}
        ],
    }}))
    sys.exit(0)
assert sys.argv[1:] == ["--meter"]
for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "START":
        sys.stdout.write("OK\\n")
        sys.stdout.flush()
    elif cmd == "STOP":
        payload = {{
            "available": True,
            "scope": {profiler.IOREPORT_SCOPE!r},
            "not_process_isolated": True,
            "elapsed_seconds": 0.1,
            "channels": [
                {{
                    "group": "GPU Stats",
                    "subgroup": "GPU Performance States",
                    "name": "GPUPH",
                    "format": 2,
                    "unit": "24Mticks",
                    "states": {{"OFF": 900, "P1": 100}},
                }}
            ],
        }}
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()
    elif cmd == "QUIT":
        sys.exit(0)
""",
    )
    monkeypatch.setattr(
        profiler, "build_probe_binary", lambda build_dir, **kwargs: mock_probe
    )

    channels_out = tmp_path / "channels.json"
    rc_list = profiler.main(
        [
            "--list-channels",
            "--build-dir",
            str(tmp_path),
            "--output",
            str(channels_out),
        ]
    )
    assert rc_list == 0
    assert json.loads(channels_out.read_text(encoding="utf-8"))["available"] is True
    assert json.loads(capsys.readouterr().out)["channels"][0]["name"] == "GPUPH"

    report_out = tmp_path / "report.json"
    rc_prof = profiler.main(
        [
            "--build-dir",
            str(tmp_path),
            "--trials",
            "2",
            "--settle-seconds",
            "0",
            "--idle-seconds",
            "0.01",
            "--output",
            str(report_out),
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc_prof == 0
    report_data = json.loads(report_out.read_text(encoding="utf-8"))
    assert report_data["schedule"] == [["idle", "active"], ["active", "idle"]]
    assert report_data["classification"] == "gpu_starved_host_sync"
    assert json.loads(capsys.readouterr().out) == report_data


def test_darwin_arm64_real_probe_compiles_and_lists_channels(tmp_path: Path) -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.skip("Real Apple Silicon libIOReport smoke test requires darwin-arm64.")
    if not profiler.DEFAULT_COMPILER.is_file():
        pytest.skip(f"C++ compiler not available at {profiler.DEFAULT_COMPILER}.")

    binary = profiler.build_probe_binary(tmp_path)
    assert binary.is_file()
    assert os.access(binary, os.X_OK)

    listed = profiler.list_ioreport_channels(binary)
    assert listed["scope"] == profiler.IOREPORT_SCOPE
    assert listed["not_process_isolated"] is True
    assert isinstance(listed["available"], bool)
    if listed["available"]:
        assert isinstance(listed["channels"], list)
        assert len(listed["channels"]) > 0
        groups = {entry["group"] for entry in listed["channels"]}
        assert groups & {"Energy Model", "GPU Stats", "AMC Stats"}
    else:
        assert listed["channels"] == []
        assert isinstance(listed.get("unavailable_reason"), str)
        assert listed["unavailable_reason"]

    report = profiler.profile_command(
        [sys.executable, "-c", "pass"],
        build_dir=tmp_path,
        trials=1,
        settle_seconds=0.0,
        idle_seconds=0.05,
    )
    assert report.schedule == (("idle", "active"),)
    assert report.not_process_isolated is True
    assert len(report.active_windows) == 1
    assert len(report.idle_windows) == 1
    if listed["available"]:
        assert report.active_windows[0].available is True
        assert report.idle_windows[0].available is True
        assert report.active_windows[0].gpu_active_residency is not None
        assert 0.0 <= report.active_windows[0].gpu_active_residency <= 1.0


def test_different_trials_cannot_supply_two_halves_of_a_paired_delta() -> None:
    present = _make_window_sample(gpu_active_residency=0.9)
    missing = _make_window_sample(available=False)
    assert (
        profiler.classify_bottleneck([present, missing], [missing, present])
        == "unavailable"
    )
    assert profiler.classify_bottleneck([present, present], [present]) == "unavailable"


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("available", "false", TypeError),
        ("not_process_isolated", "true", TypeError),
        ("not_process_isolated", False, ValueError),
        ("scope", "process", ValueError),
        ("channels", [0], TypeError),
    ],
)
def test_malformed_meter_evidence_is_not_a_measurement(
    field: str, value: object, error: type[Exception]
) -> None:
    sample = {"available": True, field: value}
    with pytest.raises(error):
        profiler.summarize_gpu_window(sample)


def test_other_gpu_state_channel_cannot_claim_gpuph_residency() -> None:
    result = profiler.summarize_gpu_window(
        {
            "available": True,
            "channels": [
                {
                    "group": "GPU Stats",
                    "subgroup": "GPU Performance States",
                    "name": "Other",
                    "format": 2,
                    "states": {"P1": 100},
                }
            ],
        }
    )
    assert result.gpu_active_residency is None


@pytest.mark.parametrize(
    "reply,error",
    [
        ("print('NO',flush=True)", RuntimeError),
        ("print('O',end='',flush=True)", TimeoutError),
        ("print('O'*65,flush=True)", ValueError),
        ("os.close(1)", RuntimeError),
    ],
    ids=["bad-ack", "partial-line", "oversized", "closed-pipe"],
)
def test_bad_reply_from_live_probe_is_bounded_and_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str, error: type[Exception]
) -> None:
    marker = tmp_path / "quit"
    probe = _write_executable_script(
        tmp_path / "meter",
        f"import os,sys\nfrom pathlib import Path\nfor cmd in sys.stdin:\n if cmd.strip()=='START': {reply}\n if cmd.strip()=='QUIT': Path({str(marker)!r}).touch(); break\n",
    )
    monkeypatch.setattr(profiler, "_METER_REPLY_SECONDS", 0.5)
    with pytest.raises(error):
        profiler.profile_command(
            [sys.executable, "-V"],
            build_dir=tmp_path,
            probe_binary=probe,
            trials=1,
            settle_seconds=0.0,
            idle_seconds=0.01,
        )
    assert marker.is_file()


@pytest.mark.parametrize("code", [0, 7])
def test_workload_log_tail_remains_bounded_and_preserves_exit(code: int) -> None:
    actual, tail = profiler._run_workload(
        (
            sys.executable,
            "-c",
            f"import sys;sys.stdout.write('x'*200000+'last-message');sys.exit({code})",
        ),
        os.environ,
    )
    assert actual == code
    if code:
        assert len(tail) == 65536 and tail.endswith(b"last-message")
    else:
        assert tail == b""
