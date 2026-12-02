#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from phydrax import config as pxconfig


_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_operator_uq_cli_runs_end_to_end_and_writes_artifacts(tmp_path: Any) -> None:
    environment = os.environ.copy()
    environment = pxconfig.environment(
        pxconfig.RuntimeConfig(
            platforms=("cpu",),
            launch_environment=pxconfig.LaunchEnvironmentConfig(preallocate=False),
        ),
        base=environment,
        mode="defaults",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.operator_benchmarks",
            "--uq",
            "--quick",
            "--steps",
            "1",
            "--repeats",
            "1",
            "--resolution",
            "6",
            "--seeds",
            "0",
            "--alpha",
            "0.5",
            "--posterior-samples",
            "4",
            "--output",
            str(tmp_path),
            "--commit-identity",
            "integration-test",
        ],
        cwd=str(_REPO_ROOT),
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=5 * 60,
    )

    printed = json.loads(completed.stdout)
    persisted = json.loads(
        (tmp_path / "operator_uq_benchmarks.json").read_text(encoding="utf-8")
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "operator_uq_benchmarks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert printed == persisted
    assert persisted["metadata"]["commit_identity"] == "integration-test"
    assert [result["architecture"] for result in persisted["results"]] == [
        "fno",
        "deeponet",
    ]
    for result in persisted["results"]:
        assert result["seeds"] == [0]
        assert result["ensemble_size"] == 1
        assert result["training_steps"] == [1]
        assert all(
            math.isfinite(value)
            for field in ("initial_losses", "final_losses", "validation_losses")
            for value in result[field]
        )
        assert result["evaluations"]
        for evaluation in result["evaluations"]:
            assert evaluation["valid_draw_count"] > 0
            assert evaluation["valid_draw_count"] == evaluation["total_draw_count"]
            assert all(
                math.isfinite(evaluation[field])
                for field in (
                    "relative_l2",
                    "epistemic_standard_deviation",
                    "crps",
                    "energy_score",
                    "pointwise_coverage",
                    "simultaneous_coverage",
                    "interval_width",
                )
            )
    assert persisted["results"][0]["laplace"]["posterior_sample_count"] == 4
    assert persisted["results"][0]["laplace"]["geometry_preserved"]
    assert "long_rollout" in {row["name"] for row in rows}
    assert {row["architecture"] for row in rows} == {"fno", "deeponet"}
