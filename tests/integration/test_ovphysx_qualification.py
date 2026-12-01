#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Live-provider integration qualification tests for the optional ``ovphysx`` oracle."""

from __future__ import annotations

from typing import Any

import pytest

from phydrax.applications.robotics._ovphysx import ovphysx_availability
from tools.qualify_ovphysx import DEFAULT_MANIFEST, qualify


pytest.importorskip("ovphysx")


@pytest.fixture(scope="module")
def qualification_report() -> dict[str, Any]:
    return qualify(DEFAULT_MANIFEST, smoke=True, tier="all")


def test_live_ovphysx_availability_and_runtime_identity(
    qualification_report: dict[str, Any],
) -> None:
    availability = ovphysx_availability()
    assert availability.available
    assert availability.backend == "ovphysx"
    assert qualification_report["ovphysx"]["available"] is True
    assert qualification_report["runtime_identity_verified"] is True
    assert qualification_report["runtime_identity"]["identity_id"]


def test_live_ovphysx_qualification_tiers_and_refusals(
    qualification_report: dict[str, Any],
) -> None:
    assert qualification_report["status"] == "qualified-evaluated-tiers", (
        qualification_report["failed"]
    )
    fixture = qualification_report["fixtures"][0]
    assert fixture["source_sha256_matches_manifest"] is True
    smooth = fixture["tiers"]["smooth-kinematics-parity"]
    assert smooth["status"] == "passed", smooth
    assert smooth["transfer_evidence"]["zero_copy"] is True

    different_law = fixture["tiers"]["different-law-invariants-only"]
    assert different_law["status"] == "passed", different_law
    assert different_law["trajectory_parity_refusal"]["status"] == "refused"
    assert "trajectories" in different_law["not_compared"]

    for request in qualification_report["invalid_requests"]:
        assert request["status"] == "refused", request
        assert request["passed"] is True
