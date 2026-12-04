#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import pytest

import phydrax as phx
from phydrax.backends import highs as highs_backend


def test_highs_capabilities_and_plan_contracts() -> None:
    capabilities = phx.backends.HIGHS_CAPABILITIES
    availability = phx.backends.highs_availability()
    backend = phx.backends.HiGHSBackend()

    assert backend.name == "highs"
    assert backend.capabilities == capabilities
    assert capabilities.backend == "highs"
    assert capabilities.host_only
    assert capabilities.supports("optimization.linear-program")
    assert capabilities.supports("optimization.quadratic-program")
    assert capabilities.supports("optimization.mixed-integer-linear-program")
    assert capabilities.supports_plan_prepare_solve_refresh
    assert not capabilities.requires_explicit_release
    assert availability.requirement == "install phydrax[highs]"

    plan = phx.backends.HiGHSPlan(
        max_iterations=500,
        mip_abs_gap=1e-4,
        mip_rel_gap=1e-3,
        mip_max_nodes=250,
        time_limit=15.0,
        presolve=False,
        threads=1,
        random_seed=42,
    )
    same = phx.backends.HiGHSPlan(
        max_iterations=500,
        mip_abs_gap=1e-4,
        mip_rel_gap=1e-3,
        mip_max_nodes=250,
        time_limit=15.0,
        presolve=False,
        threads=1,
        random_seed=42,
    )
    different = phx.backends.HiGHSPlan(random_seed=43)
    assert plan.plan_id == same.plan_id
    assert plan.plan_id != different.plan_id

    with pytest.raises(ValueError, match="positive"):
        phx.backends.HiGHSPlan(max_iterations=0)
    with pytest.raises(ValueError, match="positive"):
        phx.backends.HiGHSPlan(mip_max_nodes=0)
    with pytest.raises(ValueError, match="positive"):
        phx.backends.HiGHSPlan(threads=0)
    with pytest.raises(ValueError, match="nonnegative"):
        phx.backends.HiGHSPlan(random_seed=-1)
    with pytest.raises(ValueError, match="positive"):
        phx.backends.HiGHSPlan(time_limit=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        phx.backends.HiGHSPlan(mip_abs_gap=-1e-4)
    with pytest.raises(ValueError, match="positive"):
        phx.backends.HiGHSPlan(primal_feasibility_tolerance=0.0)
    with pytest.raises(TypeError, match="integer"):
        phx.backends.HiGHSPlan(threads=True)


def test_unavailable_highs_fails_at_explicit_prepare_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unavailable = phx.backends.BackendAvailability(
        capabilities=phx.backends.HIGHS_CAPABILITIES,
        available=False,
        requirement="install phydrax[highs]",
        reason="required module 'highspy' is not installed",
    )
    monkeypatch.setattr(highs_backend, "highs_availability", lambda: unavailable)

    with pytest.raises(phx.backends.BackendUnavailableError, match="highs"):
        phx.backends.prepare_highs()


def test_live_highs_prepare_when_installed() -> None:
    if not phx.backends.highs_availability().available:
        pytest.skip("highspy is not installed in this environment.")

    prepared = phx.backends.prepare_highs()
    assert prepared.plan.plan_id == phx.backends.HiGHSPlan().plan_id
    assert prepared.backend_version
