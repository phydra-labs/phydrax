#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for finance qualification support-tuple builders and non-claims."""

from __future__ import annotations

import pytest

from phydrax.finance.qualification import (
    advanced_finance_support,
    causal_finance_support,
    deployment_support,
    validation_support,
    valuation_support,
)


def test_frontier_support_tuples_preserve_candidate_ceiling_and_non_claims() -> None:
    cubature = valuation_support(
        "cubature",
        product="geometric-basket",
        model="black-scholes",
        pricing_law="synthetic-q",
    )
    assert dict(cubature.attributes)["route"] == "cubature"

    for route in (
        "sos-bounds",
        "hodge-flow",
        "cubature",
        "rare-events",
        "process-tensor",
        "crowding-games",
        "bayesian-market-making",
        "differentiable-portfolio",
        "causal-counterfactual",
        "sequential-validation",
        "reusable-holdout",
    ):
        sup = advanced_finance_support(
            route,
            representation="synthetic-grid",
            law="synthetic-law",
        )
        attrs = dict(sup.attributes)
        assert attrs["maturity"] == "candidate"
        assert attrs["live_trading"] is False

    causal = causal_finance_support(
        "impact-deconfounding",
        estimator="tmle",
        law="physical",
        identifiable=True,
    )
    assert dict(causal.attributes)["live_trading"] is False

    val = validation_support(
        "cpcv",
        method="cpcv-pbo-dsr",
        physical_law="synthetic-p",
        budget_governed=True,
    )
    val_attrs = dict(val.attributes)
    assert val_attrs["budget_governed"] is True
    assert val_attrs["live_trading"] is False

    dep = deployment_support(
        "static-abi",
        export_target="iree",
        pipeline_execution="eager-jax",
        parity_certified=True,
    )
    dep_attrs = dict(dep.attributes)
    assert dep_attrs["live_trading"] is False
    assert dep_attrs["trade_emission"] is False


def test_support_tuples_fail_closed_on_live_trading_or_exceeding_ceiling() -> None:
    with pytest.raises(ValueError, match="live_trading"):
        deployment_support(
            "static-abi",
            export_target="stablehlo",
            pipeline_execution="eager-jax",
            parity_certified=True,
            live_trading=True,
        )
    with pytest.raises(ValueError, match="candidate ceiling"):
        advanced_finance_support(
            "sos-bounds",
            representation="moment-sdp",
            law="synthetic-q",
            candidate_ceiling="production",
        )
    with pytest.raises(ValueError, match="advanced route"):
        advanced_finance_support(
            "nonexistent-route",
            representation="synthetic",
            law="synthetic",
        )
