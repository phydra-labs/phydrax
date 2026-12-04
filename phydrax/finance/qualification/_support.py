#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Final

from ..._validation import canonical_identifier
from ...qualification._registry import SupportTuple


_VALUATION_ROUTES: Final = frozenset(
    {"analytic", "fourier", "pde", "simulation", "exercise", "bsde", "cubature"}
)
_ADVANCED_ROUTES: Final = frozenset(
    {
        "martingale-transport",
        "sos-bounds",
        "hodge-flow",
        "rough",
        "deep",
        "operator",
        "tensor",
        "cubature",
        "rare-events",
        "process-tensor",
        "crowding-games",
        "bayesian-market-making",
        "differentiable-portfolio",
        "causal-counterfactual",
        "sequential-validation",
        "reusable-holdout",
    }
)


def _common(
    capability: str,
    route: str,
    coordinates: dict[str, str | int | bool],
    /,
    *,
    backend: str,
    precision: str,
) -> SupportTuple:
    values: dict[str, str | int | bool] = {
        "route": canonical_identifier(route, "route"),
        "backend": canonical_identifier(backend, "backend"),
        "precision": canonical_identifier(precision, "precision"),
    }
    values.update(coordinates)
    return SupportTuple(capability, values)


def market_resolution_support(
    route: str,
    *,
    calendar: str,
    temporal_policy: str,
    missing_data_policy: str,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe one exact host-resolution and device-materialization route."""
    return _common(
        "finance.market-resolution",
        route,
        {
            "calendar": canonical_identifier(calendar, "calendar"),
            "temporal_policy": canonical_identifier(temporal_policy, "temporal_policy"),
            "missing_data_policy": canonical_identifier(
                missing_data_policy, "missing_data_policy"
            ),
        },
        backend=backend,
        precision=precision,
    )


def curve_support(
    route: str,
    *,
    curve_kind: str,
    interpolation: str,
    extrapolation: str,
    differentiable: bool,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe one exact curve construction or calibration route."""
    if not isinstance(differentiable, bool):
        raise TypeError("differentiable must be boolean.")
    return _common(
        "finance.curve-calibration",
        route,
        {
            "curve_kind": canonical_identifier(curve_kind, "curve_kind"),
            "interpolation": canonical_identifier(interpolation, "interpolation"),
            "extrapolation": canonical_identifier(extrapolation, "extrapolation"),
            "differentiable": differentiable,
        },
        backend=backend,
        precision=precision,
    )


def valuation_support(
    route: str,
    *,
    product: str,
    model: str,
    pricing_law: str,
    exercise: str = "none",
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe a supported Q-law valuation route without implying P dynamics."""
    route_ = canonical_identifier(route, "route")
    if route_ not in _VALUATION_ROUTES:
        raise ValueError(
            f"valuation route must be one of {', '.join(sorted(_VALUATION_ROUTES))}."
        )
    return _common(
        "finance.valuation",
        route_,
        {
            "product": canonical_identifier(product, "product"),
            "model": canonical_identifier(model, "model"),
            "pricing_law": canonical_identifier(pricing_law, "pricing_law"),
            "exercise": canonical_identifier(exercise, "exercise"),
        },
        backend=backend,
        precision=precision,
    )


def econometrics_support(
    route: str,
    *,
    estimator: str,
    target: str,
    physical_law: str,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe a historical/statistical P-law estimation route."""
    return _common(
        "finance.econometrics",
        route,
        {
            "estimator": canonical_identifier(estimator, "estimator"),
            "target": canonical_identifier(target, "target"),
            "physical_law": canonical_identifier(physical_law, "physical_law"),
        },
        backend=backend,
        precision=precision,
    )


def portfolio_support(
    route: str,
    *,
    objective: str,
    constraints: str,
    scenario_law: str,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe one portfolio optimization or allocation route."""
    return _common(
        "finance.portfolio",
        route,
        {
            "objective": canonical_identifier(objective, "objective"),
            "constraints": canonical_identifier(constraints, "constraints"),
            "scenario_law": canonical_identifier(scenario_law, "scenario_law"),
        },
        backend=backend,
        precision=precision,
    )


def exposure_xva_support(
    route: str,
    *,
    netting: str,
    collateral: str,
    default_model: str,
    wrong_way_risk: bool,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe one exposure/XVA route with explicit legal-set assumptions."""
    if not isinstance(wrong_way_risk, bool):
        raise TypeError("wrong_way_risk must be boolean.")
    return _common(
        "finance.exposure-xva",
        route,
        {
            "netting": canonical_identifier(netting, "netting"),
            "collateral": canonical_identifier(collateral, "collateral"),
            "default_model": canonical_identifier(default_model, "default_model"),
            "wrong_way_risk": wrong_way_risk,
        },
        backend=backend,
        precision=precision,
    )


def execution_support(
    route: str,
    *,
    fill_model: str,
    impact_model: str,
    control: str,
    topology: str,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe one execution/control route; it is not a live-venue claim."""
    return _common(
        "finance.execution",
        route,
        {
            "fill_model": canonical_identifier(fill_model, "fill_model"),
            "impact_model": canonical_identifier(impact_model, "impact_model"),
            "control": canonical_identifier(control, "control"),
            "topology": canonical_identifier(topology, "topology"),
        },
        backend=backend,
        precision=precision,
    )


def advanced_finance_support(
    route: str,
    *,
    representation: str,
    law: str,
    candidate_ceiling: str = "candidate",
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe an explicitly candidate-only advanced finance route."""
    route_ = canonical_identifier(route, "route")
    if route_ not in _ADVANCED_ROUTES:
        raise ValueError(
            f"advanced route must be one of {', '.join(sorted(_ADVANCED_ROUTES))}."
        )
    ceiling = canonical_identifier(candidate_ceiling, "candidate_ceiling")
    if ceiling != "candidate":
        raise ValueError("Advanced finance support cannot exceed the candidate ceiling.")
    return _common(
        "finance.advanced",
        route_,
        {
            "representation": canonical_identifier(representation, "representation"),
            "law": canonical_identifier(law, "law"),
            "maturity": ceiling,
            "live_trading": False,
        },
        backend=backend,
        precision=precision,
    )


def causal_finance_support(
    route: str,
    *,
    estimator: str,
    law: str,
    identifiable: bool,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe a causal impact, discovery, or counterfactual-stress route."""
    if not isinstance(identifiable, bool):
        raise TypeError("identifiable must be boolean.")
    return _common(
        "finance.causal",
        route,
        {
            "estimator": canonical_identifier(estimator, "estimator"),
            "law": canonical_identifier(law, "law"),
            "identifiable": identifiable,
            "live_trading": False,
        },
        backend=backend,
        precision=precision,
    )


def validation_support(
    route: str,
    *,
    method: str,
    physical_law: str,
    budget_governed: bool,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe a statistical validation, sequential testing, or holdout route."""
    if not isinstance(budget_governed, bool):
        raise TypeError("budget_governed must be boolean.")
    return _common(
        "finance.validation",
        route,
        {
            "method": canonical_identifier(method, "method"),
            "physical_law": canonical_identifier(physical_law, "physical_law"),
            "budget_governed": budget_governed,
            "live_trading": False,
        },
        backend=backend,
        precision=precision,
    )


def deployment_support(
    route: str,
    *,
    export_target: str,
    pipeline_execution: str,
    parity_certified: bool,
    live_trading: bool = False,
    backend: str = "jax",
    precision: str = "float64",
) -> SupportTuple:
    """Describe a compiled static-ABI export or pipeline route (never live trading)."""
    if not isinstance(parity_certified, bool):
        raise TypeError("parity_certified must be boolean.")
    if not isinstance(live_trading, bool):
        raise TypeError("live_trading must be boolean.")
    if live_trading:
        raise ValueError("Finance deployment support tuples forbid live_trading=True.")
    return _common(
        "finance.deployment",
        route,
        {
            "export_target": canonical_identifier(export_target, "export_target"),
            "pipeline_execution": canonical_identifier(
                pipeline_execution, "pipeline_execution"
            ),
            "parity_certified": parity_certified,
            "live_trading": False,
            "trade_emission": False,
        },
        backend=backend,
        precision=precision,
    )


__all__ = [
    "advanced_finance_support",
    "causal_finance_support",
    "curve_support",
    "deployment_support",
    "econometrics_support",
    "execution_support",
    "exposure_xva_support",
    "market_resolution_support",
    "portfolio_support",
    "validation_support",
    "valuation_support",
]
