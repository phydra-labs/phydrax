#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional runtime-loaded HiGHS (``highspy``) LP, convex QP, and MILP provider."""

from __future__ import annotations

from math import isfinite
from numbers import Integral
from types import ModuleType

import equinox as eqx

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..typing import checked
from ._availability import import_backend_module, probe_backend
from ._types import AbstractExternalBackend, BackendAvailability, BackendCapabilities


HIGHS_CAPABILITIES = BackendCapabilities(
    backend="highs",
    problem_kinds=(
        "optimization.linear-program",
        "optimization.quadratic-program",
        "optimization.mixed-integer-linear-program",
    ),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("float64",),
    supports_plan_prepare_solve_refresh=True,
    requires_explicit_release=False,
)

_HIGHS_REQUIREMENT = "install phydrax[highs]"


def highs_availability() -> BackendAvailability:
    """Probe ``highspy`` lazily without importing its native extension at package import."""
    return probe_backend(
        HIGHS_CAPABILITIES,
        module="highspy",
        requirement=_HIGHS_REQUIREMENT,
        distributions=("highspy",),
    )


class HiGHSBackend(AbstractExternalBackend):
    """Lazy host LP/QP/MILP backend inspection boundary for HiGHS."""

    @property
    def name(self) -> str:
        return "highs"

    @property
    def capabilities(self) -> BackendCapabilities:
        return HIGHS_CAPABILITIES

    def availability(self, /) -> BackendAvailability:
        return highs_availability()


def _strict_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    return int(value)


class HiGHSPlan(StrictModule):
    """Immutable deterministic HiGHS LP/QP and MILP configuration."""

    max_iterations: int = eqx.field(static=True)
    primal_feasibility_tolerance: float = eqx.field(static=True)
    dual_feasibility_tolerance: float = eqx.field(static=True)
    ipm_optimality_tolerance: float = eqx.field(static=True)
    mip_abs_gap: float = eqx.field(static=True)
    mip_rel_gap: float = eqx.field(static=True)
    mip_max_nodes: int = eqx.field(static=True)
    time_limit: float | None = eqx.field(static=True)
    presolve: bool = eqx.field(static=True)
    threads: int = eqx.field(static=True)
    random_seed: int = eqx.field(static=True)
    verbose: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_iterations: int = 100_000,
        primal_feasibility_tolerance: float = 1e-7,
        dual_feasibility_tolerance: float = 1e-7,
        ipm_optimality_tolerance: float = 1e-8,
        mip_abs_gap: float = 0.0,
        mip_rel_gap: float = 0.0,
        mip_max_nodes: int = 100_000,
        time_limit: float | None = None,
        presolve: bool = True,
        threads: int = 1,
        random_seed: int = 0,
        verbose: bool = False,
    ) -> None:
        steps = _strict_int(max_iterations, "max_iterations")
        nodes = _strict_int(mip_max_nodes, "mip_max_nodes")
        threads_ = _strict_int(threads, "threads")
        seed = _strict_int(random_seed, "random_seed")
        if steps < 1 or nodes < 1 or threads_ < 1:
            raise ValueError("HiGHS iteration, node, and thread limits must be positive.")
        if seed < 0:
            raise ValueError("HiGHS random_seed must be nonnegative.")
        tolerances = tuple(
            float(value)
            for value in (
                primal_feasibility_tolerance,
                dual_feasibility_tolerance,
                ipm_optimality_tolerance,
            )
        )
        if any(not isfinite(value) or value <= 0.0 for value in tolerances):
            raise ValueError("HiGHS tolerances must be finite and positive.")
        gaps = float(mip_abs_gap), float(mip_rel_gap)
        if any(not isfinite(value) or value < 0.0 for value in gaps):
            raise ValueError("HiGHS MIP gaps must be finite and nonnegative.")
        time = None if time_limit is None else float(time_limit)
        if time is not None and (not isfinite(time) or time <= 0.0):
            raise ValueError("time_limit must be positive finite or None.")
        self.max_iterations = steps
        (
            self.primal_feasibility_tolerance,
            self.dual_feasibility_tolerance,
            self.ipm_optimality_tolerance,
        ) = tolerances
        self.mip_abs_gap, self.mip_rel_gap = gaps
        self.mip_max_nodes = nodes
        self.time_limit = time
        self.presolve = bool(presolve)
        self.threads = threads_
        self.random_seed = seed
        self.verbose = bool(verbose)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "highs-plan",
                "max_iterations": steps,
                "tolerances": list(tolerances),
                "mip_abs_gap": gaps[0],
                "mip_rel_gap": gaps[1],
                "mip_max_nodes": nodes,
                "time_limit": time,
                "presolve": bool(presolve),
                "threads": threads_,
                "random_seed": seed,
                "verbose": bool(verbose),
            }
        )


class PreparedHiGHS(StrictModule):
    """Imported ``highspy`` module paired with immutable plan settings."""

    plan: HiGHSPlan
    module: ModuleType
    backend_version: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: HiGHSPlan,
        module: ModuleType,
        /,
        *,
        backend_version: str,
    ) -> None:
        version = str(backend_version)
        if not version:
            raise ValueError("backend_version must be non-empty.")
        self.plan = plan
        self.module = module
        self.backend_version = version


def prepare_highs(
    plan: HiGHSPlan | None = None,
    /,
    *,
    capability: str = "optimization.linear-program",
) -> PreparedHiGHS:
    """Import ``highspy`` and validate plan settings without binding numeric data."""
    selected = HiGHSPlan() if plan is None else plan
    if not isinstance(selected, HiGHSPlan):
        raise TypeError("plan must be a HiGHSPlan or None.")
    availability = highs_availability()
    module = import_backend_module(availability, capability, "highspy")
    version = dict(availability.versions).get("highspy", "unknown")
    return PreparedHiGHS(selected, module, backend_version=version)


__all__ = [
    "HIGHS_CAPABILITIES",
    "HiGHSBackend",
    "HiGHSPlan",
    "PreparedHiGHS",
    "highs_availability",
    "prepare_highs",
]
