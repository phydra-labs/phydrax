#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import Any, Literal, TypeAlias

import equinox as eqx

from .._differentiation import (
    branch_policy_contract,
    BranchDifferentiationPolicy,
    DerivativeContract,
    DerivativeRoute,
    DerivativeSurface,
    GradientLevel,
    SurfaceDerivative,
)
from .._fingerprint import canonical_fingerprint
from .._precision import PrecisionEvidenceEnvelope
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..linalg import RealCoordinateEvidence
from ..typing import checked, parse


TemporalEquationForm: TypeAlias = Literal[
    "explicit-ode",
    "additive-ode",
    "implicit-residual",
    "split-residual",
    "sde",
    "geometric-ode",
    "geometric-sde",
    "second-order",
    "partitioned",
]
TemporalMethodClass: TypeAlias = Literal[
    "erk",
    "ssp-rk",
    "dirk",
    "ark",
    "bdf",
    "linear-multistep",
    "theta",
    "generalized-alpha",
    "rosenbrock-w",
    "irk",
    "multirate-rk",
    "partitioned",
    "geometric",
    "stochastic-rk",
    "exponential",
    "probabilistic",
    "unknown",
]
NoiseRequirement: TypeAlias = Literal["none", "additive", "commutative", "general"]
TemporalDifferentiationForm: TypeAlias = Literal[
    "discretize-then-optimize",
    "optimize-then-discretize",
    "implicit-solution-map",
    "unknown",
]
TemporalDifferentiationOrientation: TypeAlias = Literal["forward", "reverse"]
TemporalCheckpointing: TypeAlias = Literal[
    "none",
    "online-binomial",
    "bounded-rematerialization",
    "full-replay",
    "chunked-replay",
    "backend-defined",
]
TemporalDecisionSemantics: TypeAlias = Literal[
    "fixed-grid", "frozen-adaptive-schedule", "backend-defined"
]
TemporalEventSemantics: TypeAlias = Literal[
    "none",
    "backend-branchwise-unqualified",
    "implicit-event-replay",
    "unsupported",
    "unknown",
]
TemporalStochasticSemantics: TypeAlias = Literal[
    "deterministic", "fixed-realization-pathwise", "distributional", "unknown"
]


class TemporalMethodCapabilities(StrictModule, NonTrainableState):
    """Immutable, inspectable numerical capabilities of one temporal method."""

    equation_forms: tuple[TemporalEquationForm, ...] = eqx.field(static=True)
    method_class: TemporalMethodClass = eqx.field(static=True)
    order: int | None = eqx.field(static=True)
    embedded_order: int | None = eqx.field(static=True)
    stage_order: int | None = eqx.field(static=True)
    dense_order: int | None = eqx.field(static=True)
    strong_orders: tuple[tuple[NoiseRequirement, float], ...] = eqx.field(static=True)
    adaptive: bool = eqx.field(static=True)
    history_depth: int = eqx.field(static=True)
    stage_abscissae: tuple[float, ...] = eqx.field(static=True)
    causal_stage_extent: float = eqx.field(static=True)
    a_stable: bool = eqx.field(static=True)
    l_stable: bool = eqx.field(static=True)
    stiffly_accurate: bool = eqx.field(static=True)
    symplectic: bool = eqx.field(static=True)
    reversible: bool = eqx.field(static=True)
    ssp_coefficient: float | None = eqx.field(static=True)
    noise_requirement: NoiseRequirement = eqx.field(static=True)
    levy_area: str | None = eqx.field(static=True)
    verified: bool = eqx.field(static=True)
    method_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        equation_forms: tuple[TemporalEquationForm, ...],
        method_class: TemporalMethodClass,
        order: int | None,
        embedded_order: int | None = None,
        stage_order: int | None = None,
        dense_order: int | None = None,
        strong_orders: tuple[tuple[NoiseRequirement, float], ...] = (),
        adaptive: bool,
        history_depth: int = 1,
        stage_abscissae: tuple[float, ...] = (),
        causal_stage_extent: float = 1.0,
        a_stable: bool = False,
        l_stable: bool = False,
        stiffly_accurate: bool = False,
        symplectic: bool = False,
        reversible: bool = False,
        ssp_coefficient: float | None = None,
        noise_requirement: NoiseRequirement = "none",
        levy_area: str | None = None,
        verified: bool = True,
        method_id: str,
    ) -> None:
        forms = tuple(equation_forms)
        if not forms or len(set(forms)) != len(forms):
            raise ValueError("Temporal equation forms must be non-empty and unique.")
        for value, owner in (
            (order, "order"),
            (embedded_order, "embedded_order"),
            (stage_order, "stage_order"),
            (dense_order, "dense_order"),
        ):
            if value is not None and int(value) <= 0:
                raise ValueError(f"Temporal {owner} must be positive or None.")
        depth = int(history_depth)
        if depth < 1:
            raise ValueError("Temporal history_depth must be positive.")
        abscissae = tuple(float(value) for value in stage_abscissae)
        if any(not isfinite(value) for value in abscissae):
            raise ValueError("Temporal stage abscissae must be finite.")
        extent = float(causal_stage_extent)
        if not isfinite(extent) or extent <= 0.0:
            raise ValueError("causal_stage_extent must be finite and positive.")
        converted = tuple((kind, float(value)) for kind, value in strong_orders)
        strong = tuple(
            (parse(kind, NoiseRequirement, "strong_orders"), value)
            for kind, value in converted
        )
        if any(not isfinite(value) or value <= 0.0 for _, value in strong):
            raise ValueError("Strong-order records must be finite and positive.")
        ssp = None if ssp_coefficient is None else float(ssp_coefficient)
        if ssp is not None and (not isfinite(ssp) or ssp <= 0.0):
            raise ValueError("ssp_coefficient must be finite and positive or None.")
        identifier = str(method_id)
        if not identifier:
            raise ValueError("method_id must be non-empty.")
        self.equation_forms = forms
        self.method_class = method_class
        self.order = None if order is None else int(order)
        self.embedded_order = None if embedded_order is None else int(embedded_order)
        self.stage_order = None if stage_order is None else int(stage_order)
        self.dense_order = None if dense_order is None else int(dense_order)
        self.strong_orders = strong
        self.adaptive = bool(adaptive)
        self.history_depth = depth
        self.stage_abscissae = abscissae
        self.causal_stage_extent = extent
        self.a_stable = bool(a_stable)
        self.l_stable = bool(l_stable)
        self.stiffly_accurate = bool(stiffly_accurate)
        self.symplectic = bool(symplectic)
        self.reversible = bool(reversible)
        self.ssp_coefficient = ssp
        self.noise_requirement = noise_requirement
        self.levy_area = None if levy_area is None else str(levy_area)
        self.verified = bool(verified)
        self.method_id = identifier

    def strong_order(self, structure: NoiseRequirement, /) -> float | None:
        for kind, value in self.strong_orders:
            if kind == structure:
                return value
        return None


_TEMPORAL_SURFACES = (
    DerivativeSurface.PRIMAL_STATE,
    DerivativeSurface.PHYSICAL_PARAMETER,
)


def _temporal_route(
    form: TemporalDifferentiationForm, /
) -> tuple[DerivativeRoute, tuple[str, ...]]:
    match form:
        case "discretize-then-optimize":
            return DerivativeRoute.UNROLLED, ()
        case "optimize-then-discretize":
            return DerivativeRoute.EXTERNAL_ADJOINT, ("continuous-adjoint-approximation",)
        case "implicit-solution-map":
            return DerivativeRoute.IMPLICIT, ("steady-state-reached",)
        case "unknown":
            return DerivativeRoute.STOPPED, ()
        case _:
            raise ValueError("Unknown temporal differentiation form.")


def _decision_policy(
    semantics: TemporalDecisionSemantics, /
) -> BranchDifferentiationPolicy:
    match semantics:
        case "fixed-grid":
            return BranchDifferentiationPolicy.SMOOTH
        case "frozen-adaptive-schedule":
            return BranchDifferentiationPolicy.FROZEN_DECISION
        case "backend-defined":
            return BranchDifferentiationPolicy.UNSUPPORTED
        case _:
            raise ValueError("Unknown temporal decision derivative semantics.")


def _event_policy(semantics: TemporalEventSemantics, /) -> BranchDifferentiationPolicy:
    match semantics:
        case "none":
            return BranchDifferentiationPolicy.SMOOTH
        case "backend-branchwise-unqualified":
            return BranchDifferentiationPolicy.BRANCHWISE
        case "implicit-event-replay":
            return BranchDifferentiationPolicy.EVENT_AWARE
        case "unsupported" | "unknown":
            return BranchDifferentiationPolicy.UNSUPPORTED
        case _:
            raise ValueError("Unknown temporal event derivative semantics.")


def _stochastic_conditions(
    semantics: TemporalStochasticSemantics, /
) -> tuple[str, ...] | None:
    match semantics:
        case "deterministic":
            return ()
        case "fixed-realization-pathwise":
            return ("fixed-realization",)
        case "distributional":
            return ("distributional-derivative",)
        case "unknown":
            return None
        case _:
            raise ValueError("Unknown temporal stochastic derivative semantics.")


def _temporal_derivative_contract(
    form: TemporalDifferentiationForm,
    orientations: tuple[TemporalDifferentiationOrientation, ...],
    decision_semantics: TemporalDecisionSemantics,
    event_semantics: TemporalEventSemantics,
    stochastic_semantics: TemporalStochasticSemantics,
    verified: bool,
    /,
) -> DerivativeContract:
    route, route_conditions = _temporal_route(form)
    policies = (
        _decision_policy(decision_semantics),
        _event_policy(event_semantics),
    )
    stochastic = _stochastic_conditions(stochastic_semantics)
    if (
        route is DerivativeRoute.STOPPED
        or not orientations
        or stochastic is None
        or BranchDifferentiationPolicy.UNSUPPORTED in policies
    ):
        return DerivativeContract(route=DerivativeRoute.STOPPED)
    # The vector field's own regularity is not known to the solve, so the
    # combined contract leaves regularity undeclared.
    level = GradientLevel.SMOOTH if verified else GradientLevel.CONDITIONAL
    base = DerivativeContract(
        (SurfaceDerivative(surface, level) for surface in _TEMPORAL_SURFACES),
        route=route,
        conditions=(
            *route_conditions,
            *stochastic,
            *(() if verified else ("derivative-classification-unverified",)),
        ),
    )
    return base.meet(
        *(
            branch_policy_contract(policy, surfaces=_TEMPORAL_SURFACES)
            for policy in policies
            if policy is not BranchDifferentiationPolicy.SMOOTH
        ),
        composition_route=route,
    )


class TemporalDifferentiationEvidence(StrictModule, NonTrainableState):
    """Static semantics of the derivative exposed by one temporal solve.

    `derivative_contract` is the canonical contract of those semantics on the
    initial state (`PRIMAL_STATE`) and the problem arguments
    (`PHYSICAL_PARAMETER`). The form fixes the route: discretize-then-optimize
    is unrolled, an implicit solution map is implicit at a reached steady state,
    and optimize-then-discretize is a continuous adjoint
    (`EXTERNAL_ADJOINT`) approximating the continuous derivative. Frozen
    adaptive schedules, branchwise events, and implicit event replay combine
    the corresponding `BranchDifferentiationPolicy` contracts; fixed-realization
    stochastic solves carry the `"fixed-realization"` condition; an unverified
    classification is conditional. Unknown forms or semantics, empty
    orientations, and unsupported events give a stopped contract.
    """

    form: TemporalDifferentiationForm = eqx.field(static=True)
    orientations: tuple[TemporalDifferentiationOrientation, ...] = eqx.field(static=True)
    checkpointing: TemporalCheckpointing = eqx.field(static=True)
    checkpoint_count: int | None = eqx.field(static=True)
    decision_semantics: TemporalDecisionSemantics = eqx.field(static=True)
    event_semantics: TemporalEventSemantics = eqx.field(static=True)
    stochastic_semantics: TemporalStochasticSemantics = eqx.field(static=True)
    implementation_id: str = eqx.field(static=True)
    verified: bool = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    derivative_contract: DerivativeContract

    def __init__(
        self,
        *,
        form: TemporalDifferentiationForm,
        orientations: tuple[TemporalDifferentiationOrientation, ...],
        checkpointing: TemporalCheckpointing,
        checkpoint_count: int | None,
        decision_semantics: TemporalDecisionSemantics,
        event_semantics: TemporalEventSemantics,
        stochastic_semantics: TemporalStochasticSemantics,
        implementation_id: str,
        verified: bool = True,
    ) -> None:
        form = parse(form, TemporalDifferentiationForm, "form")
        directions = tuple(
            parse(value, TemporalDifferentiationOrientation, "orientations")
            for value in orientations
        )
        if len(set(directions)) != len(directions):
            raise ValueError(
                "Temporal differentiation orientations must be unique forward/reverse values."
            )
        checkpointing = parse(checkpointing, TemporalCheckpointing, "checkpointing")
        count = None if checkpoint_count is None else int(checkpoint_count)
        if count is not None and count < 1:
            raise ValueError("Temporal checkpoint_count must be positive or None.")
        decision_semantics = parse(
            decision_semantics, TemporalDecisionSemantics, "decision_semantics"
        )
        event_semantics = parse(
            event_semantics, TemporalEventSemantics, "event_semantics"
        )
        stochastic_semantics = parse(
            stochastic_semantics, TemporalStochasticSemantics, "stochastic_semantics"
        )
        identifier = str(implementation_id)
        if not identifier:
            raise ValueError(
                "Temporal differentiation implementation_id must be non-empty."
            )
        if checkpointing == "online-binomial" and "reverse" not in directions:
            raise ValueError(
                "Online binomial checkpointing requires reverse differentiation."
            )
        if form == "optimize-then-discretize" and "forward" in directions:
            raise ValueError("Continuous backsolve differentiation is reverse-only.")
        self.form = form
        self.orientations = directions
        self.checkpointing = checkpointing
        self.checkpoint_count = count
        self.decision_semantics = decision_semantics
        self.event_semantics = event_semantics
        self.stochastic_semantics = stochastic_semantics
        self.implementation_id = identifier
        self.verified = bool(verified)
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "temporal-differentiation-evidence",
                "form": form,
                "orientations": list(directions),
                "checkpointing": checkpointing,
                "checkpoint_count": count,
                "decision_semantics": decision_semantics,
                "event_semantics": event_semantics,
                "stochastic_semantics": stochastic_semantics,
                "implementation_id": identifier,
                "verified": bool(verified),
            }
        )
        self.derivative_contract = _temporal_derivative_contract(
            form,
            directions,
            decision_semantics,
            event_semantics,
            stochastic_semantics,
            bool(verified),
        )


class TemporalSolveEvidence(StrictModule, NonTrainableState):
    """Static method/backend configuration retained by a temporal solution."""

    capabilities: TemporalMethodCapabilities
    differentiation: TemporalDifferentiationEvidence
    equation_form: TemporalEquationForm = eqx.field(static=True)
    backend_id: str = eqx.field(static=True)
    configuration_id: str = eqx.field(static=True)
    controller_id: str = eqx.field(static=True)
    event_id: str | None = eqx.field(static=True)
    adaptive: bool = eqx.field(static=True)
    dense: bool = eqx.field(static=True)
    maximum_steps: int | None = eqx.field(static=True)
    precision_evidence: PrecisionEvidenceEnvelope | None = eqx.field(static=True)
    state_coordinates: RealCoordinateEvidence | None

    @checked
    def __init__(
        self,
        capabilities: TemporalMethodCapabilities,
        differentiation: TemporalDifferentiationEvidence,
        /,
        *,
        equation_form: TemporalEquationForm,
        backend_id: str,
        configuration_id: str,
        controller_id: str,
        event_id: str | None,
        adaptive: bool,
        dense: bool,
        maximum_steps: int | None,
        precision_evidence: PrecisionEvidenceEnvelope | None = None,
        state_coordinates: RealCoordinateEvidence | None = None,
    ) -> None:
        values = tuple(
            str(value)
            for value in (
                backend_id,
                configuration_id,
                controller_id,
            )
        )
        if any(not value for value in values):
            raise ValueError("Temporal evidence IDs must be non-empty.")
        limit = None if maximum_steps is None else int(maximum_steps)
        if limit is not None and limit < 1:
            raise ValueError("maximum_steps must be positive or None.")
        if precision_evidence is not None and not isinstance(
            precision_evidence,
            PrecisionEvidenceEnvelope,
        ):
            raise TypeError(
                "precision_evidence must be PrecisionEvidenceEnvelope or None."
            )
        if state_coordinates is not None and not isinstance(
            state_coordinates,
            RealCoordinateEvidence,
        ):
            raise TypeError("state_coordinates must be RealCoordinateEvidence or None.")
        self.capabilities = capabilities
        self.differentiation = differentiation
        self.equation_form = equation_form
        self.backend_id, self.configuration_id, self.controller_id = values
        self.event_id = None if event_id is None else str(event_id)
        self.adaptive = bool(adaptive)
        self.dense = bool(dense)
        self.maximum_steps = limit
        self.precision_evidence = precision_evidence
        self.state_coordinates = state_coordinates


def qualified_type_name(value: Any, /) -> str:
    """Return one stable class-level identifier without inspecting runtime state."""
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def configuration_id(value: Any, /, *, prefix: str) -> str:
    """Fingerprint one static numerical configuration.

    Built-in Phydrax/Equinox modules (and optional Diffrax interop modules) have
    deterministic representations. Callers using custom objects with process-local
    representations must provide an explicit outer configuration ID instead of
    treating this digest as portable provenance.
    """
    return f"{prefix}:{canonical_fingerprint({'type': qualified_type_name(value), 'representation': repr(value)})}"


def temporal_method_capabilities(solver: Any, /) -> TemporalMethodCapabilities:
    """Return verified capabilities for any native temporal solver or ``DiffraxMethod``."""
    from ._temporal_solvers import AbstractTemporalSolver

    if isinstance(solver, AbstractTemporalSolver):
        return solver.capabilities
    raise TypeError(
        "temporal_method_capabilities requires an AbstractTemporalSolver "
        f"(including DiffraxMethod); got {type(solver).__name__}."
    )


def temporal_differentiation_evidence(
    adjoint: Any,
    /,
    *,
    adaptive: bool,
    has_event: bool,
    event_aware: bool = False,
    stochastic: bool = False,
    maximum_steps: int | None = None,
) -> TemporalDifferentiationEvidence:
    """Return static differentiation evidence for any native temporal adjoint."""
    from ._temporal_adjoint import AbstractTemporalAdjoint

    if isinstance(adjoint, AbstractTemporalAdjoint):
        return adjoint.differentiation_evidence(
            adaptive=adaptive,
            has_event=has_event,
            event_aware=event_aware,
            stochastic=stochastic,
            maximum_steps=maximum_steps,
        )
    raise TypeError(
        "temporal_differentiation_evidence requires an AbstractTemporalAdjoint; "
        f"got {type(adjoint).__name__}."
    )


def native_differentiation_evidence(
    implementation_id: str,
    /,
    *,
    adaptive: bool,
    checkpointing: TemporalCheckpointing = "none",
    checkpoint_count: int | None = None,
) -> TemporalDifferentiationEvidence:
    """Describe a native JAX derivative of one declared temporal computation."""
    return TemporalDifferentiationEvidence(
        form="discretize-then-optimize",
        orientations=("forward", "reverse"),
        checkpointing=checkpointing,
        checkpoint_count=checkpoint_count,
        decision_semantics=("frozen-adaptive-schedule" if adaptive else "fixed-grid"),
        event_semantics="none",
        stochastic_semantics="deterministic",
        implementation_id=implementation_id,
    )


__all__ = [
    "NoiseRequirement",
    "TemporalCheckpointing",
    "TemporalDecisionSemantics",
    "TemporalDifferentiationEvidence",
    "TemporalDifferentiationForm",
    "TemporalDifferentiationOrientation",
    "TemporalEquationForm",
    "TemporalEventSemantics",
    "TemporalMethodCapabilities",
    "TemporalMethodClass",
    "TemporalSolveEvidence",
    "TemporalStochasticSemantics",
    "configuration_id",
    "native_differentiation_evidence",
    "qualified_type_name",
    "temporal_differentiation_evidence",
    "temporal_method_capabilities",
]
