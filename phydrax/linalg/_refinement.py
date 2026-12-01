#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._model import register_artifact_value
from .._precision import PrecisionEvidenceEnvelope
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import checked, parse
from ._equilibration import EquilibrationPolicy
from ._policies import (
    _precision_dtype,
    AbstractLinearMethod,
    DenseLU,
    FailurePolicy,
    FGMRES,
    GMRES,
    LinearSolvePolicy,
    PrecisionDType,
)


RefinementCriterion: TypeAlias = Literal["residual", "energy"]
RefinementViolationAction: TypeAlias = Literal["reject", "fallback"]
ResidualScalingMode: TypeAlias = Literal["power-of-two", "none"]
ResidualAccumulationMode: TypeAlias = Literal["coordinate", "compensated", "float64"]
ZeroResidualGuard: TypeAlias = Literal["fail", "identity"]

_MAX_REFINEMENT_DEPTH = 8
_DEFAULT_REFINEMENT_MAX_STEPS = 16


def _validate_bool_option(value: object, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool.")
    return value


def _validate_finite_float(value: object, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _validate_nonnegative_float(value: object, name: str, /) -> float:
    result = _validate_finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def _validate_unit_open_float(value: object, name: str, /) -> float:
    result = _validate_finite_float(value, name)
    if not 0.0 < result < 1.0:
        raise ValueError(f"{name} must lie in (0, 1).")
    return result


@final
class RefinementAcceptancePolicy(StrictModule, NonTrainableState):
    """Acceptance, damping, stagnation, and escalation policy for refinement.

    ``criterion="residual"`` accepts a candidate iterate ``y'`` when its true
    parent-precision residual satisfies
    ``||b - A y'|| <= (1 + ulp_slack * eps_p) * ||r||`` (or converges).
    ``criterion="energy"`` requires certified positive-definiteness and monitors
    the committed-displacement energy change
    ``0.5 * Re<h, A h> - Re<r, h>`` on ``h = y' - y`` with matrix-free ulp slack.

    When ``damping=True`` and escalation/fallback is active,
    ``progress_threshold`` must be strictly less than one so damping cannot
    mask stagnation indefinitely.
    """

    criterion: RefinementCriterion = eqx.field(static=True)
    on_violation: RefinementViolationAction = eqx.field(static=True)
    residual_scaling: ResidualScalingMode = eqx.field(static=True)
    residual_accumulation: ResidualAccumulationMode = eqx.field(static=True)
    zero_guard: ZeroResidualGuard = eqx.field(static=True)
    ulp_slack: float = eqx.field(static=True)
    progress_threshold: float | None = eqx.field(static=True)
    damping: bool = eqx.field(static=True)
    max_damping: float = eqx.field(static=True)
    stagnation_steps: int = eqx.field(static=True)
    stagnation_threshold: float = eqx.field(static=True)
    dynamic_child_tolerance: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        criterion: RefinementCriterion = "residual",
        on_violation: RefinementViolationAction = "reject",
        residual_scaling: ResidualScalingMode = "power-of-two",
        residual_accumulation: ResidualAccumulationMode = "coordinate",
        zero_guard: ZeroResidualGuard = "fail",
        ulp_slack: float = 4.0,
        progress_threshold: float | None = None,
        damping: bool = False,
        max_damping: float = 2.0,
        stagnation_steps: int = 3,
        stagnation_threshold: float = 0.999,
        dynamic_child_tolerance: bool = True,
    ) -> None:
        criterion_ = parse(criterion, RefinementCriterion, "criterion")
        on_violation_ = parse(on_violation, RefinementViolationAction, "on_violation")
        residual_scaling_ = parse(
            residual_scaling,
            ResidualScalingMode,
            "residual_scaling",
        )
        residual_accumulation_ = parse(
            residual_accumulation,
            ResidualAccumulationMode,
            "residual_accumulation",
        )
        zero_guard_ = parse(zero_guard, ZeroResidualGuard, "zero_guard")
        damping_ = _validate_bool_option(damping, "damping")
        dynamic_tol_ = _validate_bool_option(
            dynamic_child_tolerance, "dynamic_child_tolerance"
        )
        if isinstance(stagnation_steps, bool) or not isinstance(stagnation_steps, int):
            raise TypeError("stagnation_steps must be a positive integer.")
        if stagnation_steps < 1:
            raise ValueError("stagnation_steps must be positive.")
        slack = _validate_nonnegative_float(ulp_slack, "ulp_slack")
        max_damping_ = _validate_finite_float(max_damping, "max_damping")
        if max_damping_ < 1.0:
            raise ValueError("max_damping must be finite and at least one.")
        stagnation_threshold_ = _validate_unit_open_float(
            stagnation_threshold, "stagnation_threshold"
        )
        progress = (
            None
            if progress_threshold is None
            else _validate_unit_open_float(progress_threshold, "progress_threshold")
        )
        if damping_ and on_violation_ == "fallback" and progress is None:
            raise ValueError(
                "Damped refinement with on_violation='fallback' requires "
                "progress_threshold in (0, 1)."
            )
        self.criterion = criterion_
        self.on_violation = on_violation_
        self.residual_scaling = residual_scaling_
        self.residual_accumulation = residual_accumulation_
        self.zero_guard = zero_guard_
        self.ulp_slack = slack
        self.progress_threshold = progress
        self.damping = damping_
        self.max_damping = max_damping_
        self.stagnation_steps = stagnation_steps
        self.stagnation_threshold = stagnation_threshold_
        self.dynamic_child_tolerance = dynamic_tol_


@final
class RefinementDiagnostics(StrictModule):
    """Per-RHS convergence, escalation, equilibration, and precision evidence."""

    initial_residual_norm: Array
    backward_error: Array
    accepted_steps: Array
    rejected_steps: Array
    active_tier: Array
    escalations: Array
    identity_substitutions: Array
    last_contraction_ratio: Array
    worst_contraction_ratio: Array
    child_status: Array
    child_iterations: Array
    child_matvec_count: Array
    equilibration_row_spread: Array
    equilibration_column_spread: Array
    condition_before: Array
    condition_after: Array
    precision_evidence: PrecisionEvidenceEnvelope | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        initial_residual_norm: ArrayLike,
        backward_error: ArrayLike,
        accepted_steps: ArrayLike,
        rejected_steps: ArrayLike,
        active_tier: ArrayLike,
        escalations: ArrayLike,
        identity_substitutions: ArrayLike,
        last_contraction_ratio: ArrayLike,
        worst_contraction_ratio: ArrayLike,
        child_status: ArrayLike,
        child_iterations: ArrayLike,
        child_matvec_count: ArrayLike,
        equilibration_row_spread: ArrayLike,
        equilibration_column_spread: ArrayLike,
        condition_before: ArrayLike,
        condition_after: ArrayLike,
        precision_evidence: PrecisionEvidenceEnvelope | None = None,
    ) -> None:
        self.initial_residual_norm = jnp.asarray(initial_residual_norm)
        self.backward_error = jnp.asarray(backward_error)
        self.accepted_steps = jnp.asarray(accepted_steps, dtype=jnp.int32)
        self.rejected_steps = jnp.asarray(rejected_steps, dtype=jnp.int32)
        self.active_tier = jnp.asarray(active_tier, dtype=jnp.int32)
        self.escalations = jnp.asarray(escalations, dtype=jnp.int32)
        self.identity_substitutions = jnp.asarray(
            identity_substitutions,
            dtype=jnp.int32,
        )
        self.last_contraction_ratio = jnp.asarray(last_contraction_ratio)
        self.worst_contraction_ratio = jnp.asarray(worst_contraction_ratio)
        self.child_status = jnp.asarray(child_status, dtype=jnp.int32)
        self.child_iterations = jnp.asarray(child_iterations, dtype=jnp.int32)
        self.child_matvec_count = jnp.asarray(child_matvec_count, dtype=jnp.int32)
        self.equilibration_row_spread = jnp.asarray(equilibration_row_spread)
        self.equilibration_column_spread = jnp.asarray(equilibration_column_spread)
        self.condition_before = jnp.asarray(condition_before)
        self.condition_after = jnp.asarray(condition_after)
        self.precision_evidence = precision_evidence


def _refinement_nesting_depth(policy: LinearSolvePolicy | None, /) -> int:
    if policy is None or not isinstance(policy.method, IterativeRefinement):
        return 0
    return 1 + max(
        _refinement_nesting_depth(policy.method.child),
        _refinement_nesting_depth(policy.method.fallback),
    )


@final
class IterativeRefinement(AbstractLinearMethod):
    """Composable multi-precision defect-correction / iterative refinement method.

    Solves ``A y = b`` in coordinate precision by iteratively solving scaled
    correction systems ``A_q d_k = r_k`` with ``child`` (optionally lowered to
    ``child_dtype``), certifying each committed candidate ``y' = y + alpha d_k``
    against ``acceptance``, and optionally escalating to shared-factor GMRES-IR
    (``gmres_fallback``) or a lazy fallback ``LinearSolvePolicy`` (``fallback``).

    This class intentionally stays role-neutral so trainable preconditioners
    nested inside ``child`` or ``fallback`` remain visible to parameter
    partitioning.
    """

    child: LinearSolvePolicy
    child_dtype: PrecisionDType | None = eqx.field(static=True)
    equilibration: EquilibrationPolicy | None
    acceptance: RefinementAcceptancePolicy
    gmres_fallback: GMRES | FGMRES | None
    fallback: LinearSolvePolicy | None
    reuse_direct_factors_only: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        child: LinearSolvePolicy | None = None,
        /,
        *,
        child_dtype: DTypeLike | None = None,
        equilibration: EquilibrationPolicy | None = None,
        acceptance: RefinementAcceptancePolicy | None = None,
        gmres_fallback: GMRES | FGMRES | None = None,
        fallback: LinearSolvePolicy | None = None,
        reuse_direct_factors_only: bool = True,
    ) -> None:
        child_ = (
            LinearSolvePolicy(DenseLU(), failure=FailurePolicy("status"))
            if child is None
            else child
        )
        acceptance_ = RefinementAcceptancePolicy() if acceptance is None else acceptance
        child_dtype_ = _precision_dtype(child_dtype, "child_dtype")
        if not isinstance(reuse_direct_factors_only, bool):
            raise TypeError("reuse_direct_factors_only must be a bool.")
        has_escalation = gmres_fallback is not None or fallback is not None
        if (
            acceptance_.damping
            and has_escalation
            and acceptance_.progress_threshold is None
        ):
            raise ValueError(
                "Damped refinement with escalation or fallback requires "
                "progress_threshold in (0, 1)."
            )
        depth = 1 + max(
            _refinement_nesting_depth(child_),
            _refinement_nesting_depth(fallback),
        )
        if depth > _MAX_REFINEMENT_DEPTH:
            raise ValueError(
                f"IterativeRefinement nesting depth exceeds the supported limit ({_MAX_REFINEMENT_DEPTH})."
            )
        self.child = child_
        self.child_dtype = child_dtype_
        self.equilibration = equilibration
        self.acceptance = acceptance_
        self.gmres_fallback = gmres_fallback
        self.fallback = fallback
        self.reuse_direct_factors_only = reuse_direct_factors_only

    @property
    def name(self) -> str:
        return "iterative-refinement"


for _artifact_type in (RefinementAcceptancePolicy, IterativeRefinement):
    register_artifact_value(
        f"phydrax.linalg.policy:{_artifact_type.__name__}",
        _artifact_type,
    )

del _artifact_type


__all__ = [
    "IterativeRefinement",
    "RefinementAcceptancePolicy",
    "RefinementCriterion",
    "RefinementDiagnostics",
    "RefinementViolationAction",
    "ResidualAccumulationMode",
    "ResidualScalingMode",
    "ZeroResidualGuard",
]
