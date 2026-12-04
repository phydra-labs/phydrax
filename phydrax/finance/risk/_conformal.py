#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Distribution-free conformal risk envelopes and online adaptive conformal inference."""

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.axes as cx

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import finite_real_scalar, positive_integer
from ...typing import checked, parse
from ...uq._conformal import FunctionalConformal, NormalizedConformal, SplitConformal
from ...uq._predictive import PredictionInterval
from ..core import FinanceEvidenceBinding, PhysicalLaw


type ConformalMode = Literal["split", "normalized", "functional", "adaptive_aci"]
type FunctionalScoreKind = Literal["max", "l2"]
type StaticConformalCalibrator = (
    SplitConformal | NormalizedConformal | FunctionalConformal
)


def _open_unit_interval(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if not 0.0 < resolved < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one.")
    return resolved


def _positive_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _default_conformal_evidence(
    law_id: str,
    plan_id: str,
    route: str,
    /,
) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "conformal-data-evidence", "law_id": law_id}),),
        (
            canonical_fingerprint(
                {"kind": "conformal-model-evidence", "plan_id": plan_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "conformal-numerical-evidence", "route": route}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "conformal-use-evidence", "distribution_free": True}
            ),
        ),
    )


@final
class FinancialConformalPlan(StrictModule):
    """Immutable P-law plan for static or online adaptive conformal risk bands."""

    mode: ConformalMode = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    step_size: float = eqx.field(static=True)
    window_size: int = eqx.field(static=True)
    min_scale: float = eqx.field(static=True)
    functional_score: FunctionalScoreKind = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        law: PhysicalLaw,
        /,
        *,
        mode: ConformalMode = "split",
        alpha: float = 0.1,
        step_size: float = 0.05,
        window_size: int = 50,
        min_scale: float = 1.0e-8,
        functional_score: FunctionalScoreKind = "max",
    ) -> None:
        resolved_mode = parse(mode, ConformalMode, "mode")
        resolved_alpha = _open_unit_interval(alpha, "alpha")
        resolved_step = _positive_real(step_size, "step_size")
        resolved_window = positive_integer(window_size, "window_size")
        resolved_min_scale = _positive_real(min_scale, "min_scale")
        resolved_score = parse(functional_score, FunctionalScoreKind, "functional_score")
        self.mode = resolved_mode
        self.alpha = resolved_alpha
        self.law = law
        self.step_size = resolved_step
        self.window_size = resolved_window
        self.min_scale = resolved_min_scale
        self.functional_score = resolved_score
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-conformal-plan",
                "law_id": law.law_id,
                "factor_layout_id": law.factor_layout_id,
                "filtration_id": law.filtration_id,
                "mode": resolved_mode,
                "alpha": resolved_alpha,
                "step_size": resolved_step,
                "window_size": resolved_window,
                "min_scale": resolved_min_scale,
                "functional_score": resolved_score,
            }
        )


@final
class AdaptiveConformalState(StrictModule):
    """Fixed-shape circular-window state for pure-JAX Gibbs--Candes ACI."""

    alpha_t: Array
    window_scores: Array
    window_valid: Array
    write_index: Array
    step: Array
    cumulative_miscoverage: Array
    last_radius: Array
    valid: Array

    @property
    def window_capacity(self) -> int:
        return self.window_scores.shape[0]

    @property
    def empirical_miscoverage(self) -> Array:
        denom = jnp.maximum(self.step.astype(jnp.float64), 1.0)
        return jnp.where(
            self.step > 0,
            self.cumulative_miscoverage / denom,
            jnp.asarray(0.0, dtype=jnp.float64),
        )


@final
class AdaptiveConformalStep(StrictModule):
    """Single-step prediction envelope, score, coverage indicator, and next state."""

    state: AdaptiveConformalState
    alpha_used: Array
    radius: Array
    score: Array
    lower: Array
    upper: Array
    miscovered: Array
    empty_set: Array
    valid: Array


@final
class FinancialConformalResult(StrictModule):
    """Conformal calibration or online ACI trajectory with explicit P-law evidence."""

    plan: FinancialConformalPlan
    calibrator: StaticConformalCalibrator | None
    radius: Array
    interval: PredictionInterval | None
    lower: Array | None
    upper: Array | None
    alpha_trajectory: Array | None
    radius_trajectory: Array | None
    scores: Array | None
    miscoverage_indicators: Array | None
    empty_set_indicators: Array | None
    empirical_coverage: Array | None
    adaptive_state: AdaptiveConformalState | None
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)

    @property
    def nominal_coverage(self) -> float:
        return 1.0 - self.plan.alpha


@checked
def initial_adaptive_conformal_state(
    plan: FinancialConformalPlan,
    /,
    *,
    calibration_scores: ArrayLike | None = None,
    initial_alpha: float | None = None,
) -> AdaptiveConformalState:
    """Create the fixed-capacity rolling-window state for online ACI."""
    if plan.mode != "adaptive_aci":
        raise ValueError(
            "initial_adaptive_conformal_state requires plan.mode='adaptive_aci'."
        )
    alpha0 = (
        plan.alpha
        if initial_alpha is None
        else _open_unit_interval(initial_alpha, "initial_alpha")
    )
    capacity = plan.window_size
    buffer = jnp.zeros((capacity,), dtype=jnp.float64)
    buffer_valid = jnp.zeros((capacity,), dtype=jnp.bool_)
    write_index = jnp.asarray(0, dtype=jnp.int32)
    valid = jnp.asarray(True, dtype=jnp.bool_)

    if calibration_scores is not None:
        raw = jnp.asarray(calibration_scores)
        if jnp.issubdtype(raw.dtype, jnp.complexfloating):
            raise TypeError("calibration_scores must be real-valued.")
        scores = raw.astype(jnp.float64)
        if scores.ndim != 1 or scores.shape[0] == 0:
            raise ValueError(
                "calibration_scores must be a non-empty one-dimensional array."
            )
        retained = scores[-capacity:]
        count = retained.shape[0]
        scores_ok = jnp.all(jnp.isfinite(retained)) & jnp.all(retained >= 0.0)
        safe_retained = jnp.where(scores_ok, retained, 0.0)
        buffer = buffer.at[:count].set(safe_retained)
        buffer_valid = buffer_valid.at[:count].set(scores_ok)
        write_index = jnp.asarray(count % capacity, dtype=jnp.int32)
        valid = scores_ok

    return AdaptiveConformalState(
        alpha_t=jnp.asarray(alpha0, dtype=jnp.float64),
        window_scores=buffer,
        window_valid=buffer_valid,
        write_index=write_index,
        step=jnp.asarray(0, dtype=jnp.int32),
        cumulative_miscoverage=jnp.asarray(0.0, dtype=jnp.float64),
        last_radius=jnp.asarray(jnp.inf, dtype=jnp.float64),
        valid=valid,
    )


def _calibrate_split(
    plan: FinancialConformalPlan,
    calibration_center: cx.AxisArray | ArrayLike,
    calibration_target: cx.AxisArray | ArrayLike,
    /,
    *,
    calibration_scale: cx.AxisArray | ArrayLike | None,
    evaluation_center: cx.AxisArray | ArrayLike | None,
    evaluation_scale: cx.AxisArray | ArrayLike | None,
    case_dim: int | str,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
) -> tuple[SplitConformal, PredictionInterval | None]:
    if calibration_scale is not None or evaluation_scale is not None:
        raise ValueError("mode='split' does not accept scale inputs.")
    if weights is not None:
        raise ValueError("mode='split' does not accept weights.")
    calibrator = SplitConformal.calibrate(
        calibration_center,
        calibration_target,
        alpha=plan.alpha,
        case_dim=case_dim,
        mask=mask,
    )
    interval = (
        None if evaluation_center is None else calibrator.interval(evaluation_center)
    )
    return calibrator, interval


def _calibrate_normalized(
    plan: FinancialConformalPlan,
    calibration_center: cx.AxisArray | ArrayLike,
    calibration_target: cx.AxisArray | ArrayLike,
    /,
    *,
    calibration_scale: cx.AxisArray | ArrayLike | None,
    evaluation_center: cx.AxisArray | ArrayLike | None,
    evaluation_scale: cx.AxisArray | ArrayLike | None,
    case_dim: int | str,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
) -> tuple[NormalizedConformal, PredictionInterval | None]:
    if calibration_scale is None:
        raise ValueError("mode='normalized' requires calibration_scale.")
    if weights is not None:
        raise ValueError("mode='normalized' does not accept weights.")
    calibrator = NormalizedConformal.calibrate(
        calibration_center,
        calibration_scale,
        calibration_target,
        alpha=plan.alpha,
        case_dim=case_dim,
        min_scale=plan.min_scale,
        mask=mask,
    )
    if evaluation_center is None:
        return calibrator, None
    if evaluation_scale is None:
        raise ValueError(
            "mode='normalized' requires evaluation_scale with evaluation_center."
        )
    return calibrator, calibrator.interval(evaluation_center, evaluation_scale)


def _calibrate_static_mode(
    plan: FinancialConformalPlan,
    calibration_center: cx.AxisArray | ArrayLike,
    calibration_target: cx.AxisArray | ArrayLike,
    /,
    *,
    calibration_scale: cx.AxisArray | ArrayLike | None,
    evaluation_center: cx.AxisArray | ArrayLike | None,
    evaluation_scale: cx.AxisArray | ArrayLike | None,
    case_dim: int | str,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
) -> tuple[StaticConformalCalibrator, PredictionInterval | None]:
    match plan.mode:
        case "split":
            return _calibrate_split(
                plan,
                calibration_center,
                calibration_target,
                calibration_scale=calibration_scale,
                evaluation_center=evaluation_center,
                evaluation_scale=evaluation_scale,
                case_dim=case_dim,
                mask=mask,
                weights=weights,
            )
        case "normalized":
            return _calibrate_normalized(
                plan,
                calibration_center,
                calibration_target,
                calibration_scale=calibration_scale,
                evaluation_center=evaluation_center,
                evaluation_scale=evaluation_scale,
                case_dim=case_dim,
                mask=mask,
                weights=weights,
            )
        case "functional":
            calibrator = FunctionalConformal.calibrate(
                calibration_center,
                calibration_target,
                alpha=plan.alpha,
                case_dim=case_dim,
                scale=calibration_scale,
                min_scale=plan.min_scale,
                mask=mask,
                weights=weights,
                score=plan.functional_score,
            )
            if evaluation_center is None or plan.functional_score == "l2":
                return calibrator, None
            return calibrator, calibrator.interval(evaluation_center, evaluation_scale)
        case "adaptive_aci":
            raise ValueError(
                "Use evaluate_adaptive_conformal_path or update_adaptive_conformal "
                "for mode='adaptive_aci'."
            )
        case _:
            assert_never(plan.mode)


@checked
def calibrate_financial_conformal(
    plan: FinancialConformalPlan,
    calibration_center: cx.AxisArray | ArrayLike,
    calibration_target: cx.AxisArray | ArrayLike,
    /,
    *,
    calibration_scale: cx.AxisArray | ArrayLike | None = None,
    evaluation_center: cx.AxisArray | ArrayLike | None = None,
    evaluation_scale: cx.AxisArray | ArrayLike | None = None,
    case_dim: int | str = 0,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    evidence: FinanceEvidenceBinding | None = None,
) -> FinancialConformalResult:
    """Calibrate split, normalized, or functional conformal risk envelopes under P-law."""
    calibrator, interval = _calibrate_static_mode(
        plan,
        calibration_center,
        calibration_target,
        calibration_scale=calibration_scale,
        evaluation_center=evaluation_center,
        evaluation_scale=evaluation_scale,
        case_dim=case_dim,
        mask=mask,
        weights=weights,
    )
    lower = (
        None if interval is None else jnp.asarray(interval.lower.data, dtype=jnp.float64)
    )
    upper = (
        None if interval is None else jnp.asarray(interval.upper.data, dtype=jnp.float64)
    )
    radius = calibrator.radius
    valid = jnp.isfinite(radius) & (radius >= 0.0)
    resolved_evidence = (
        _default_conformal_evidence(
            plan.law.law_id, plan.plan_id, f"conformal:{plan.mode}"
        )
        if evidence is None
        else evidence
    )
    return FinancialConformalResult(
        plan=plan,
        calibrator=calibrator,
        radius=radius,
        interval=interval,
        lower=lower,
        upper=upper,
        alpha_trajectory=None,
        radius_trajectory=None,
        scores=None,
        miscoverage_indicators=None,
        empty_set_indicators=None,
        empirical_coverage=None,
        adaptive_state=None,
        valid=valid,
        evidence=resolved_evidence,
    )


def _rolling_conformal_quantile(
    window_scores: Array,
    window_valid: Array,
    alpha_t: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Compute exact finite-sample quantile from a fixed-capacity rolling window."""
    capacity = window_scores.shape[0]
    active_count = jnp.sum(window_valid, dtype=jnp.int32)
    masked = jnp.where(window_valid, window_scores, jnp.inf)
    sorted_scores = jnp.sort(masked)
    rank = jnp.ceil((active_count.astype(jnp.float64) + 1.0) * (1.0 - alpha_t)).astype(
        jnp.int32
    )
    empty_set = alpha_t >= 1.0
    infinite_set = (~empty_set) & (
        (alpha_t <= 0.0) | (active_count <= 0) | (rank > active_count)
    )
    index = jnp.clip(rank - 1, 0, capacity - 1)
    finite_quantile = sorted_scores[index]
    radius = jnp.where(
        empty_set,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.where(infinite_set, jnp.asarray(jnp.inf, dtype=jnp.float64), finite_quantile),
    )
    return radius, empty_set, infinite_set


def _aci_step_kernel(
    state: AdaptiveConformalState,
    center: Array,
    target: Array,
    scale: Array | None,
    /,
    *,
    target_alpha: Array,
    step_size: Array,
    min_scale: Array,
) -> AdaptiveConformalStep:
    residual = jnp.abs(target - center)
    if scale is None:
        denom = jnp.ones_like(center, dtype=jnp.float64)
        scale_ok = jnp.asarray(True, dtype=jnp.bool_)
    else:
        scale_ok = jnp.all(jnp.isfinite(scale)) & jnp.all(scale >= 0.0)
        denom = jnp.maximum(jnp.where(scale_ok, scale, min_scale), min_scale)

    inputs_ok = jnp.all(jnp.isfinite(center)) & jnp.all(jnp.isfinite(target)) & scale_ok
    safe_residual = jnp.where(inputs_ok, residual, 0.0)
    score = jnp.max(safe_residual / denom)
    alpha_used = state.alpha_t
    radius, empty_set, infinite_set = _rolling_conformal_quantile(
        state.window_scores, state.window_valid, alpha_used
    )
    miscovered = jnp.where(
        empty_set,
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.where(
            infinite_set,
            jnp.asarray(False, dtype=jnp.bool_),
            score > radius,
        ),
    )
    finite_width = jnp.where(infinite_set | empty_set, 0.0, radius) * denom
    lower = jnp.where(
        infinite_set,
        jnp.full_like(center, -jnp.inf, dtype=jnp.float64),
        jnp.where(
            empty_set,
            jnp.full_like(center, jnp.inf, dtype=jnp.float64),
            center - finite_width,
        ),
    )
    upper = jnp.where(
        infinite_set,
        jnp.full_like(center, jnp.inf, dtype=jnp.float64),
        jnp.where(
            empty_set,
            jnp.full_like(center, -jnp.inf, dtype=jnp.float64),
            center + finite_width,
        ),
    )
    step_valid = state.valid & inputs_ok & jnp.isfinite(score)
    err_float = miscovered.astype(jnp.float64)
    next_alpha = jnp.where(
        step_valid,
        alpha_used + step_size * (target_alpha - err_float),
        alpha_used,
    )
    capacity = state.window_scores.shape[0]
    write_idx = state.write_index
    next_scores = jnp.where(
        step_valid,
        state.window_scores.at[write_idx].set(score),
        state.window_scores,
    )
    next_window_valid = jnp.where(
        step_valid,
        state.window_valid.at[write_idx].set(True),
        state.window_valid,
    )
    next_write = jnp.where(
        step_valid,
        (write_idx + jnp.asarray(1, dtype=jnp.int32)) % capacity,
        write_idx,
    )
    next_step = jnp.where(
        step_valid,
        state.step + jnp.asarray(1, dtype=jnp.int32),
        state.step,
    )
    next_cum_err = jnp.where(
        step_valid,
        state.cumulative_miscoverage + err_float,
        state.cumulative_miscoverage,
    )
    next_last_radius = jnp.where(step_valid, radius, state.last_radius)
    next_state = AdaptiveConformalState(
        alpha_t=next_alpha,
        window_scores=next_scores,
        window_valid=next_window_valid,
        write_index=next_write,
        step=next_step,
        cumulative_miscoverage=next_cum_err,
        last_radius=next_last_radius,
        valid=step_valid,
    )
    return AdaptiveConformalStep(
        state=next_state,
        alpha_used=alpha_used,
        radius=radius,
        score=score,
        lower=lower,
        upper=upper,
        miscovered=miscovered,
        empty_set=empty_set,
        valid=step_valid,
    )


def _as_real_float64(value: ArrayLike, name: str, /) -> Array:
    raw = jnp.asarray(value)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    return raw.astype(jnp.float64)


@checked
def update_adaptive_conformal(
    state: AdaptiveConformalState,
    plan: FinancialConformalPlan,
    center: ArrayLike,
    target: ArrayLike,
    /,
    *,
    scale: ArrayLike | None = None,
) -> AdaptiveConformalStep:
    """Advance Gibbs--Candes online ACI by one scalar or field-valued step."""
    if plan.mode != "adaptive_aci":
        raise ValueError("update_adaptive_conformal requires plan.mode='adaptive_aci'.")
    if state.window_capacity != plan.window_size:
        raise ValueError("AdaptiveConformalState window_capacity must match plan.")
    center_arr = _as_real_float64(center, "center")
    target_arr = _as_real_float64(target, "target")
    if center_arr.shape != target_arr.shape:
        raise ValueError("center and target must have identical shapes.")
    scale_arr: Array | None = None
    if scale is not None:
        scale_arr = _as_real_float64(scale, "scale")
        if scale_arr.shape != center_arr.shape:
            raise ValueError("scale must match center and target shapes.")
    return _aci_step_kernel(
        state,
        center_arr,
        target_arr,
        scale_arr,
        target_alpha=jnp.asarray(plan.alpha, dtype=jnp.float64),
        step_size=jnp.asarray(plan.step_size, dtype=jnp.float64),
        min_scale=jnp.asarray(plan.min_scale, dtype=jnp.float64),
    )


@checked
def evaluate_adaptive_conformal_path(
    plan: FinancialConformalPlan,
    centers: ArrayLike,
    targets: ArrayLike,
    /,
    *,
    scales: ArrayLike | None = None,
    initial_state: AdaptiveConformalState | None = None,
    warmup_scores: ArrayLike | None = None,
    evidence: FinanceEvidenceBinding | None = None,
) -> FinancialConformalResult:
    """Run Gibbs--Candes online ACI over a sequential path using pure-JAX `lax.scan`."""
    if plan.mode != "adaptive_aci":
        raise ValueError(
            "evaluate_adaptive_conformal_path requires plan.mode='adaptive_aci'."
        )
    if initial_state is not None and warmup_scores is not None:
        raise ValueError("Provide either initial_state or warmup_scores, not both.")
    centers_arr = _as_real_float64(centers, "centers")
    targets_arr = _as_real_float64(targets, "targets")
    if centers_arr.ndim < 1 or centers_arr.shape[0] == 0:
        raise ValueError("centers must have a non-empty leading time axis.")
    if centers_arr.shape != targets_arr.shape:
        raise ValueError("centers and targets must have matching shapes.")
    scales_arr: Array | None = None
    if scales is not None:
        scales_arr = _as_real_float64(scales, "scales")
        if scales_arr.shape != centers_arr.shape:
            raise ValueError("scales must match centers and targets shapes.")

    start_state = (
        initial_adaptive_conformal_state(plan, calibration_scores=warmup_scores)
        if initial_state is None
        else initial_state
    )
    if start_state.window_capacity != plan.window_size:
        raise ValueError("initial_state window_capacity must match plan.window_size.")

    target_alpha = jnp.asarray(plan.alpha, dtype=jnp.float64)
    step_size = jnp.asarray(plan.step_size, dtype=jnp.float64)
    min_scale = jnp.asarray(plan.min_scale, dtype=jnp.float64)

    def scan_body(
        carry: AdaptiveConformalState,
        inputs: tuple[Array, Array, Array | None],
    ) -> tuple[
        AdaptiveConformalState,
        tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ]:
        step_center, step_target, step_scale = inputs
        step = _aci_step_kernel(
            carry,
            step_center,
            step_target,
            step_scale,
            target_alpha=target_alpha,
            step_size=step_size,
            min_scale=min_scale,
        )
        return step.state, (
            step.alpha_used,
            step.radius,
            step.score,
            step.lower,
            step.upper,
            step.miscovered,
            step.empty_set,
            step.valid,
        )

    final_state, outputs = jax.lax.scan(
        scan_body,
        start_state,
        (centers_arr, targets_arr, scales_arr),
    )
    (
        alpha_trajectory,
        radius_trajectory,
        scores,
        lower,
        upper,
        miscoverage_indicators,
        empty_set_indicators,
        step_valid_trajectory,
    ) = outputs
    valid_count = jnp.sum(step_valid_trajectory, dtype=jnp.int32)
    valid_miscoverage_sum = jnp.sum(
        jnp.where(
            step_valid_trajectory,
            miscoverage_indicators.astype(jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
    )
    safe_denom = jnp.maximum(
        valid_count.astype(jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)
    )
    empirical_coverage = jnp.where(
        valid_count > jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(1.0, dtype=jnp.float64) - valid_miscoverage_sum / safe_denom,
        jnp.asarray(jnp.nan, dtype=jnp.float64),
    )
    resolved_evidence = (
        _default_conformal_evidence(
            plan.law.law_id, plan.plan_id, "conformal:adaptive_aci"
        )
        if evidence is None
        else evidence
    )
    return FinancialConformalResult(
        plan=plan,
        calibrator=None,
        radius=final_state.last_radius,
        interval=None,
        lower=lower,
        upper=upper,
        alpha_trajectory=alpha_trajectory,
        radius_trajectory=radius_trajectory,
        scores=scores,
        miscoverage_indicators=miscoverage_indicators,
        empty_set_indicators=empty_set_indicators,
        empirical_coverage=empirical_coverage,
        adaptive_state=final_state,
        valid=final_state.valid,
        evidence=resolved_evidence,
    )


__all__ = [
    "AdaptiveConformalState",
    "AdaptiveConformalStep",
    "ConformalMode",
    "FinancialConformalPlan",
    "FinancialConformalResult",
    "FunctionalScoreKind",
    "StaticConformalCalibrator",
    "calibrate_financial_conformal",
    "evaluate_adaptive_conformal_path",
    "initial_adaptive_conformal_state",
    "update_adaptive_conformal",
]
