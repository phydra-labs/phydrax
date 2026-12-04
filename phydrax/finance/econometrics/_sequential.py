#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Anytime-valid sequential e-processes, confidence sequences, and martingale audits."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import canonical_identifier, finite_real_scalar, positive_integer
from ...stochastic._martingale import MartingaleIncrements
from ...typing import checked, parse
from ...uq._martingale import martingale_diagnostics, MartingaleDiagnostics
from ..core import FinanceEvidenceBinding, PhysicalLaw, PricingLaw


type EProcessBettingMethod = Literal["ons", "grapa", "fixed_fraction"]
type SequentialAlternative = Literal["greater", "less", "two-sided"]
type MartingaleLawFamily = Literal["physical", "pricing"]

_ONS_STEP_SCALE = 2.0 / (2.0 - math.log(3.0))
_DEFAULT_ONS_CAP = 0.5
_DEFAULT_GRAPA_CAP = 0.75
_KELLY_POLE_SAFETY = 1.0 - 1.0e-9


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


def _resolve_bet_cap(
    method: EProcessBettingMethod,
    bet_fraction: float | None,
    /,
) -> tuple[float | None, float]:
    match method:
        case "fixed_fraction":
            if bet_fraction is None:
                raise ValueError("bet_fraction is required for method='fixed_fraction'.")
            fraction = _open_unit_interval(bet_fraction, "bet_fraction")
            return fraction, fraction
        case "ons":
            if bet_fraction is None:
                return None, _DEFAULT_ONS_CAP
            cap = _open_unit_interval(bet_fraction, "bet_fraction")
            return cap, cap
        case "grapa":
            if bet_fraction is None:
                return None, _DEFAULT_GRAPA_CAP
            cap = _open_unit_interval(bet_fraction, "bet_fraction")
            return cap, cap
        case _:
            assert_never(method)


def _default_sequential_evidence(
    law_id: str,
    spec_id: str,
    route: str,
    /,
) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "sequential-data-evidence", "law_id": law_id}),),
        (
            canonical_fingerprint(
                {"kind": "sequential-model-evidence", "spec_id": spec_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "sequential-numerical-evidence", "route": route}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "sequential-use-evidence", "anytime_valid": True}
            ),
        ),
    )


@final
class SequentialTestSpec(StrictModule):
    """Immutable P-law specification for an anytime-valid betting e-process."""

    law: PhysicalLaw = eqx.field(static=True)
    null_mean: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    scale_bound: float = eqx.field(static=True)
    method: EProcessBettingMethod = eqx.field(static=True)
    bet_fraction: float | None = eqx.field(static=True)
    max_bet_fraction: float = eqx.field(static=True)
    alternative: SequentialAlternative = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        law: PhysicalLaw,
        /,
        *,
        null_mean: float = 0.0,
        alpha: float = 0.05,
        scale_bound: float = 1.0,
        method: EProcessBettingMethod = "ons",
        bet_fraction: float | None = None,
        alternative: SequentialAlternative = "greater",
    ) -> None:
        resolved_null = finite_real_scalar(null_mean, "null_mean")
        resolved_alpha = _open_unit_interval(alpha, "alpha")
        resolved_scale = _positive_real(scale_bound, "scale_bound")
        resolved_method = parse(method, EProcessBettingMethod, "method")
        resolved_alternative = parse(alternative, SequentialAlternative, "alternative")
        stored_fraction, cap = _resolve_bet_cap(resolved_method, bet_fraction)
        self.law = law
        self.null_mean = resolved_null
        self.alpha = resolved_alpha
        self.scale_bound = resolved_scale
        self.method = resolved_method
        self.bet_fraction = stored_fraction
        self.max_bet_fraction = cap
        self.alternative = resolved_alternative
        self.spec_id = canonical_fingerprint(
            {
                "kind": "finance-sequential-test-spec",
                "law_id": law.law_id,
                "factor_layout_id": law.factor_layout_id,
                "filtration_id": law.filtration_id,
                "null_mean": resolved_null,
                "alpha": resolved_alpha,
                "scale_bound": resolved_scale,
                "method": resolved_method,
                "bet_fraction": stored_fraction,
                "max_bet_fraction": cap,
                "alternative": resolved_alternative,
            }
        )


@final
class EProcessState(StrictModule):
    """Pure-JAX predictable betting state for an anytime-valid test martingale."""

    step: Array
    log_wealth_pos: Array
    log_wealth_neg: Array
    log_e_value: Array
    max_log_e_value: Array
    bet_fraction_pos: Array
    bet_fraction_neg: Array
    aux_pos_a: Array
    aux_pos_b: Array
    aux_neg_a: Array
    aux_neg_b: Array
    stopping_time: Array
    within_support: Array
    strictly_positive_wealth: Array
    valid: Array

    @property
    def e_value(self) -> Array:
        return jnp.exp(self.log_e_value)

    @property
    def max_e_value(self) -> Array:
        return jnp.exp(self.max_log_e_value)

    @property
    def rejected(self) -> Array:
        return self.valid & (self.stopping_time >= 0)


@final
class EProcessResult(StrictModule):
    """Full trajectory and fail-closed stopping decision of a betting e-process."""

    spec: SequentialTestSpec
    final_state: EProcessState
    log_e_values: Array
    e_values: Array
    running_max_e_values: Array
    predictable_bets: Array
    stopping_time: Array
    rejected: Array
    valid: Array
    within_support: Array
    strictly_positive_wealth: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)


@final
class AnytimeConfidenceSequence(StrictModule):
    """Time-uniform confidence sequence inverted from a betting e-process."""

    lower: Array
    upper: Array
    width: Array
    candidate_grid: Array
    running_max_e_values: Array
    accepted_mask: Array
    nonempty_at_time: Array
    valid: Array
    alpha: float = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    method: EProcessBettingMethod = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)


@final
class KellyDualBetResult(StrictModule):
    """Kelly log-growth optimal bet and its exact KL-projection dual certificate."""

    betting_fraction: Array
    normalized_fraction: Array
    expected_log_growth: Array
    dual_kl_divergence: Array
    duality_gap: Array
    dual_probabilities: Array
    dual_mean_residual: Array
    gradient_at_optimum: Array
    interior_optimum: Array
    valid: Array
    law: PhysicalLaw = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)


@final
class FinancialMartingaleAudit(StrictModule):
    """Predictable-instrument martingale audit bound to P- or Q-law provenance."""

    diagnostics: MartingaleDiagnostics
    law: PhysicalLaw | PricingLaw = eqx.field(static=True)
    law_family: MartingaleLawFamily = eqx.field(static=True)
    numeraire_id: str | None = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    audit_id: str = eqx.field(static=True)

    @property
    def passed(self) -> bool:
        return self.diagnostics.passed


def _initial_side_parameters(
    method: EProcessBettingMethod,
    max_bet_fraction: float,
    /,
) -> tuple[Array, Array, Array]:
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    match method:
        case "ons":
            return zero, one, zero
        case "grapa":
            return zero, zero, zero
        case "fixed_fraction":
            return jnp.asarray(max_bet_fraction, dtype=jnp.float64), zero, zero
        case _:
            assert_never(method)


@checked
def initial_e_process_state(spec: SequentialTestSpec, /) -> EProcessState:
    """Construct the initial E_0 = 1 state for a sequential test specification."""
    eta0, aux_a0, aux_b0 = _initial_side_parameters(spec.method, spec.max_bet_fraction)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    return EProcessState(
        step=jnp.asarray(0, dtype=jnp.int32),
        log_wealth_pos=zero,
        log_wealth_neg=zero,
        log_e_value=zero,
        max_log_e_value=zero,
        bet_fraction_pos=eta0,
        bet_fraction_neg=eta0,
        aux_pos_a=aux_a0,
        aux_pos_b=aux_b0,
        aux_neg_a=aux_a0,
        aux_neg_b=aux_b0,
        stopping_time=jnp.asarray(-1, dtype=jnp.int32),
        within_support=jnp.asarray(True, dtype=jnp.bool_),
        strictly_positive_wealth=jnp.asarray(True, dtype=jnp.bool_),
        valid=jnp.asarray(True, dtype=jnp.bool_),
    )


def _step_one_side(
    log_wealth: Array,
    eta: Array,
    aux_a: Array,
    aux_b: Array,
    normalized_increment: Array,
    /,
    *,
    method: EProcessBettingMethod,
    max_bet_fraction: float,
    step_admissible: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    factor = 1.0 + eta * normalized_increment
    positive_factor = jnp.isfinite(factor) & (factor > 0.0)
    usable = step_admissible & positive_factor
    safe_factor = jnp.where(usable, factor, 1.0)
    safe_z = jnp.where(usable, normalized_increment, 0.0)
    next_log_wealth = log_wealth + jnp.log(safe_factor)
    cap = jnp.asarray(max_bet_fraction, dtype=jnp.float64)

    match method:
        case "ons":
            grad = -safe_z / safe_factor
            candidate_a = aux_a + grad * grad
            candidate_eta = jnp.clip(
                eta - _ONS_STEP_SCALE * (grad / candidate_a),
                0.0,
                cap,
            )
            candidate_b = aux_b
        case "grapa":
            candidate_a = aux_a + safe_z
            candidate_b = aux_b + safe_z * safe_z
            candidate_eta = jnp.clip(candidate_a / (1.0 + candidate_b), 0.0, cap)
        case "fixed_fraction":
            candidate_eta = eta
            candidate_a = aux_a
            candidate_b = aux_b
        case _:
            assert_never(method)

    next_eta = jnp.where(usable, candidate_eta, eta)
    next_a = jnp.where(usable, candidate_a, aux_a)
    next_b = jnp.where(usable, candidate_b, aux_b)
    return next_log_wealth, next_eta, next_a, next_b, positive_factor


def _combine_log_e_value(
    log_wealth_pos: Array,
    log_wealth_neg: Array,
    alternative: SequentialAlternative,
    /,
) -> Array:
    match alternative:
        case "greater":
            return log_wealth_pos
        case "less":
            return log_wealth_neg
        case "two-sided":
            return jnp.logaddexp(log_wealth_pos, log_wealth_neg) - jnp.log(
                jnp.asarray(2.0, dtype=jnp.float64)
            )
        case _:
            assert_never(alternative)


def _predictable_bet_value(
    eta_pos: Array,
    eta_neg: Array,
    log_wealth_pos: Array,
    log_wealth_neg: Array,
    scale_bound: Array,
    alternative: SequentialAlternative,
    /,
) -> Array:
    match alternative:
        case "greater":
            return eta_pos / scale_bound
        case "less":
            return -eta_neg / scale_bound
        case "two-sided":
            w_pos = jax.nn.sigmoid(log_wealth_pos - log_wealth_neg)
            w_neg = jnp.asarray(1.0, dtype=eta_pos.dtype) - w_pos
            return (w_pos * eta_pos - w_neg * eta_neg) / scale_bound
        case _:
            assert_never(alternative)


def _e_process_step(
    state: EProcessState,
    observation: Array,
    /,
    *,
    null_mean: Array,
    scale_bound: Array,
    log_threshold: Array,
    method: EProcessBettingMethod,
    max_bet_fraction: float,
    alternative: SequentialAlternative,
) -> tuple[EProcessState, tuple[Array, Array, Array]]:
    delta = observation - null_mean
    finite_obs = jnp.isfinite(delta)
    in_bounds = finite_obs & (jnp.abs(delta) <= scale_bound)
    step_admissible = state.valid & in_bounds
    z_pos = jnp.where(in_bounds, delta / scale_bound, 0.0)
    z_neg = -z_pos
    used_bet = _predictable_bet_value(
        state.bet_fraction_pos,
        state.bet_fraction_neg,
        state.log_wealth_pos,
        state.log_wealth_neg,
        scale_bound,
        alternative,
    )
    next_pos_w, next_pos_eta, next_pos_a, next_pos_b, pos_ok = _step_one_side(
        state.log_wealth_pos,
        state.bet_fraction_pos,
        state.aux_pos_a,
        state.aux_pos_b,
        z_pos,
        method=method,
        max_bet_fraction=max_bet_fraction,
        step_admissible=step_admissible,
    )
    next_neg_w, next_neg_eta, next_neg_a, next_neg_b, neg_ok = _step_one_side(
        state.log_wealth_neg,
        state.bet_fraction_neg,
        state.aux_neg_a,
        state.aux_neg_b,
        z_neg,
        method=method,
        max_bet_fraction=max_bet_fraction,
        step_admissible=step_admissible,
    )
    match alternative:
        case "greater":
            side_positive = pos_ok
        case "less":
            side_positive = neg_ok
        case "two-sided":
            side_positive = pos_ok & neg_ok
        case _:
            assert_never(alternative)

    next_within_support = state.within_support & in_bounds
    next_positive = state.strictly_positive_wealth & side_positive
    next_log_e = _combine_log_e_value(next_pos_w, next_neg_w, alternative)
    next_valid = (
        state.valid & next_within_support & next_positive & jnp.isfinite(next_log_e)
    )
    next_log_e = jnp.where(next_valid, next_log_e, state.log_e_value)
    next_max_log_e = jnp.maximum(state.max_log_e_value, next_log_e)
    next_step = state.step + jnp.asarray(1, dtype=jnp.int32)
    crossed = next_valid & (next_log_e >= log_threshold)
    next_stopping = jnp.where(
        (state.stopping_time < 0) & crossed,
        next_step,
        state.stopping_time,
    )
    next_state = EProcessState(
        step=next_step,
        log_wealth_pos=next_pos_w,
        log_wealth_neg=next_neg_w,
        log_e_value=next_log_e,
        max_log_e_value=next_max_log_e,
        bet_fraction_pos=next_pos_eta,
        bet_fraction_neg=next_neg_eta,
        aux_pos_a=next_pos_a,
        aux_pos_b=next_pos_b,
        aux_neg_a=next_neg_a,
        aux_neg_b=next_neg_b,
        stopping_time=next_stopping,
        within_support=next_within_support,
        strictly_positive_wealth=next_positive,
        valid=next_valid,
    )
    return next_state, (next_log_e, next_max_log_e, used_bet)


@checked
def update_e_process(
    state: EProcessState,
    observation: ArrayLike,
    spec: SequentialTestSpec,
    /,
) -> EProcessState:
    """Advance an anytime-valid e-process by one scalar observation in pure JAX."""
    raw = jnp.asarray(observation)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("observation must be real-valued.")
    obs = raw.astype(jnp.float64)
    if obs.shape != ():
        raise ValueError("observation must be a real scalar.")
    next_state, _ = _e_process_step(
        state,
        obs,
        null_mean=jnp.asarray(spec.null_mean, dtype=jnp.float64),
        scale_bound=jnp.asarray(spec.scale_bound, dtype=jnp.float64),
        log_threshold=jnp.asarray(-math.log(spec.alpha), dtype=jnp.float64),
        method=spec.method,
        max_bet_fraction=spec.max_bet_fraction,
        alternative=spec.alternative,
    )
    return next_state


@checked
def evaluate_e_process_path(
    observations: ArrayLike,
    spec: SequentialTestSpec,
    /,
    *,
    initial_state: EProcessState | None = None,
    evidence: FinanceEvidenceBinding | None = None,
) -> EProcessResult:
    """Evaluate a predictable betting e-process path using pure-JAX `lax.scan`."""
    raw = jnp.asarray(observations)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("observations must be real-valued.")
    series = raw.astype(jnp.float64)
    if series.ndim != 1 or series.shape[0] == 0:
        raise ValueError("observations must be a non-empty one-dimensional sequence.")
    start = initial_e_process_state(spec) if initial_state is None else initial_state
    null_mean = jnp.asarray(spec.null_mean, dtype=jnp.float64)
    scale_bound = jnp.asarray(spec.scale_bound, dtype=jnp.float64)
    log_threshold = jnp.asarray(-math.log(spec.alpha), dtype=jnp.float64)

    def scan_step(
        carry: EProcessState, value: Array
    ) -> tuple[EProcessState, tuple[Array, Array, Array]]:
        return _e_process_step(
            carry,
            value,
            null_mean=null_mean,
            scale_bound=scale_bound,
            log_threshold=log_threshold,
            method=spec.method,
            max_bet_fraction=spec.max_bet_fraction,
            alternative=spec.alternative,
        )

    final_state, (log_e_values, running_max_log_e, predictable_bets) = jax.lax.scan(
        scan_step, start, series
    )
    resolved_evidence = (
        _default_sequential_evidence(
            spec.law.law_id, spec.spec_id, f"e-process:{spec.method}"
        )
        if evidence is None
        else evidence
    )
    return EProcessResult(
        spec=spec,
        final_state=final_state,
        log_e_values=log_e_values,
        e_values=jnp.exp(log_e_values),
        running_max_e_values=jnp.exp(running_max_log_e),
        predictable_bets=predictable_bets,
        stopping_time=final_state.stopping_time,
        rejected=final_state.rejected,
        valid=final_state.valid,
        within_support=final_state.within_support,
        strictly_positive_wealth=final_state.strictly_positive_wealth,
        evidence=resolved_evidence,
    )


def _resolve_domain_bounds(
    spec: SequentialTestSpec,
    domain_bounds: tuple[float, float] | None,
    /,
) -> tuple[float, float]:
    if domain_bounds is None:
        return spec.null_mean - spec.scale_bound, spec.null_mean + spec.scale_bound
    if len(domain_bounds) != 2:
        raise ValueError("domain_bounds must be a (lower, upper) pair.")
    lower = finite_real_scalar(domain_bounds[0], "domain_bounds[0]")
    upper = finite_real_scalar(domain_bounds[1], "domain_bounds[1]")
    if not upper > lower:
        raise ValueError("domain_bounds must satisfy lower < upper.")
    return lower, upper


@checked
def anytime_confidence_sequence(
    observations: ArrayLike,
    spec: SequentialTestSpec,
    /,
    *,
    domain_bounds: tuple[float, float] | None = None,
    grid_size: int = 201,
    evidence: FinanceEvidenceBinding | None = None,
) -> AnytimeConfidenceSequence:
    """Invert a betting e-process across a candidate mean grid in pure JAX."""
    raw = jnp.asarray(observations)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("observations must be real-valued.")
    series = raw.astype(jnp.float64)
    if series.ndim != 1 or series.shape[0] == 0:
        raise ValueError("observations must be a non-empty one-dimensional sequence.")
    resolved_grid = positive_integer(grid_size, "grid_size")
    if resolved_grid < 3:
        raise ValueError("grid_size must be at least three.")
    lower_bound, upper_bound = _resolve_domain_bounds(spec, domain_bounds)
    candidate_grid = jnp.linspace(
        lower_bound, upper_bound, resolved_grid, dtype=jnp.float64
    )
    grid_step = jnp.asarray(
        (upper_bound - lower_bound) / (resolved_grid - 1), dtype=jnp.float64
    )
    lo_arr = jnp.asarray(lower_bound, dtype=jnp.float64)
    hi_arr = jnp.asarray(upper_bound, dtype=jnp.float64)
    nan_arr = jnp.asarray(jnp.nan, dtype=jnp.float64)
    log_threshold = jnp.asarray(-math.log(spec.alpha), dtype=jnp.float64)
    start = initial_e_process_state(spec)

    def evaluate_candidate(candidate_mean: Array) -> tuple[Array, Array]:
        candidate_scale = jnp.maximum(candidate_mean - lo_arr, hi_arr - candidate_mean)

        def scan_step(carry: EProcessState, value: Array) -> tuple[EProcessState, Array]:
            next_state, (_, max_log_e, _) = _e_process_step(
                carry,
                value,
                null_mean=candidate_mean,
                scale_bound=candidate_scale,
                log_threshold=log_threshold,
                method=spec.method,
                max_bet_fraction=spec.max_bet_fraction,
                alternative=spec.alternative,
            )
            return next_state, max_log_e

        final_state, running_max_log_e = jax.lax.scan(scan_step, start, series)
        return running_max_log_e, final_state.valid

    running_max_log_e, grid_valid = jax.vmap(evaluate_candidate)(candidate_grid)
    obs_valid = (
        jnp.all(jnp.isfinite(series))
        & jnp.all((series >= lo_arr) & (series <= hi_arr))
        & jnp.all(grid_valid)
    )
    accepted_mask = running_max_log_e < log_threshold
    nonempty = jnp.any(accepted_mask, axis=0)
    min_accepted = jnp.min(
        jnp.where(accepted_mask, candidate_grid[:, None], hi_arr), axis=0
    )
    max_accepted = jnp.max(
        jnp.where(accepted_mask, candidate_grid[:, None], lo_arr), axis=0
    )
    lower_raw = jnp.where(
        nonempty,
        jnp.maximum(lo_arr, min_accepted - grid_step),
        lo_arr,
    )
    upper_raw = jnp.where(
        nonempty,
        jnp.minimum(hi_arr, max_accepted + grid_step),
        hi_arr,
    )
    lower_acc = jnp.maximum.accumulate(lower_raw)
    upper_acc = jnp.minimum.accumulate(upper_raw)
    step_nonempty = nonempty & (lower_acc <= upper_acc)
    step_usable = obs_valid & step_nonempty
    lower = jnp.where(step_usable, lower_acc, nan_arr)
    upper = jnp.where(step_usable, upper_acc, nan_arr)
    overall_valid = obs_valid & jnp.all(step_nonempty)
    resolved_evidence = (
        _default_sequential_evidence(
            spec.law.law_id, spec.spec_id, f"confidence-sequence:{spec.method}"
        )
        if evidence is None
        else evidence
    )
    return AnytimeConfidenceSequence(
        lower=lower,
        upper=upper,
        width=upper - lower,
        candidate_grid=candidate_grid,
        running_max_e_values=jnp.exp(running_max_log_e),
        accepted_mask=accepted_mask,
        nonempty_at_time=step_nonempty,
        valid=overall_valid,
        alpha=spec.alpha,
        law=spec.law,
        method=spec.method,
        spec_id=spec.spec_id,
        evidence=resolved_evidence,
    )


def _kelly_probability_vector(
    outcomes: Array,
    probabilities: ArrayLike | None,
    /,
) -> tuple[Array, Array]:
    count = outcomes.shape[0]
    if probabilities is None:
        probs = jnp.full((count,), 1.0 / count, dtype=jnp.float64)
        return probs, jnp.asarray(True, dtype=jnp.bool_)
    raw_probs = jnp.asarray(probabilities)
    if jnp.issubdtype(raw_probs.dtype, jnp.complexfloating):
        raise TypeError("probabilities must be real-valued.")
    probs = raw_probs.astype(jnp.float64)
    if probs.shape != (count,):
        raise ValueError("probabilities must match outcomes shape.")
    probs_ok = (
        jnp.all(jnp.isfinite(probs))
        & jnp.all(probs >= 0.0)
        & jnp.isclose(jnp.sum(probs), 1.0, rtol=1.0e-7, atol=1.0e-9)
    )
    return probs, probs_ok


def _kelly_feasible_interval(
    deltas: Array,
    active: Array,
    scale_bound: float,
    alternative: SequentialAlternative,
    max_bet_fraction: float | None,
    /,
) -> tuple[Array, Array, Array]:
    neg_mask = active & (deltas < 0.0)
    pos_mask = active & (deltas > 0.0)
    safe_neg = jnp.where(neg_mask, -deltas, 1.0)
    safe_pos = jnp.where(pos_mask, deltas, 1.0)
    upper_pole = jnp.min(jnp.where(neg_mask, 1.0 / safe_neg, jnp.inf))
    lower_pole = jnp.max(jnp.where(pos_mask, -1.0 / safe_pos, -jnp.inf))
    has_upper_pole = jnp.any(neg_mask)
    has_lower_pole = jnp.any(pos_mask)
    fallback_cap = jnp.asarray(1.0e6 / scale_bound, dtype=jnp.float64)
    upper_open = jnp.where(has_upper_pole, _KELLY_POLE_SAFETY * upper_pole, fallback_cap)
    lower_open = jnp.where(has_lower_pole, _KELLY_POLE_SAFETY * lower_pole, -fallback_cap)
    if max_bet_fraction is not None:
        cap = jnp.asarray(max_bet_fraction / scale_bound, dtype=jnp.float64)
        upper_open = jnp.minimum(upper_open, cap)
        lower_open = jnp.maximum(lower_open, -cap)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    match alternative:
        case "greater":
            return zero, upper_open, has_upper_pole
        case "less":
            return lower_open, zero, has_lower_pole
        case "two-sided":
            return lower_open, upper_open, has_upper_pole & has_lower_pole
        case _:
            assert_never(alternative)


@checked
def kelly_dual_betting_fraction(
    outcomes: ArrayLike,
    spec: SequentialTestSpec,
    /,
    *,
    probabilities: ArrayLike | None = None,
    max_bet_fraction: float | None = None,
    num_iterations: int = 80,
) -> KellyDualBetResult:
    """Compute the Kelly log-growth optimal bet and its exact KL-projection dual."""
    raw = jnp.asarray(outcomes)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("outcomes must be real-valued.")
    values = raw.astype(jnp.float64)
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError("outcomes must be a non-empty one-dimensional vector.")
    iterations = positive_integer(num_iterations, "num_iterations")
    cap_fraction = (
        None
        if max_bet_fraction is None
        else _open_unit_interval(max_bet_fraction, "max_bet_fraction")
    )
    probs, probs_ok = _kelly_probability_vector(values, probabilities)
    null_mean = jnp.asarray(spec.null_mean, dtype=jnp.float64)
    deltas = values - null_mean
    finite_inputs = jnp.all(jnp.isfinite(deltas)) & probs_ok
    safe_deltas = jnp.where(finite_inputs, deltas, 0.0)
    safe_probs = jnp.where(finite_inputs, probs, 0.0)
    active = safe_probs > 0.0
    lower, upper, bounded_support = _kelly_feasible_interval(
        safe_deltas, active, spec.scale_bound, spec.alternative, cap_fraction
    )

    def grad(lam: Array) -> Array:
        denom = 1.0 + lam * safe_deltas
        safe_denom = jnp.where(active & (denom > 0.0), denom, 1.0)
        return jnp.sum(jnp.where(active, safe_probs * safe_deltas / safe_denom, 0.0))

    def bisect_step(_idx: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        g_mid = grad(mid)
        return (jnp.where(g_mid > 0.0, mid, lo), jnp.where(g_mid > 0.0, hi, mid))

    g_lo = grad(lower)
    g_hi = grad(upper)
    final_lo, final_hi = jax.lax.fori_loop(0, iterations, bisect_step, (lower, upper))
    raw_lambda = jnp.where(
        g_lo <= 0.0,
        lower,
        jnp.where(g_hi >= 0.0, upper, 0.5 * (final_lo + final_hi)),
    )
    bet = jnp.where(finite_inputs, raw_lambda, jnp.asarray(0.0, dtype=jnp.float64))
    factors = 1.0 + bet * safe_deltas
    factors_positive = jnp.all(jnp.where(active, factors > 0.0, True))
    safe_factors = jnp.where(active & (factors > 0.0), factors, 1.0)
    log_growth = jnp.sum(jnp.where(active, safe_probs * jnp.log(safe_factors), 0.0))
    raw_dual = jnp.where(active, safe_probs / safe_factors, 0.0)
    dual_sum = jnp.sum(raw_dual)
    dual_probs = jnp.where(dual_sum > 0.0, raw_dual / dual_sum, safe_probs)
    dual_mean = jnp.sum(dual_probs * jnp.where(finite_inputs, values, null_mean))
    dual_mean_residual = jnp.abs(dual_mean - null_mean)
    ratio = jnp.where(active & (dual_probs > 0.0), safe_probs / dual_probs, 1.0)
    dual_kl = jnp.sum(jnp.where(active, safe_probs * jnp.log(ratio), 0.0))
    gradient_opt = grad(bet)
    interior = (
        finite_inputs
        & bounded_support
        & (jnp.abs(gradient_opt) <= 1.0e-8)
        & jnp.isclose(dual_sum, 1.0, rtol=1.0e-7, atol=1.0e-9)
    )
    valid = (
        finite_inputs
        & factors_positive
        & jnp.isfinite(log_growth)
        & jnp.isfinite(dual_kl)
    )
    return KellyDualBetResult(
        betting_fraction=bet,
        normalized_fraction=bet * jnp.asarray(spec.scale_bound, dtype=jnp.float64),
        expected_log_growth=log_growth,
        dual_kl_divergence=dual_kl,
        duality_gap=jnp.abs(log_growth - dual_kl),
        dual_probabilities=dual_probs,
        dual_mean_residual=dual_mean_residual,
        gradient_at_optimum=gradient_opt,
        interior_optimum=interior,
        valid=valid,
        law=spec.law,
        spec_id=spec.spec_id,
    )


@checked
def audit_financial_martingale(
    residuals: MartingaleIncrements,
    law: PhysicalLaw | PricingLaw,
    /,
    *,
    instruments: Mapping[str, Callable[[Array, Array], ArrayLike]] | None = None,
    source_indices: ArrayLike | None = None,
    target_indices: ArrayLike | None = None,
    confidence: float = 0.95,
    minimum_clusters: int = 2,
    evidence: FinanceEvidenceBinding | None = None,
    audit_id: str | None = None,
) -> FinancialMartingaleAudit:
    """Audit predictable-instrument martingale moments with explicit P/Q provenance."""
    diagnostics = martingale_diagnostics(
        residuals,
        instruments,
        source_indices=source_indices,
        target_indices=target_indices,
        confidence=confidence,
        minimum_clusters=minimum_clusters,
    )
    if isinstance(law, PricingLaw):
        law_family: MartingaleLawFamily = "pricing"
        numeraire_id: str | None = law.numeraire_id
    else:
        law_family = "physical"
        numeraire_id = None
    resolved_audit_id = (
        canonical_fingerprint(
            {
                "kind": "finance-martingale-audit",
                "law_family": law_family,
                "law_id": law.law_id,
                "numeraire_id": numeraire_id,
                "problem_label": residuals.problem.label,
                "instrument_names": list(diagnostics.instrument_names),
                "confidence": diagnostics.confidence,
                "minimum_clusters": diagnostics.minimum_clusters,
            }
        )
        if audit_id is None
        else canonical_identifier(audit_id, "audit_id")
    )
    resolved_evidence = (
        _default_sequential_evidence(
            law.law_id, resolved_audit_id, f"martingale-audit:{law_family}"
        )
        if evidence is None
        else evidence
    )
    return FinancialMartingaleAudit(
        diagnostics=diagnostics,
        law=law,
        law_family=law_family,
        numeraire_id=numeraire_id,
        evidence=resolved_evidence,
        audit_id=resolved_audit_id,
    )


__all__ = [
    "AnytimeConfidenceSequence",
    "EProcessBettingMethod",
    "EProcessResult",
    "EProcessState",
    "FinancialMartingaleAudit",
    "KellyDualBetResult",
    "MartingaleLawFamily",
    "SequentialAlternative",
    "SequentialTestSpec",
    "anytime_confidence_sequence",
    "audit_financial_martingale",
    "evaluate_e_process_path",
    "initial_e_process_state",
    "kelly_dual_betting_fraction",
    "update_e_process",
]
