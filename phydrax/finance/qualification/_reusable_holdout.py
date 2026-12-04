#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Research-only Thresholdout-style evaluation and privacy accounting."""

from __future__ import annotations

from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import (
    array_tree_fingerprint,
    canonical_fingerprint,
    canonical_json,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier, finite_real_scalar
from ...privacy import (
    account_mechanism_traces,
    AccountingMethod,
    certify_private_release,
    MechanismTrace,
    NeighboringRelation,
    PrivacyBudget,
    PrivacyCertificate,
    PrivacyGuarantee,
    PrivacyReleaseLedger,
    PrivateDataScope,
    RandomnessAssurance,
    TrustModel,
)
from ...typing import checked, parse, PRNGKey


type ThresholdoutMechanism = Literal["gaussian", "laplace"]
type HoldoutScoreSource = Literal["sealed_evaluator", "external_scores"]

_PROVIDER_ID = "phydrax-finance-reusable-holdout"
_PROVIDER_VERSION = "0.3.0"
_DEFAULT_PROFILE_ID = "finance-reusable-holdout-research-only"
_THRESHOLD_NOISE_FACTOR = 2.0
_COMPARISON_NOISE_FACTOR = 4.0


def _positive_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _single_event_record(
    mechanism: ThresholdoutMechanism,
    noise_multiplier: float,
    /,
) -> dict[str, object]:
    match mechanism:
        case "gaussian":
            return {"kind": "gaussian", "noise_multiplier": float(noise_multiplier)}
        case "laplace":
            return {"kind": "laplace", "noise_multiplier": float(noise_multiplier)}
        case _:
            assert_never(mechanism)


def _query_trace(
    mechanism: ThresholdoutMechanism,
    noise_scale: float,
    sensitivity: float,
    /,
) -> MechanismTrace:
    comparison_multiplier = (_COMPARISON_NOISE_FACTOR * noise_scale) / sensitivity
    release_multiplier = noise_scale / sensitivity
    record: dict[str, object] = {
        "kind": "composed",
        "events": [
            _single_event_record(mechanism, comparison_multiplier),
            _single_event_record(mechanism, release_multiplier),
        ],
    }
    return MechanismTrace(canonical_json(record), repetitions=1)


def _draw_perturbation(
    key: Array,
    mechanism: ThresholdoutMechanism,
    scale: float,
    /,
) -> Array:
    scale_arr = jnp.asarray(scale, dtype=jnp.float64)
    match mechanism:
        case "gaussian":
            return scale_arr * jr.normal(key, shape=(), dtype=jnp.float64)
        case "laplace":
            return scale_arr * jr.laplace(key, shape=(), dtype=jnp.float64)
        case _:
            assert_never(mechanism)


def _can_admit_next_query(
    privacy_ledger: PrivacyReleaseLedger,
    worst_case_trace: MechanismTrace,
    /,
) -> bool:
    existing = tuple(receipt.certificate.trace for receipt in privacy_ledger.receipts)
    candidate_traces = existing + (worst_case_trace,)
    try:
        account_mechanism_traces(
            candidate_traces,
            privacy_ledger.scope.definition,
            privacy_ledger.budget,
            method=privacy_ledger.accounting_method,
        )
    except ValueError as error:
        if "exceeds budget" in str(error):
            return False
        raise
    return True


@final
class ReusableHoldoutSpec(StrictModule):
    """Privacy-accounting specification for a trusted research holdout.

    One row must represent one privacy unit. For add/remove adjacency,
    ``minimum_holdout_size`` is a public lower bound on both neighboring sizes,
    not an estimate from the sealed data. For replacement adjacency both
    datasets have the same size.
    """

    scope: PrivateDataScope = eqx.field(static=True)
    budget: PrivacyBudget = eqx.field(static=True)
    mechanism: ThresholdoutMechanism = eqx.field(static=True)
    threshold: float = eqx.field(static=True)
    noise_scale: float = eqx.field(static=True)
    score_lower: float = eqx.field(static=True)
    score_upper: float = eqx.field(static=True)
    minimum_holdout_size: int = eqx.field(static=True)
    accounting_method: AccountingMethod = eqx.field(static=True)
    qualification_profile_id: str = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        scope: PrivateDataScope,
        budget: PrivacyBudget,
        /,
        *,
        mechanism: ThresholdoutMechanism = "gaussian",
        threshold: float = 0.05,
        noise_scale: float = 0.02,
        score_lower: float = 0.0,
        score_upper: float = 1.0,
        minimum_holdout_size: int = 1,
        accounting_method: AccountingMethod = AccountingMethod.PLD,
        qualification_profile_id: str = _DEFAULT_PROFILE_ID,
    ) -> None:
        resolved_mechanism = parse(mechanism, ThresholdoutMechanism, "mechanism")
        resolved_threshold = _positive_real(threshold, "threshold")
        resolved_noise = _positive_real(noise_scale, "noise_scale")
        lower = finite_real_scalar(score_lower, "score_lower")
        upper = finite_real_scalar(score_upper, "score_upper")
        if not upper > lower:
            raise ValueError("score_upper must be strictly greater than score_lower.")
        if not np.isfinite(upper - lower):
            raise ValueError("The holdout score range must be finite.")
        if not np.isfinite(_COMPARISON_NOISE_FACTOR * resolved_noise):
            raise ValueError("noise_scale is too large for the holdout comparison.")
        if type(minimum_holdout_size) is not int or minimum_holdout_size < 1:
            raise ValueError("minimum_holdout_size must be a positive public integer.")
        if scope.definition.trust_model is not TrustModel.CENTRAL:
            raise ValueError("Reusable holdout requires a trusted central evaluator.")
        resolved_method = parse(accounting_method, AccountingMethod, "accounting_method")
        profile_id = canonical_identifier(
            qualification_profile_id, "qualification_profile_id"
        )
        self.scope = scope
        self.budget = budget
        self.mechanism = resolved_mechanism
        self.threshold = resolved_threshold
        self.noise_scale = resolved_noise
        self.score_lower = lower
        self.score_upper = upper
        self.minimum_holdout_size = minimum_holdout_size
        self.accounting_method = resolved_method
        self.qualification_profile_id = profile_id
        self.spec_id = canonical_fingerprint(
            {
                "kind": "finance-reusable-holdout-spec",
                "scope_contract_id": scope.scope_contract_id,
                "budget_id": budget.budget_id,
                "mechanism": resolved_mechanism,
                "threshold": resolved_threshold,
                "noise_scale": resolved_noise,
                "score_lower": lower,
                "score_upper": upper,
                "minimum_holdout_size": minimum_holdout_size,
                "accounting_method": resolved_method.value,
                "qualification_profile_id": profile_id,
            }
        )

    @property
    def score_range(self) -> float:
        return self.score_upper - self.score_lower


@final
class HoldoutQueryReceipt(StrictModule):
    """Research receipt; its trace assumes the documented scorer and input boundary."""

    training_score: Array
    released_score: Array
    query_id: str = eqx.field(static=True)
    query_index: int = eqx.field(static=True)
    overfit_triggered: bool = eqx.field(static=True)
    score_source: HoldoutScoreSource = eqx.field(static=True)
    score_provenance_id: str = eqx.field(static=True)
    trace: MechanismTrace = eqx.field(static=True)
    certificate: PrivacyCertificate = eqx.field(static=True)
    cumulative_guarantee: PrivacyGuarantee = eqx.field(static=True)
    receipt_id: str = eqx.field(static=True)

    @property
    def epsilon_spent(self) -> float:
        return self.cumulative_guarantee.epsilon

    @property
    def delta_spent(self) -> float:
        return self.cumulative_guarantee.delta

    @property
    def public_release_allowed(self) -> bool:
        return self.certificate.public_release_allowed

    @property
    def qualification_released(self) -> bool:
        return self.certificate.qualification_released

    @property
    def research_only(self) -> bool:
        return not self.certificate.public_release_allowed


@final
class ReusableHoldoutLedger(StrictModule, NonTrainableState):
    """Private mechanism state, not a release; it contains raw data and noise."""

    holdout_data: Array
    perturbed_threshold: Array
    receipts: tuple[HoldoutQueryReceipt, ...]
    spec: ReusableHoldoutSpec = eqx.field(static=True)
    privacy_ledger: PrivacyReleaseLedger = eqx.field(static=True)
    holdout_size: int = eqx.field(static=True)
    sensitivity: float = eqx.field(static=True)
    budget_exhausted: bool = eqx.field(static=True)
    holdout_data_id: str = eqx.field(static=True)
    ledger_id: str = eqx.field(static=True)

    @property
    def query_count(self) -> int:
        return len(self.receipts)

    @property
    def overfit_count(self) -> int:
        return sum(1 for receipt in self.receipts if receipt.overfit_triggered)

    @property
    def spent(self) -> PrivacyGuarantee | None:
        return self.privacy_ledger.spent

    @property
    def epsilon_spent(self) -> float:
        spent = self.privacy_ledger.spent
        return 0.0 if spent is None else spent.epsilon

    @property
    def delta_spent(self) -> float:
        spent = self.privacy_ledger.spent
        return 0.0 if spent is None else spent.delta

    @property
    def remaining_epsilon(self) -> float:
        return max(0.0, self.spec.budget.epsilon - self.epsilon_spent)

    @property
    def public_release_allowed(self) -> bool:
        return False

    @property
    def research_only(self) -> bool:
        return True


def _validate_holdout_array(holdout_data: ArrayLike, /) -> Array:
    raw = jnp.asarray(holdout_data)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("holdout_data must be real-valued.")
    array = raw.astype(jnp.float64)
    if array.ndim < 1 or array.shape[0] == 0:
        raise ValueError("holdout_data must have a non-empty leading sample axis.")
    return jax.lax.stop_gradient(array)


def _holdout_mean_sensitivity(
    relation: NeighboringRelation,
    score_range: float,
    holdout_size: int,
    minimum_holdout_size: int,
    /,
) -> float:
    match relation:
        case NeighboringRelation.ADD_OR_REMOVE_ONE:
            # For sizes n and n+1 the means differ by at most range / (n+1).
            # Calibrate from the public admissible domain, not the private size.
            return score_range / (minimum_holdout_size + 1)
        case NeighboringRelation.REPLACE_ONE | NeighboringRelation.REPLACE_SPECIAL:
            return score_range / holdout_size
        case _:
            assert_never(relation)


@checked
def create_reusable_holdout(
    holdout_data: ArrayLike,
    spec: ReusableHoldoutSpec,
    /,
    *,
    key: PRNGKey,
) -> ReusableHoldoutLedger:
    """Initialize a trusted research holdout; never reseal to reset its budget.

    The owner must keep the ledger private, persist one current head, use
    fresh secret keys for separate draws, and use scope metadata that does
    not encode private values. This API does not enforce those operational
    requirements and its research PRNG is not release-qualified.
    """
    data = _validate_holdout_array(holdout_data)
    holdout_size = data.shape[0]
    if holdout_size < spec.minimum_holdout_size:
        raise ValueError("holdout_data is below the public minimum_holdout_size.")
    sensitivity = _holdout_mean_sensitivity(
        spec.scope.definition.neighboring_relation,
        spec.score_range,
        holdout_size,
        spec.minimum_holdout_size,
    )
    threshold_noise = _draw_perturbation(
        key,
        spec.mechanism,
        _THRESHOLD_NOISE_FACTOR * spec.noise_scale,
    )
    perturbed_threshold = jnp.asarray(spec.threshold, dtype=jnp.float64) + threshold_noise
    privacy_ledger = PrivacyReleaseLedger(
        spec.scope,
        spec.budget,
        spec.accounting_method,
    )
    trace = _query_trace(spec.mechanism, spec.noise_scale, sensitivity)
    exhausted = not _can_admit_next_query(privacy_ledger, trace)
    data_id = canonical_fingerprint(array_tree_fingerprint(data))
    ledger_id = canonical_fingerprint(
        {
            "kind": "finance-reusable-holdout-ledger",
            "spec_id": spec.spec_id,
            "holdout_data_id": data_id,
            "sensitivity": sensitivity,
            "privacy_ledger_id": privacy_ledger.ledger_id,
            "query_count": 0,
            "receipt_ids": [],
            "budget_exhausted": exhausted,
        }
    )
    return ReusableHoldoutLedger(
        holdout_data=data,
        perturbed_threshold=perturbed_threshold,
        spec=spec,
        privacy_ledger=privacy_ledger,
        receipts=(),
        holdout_size=holdout_size,
        sensitivity=sensitivity,
        budget_exhausted=exhausted,
        holdout_data_id=data_id,
        ledger_id=ledger_id,
    )


def _resolve_holdout_scores(
    ledger: ReusableHoldoutLedger,
    evaluator: Callable[[Array], ArrayLike] | None,
    holdout_scores: ArrayLike | None,
    /,
    *,
    clip_scores: bool,
) -> tuple[Array, HoldoutScoreSource, str]:
    if (evaluator is None) == (holdout_scores is None):
        raise ValueError(
            "Provide exactly one of evaluator or holdout_scores per holdout query."
        )
    lower = ledger.spec.score_lower
    upper = ledger.spec.score_upper
    if evaluator is not None:
        raw = jax.vmap(lambda row: jnp.asarray(evaluator(row)))(ledger.holdout_data)
        if jnp.issubdtype(raw.dtype, jnp.complexfloating):
            raise TypeError("The holdout evaluator must return a real scalar per row.")
        if raw.ndim != 1:
            raise ValueError("The holdout evaluator must return a scalar per row.")
        scores = raw.astype(jnp.float64)
        scores = jnp.clip(jnp.where(jnp.isfinite(scores), scores, lower), lower, upper)
        return scores, "sealed_evaluator", ledger.spec.scope.scope_contract_id

    raw = jnp.asarray(holdout_scores)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("Holdout scores must be real-valued.")
    scores = raw.astype(jnp.float64)
    if scores.ndim != 1 or not scores.size:
        raise ValueError("External holdout scores must be a non-empty vector.")
    host_scores = np.asarray(jax.device_get(scores))
    if not np.all(np.isfinite(host_scores)):
        raise ValueError("Holdout scores must be finite.")
    if not clip_scores and bool(np.any((host_scores < lower) | (host_scores > upper))):
        raise ValueError(
            f"Holdout scores must lie within [{lower}, {upper}] or set clip_scores=True."
        )
    if clip_scores:
        scores = jnp.clip(scores, lower, upper)
    provenance_id = canonical_fingerprint(
        {
            "kind": "external-holdout-scores",
            "scores": array_tree_fingerprint(scores),
        }
    )
    return scores, "external_scores", provenance_id


@checked
def query_reusable_holdout(
    ledger: ReusableHoldoutLedger,
    training_score: float,
    /,
    *,
    key: PRNGKey,
    evaluator: Callable[[Array], ArrayLike] | None = None,
    holdout_scores: ArrayLike | None = None,
    query_id: str | None = None,
    clip_scores: bool = False,
) -> tuple[ReusableHoldoutLedger, HoldoutQueryReceipt]:
    """Run a synthetic research query under a trusted central owner.

    ``evaluator`` must be a pure, total JAX function of one row and public
    parameters, returning one real scalar. Sealed values are always clipped
    and non-finite scores become ``score_lower``. Vectorization isolates the
    input rows; it does not sandbox Python, audit closures or suppress side
    effects. Accounting is not a privacy guarantee for arbitrary callbacks.

    ``training_score`` and optional ``holdout_scores`` must be public with
    respect to this scope, or derived only from earlier accounted outputs.
    External scores are not privatized by this API; ``clip_scores`` only
    controls their range validation. Keep the ledger, raw data and random
    keys private, and submit each new query against the latest ledger head.
    """
    if ledger.budget_exhausted:
        raise ValueError(
            "Reusable holdout privacy budget is exhausted; further queries are refused."
        )
    train_value = finite_real_scalar(training_score, "training_score")
    spec = ledger.spec
    if not spec.score_lower <= train_value <= spec.score_upper:
        raise ValueError(
            f"training_score must lie within [{spec.score_lower}, {spec.score_upper}]."
        )
    trace = _query_trace(spec.mechanism, spec.noise_scale, ledger.sensitivity)
    if not _can_admit_next_query(ledger.privacy_ledger, trace):
        raise ValueError(
            "Reusable holdout privacy budget cannot admit another query; "
            "refusing fail-closed."
        )

    query_index = ledger.query_count + 1
    resolved_query_id = (
        f"holdout-query-{query_index}"
        if query_id is None
        else canonical_identifier(query_id, "query_id")
    )
    if any(existing.query_id == resolved_query_id for existing in ledger.receipts):
        raise ValueError(f"Duplicate holdout query_id {resolved_query_id!r}.")

    scores, score_source, score_provenance_id = _resolve_holdout_scores(
        ledger, evaluator, holdout_scores, clip_scores=clip_scores
    )
    magnitude = max(abs(spec.score_lower), abs(spec.score_upper))
    if magnitude <= np.finfo(np.float64).max / scores.size:
        holdout_mean = jnp.mean(scores)
    else:
        holdout_mean = jnp.mean(scores / magnitude) * magnitude
    compare_key, release_key, refresh_key = jr.split(key, 3)
    compare_noise = _draw_perturbation(
        compare_key,
        spec.mechanism,
        _COMPARISON_NOISE_FACTOR * spec.noise_scale,
    )
    train_arr = jnp.asarray(train_value, dtype=jnp.float64)
    gap = jnp.abs(train_arr - holdout_mean)
    overfit_triggered = bool(
        jax.device_get(gap > (ledger.perturbed_threshold + compare_noise))
    )

    if overfit_triggered:
        release_noise = _draw_perturbation(release_key, spec.mechanism, spec.noise_scale)
        released_score = holdout_mean + release_noise
        refresh_noise = _draw_perturbation(
            refresh_key,
            spec.mechanism,
            _THRESHOLD_NOISE_FACTOR * spec.noise_scale,
        )
        next_threshold = jnp.asarray(spec.threshold, dtype=jnp.float64) + refresh_noise
    else:
        released_score = train_arr
        next_threshold = ledger.perturbed_threshold

    # Account the same dominating composition on both outcomes. The noisy
    # comparison and (possibly withheld) noisy mean bound the whole query.
    certificate = certify_private_release(
        spec.scope,
        trace,
        spec.budget,
        provider_id=_PROVIDER_ID,
        provider_version=_PROVIDER_VERSION,
        mechanism_id=f"thresholdout-{spec.mechanism}",
        mechanism_plan_id=spec.spec_id,
        query_l2_sensitivity=ledger.sensitivity,
        planned_iterations=trace.repetitions,
        randomness=RandomnessAssurance.RESEARCH_PRNG,
        accounting_method=spec.accounting_method,
        qualification_profile_id=spec.qualification_profile_id,
    )
    next_privacy_ledger = ledger.privacy_ledger.register(resolved_query_id, certificate)
    cumulative = next_privacy_ledger.spent
    if cumulative is None:
        raise RuntimeError(
            "PrivacyReleaseLedger must report spent guarantee after registration."
        )
    receipt_id = canonical_fingerprint(
        {
            "kind": "finance-holdout-query-receipt",
            "query_id": resolved_query_id,
            "query_index": query_index,
            "overfit_triggered": overfit_triggered,
            "score_source": score_source,
            "score_provenance_id": score_provenance_id,
            "certificate_id": certificate.certificate_id,
            "cumulative_guarantee_id": cumulative.guarantee_id,
        }
    )
    receipt = HoldoutQueryReceipt(
        training_score=train_arr,
        released_score=released_score,
        query_id=resolved_query_id,
        query_index=query_index,
        overfit_triggered=overfit_triggered,
        score_source=score_source,
        score_provenance_id=score_provenance_id,
        trace=trace,
        certificate=certificate,
        cumulative_guarantee=cumulative,
        receipt_id=receipt_id,
    )
    next_receipts = ledger.receipts + (receipt,)
    next_exhausted = not _can_admit_next_query(next_privacy_ledger, trace)
    next_ledger_id = canonical_fingerprint(
        {
            "kind": "finance-reusable-holdout-ledger",
            "spec_id": spec.spec_id,
            "holdout_data_id": ledger.holdout_data_id,
            "sensitivity": ledger.sensitivity,
            "privacy_ledger_id": next_privacy_ledger.ledger_id,
            "query_count": query_index,
            "receipt_ids": [item.receipt_id for item in next_receipts],
            "budget_exhausted": next_exhausted,
        }
    )
    next_ledger = ReusableHoldoutLedger(
        holdout_data=ledger.holdout_data,
        perturbed_threshold=next_threshold,
        spec=spec,
        privacy_ledger=next_privacy_ledger,
        receipts=next_receipts,
        holdout_size=ledger.holdout_size,
        sensitivity=ledger.sensitivity,
        budget_exhausted=next_exhausted,
        holdout_data_id=ledger.holdout_data_id,
        ledger_id=next_ledger_id,
    )
    return next_ledger, receipt


__all__ = [
    "HoldoutQueryReceipt",
    "HoldoutScoreSource",
    "ReusableHoldoutLedger",
    "ReusableHoldoutSpec",
    "ThresholdoutMechanism",
    "create_reusable_holdout",
    "query_reusable_holdout",
]
