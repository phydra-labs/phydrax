#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Explicit linear causal policies over canonical path-signature features."""

from __future__ import annotations

from collections.abc import Callable
from typing import final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._strict import StrictModule
from ..._validation import positive_integer
from ...nn.layers._recurrent import RecurrentBatch, run_recurrent
from ...stochastic._signature_features import (
    LogSignatureFeatures,
    SignatureFeatures,
    time_augment_path,
)
from ...stochastic._signature_recurrent import SignatureRecurrentCell
from ...typing import checked, parse


type SignatureFeatureKind = Literal["signature", "logsignature"]
type PolicySampleRole = Literal["training", "holdout"]


def _identifier(value: str, owner: str, /) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{owner} must be a non-empty string.")
    return value


def _identifiers(values: tuple[str, ...], owner: str, /) -> tuple[str, ...]:
    resolved = tuple(values)
    if any(not isinstance(value, str) or not value for value in resolved):
        raise ValueError(f"{owner} must contain non-empty strings.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{owner} must contain unique identities.")
    return resolved


@final
class CausalSignaturePolicySpec(StrictModule):
    """Static history/action dimensions and truncated signature convention."""

    history_dimension: int = eqx.field(static=True)
    action_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    feature_kind: SignatureFeatureKind = eqx.field(static=True)
    include_scalar: bool = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        history_dimension: int,
        action_size: int,
        depth: int,
        feature_kind: SignatureFeatureKind = "signature",
        include_scalar: bool = True,
        spec_id: str,
    ) -> None:
        if history_dimension <= 0 or action_size <= 0 or depth <= 0:
            raise ValueError(
                "history_dimension, action_size, and depth must be positive."
            )
        feature_kind = parse(feature_kind, SignatureFeatureKind, "feature_kind")
        if feature_kind == "logsignature" and include_scalar:
            raise ValueError("logsignature features do not include a scalar level.")
        self.history_dimension = int(history_dimension)
        self.action_size = int(action_size)
        self.depth = int(depth)
        self.feature_kind = feature_kind
        self.include_scalar = bool(include_scalar)
        self.spec_id = _identifier(spec_id, "spec_id")


@final
class PreparedCausalSignaturePolicy(StrictModule):
    """Prepared time-augmented signature feature map with fixed output size."""

    spec: CausalSignaturePolicySpec
    signature_features: SignatureFeatures | None
    logsignature_features: LogSignatureFeatures | None
    augmented_dimension: int = eqx.field(static=True)
    feature_size: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)


def prepare_causal_signature_policy(
    spec: CausalSignaturePolicySpec, /
) -> PreparedCausalSignaturePolicy:
    """Prepare exactly one declared signature feature convention."""

    if not isinstance(spec, CausalSignaturePolicySpec):
        raise TypeError("spec must be a CausalSignaturePolicySpec.")
    dimension = spec.history_dimension + 1
    if spec.feature_kind == "signature":
        signature = SignatureFeatures(
            dimension,
            spec.depth,
            include_scalar=spec.include_scalar,
            stream=False,
        )
        logsignature = None
        feature_size = signature.output_size
    else:
        signature = None
        logsignature = LogSignatureFeatures(dimension, spec.depth, stream=False)
        feature_size = logsignature.output_size
    return PreparedCausalSignaturePolicy(
        spec=spec,
        signature_features=signature,
        logsignature_features=logsignature,
        augmented_dimension=dimension,
        feature_size=feature_size,
        prepared_id=(
            f"prepared-causal-{spec.feature_kind}:{spec.spec_id}:dimension={dimension}:depth={spec.depth}"
        ),
    )


@final
class SignaturePolicySampleSet(StrictModule):
    """Fixed-shape path prefixes with explicit training or holdout provenance."""

    times: Array
    histories: Array
    lengths: Array
    independence_labels: Array
    realization_ids: tuple[str, ...] = eqx.field(static=True)
    sample_role: PolicySampleRole = eqx.field(static=True)
    dataset_id: str = eqx.field(static=True)
    num_paths: int = eqx.field(static=True)
    max_knots: int = eqx.field(static=True)
    history_dimension: int = eqx.field(static=True)

    def __init__(
        self,
        times: ArrayLike,
        histories: ArrayLike,
        lengths: ArrayLike,
        /,
        *,
        realization_ids: tuple[str, ...],
        independence_labels: ArrayLike,
        sample_role: PolicySampleRole,
        dataset_id: str,
    ) -> None:
        history = jnp.asarray(histories)
        if history.ndim != 3 or 0 in history.shape:
            raise ValueError(
                "histories must have shape (num_paths, max_knots, dimension)."
            )
        if jnp.issubdtype(history.dtype, jnp.complexfloating):
            raise TypeError("histories must be real-valued.")
        history = history.astype(inexact_result_type(history))
        num_paths, max_knots, dimension = map(int, history.shape)
        time_values = jnp.asarray(times)
        if time_values.shape == (max_knots,):
            time_values = jnp.broadcast_to(time_values, (num_paths, max_knots))
        if time_values.shape != (num_paths, max_knots):
            raise ValueError(
                f"times must have shape ({max_knots},) or ({num_paths}, {max_knots})."
            )
        if jnp.issubdtype(time_values.dtype, jnp.complexfloating):
            raise TypeError("times must be real-valued.")
        time_values = time_values.astype(inexact_result_type(time_values))
        length_values = jnp.asarray(lengths)
        if length_values.shape != (num_paths,) or not jnp.issubdtype(
            length_values.dtype, jnp.integer
        ):
            raise TypeError("lengths must be an integer vector with one entry per path.")
        if bool(jnp.any((length_values < 2) | (length_values > max_knots))):
            raise ValueError("Each path length must lie between two and max_knots.")
        for path in range(num_paths):
            length = int(length_values[path])
            if not bool(jnp.all(jnp.isfinite(history[path, :length]))):
                raise ValueError("Every valid history prefix must be finite.")
            if not bool(jnp.all(jnp.isfinite(time_values[path, :length]))):
                raise ValueError("Every valid time prefix must be finite.")
            if bool(jnp.any(jnp.diff(time_values[path, :length]) <= 0.0)):
                raise ValueError("Every valid time prefix must be strictly increasing.")
        labels = jnp.asarray(independence_labels)
        if labels.shape != (num_paths,) or not jnp.issubdtype(labels.dtype, jnp.integer):
            raise TypeError(
                "independence_labels must be an integer vector with one entry per path."
            )
        if bool(jnp.any(labels < 0)):
            raise ValueError("independence_labels must be nonnegative.")
        sample_role = parse(sample_role, PolicySampleRole, "sample_role")
        identities = _identifiers(tuple(realization_ids), "realization_ids")
        if len(identities) != num_paths:
            raise ValueError("realization_ids must contain one identity per path.")
        self.times = time_values
        self.histories = history
        self.lengths = length_values.astype(jnp.int32)
        self.independence_labels = labels.astype(jnp.int32)
        self.realization_ids = identities
        self.sample_role = sample_role
        self.dataset_id = _identifier(dataset_id, "dataset_id")
        self.num_paths = num_paths
        self.max_knots = max_knots
        self.history_dimension = dimension


@final
class CausalSignaturePolicy(StrictModule):
    """An explicit bounded-domain linear map of canonical causal features."""

    prepared: PreparedCausalSignaturePolicy
    weights: Array
    bias: Array
    action_lower_bounds: Array
    action_upper_bounds: Array
    training_independence_labels: tuple[int, ...] = eqx.field(static=True)
    training_realization_ids: tuple[str, ...] = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        prepared: PreparedCausalSignaturePolicy,
        weights: ArrayLike,
        bias: ArrayLike,
        action_lower_bounds: ArrayLike,
        action_upper_bounds: ArrayLike,
        /,
        *,
        training_sample: SignaturePolicySampleSet,
        policy_id: str,
    ) -> None:
        if training_sample.sample_role != "training":
            raise ValueError("training_sample must declare sample_role='training'.")
        if training_sample.history_dimension != prepared.spec.history_dimension:
            raise ValueError("training history dimension does not match the policy spec.")
        expected_weights = (prepared.spec.action_size, prepared.feature_size)
        matrix = jnp.asarray(weights)
        offset = jnp.asarray(bias)
        lower = jnp.asarray(action_lower_bounds)
        upper = jnp.asarray(action_upper_bounds)
        if matrix.shape != expected_weights:
            raise ValueError(f"weights must have shape {expected_weights}.")
        expected_action = (prepared.spec.action_size,)
        if (
            offset.shape != expected_action
            or lower.shape != expected_action
            or upper.shape != expected_action
        ):
            raise ValueError(f"bias and action bounds must have shape {expected_action}.")
        for owner, value in (
            ("weights", matrix),
            ("bias", offset),
            ("action_lower_bounds", lower),
            ("action_upper_bounds", upper),
        ):
            if jnp.issubdtype(value.dtype, jnp.complexfloating):
                raise TypeError(f"{owner} must be real-valued.")
            if not bool(jnp.all(jnp.isfinite(value))):
                raise ValueError(f"{owner} must be finite.")
        if bool(jnp.any(lower > upper)):
            raise ValueError("action lower bounds cannot exceed upper bounds.")
        self.prepared = prepared
        self.weights = matrix.astype(inexact_result_type(matrix))
        self.bias = offset.astype(inexact_result_type(offset))
        self.action_lower_bounds = lower.astype(inexact_result_type(lower))
        self.action_upper_bounds = upper.astype(inexact_result_type(upper))
        self.training_independence_labels = tuple(
            int(value)
            for value in np.asarray(training_sample.independence_labels).tolist()
        )
        self.training_realization_ids = training_sample.realization_ids
        self.policy_id = _identifier(policy_id, "policy_id")

    def features(
        self,
        times: ArrayLike,
        history: ArrayLike,
        length: ArrayLike,
        /,
    ) -> Array:
        """Canonicalize the padded suffix before computing time-augmented features."""

        values = jnp.asarray(history)
        if values.ndim != 2 or values.shape[1] != self.prepared.spec.history_dimension:
            raise ValueError("history must have shape (max_knots, history_dimension).")
        length_value = jnp.asarray(length)
        if length_value.shape != () or not jnp.issubdtype(
            length_value.dtype, jnp.integer
        ):
            raise TypeError("length must be an integer scalar.")
        augmented = time_augment_path(times, values, lengths=length_value)
        if self.prepared.signature_features is not None:
            return self.prepared.signature_features(augmented)
        logsignature = self.prepared.logsignature_features
        if logsignature is None:
            raise ValueError("Prepared policy has no configured feature map.")
        return logsignature(augmented)

    def action(
        self,
        times: ArrayLike,
        history: ArrayLike,
        length: ArrayLike,
        /,
    ) -> Array:
        """Evaluate the unprojected action from the declared valid prefix."""

        return self.weights @ self.features(times, history, length) + self.bias

    def action_is_admissible(self, action: ArrayLike, /) -> Array:
        value = jnp.asarray(action)
        if value.shape != (self.prepared.spec.action_size,):
            raise ValueError(
                f"action must have shape ({self.prepared.spec.action_size},)."
            )
        return (
            jnp.all(jnp.isfinite(value))
            & jnp.all(value >= self.action_lower_bounds)
            & jnp.all(value <= self.action_upper_bounds)
        )


@final
class SignaturePolicyEvaluation(StrictModule):
    """Actions and validity on a provenance-preserving training or holdout sample."""

    actions: Array
    valid: Array
    sample: SignaturePolicySampleSet
    policy_id: str = eqx.field(static=True)
    sample_role: PolicySampleRole = eqx.field(static=True)
    independent_of_training: bool = eqx.field(static=True)


@final
class SignatureCausalityEvidence(StrictModule):
    """Observed future-suffix invariance for paired equal-prefix histories."""

    reference_action: Array
    perturbed_future_action: Array
    maximum_future_sensitivity: Array
    tolerance: Array
    passed: Array
    policy_id: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)


def evaluate_causal_signature_policy(
    policy: CausalSignaturePolicy,
    sample: SignaturePolicySampleSet,
    /,
) -> SignaturePolicyEvaluation:
    """Evaluate a policy, enforcing disjoint provenance for holdout samples."""

    if not isinstance(policy, CausalSignaturePolicy):
        raise TypeError("policy must be a CausalSignaturePolicy.")
    if not isinstance(sample, SignaturePolicySampleSet):
        raise TypeError("sample must be a SignaturePolicySampleSet.")
    if sample.history_dimension != policy.prepared.spec.history_dimension:
        raise ValueError("sample history dimension does not match the policy spec.")
    independent = True
    if sample.sample_role == "holdout":
        if set(sample.realization_ids) & set(policy.training_realization_ids):
            raise ValueError(
                "Holdout realization IDs must be disjoint from training IDs."
            )
        holdout_labels = set(
            int(value) for value in np.asarray(sample.independence_labels)
        )
        if holdout_labels & set(policy.training_independence_labels):
            raise ValueError(
                "Holdout independence labels must be disjoint from training labels."
            )
    else:
        independent = False
        if sample.realization_ids != policy.training_realization_ids:
            raise ValueError(
                "A training evaluation must use the policy's declared training paths."
            )
        training_labels = tuple(
            int(value) for value in np.asarray(sample.independence_labels).tolist()
        )
        if training_labels != policy.training_independence_labels:
            raise ValueError(
                "A training evaluation must preserve the policy's training independence labels."
            )
    actions = jnp.stack(
        tuple(
            policy.action(
                sample.times[index], sample.histories[index], sample.lengths[index]
            )
            for index in range(sample.num_paths)
        )
    )
    valid = jnp.stack(tuple(policy.action_is_admissible(action) for action in actions))
    return SignaturePolicyEvaluation(
        actions=actions,
        valid=valid,
        sample=sample,
        policy_id=policy.policy_id,
        sample_role=sample.sample_role,
        independent_of_training=independent,
    )


def evaluate_signature_causality(
    policy: CausalSignaturePolicy,
    times: ArrayLike,
    reference_history: ArrayLike,
    perturbed_future_history: ArrayLike,
    length: int,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> SignatureCausalityEvidence:
    """Check that changing only a padded future suffix cannot change the action."""

    threshold = float(tolerance)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("tolerance must be finite and nonnegative.")
    reference = jnp.asarray(reference_history)
    perturbed = jnp.asarray(perturbed_future_history)
    if reference.shape != perturbed.shape:
        raise ValueError("Paired histories must have equal shape.")
    if length < 2 or length >= reference.shape[0]:
        raise ValueError(
            "length must lie between two and num_knots - 1 so a future suffix exists."
        )
    if not bool(jnp.array_equal(reference[:length], perturbed[:length])):
        raise ValueError("Paired histories must have identical declared prefixes.")
    if bool(jnp.array_equal(reference[length:], perturbed[length:])):
        raise ValueError(
            "Paired histories must strictly differ on the future suffix to audit causality."
        )
    reference_action = policy.action(times, reference, jnp.asarray(length))
    perturbed_action = policy.action(times, perturbed, jnp.asarray(length))
    sensitivity = jnp.max(jnp.abs(reference_action - perturbed_action))
    return SignatureCausalityEvidence(
        reference_action=reference_action,
        perturbed_future_action=perturbed_action,
        maximum_future_sensitivity=sensitivity,
        tolerance=jnp.asarray(threshold),
        passed=sensitivity <= threshold,
        policy_id=policy.policy_id,
        scope="one-canonical-equal-prefix-paired-suffix-perturbation",
    )


@final
class SignaturePolicyTrainingPlan(StrictModule):
    """Differentiable training configuration for causal signature execution policies."""

    learning_rate: float = eqx.field(static=True)
    iterations: int = eqx.field(static=True)
    l2_regularization: float = eqx.field(static=True)
    temporary_impact_cost: float = eqx.field(static=True)
    permanent_impact_cost: float = eqx.field(static=True)
    inventory_risk_aversion: float = eqx.field(static=True)
    bound_penalty_weight: float = eqx.field(static=True)
    causality_tolerance: float = eqx.field(static=True)
    gradient_tolerance: float = eqx.field(static=True)
    relative_loss_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        learning_rate: float = 5.0e-2,
        iterations: int = 120,
        l2_regularization: float = 1.0e-3,
        temporary_impact_cost: float = 1.0,
        permanent_impact_cost: float = 0.0,
        inventory_risk_aversion: float = 0.0,
        bound_penalty_weight: float = 10.0,
        causality_tolerance: float = 1.0e-10,
        gradient_tolerance: float = 1.0e-3,
        relative_loss_tolerance: float = 1.0e-3,
    ) -> None:
        lr = float(learning_rate)
        l2 = float(l2_regularization)
        eta = float(temporary_impact_cost)
        gamma = float(permanent_impact_cost)
        risk = float(inventory_risk_aversion)
        penalty = float(bound_penalty_weight)
        tol = float(causality_tolerance)
        grad_tol = float(gradient_tolerance)
        rel_tol = float(relative_loss_tolerance)
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("learning_rate must be finite and strictly positive.")
        steps = positive_integer(iterations, "iterations")
        for name, val in (
            ("l2_regularization", l2),
            ("temporary_impact_cost", eta),
            ("permanent_impact_cost", gamma),
            ("inventory_risk_aversion", risk),
            ("bound_penalty_weight", penalty),
            ("causality_tolerance", tol),
            ("gradient_tolerance", grad_tol),
            ("relative_loss_tolerance", rel_tol),
        ):
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        self.learning_rate = lr
        self.iterations = steps
        self.l2_regularization = l2
        self.temporary_impact_cost = eta
        self.permanent_impact_cost = gamma
        self.inventory_risk_aversion = risk
        self.bound_penalty_weight = penalty
        self.causality_tolerance = tol
        self.gradient_tolerance = grad_tol
        self.relative_loss_tolerance = rel_tol


@final
class SignaturePolicyTrainingResult(StrictModule):
    """Trained causal signature policy paired with loss trajectory and causality audit."""

    policy: CausalSignaturePolicy
    initial_loss: Array
    final_loss: Array
    final_gradient_norm: Array
    loss_history: Array
    causality_evidence: SignatureCausalityEvidence
    training_evaluation: SignaturePolicyEvaluation
    converged: Array
    use_claim: str = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)


def _extract_streaming_signature_features(
    prepared: PreparedCausalSignaturePolicy,
    sample: SignaturePolicySampleSet,
    /,
) -> Array:
    """Compute canonical per-path causal features (streaming cell for signatures)."""
    if prepared.spec.feature_kind == "signature":
        cell = SignatureRecurrentCell(
            prepared.augmented_dimension,
            prepared.spec.depth,
            include_scalar=prepared.spec.include_scalar,
        )
        knots = jnp.arange(sample.max_knots, dtype=jnp.int32)[None, :]
        valid = knots < sample.lengths[:, None]
        augmented = jnp.concatenate((sample.times[..., None], sample.histories), axis=-1)
        batch = RecurrentBatch(augmented, valid, time=sample.times)
        recurrent = run_recurrent(cell, batch)
        return jnp.asarray(recurrent.final_output)
    logsignature = prepared.logsignature_features
    if logsignature is None:
        raise ValueError("Prepared policy has no configured feature map.")
    return jnp.stack(
        tuple(
            logsignature(
                time_augment_path(
                    sample.times[i],
                    sample.histories[i],
                    lengths=sample.lengths[i],
                )
            )
            for i in range(sample.num_paths)
        )
    )


def _build_future_perturbation(
    sample: SignaturePolicySampleSet,
    /,
) -> tuple[Array, Array, Array, int]:
    """Construct a paired equal-prefix history with a strictly perturbed suffix."""
    candidate_index = 0
    for idx in range(sample.num_paths):
        if int(sample.lengths[idx]) < sample.max_knots:
            candidate_index = idx
            break
    times = sample.times[candidate_index]
    reference = sample.histories[candidate_index]
    length = int(sample.lengths[candidate_index])
    one = jnp.asarray(1.0, dtype=reference.dtype)
    if length == sample.max_knots:
        if sample.max_knots <= 2:
            # Extend with one strictly later synthetic future knot so causality
            # is genuinely tested against an unmasked future suffix perturbation.
            step_dt = jnp.maximum(
                times[-1] - times[-2],
                jnp.asarray(1.0e-6, dtype=times.dtype),
            )
            ext_times = jnp.concatenate((times, times[-1:] + step_dt), axis=0)
            ext_ref = jnp.concatenate((reference, reference[-1:]), axis=0)
            ext_pert = jnp.concatenate((reference, reference[-1:] + one), axis=0)
            return ext_times, ext_ref, ext_pert, length
        length = sample.max_knots - 1
    perturbed = reference.at[length:].add(one)
    return times, reference, perturbed, length


def _validate_optional_target_matrix(
    value: ArrayLike | None,
    name: str,
    expected_shape: tuple[int, int],
    /,
) -> Array | None:
    if value is None:
        return None
    arr = jnp.asarray(value, dtype=jnp.float64)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")
    if not bool(jnp.all(jnp.isfinite(arr))):
        raise ValueError(f"{name} must be finite.")
    return arr


def _resolve_initial_parameters(
    prepared: PreparedCausalSignaturePolicy,
    lower: Array,
    upper: Array,
    initial_weights: ArrayLike | None,
    initial_bias: ArrayLike | None,
    /,
) -> tuple[Array, Array]:
    weight_shape = (prepared.spec.action_size, prepared.feature_size)
    action_shape = (prepared.spec.action_size,)
    if initial_weights is None:
        w0 = jnp.zeros(weight_shape, dtype=jnp.float64)
    else:
        w0 = jnp.asarray(initial_weights, dtype=jnp.float64)
        if w0.shape != weight_shape:
            raise ValueError(f"initial_weights must have shape {weight_shape}.")
    if initial_bias is None:
        b0 = 0.5 * (lower + upper)
    else:
        b0 = jnp.asarray(initial_bias, dtype=jnp.float64)
        if b0.shape != action_shape:
            raise ValueError(f"initial_bias must have shape {action_shape}.")
    return w0, b0


def _validate_training_bounds(
    prepared: PreparedCausalSignaturePolicy,
    action_lower_bounds: ArrayLike,
    action_upper_bounds: ArrayLike,
    /,
) -> tuple[Array, Array]:
    lower = jnp.asarray(action_lower_bounds, dtype=jnp.float64)
    upper = jnp.asarray(action_upper_bounds, dtype=jnp.float64)
    action_shape = (prepared.spec.action_size,)
    if lower.shape != action_shape or upper.shape != action_shape:
        raise ValueError(f"action bounds must have shape {action_shape}.")
    if not bool(jnp.all(jnp.isfinite(lower) & jnp.isfinite(upper))):
        raise ValueError("action bounds must be finite.")
    if bool(jnp.any(lower > upper)):
        raise ValueError("action lower bounds cannot exceed upper bounds.")
    return lower, upper


@checked
def train_causal_signature_policy(
    prepared: PreparedCausalSignaturePolicy,
    training_sample: SignaturePolicySampleSet,
    action_lower_bounds: ArrayLike,
    action_upper_bounds: ArrayLike,
    *,
    plan: SignaturePolicyTrainingPlan | None = None,
    policy_id: str,
    target_actions: ArrayLike | None = None,
    realized_price_changes: ArrayLike | None = None,
    objective_fn: Callable[[Array, SignaturePolicySampleSet], Array] | None = None,
    initial_weights: ArrayLike | None = None,
    initial_bias: ArrayLike | None = None,
) -> SignaturePolicyTrainingResult:
    """Train a bounded :class:`CausalSignaturePolicy` via pure-JAX gradient descent.

    Computes exact causal signature features via :class:`SignatureRecurrentCell`
    (for ``feature_kind='signature'``) or canonical time-augmented log-signatures,
    optimizes linear policy weights/bias through ``jax.lax.scan``, and audits
    strict future-suffix causality via :func:`evaluate_signature_causality`.
    """
    if training_sample.sample_role != "training":
        raise ValueError("training_sample must declare sample_role='training'.")
    if training_sample.history_dimension != prepared.spec.history_dimension:
        raise ValueError("training history dimension does not match the policy spec.")
    active_plan = SignaturePolicyTrainingPlan() if plan is None else plan
    if not isinstance(active_plan, SignaturePolicyTrainingPlan):
        raise TypeError("plan must be a SignaturePolicyTrainingPlan or None.")
    lower, upper = _validate_training_bounds(
        prepared, action_lower_bounds, action_upper_bounds
    )

    features = _extract_streaming_signature_features(prepared, training_sample).astype(
        jnp.float64
    )
    w0, b0 = _resolve_initial_parameters(
        prepared, lower, upper, initial_weights, initial_bias
    )
    expected_matrix = (training_sample.num_paths, prepared.spec.action_size)
    target_arr = _validate_optional_target_matrix(
        target_actions, "target_actions", expected_matrix
    )
    price_arr = _validate_optional_target_matrix(
        realized_price_changes, "realized_price_changes", expected_matrix
    )
    if objective_fn is None and target_arr is None and price_arr is None:
        raise ValueError(
            "Provide objective_fn, target_actions, or realized_price_changes."
        )

    eta = jnp.asarray(active_plan.temporary_impact_cost, dtype=jnp.float64)
    gamma = jnp.asarray(active_plan.permanent_impact_cost, dtype=jnp.float64)
    risk = jnp.asarray(active_plan.inventory_risk_aversion, dtype=jnp.float64)
    l2 = jnp.asarray(active_plan.l2_regularization, dtype=jnp.float64)
    bpen = jnp.asarray(active_plan.bound_penalty_weight, dtype=jnp.float64)
    lr = jnp.asarray(active_plan.learning_rate, dtype=jnp.float64)

    def _loss(params: tuple[Array, Array]) -> Array:
        weights, bias = params
        actions = features @ weights.T + bias[None, :]
        half = jnp.asarray(0.5, dtype=jnp.float64)
        if objective_fn is not None:
            core = jnp.asarray(objective_fn(actions, training_sample), dtype=jnp.float64)
        else:
            core = jnp.asarray(0.0, dtype=jnp.float64)
            if target_arr is not None:
                core = core + half * jnp.mean(
                    jnp.sum((actions - target_arr) ** 2, axis=-1)
                )
            if price_arr is not None:
                pnl = jnp.sum(
                    actions * price_arr - (eta + half * gamma) * (actions**2),
                    axis=-1,
                )
                core = (
                    core
                    - jnp.mean(pnl)
                    + half * risk * jnp.mean(jnp.sum(actions**2, axis=-1))
                )
        below = jnp.maximum(lower[None, :] - actions, jnp.asarray(0.0, dtype=jnp.float64))
        above = jnp.maximum(actions - upper[None, :], jnp.asarray(0.0, dtype=jnp.float64))
        bound_penalty = half * bpen * jnp.mean(jnp.sum(below**2 + above**2, axis=-1))
        return core + bound_penalty + half * l2 * jnp.sum(weights**2)

    value_and_grad = jax.value_and_grad(_loss)
    _, (init_gw, init_gb) = value_and_grad((w0, b0))
    init_grad_norm = jnp.sqrt(jnp.sum(init_gw**2) + jnp.sum(init_gb**2))

    def _step(
        carry: tuple[Array, Array],
        _: Array,
    ) -> tuple[tuple[Array, Array], Array]:
        loss_val, (gw, gb) = value_and_grad(carry)
        w, b = carry
        return (w - lr * gw, b - lr * gb), loss_val

    (w_final, b_final), history = jax.lax.scan(
        _step,
        (w0, b0),
        jnp.arange(active_plan.iterations, dtype=jnp.int32),
    )
    final_loss, (final_gw, final_gb) = value_and_grad((w_final, b_final))
    final_grad_norm = jnp.sqrt(jnp.sum(final_gw**2) + jnp.sum(final_gb**2))
    policy = CausalSignaturePolicy(
        prepared,
        w_final,
        b_final,
        lower,
        upper,
        training_sample=training_sample,
        policy_id=policy_id,
    )
    training_eval = evaluate_causal_signature_policy(policy, training_sample)
    c_times, c_ref, c_pert, c_len = _build_future_perturbation(training_sample)
    causality = evaluate_signature_causality(
        policy,
        c_times,
        c_ref,
        c_pert,
        c_len,
        tolerance=active_plan.causality_tolerance,
    )
    step_rel_change = jnp.abs(history[-1] - final_loss) / jnp.maximum(
        jnp.abs(final_loss), jnp.asarray(1.0, dtype=jnp.float64)
    )
    grad_tol = jnp.asarray(active_plan.gradient_tolerance, dtype=jnp.float64)
    rel_tol = jnp.asarray(active_plan.relative_loss_tolerance, dtype=jnp.float64)
    eps = jnp.asarray(1.0e-12, dtype=jnp.float64)
    monotone_progress = (final_loss <= history[0] + eps) & (
        final_loss <= history[-1] + eps
    )
    stopped = (final_grad_norm <= grad_tol) | (
        (step_rel_change <= rel_tol)
        & (final_grad_norm <= jnp.asarray(0.5, dtype=jnp.float64) * init_grad_norm)
    )
    converged = (
        jnp.isfinite(final_loss)
        & jnp.isfinite(final_grad_norm)
        & jnp.all(jnp.isfinite(history))
        & monotone_progress
        & stopped
        & causality.passed
    )
    return SignaturePolicyTrainingResult(
        policy=policy,
        initial_loss=history[0],
        final_loss=final_loss,
        final_gradient_norm=final_grad_norm,
        loss_history=history,
        causality_evidence=causality,
        training_evaluation=training_eval,
        converged=converged,
        use_claim="technical-candidate-training-only",
        live_trading=False,
        trade_emission=False,
    )


__all__ = [
    "CausalSignaturePolicy",
    "CausalSignaturePolicySpec",
    "PolicySampleRole",
    "PreparedCausalSignaturePolicy",
    "SignatureCausalityEvidence",
    "SignatureFeatureKind",
    "SignaturePolicyEvaluation",
    "SignaturePolicySampleSet",
    "SignaturePolicyTrainingPlan",
    "SignaturePolicyTrainingResult",
    "evaluate_causal_signature_policy",
    "evaluate_signature_causality",
    "prepare_causal_signature_policy",
    "train_causal_signature_policy",
]
