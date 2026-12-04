#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax.numpy as jnp
import pytest

from phydrax.finance.execution._evaluation import (
    ClosedLoopFillImpactModel,
    evaluate_closed_loop_signature_policy,
    ExecutionPolicyEvaluationPlan,
)
from phydrax.finance.execution._signature_policy import (
    CausalSignaturePolicy,
    CausalSignaturePolicySpec,
    evaluate_causal_signature_policy,
    evaluate_signature_causality,
    prepare_causal_signature_policy,
    SignaturePolicySampleSet,
    SignaturePolicyTrainingPlan,
    train_causal_signature_policy,
)


def _training_sample() -> Any:
    return SignaturePolicySampleSet(
        jnp.asarray([0.0, 1.0, 2.0]),
        jnp.asarray([[[0.0], [1.0], [99.0]]]),
        jnp.asarray([2]),
        realization_ids=("train-path",),
        independence_labels=jnp.asarray([0]),
        sample_role="training",
        dataset_id="train",
    )


def _policy() -> Any:
    spec = CausalSignaturePolicySpec(
        history_dimension=1,
        action_size=1,
        depth=1,
        feature_kind="signature",
        include_scalar=True,
        spec_id="causal-linear",
    )
    prepared = prepare_causal_signature_policy(spec)
    return CausalSignaturePolicy(
        prepared,
        jnp.asarray([[0.0, 0.0, 1.0]]),
        jnp.asarray([0.0]),
        jnp.asarray([-10.0]),
        jnp.asarray([10.0]),
        training_sample=_training_sample(),
        policy_id="signature-policy",
    )


def test_signature_action_is_invariant_to_future_padding_but_uses_past_marks() -> None:
    policy = _policy()
    times = jnp.asarray([0.0, 1.0, 2.0])
    reference = jnp.asarray([[0.0], [1.0], [100.0]])
    perturbed_future = jnp.asarray([[0.0], [1.0], [-500.0]])
    evidence = evaluate_signature_causality(policy, times, reference, perturbed_future, 2)

    assert bool(evidence.passed)
    assert evidence.maximum_future_sensitivity == 0.0
    changed_past = jnp.asarray([[0.0], [2.0], [-500.0]])
    assert policy.action(times, changed_past, jnp.asarray(2))[0] == 2.0
    assert policy.action(times, reference, jnp.asarray(2))[0] == 1.0


def test_holdout_paths_and_independence_labels_must_be_disjoint_from_training() -> None:
    policy = _policy()
    holdout = SignaturePolicySampleSet(
        jnp.asarray([0.0, 1.0, 2.0]),
        jnp.asarray([[[0.0], [0.5], [7.0]]]),
        jnp.asarray([2]),
        realization_ids=("holdout-path",),
        independence_labels=jnp.asarray([1]),
        sample_role="holdout",
        dataset_id="holdout",
    )
    evaluation = evaluate_causal_signature_policy(policy, holdout)
    assert evaluation.independent_of_training
    assert bool(evaluation.valid)

    overlapping = SignaturePolicySampleSet(
        holdout.times,
        holdout.histories,
        holdout.lengths,
        realization_ids=("holdout-path-2",),
        independence_labels=jnp.asarray([0]),
        sample_role="holdout",
        dataset_id="overlap",
    )
    with pytest.raises(ValueError, match="independence labels"):
        evaluate_causal_signature_policy(policy, overlapping)


def test_train_causal_signature_policy_and_closed_loop_holdout_evaluation() -> None:
    spec = CausalSignaturePolicySpec(
        history_dimension=2,
        action_size=1,
        depth=2,
        feature_kind="signature",
        include_scalar=True,
        spec_id="ws8b-train",
    )
    prepared = prepare_causal_signature_policy(spec)
    times = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
    train_histories = jnp.stack(
        [
            jnp.stack([jnp.linspace(0.0, 0.4, 5), jnp.linspace(0.0, -0.2, 5)], axis=-1),
            jnp.stack([jnp.linspace(0.0, -0.3, 5), jnp.linspace(0.0, 0.3, 5)], axis=-1),
            jnp.stack([jnp.linspace(0.0, 0.2, 5), jnp.linspace(0.0, 0.1, 5)], axis=-1),
            jnp.stack([jnp.linspace(0.0, -0.1, 5), jnp.linspace(0.0, -0.3, 5)], axis=-1),
        ],
        axis=0,
    )
    training = SignaturePolicySampleSet(
        times,
        train_histories,
        jnp.asarray([4, 4, 4, 4], dtype=jnp.int32),
        realization_ids=("tr-0", "tr-1", "tr-2", "tr-3"),
        independence_labels=jnp.asarray([0, 1, 2, 3], dtype=jnp.int32),
        sample_role="training",
        dataset_id="train-ws8b",
    )
    targets = jnp.asarray([[0.5], [-0.4], [0.2], [-0.1]], dtype=jnp.float64)
    trained = train_causal_signature_policy(
        prepared,
        training,
        jnp.asarray([-1.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        plan=SignaturePolicyTrainingPlan(learning_rate=0.1, iterations=120),
        policy_id="trained-ws8b",
        target_actions=targets,
    )
    assert bool(trained.converged)
    assert bool(trained.causality_evidence.passed)
    assert float(trained.final_loss) < float(trained.initial_loss)
    assert not trained.live_trading

    holdout = SignaturePolicySampleSet(
        times,
        train_histories[:2] * 0.9,
        jnp.asarray([4, 4], dtype=jnp.int32),
        realization_ids=("ho-0", "ho-1"),
        independence_labels=jnp.asarray([10, 11], dtype=jnp.int32),
        sample_role="holdout",
        dataset_id="holdout-ws8b",
    )
    closed_loop = evaluate_closed_loop_signature_policy(
        trained.policy,
        holdout,
        jnp.asarray([100.0, 100.0], dtype=jnp.float64),
        jnp.asarray([101.0, 99.0], dtype=jnp.float64),
        ClosedLoopFillImpactModel(
            temporary_impact=1.0e-3,
            permanent_impact=2.0e-4,
            fee_rate=1.0e-4,
        ),
        ExecutionPolicyEvaluationPlan(
            replay_tolerance=1.0e-9,
            evaluation_id="closed-loop-ws8b",
        ),
    )
    assert bool(closed_loop.successful)
    assert not closed_loop.live_trading
    assert jnp.all(jnp.isfinite(closed_loop.net_pnl))

    with pytest.raises(ValueError, match="training"):
        train_causal_signature_policy(
            prepared,
            holdout,
            jnp.asarray([-1.0], dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
            policy_id="refuse-holdout-train",
            target_actions=targets[:2],
        )


def test_closed_loop_impact_cost_is_nonnegative_and_prevents_self_pumped_profit() -> None:
    policy = _policy()
    holdout = SignaturePolicySampleSet(
        jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float64),
        jnp.asarray([[[0.0], [5.0], [9.0]], [[0.0], [-4.0], [1.0]]], dtype=jnp.float64),
        jnp.asarray([2, 2], dtype=jnp.int32),
        realization_ids=("ho-pos", "ho-neg"),
        independence_labels=jnp.asarray([10, 11], dtype=jnp.int32),
        sample_role="holdout",
        dataset_id="holdout-no-free-money",
    )
    # Regime where gamma >> 2 * eta: must NEVER yield negative impact cost or free profit.
    eta = 1.0e-4
    gamma = 1.0
    fee = 2.0e-4
    flat_marks = jnp.asarray([100.0, 100.0], dtype=jnp.float64)
    result = evaluate_closed_loop_signature_policy(
        policy,
        holdout,
        flat_marks,
        flat_marks,
        ClosedLoopFillImpactModel(
            temporary_impact=eta,
            permanent_impact=gamma,
            fee_rate=fee,
        ),
        ExecutionPolicyEvaluationPlan(
            replay_tolerance=1.0e-9,
            evaluation_id="no-free-money-audit",
        ),
    )
    assert bool(result.successful)
    assert result.live_trading is False
    assert result.trade_emission is False
    quantities = result.executed_quantities
    expected_impact = (eta + 0.5 * gamma) * (quantities**2)
    assert bool(jnp.all(result.impact_cost > 0.0))
    assert bool(jnp.allclose(result.impact_cost, expected_impact, rtol=1.0e-12))
    assert bool(
        jnp.allclose(
            result.net_pnl,
            result.gross_pnl - result.impact_cost - result.fee_cost,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
    )
    # Flat marks with nonzero trades must strictly lose impact + fees (zero free money).
    assert bool(jnp.all(result.net_pnl < 0.0))


def test_signature_causality_audit_rejects_vacuous_suffix_and_handles_two_knot_training() -> (
    None
):
    policy = _policy()
    times_2 = jnp.asarray([0.0, 1.0], dtype=jnp.float64)
    hist_2 = jnp.asarray([[0.0], [1.0]], dtype=jnp.float64)
    with pytest.raises(ValueError, match="suffix"):
        evaluate_signature_causality(policy, times_2, hist_2, hist_2, 2)

    times_3 = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float64)
    hist_3 = jnp.asarray([[0.0], [1.0], [3.0]], dtype=jnp.float64)
    with pytest.raises(ValueError, match="strictly differ"):
        evaluate_signature_causality(policy, times_3, hist_3, hist_3, 2)

    # Training on a max_knots == 2 sample extends with a synthetic future knot and audits cleanly.
    spec = CausalSignaturePolicySpec(
        history_dimension=1,
        action_size=1,
        depth=1,
        feature_kind="signature",
        include_scalar=True,
        spec_id="two-knot-spec",
    )
    prepared = prepare_causal_signature_policy(spec)
    two_knot_sample = SignaturePolicySampleSet(
        times_2,
        jnp.asarray([[[0.0], [1.0]], [[0.0], [-1.0]]], dtype=jnp.float64),
        jnp.asarray([2, 2], dtype=jnp.int32),
        realization_ids=("k2-0", "k2-1"),
        independence_labels=jnp.asarray([0, 1], dtype=jnp.int32),
        sample_role="training",
        dataset_id="two-knot-train",
    )
    trained = train_causal_signature_policy(
        prepared,
        two_knot_sample,
        jnp.asarray([-2.0], dtype=jnp.float64),
        jnp.asarray([2.0], dtype=jnp.float64),
        plan=SignaturePolicyTrainingPlan(learning_rate=0.1, iterations=120),
        policy_id="two-knot-policy",
        target_actions=jnp.asarray([[0.5], [-0.5]], dtype=jnp.float64),
    )
    assert bool(trained.converged)
    assert bool(trained.causality_evidence.passed)
    assert trained.trade_emission is False


def test_signature_training_convergence_requires_gradient_and_matches_impact_convention() -> (
    None
):
    spec = CausalSignaturePolicySpec(
        history_dimension=1,
        action_size=1,
        depth=1,
        feature_kind="signature",
        include_scalar=True,
        spec_id="conv-spec",
    )
    prepared = prepare_causal_signature_policy(spec)
    sample = SignaturePolicySampleSet(
        jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64),
        jnp.asarray([[[0.0], [0.0], [0.0]], [[0.0], [0.0], [0.0]]], dtype=jnp.float64),
        jnp.asarray([2, 2], dtype=jnp.int32),
        realization_ids=("c0", "c1"),
        independence_labels=jnp.asarray([0, 1], dtype=jnp.int32),
        sample_role="training",
        dataset_id="conv-train",
    )
    # Under-trained run must report converged=False even though final_loss < initial_loss.
    undertrained = train_causal_signature_policy(
        prepared,
        sample,
        jnp.asarray([-5.0], dtype=jnp.float64),
        jnp.asarray([5.0], dtype=jnp.float64),
        plan=SignaturePolicyTrainingPlan(learning_rate=1.0e-4, iterations=2),
        policy_id="undertrained",
        target_actions=jnp.asarray([[1.0], [1.0]], dtype=jnp.float64),
    )
    assert float(undertrained.final_loss) < float(undertrained.initial_loss)
    assert not bool(undertrained.converged)

    # Price-change objective must match (eta + 0.5 * gamma) * a^2 => a* = dP / (2*(eta + 0.5*gamma)).
    eta = 0.25
    gamma = 1.5
    dp = 2.0
    trained_pnl = train_causal_signature_policy(
        prepared,
        sample,
        jnp.asarray([-5.0], dtype=jnp.float64),
        jnp.asarray([5.0], dtype=jnp.float64),
        plan=SignaturePolicyTrainingPlan(
            learning_rate=0.1,
            iterations=200,
            l2_regularization=0.0,
            temporary_impact_cost=eta,
            permanent_impact_cost=gamma,
            inventory_risk_aversion=0.0,
            gradient_tolerance=1.0e-6,
        ),
        policy_id="aligned-impact-convention",
        realized_price_changes=jnp.asarray([[dp], [dp]], dtype=jnp.float64),
    )
    assert bool(trained_pnl.converged)
    expected_action = dp / (2.0 * (eta + 0.5 * gamma))
    assert bool(
        jnp.allclose(
            trained_pnl.training_evaluation.actions,
            expected_action,
            rtol=1.0e-5,
            atol=1.0e-5,
        )
    )
