#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax.algebraic import SparsePolynomialSystem
from phydrax.combinatorial import CombinatorialStatus
from phydrax.finance.arbitrage import (
    bind_multi_marginal_martingale_transport,
    bind_option_marginals_to_martingale_bridge,
    bind_option_marginals_to_martingale_transport,
    decompose_pricing_graph_hodge,
    extract_capacitated_graph_arbitrage,
    extract_option_marginal_bl,
    MomentArbitrageProblem,
    NumeraireOptionMarginal,
    option_marginal_convex_order,
    OptionCallSlice,
    RelativePricingGraph,
    solve_finance_martingale_bridge,
    solve_finance_martingale_transport,
    solve_multi_marginal_martingale_transport,
    solve_sos_model_free_bounds,
    validate_martingale_bridge_paths,
)
from phydrax.finance.core import FinanceEvidenceBinding, PhysicalLaw, PricingLaw
from phydrax.optim import ClarabelInteriorPoint, ConvexSolvePolicy
from phydrax.optim.polynomial import PolynomialRelaxationResources
from phydrax.stochastic import CallableTransitionKernel, StateSpaceStepContext
from phydrax.transport import MartingaleTransportStatus, PrecomputedCost
from phydrax.transport.dynamic import MartingaleSchrodingerBridgeSolver


def _pricing_law(numeraire_id: str = "unit-numeraire") -> PricingLaw:
    return PricingLaw(
        "synthetic-q",
        "synthetic risk-neutral law",
        "synthetic-factors",
        "synthetic-filtration",
        "risk-neutral",
        numeraire_id,
        "synthetic-collateral",
    )


def _physical_law() -> PhysicalLaw:
    return PhysicalLaw(
        "synthetic-p",
        "synthetic physical law",
        "synthetic-factors",
        "synthetic-filtration",
    )


def _evidence(*, complete: bool = True) -> FinanceEvidenceBinding:
    if complete:
        return FinanceEvidenceBinding(
            ("data-1",),
            ("model-1",),
            ("num-1",),
            ("use-1",),
        )
    return FinanceEvidenceBinding(("data-1",), ("model-1",), ("num-1",), ())


def _marginal(
    values: list[float],
    probabilities: list[float],
    maturity: float,
    *,
    discount: float = 1.0,
    law: PricingLaw | None = None,
) -> NumeraireOptionMarginal:
    numeraire = jnp.full((len(values),), 1.0 / discount, dtype=jnp.float64)
    return NumeraireOptionMarginal(
        jnp.asarray(values, dtype=jnp.float64),
        jnp.asarray(probabilities, dtype=jnp.float64),
        numeraire,
        discount,
        _pricing_law() if law is None else law,
        maturity=maturity,
        asset_id="asset-a",
        currency_code="XXX",
        market_snapshot_id=f"snap-{maturity}",
        option_evidence_id=f"opt-{maturity}",
    )


def _matrix_kernel(
    support: list[float], matrix: list[list[float]]
) -> CallableTransitionKernel:
    support_values = jnp.asarray(support, dtype=jnp.float64)
    probabilities = jnp.asarray(matrix, dtype=jnp.float64)

    def _index(state: Array) -> Array:
        coord = jnp.asarray(state, dtype=jnp.float64).reshape((-1,))[0]
        return jnp.argmin(jnp.abs(support_values - coord)).astype(jnp.int32)

    def sample(
        key: jax.Array, state: Array, _t0: Array, _t1: Array, _context: object
    ) -> Array:
        row = _index(state)
        drawn = jr.categorical(key, jnp.log(probabilities[row]))
        return support_values[drawn : drawn + 1]

    def log_prob(
        next_state: Array, state: Array, _t0: Array, _t1: Array, _context: object
    ) -> Array:
        row = _index(state)
        col = _index(next_state)
        value = probabilities[row, col]
        return jnp.where(value > 0.0, jnp.log(value), -jnp.inf)

    return CallableTransitionKernel(
        sample,
        state_shape=(1,),
        process_id="synthetic-reference-chain",
        approximation_id="exact-matrix",
        log_prob_fn=log_prob,
    )


# ---------------------------------------------------------------------------
# 1. Breeden-Litzenberger Marginal Extraction
# ---------------------------------------------------------------------------


def test_extract_option_marginal_bl_recovers_exact_discrete_distribution() -> None:
    strikes = jnp.asarray([70.0, 90.0, 100.0, 115.0, 140.0], dtype=jnp.float64)
    true_probs = jnp.asarray([0.10, 0.20, 0.35, 0.25, 0.10], dtype=jnp.float64)
    forward = float(jnp.sum(strikes * true_probs))
    discount = 0.94
    undiscounted_calls = jnp.sum(
        true_probs[:, None] * jnp.maximum(strikes[:, None] - strikes[None, :], 0.0),
        axis=0,
    )
    option_slice = OptionCallSlice(
        strikes,
        discount * undiscounted_calls,
        forward,
        discount,
        maturity=1.5,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="snap-1",
    )

    marginal = extract_option_marginal_bl(
        option_slice,
        _pricing_law("unit-numeraire"),
        option_evidence_id="bl-exact",
    )

    np.testing.assert_allclose(marginal.probabilities, true_probs, atol=1e-12)
    np.testing.assert_allclose(marginal.asset_values[:, 0], strikes, atol=1e-12)
    discounted_mean = float(
        jnp.sum(marginal.probabilities * marginal.martingale_coordinates[:, 0])
    )
    np.testing.assert_allclose(discounted_mean, discount * forward, atol=1e-11)


def test_extract_option_marginal_bl_refuses_arbitrage_and_repairs_within_spread() -> None:
    strikes = jnp.asarray([80.0, 100.0, 120.0], dtype=jnp.float64)
    true_probs = jnp.asarray([0.25, 0.50, 0.25], dtype=jnp.float64)
    forward = 100.0
    discount = 1.0
    clean_calls = jnp.sum(
        true_probs[:, None] * jnp.maximum(strikes[:, None] - strikes[None, :], 0.0),
        axis=0,
    )
    # Perturb middle call upward past the linear interpolation -> butterfly violation.
    corrupted_calls = clean_calls + jnp.asarray([0.0, 6.0, 0.0], dtype=jnp.float64)
    corrupted_slice = OptionCallSlice(
        strikes,
        corrupted_calls,
        forward,
        discount,
        maturity=1.0,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="snap-bad",
    )
    law = _pricing_law("unit-numeraire")

    with pytest.raises(ValueError, match="Breeden-Litzenberger"):
        extract_option_marginal_bl(corrupted_slice, law, option_evidence_id="bl-bad")

    # Small butterfly perturbation repaired inside bid-ask half-spread via QP projection.
    mild_calls = clean_calls + jnp.asarray([0.0, 5.2, 0.0], dtype=jnp.float64)
    mild_slice = OptionCallSlice(
        strikes,
        mild_calls,
        forward,
        discount,
        maturity=1.0,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="snap-mild",
    )
    repaired = extract_option_marginal_bl(
        mild_slice,
        law,
        option_evidence_id="bl-repaired",
        bid_ask_half_spread=0.5,
    )
    assert bool(jnp.all(repaired.probabilities >= 0.0))
    np.testing.assert_allclose(jnp.sum(repaired.probabilities), 1.0, atol=1e-9)

    # Too-tight half-spread cannot cure the severe violation -> fail closed.
    with pytest.raises(ValueError, match="bid-ask"):
        extract_option_marginal_bl(
            corrupted_slice,
            law,
            option_evidence_id="bl-tight",
            bid_ask_half_spread=0.1,
        )

    # Mismatched numeraire and wrong law type refuse explicitly.
    with pytest.raises(ValueError, match="numeraire_id"):
        extract_option_marginal_bl(
            corrupted_slice,
            _pricing_law("other-numeraire"),
            option_evidence_id="bl-mismatch",
        )
    with pytest.raises(TypeError):
        extract_option_marginal_bl(
            corrupted_slice,
            _physical_law(),  # ty: ignore[invalid-argument-type]
            option_evidence_id="bl-physical",
        )


# ---------------------------------------------------------------------------
# 2. Multi-Marginal MOT (Path-Dependent & Chained)
# ---------------------------------------------------------------------------


def test_multi_marginal_mot_realized_variance_matches_exact_martingale_identity() -> None:
    m0 = _marginal([-1.0, 1.0], [0.5, 0.5], 1.0)
    m1 = _marginal([-2.0, 0.0, 2.0], [0.25, 0.5, 0.25], 2.0)
    m2 = _marginal([-3.0, -1.0, 1.0, 3.0], [0.125, 0.375, 0.375, 0.125], 3.0)
    x0 = m0.martingale_coordinates[:, 0]
    x1 = m1.martingale_coordinates[:, 0]
    x2 = m2.martingale_coordinates[:, 0]
    rv_payoff = (x1[None, :, None] - x0[:, None, None]) ** 2 + (
        x2[None, None, :] - x1[None, :, None]
    ) ** 2

    lower_prob = bind_multi_marginal_martingale_transport(
        (m0, m1, m2), payoff=rv_payoff, bound_kind="lower"
    )
    upper_prob = bind_multi_marginal_martingale_transport(
        (m0, m1, m2), payoff=rv_payoff, bound_kind="upper"
    )
    lower_res = solve_multi_marginal_martingale_transport(lower_prob, _evidence())
    upper_res = solve_multi_marginal_martingale_transport(upper_prob, _evidence())

    # Exact model-free identity: E[(X1 - X0)^2 + (X2 - X1)^2] = E[X2^2] - E[X0^2] = 3 - 1 = 2.
    assert lower_res.candidate_only is True
    assert upper_res.candidate_only is True
    assert bool(lower_res.accepted)
    assert bool(upper_res.accepted)
    np.testing.assert_allclose(lower_res.primal_objective, 2.0, atol=1e-6)
    np.testing.assert_allclose(upper_res.primal_objective, 2.0, atol=1e-6)
    np.testing.assert_allclose(lower_res.semi_static_hedge.dual_value, 2.0, atol=1e-6)
    np.testing.assert_allclose(upper_res.semi_static_hedge.dual_value, 2.0, atol=1e-6)
    assert float(lower_res.max_marginal_residual) <= 1e-7
    assert float(lower_res.max_martingale_defect) <= 1e-7
    assert float(upper_res.max_marginal_residual) <= 1e-7
    assert float(upper_res.max_martingale_defect) <= 1e-7


def test_multi_marginal_mot_path_lookback_bounds_and_semi_static_hedge_replay() -> None:
    # Strictly nested convex-order marginals with genuine interior slack.
    m0 = _marginal([-1.0, 0.0, 1.0], [0.20, 0.60, 0.20], 1.0)
    m1 = _marginal([-2.0, 0.0, 2.0], [0.25, 0.50, 0.25], 2.0)
    m2 = _marginal([-3.0, -1.0, 1.0, 3.0], [0.20, 0.30, 0.30, 0.20], 3.0)
    x0 = m0.martingale_coordinates[:, 0]
    x1 = m1.martingale_coordinates[:, 0]
    x2 = m2.martingale_coordinates[:, 0]
    lookback = jnp.maximum(
        jnp.maximum(x0[:, None, None], x1[None, :, None]),
        x2[None, None, :],
    )

    lower_res = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m0, m1, m2), payoff=lookback, bound_kind="lower"
        ),
        _evidence(),
    )
    upper_res = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m0, m1, m2), payoff=lookback, bound_kind="upper"
        ),
        _evidence(),
    )

    assert bool(lower_res.accepted)
    assert bool(upper_res.accepted)
    assert float(lower_res.primal_objective) < float(upper_res.primal_objective) - 1e-2

    # Independent replay of multi-maturity subhedge and superhedge on every path.
    lo_dual = lower_res.semi_static_hedge
    lo_hedge = (
        lo_dual.static_potentials[0][:, None, None]
        + lo_dual.static_potentials[1][None, :, None]
        + lo_dual.static_potentials[2][None, None, :]
        + lo_dual.dynamic_holdings[0][:, None, None, 0]
        * (x1[None, :, None] - x0[:, None, None])
        + lo_dual.dynamic_holdings[1][:, :, None, 0]
        * (x2[None, None, :] - x1[None, :, None])
    )
    assert float(jnp.max(lo_hedge - lookback)) <= 1e-6

    up_dual = upper_res.semi_static_hedge
    up_hedge = (
        up_dual.static_potentials[0][:, None, None]
        + up_dual.static_potentials[1][None, :, None]
        + up_dual.static_potentials[2][None, None, :]
        + up_dual.dynamic_holdings[0][:, None, None, 0]
        * (x1[None, :, None] - x0[:, None, None])
        + up_dual.dynamic_holdings[1][:, :, None, 0]
        * (x2[None, None, :] - x1[None, :, None])
    )
    assert float(jnp.max(lookback - up_hedge)) <= 1e-6

    # Chained step-cost formulation agrees with path formulation for additive payoffs.
    step0 = jnp.abs(x1[None, :] - x0[:, None])
    step1 = jnp.abs(x2[None, :] - x1[:, None])
    additive = step0[:, :, None] + step1[None, :, :]
    path_add = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m0, m1, m2), payoff=additive, bound_kind="upper"
        ),
        _evidence(),
    )
    chained_add = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m0, m1, m2), step_costs=(step0, step1), bound_kind="upper"
        ),
        _evidence(),
    )
    assert bool(chained_add.accepted)
    np.testing.assert_allclose(
        chained_add.primal_objective, path_add.primal_objective, atol=1e-5
    )
    np.testing.assert_allclose(
        chained_add.semi_static_hedge.dual_value,
        chained_add.primal_objective,
        atol=1e-5,
    )


def test_multi_marginal_mot_refuses_convex_order_violation_and_incomplete_evidence() -> (
    None
):
    m0 = _marginal([-1.0, 1.0], [0.5, 0.5], 1.0)
    m1 = _marginal([-3.0, -1.0, 1.0, 3.0], [0.125, 0.375, 0.375, 0.125], 2.0)
    m2 = _marginal([-2.0, 0.0, 2.0], [0.25, 0.5, 0.25], 3.0)
    # m1 -> m2 violates convex order (variance decreases from 3 to 2).
    bad_prob = bind_multi_marginal_martingale_transport(
        (m0, m1, m2),
        payoff=jnp.zeros((2, 4, 3), dtype=jnp.float64),
        bound_kind="lower",
    )
    bad_res = solve_multi_marginal_martingale_transport(bad_prob, _evidence())
    assert not bool(bad_res.accepted)
    assert not bool(bad_res.successful)
    assert bad_res.optimizer_result is None
    assert int(bad_res.status) == int(MartingaleTransportStatus.CONVEX_ORDER_VIOLATION)

    # Incomplete evidence fails closed even on a feasible problem.
    valid_m1 = _marginal([-2.0, 0.0, 2.0], [0.25, 0.5, 0.25], 2.0)
    valid_prob = bind_multi_marginal_martingale_transport(
        (m0, valid_m1),
        payoff=jnp.zeros((2, 3), dtype=jnp.float64),
        bound_kind="lower",
    )
    incomplete_res = solve_multi_marginal_martingale_transport(
        valid_prob, _evidence(complete=False)
    )
    assert bool(incomplete_res.successful)
    assert not bool(incomplete_res.accepted)

    # Explicit resource budget refusal.
    with pytest.raises(ValueError, match="max_path_entries"):
        bind_multi_marginal_martingale_transport(
            (m0, m1, m2),
            payoff=jnp.zeros((2, 4, 3), dtype=jnp.float64),
            max_path_entries=10,
        )


# ---------------------------------------------------------------------------
# 3. Multi-Marginal Martingale Schrodinger Bridge (2-marginal & M >= 3)
# ---------------------------------------------------------------------------


def test_martingale_bridge_preserves_two_marginal_and_chains_three_marginals() -> None:
    support = [-2.0, 0.0, 2.0]
    m0 = _marginal(support, [0.10, 0.80, 0.10], 0.0)
    m1 = _marginal(support, [0.20, 0.60, 0.20], 1.0)
    m2 = _marginal(support, [0.35, 0.30, 0.35], 2.0)
    kernel = _matrix_kernel(
        support,
        [[0.70, 0.20, 0.10], [0.20, 0.60, 0.20], [0.10, 0.20, 0.70]],
    )
    context = StateSpaceStepContext.empty()
    solver = MartingaleSchrodingerBridgeSolver(
        max_iterations=25,
        moment_iterations=20,
        tolerance=1e-5,
        max_path_entries=64,
    )

    # 2-marginal behavior preserved.
    prob2 = bind_option_marginals_to_martingale_bridge(
        (m0, m1), jnp.asarray([0.0, 1.0]), kernel, context, constraint_tolerance=1e-5
    )
    assert len(prob2.segment_bridges) == 1
    res2_unvalidated = solve_finance_martingale_bridge(
        prob2, solver, _evidence(), independent_validation=None
    )
    assert bool(res2_unvalidated.bridge_result.successful)
    assert not bool(res2_unvalidated.accepted)

    # 3-marginal chained MSB matches ALL three marginals and martingality at every step.
    prob3 = bind_option_marginals_to_martingale_bridge(
        (m0, m1, m2),
        jnp.asarray([0.0, 1.0, 2.0]),
        kernel,
        context,
        constraint_tolerance=1e-5,
    )
    assert len(prob3.segment_bridges) == 2
    res3_unvalidated = solve_finance_martingale_bridge(
        prob3, solver, _evidence(), independent_validation=None
    )
    assert res3_unvalidated.candidate_only is True
    assert len(res3_unvalidated.segment_results) == 2
    assert bool(res3_unvalidated.bridge_result.successful)
    assert not bool(res3_unvalidated.accepted)
    np.testing.assert_allclose(
        res3_unvalidated.bridge_result.marginal_probabilities[0],
        m0.probabilities,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        res3_unvalidated.bridge_result.marginal_probabilities[1],
        m1.probabilities,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        res3_unvalidated.bridge_result.marginal_probabilities[2],
        m2.probabilities,
        atol=1e-5,
    )
    assert float(res3_unvalidated.bridge_result.diagnostics.martingale_defect) <= 1e-5

    # Independent path validation checks intermediate marginal m1 as well as endpoints.
    path_probs = np.asarray(res3_unvalidated.bridge_result.path_probabilities)
    path_indices = np.asarray(res3_unvalidated.bridge_result.path_state_indices)
    counts = np.rint(path_probs * 100_000).astype(np.int32)
    exact_paths = np.repeat(path_indices, counts, axis=0)
    validation = validate_martingale_bridge_paths(
        prob3,
        exact_paths,
        validation_id="val-3m",
        independence_id="independent-draw",
        training_independence_id="training-draw",
        tolerance=1e-3,
    )
    assert bool(validation.valid)
    res3_accepted = solve_finance_martingale_bridge(
        prob3, solver, _evidence(), independent_validation=validation
    )
    assert bool(res3_accepted.accepted)

    # Corrupted intermediate node fails validation even if endpoints match.
    corrupted = exact_paths.copy()
    corrupted[:, 1] = 1
    bad_val = validate_martingale_bridge_paths(
        prob3,
        corrupted,
        validation_id="val-bad-mid",
        independence_id="independent-draw",
        training_independence_id="training-draw",
        tolerance=1e-3,
    )
    assert not bool(bad_val.valid)


# ---------------------------------------------------------------------------
# 4. Lasserre Moment-SOS Multi-Asset Model-Free Bounds
# ---------------------------------------------------------------------------


def test_sos_cross_moment_bounds_and_quote_arbitrage_witness() -> None:
    pytest.importorskip("clarabel")
    payoff = SparsePolynomialSystem.from_coo(
        ("A", "B"),
        ("cross_moment",),
        (0,),
        ((1, 1),),
        jnp.asarray([1.0], dtype=jnp.float64),
    )
    # Observed marginal moments: E[A]=0, E[B]=0, E[A^2]=1, E[B^2]=1.
    moments = SparsePolynomialSystem.from_coo(
        ("A", "B"),
        ("EA", "EB", "EA2", "EB2"),
        (0, 1, 2, 3),
        ((1, 0), (0, 1), (2, 0), (0, 2)),
        jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64),
    )
    problem = MomentArbitrageProblem(
        payoff,
        _pricing_law(),
        moment_polynomials=moments,
        moment_values=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=jnp.float64),
        support_lower=jnp.asarray([-2.0, -2.0], dtype=jnp.float64),
        support_upper=jnp.asarray([2.0, 2.0], dtype=jnp.float64),
        relaxation_order=1,
    )

    within = solve_sos_model_free_bounds(problem, _evidence(), market_quote=0.25)
    assert within.candidate_only is True
    assert bool(within.accepted)
    assert bool(within.lower_dual.accepted)
    assert bool(within.upper_dual.accepted)
    assert bool(within.lower_flatness.available)
    np.testing.assert_allclose(within.lower_bound, -1.0, atol=1e-5)
    np.testing.assert_allclose(within.upper_bound, 1.0, atol=1e-5)
    assert within.witness.quote_status == "within_bounds"
    assert not bool(within.witness.arbitrage_detected)
    np.testing.assert_allclose(within.witness.violation_magnitude, 0.0, atol=1e-12)

    # Verify dual SOS witness is globally valid on the support box [-2, 2]^2.
    grid = jnp.linspace(-2.0, 2.0, 17, dtype=jnp.float64)
    gx, gy = jnp.meshgrid(grid, grid, indexing="ij")
    pts = jnp.stack((gx.reshape((-1,)), gy.reshape((-1,))), axis=-1)
    payoff_vals = payoff.evaluate(pts)[:, 0]
    moment_vals = moments.evaluate(pts)
    sub_vals = (
        within.witness.lower_cash_weight
        + moment_vals @ within.witness.lower_moment_weights
    )
    sup_vals = (
        within.witness.upper_cash_weight
        + moment_vals @ within.witness.upper_moment_weights
    )
    assert float(jnp.min(payoff_vals - sub_vals)) >= -1e-5
    assert float(jnp.min(sup_vals - payoff_vals)) >= -1e-5

    # Quote above upper bound -> super-hedge arbitrage witness.
    high = solve_sos_model_free_bounds(problem, _evidence(), market_quote=1.35)
    assert high.witness.quote_status == "above_upper_bound"
    assert bool(high.witness.arbitrage_detected)
    np.testing.assert_allclose(high.witness.violation_magnitude, 0.35, atol=1e-5)
    np.testing.assert_allclose(high.witness.active_payoff_position, -1.0, atol=1e-12)

    # Quote below lower bound -> sub-hedge arbitrage witness.
    low = solve_sos_model_free_bounds(problem, _evidence(), market_quote=-1.20)
    assert low.witness.quote_status == "below_lower_bound"
    assert bool(low.witness.arbitrage_detected)
    np.testing.assert_allclose(low.witness.violation_magnitude, 0.20, atol=1e-5)
    np.testing.assert_allclose(low.witness.active_payoff_position, 1.0, atol=1e-12)


def test_sos_dispersion_payoff_matches_exact_analytical_bounds_at_order_two() -> None:
    pytest.importorskip("clarabel")
    # Dispersion payoff f(A, B) = (A - B)^2 = A^2 - 2 A B + B^2.
    payoff = SparsePolynomialSystem.from_coo(
        ("A", "B"),
        ("dispersion",),
        (0, 0, 0),
        ((2, 0), (1, 1), (0, 2)),
        jnp.asarray([1.0, -2.0, 1.0], dtype=jnp.float64),
    )
    # E[A]=1, Var(A)=1 -> E[A^2]=2; E[B]=1, Var(B)=0.25 -> E[B^2]=1.25.
    # Exact model-free bounds on [0, 3]^2: [0.25, 2.25].
    moments = SparsePolynomialSystem.from_coo(
        ("A", "B"),
        ("EA", "EB", "EA2", "EB2"),
        (0, 1, 2, 3),
        ((1, 0), (0, 1), (2, 0), (0, 2)),
        jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64),
    )
    problem = MomentArbitrageProblem(
        payoff,
        _pricing_law(),
        moment_polynomials=moments,
        moment_values=jnp.asarray([1.0, 1.0, 2.0, 1.25], dtype=jnp.float64),
        support_lower=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        support_upper=jnp.asarray([3.0, 3.0], dtype=jnp.float64),
        relaxation_order=2,
    )

    result = solve_sos_model_free_bounds(problem, _evidence())
    assert bool(result.accepted)
    np.testing.assert_allclose(result.lower_bound, 0.25, atol=1e-5)
    np.testing.assert_allclose(result.upper_bound, 2.25, atol=1e-5)
    assert bool(result.lower_flatness.available)
    assert bool(result.upper_flatness.available)


def test_sos_inconsistent_moments_and_invalid_orders_fail_closed() -> None:
    pytest.importorskip("clarabel")
    payoff = SparsePolynomialSystem.from_coo(
        ("X",), ("X2",), (0,), ((2,),), jnp.asarray([1.0], dtype=jnp.float64)
    )
    moments = SparsePolynomialSystem.from_coo(
        ("X",), ("EX2",), (0,), ((2,),), jnp.asarray([1.0], dtype=jnp.float64)
    )
    # Impossible moment: E[X^2] = 5 on [-1, 1].
    inconsistent = MomentArbitrageProblem(
        payoff,
        _pricing_law(),
        moment_polynomials=moments,
        moment_values=jnp.asarray([5.0], dtype=jnp.float64),
        support_lower=jnp.asarray([-1.0], dtype=jnp.float64),
        support_upper=jnp.asarray([1.0], dtype=jnp.float64),
        relaxation_order=1,
    )
    res = solve_sos_model_free_bounds(inconsistent, _evidence(), market_quote=1.0)
    assert not bool(res.accepted)
    assert not bool(res.witness.valid)
    assert res.witness.quote_status == "unverified"
    assert bool(jnp.isnan(res.lower_bound))

    quartic = SparsePolynomialSystem.from_coo(
        ("X",), ("X4",), (0,), ((4,),), jnp.asarray([1.0], dtype=jnp.float64)
    )
    with pytest.raises(ValueError, match="relaxation_order"):
        MomentArbitrageProblem(quartic, _pricing_law(), relaxation_order=1)
    with pytest.raises(TypeError):
        MomentArbitrageProblem(
            payoff,
            _physical_law(),  # ty: ignore[invalid-argument-type]
            relaxation_order=1,
        )


# ---------------------------------------------------------------------------
# 5. Discrete Hodge Decomposition & Capacitated Graph Arbitrage
# ---------------------------------------------------------------------------


def test_hodge_decomposition_recovers_consistent_fair_values_with_zero_arbitrage() -> (
    None
):
    true_log_values = jnp.asarray([0.5, -0.2, 0.1, -0.4], dtype=jnp.float64)
    # Complete graph K_4 (6 directed edges).
    sources = jnp.asarray([0, 0, 0, 1, 1, 2], dtype=jnp.int32)
    targets = jnp.asarray([1, 2, 3, 2, 3, 3], dtype=jnp.int32)
    # Arbitrage-free ratios R_{u->v} = exp(phi_u - phi_v).
    ratios = jnp.exp(true_log_values[sources] - true_log_values[targets])
    graph = RelativePricingGraph(
        ("A0", "A1", "A2", "A3"),
        sources,
        targets,
        ratios,
        edge_capacities=jnp.full((6,), 5, dtype=jnp.int32),
    )

    hodge = decompose_pricing_graph_hodge(graph)
    assert bool(hodge.valid)
    assert len(hodge.faces) == 4
    assert float(hodge.orthogonality_residual) < 1e-12
    assert float(hodge.reconstruction_residual) < 1e-12
    assert float(hodge.nilpotency_residual) == 0.0
    assert float(hodge.coexact_energy) < 1e-24
    assert float(hodge.harmonic_energy) < 1e-24
    assert float(hodge.arbitrage_inconsistency_norm) < 1e-12
    # Recovered log fair values match true_log_values up to zero-mean gauge.
    centered_true = true_log_values - jnp.mean(true_log_values)
    np.testing.assert_allclose(hodge.log_fair_values, centered_true, atol=1e-12)

    arb = extract_capacitated_graph_arbitrage(graph)
    assert bool(arb.accepted)
    assert not bool(arb.arbitrage_detected)
    np.testing.assert_array_equal(arb.optimal_flow, np.zeros((6,), dtype=np.int32))
    np.testing.assert_allclose(arb.net_log_profit, 0.0, atol=1e-12)


def test_hodge_separates_exact_local_cycle_and_global_harmonic_orthogonally() -> None:
    # 5 vertices, 6 edges: triangle (0->1->2->0) + unfilled 4-cycle (0->2->3->4->0).
    sources = jnp.asarray([0, 1, 2, 2, 3, 4], dtype=jnp.int32)
    targets = jnp.asarray([1, 2, 0, 3, 4, 0], dtype=jnp.int32)
    phi = jnp.asarray([0.4, 0.1, -0.2, 0.3, -0.6], dtype=jnp.float64)
    exact_omega = phi[targets] - phi[sources]
    # Plant local triangular discrepancy on (0, 1, 2) and global 4-cycle friction on (2, 3, 4, 0).
    planted_local = jnp.asarray([0.12, 0.12, 0.12, 0.0, 0.0, 0.0], dtype=jnp.float64)
    planted_global = jnp.asarray([0.0, 0.0, -0.05, 0.08, 0.08, 0.08], dtype=jnp.float64)
    omega = exact_omega + planted_local + planted_global
    ratios = jnp.exp(-omega)
    graph = RelativePricingGraph(
        ("N0", "N1", "N2", "N3", "N4"),
        sources,
        targets,
        ratios,
    )

    hodge = decompose_pricing_graph_hodge(graph)
    assert bool(hodge.valid)
    assert len(hodge.faces) == 1
    assert float(hodge.orthogonality_residual) < 1e-12
    assert float(hodge.reconstruction_residual) < 1e-12
    assert float(hodge.divergence_residual) < 1e-12
    assert float(hodge.curl_residual) < 1e-12
    assert float(hodge.nilpotency_residual) == 0.0
    # All three orthogonal Hodge sectors are strictly nonzero.
    assert float(hodge.exact_energy) > 1e-3
    assert float(hodge.coexact_energy) > 1e-3
    assert float(hodge.harmonic_energy) > 1e-3
    # Pythagorean energy conservation holds to machine precision.
    total_energy = float(jnp.dot(omega, omega))
    sum_energy = float(hodge.exact_energy + hodge.coexact_energy + hodge.harmonic_energy)
    np.testing.assert_allclose(sum_energy, total_energy, atol=1e-12)
    # Exact triangle curl equals sum of omega around (0->1->2->0).
    expected_curl = float(omega[0] + omega[1] + omega[2])
    np.testing.assert_allclose(hodge.curl[0], expected_curl, atol=1e-12)


def test_capacitated_graph_arbitrage_recovers_planted_cycle_and_respects_fees() -> None:
    # Planted arbitrage triangle: 0 -> 1 -> 2 -> 0 with gross log-return +0.15.
    # Bottleneck capacity = 4 on edge (1 -> 2).
    sources = jnp.asarray([0, 1, 2], dtype=jnp.int32)
    targets = jnp.asarray([1, 2, 0], dtype=jnp.int32)
    ratios = jnp.exp(jnp.asarray([0.05, 0.05, 0.05], dtype=jnp.float64))
    capacities = jnp.asarray([10, 4, 7], dtype=jnp.int32)

    low_fee_graph = RelativePricingGraph(
        ("A", "B", "C"),
        sources,
        targets,
        ratios,
        edge_fees=jnp.asarray([0.01, 0.01, 0.01], dtype=jnp.float64),
        edge_capacities=capacities,
    )
    arb = extract_capacitated_graph_arbitrage(low_fee_graph)
    assert arb.candidate_only is True
    assert bool(arb.accepted)
    assert bool(arb.arbitrage_detected)
    assert int(arb.combinatorial_result.status) == int(CombinatorialStatus.OPTIMAL)
    assert bool(arb.certificate.optimality_proven)
    assert int(arb.flow_balance_residual) == 0
    np.testing.assert_array_equal(arb.optimal_flow, [4, 4, 4])
    np.testing.assert_allclose(arb.gross_log_return, 4.0 * 0.15, atol=1e-12)
    np.testing.assert_allclose(arb.total_fee_cost, 4.0 * 0.03, atol=1e-12)
    np.testing.assert_allclose(arb.net_log_profit, 4.0 * 0.12, atol=1e-12)
    np.testing.assert_allclose(
        arb.capacity_utilization, [0.4, 1.0, 4.0 / 7.0], atol=1e-12
    )

    # Higher fees (0.06 * 3 = 0.18 > 0.15) eliminate profitable arbitrage.
    high_fee_graph = RelativePricingGraph(
        ("A", "B", "C"),
        sources,
        targets,
        ratios,
        edge_fees=jnp.asarray([0.06, 0.06, 0.06], dtype=jnp.float64),
        edge_capacities=capacities,
    )
    no_arb = extract_capacitated_graph_arbitrage(high_fee_graph)
    assert bool(no_arb.accepted)
    assert not bool(no_arb.arbitrage_detected)
    np.testing.assert_array_equal(no_arb.optimal_flow, [0, 0, 0])
    np.testing.assert_allclose(no_arb.net_log_profit, 0.0, atol=1e-12)

    # Competing cycles sharing bottleneck edge (0 -> 1) of capacity 5:
    # Cycle 1: 0->1->2->0 (net +0.10, cap min(5, 3, 5) = 3)
    # Cycle 2: 0->1->3->0 (net +0.20, cap min(5, 4, 4) = 4)
    # Optimal flow routes 4 units on Cycle 2 and remaining 1 unit on Cycle 1.
    competing = RelativePricingGraph(
        ("A", "B", "C", "D"),
        jnp.asarray([0, 1, 2, 1, 3], dtype=jnp.int32),
        jnp.asarray([1, 2, 0, 3, 0], dtype=jnp.int32),
        jnp.exp(jnp.asarray([0.0, 0.05, 0.05, 0.10, 0.10], dtype=jnp.float64)),
        edge_capacities=jnp.asarray([5, 3, 5, 4, 4], dtype=jnp.int32),
    )
    comp_res = extract_capacitated_graph_arbitrage(competing)
    assert bool(comp_res.accepted)
    assert bool(comp_res.arbitrage_detected)
    np.testing.assert_array_equal(comp_res.optimal_flow, [5, 1, 1, 4, 4])
    np.testing.assert_allclose(comp_res.net_log_profit, 4 * 0.20 + 1 * 0.10, atol=1e-12)


def test_relative_pricing_graph_rejects_invalid_inputs() -> None:
    s0 = jnp.asarray([0], dtype=jnp.int32)
    t1 = jnp.asarray([1], dtype=jnp.int32)
    r1 = jnp.asarray([1.0], dtype=jnp.float64)
    with pytest.raises(ValueError, match="self-loop"):
        RelativePricingGraph(("A", "B"), s0, s0, r1)
    with pytest.raises(ValueError, match="strictly positive"):
        RelativePricingGraph(("A", "B"), s0, t1, jnp.asarray([0.0], dtype=jnp.float64))
    with pytest.raises(ValueError, match="nonnegative"):
        RelativePricingGraph(
            ("A", "B"), s0, t1, r1, edge_fees=jnp.asarray([-0.01], dtype=jnp.float64)
        )
    with pytest.raises(ValueError, match="exact integers"):
        RelativePricingGraph(
            ("A", "B"),
            s0,
            t1,
            r1,
            edge_capacities=jnp.asarray([1.5], dtype=jnp.float64),
        )
    with pytest.raises(ValueError, match="unique"):
        RelativePricingGraph(("A", "A"), s0, t1, r1)


# ---------------------------------------------------------------------------
# 6. Regression Contracts: Tail Closure, Upper MOT, Extreme Scales, Audits
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_undiscounted_calls(
    forward: float, strikes: np.ndarray, sigma: float, maturity: float
) -> np.ndarray:
    vol = sigma * math.sqrt(maturity)
    values = []
    for strike in strikes:
        d1 = (math.log(forward / float(strike)) + 0.5 * vol * vol) / vol
        d2 = d1 - vol
        values.append(forward * _norm_cdf(d1) - float(strike) * _norm_cdf(d2))
    return np.asarray(values, dtype=np.float64)


@pytest.mark.strict_jax
def test_extract_option_marginal_bl_tail_closure_preserves_bs_forward_calls_and_convex_order() -> (
    None
):
    strikes_np = np.asarray([80.0, 90.0, 100.0, 110.0, 120.0], dtype=np.float64)
    forward = 100.0
    sigma = 0.25
    discount = 0.96
    law = _pricing_law("unit-numeraire")

    u1 = _bs_undiscounted_calls(forward, strikes_np, sigma, 0.5)
    u2 = _bs_undiscounted_calls(forward, strikes_np, sigma, 1.0)
    slice1 = OptionCallSlice(
        jnp.asarray(strikes_np, dtype=jnp.float64),
        jnp.asarray(discount * u1, dtype=jnp.float64),
        forward,
        discount,
        maturity=0.5,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="bs-t1",
    )
    slice2 = OptionCallSlice(
        jnp.asarray(strikes_np, dtype=jnp.float64),
        jnp.asarray(discount * u2, dtype=jnp.float64),
        forward,
        discount,
        maturity=1.0,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="bs-t2",
    )

    m1 = extract_option_marginal_bl(slice1, law, option_evidence_id="bs-m1")
    m2 = extract_option_marginal_bl(slice2, law, option_evidence_id="bs-m2")

    for marginal, expected_u in ((m1, u1), (m2, u2)):
        atoms = marginal.asset_values[:, 0]
        probs = marginal.probabilities
        assert float(atoms[0]) >= 0.0
        assert float(atoms[0]) < float(strikes_np[0])
        assert float(atoms[-1]) > float(strikes_np[-1])
        np.testing.assert_allclose(jnp.sum(probs * atoms), forward, atol=1e-11)
        np.testing.assert_allclose(
            jnp.sum(probs * marginal.martingale_coordinates[:, 0]),
            discount * forward,
            atol=1e-11,
        )
        repriced_u = jnp.sum(
            probs[:, None]
            * jnp.maximum(
                atoms[:, None] - jnp.asarray(strikes_np, dtype=jnp.float64)[None, :],
                jnp.asarray(0.0, dtype=jnp.float64),
            ),
            axis=0,
        )
        np.testing.assert_allclose(repriced_u, expected_u, atol=1e-11)

    order = option_marginal_convex_order(m1, m2)
    assert bool(order.feasible)

    # Degenerate right tail (u[-1] > 0 with flat slope p[-1] == 0) fails closed.
    flat_right = OptionCallSlice(
        jnp.asarray([80.0, 100.0, 120.0], dtype=jnp.float64),
        jnp.asarray([22.0, 5.0, 5.0], dtype=jnp.float64),
        100.0,
        1.0,
        maturity=1.0,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="flat-right",
    )
    with pytest.raises(ValueError, match="right-tail"):
        extract_option_marginal_bl(flat_right, law, option_evidence_id="flat-right-ev")

    # Left-tail convexity violation (put_0 > K_0 * p_0 implies negative asset atom).
    bad_left = OptionCallSlice(
        jnp.asarray([80.0, 100.0, 120.0], dtype=jnp.float64),
        jnp.asarray([40.0, 22.0, 4.0], dtype=jnp.float64),
        100.0,
        1.0,
        maturity=1.0,
        asset_id="asset-a",
        currency_code="XXX",
        numeraire_id="unit-numeraire",
        market_snapshot_id="bad-left",
    )
    with pytest.raises(ValueError, match="Breeden-Litzenberger"):
        extract_option_marginal_bl(bad_left, law, option_evidence_id="bad-left-ev")


def test_extract_option_marginal_bl_bs_slices_feed_into_mot_cleanly() -> None:
    strikes_np = np.asarray([80.0, 90.0, 100.0, 110.0, 120.0], dtype=np.float64)
    forward = 100.0
    sigma = 0.25
    discount = 0.96
    law = _pricing_law("unit-numeraire")
    u1 = _bs_undiscounted_calls(forward, strikes_np, sigma, 0.5)
    u2 = _bs_undiscounted_calls(forward, strikes_np, sigma, 1.0)
    m1 = extract_option_marginal_bl(
        OptionCallSlice(
            jnp.asarray(strikes_np, dtype=jnp.float64),
            jnp.asarray(discount * u1, dtype=jnp.float64),
            forward,
            discount,
            maturity=0.5,
            asset_id="asset-a",
            currency_code="XXX",
            numeraire_id="unit-numeraire",
            market_snapshot_id="bs-mot-t1",
        ),
        law,
        option_evidence_id="bs-mot-m1",
    )
    m2 = extract_option_marginal_bl(
        OptionCallSlice(
            jnp.asarray(strikes_np, dtype=jnp.float64),
            jnp.asarray(discount * u2, dtype=jnp.float64),
            forward,
            discount,
            maturity=1.0,
            asset_id="asset-a",
            currency_code="XXX",
            numeraire_id="unit-numeraire",
            market_snapshot_id="bs-mot-t2",
        ),
        law,
        option_evidence_id="bs-mot-m2",
    )
    payoff = jnp.abs(
        m2.martingale_coordinates[None, :, 0] - m1.martingale_coordinates[:, None, 0]
    )
    mot2_lo = solve_finance_martingale_transport(
        bind_option_marginals_to_martingale_transport(
            m1, m2, PrecomputedCost(payoff), bound_kind="lower"
        ),
        _evidence(),
    )
    mot2_hi = solve_finance_martingale_transport(
        bind_option_marginals_to_martingale_transport(
            m1, m2, PrecomputedCost(payoff), bound_kind="upper"
        ),
        _evidence(),
    )
    assert bool(mot2_lo.accepted)
    assert bool(mot2_hi.accepted)
    assert float(mot2_lo.objective) < float(mot2_hi.objective)

    mot_mm = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m1, m2), payoff=payoff, bound_kind="upper"
        ),
        _evidence(),
    )
    assert bool(mot_mm.accepted)
    np.testing.assert_allclose(mot_mm.primal_objective, mot2_hi.objective, atol=1e-5)


def test_two_marginal_mot_lower_and_upper_bounds_differ_with_exact_hedge_duality() -> (
    None
):
    m0 = _marginal([-1.0, 0.0, 1.0], [0.20, 0.60, 0.20], 1.0)
    m1 = _marginal([-2.0, 0.0, 2.0], [0.25, 0.50, 0.25], 2.0)
    x0 = m0.martingale_coordinates[:, 0]
    x1 = m1.martingale_coordinates[:, 0]
    payoff = jnp.abs(x1[None, :] - x0[:, None])
    cost = PrecomputedCost(payoff, cost_id="abs-increment")

    lo_prob = bind_option_marginals_to_martingale_transport(
        m0, m1, cost, bound_kind="lower"
    )
    hi_prob = bind_option_marginals_to_martingale_transport(
        m0, m1, cost, bound_kind="upper"
    )
    lo_res = solve_finance_martingale_transport(lo_prob, _evidence())
    hi_res = solve_finance_martingale_transport(hi_prob, _evidence())

    assert lo_res.candidate_only is True
    assert hi_res.candidate_only is True
    assert bool(lo_res.accepted)
    assert bool(hi_res.accepted)
    assert lo_res.semi_static_hedge.bound_kind == "lower"
    assert hi_res.semi_static_hedge.bound_kind == "upper"
    assert float(lo_res.objective) < float(hi_res.objective) - 1e-2

    np.testing.assert_allclose(
        lo_res.objective, lo_res.semi_static_hedge.dual_value, atol=1e-6
    )
    np.testing.assert_allclose(
        hi_res.objective, hi_res.semi_static_hedge.dual_value, atol=1e-6
    )

    # Independent replay of sub-hedge and super-hedge inequalities on all (x0, x1).
    increments = x1[None, :] - x0[:, None]
    lo_hedge = (
        lo_res.semi_static_hedge.initial_static_claim[:, None]
        + lo_res.semi_static_hedge.terminal_static_claim[None, :]
        + lo_res.semi_static_hedge.dynamic_numeraire_holding[:, 0:1] * increments
    )
    hi_hedge = (
        hi_res.semi_static_hedge.initial_static_claim[:, None]
        + hi_res.semi_static_hedge.terminal_static_claim[None, :]
        + hi_res.semi_static_hedge.dynamic_numeraire_holding[:, 0:1] * increments
    )
    assert float(jnp.max(lo_hedge - payoff)) <= 1e-6
    assert float(jnp.max(payoff - hi_hedge)) <= 1e-6

    # Exact agreement with multi-marginal MOT on the same 2 marginals.
    mm_hi = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m0, m1), payoff=payoff, bound_kind="upper"
        ),
        _evidence(),
    )
    mm_lo = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (m0, m1), payoff=payoff, bound_kind="lower"
        ),
        _evidence(),
    )
    np.testing.assert_allclose(hi_res.objective, mm_hi.primal_objective, atol=1e-6)
    np.testing.assert_allclose(lo_res.objective, mm_lo.primal_objective, atol=1e-6)


@pytest.mark.parametrize("scale", [1e-11, 1e11], ids=["tiny-1e-11", "huge-1e11"])
@pytest.mark.parametrize("mode", ["path", "chained"])
def test_multi_marginal_mot_extreme_coordinate_scales_preserve_martingality(
    scale: float, mode: str
) -> None:
    m0 = _marginal([-1.0 * scale, 1.0 * scale], [0.5, 0.5], 1.0)
    m1 = _marginal([-2.0 * scale, 0.0, 2.0 * scale], [0.25, 0.5, 0.25], 2.0)
    x0 = m0.martingale_coordinates[:, 0]
    x1 = m1.martingale_coordinates[:, 0]
    # Classical OT upper bound is 2.5, whereas exact MOT bound is 1.0.
    payoff = jnp.abs(x1[None, :] - x0[:, None]) / jnp.asarray(scale, dtype=jnp.float64)

    for bound_kind in ("lower", "upper"):
        if mode == "path":
            prob = bind_multi_marginal_martingale_transport(
                (m0, m1), payoff=payoff, bound_kind=bound_kind
            )
        else:
            prob = bind_multi_marginal_martingale_transport(
                (m0, m1), step_costs=(payoff,), bound_kind=bound_kind
            )
        res = solve_multi_marginal_martingale_transport(prob, _evidence())
        assert bool(res.accepted)
        np.testing.assert_allclose(res.primal_objective, 1.0, atol=1e-6)
        np.testing.assert_allclose(res.semi_static_hedge.dual_value, 1.0, atol=1e-6)
        assert float(res.max_marginal_residual) <= 1e-7
        assert float(res.max_martingale_defect) <= 1e-7 * (4.0 * scale)

        # Replay unscaled dynamic holding against original unscaled increments.
        dual = res.semi_static_hedge
        hedge = (
            dual.static_potentials[0][:, None]
            + dual.static_potentials[1][None, :]
            + dual.dynamic_holdings[0][:, 0:1] * (x1[None, :] - x0[:, None])
        )
        if bound_kind == "lower":
            assert float(jnp.max(hedge - payoff)) <= 1e-6
        else:
            assert float(jnp.max(payoff - hedge)) <= 1e-6

    # Reversed convex order at extreme tiny scale must still be refused.
    if scale < 1.0:
        bad_m0 = _marginal([-2.0 * scale, 0.0, 2.0 * scale], [0.25, 0.5, 0.25], 1.0)
        bad_m1 = _marginal([-1.0 * scale, 1.0 * scale], [0.5, 0.5], 2.0)
        bad_prob = bind_multi_marginal_martingale_transport(
            (bad_m0, bad_m1),
            payoff=jnp.zeros((3, 2), dtype=jnp.float64),
            bound_kind="lower",
        )
        bad_res = solve_multi_marginal_martingale_transport(bad_prob, _evidence())
        assert not bool(bad_res.accepted)
        assert int(bad_res.status) == int(
            MartingaleTransportStatus.CONVEX_ORDER_VIOLATION
        )


def test_multi_marginal_mot_refuses_multidim_mean_mismatch_and_handles_zero_mass() -> (
    None
):
    law = _pricing_law()
    # 2D marginals (criterion_complete=False) with mismatched mean -> refuse immediately.
    m0_2d = NumeraireOptionMarginal(
        jnp.asarray([[0.0, 0.0], [2.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        jnp.ones((2,), dtype=jnp.float64),
        1.0,
        law,
        maturity=1.0,
        asset_id="basket-2d",
        currency_code="XXX",
        market_snapshot_id="s0",
        option_evidence_id="o0",
    )
    m1_2d = NumeraireOptionMarginal(
        jnp.asarray([[0.0, 1.0], [2.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        jnp.ones((2,), dtype=jnp.float64),
        1.0,
        law,
        maturity=2.0,
        asset_id="basket-2d",
        currency_code="XXX",
        market_snapshot_id="s1",
        option_evidence_id="o1",
    )
    prob_2d = bind_multi_marginal_martingale_transport(
        (m0_2d, m1_2d),
        payoff=jnp.zeros((2, 2), dtype=jnp.float64),
        bound_kind="lower",
    )
    assert not prob_2d.pairwise_convex_order[0].criterion_complete
    assert not bool(prob_2d.pairwise_convex_order[0].feasible)
    res_2d = solve_multi_marginal_martingale_transport(prob_2d, _evidence())
    assert not bool(res_2d.accepted)
    assert res_2d.optimizer_result is None
    assert int(res_2d.status) == int(MartingaleTransportStatus.CONVEX_ORDER_VIOLATION)

    # Zero-mass atom in chained multi-marginal MOT stays zero-flow and accepted.
    mz0 = _marginal([-5.0, -1.0, 1.0], [0.0, 0.5, 0.5], 1.0)
    mz1 = _marginal([-2.0, 0.0, 2.0], [0.25, 0.5, 0.25], 2.0)
    mz2 = _marginal([-3.0, -1.0, 1.0, 3.0], [0.125, 0.375, 0.375, 0.125], 3.0)
    c01 = jnp.abs(
        mz1.martingale_coordinates[None, :, 0] - mz0.martingale_coordinates[:, None, 0]
    )
    c12 = jnp.abs(
        mz2.martingale_coordinates[None, :, 0] - mz1.martingale_coordinates[:, None, 0]
    )
    chained = solve_multi_marginal_martingale_transport(
        bind_multi_marginal_martingale_transport(
            (mz0, mz1, mz2), step_costs=(c01, c12), bound_kind="lower"
        ),
        _evidence(),
    )
    assert bool(chained.accepted)
    np.testing.assert_allclose(chained.transition_couplings[0][0], 0.0, atol=1e-9)


def test_martingale_bridge_validates_times_integer_paths_and_problem_binding() -> None:
    support = [-2.0, 0.0, 2.0]
    m0 = _marginal(support, [0.10, 0.80, 0.10], 0.0)
    m1 = _marginal(support, [0.25, 0.50, 0.25], 1.0)
    m1_alt = _marginal(support, [0.30, 0.40, 0.30], 1.0)
    kernel = _matrix_kernel(
        support,
        [[0.70, 0.20, 0.10], [0.20, 0.60, 0.20], [0.10, 0.20, 0.70]],
    )
    context = StateSpaceStepContext.empty()
    solver = MartingaleSchrodingerBridgeSolver(
        max_iterations=25, moment_iterations=20, tolerance=1e-5, max_path_entries=64
    )

    # Mismatched times vs marginal maturities must be refused.
    with pytest.raises(ValueError, match="maturities"):
        bind_option_marginals_to_martingale_bridge(
            (m0, m1), jnp.asarray([0.0, 2.5], dtype=jnp.float64), kernel, context
        )

    prob_a = bind_option_marginals_to_martingale_bridge(
        (m0, m1),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        kernel,
        context,
        constraint_tolerance=1e-5,
    )
    prob_b = bind_option_marginals_to_martingale_bridge(
        (m0, m1_alt),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        kernel,
        context,
        constraint_tolerance=1e-5,
    )
    assert prob_a.problem_id != prob_b.problem_id

    # Float and bool path indices must be rejected (no silent float truncation).
    with pytest.raises(TypeError, match="integer dtype"):
        validate_martingale_bridge_paths(
            prob_a,
            jnp.asarray([[0.9, 1.2], [1.8, 2.1]], dtype=jnp.float64),
            validation_id="val-float",
            independence_id="ind-a",
            training_independence_id="train-a",
            tolerance=1e-2,
        )
    with pytest.raises(TypeError, match="integer dtype"):
        validate_martingale_bridge_paths(
            prob_a,
            jnp.asarray([[False, True], [True, False]], dtype=jnp.bool_),
            validation_id="val-bool",
            independence_id="ind-a",
            training_independence_id="train-a",
            tolerance=1e-2,
        )

    # A valid=True validation produced for prob_a cannot stamp prob_b as accepted.
    res_a = solve_finance_martingale_bridge(
        prob_a, solver, _evidence(), independent_validation=None
    )
    path_probs = np.asarray(res_a.bridge_result.path_probabilities)
    path_indices = np.asarray(res_a.bridge_result.path_state_indices)
    counts = np.rint(path_probs * 50_000).astype(np.int32)
    paths_a = np.repeat(path_indices, counts, axis=0)
    val_a = validate_martingale_bridge_paths(
        prob_a,
        paths_a,
        validation_id="val-a",
        independence_id="ind-a",
        training_independence_id="train-a",
        tolerance=1e-3,
    )
    assert bool(val_a.valid)
    assert val_a.problem_id == prob_a.problem_id

    with pytest.raises(ValueError, match="different bridge problem"):
        solve_finance_martingale_bridge(
            prob_b, solver, _evidence(), independent_validation=val_a
        )


def test_sos_infeasible_zero_payoff_and_augmented_resource_limits_fail_closed() -> None:
    pytest.importorskip("clarabel")
    zero_payoff = SparsePolynomialSystem.from_coo(
        ("X",), ("zero",), (0,), ((0,),), jnp.asarray([0.0], dtype=jnp.float64)
    )
    moments = SparsePolynomialSystem.from_coo(
        ("X",), ("EX2",), (0,), ((2,),), jnp.asarray([1.0], dtype=jnp.float64)
    )
    inconsistent_zero = MomentArbitrageProblem(
        zero_payoff,
        _pricing_law(),
        moment_polynomials=moments,
        moment_values=jnp.asarray([5.0], dtype=jnp.float64),
        support_lower=jnp.asarray([-1.0], dtype=jnp.float64),
        support_upper=jnp.asarray([1.0], dtype=jnp.float64),
        relaxation_order=1,
    )
    for presolve in (False, True):
        policy = ConvexSolvePolicy(ClarabelInteriorPoint(presolve=presolve))
        res = solve_sos_model_free_bounds(
            inconsistent_zero, _evidence(), market_quote=0.0, policy=policy
        )
        assert not bool(res.accepted)
        assert not bool(res.witness.valid)
        assert res.witness.quote_status == "unverified"
        assert bool(jnp.isnan(res.lower_bound))
        assert bool(jnp.isnan(res.upper_bound))
        assert not bool(res.lower_relaxation.psd.accepted)

    # Augmented resource budgets (base conic_rows = 5, moment_count = 3 -> aug = 6 rows, 18 entries).
    tight_rows = PolynomialRelaxationResources(max_conic_rows=5, max_dense_entries=100)
    with pytest.raises(ValueError, match="max_conic_rows"):
        solve_sos_model_free_bounds(inconsistent_zero, _evidence(), resources=tight_rows)
    tight_entries = PolynomialRelaxationResources(
        max_conic_rows=100, max_dense_entries=15
    )
    with pytest.raises(ValueError, match="max_dense_entries"):
        solve_sos_model_free_bounds(
            inconsistent_zero, _evidence(), resources=tight_entries
        )


@pytest.mark.strict_jax
def test_hodge_explicit_faces_reject_reused_and_parallel_edges_and_fast_triangles() -> (
    None
):
    # Single edge 0 -> 1 cannot form an explicit 2-cycle (0, 1).
    single_edge = RelativePricingGraph(
        ("A", "B"),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray([1.05], dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="reuses an edge"):
        decompose_pricing_graph_hodge(single_edge, faces=((0, 1),))

    # Antiparallel edges 0 -> 1 and 1 -> 0 form a genuine directed 2-cycle (0, 1).
    bid_ask = RelativePricingGraph(
        ("A", "B"),
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([1, 0], dtype=jnp.int32),
        jnp.asarray([1.02, 1.01], dtype=jnp.float64),
    )
    hodge_2cycle = decompose_pricing_graph_hodge(bid_ask, faces=((0, 1),))
    assert bool(hodge_2cycle.valid)
    assert hodge_2cycle.faces == ((0, 1),)
    assert float(hodge_2cycle.nilpotency_residual) == 0.0
    expected_curl = float(-(jnp.log(1.02) + jnp.log(1.01)))
    np.testing.assert_allclose(hodge_2cycle.curl[0], expected_curl, atol=1e-12)

    # Duplicate parallel directed edges (0 -> 1 twice) are explicitly rejected by Hodge.
    parallel = RelativePricingGraph(
        ("A", "B", "C"),
        jnp.asarray([0, 0, 1, 2], dtype=jnp.int32),
        jnp.asarray([1, 1, 2, 0], dtype=jnp.int32),
        jnp.asarray([1.0, 1.02, 1.0, 1.0], dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="Duplicate parallel directed edge"):
        decompose_pricing_graph_hodge(parallel)
    with pytest.raises(ValueError, match="Duplicate parallel directed edge"):
        decompose_pricing_graph_hodge(parallel, faces=((0, 1, 2),))

    # Sparse 120-vertex ring + 3 planted triangles tests adjacency-intersection scaling.
    num_v = 120
    ring_src = list(range(num_v))
    ring_tgt = [(i + 1) % num_v for i in range(num_v)]
    chord_src = [0, 40, 80]
    chord_tgt = [2, 42, 82]
    sparse_graph = RelativePricingGraph(
        tuple(f"V{i}" for i in range(num_v)),
        jnp.asarray(ring_src + chord_src, dtype=jnp.int32),
        jnp.asarray(ring_tgt + chord_tgt, dtype=jnp.int32),
        jnp.ones((num_v + 3,), dtype=jnp.float64),
    )
    sparse_hodge = decompose_pricing_graph_hodge(sparse_graph)
    assert bool(sparse_hodge.valid)
    assert sparse_hodge.faces == ((0, 1, 2), (40, 41, 42), (80, 81, 82))


@pytest.mark.strict_jax
def test_validate_martingale_bridge_paths_vectorized_strict_jax() -> None:
    support = [-2.0, 0.0, 2.0]
    m0 = _marginal(support, [0.25, 0.50, 0.25], 0.0)
    m1 = _marginal(support, [0.50, 0.0, 0.50], 1.0)
    kernel = _matrix_kernel(
        support,
        [[1.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 1.0]],
    )
    prob = bind_option_marginals_to_martingale_bridge(
        (m0, m1),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        kernel,
        StateSpaceStepContext.empty(),
    )
    # Exact martingale paths: state 0 -> 0 (1), state 1 -> 0 (1) and 1 -> 2 (1), state 2 -> 2 (1).
    exact_paths = jnp.asarray([[0, 0], [1, 0], [1, 2], [2, 2]], dtype=jnp.int32)
    val = validate_martingale_bridge_paths(
        prob,
        exact_paths,
        validation_id="strict-val",
        independence_id="ind-strict",
        training_independence_id="train-strict",
        tolerance=1e-12,
    )
    assert bool(val.valid)
    assert float(val.endpoint_residual) == 0.0
    assert float(val.martingale_defect) == 0.0
    np.testing.assert_allclose(val.conditional_means[0, :, 0], support, atol=1e-12)
