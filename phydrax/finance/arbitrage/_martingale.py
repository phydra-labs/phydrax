#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite, prod
from typing import final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.axes as cx
import phydrax.ein as ein

from ..._bounds import Bounds
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...integration import DiscreteMeasureTarget
from ...optim import (
    ConvexProgramResult,
    ConvexSolvePolicy,
    LinearProgram,
    QuadraticProgram,
    solve_linear_program,
    solve_quadratic_program,
)
from ...stochastic._state_space import AbstractTransitionKernel, StateSpaceStepContext
from ...transport import discrete_problem, DiscreteTransportProblem
from ...transport._costs import GroundCost, PrecomputedCost
from ...transport._martingale import (
    convex_order_evidence,
    ConvexOrderEvidence,
    MartingaleTransportProblem,
    MartingaleTransportResult,
    MartingaleTransportStatus,
    solve_martingale_transport,
)
from ...transport.dynamic import SchrodingerBridgeProblem
from ...transport.dynamic._martingale import (
    MartingaleBridgeDiagnostics,
    MartingaleBridgeRefinementEvidence,
    MartingaleBridgeStatus,
    MartingaleSchrodingerBridgeProblem,
    MartingaleSchrodingerBridgeResult,
    MartingaleSchrodingerBridgeSolver,
)
from ...typing import checked, parse
from ..core import FinanceEvidenceBinding, PricingLaw
from ._static import OptionCallSlice


type BoundKind = Literal["lower", "upper"]
type MultiMarginalPayoffKind = Literal["path", "chained"]


@final
class NumeraireOptionMarginal(StrictModule):
    """Finite option-implied asset marginal bound to one Q-law and numeraire."""

    asset_values: Array
    probabilities: Array
    numeraire_values: Array
    discount_factor: Array
    pricing_law: PricingLaw
    maturity: float = eqx.field(static=True)
    asset_id: str = eqx.field(static=True)
    currency_code: str = eqx.field(static=True)
    market_snapshot_id: str = eqx.field(static=True)
    option_evidence_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        asset_values: ArrayLike,
        probabilities: ArrayLike,
        numeraire_values: ArrayLike,
        discount_factor: ArrayLike,
        pricing_law: PricingLaw,
        /,
        *,
        maturity: float,
        asset_id: str,
        currency_code: str,
        market_snapshot_id: str,
        option_evidence_id: str,
    ) -> None:
        values = jnp.asarray(asset_values, dtype=jnp.float64)
        if values.ndim == 1:
            values = values[:, None]
        probabilities_ = jnp.asarray(probabilities, dtype=jnp.float64)
        numeraires = jnp.asarray(numeraire_values, dtype=jnp.float64)
        discount = jnp.asarray(discount_factor, dtype=jnp.float64)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise ValueError("asset_values must have shape (atom, asset_coordinate).")
        if (
            probabilities_.shape != (values.shape[0],)
            or numeraires.shape != probabilities_.shape
        ):
            raise ValueError(
                "Probabilities and numeraire values need one value per atom."
            )
        if discount.shape != ():
            raise ValueError("discount_factor must be scalar.")
        if bool(
            jnp.any(~jnp.isfinite(values))
            | jnp.any(~jnp.isfinite(probabilities_))
            | jnp.any(~jnp.isfinite(numeraires))
            | ~jnp.isfinite(discount)
            | jnp.any(probabilities_ < 0.0)
            | jnp.any(numeraires <= 0.0)
            | (discount <= 0.0)
            | ~jnp.isclose(jnp.sum(probabilities_), 1.0, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError(
                "Option marginal values must be finite; probabilities must be "
                "nonnegative and normalized; numeraires/discount must be positive."
            )
        maturity_ = float(maturity)
        if not isfinite(maturity_) or maturity_ < 0.0:
            raise ValueError("maturity must be finite and nonnegative.")
        identifiers = tuple(
            str(value)
            for value in (
                asset_id,
                currency_code,
                market_snapshot_id,
                option_evidence_id,
            )
        )
        if any(not value for value in identifiers):
            raise ValueError("Option marginal identities must be nonempty.")
        self.asset_values = values
        self.probabilities = probabilities_
        self.numeraire_values = numeraires
        self.discount_factor = discount
        self.pricing_law = pricing_law
        self.maturity = maturity_
        (
            self.asset_id,
            self.currency_code,
            self.market_snapshot_id,
            self.option_evidence_id,
        ) = identifiers

    @property
    def martingale_coordinates(self) -> Array:
        """Return asset values expressed in units of the declared numeraire."""
        return self.asset_values / self.numeraire_values[:, None]

    @property
    def num_atoms(self) -> int:
        return self.probabilities.shape[0]


@final
class FinanceMartingaleTransportProblem(StrictModule):
    """Finance binding for a generic finite martingale transport problem."""

    initial: NumeraireOptionMarginal
    terminal: NumeraireOptionMarginal
    transport: MartingaleTransportProblem
    bound_kind: BoundKind = eqx.field(static=True)
    payoff_matrix: Array
    payoff_shift: Array


@final
class SemiStaticHedgeDual(StrictModule):
    """Static endpoint claims plus predictable holdings from the MOT dual."""

    initial_static_claim: Array
    terminal_static_claim: Array
    dynamic_numeraire_holding: Array
    dual_value: Array
    inequality_violation: Array
    law_id: str = eqx.field(static=True)
    numeraire_id: str = eqx.field(static=True)
    bound_kind: BoundKind = eqx.field(static=True)
    valid: Array


@final
class FinanceMartingaleTransportResult(StrictModule):
    """Candidate-only financial MOT result with exact evidence binding."""

    problem: FinanceMartingaleTransportProblem
    transport_result: MartingaleTransportResult
    semi_static_hedge: SemiStaticHedgeDual
    evidence_binding: FinanceEvidenceBinding
    accepted: Array
    candidate_only: bool = eqx.field(static=True, default=True)

    @property
    def objective(self) -> Array:
        """Return the primal financial payoff expectation for lower or upper bounds."""
        return jnp.sum(self.transport_result.coupling * self.problem.payoff_matrix)


@final
class MultiMarginalSemiStaticDual(StrictModule):
    """Multi-maturity static option claims and predictable dynamic holdings."""

    static_potentials: tuple[Array, ...]
    dynamic_holdings: tuple[Array, ...]
    dual_value: Array
    maximum_inequality_violation: Array
    stationarity_residual: Array
    law_id: str = eqx.field(static=True)
    numeraire_id: str = eqx.field(static=True)
    bound_kind: BoundKind = eqx.field(static=True)
    valid: Array


@final
class MultiMarginalMOTProblem(StrictModule):
    """Ordered M >= 2 option-marginal martingale transport problem."""

    marginals: tuple[NumeraireOptionMarginal, ...]
    payoff: Array | None
    step_costs: tuple[Array, ...]
    pairwise_convex_order: tuple[ConvexOrderEvidence, ...]
    bound_kind: BoundKind = eqx.field(static=True)
    payoff_kind: MultiMarginalPayoffKind = eqx.field(static=True)
    constraint_tolerance: float = eqx.field(static=True)
    max_path_entries: int = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    numeraire_id: str = eqx.field(static=True)

    @property
    def num_marginals(self) -> int:
        return len(self.marginals)

    @property
    def coordinate_size(self) -> int:
        return self.marginals[0].martingale_coordinates.shape[1]

    @property
    def convex_order_feasible(self) -> Array:
        feasible = jnp.asarray(True, dtype=jnp.bool_)
        for check in self.pairwise_convex_order:
            feasible = feasible & check.feasible
        return feasible


@final
class MultiMarginalMOTResult(StrictModule):
    """Candidate-only multi-marginal MOT result with full defect and dual evidence."""

    problem: MultiMarginalMOTProblem
    path_probabilities: Array | None
    transition_couplings: tuple[Array, ...]
    marginal_residuals: Array
    max_marginal_residual: Array
    martingale_defects: Array
    max_martingale_defect: Array
    minimum_probability: Array
    primal_objective: Array
    primal_dual_gap: Array
    semi_static_hedge: MultiMarginalSemiStaticDual
    optimizer_result: ConvexProgramResult | None
    evidence_binding: FinanceEvidenceBinding
    status: Array
    accepted: Array
    candidate_only: bool = eqx.field(static=True, default=True)

    @property
    def successful(self) -> Array:
        return self.status == jnp.asarray(
            int(MartingaleTransportStatus.OPTIMAL), dtype=jnp.int32
        )


@final
class FinanceMartingaleBridgeProblem(StrictModule):
    """Q-law/numeraire binding of option marginals to a martingale bridge."""

    marginals: tuple[NumeraireOptionMarginal, ...]
    bridge: MartingaleSchrodingerBridgeProblem
    law_id: str = eqx.field(static=True)
    numeraire_id: str = eqx.field(static=True)
    segment_bridges: tuple[MartingaleSchrodingerBridgeProblem, ...] = ()
    problem_id: str = eqx.field(static=True, default="")


@final
class IndependentBridgeValidation(StrictModule):
    """Endpoint and conditional-mean evidence from independently sampled paths."""

    initial_probabilities: Array
    terminal_probabilities: Array
    conditional_means: Array
    endpoint_residual: Array
    martingale_defect: Array
    path_count: int = eqx.field(static=True)
    validation_id: str = eqx.field(static=True)
    independence_id: str = eqx.field(static=True)
    training_independence_id: str = eqx.field(static=True)
    independent: bool = eqx.field(static=True)
    valid: Array
    problem_id: str = eqx.field(static=True, default="")


@final
class FinanceMartingaleBridgeResult(StrictModule):
    """Candidate bridge which cannot pass without independent path validation."""

    problem: FinanceMartingaleBridgeProblem
    bridge_result: MartingaleSchrodingerBridgeResult
    independent_validation: IndependentBridgeValidation | None
    refinement: MartingaleBridgeRefinementEvidence | None
    evidence_binding: FinanceEvidenceBinding
    accepted: Array
    candidate_only: bool = eqx.field(static=True, default=True)
    segment_results: tuple[MartingaleSchrodingerBridgeResult, ...] = ()


def _same_pricing_semantics(
    initial: NumeraireOptionMarginal, terminal: NumeraireOptionMarginal, /
) -> None:
    if (
        initial.asset_id != terminal.asset_id
        or initial.currency_code != terminal.currency_code
    ):
        raise ValueError("Option marginals must share asset and currency semantics.")
    if initial.maturity >= terminal.maturity:
        raise ValueError("Option marginal maturities must be strictly increasing.")
    if (
        initial.martingale_coordinates.shape[1]
        != terminal.martingale_coordinates.shape[1]
    ):
        raise ValueError("Option marginals must share martingale coordinate width.")
    left = initial.pricing_law
    right = terminal.pricing_law
    if (
        left.law_id != right.law_id
        or left.measure_id != right.measure_id
        or left.numeraire_id != right.numeraire_id
        or left.collateral_convention_id != right.collateral_convention_id
        or left.factor_layout_id != right.factor_layout_id
        or left.filtration_id != right.filtration_id
    ):
        raise ValueError("Option marginals must share one exact pricing law/numeraire.")


def _target(
    marginal: NumeraireOptionMarginal, atom_axis: str, /
) -> DiscreteMeasureTarget:
    return DiscreteMeasureTarget(
        marginal.asset_values,
        cx.AxisArray(marginal.probabilities, dims=(atom_axis,)),
        axes=atom_axis,
        normalized=True,
        provenance=marginal.option_evidence_id,
    )


def _complete_evidence(binding: FinanceEvidenceBinding, /) -> bool:
    return bool(
        binding.data_evidence_ids
        and binding.model_evidence_ids
        and binding.numerical_evidence_ids
        and binding.use_evidence_ids
    )


def _bl_difference_operator(strikes: Array, /) -> tuple[Array, Array]:
    """Build ``(L, e_0)`` such that discrete BL probabilities equal ``L @ u + e_0``."""
    count = strikes.shape[0]
    gaps = jnp.diff(strikes)
    inv_gaps = 1.0 / gaps
    matrix = jnp.zeros((count, count), dtype=jnp.float64)
    matrix = matrix.at[0, 0].set(-inv_gaps[0])
    matrix = matrix.at[0, 1].set(inv_gaps[0])
    if count > 2:
        interior = jnp.arange(1, count - 1)
        matrix = matrix.at[interior, interior - 1].set(inv_gaps[:-1])
        matrix = matrix.at[interior, interior].set(-(inv_gaps[:-1] + inv_gaps[1:]))
        matrix = matrix.at[interior, interior + 1].set(inv_gaps[1:])
    matrix = matrix.at[count - 1, count - 2].set(inv_gaps[-1])
    matrix = matrix.at[count - 1, count - 1].set(-inv_gaps[-1])
    offset = jnp.zeros((count,), dtype=jnp.float64).at[0].set(1.0)
    return matrix, offset


def _bl_left_convexity_row(strikes: Array, /) -> Array:
    """Linear row ``r`` such that ``r @ u - F == put_0 - K_0 * p_0 <= 0``."""
    gap0 = strikes[1] - strikes[0]
    return (
        jnp.zeros_like(strikes).at[0].set(strikes[1] / gap0).at[1].set(-strikes[0] / gap0)
    )


def _project_bl_calls(
    observed_u: Array,
    strikes: Array,
    forward: Array,
    nonnegative_domain: bool,
    operator: Array,
    offset: Array,
    intrinsic: Array,
    static_upper: Array,
    half_spread: ArrayLike,
    discount: Array,
    tolerance: float,
    /,
) -> Array:
    spread = jnp.asarray(half_spread, dtype=jnp.float64)
    if spread.ndim == 0:
        spread = jnp.broadcast_to(spread, observed_u.shape)
    elif spread.shape != observed_u.shape:
        raise ValueError(
            f"bid_ask_half_spread must be scalar or shape {observed_u.shape}."
        )
    if bool(jnp.any(~jnp.isfinite(spread)) | jnp.any(spread < 0.0)):
        raise ValueError("bid_ask_half_spread must be finite and nonnegative.")
    undiscounted_spread = spread / discount
    lower = jnp.maximum(observed_u - undiscounted_spread, intrinsic)
    upper = jnp.minimum(observed_u + undiscounted_spread, static_upper)
    if bool(jnp.any(lower > upper + tolerance)):
        raise ValueError(
            "Bid-ask half-spread band is incompatible with static call bounds."
        )
    lower = jnp.minimum(lower, upper)
    raw_probabilities = operator @ observed_u + offset
    left_row = _bl_left_convexity_row(strikes) if nonnegative_domain else None
    left_violation = (
        jnp.maximum(jnp.dot(left_row, observed_u) - forward, 0.0)
        if left_row is not None
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    obs_put0 = observed_u[0] - (forward - strikes[0])
    obs_degenerate_tail = bool(
        ((obs_put0 > tolerance) & (raw_probabilities[0] <= 0.0))
        | ((observed_u[-1] > tolerance) & (raw_probabilities[-1] <= 0.0))
    )
    obs_feasible = (
        bool(
            jnp.all(observed_u >= lower - tolerance)
            & jnp.all(observed_u <= upper + tolerance)
            & (jnp.min(raw_probabilities) >= -tolerance)
            & (left_violation <= tolerance)
        )
        and not obs_degenerate_tail
    )
    if obs_feasible:
        return observed_u
    if bool(jnp.all(upper - lower <= tolerance)):
        raise ValueError(
            "Option call slice violates discrete Breeden-Litzenberger arbitrage bounds "
            "with zero-width bid-ask spread."
        )
    count = observed_u.shape[0]
    ineq_matrix = (
        jnp.concatenate((-operator, left_row[None, :]), axis=0)
        if left_row is not None
        else -operator
    )
    ineq_rhs = (
        jnp.concatenate((offset, forward[None]), axis=0)
        if left_row is not None
        else offset
    )
    program = QuadraticProgram(
        jnp.eye(count, dtype=jnp.float64),
        -observed_u,
        inequality_matrix=ineq_matrix,
        inequality_rhs=ineq_rhs,
        bounds=Bounds(lower, upper),
        problem_id="breeden-litzenberger-projection",
    )
    result = solve_quadratic_program(program)
    projected = result.primal
    projected_probabilities = operator @ projected + offset
    proj_left_violation = (
        jnp.maximum(jnp.dot(left_row, projected) - forward, 0.0)
        if left_row is not None
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    check_tol = max(tolerance, 1e-7)
    valid = bool(
        result.successful
        & jnp.all(jnp.isfinite(projected))
        & (jnp.min(projected_probabilities) >= -check_tol)
        & (proj_left_violation <= check_tol)
        & jnp.all(projected >= lower - check_tol)
        & jnp.all(projected <= upper + check_tol)
    )
    if not valid:
        raise ValueError(
            "No arbitrage-free discrete Breeden-Litzenberger marginal exists within "
            "the declared bid-ask half-spread."
        )
    return projected


def _reconstruct_bl_atoms(
    strikes: Array,
    undiscounted_calls: Array,
    probabilities: Array,
    forward: Array,
    nonnegative_domain: bool,
    tolerance: float,
    /,
) -> Array:
    """Close left and right tail atoms so E[S_T] == F and E[(S_T - K_i)_+] == u_i."""
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    scale = jnp.maximum(one, jnp.maximum(jnp.abs(forward), jnp.max(jnp.abs(strikes))))
    noise_floor = jnp.asarray(1e-14, dtype=jnp.float64) * scale
    eps_mass = jnp.asarray(1e-12, dtype=jnp.float64)
    tol_arr = jnp.asarray(tolerance, dtype=jnp.float64)

    put0 = jnp.maximum(undiscounted_calls[0] - (forward - strikes[0]), zero)
    right_call = jnp.maximum(undiscounted_calls[-1], zero)
    p_left = probabilities[0]
    p_right = probabilities[-1]

    if bool((put0 > tol_arr) & (p_left <= zero)):
        raise ValueError(
            "Option call slice violates left-tail Breeden-Litzenberger no-arbitrage "
            "condition: positive left-tail put value with zero boundary mass."
        )
    if bool((right_call > tol_arr) & (p_right <= zero)):
        raise ValueError(
            "Option call slice violates right-tail Breeden-Litzenberger no-arbitrage "
            "condition: positive rightmost call value with zero boundary mass."
        )

    shift_left = bool((put0 > noise_floor) & (p_left > zero)) and not bool(
        (put0 <= tol_arr) & (p_left <= eps_mass)
    )
    if shift_left:
        left_atom = strikes[0] - put0 / p_left
        if nonnegative_domain:
            left_atom = jnp.maximum(left_atom, zero)
    else:
        left_atom = strikes[0]

    shift_right = bool((right_call > noise_floor) & (p_right > zero)) and not bool(
        (right_call <= tol_arr) & (p_right <= eps_mass)
    )
    right_atom = strikes[-1] + right_call / p_right if shift_right else strikes[-1]
    if bool(~jnp.isfinite(left_atom) | ~jnp.isfinite(right_atom)):
        raise ValueError(
            "Extracted Breeden-Litzenberger boundary tail atoms are non-finite."
        )
    return strikes.at[0].set(left_atom).at[-1].set(right_atom)


@checked
def extract_option_marginal_bl(
    option_slice: OptionCallSlice,
    pricing_law: PricingLaw,
    /,
    *,
    option_evidence_id: str,
    bid_ask_half_spread: ArrayLike | None = None,
    tolerance: float = 1e-8,
) -> NumeraireOptionMarginal:
    """Extract an arbitrage-free discrete Breeden-Litzenberger marginal with tail closure."""
    if pricing_law.numeraire_id != option_slice.numeraire_id:
        raise ValueError("pricing_law.numeraire_id must match option_slice.numeraire_id.")
    evidence_id = str(option_evidence_id)
    if not evidence_id:
        raise ValueError("option_evidence_id must be nonempty.")
    tolerance_ = float(tolerance)
    if not isfinite(tolerance_) or tolerance_ < 0.0:
        raise ValueError("tolerance must be finite and nonnegative.")
    strikes = option_slice.strikes
    discount = option_slice.discount_factor
    forward = option_slice.forward
    observed_u = option_slice.call_prices / discount
    intrinsic = jnp.maximum(forward - strikes, 0.0)
    nonnegative_domain = bool((strikes[0] >= 0.0) & (forward >= 0.0))
    static_upper = (
        jnp.full_like(observed_u, forward)
        if nonnegative_domain
        else jnp.full_like(observed_u, jnp.inf)
    )
    operator, offset = _bl_difference_operator(strikes)
    if bid_ask_half_spread is None:
        raw_probabilities = operator @ observed_u + offset
        lower_violation = jnp.max(jnp.maximum(intrinsic - observed_u, 0.0))
        upper_violation = (
            jnp.max(jnp.maximum(observed_u - static_upper, 0.0))
            if nonnegative_domain
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        negativity = jnp.maximum(-jnp.min(raw_probabilities), 0.0)
        left_tail_violation = (
            jnp.maximum(
                jnp.dot(_bl_left_convexity_row(strikes), observed_u) - forward, 0.0
            )
            if nonnegative_domain
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        if bool(
            (lower_violation > tolerance_)
            | (upper_violation > tolerance_)
            | (negativity > tolerance_)
            | (left_tail_violation > tolerance_)
        ):
            raise ValueError(
                "Option call slice violates discrete Breeden-Litzenberger no-arbitrage "
                f"conditions (lower_violation={float(lower_violation):.3e}, "
                f"upper_violation={float(upper_violation):.3e}, "
                f"negative_probability={float(negativity):.3e}, "
                f"left_tail_violation={float(left_tail_violation):.3e})."
            )
        undiscounted_calls = observed_u
    else:
        undiscounted_calls = _project_bl_calls(
            observed_u,
            strikes,
            forward,
            nonnegative_domain,
            operator,
            offset,
            intrinsic,
            static_upper,
            bid_ask_half_spread,
            discount,
            tolerance_,
        )
    probabilities = jnp.maximum(operator @ undiscounted_calls + offset, 0.0)
    total_mass = jnp.sum(probabilities)
    if bool(~jnp.isfinite(total_mass) | (total_mass <= 0.0)):
        raise ValueError("Extracted Breeden-Litzenberger probabilities have zero mass.")
    probabilities = probabilities / total_mass
    atoms = _reconstruct_bl_atoms(
        strikes,
        undiscounted_calls,
        probabilities,
        forward,
        nonnegative_domain,
        max(tolerance_, 1e-7) if bid_ask_half_spread is not None else tolerance_,
    )
    numeraire_values = jnp.full(
        (strikes.shape[0],),
        1.0 / discount,
        dtype=jnp.float64,
    )
    return NumeraireOptionMarginal(
        atoms[:, None],
        probabilities,
        numeraire_values,
        discount,
        pricing_law,
        maturity=option_slice.maturity,
        asset_id=option_slice.asset_id,
        currency_code=option_slice.currency_code,
        market_snapshot_id=option_slice.market_snapshot_id,
        option_evidence_id=evidence_id,
    )


def bind_option_marginals_to_martingale_transport(
    initial: NumeraireOptionMarginal,
    terminal: NumeraireOptionMarginal,
    cost: GroundCost,
    /,
    *,
    bound_kind: BoundKind,
    mass_tolerance: float = 1e-8,
    constraint_tolerance: float = 1e-7,
) -> FinanceMartingaleTransportProblem:
    """Lower Q-law option marginals to exact lower or upper martingale transport."""
    if not isinstance(initial, NumeraireOptionMarginal) or not isinstance(
        terminal, NumeraireOptionMarginal
    ):
        raise TypeError("initial and terminal must be NumeraireOptionMarginal objects.")
    _same_pricing_semantics(initial, terminal)
    kind = parse(bound_kind, BoundKind, "bound_kind")
    base_original: DiscreteTransportProblem = discrete_problem(
        _target(initial, "source_atom"),
        _target(terminal, "target_atom"),
        cost=cost,
        mass_tolerance=mass_tolerance,
    )
    payoff_matrix = base_original.cost_matrix()
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    match kind:
        case "lower":
            payoff_shift = zero
            base_lp = base_original
        case "upper":
            payoff_shift = jnp.maximum(jnp.max(payoff_matrix), zero)
            shifted_values = jnp.maximum(payoff_shift - payoff_matrix, zero)
            shifted_cost = PrecomputedCost(
                shifted_values,
                cost_id=f"upper-shifted:{cost.cost_id}",
            )
            base_lp = discrete_problem(
                _target(initial, "source_atom"),
                _target(terminal, "target_atom"),
                cost=shifted_cost,
                mass_tolerance=mass_tolerance,
            )
    problem = MartingaleTransportProblem(
        base_lp,
        source_coordinates=initial.martingale_coordinates,
        target_coordinates=terminal.martingale_coordinates,
        constraint_tolerance=constraint_tolerance,
    )
    return FinanceMartingaleTransportProblem(
        initial, terminal, problem, kind, payoff_matrix, payoff_shift
    )


def semi_static_hedge_dual(
    problem: FinanceMartingaleTransportProblem,
    result: MartingaleTransportResult,
    /,
) -> SemiStaticHedgeDual:
    """Bind an audited generic martingale dual to its lower or upper finance semantics."""
    if not isinstance(problem, FinanceMartingaleTransportProblem):
        raise TypeError("problem must be a FinanceMartingaleTransportProblem.")
    if not isinstance(result, MartingaleTransportResult):
        raise TypeError(
            "result must be a MartingaleTransportResult; classical OT duals are invalid."
        )
    if result.problem is not problem.transport:
        raise ValueError(
            "Martingale result was produced for a different finance problem."
        )
    dual = result.dual
    law_id = problem.initial.pricing_law.law_id
    numeraire_id = problem.initial.pricing_law.numeraire_id
    match problem.bound_kind:
        case "lower":
            return SemiStaticHedgeDual(
                dual.source_potential,
                dual.target_potential,
                dual.dynamic_holding,
                dual.dual_objective,
                dual.maximum_inequality_violation,
                law_id,
                numeraire_id,
                "lower",
                result.successful & dual.valid,
            )
        case "upper":
            initial_claim = problem.payoff_shift - dual.source_potential
            terminal_claim = -dual.target_potential
            dynamic_holding = -dual.dynamic_holding
            increments = (
                problem.terminal.martingale_coordinates[None, :, :]
                - problem.initial.martingale_coordinates[:, None, :]
            )
            hedge_payoff = (
                initial_claim[:, None]
                + terminal_claim[None, :]
                + ein.contract("id,ijd->ij", dynamic_holding, increments)
            )
            raw_violation = jnp.max(
                jnp.maximum(
                    problem.payoff_matrix - hedge_payoff,
                    jnp.asarray(0.0, dtype=jnp.float64),
                )
            )
            violation = jnp.where(
                dual.valid, raw_violation, dual.maximum_inequality_violation
            )
            raw_dual_value = jnp.sum(
                problem.initial.probabilities * initial_claim
            ) + jnp.sum(problem.terminal.probabilities * terminal_claim)
            dual_value = jnp.where(
                result.successful & dual.valid,
                raw_dual_value,
                problem.payoff_shift - dual.dual_objective,
            )
            tol = jnp.asarray(problem.transport.constraint_tolerance, dtype=jnp.float64)
            valid = (
                result.successful
                & dual.valid
                & jnp.isfinite(dual_value)
                & jnp.isfinite(violation)
                & (violation <= tol)
            )
            return SemiStaticHedgeDual(
                initial_claim,
                terminal_claim,
                dynamic_holding,
                dual_value,
                violation,
                law_id,
                numeraire_id,
                "upper",
                valid,
            )


def solve_finance_martingale_transport(
    problem: FinanceMartingaleTransportProblem,
    evidence_binding: FinanceEvidenceBinding,
    /,
    *,
    policy: ConvexSolvePolicy | None = None,
) -> FinanceMartingaleTransportResult:
    """Solve financial MOT while retaining its candidate-only qualification boundary."""
    if not isinstance(problem, FinanceMartingaleTransportProblem):
        raise TypeError("problem must be a FinanceMartingaleTransportProblem.")
    if not isinstance(evidence_binding, FinanceEvidenceBinding):
        raise TypeError("evidence_binding must be a FinanceEvidenceBinding.")
    transport_result = solve_martingale_transport(problem.transport, policy=policy)
    hedge = semi_static_hedge_dual(problem, transport_result)
    accepted = (
        transport_result.successful
        & hedge.valid
        & jnp.asarray(_complete_evidence(evidence_binding), dtype=jnp.bool_)
    )
    return FinanceMartingaleTransportResult(
        problem,
        transport_result,
        hedge,
        evidence_binding,
        accepted,
        True,
    )


def _select_independent_rows(matrix: Array, /, *, rtol: float = 1e-10) -> tuple[int, ...]:
    """Select linearly independent rows via row-normalized DGKS Modified Gram-Schmidt."""
    host = np.asarray(matrix, dtype=np.float64)
    if host.shape[0] == 0:
        return ()
    selected: list[int] = []
    basis: list[np.ndarray] = []
    for index in range(host.shape[0]):
        row = host[index]
        row_norm = float(np.linalg.norm(row))
        if row_norm == 0.0 or not isfinite(row_norm):
            continue
        residual = row / row_norm
        for vector in basis:
            residual -= float(np.dot(residual, vector)) * vector
        for vector in basis:
            residual -= float(np.dot(residual, vector)) * vector
        norm = float(np.linalg.norm(residual))
        if norm > rtol:
            basis.append(residual / norm)
            selected.append(index)
    return tuple(selected)


def _path_index_table(shape: tuple[int, ...], /) -> Array:
    count = prod(shape)
    flat = jnp.arange(count, dtype=jnp.int32)
    columns: list[Array] = []
    stride = count
    for size in shape:
        stride //= size
        columns.append(
            (flat // jnp.asarray(stride, dtype=jnp.int32))
            % jnp.asarray(size, dtype=jnp.int32)
        )
    return jnp.stack(tuple(columns), axis=-1)


def _step_coordinate_scales(
    left: NumeraireOptionMarginal, right: NumeraireOptionMarginal, /
) -> Array:
    """Return positive per-coordinate increment spread for LP scaling and defect audit."""
    increments = (
        right.martingale_coordinates[None, :, :] - left.martingale_coordinates[:, None, :]
    )
    spread = jnp.max(jnp.abs(increments), axis=(0, 1))
    return jnp.where(
        spread > jnp.asarray(0.0, dtype=jnp.float64),
        spread,
        jnp.asarray(1.0, dtype=jnp.float64),
    )


def _orient_lp_dual(
    matrix: Array,
    rhs: Array,
    lp_cost: Array,
    equality_dual: Array,
    primal_lp_objective: Array,
    /,
) -> tuple[Array, Array]:
    """Resolve solver sign convention so ``A^T lambda <= lp_cost`` for minimization."""
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    candidate = ein.contract("ij,i->j", matrix, equality_dual)
    pos_violation = jnp.max(jnp.maximum(candidate - lp_cost, zero))
    neg_violation = jnp.max(jnp.maximum(-candidate - lp_cost, zero))
    pos_obj = jnp.sum(rhs * equality_dual)
    neg_obj = -pos_obj
    pos_score = pos_violation + jnp.abs(primal_lp_objective - pos_obj)
    neg_score = neg_violation + jnp.abs(primal_lp_objective - neg_obj)
    sign = jnp.where(
        pos_score <= neg_score,
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(-1.0, dtype=jnp.float64),
    )
    oriented = sign * equality_dual
    violation = jnp.where(pos_score <= neg_score, pos_violation, neg_violation)
    return oriented, violation


def _path_lp_system(
    problem: MultiMarginalMOTProblem, /
) -> tuple[
    Array,
    Array,
    tuple[slice, ...],
    tuple[slice, ...],
    Array,
    tuple[Array, ...],
]:
    shape = tuple(marginal.num_atoms for marginal in problem.marginals)
    num_paths = prod(shape)
    coord_dim = problem.coordinate_size
    indices = _path_index_table(shape)
    rows_list: list[Array] = []
    rhs_list: list[Array] = []
    marginal_slices: list[slice] = []
    cursor = 0
    for step, marginal in enumerate(problem.marginals):
        size = marginal.num_atoms
        block = jax.nn.one_hot(indices[:, step], size, dtype=jnp.float64).T
        rows_list.append(block)
        rhs_list.append(marginal.probabilities)
        marginal_slices.append(slice(cursor, cursor + size))
        cursor += size
    martingale_slices: list[slice] = []
    step_dim_scales: list[Array] = []
    path_idx = jnp.arange(num_paths, dtype=jnp.int32)
    dim_offsets = jnp.arange(coord_dim, dtype=jnp.int32)
    for step in range(problem.num_marginals - 1):
        prefix_count = prod(shape[: step + 1])
        suffix_count = prod(shape[step + 1 :])
        dim_scales = _step_coordinate_scales(
            problem.marginals[step], problem.marginals[step + 1]
        )
        step_dim_scales.append(dim_scales)
        curr_coords = problem.marginals[step].martingale_coordinates[indices[:, step]]
        next_coords = problem.marginals[step + 1].martingale_coordinates[
            indices[:, step + 1]
        ]
        scaled_deltas = (next_coords - curr_coords) / dim_scales[None, :]
        prefix_of_path = path_idx // jnp.asarray(suffix_count, dtype=jnp.int32)
        row_idx = (
            prefix_of_path[:, None] * jnp.asarray(coord_dim, dtype=jnp.int32)
            + dim_offsets[None, :]
        )
        col_idx = jnp.broadcast_to(path_idx[:, None], row_idx.shape)
        flat_block = (
            jnp.zeros((prefix_count * coord_dim, num_paths), dtype=jnp.float64)
            .at[row_idx, col_idx]
            .set(scaled_deltas)
        )
        rows_list.append(flat_block)
        rhs_list.append(jnp.zeros((prefix_count * coord_dim,), dtype=jnp.float64))
        martingale_slices.append(slice(cursor, cursor + prefix_count * coord_dim))
        cursor += prefix_count * coord_dim
    return (
        jnp.concatenate(tuple(rows_list), axis=0),
        jnp.concatenate(tuple(rhs_list), axis=0),
        tuple(marginal_slices),
        tuple(martingale_slices),
        indices,
        tuple(step_dim_scales),
    )


class _ChainedStepSolution(NamedTuple):
    coupling: Array
    alpha: Array
    beta: Array
    holding: Array
    primal_objective: Array
    violation: Array
    cost_scale: Array
    dual_valid: Array
    source_error: Array
    target_error: Array
    martingale_defect: Array
    relative_martingale_defect: Array
    minimum_probability: Array
    optimizer: ConvexProgramResult


def _chained_step_lp_system(
    left: NumeraireOptionMarginal, right: NumeraireOptionMarginal, /
) -> tuple[Array, Array, Array, Array]:
    """Build scaled 2-marginal equality rows for one decoupled chained MOT step."""
    n_src = left.num_atoms
    n_tgt = right.num_atoms
    coord_dim = left.martingale_coordinates.shape[1]
    num_vars = n_src * n_tgt
    dim_scales = _step_coordinate_scales(left, right)

    src_block = jnp.repeat(jnp.eye(n_src, dtype=jnp.float64), n_tgt, axis=1)
    tgt_block = jnp.tile(jnp.eye(n_tgt, dtype=jnp.float64), (1, n_src))
    increments = (
        right.martingale_coordinates[None, :, :] - left.martingale_coordinates[:, None, :]
    )
    scaled_increments = (increments / dim_scales[None, None, :]).reshape(
        (num_vars, coord_dim)
    )
    var_idx = jnp.arange(num_vars, dtype=jnp.int32)
    src_of_var = var_idx // jnp.asarray(n_tgt, dtype=jnp.int32)
    dim_offsets = jnp.arange(coord_dim, dtype=jnp.int32)
    row_idx = (
        src_of_var[:, None] * jnp.asarray(coord_dim, dtype=jnp.int32)
        + dim_offsets[None, :]
    )
    col_idx = jnp.broadcast_to(var_idx[:, None], row_idx.shape)
    mart_block = (
        jnp.zeros((n_src * coord_dim, num_vars), dtype=jnp.float64)
        .at[row_idx, col_idx]
        .set(scaled_increments)
    )
    matrix = jnp.concatenate((src_block, tgt_block, mart_block), axis=0)
    rhs = jnp.concatenate(
        (
            left.probabilities,
            right.probabilities,
            jnp.zeros((n_src * coord_dim,), dtype=jnp.float64),
        )
    )
    return matrix, rhs, increments, dim_scales


def _solve_chained_step(
    left: NumeraireOptionMarginal,
    right: NumeraireOptionMarginal,
    step_cost: Array,
    bound_kind: BoundKind,
    tol: float,
    policy: ConvexSolvePolicy | None,
    step: int,
    /,
) -> _ChainedStepSolution:
    """Solve one decoupled pairwise martingale transport LP with scaled rows and costs."""
    n_src = left.num_atoms
    n_tgt = right.num_atoms
    coord_dim = left.martingale_coordinates.shape[1]
    num_vars = n_src * n_tgt
    matrix, rhs, increments, dim_scales = _chained_step_lp_system(left, right)
    selected = _select_independent_rows(matrix)
    selected_idx = jnp.asarray(selected, dtype=jnp.int32)

    sign = jnp.asarray(1.0 if bound_kind == "lower" else -1.0, dtype=jnp.float64)
    flat_cost = step_cost.reshape((num_vars,))
    lp_cost = sign * flat_cost
    max_cost = jnp.max(jnp.abs(lp_cost))
    zero_f = jnp.asarray(0.0, dtype=jnp.float64)
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    cost_scale = jnp.where(max_cost > zero_f, max_cost, one_f)
    scaled_lp_cost = lp_cost / cost_scale

    program = LinearProgram(
        scaled_lp_cost,
        equality_matrix=matrix[selected_idx],
        equality_rhs=rhs[selected_idx],
        bounds=Bounds(0.0, jnp.inf),
        problem_id=f"multi-marginal-martingale-transport-chained-step-{step}",
    )
    optimizer = solve_linear_program(program, policy=policy)
    primal = optimizer.primal
    coupling = primal.reshape((n_src, n_tgt))
    primal_obj = jnp.sum(flat_cost * primal)
    scaled_primal_lp_obj = jnp.sum(scaled_lp_cost * primal)

    expanded_dual = jnp.zeros((matrix.shape[0],), dtype=jnp.float64)
    expanded_dual = expanded_dual.at[selected_idx].set(optimizer.equality_dual)
    oriented_scaled, scaled_violation = _orient_lp_dual(
        matrix, rhs, scaled_lp_cost, expanded_dual, scaled_primal_lp_obj
    )
    dual_scale = sign * cost_scale
    alpha = dual_scale * oriented_scaled[:n_src]
    beta = dual_scale * oriented_scaled[n_src : n_src + n_tgt]
    holding = (
        dual_scale * oriented_scaled[n_src + n_tgt :].reshape((n_src, coord_dim))
    ) / dim_scales[None, :]
    violation = scaled_violation * cost_scale
    dual_obj = jnp.sum(left.probabilities * alpha) + jnp.sum(right.probabilities * beta)
    tol_f = jnp.asarray(tol, dtype=jnp.float64)
    dual_valid = (
        jnp.all(jnp.isfinite(oriented_scaled))
        & jnp.isfinite(dual_obj)
        & (scaled_violation <= tol_f)
    )

    src_err = jnp.max(jnp.abs(jnp.sum(coupling, axis=1) - left.probabilities))
    tgt_err = jnp.max(jnp.abs(jnp.sum(coupling, axis=0) - right.probabilities))
    weighted = ein.contract("ij,ijd->id", coupling, increments)
    outgoing = jnp.sum(jnp.abs(coupling), axis=1)
    active = left.probabilities > tol_f
    safe_mass = jnp.where(active[:, None], left.probabilities[:, None], one_f)
    inactive_defect = jnp.maximum(
        jnp.abs(weighted), outgoing[:, None] * dim_scales[None, :]
    )
    cond_defect = jnp.where(
        active[:, None],
        jnp.abs(weighted) / safe_mass,
        inactive_defect,
    )
    return _ChainedStepSolution(
        coupling,
        alpha,
        beta,
        holding,
        primal_obj,
        violation,
        cost_scale,
        dual_valid,
        src_err,
        tgt_err,
        jnp.max(cond_defect),
        jnp.max(cond_defect / dim_scales[None, :]),
        jnp.min(primal),
        optimizer,
    )


def _empty_multi_marginal_dual(
    problem: MultiMarginalMOTProblem, /
) -> MultiMarginalSemiStaticDual:
    shape = tuple(marginal.num_atoms for marginal in problem.marginals)
    coord_dim = problem.coordinate_size
    static_potentials = tuple(jnp.zeros((size,), dtype=jnp.float64) for size in shape)
    if problem.payoff_kind == "path":
        dynamic_holdings = tuple(
            jnp.zeros(shape[: step + 1] + (coord_dim,), dtype=jnp.float64)
            for step in range(problem.num_marginals - 1)
        )
    else:
        dynamic_holdings = tuple(
            jnp.zeros((shape[step], coord_dim), dtype=jnp.float64)
            for step in range(problem.num_marginals - 1)
        )
    sentinel = -jnp.inf if problem.bound_kind == "lower" else jnp.inf
    return MultiMarginalSemiStaticDual(
        static_potentials,
        dynamic_holdings,
        jnp.asarray(sentinel, dtype=jnp.float64),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        problem.law_id,
        problem.numeraire_id,
        problem.bound_kind,
        jnp.asarray(False, dtype=jnp.bool_),
    )


def _convex_order_violation_result(
    problem: MultiMarginalMOTProblem,
    evidence_binding: FinanceEvidenceBinding,
    /,
) -> MultiMarginalMOTResult:
    shape = tuple(marginal.num_atoms for marginal in problem.marginals)
    path_probs = (
        jnp.zeros(shape, dtype=jnp.float64) if problem.payoff_kind == "path" else None
    )
    couplings = tuple(
        jnp.zeros((shape[step], shape[step + 1]), dtype=jnp.float64)
        for step in range(problem.num_marginals - 1)
    )
    marginal_residuals = jnp.stack(
        tuple(jnp.max(marginal.probabilities) for marginal in problem.marginals)
    )
    martingale_defects = jnp.zeros((problem.num_marginals - 1,), dtype=jnp.float64)
    return MultiMarginalMOTResult(
        problem,
        path_probs,
        couplings,
        marginal_residuals,
        jnp.max(marginal_residuals),
        martingale_defects,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(jnp.nan, dtype=jnp.float64),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        _empty_multi_marginal_dual(problem),
        None,
        evidence_binding,
        jnp.asarray(
            int(MartingaleTransportStatus.CONVEX_ORDER_VIOLATION), dtype=jnp.int32
        ),
        jnp.asarray(False, dtype=jnp.bool_),
        True,
    )


def _audit_path_martingale(
    problem: MultiMarginalMOTProblem,
    shape: tuple[int, ...],
    flat_plan: Array,
    path_probs: Array,
    indices: Array,
    step_dim_scales: tuple[Array, ...],
    /,
) -> tuple[Array, tuple[Array, ...], Array, Array]:
    """Independently audit marginals, pairwise couplings, and filtration martingality."""
    coord_dim = problem.coordinate_size
    tol_f = jnp.asarray(problem.constraint_tolerance, dtype=jnp.float64)
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    marginal_res_list: list[Array] = []
    for step, marginal in enumerate(problem.marginals):
        axes = tuple(ax for ax in range(problem.num_marginals) if ax != step)
        empirical = jnp.sum(path_probs, axis=axes)
        marginal_res_list.append(jnp.max(jnp.abs(empirical - marginal.probabilities)))
    marginal_residuals = jnp.stack(tuple(marginal_res_list))

    couplings: list[Array] = []
    mart_defects: list[Array] = []
    rel_mart_defects: list[Array] = []
    for step in range(problem.num_marginals - 1):
        other_axes = tuple(
            ax for ax in range(problem.num_marginals) if ax not in (step, step + 1)
        )
        coupling = jnp.sum(path_probs, axis=other_axes) if other_axes else path_probs
        couplings.append(coupling)

        prefix_count = prod(shape[: step + 1])
        suffix_count = prod(shape[step + 1 :])
        pi_block = flat_plan.reshape((prefix_count, suffix_count))
        hist_mass = jnp.sum(pi_block, axis=1)
        curr_coords = problem.marginals[step].martingale_coordinates[indices[:, step]]
        next_coords = problem.marginals[step + 1].martingale_coordinates[
            indices[:, step + 1]
        ]
        deltas = (next_coords - curr_coords).reshape(
            (prefix_count, suffix_count, coord_dim)
        )
        weighted = ein.contract("hr,hrd->hd", pi_block, deltas)
        dim_scales = step_dim_scales[step]
        active_hist = hist_mass > tol_f
        safe_mass = jnp.where(active_hist[:, None], hist_mass[:, None], one_f)
        cond_defect = jnp.where(
            active_hist[:, None],
            jnp.abs(weighted) / safe_mass,
            jnp.abs(weighted),
        )
        mart_defects.append(jnp.max(cond_defect))
        rel_mart_defects.append(jnp.max(cond_defect / dim_scales[None, :]))
    return (
        marginal_residuals,
        tuple(couplings),
        jnp.stack(tuple(mart_defects)),
        jnp.stack(tuple(rel_mart_defects)),
    )


def _solve_multi_marginal_path(
    problem: MultiMarginalMOTProblem,
    evidence_binding: FinanceEvidenceBinding,
    policy: ConvexSolvePolicy | None,
    /,
) -> MultiMarginalMOTResult:
    if problem.payoff is None:
        raise ValueError("Path-mode MultiMarginalMOTProblem requires a payoff tensor.")
    shape = tuple(marginal.num_atoms for marginal in problem.marginals)
    num_paths = prod(shape)
    coord_dim = problem.coordinate_size
    (
        matrix,
        rhs,
        marginal_slices,
        martingale_slices,
        indices,
        step_dim_scales,
    ) = _path_lp_system(problem)
    selected = _select_independent_rows(matrix)
    selected_idx = jnp.asarray(selected, dtype=jnp.int32)
    sign = jnp.asarray(1.0 if problem.bound_kind == "lower" else -1.0, dtype=jnp.float64)
    flat_payoff = problem.payoff.reshape((num_paths,))
    lp_cost = sign * flat_payoff
    max_cost = jnp.max(jnp.abs(lp_cost))
    zero_f = jnp.asarray(0.0, dtype=jnp.float64)
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    cost_scale = jnp.where(max_cost > zero_f, max_cost, one_f)
    scaled_lp_cost = lp_cost / cost_scale
    program = LinearProgram(
        scaled_lp_cost,
        equality_matrix=matrix[selected_idx],
        equality_rhs=rhs[selected_idx],
        bounds=Bounds(0.0, jnp.inf),
        problem_id="multi-marginal-martingale-transport-path",
    )
    optimizer = solve_linear_program(program, policy=policy)
    flat_plan = optimizer.primal
    path_probs = flat_plan.reshape(shape)
    primal_objective = jnp.sum(flat_payoff * flat_plan)
    scaled_primal_lp_objective = jnp.sum(scaled_lp_cost * flat_plan)

    expanded_dual = jnp.zeros((matrix.shape[0],), dtype=jnp.float64)
    expanded_dual = expanded_dual.at[selected_idx].set(optimizer.equality_dual)
    oriented_scaled, scaled_violation = _orient_lp_dual(
        matrix, rhs, scaled_lp_cost, expanded_dual, scaled_primal_lp_objective
    )
    dual_scale = sign * cost_scale
    static_potentials = tuple(dual_scale * oriented_scaled[sl] for sl in marginal_slices)
    dynamic_holdings = tuple(
        (dual_scale * oriented_scaled[sl]).reshape(shape[: step + 1] + (coord_dim,))
        / step_dim_scales[step]
        for step, sl in enumerate(martingale_slices)
    )
    dual_value = jnp.sum(
        jnp.stack(
            tuple(
                jnp.sum(marginal.probabilities * potential)
                for marginal, potential in zip(
                    problem.marginals, static_potentials, strict=True
                )
            )
        )
    )
    tol_f = jnp.asarray(problem.constraint_tolerance, dtype=jnp.float64)
    violation = scaled_violation * cost_scale
    dual_valid = (
        jnp.all(jnp.isfinite(oriented_scaled))
        & jnp.isfinite(dual_value)
        & (scaled_violation <= tol_f)
    )
    hedge = MultiMarginalSemiStaticDual(
        static_potentials,
        dynamic_holdings,
        dual_value,
        violation,
        jnp.asarray(optimizer.stationarity_residual),
        problem.law_id,
        problem.numeraire_id,
        problem.bound_kind,
        dual_valid,
    )
    marginal_residuals, couplings, mart_defects, rel_mart_defects = (
        _audit_path_martingale(
            problem, shape, flat_plan, path_probs, indices, step_dim_scales
        )
    )
    return _finalize_multi_marginal_result(
        problem,
        path_probs,
        couplings,
        marginal_residuals,
        mart_defects,
        rel_mart_defects,
        jnp.min(flat_plan),
        primal_objective,
        cost_scale,
        hedge,
        optimizer,
        optimizer.successful,
        evidence_binding,
    )


def _solve_multi_marginal_chained(
    problem: MultiMarginalMOTProblem,
    evidence_binding: FinanceEvidenceBinding,
    policy: ConvexSolvePolicy | None,
    /,
) -> MultiMarginalMOTResult:
    """Solve chained multi-marginal MOT via M-1 decoupled pairwise LPs."""
    steps = tuple(
        _solve_chained_step(
            problem.marginals[step],
            problem.marginals[step + 1],
            problem.step_costs[step],
            problem.bound_kind,
            problem.constraint_tolerance,
            policy,
            step,
        )
        for step in range(problem.num_marginals - 1)
    )
    marginal_res = [
        jnp.asarray(0.0, dtype=jnp.float64) for _ in range(problem.num_marginals)
    ]
    for step, sol in enumerate(steps):
        marginal_res[step] = jnp.maximum(marginal_res[step], sol.source_error)
        marginal_res[step + 1] = jnp.maximum(marginal_res[step + 1], sol.target_error)

    static_list: list[Array] = []
    for step in range(problem.num_marginals):
        if step == 0:
            static_list.append(steps[0].alpha)
        elif step == problem.num_marginals - 1:
            static_list.append(steps[-1].beta)
        else:
            static_list.append(steps[step - 1].beta + steps[step].alpha)
    static_potentials = tuple(static_list)
    dual_value = jnp.sum(
        jnp.stack(
            tuple(
                jnp.sum(marginal.probabilities * potential)
                for marginal, potential in zip(
                    problem.marginals, static_potentials, strict=True
                )
            )
        )
    )
    optimizers = tuple(sol.optimizer for sol in steps)
    stationarity = jnp.concatenate(
        tuple(jnp.asarray(opt.stationarity_residual) for opt in optimizers)
    )
    hedge = MultiMarginalSemiStaticDual(
        static_potentials,
        tuple(sol.holding for sol in steps),
        dual_value,
        jnp.max(jnp.stack(tuple(sol.violation for sol in steps))),
        stationarity,
        problem.law_id,
        problem.numeraire_id,
        problem.bound_kind,
        jnp.all(jnp.stack(tuple(sol.dual_valid for sol in steps)))
        & jnp.isfinite(dual_value),
    )
    all_optimizers_ok = jnp.all(jnp.stack(tuple(opt.successful for opt in optimizers)))
    representative_opt = next(
        (opt for opt in optimizers if not bool(opt.successful)),
        optimizers[-1],
    )
    return _finalize_multi_marginal_result(
        problem,
        None,
        tuple(sol.coupling for sol in steps),
        jnp.stack(tuple(marginal_res)),
        jnp.stack(tuple(sol.martingale_defect for sol in steps)),
        jnp.stack(tuple(sol.relative_martingale_defect for sol in steps)),
        jnp.min(jnp.stack(tuple(sol.minimum_probability for sol in steps))),
        jnp.sum(jnp.stack(tuple(sol.primal_objective for sol in steps))),
        jnp.sum(jnp.stack(tuple(sol.cost_scale for sol in steps))),
        hedge,
        representative_opt,
        all_optimizers_ok,
        evidence_binding,
    )


def _finalize_multi_marginal_result(
    problem: MultiMarginalMOTProblem,
    path_probabilities: Array | None,
    couplings: tuple[Array, ...],
    marginal_residuals: Array,
    martingale_defects: Array,
    relative_martingale_defects: Array,
    minimum_probability: Array,
    primal_objective: Array,
    objective_scale: Array,
    hedge: MultiMarginalSemiStaticDual,
    optimizer: ConvexProgramResult,
    optimizers_successful: Array,
    evidence_binding: FinanceEvidenceBinding,
    /,
) -> MultiMarginalMOTResult:
    max_marginal = jnp.max(marginal_residuals)
    max_martingale = jnp.max(martingale_defects)
    max_rel_martingale = jnp.max(relative_martingale_defects)
    gap = jnp.abs(primal_objective - hedge.dual_value)
    tol = jnp.asarray(problem.constraint_tolerance, dtype=jnp.float64)
    finite = (
        jnp.isfinite(primal_objective)
        & jnp.isfinite(max_marginal)
        & jnp.isfinite(max_martingale)
        & jnp.isfinite(max_rel_martingale)
        & jnp.isfinite(minimum_probability)
        & jnp.isfinite(gap)
    )
    coupling_valid = (
        finite
        & (minimum_probability >= -tol)
        & (max_marginal <= tol)
        & (max_rel_martingale <= tol)
        & problem.convex_order_feasible
    )
    opt_status = jnp.asarray(int(MartingaleTransportStatus.OPTIMAL), dtype=jnp.int32)
    co_status = jnp.asarray(
        int(MartingaleTransportStatus.CONVEX_ORDER_VIOLATION), dtype=jnp.int32
    )
    fail_status = jnp.asarray(
        int(MartingaleTransportStatus.OPTIMIZER_FAILED), dtype=jnp.int32
    )
    invalid_status = jnp.asarray(
        int(MartingaleTransportStatus.INVALID_COUPLING), dtype=jnp.int32
    )
    gap_limit = jnp.asarray(10.0, dtype=jnp.float64) * tol * objective_scale
    status = jnp.where(
        optimizers_successful & coupling_valid & hedge.valid & (gap <= gap_limit),
        opt_status,
        jnp.where(
            ~problem.convex_order_feasible,
            co_status,
            jnp.where(
                ~optimizers_successful,
                fail_status,
                invalid_status,
            ),
        ),
    )
    accepted = (
        (status == opt_status)
        & hedge.valid
        & jnp.asarray(_complete_evidence(evidence_binding), dtype=jnp.bool_)
    )
    return MultiMarginalMOTResult(
        problem,
        path_probabilities,
        couplings,
        marginal_residuals,
        max_marginal,
        martingale_defects,
        max_martingale,
        minimum_probability,
        primal_objective,
        gap,
        hedge,
        optimizer,
        evidence_binding,
        status,
        accepted,
        True,
    )


def _validate_multi_marginal_costs(
    shape: tuple[int, ...],
    payoff: ArrayLike | None,
    step_costs: Sequence[ArrayLike] | None,
    max_path_entries: int,
    /,
) -> tuple[Array | None, tuple[Array, ...], MultiMarginalPayoffKind]:
    if (payoff is None) == (step_costs is None):
        raise ValueError("Provide exactly one of payoff or step_costs.")
    if payoff is not None:
        if prod(shape) > max_path_entries:
            raise ValueError(
                f"Path-space MOT needs {prod(shape)} variables, exceeding "
                f"max_path_entries={max_path_entries}."
            )
        payoff_array = jnp.asarray(payoff, dtype=jnp.float64)
        if payoff_array.shape != shape:
            raise ValueError(f"payoff must have shape {shape}; got {payoff_array.shape}.")
        if bool(jnp.any(~jnp.isfinite(payoff_array))):
            raise ValueError("payoff values must be finite.")
        return payoff_array, (), "path"
    if step_costs is None:
        raise ValueError("step_costs is required when payoff is omitted.")
    raw_steps = tuple(step_costs)
    if len(raw_steps) != len(shape) - 1:
        raise ValueError(
            f"step_costs must contain {len(shape) - 1} pairwise cost matrices."
        )
    converted: list[Array] = []
    for step, cost in enumerate(raw_steps):
        arr = jnp.asarray(cost, dtype=jnp.float64)
        expected_shape = (shape[step], shape[step + 1])
        if arr.shape != expected_shape:
            raise ValueError(
                f"step_costs[{step}] must have shape {expected_shape}; got {arr.shape}."
            )
        if bool(jnp.any(~jnp.isfinite(arr))):
            raise ValueError(f"step_costs[{step}] must contain only finite values.")
        converted.append(arr)
    return None, tuple(converted), "chained"


def bind_multi_marginal_martingale_transport(
    marginals: Sequence[NumeraireOptionMarginal],
    /,
    *,
    payoff: ArrayLike | None = None,
    step_costs: Sequence[ArrayLike] | None = None,
    bound_kind: BoundKind = "lower",
    constraint_tolerance: float = 1e-7,
    max_path_entries: int = 16_384,
) -> MultiMarginalMOTProblem:
    """Bind M >= 2 ordered option marginals to a multi-period martingale LP."""
    values = tuple(marginals)
    if not all(isinstance(value, NumeraireOptionMarginal) for value in values):
        raise TypeError("marginals must contain NumeraireOptionMarginal objects.")
    if len(values) < 2:
        raise ValueError("Multi-marginal MOT requires at least two option marginals.")
    for left, right in zip(values[:-1], values[1:], strict=True):
        _same_pricing_semantics(left, right)
    kind = parse(bound_kind, BoundKind, "bound_kind")
    tol = float(constraint_tolerance)
    if not isfinite(tol) or tol < 0.0:
        raise ValueError("constraint_tolerance must be finite and nonnegative.")
    if isinstance(max_path_entries, bool) or not isinstance(max_path_entries, int):
        raise TypeError("max_path_entries must be a positive integer.")
    if max_path_entries < 1:
        raise ValueError("max_path_entries must be positive.")

    shape = tuple(marginal.num_atoms for marginal in values)
    payoff_array, step_cost_arrays, payoff_kind = _validate_multi_marginal_costs(
        shape, payoff, step_costs, max_path_entries
    )
    pairwise_order = tuple(
        option_marginal_convex_order(left, right, tolerance=tol)
        for left, right in zip(values[:-1], values[1:], strict=True)
    )
    law = values[0].pricing_law
    return MultiMarginalMOTProblem(
        values,
        payoff_array,
        step_cost_arrays,
        pairwise_order,
        kind,
        payoff_kind,
        tol,
        max_path_entries,
        law.law_id,
        law.numeraire_id,
    )


@checked
def solve_multi_marginal_martingale_transport(
    problem: MultiMarginalMOTProblem,
    evidence_binding: FinanceEvidenceBinding,
    /,
    *,
    policy: ConvexSolvePolicy | None = None,
) -> MultiMarginalMOTResult:
    """Solve candidate-only multi-marginal MOT with pairwise convex-order gating."""
    if any(not bool(check.feasible) for check in problem.pairwise_convex_order):
        return _convex_order_violation_result(problem, evidence_binding)
    match problem.payoff_kind:
        case "path":
            return _solve_multi_marginal_path(problem, evidence_binding, policy)
        case "chained":
            return _solve_multi_marginal_chained(problem, evidence_binding, policy)


def _bridge_problem_id(
    values: tuple[NumeraireOptionMarginal, ...],
    grid: Array,
    reference: AbstractTransitionKernel,
    transition_tolerance: float,
    constraint_tolerance: float,
    /,
) -> str:
    law = values[0].pricing_law
    return canonical_fingerprint(
        {
            "kind": "finance-martingale-bridge-problem",
            "law_id": law.law_id,
            "numeraire_id": law.numeraire_id,
            "times": array_tree_fingerprint(grid),
            "marginals": [
                {
                    "maturity": marginal.maturity,
                    "asset_id": marginal.asset_id,
                    "currency_code": marginal.currency_code,
                    "market_snapshot_id": marginal.market_snapshot_id,
                    "option_evidence_id": marginal.option_evidence_id,
                    "asset_values": array_tree_fingerprint(marginal.asset_values),
                    "probabilities": array_tree_fingerprint(marginal.probabilities),
                    "numeraire_values": array_tree_fingerprint(marginal.numeraire_values),
                    "discount_factor": array_tree_fingerprint(marginal.discount_factor),
                }
                for marginal in values
            ],
            "reference_process_id": reference.process_id,
            "reference_approximation_id": reference.approximation_id,
            "transition_tolerance": float(transition_tolerance),
            "constraint_tolerance": float(constraint_tolerance),
        }
    )


def bind_option_marginals_to_martingale_bridge(
    marginals: Sequence[NumeraireOptionMarginal],
    times: ArrayLike,
    reference: AbstractTransitionKernel,
    context: StateSpaceStepContext,
    /,
    *,
    transition_tolerance: float = 1e-7,
    constraint_tolerance: float = 1e-7,
) -> FinanceMartingaleBridgeProblem:
    """Bind M >= 2 common-support option marginals to a finite martingale bridge."""
    values = tuple(marginals)
    if not all(isinstance(value, NumeraireOptionMarginal) for value in values):
        raise TypeError("marginals must contain NumeraireOptionMarginal objects.")
    if len(values) < 2:
        raise ValueError("marginals must contain at least two option marginals.")
    for left, right in zip(values[:-1], values[1:], strict=True):
        _same_pricing_semantics(left, right)
    grid = jnp.asarray(times, dtype=jnp.float64)
    if grid.shape != (len(values),):
        raise ValueError("times must contain one node per option marginal.")
    expected_times = jnp.asarray(
        tuple(value.maturity for value in values), dtype=jnp.float64
    )
    if bool(jnp.any(~jnp.isfinite(grid))) or not bool(
        jnp.allclose(grid, expected_times, rtol=1e-9, atol=1e-9)
    ):
        raise ValueError("times must match the option marginal maturities in order.")
    first_support = values[0].asset_values
    if any(
        value.asset_values.shape != first_support.shape
        or not bool(jnp.allclose(value.asset_values, first_support, rtol=0.0, atol=0.0))
        for value in values[1:]
    ):
        raise ValueError(
            "Finite bridge option marginals require one common ordered asset support."
        )
    base = SchrodingerBridgeProblem(
        _target(values[0], "state"),
        _target(values[-1], "state"),
        grid,
        reference,
        context,
        transition_tolerance=transition_tolerance,
    )
    coordinates = jnp.stack(tuple(value.martingale_coordinates for value in values))
    bridge = MartingaleSchrodingerBridgeProblem(
        base,
        martingale_coordinates=coordinates,
        constraint_tolerance=constraint_tolerance,
    )
    if len(values) == 2:
        segment_bridges: tuple[MartingaleSchrodingerBridgeProblem, ...] = (bridge,)
    else:
        segments: list[MartingaleSchrodingerBridgeProblem] = []
        for step in range(len(values) - 1):
            seg_base = SchrodingerBridgeProblem(
                _target(values[step], "state"),
                _target(values[step + 1], "state"),
                grid[step : step + 2],
                reference,
                context,
                transition_tolerance=transition_tolerance,
            )
            seg_coords = jnp.stack(
                (
                    values[step].martingale_coordinates,
                    values[step + 1].martingale_coordinates,
                )
            )
            segments.append(
                MartingaleSchrodingerBridgeProblem(
                    seg_base,
                    martingale_coordinates=seg_coords,
                    constraint_tolerance=constraint_tolerance,
                )
            )
        segment_bridges = tuple(segments)
    law = values[0].pricing_law
    problem_id = _bridge_problem_id(
        values, grid, reference, transition_tolerance, constraint_tolerance
    )
    return FinanceMartingaleBridgeProblem(
        values,
        bridge,
        law.law_id,
        law.numeraire_id,
        segment_bridges,
        problem_id,
    )


def _vectorized_bridge_conditional_audit(
    paths: Array,
    coordinates: Array,
    states: int,
    /,
) -> tuple[Array, Array]:
    """Compute per-step conditional means and max martingale defect via segment_sum."""
    dtype = coordinates.dtype
    zero_f = jnp.asarray(0.0, dtype=dtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)

    def _step_audit(
        curr_idx: Array, next_idx: Array, curr_coord: Array, next_coord: Array
    ) -> tuple[Array, Array]:
        counts = jnp.bincount(curr_idx, length=states).astype(jnp.int32)
        next_vals = next_coord[next_idx]
        sums = jax.ops.segment_sum(next_vals, curr_idx, num_segments=states)
        has_obs = counts > zero_i
        safe_counts = jnp.where(has_obs, counts, one_i).astype(dtype)[:, None]
        means = jnp.where(has_obs[:, None], sums / safe_counts, curr_coord)
        step_defect = jnp.max(
            jnp.where(has_obs[:, None], jnp.abs(means - curr_coord), zero_f)
        )
        return means, step_defect

    conditional, step_defects = jax.vmap(_step_audit, in_axes=(1, 1, 0, 0))(
        paths[:, :-1],
        paths[:, 1:],
        coordinates[:-1],
        coordinates[1:],
    )
    return conditional, jnp.max(step_defects)


def validate_martingale_bridge_paths(
    problem: FinanceMartingaleBridgeProblem,
    path_state_indices: ArrayLike,
    /,
    *,
    validation_id: str,
    independence_id: str,
    training_independence_id: str,
    tolerance: float,
) -> IndependentBridgeValidation:
    """Audit independently supplied state-index paths against marginals and martingality."""
    if not isinstance(problem, FinanceMartingaleBridgeProblem):
        raise TypeError("problem must be a FinanceMartingaleBridgeProblem.")
    raw_paths = jnp.asarray(path_state_indices)
    if jnp.issubdtype(raw_paths.dtype, jnp.bool_) or not jnp.issubdtype(
        raw_paths.dtype, jnp.integer
    ):
        raise TypeError("path_state_indices must have an integer dtype.")
    states = problem.bridge.bridge.num_states
    nodes = problem.bridge.bridge.num_steps + 1
    if raw_paths.ndim != 2 or raw_paths.shape[0] < 1 or raw_paths.shape[1] != nodes:
        raise ValueError("Validation paths must have nonempty (path, time) shape.")
    if bool(jnp.any((raw_paths < 0) | (raw_paths >= states))):
        raise ValueError("Validation path state index is outside the bridge support.")
    paths = raw_paths.astype(jnp.int32)
    tolerance_ = float(tolerance)
    if not isfinite(tolerance_) or tolerance_ < 0.0:
        raise ValueError("tolerance must be finite and nonnegative.")
    identifiers = tuple(
        str(value) for value in (validation_id, independence_id, training_independence_id)
    )
    if any(not value for value in identifiers):
        raise ValueError("Validation and independence IDs must be nonempty.")
    path_count_f = jnp.asarray(paths.shape[0], dtype=jnp.float64)
    empirical_marginals = tuple(
        jnp.bincount(paths[:, node], length=states).astype(jnp.float64) / path_count_f
        for node in range(nodes)
    )
    initial = empirical_marginals[0]
    terminal = empirical_marginals[-1]
    if len(problem.marginals) == nodes:
        endpoint_residual = jnp.max(
            jnp.stack(
                tuple(
                    jnp.sum(jnp.abs(empirical - marginal.probabilities))
                    for empirical, marginal in zip(
                        empirical_marginals, problem.marginals, strict=True
                    )
                )
            )
        )
    else:
        expected_initial = problem.bridge.bridge.initial_probabilities
        expected_terminal = problem.bridge.bridge.terminal_probabilities
        endpoint_residual = jnp.maximum(
            jnp.sum(jnp.abs(initial - expected_initial)),
            jnp.sum(jnp.abs(terminal - expected_terminal)),
        )
    conditional, defect = _vectorized_bridge_conditional_audit(
        paths, problem.bridge.martingale_coordinates, states
    )
    independent = identifiers[1] != identifiers[2]
    tol_f = jnp.asarray(tolerance_, dtype=jnp.float64)
    valid = (
        jnp.asarray(independent, dtype=jnp.bool_)
        & (endpoint_residual <= tol_f)
        & (defect <= tol_f)
    )
    return IndependentBridgeValidation(
        initial,
        terminal,
        conditional,
        endpoint_residual,
        defect,
        paths.shape[0],
        identifiers[0],
        identifiers[1],
        identifiers[2],
        independent,
        valid,
        problem.problem_id,
    )


def _compose_chained_bridge_marginals(
    segment_results: tuple[MartingaleSchrodingerBridgeResult, ...],
    states: int,
    nodes: int,
    max_path_entries: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compose chained transition matrices, marginals, endpoint coupling, and paths."""
    controlled = jnp.stack(
        tuple(res.controlled_transition_probabilities[0] for res in segment_results),
        axis=0,
    )
    pair_probabilities = jnp.stack(
        tuple(res.pair_probabilities[0] for res in segment_results),
        axis=0,
    )
    marginals_list: list[Array] = [segment_results[0].marginal_probabilities[0]]
    endpoint_transition = jnp.eye(states, dtype=jnp.float64)
    for step in range(nodes - 1):
        marginals_list.append(marginals_list[-1] @ controlled[step])
        endpoint_transition = endpoint_transition @ controlled[step]
    marginal_probabilities = jnp.stack(tuple(marginals_list), axis=0)
    endpoint_coupling = marginals_list[0][:, None] * endpoint_transition

    if states**nodes <= max_path_entries:
        path_indices = _path_index_table((states,) * nodes)
        probs = marginals_list[0][path_indices[:, 0]]
        for step in range(nodes - 1):
            probs = (
                probs * controlled[step, path_indices[:, step], path_indices[:, step + 1]]
            )
        path_probabilities = probs
    else:
        path_indices = jnp.zeros((0, nodes), dtype=jnp.int32)
        path_probabilities = jnp.zeros((0,), dtype=jnp.float64)
    return (
        controlled,
        pair_probabilities,
        marginal_probabilities,
        endpoint_coupling,
        path_indices,
        path_probabilities,
    )


def _chained_bridge_entropy(
    marginal_probabilities: Array,
    controlled: Array,
    /,
) -> Array:
    """Compute Markov path Shannon entropy from initial marginal and transitions."""
    zero_f = jnp.asarray(0.0, dtype=jnp.float64)
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    m0 = marginal_probabilities[0]
    m0_pos = m0 > zero_f
    entropy = -jnp.sum(
        jnp.where(m0_pos, m0 * jnp.log(jnp.where(m0_pos, m0, one_f)), zero_f)
    )
    for step in range(controlled.shape[0]):
        p_step = controlled[step]
        p_pos = p_step > zero_f
        cond_ent = -jnp.sum(
            jnp.where(p_pos, p_step * jnp.log(jnp.where(p_pos, p_step, one_f)), zero_f),
            axis=1,
        )
        entropy = entropy + jnp.sum(marginal_probabilities[step] * cond_ent)
    return entropy


def _chained_bridge_histories(
    segment_results: tuple[MartingaleSchrodingerBridgeResult, ...], /
) -> tuple[Array, Array, Array, Array, Array]:
    """Aggregate row residuals and convergence histories across chained bridge segments."""
    ref_row_res = jnp.max(
        jnp.stack(
            tuple(res.diagnostics.reference_row_residual for res in segment_results)
        )
    )
    ctrl_row_res = jnp.max(
        jnp.stack(
            tuple(res.diagnostics.controlled_row_residual for res in segment_results)
        )
    )
    endpoint_hist = jnp.max(
        jnp.stack(
            tuple(res.diagnostics.endpoint_residual_history for res in segment_results),
            axis=0,
        ),
        axis=0,
    )
    mart_hist = jnp.max(
        jnp.stack(
            tuple(res.diagnostics.martingale_defect_history for res in segment_results),
            axis=0,
        ),
        axis=0,
    )
    gap_hist = jnp.sum(
        jnp.stack(
            tuple(res.diagnostics.primal_dual_gap_history for res in segment_results),
            axis=0,
        ),
        axis=0,
    )
    return ref_row_res, ctrl_row_res, endpoint_hist, mart_hist, gap_hist


def _assemble_chained_bridge_diagnostics(
    problem: FinanceMartingaleBridgeProblem,
    segment_results: tuple[MartingaleSchrodingerBridgeResult, ...],
    marginal_probabilities: Array,
    controlled: Array,
    solver: MartingaleSchrodingerBridgeSolver,
    /,
) -> MartingaleBridgeDiagnostics:
    """Aggregate segment bridge diagnostics and check multi-marginal convergence."""
    endpoint_residual = jnp.max(
        jnp.stack(
            tuple(
                jnp.sum(jnp.abs(marginal_probabilities[node] - marginal.probabilities))
                for node, marginal in enumerate(problem.marginals)
            )
        )
    )
    martingale_defect = jnp.max(
        jnp.stack(tuple(res.diagnostics.martingale_defect for res in segment_results))
    )
    primal_rel_ent = jnp.sum(
        jnp.stack(
            tuple(res.diagnostics.primal_relative_entropy for res in segment_results)
        )
    )
    dual_obj = jnp.sum(
        jnp.stack(tuple(res.diagnostics.dual_objective for res in segment_results))
    )
    gap = jnp.abs(primal_rel_ent - dual_obj)
    entropy = _chained_bridge_entropy(marginal_probabilities, controlled)
    ref_row_res, ctrl_row_res, endpoint_hist, mart_hist, gap_hist = (
        _chained_bridge_histories(segment_results)
    )
    feasible = jnp.all(
        jnp.stack(tuple(res.diagnostics.feasible for res in segment_results))
    )
    finite = (
        jnp.all(jnp.stack(tuple(res.diagnostics.finite for res in segment_results)))
        & jnp.isfinite(primal_rel_ent)
        & jnp.isfinite(dual_obj)
        & jnp.isfinite(endpoint_residual)
        & jnp.isfinite(martingale_defect)
    )
    all_converged = jnp.all(jnp.stack(tuple(res.converged for res in segment_results)))
    tol = jnp.asarray(
        min(solver.tolerance, problem.bridge.constraint_tolerance), dtype=jnp.float64
    )
    converged = (
        all_converged
        & feasible
        & finite
        & (endpoint_residual <= tol)
        & (martingale_defect <= tol)
    )
    status = jnp.where(
        ~feasible,
        jnp.asarray(int(MartingaleBridgeStatus.INFEASIBLE_SUPPORT), dtype=jnp.int32),
        jnp.where(
            ~finite,
            jnp.asarray(int(MartingaleBridgeStatus.NONFINITE_ITERATE), dtype=jnp.int32),
            jnp.where(
                converged,
                jnp.asarray(int(MartingaleBridgeStatus.CONVERGED), dtype=jnp.int32),
                jnp.asarray(
                    int(MartingaleBridgeStatus.MAXIMUM_ITERATIONS_REACHED),
                    dtype=jnp.int32,
                ),
            ),
        ),
    )
    iterations = jnp.max(
        jnp.stack(tuple(res.diagnostics.num_iterations for res in segment_results))
    ).astype(jnp.int32)
    first_conv = jnp.where(
        converged,
        jnp.max(
            jnp.stack(
                tuple(
                    res.diagnostics.first_converged_iteration for res in segment_results
                )
            )
        ),
        jnp.asarray(-1, dtype=jnp.int32),
    ).astype(jnp.int32)
    return MartingaleBridgeDiagnostics(
        status,
        iterations,
        first_conv,
        endpoint_residual,
        martingale_defect,
        primal_rel_ent,
        dual_obj,
        gap,
        entropy,
        ref_row_res,
        ctrl_row_res,
        endpoint_hist,
        mart_hist,
        gap_hist,
        feasible,
        finite,
    )


def _assemble_chained_bridge_result(
    problem: FinanceMartingaleBridgeProblem,
    segment_results: tuple[MartingaleSchrodingerBridgeResult, ...],
    solver: MartingaleSchrodingerBridgeSolver,
    /,
) -> MartingaleSchrodingerBridgeResult:
    """Markov-glue pairwise martingale bridge transitions into a multi-marginal bridge."""
    states = problem.bridge.bridge.num_states
    nodes = len(problem.marginals)
    (
        controlled,
        pair_probabilities,
        marginal_probabilities,
        endpoint_coupling,
        path_indices,
        path_probabilities,
    ) = _compose_chained_bridge_marginals(
        segment_results, states, nodes, solver.max_path_entries
    )
    diagnostics = _assemble_chained_bridge_diagnostics(
        problem, segment_results, marginal_probabilities, controlled, solver
    )
    martingale_potential = jnp.stack(
        tuple(res.martingale_potential[0] for res in segment_results), axis=0
    )
    return MartingaleSchrodingerBridgeResult(
        problem.bridge,
        path_indices,
        path_probabilities,
        marginal_probabilities,
        pair_probabilities,
        endpoint_coupling,
        controlled,
        segment_results[0].initial_potential,
        segment_results[-1].terminal_potential,
        martingale_potential,
        diagnostics,
        "chained-multi-marginal-martingale-bridge",
    )


def solve_finance_martingale_bridge(
    problem: FinanceMartingaleBridgeProblem,
    solver: MartingaleSchrodingerBridgeSolver,
    evidence_binding: FinanceEvidenceBinding,
    /,
    *,
    independent_validation: IndependentBridgeValidation | None,
    refinement: MartingaleBridgeRefinementEvidence | None = None,
) -> FinanceMartingaleBridgeResult:
    """Solve a candidate bridge (2- or multi-marginal) and fail closed without validation."""
    if not isinstance(problem, FinanceMartingaleBridgeProblem):
        raise TypeError("problem must be a FinanceMartingaleBridgeProblem.")
    if not isinstance(solver, MartingaleSchrodingerBridgeSolver):
        raise TypeError("solver must be a MartingaleSchrodingerBridgeSolver.")
    if not isinstance(evidence_binding, FinanceEvidenceBinding):
        raise TypeError("evidence_binding must be a FinanceEvidenceBinding.")
    if independent_validation is not None and not isinstance(
        independent_validation, IndependentBridgeValidation
    ):
        raise TypeError("independent_validation has the wrong evidence type.")
    if independent_validation is not None and (
        not problem.problem_id or independent_validation.problem_id != problem.problem_id
    ):
        raise ValueError(
            "independent_validation was produced for a different bridge problem."
        )
    if refinement is not None and not isinstance(
        refinement, MartingaleBridgeRefinementEvidence
    ):
        raise TypeError("refinement has the wrong evidence type.")
    if len(problem.marginals) == 2 or not problem.segment_bridges:
        result = solver(problem.bridge)
        segment_results: tuple[MartingaleSchrodingerBridgeResult, ...] = (result,)
    else:
        segment_results = tuple(solver(segment) for segment in problem.segment_bridges)
        result = _assemble_chained_bridge_result(problem, segment_results, solver)
    validation_ok = (
        jnp.asarray(False, dtype=jnp.bool_)
        if independent_validation is None
        else independent_validation.valid
    )
    refinement_ok = (
        jnp.asarray(True, dtype=jnp.bool_) if refinement is None else refinement.accepted
    )
    accepted = (
        result.successful
        & validation_ok
        & refinement_ok
        & jnp.asarray(_complete_evidence(evidence_binding), dtype=jnp.bool_)
    )
    return FinanceMartingaleBridgeResult(
        problem,
        result,
        independent_validation,
        refinement,
        evidence_binding,
        accepted,
        True,
        segment_results,
    )


def option_marginal_convex_order(
    initial: NumeraireOptionMarginal,
    terminal: NumeraireOptionMarginal,
    /,
    *,
    tolerance: float = 1e-7,
) -> ConvexOrderEvidence:
    """Expose the exact scalar convex-order diagnostic in numeraire units."""
    _same_pricing_semantics(initial, terminal)
    raw = convex_order_evidence(
        initial.probabilities,
        initial.martingale_coordinates,
        terminal.probabilities,
        terminal.martingale_coordinates,
        tolerance=tolerance,
    )
    max_coord = jnp.maximum(
        jnp.max(jnp.abs(initial.martingale_coordinates)),
        jnp.max(jnp.abs(terminal.martingale_coordinates)),
    )
    coord_scale = jnp.where(
        max_coord > jnp.asarray(0.0, dtype=jnp.float64),
        max_coord,
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    tol_f = jnp.asarray(raw.tolerance, dtype=jnp.float64)
    coord_tol = tol_f * coord_scale
    mass_matches = (
        jnp.abs(jnp.sum(initial.probabilities) - jnp.sum(terminal.probabilities)) <= tol_f
    )
    means_match = raw.mean_defect <= coord_tol
    calls_match = (
        raw.minimum_call_value_gap >= -coord_tol
        if raw.criterion_complete
        else jnp.asarray(True, dtype=jnp.bool_)
    )
    feasible = mass_matches & means_match & calls_match
    return eqx.tree_at(lambda ev: ev.feasible, raw, feasible)


__all__ = [
    "BoundKind",
    "FinanceMartingaleBridgeProblem",
    "FinanceMartingaleBridgeResult",
    "FinanceMartingaleTransportProblem",
    "FinanceMartingaleTransportResult",
    "IndependentBridgeValidation",
    "MultiMarginalMOTProblem",
    "MultiMarginalMOTResult",
    "MultiMarginalPayoffKind",
    "MultiMarginalSemiStaticDual",
    "NumeraireOptionMarginal",
    "SemiStaticHedgeDual",
    "bind_multi_marginal_martingale_transport",
    "bind_option_marginals_to_martingale_bridge",
    "bind_option_marginals_to_martingale_transport",
    "extract_option_marginal_bl",
    "option_marginal_convex_order",
    "semi_static_hedge_dual",
    "solve_finance_martingale_bridge",
    "solve_finance_martingale_transport",
    "solve_multi_marginal_martingale_transport",
    "validate_martingale_bridge_paths",
]
