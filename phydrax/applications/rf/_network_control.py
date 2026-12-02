#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Closed-loop RF network control, PHY abstraction, OLLA, and radar-jammer games.

Composes Phydrax's contiguous interval partitioning (:mod:`phydrax.combinatorial`),
semi-orthogonal MU-MIMO clique pairing (:mod:`phydrax.combinatorial`),
alpha-fair power allocation and WMMSE beamforming (:mod:`phydrax.optim`),
and open-loop Nash game problem definitions (:mod:`phydrax.control.games`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ...combinatorial import (
    ContiguousPartitionSpace,
    HybridRidingPeaks,
    initialize_incremental_gram,
    LinearCombinatorialProblem,
    OrthogonalityPairingPlan,
    solve_combinatorial,
)
from ...control import BoundedPathConstraint, DiscreteControlDynamics
from ...control.games import (
    GameConstraintBlock,
    GameConstraintScope,
    GameConstraintSite,
    NonlinearOpenLoopGameProblem,
    OpenLoopGameConstraints,
    PlayerControlPartition,
)
from ...dynamics import (
    DiscreteStepContext,
    DiscreteSystem,
    InputLayout,
    StateLayout,
    TimeGrid,
)
from ...optim import (
    AlphaFairAllocationPlan,
    solve_alpha_fair_allocation,
    solve_wmmse_beamforming,
    WMMSEBeamformingPlan,
)
from ...typing import (
    as_array,
    Bool,
    checked,
    Dim,
    Float64,
    Identifier,
    Int32,
    parse,
    PRNGKey,
    Scalar,
    Scope,
    Size,
)


# ---------------------------------------------------------------------------
# Closed selectors & nominal dimensions
# ---------------------------------------------------------------------------

type PHYAbstractionKind = Literal["eesm", "miesm"]
type SchedulerMode = Literal["contiguous-prg", "mu-mimo-pairing"]
type RadarJammerPayoffKind = Literal["mutual-information", "sinr-sum"]


class UserDim(Dim):
    """Number of candidate or active users in a wireless cell."""


class PRGDim(Dim):
    """Number of physical resource groups (PRGs) along frequency."""


class TTIDim(Dim):
    """Number of transmission time intervals (TTIs) in a closed-loop rollout."""


class SubbandDim(Dim):
    """Number of frequency subbands or spatial beams in a radar-jammer game."""


def _finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite.")
    return out


def _unit_interval_open(value: float, name: str) -> float:
    out = _finite_float(value, name)
    if not 0.0 < out < 1.0:
        raise ValueError(f"{name} must lie strictly inside (0, 1).")
    return out


def _unit_interval_half_open(value: float, name: str) -> float:
    out = _finite_float(value, name)
    if not 0.0 < out <= 1.0:
        raise ValueError(f"{name} must lie in (0, 1].")
    return out


# ---------------------------------------------------------------------------
# PHY Abstraction (EESM / MIESM effective SINR + smooth logistic BLER)
# ---------------------------------------------------------------------------


@final
class PHYAbstractionModel(StrictModule, NonTrainableState):
    """Link-to-system PHY abstraction via EESM or MIESM effective SINR and smooth BLER.

    - ``"eesm"``: Exponential Effective SINR Mapping evaluated via log-sum-exp,
      ``gamma_eff = -beta * ln((1/N) * sum_n exp(-gamma_n / beta))``.
    - ``"miesm"``: Mutual-Information Effective SINR Mapping using the strictly concave,
      closed-form invertible BICM saturation map
      ``I(gamma) = m * (1 - (1 + gamma / beta)^(-1 / m))`` with ``m = log2(M)``,
      whose inverse satisfies ``gamma_eff = beta * (mean(q_n)^(-m) - 1)``.
    """

    __strict_contract__ = True

    kind: PHYAbstractionKind = eqx.field(static=True)
    beta: float = eqx.field(static=True)
    modulation_order: int = eqx.field(static=True)
    bler_midpoint_db: float = eqx.field(static=True)
    bler_slope_db: float = eqx.field(static=True)
    max_spectral_efficiency: float = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: PHYAbstractionKind = "eesm",
        beta: float = 1.5,
        modulation_order: int = 4,
        bler_midpoint_db: float = 5.0,
        bler_slope_db: float = 1.0,
        max_spectral_efficiency: float = 2.0,
    ) -> None:
        parsed_kind = parse(kind, PHYAbstractionKind, "kind")
        beta_v = positive_finite_float(beta, "beta")
        mod_order = positive_integer(modulation_order, "modulation_order")
        if mod_order < 2:
            raise ValueError("modulation_order must be at least 2.")
        mid_db = _finite_float(bler_midpoint_db, "bler_midpoint_db")
        slope_db = positive_finite_float(bler_slope_db, "bler_slope_db")
        max_se = positive_finite_float(max_spectral_efficiency, "max_spectral_efficiency")
        self.kind = parsed_kind
        self.beta = beta_v
        self.modulation_order = mod_order
        self.bler_midpoint_db = mid_db
        self.bler_slope_db = slope_db
        self.max_spectral_efficiency = max_se
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rf-phy-abstraction-model",
                "mapping": parsed_kind,
                "beta": beta_v,
                "modulation_order": mod_order,
                "bler_midpoint_db": mid_db,
                "bler_slope_db": slope_db,
                "max_spectral_efficiency": max_se,
            }
        )

    def effective_sinr_linear(
        self,
        sinr_linear: ArrayLike,
        /,
        *,
        mask: ArrayLike | None = None,
        axis: int = -1,
    ) -> Array:
        """Compress per-resource linear SINRs along ``axis`` to an effective SINR."""
        sinr = jnp.asarray(sinr_linear)
        if jnp.iscomplexobj(sinr):
            raise TypeError("sinr_linear must be real-valued.")
        sinr_f = sinr.astype(jnp.float64)
        if sinr_f.ndim < 1:
            raise ValueError("sinr_linear must have at least one axis.")
        norm_axis = axis % sinr_f.ndim
        nonneg = jnp.maximum(sinr_f, jnp.asarray(0.0, dtype=jnp.float64))
        if mask is None:
            active = jnp.ones(sinr_f.shape, dtype=jnp.bool_)
        else:
            active = jnp.broadcast_to(jnp.asarray(mask, dtype=jnp.bool_), sinr_f.shape)
        count = jnp.sum(active.astype(jnp.float64), axis=norm_axis)
        has_any = count > jnp.asarray(0.0, dtype=jnp.float64)
        safe_count = jnp.maximum(count, jnp.asarray(1.0, dtype=jnp.float64))
        beta_arr = jnp.asarray(self.beta, dtype=jnp.float64)

        match self.kind:
            case "eesm":
                z = -nonneg / beta_arr
                z_masked = jnp.where(active, z, jnp.asarray(-jnp.inf, dtype=jnp.float64))
                z_max = jnp.max(z_masked, axis=norm_axis)
                z_max_safe = jnp.where(
                    has_any, z_max, jnp.asarray(0.0, dtype=jnp.float64)
                )
                exp_shifted = jnp.where(
                    active,
                    jnp.exp(
                        jnp.where(
                            active,
                            z - jnp.expand_dims(z_max_safe, axis=norm_axis),
                            jnp.asarray(0.0, dtype=jnp.float64),
                        )
                    ),
                    jnp.asarray(0.0, dtype=jnp.float64),
                )
                mean_exp = jnp.sum(exp_shifted, axis=norm_axis) / safe_count
                raw_eff = -beta_arr * (
                    z_max_safe
                    + jnp.log(
                        jnp.maximum(mean_exp, jnp.asarray(1.0e-300, dtype=jnp.float64))
                    )
                )
            case "miesm":
                m_bits = jnp.asarray(
                    math.log2(float(self.modulation_order)), dtype=jnp.float64
                )
                inv_m = jnp.asarray(1.0, dtype=jnp.float64) / m_bits
                one = jnp.asarray(1.0, dtype=jnp.float64)
                q_vals = jnp.power(one + nonneg / beta_arr, -inv_m)
                q_sum = jnp.sum(
                    jnp.where(active, q_vals, jnp.asarray(0.0, dtype=jnp.float64)),
                    axis=norm_axis,
                )
                q_bar = jnp.clip(
                    q_sum / safe_count,
                    jnp.asarray(1.0e-15, dtype=jnp.float64),
                    one,
                )
                raw_eff = beta_arr * (jnp.power(q_bar, -m_bits) - one)
            case unreachable:
                assert_never(unreachable)

        return jnp.where(
            has_any,
            jnp.maximum(raw_eff, jnp.asarray(0.0, dtype=jnp.float64)),
            jnp.asarray(0.0, dtype=jnp.float64),
        )

    def effective_sinr_db(
        self,
        sinr_linear: ArrayLike,
        /,
        *,
        mask: ArrayLike | None = None,
        axis: int = -1,
        floor_linear: float = 1.0e-12,
    ) -> Array:
        """Compute effective SINR in dB along ``axis``."""
        floor_v = positive_finite_float(floor_linear, "floor_linear")
        eff_lin = self.effective_sinr_linear(sinr_linear, mask=mask, axis=axis)
        return jnp.asarray(10.0, dtype=jnp.float64) * jnp.log10(
            jnp.maximum(eff_lin, jnp.asarray(floor_v, dtype=jnp.float64))
        )

    def block_error_rate(self, effective_sinr_db: ArrayLike, /) -> Array:
        """Evaluate smooth logistic block error rate ``BLER(sinr_db) in (0, 1)``."""
        sinr_db = jnp.asarray(effective_sinr_db)
        if jnp.iscomplexobj(sinr_db):
            raise TypeError("effective_sinr_db must be real-valued.")
        sinr_f = sinr_db.astype(jnp.float64)
        logit = (
            jnp.asarray(self.bler_midpoint_db, dtype=jnp.float64) - sinr_f
        ) / jnp.asarray(self.bler_slope_db, dtype=jnp.float64)
        return jax.nn.sigmoid(logit)

    def spectral_efficiency(self, effective_sinr_db: ArrayLike, /) -> Array:
        """Compute expected spectral efficiency ``(1 - BLER) * max_se``."""
        bler = self.block_error_rate(effective_sinr_db)
        return (jnp.asarray(1.0, dtype=jnp.float64) - bler) * jnp.asarray(
            self.max_spectral_efficiency, dtype=jnp.float64
        )


# ---------------------------------------------------------------------------
# Outer-Loop Link Adaptation (OLLA)
# ---------------------------------------------------------------------------


@final
class OuterLoopLinkAdaptationState(StrictModule, NonTrainableState):
    """Per-user closed-loop OLLA SINR offset and HARQ ACK/NACK counters."""

    __strict_contract__ = True

    offset_db: Float64[UserDim]
    ack_count: Int32[UserDim]
    nack_count: Int32[UserDim]
    num_users: Size[UserDim] = eqx.field(static=True)

    def __init__(
        self,
        offset_db: ArrayLike,
        ack_count: ArrayLike | None = None,
        nack_count: ArrayLike | None = None,
        /,
    ) -> None:
        scope = Scope()
        off = as_array(offset_db, Float64[UserDim], "offset_db", scope=scope)
        n_users = off.shape[0]
        if n_users < 1:
            raise ValueError("offset_db must contain at least one user.")
        acks = (
            jnp.zeros((n_users,), dtype=jnp.int32)
            if ack_count is None
            else as_array(ack_count, Int32[UserDim], "ack_count", scope=scope)
        )
        nacks = (
            jnp.zeros((n_users,), dtype=jnp.int32)
            if nack_count is None
            else as_array(nack_count, Int32[UserDim], "nack_count", scope=scope)
        )
        self.offset_db = off
        self.ack_count = acks
        self.nack_count = nacks
        self.num_users = n_users

    @classmethod
    def zeros(
        cls,
        num_users: int,
        /,
        *,
        initial_offset_db: float = 0.0,
    ) -> OuterLoopLinkAdaptationState:
        """Initialize an OLLA state for ``num_users`` users."""
        n_u = positive_integer(num_users, "num_users")
        init_off = _finite_float(initial_offset_db, "initial_offset_db")
        return cls(
            jnp.full((n_u,), init_off, dtype=jnp.float64),
            jnp.zeros((n_u,), dtype=jnp.int32),
            jnp.zeros((n_u,), dtype=jnp.int32),
        )


@checked
def step_olla(
    state: OuterLoopLinkAdaptationState,
    ack_mask: ArrayLike,
    /,
    *,
    target_bler: float = 0.1,
    step_down_db: float = 0.5,
    scheduled_mask: ArrayLike | None = None,
    min_offset_db: float = -20.0,
    max_offset_db: float = 20.0,
) -> OuterLoopLinkAdaptationState:
    """Apply one closed-loop OLLA step: ``delta_up = delta_down * (1 - BLER_t) / BLER_t``.

    On NACK (error), ``offset_db`` steps up by ``+delta_up`` for conservative margin;
    on ACK (success), ``offset_db`` steps down by ``-step_down_db`` to recover rate.
    """
    bler_t = _unit_interval_open(target_bler, "target_bler")
    delta_down = positive_finite_float(step_down_db, "step_down_db")
    lo_db = _finite_float(min_offset_db, "min_offset_db")
    hi_db = _finite_float(max_offset_db, "max_offset_db")
    if lo_db > hi_db:
        raise ValueError("min_offset_db must not exceed max_offset_db.")

    ack = jnp.asarray(ack_mask, dtype=jnp.bool_)
    if ack.shape != (state.num_users,):
        raise ValueError(
            f"ack_mask must have shape {(state.num_users,)}; got {ack.shape}."
        )
    if scheduled_mask is None:
        sched = jnp.ones((state.num_users,), dtype=jnp.bool_)
    else:
        sched = jnp.asarray(scheduled_mask, dtype=jnp.bool_)
        if sched.shape != (state.num_users,):
            raise ValueError(
                f"scheduled_mask must have shape {(state.num_users,)}; got {sched.shape}."
            )

    delta_up = delta_down * (1.0 - bler_t) / bler_t
    step = jnp.where(
        ack,
        jnp.asarray(-delta_down, dtype=jnp.float64),
        jnp.asarray(delta_up, dtype=jnp.float64),
    )
    delta = jnp.where(sched, step, jnp.asarray(0.0, dtype=jnp.float64))
    next_offset = jnp.clip(
        state.offset_db + delta,
        jnp.asarray(lo_db, dtype=jnp.float64),
        jnp.asarray(hi_db, dtype=jnp.float64),
    )
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    next_acks = state.ack_count + jnp.where(sched & ack, one_i32, zero_i32)
    next_nacks = state.nack_count + jnp.where(sched & ~ack, one_i32, zero_i32)
    return OuterLoopLinkAdaptationState(next_offset, next_acks, next_nacks)


# ---------------------------------------------------------------------------
# Stateful Multi-TTI Closed-Loop Network Scheduler
# ---------------------------------------------------------------------------


@final
class MultiTTINetworkState(StrictModule, NonTrainableState):
    """Carry state for multi-TTI closed-loop wireless network simulation."""

    __strict_contract__ = True

    average_throughput: Float64[UserDim]
    olla: OuterLoopLinkAdaptationState
    num_users: Size[UserDim] = eqx.field(static=True)

    def __init__(
        self,
        average_throughput: ArrayLike,
        olla: OuterLoopLinkAdaptationState,
        /,
    ) -> None:
        if not isinstance(olla, OuterLoopLinkAdaptationState):
            raise TypeError("olla must be an OuterLoopLinkAdaptationState.")
        scope = Scope()
        avg_tput = as_array(
            average_throughput,
            Float64[UserDim],
            "average_throughput",
            scope=scope,
        )
        if avg_tput.shape[0] != olla.num_users:
            raise ValueError("average_throughput user count must match olla.num_users.")
        self.average_throughput = avg_tput
        self.olla = olla
        self.num_users = olla.num_users

    @classmethod
    def initialize(
        cls,
        num_users: int,
        /,
        *,
        initial_throughput: float = 0.5,
        initial_olla_offset_db: float = 0.0,
    ) -> MultiTTINetworkState:
        """Create a balanced initial multi-TTI state for ``num_users`` users."""
        n_u = positive_integer(num_users, "num_users")
        init_tput = positive_finite_float(initial_throughput, "initial_throughput")
        return cls(
            jnp.full((n_u,), init_tput, dtype=jnp.float64),
            OuterLoopLinkAdaptationState.zeros(
                n_u, initial_offset_db=initial_olla_offset_db
            ),
        )


@final
class MultiTTISchedulerPlan(StrictModule, NonTrainableState):
    """Multi-TTI scheduler composing PF/alpha-fair, PRG/MU-MIMO, PHY, and OLLA."""

    __strict_contract__ = True

    phy_model: PHYAbstractionModel
    alpha_fair_plan: AlphaFairAllocationPlan
    pairing_plan: OrthogonalityPairingPlan
    wmmse_plan: WMMSEBeamformingPlan
    scheduler_mode: SchedulerMode = eqx.field(static=True)
    contiguous_method: HybridRidingPeaks = eqx.field(static=True)
    ewma_beta: float = eqx.field(static=True)
    target_bler: float = eqx.field(static=True)
    olla_step_down_db: float = eqx.field(static=True)
    max_active_users: int | None = eqx.field(static=True)
    throughput_floor: float = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        scheduler_mode: SchedulerMode = "contiguous-prg",
        phy_model: PHYAbstractionModel | None = None,
        alpha_fair_plan: AlphaFairAllocationPlan | None = None,
        contiguous_method: HybridRidingPeaks | None = None,
        pairing_plan: OrthogonalityPairingPlan | None = None,
        wmmse_plan: WMMSEBeamformingPlan | None = None,
        ewma_beta: float = 0.1,
        target_bler: float = 0.1,
        olla_step_down_db: float = 0.5,
        max_active_users: int | None = None,
        throughput_floor: float = 1.0e-3,
    ) -> None:
        parsed_mode = parse(scheduler_mode, SchedulerMode, "scheduler_mode")
        phy = PHYAbstractionModel() if phy_model is None else phy_model
        af_plan = (
            AlphaFairAllocationPlan(alpha=1.0)
            if alpha_fair_plan is None
            else alpha_fair_plan
        )
        contig = (
            HybridRidingPeaks(refinement_sweeps=2)
            if contiguous_method is None
            else contiguous_method
        )
        pair_p = (
            OrthogonalityPairingPlan(
                correlation_threshold=0.45,
                max_group_size=4,
                max_layers_per_group=4,
            )
            if pairing_plan is None
            else pairing_plan
        )
        wmmse_p = (
            WMMSEBeamformingPlan(max_iterations=25) if wmmse_plan is None else wmmse_plan
        )
        if not isinstance(phy, PHYAbstractionModel):
            raise TypeError("phy_model must be a PHYAbstractionModel.")
        if not isinstance(af_plan, AlphaFairAllocationPlan):
            raise TypeError("alpha_fair_plan must be an AlphaFairAllocationPlan.")
        if not isinstance(contig, HybridRidingPeaks):
            raise TypeError("contiguous_method must be a HybridRidingPeaks.")
        if not isinstance(pair_p, OrthogonalityPairingPlan):
            raise TypeError("pairing_plan must be an OrthogonalityPairingPlan.")
        if not isinstance(wmmse_p, WMMSEBeamformingPlan):
            raise TypeError("wmmse_plan must be a WMMSEBeamformingPlan.")

        beta_v = _unit_interval_half_open(ewma_beta, "ewma_beta")
        bler_t = _unit_interval_open(target_bler, "target_bler")
        step_down = positive_finite_float(olla_step_down_db, "olla_step_down_db")
        max_act = (
            None
            if max_active_users is None
            else positive_integer(max_active_users, "max_active_users")
        )
        tput_fl = positive_finite_float(throughput_floor, "throughput_floor")

        self.phy_model = phy
        self.alpha_fair_plan = af_plan
        self.pairing_plan = pair_p
        self.wmmse_plan = wmmse_p
        self.scheduler_mode = parsed_mode
        self.contiguous_method = contig
        self.ewma_beta = beta_v
        self.target_bler = bler_t
        self.olla_step_down_db = step_down
        self.max_active_users = max_act
        self.throughput_floor = tput_fl
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rf-multi-tti-scheduler-plan",
                "scheduler_mode": parsed_mode,
                "phy_plan_id": phy.plan_id,
                "alpha_fair_plan_id": af_plan.plan_id,
                "contiguous_refinement_sweeps": contig.refinement_sweeps,
                "pairing_plan_id": pair_p.plan_id,
                "wmmse_plan_id": wmmse_p.plan_id,
                "ewma_beta": beta_v,
                "target_bler": bler_t,
                "olla_step_down_db": step_down,
                "max_active_users": max_act,
                "throughput_floor": tput_fl,
            }
        )


@final
class MultiTTINetworkResult(StrictModule, NonTrainableState):
    """Per-TTI telemetry and fairness/BLER summary from a closed-loop network rollout."""

    __strict_contract__ = True

    final_state: MultiTTINetworkState
    throughput_history: Float64[TTIDim, UserDim]
    average_throughput_history: Float64[TTIDim, UserDim]
    effective_sinr_db_history: Float64[TTIDim, UserDim]
    olla_offset_db_history: Float64[TTIDim, UserDim]
    bler_history: Float64[TTIDim, UserDim]
    ack_history: Bool[TTIDim, UserDim]
    scheduled_history: Bool[TTIDim, UserDim]
    mean_sum_throughput: Float64[Scalar]
    empirical_bler: Float64[Scalar]
    jain_fairness_index: Float64[Scalar]
    valid: Bool[Scalar]
    num_ttis: Size[TTIDim] = eqx.field(static=True)
    num_users: Size[UserDim] = eqx.field(static=True)
    scheduler_mode: SchedulerMode = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)


def _pf_weights(plan: MultiTTISchedulerPlan, avg_tput: Array) -> Array:
    floored = jnp.maximum(avg_tput, jnp.asarray(plan.throughput_floor, dtype=jnp.float64))
    return jnp.power(floored, jnp.asarray(-plan.alpha_fair_plan.alpha, dtype=jnp.float64))


def _step_contiguous_prg_tti(
    plan: MultiTTISchedulerPlan,
    state: MultiTTINetworkState,
    sinr_unit_ur: Array,
    step_key: Array,
    power_budget: Array,
    space: ContiguousPartitionSpace,
) -> tuple[
    MultiTTINetworkState,
    tuple[Array, Array, Array, Array, Array, Array, Array, Array],
]:
    n_users, n_prgs = sinr_unit_ur.shape
    pf_w = _pf_weights(plan, state.average_throughput)
    rate_est = jnp.log1p(jnp.maximum(sinr_unit_ur, jnp.asarray(0.0, dtype=jnp.float64)))
    utilities = pf_w[:, None] * rate_est
    comb_res = solve_combinatorial(
        LinearCombinatorialProblem(space, -utilities),
        plan.contiguous_method,
    )
    assignments = comb_res.decision.assignments  # (R,)
    user_ids = jnp.arange(n_users, dtype=jnp.int32)[:, None]
    alloc_mask = assignments[None, :] == user_ids  # (U, R)
    prg_counts = jnp.sum(alloc_mask.astype(jnp.float64), axis=-1)
    scheduled = prg_counts > jnp.asarray(0.0, dtype=jnp.float64)

    # Alpha-fair power allocation across scheduled users (unscheduled capped at 0).
    eff_w = jnp.where(scheduled, pf_w, jnp.asarray(1.0e-9, dtype=jnp.float64))
    hi_bounds = jnp.where(scheduled, power_budget, jnp.asarray(0.0, dtype=jnp.float64))
    alloc_res = solve_alpha_fair_allocation(
        plan.alpha_fair_plan,
        eff_w,
        power_budget,
        lower_bounds=jnp.zeros((n_users,), dtype=jnp.float64),
        upper_bounds=hi_bounds,
    )
    safe_prgs = jnp.maximum(prg_counts, jnp.asarray(1.0, dtype=jnp.float64))
    per_prg_power = jnp.where(scheduled, alloc_res.allocation / safe_prgs, 0.0)
    scaled_sinr = sinr_unit_ur * per_prg_power[:, None]
    eff_sinr_db = plan.phy_model.effective_sinr_db(scaled_sinr, mask=alloc_mask, axis=-1)

    operating_sinr_db = eff_sinr_db + state.olla.offset_db
    bler = jnp.where(
        scheduled,
        plan.phy_model.block_error_rate(operating_sinr_db),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    ack = (jr.uniform(step_key, (n_users,), dtype=jnp.float64) >= bler) & scheduled
    prg_frac = prg_counts / jnp.asarray(float(n_prgs), dtype=jnp.float64)
    inst_tput = jnp.where(
        ack,
        prg_frac * jnp.asarray(plan.phy_model.max_spectral_efficiency, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    beta = jnp.asarray(plan.ewma_beta, dtype=jnp.float64)
    next_avg = (
        jnp.asarray(1.0, dtype=jnp.float64) - beta
    ) * state.average_throughput + beta * inst_tput
    next_olla = step_olla(
        state.olla,
        ack,
        target_bler=plan.target_bler,
        step_down_db=plan.olla_step_down_db,
        scheduled_mask=scheduled,
    )
    next_state = MultiTTINetworkState(next_avg, next_olla)
    step_ok = alloc_res.valid & jnp.all(jnp.isfinite(eff_sinr_db))
    return next_state, (
        inst_tput,
        next_avg,
        eff_sinr_db,
        next_olla.offset_db,
        bler,
        ack,
        scheduled,
        step_ok,
    )


def _step_mu_mimo_tti(
    plan: MultiTTISchedulerPlan,
    pairing_plan: OrthogonalityPairingPlan,
    state: MultiTTINetworkState,
    h_mimo: Array,
    step_key: Array,
    power_budget: Array,
    noise_variance: Array,
) -> tuple[
    MultiTTINetworkState,
    tuple[Array, Array, Array, Array, Array, Array, Array, Array],
]:
    n_users = h_mimo.shape[0]
    pf_w = _pf_weights(plan, state.average_throughput)
    # Pair semi-orthogonal users using their primary receive-antenna channel vector.
    signatures = h_mimo[:, 0, :]
    gram_state = initialize_incremental_gram(signatures)
    pairing_res = pairing_plan.pair(gram_state, weights=pf_w)
    scheduled = pairing_res.entity_group == jnp.asarray(0, dtype=jnp.int32)
    h_active = jnp.where(
        scheduled[:, None, None],
        h_mimo,
        jnp.zeros_like(h_mimo),
    )
    wmmse_res = solve_wmmse_beamforming(
        plan.wmmse_plan,
        h_active,
        power_budget,
        noise_variance,
        user_weights=pf_w,
        num_streams=1,
    )
    # WMMSE user_rates are in nats (ln(1 + SINR)); convert back to linear SINR.
    sinr_lin = jnp.where(
        scheduled,
        jnp.expm1(jnp.maximum(wmmse_res.user_rates, jnp.asarray(0.0, dtype=jnp.float64))),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    eff_sinr_db = plan.phy_model.effective_sinr_db(
        sinr_lin[:, None], mask=scheduled[:, None], axis=-1
    )
    operating_sinr_db = eff_sinr_db + state.olla.offset_db
    bler = jnp.where(
        scheduled,
        plan.phy_model.block_error_rate(operating_sinr_db),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    ack = (jr.uniform(step_key, (n_users,), dtype=jnp.float64) >= bler) & scheduled
    inst_tput = jnp.where(
        ack,
        jnp.asarray(plan.phy_model.max_spectral_efficiency, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    beta = jnp.asarray(plan.ewma_beta, dtype=jnp.float64)
    next_avg = (
        jnp.asarray(1.0, dtype=jnp.float64) - beta
    ) * state.average_throughput + beta * inst_tput
    next_olla = step_olla(
        state.olla,
        ack,
        target_bler=plan.target_bler,
        step_down_db=plan.olla_step_down_db,
        scheduled_mask=scheduled,
    )
    next_state = MultiTTINetworkState(next_avg, next_olla)
    step_ok = wmmse_res.valid & jnp.all(jnp.isfinite(eff_sinr_db))
    return next_state, (
        inst_tput,
        next_avg,
        eff_sinr_db,
        next_olla.offset_db,
        bler,
        ack,
        scheduled,
        step_ok,
    )


def _summarize_tti_rollout(
    plan: MultiTTISchedulerPlan,
    final_state: MultiTTINetworkState,
    outputs: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    n_ttis: int,
    n_users: int,
) -> MultiTTINetworkResult:
    tput_h, avg_h, sinr_h, olla_h, bler_h, ack_h, sched_h, ok_h = outputs
    mean_sum_tput = jnp.mean(jnp.sum(tput_h, axis=-1))
    total_sched = jnp.sum(sched_h.astype(jnp.float64))
    total_nack = jnp.sum((sched_h & ~ack_h).astype(jnp.float64))
    empirical_bler = total_nack / jnp.maximum(
        total_sched, jnp.asarray(1.0, dtype=jnp.float64)
    )
    mean_user_tput = jnp.mean(tput_h, axis=0)
    sum_t = jnp.sum(mean_user_tput)
    sum_t_sq = jnp.sum(mean_user_tput * mean_user_tput)
    jain = (sum_t * sum_t) / jnp.maximum(
        jnp.asarray(float(n_users), dtype=jnp.float64) * sum_t_sq,
        jnp.asarray(1.0e-30, dtype=jnp.float64),
    )
    return MultiTTINetworkResult(
        final_state=final_state,
        throughput_history=tput_h,
        average_throughput_history=avg_h,
        effective_sinr_db_history=sinr_h,
        olla_offset_db_history=olla_h,
        bler_history=bler_h,
        ack_history=ack_h,
        scheduled_history=sched_h,
        mean_sum_throughput=mean_sum_tput,
        empirical_bler=empirical_bler,
        jain_fairness_index=jain,
        valid=jnp.all(ok_h),
        num_ttis=n_ttis,
        num_users=n_users,
        scheduler_mode=plan.scheduler_mode,
        plan_id=plan.plan_id,
    )


@checked
def run_multi_tti_network_loop(
    plan: MultiTTISchedulerPlan,
    channels_by_tti: ArrayLike,
    /,
    *,
    power_budget: float = 1.0,
    noise_variance: float = 0.1,
    initial_state: MultiTTINetworkState | None = None,
    key: PRNGKey | None = None,
) -> MultiTTINetworkResult:
    """Run a stateful multi-TTI closed-loop wireless network rollout over ``lax.scan``.

    - In ``"contiguous-prg"`` mode, ``channels_by_tti`` has shape ``(T, U, R)`` containing
      per-PRG channel gains (real positive power gains or complex channel amplitudes).
      Each TTI runs ``HybridRidingPeaks`` contiguous PRG partitioning,
      ``solve_alpha_fair_allocation``, ``PHYAbstractionModel``, and ``step_olla``.
    - In ``"mu-mimo-pairing"`` mode, ``channels_by_tti`` has shape ``(T, U, N_r, N_t)``
      containing complex (or real) MIMO user channels. Each TTI runs
      ``OrthogonalityPairingPlan``, ``solve_wmmse_beamforming``,
      ``PHYAbstractionModel``, and ``step_olla``.
    """
    p_bud = positive_finite_float(power_budget, "power_budget")
    n_var = positive_finite_float(noise_variance, "noise_variance")
    ch = jnp.asarray(channels_by_tti)
    rng_key = jr.key(0) if key is None else key

    match plan.scheduler_mode:
        case "contiguous-prg":
            if ch.ndim != 3 or ch.shape[0] < 1 or ch.shape[1] < 1 or ch.shape[2] < 1:
                raise ValueError(
                    "contiguous-prg mode requires channels_by_tti of shape (T, U, R)."
                )
            n_ttis, n_users, n_prgs = ch.shape
            gain_ur = (
                jnp.real(ch * jnp.conj(ch)).astype(jnp.float64)
                if jnp.iscomplexobj(ch)
                else jnp.maximum(
                    ch.astype(jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)
                )
            )
            sinr_unit = gain_ur / jnp.asarray(n_var, dtype=jnp.float64)
            init_state = (
                MultiTTINetworkState.initialize(n_users)
                if initial_state is None
                else initial_state
            )
            if init_state.num_users != n_users:
                raise ValueError("initial_state.num_users must match channels_by_tti.")
            max_act = (
                min(n_users, n_prgs)
                if plan.max_active_users is None
                else min(plan.max_active_users, n_users, n_prgs)
            )
            space = ContiguousPartitionSpace(n_users, n_prgs, max_active_agents=max_act)
            p_arr = jnp.asarray(p_bud, dtype=jnp.float64)
            step_keys = jr.split(rng_key, n_ttis)
            final_state, outputs = jax.lax.scan(
                lambda st, item: _step_contiguous_prg_tti(
                    plan, st, item[0], item[1], p_arr, space
                ),
                init_state,
                (sinr_unit, step_keys),
            )
            return _summarize_tti_rollout(plan, final_state, outputs, n_ttis, n_users)

        case "mu-mimo-pairing":
            if ch.ndim != 4 or ch.shape[0] < 1 or ch.shape[1] < 1:
                raise ValueError(
                    "mu-mimo-pairing requires channels_by_tti shape (T, U, N_r, N_t)."
                )
            n_ttis, n_users = ch.shape[0], ch.shape[1]
            h_complex = (
                ch.astype(jnp.complex128)
                if jnp.iscomplexobj(ch)
                else ch.astype(jnp.float64).astype(jnp.complex128)
            )
            init_state = (
                MultiTTINetworkState.initialize(n_users)
                if initial_state is None
                else initial_state
            )
            if init_state.num_users != n_users:
                raise ValueError("initial_state.num_users must match channels_by_tti.")
            p_arr = jnp.asarray(p_bud, dtype=jnp.float64)
            n_arr = jnp.asarray(n_var, dtype=jnp.float64)
            # Ensure max_layers_per_group is concrete before tracing inside lax.scan.
            base_pair = plan.pairing_plan
            scan_pair = (
                OrthogonalityPairingPlan(
                    correlation_threshold=base_pair.correlation_threshold,
                    max_group_size=base_pair.max_group_size,
                    max_layers_per_group=min(base_pair.max_group_size, n_users),
                    max_groups=base_pair.max_groups,
                    scoring_mode=base_pair.scoring_mode,
                    noise_variance=base_pair.noise_variance,
                )
                if base_pair.max_layers_per_group is None
                else base_pair
            )
            step_keys = jr.split(rng_key, n_ttis)
            final_state, outputs = jax.lax.scan(
                lambda st, item: _step_mu_mimo_tti(
                    plan, scan_pair, st, item[0], item[1], p_arr, n_arr
                ),
                init_state,
                (h_complex, step_keys),
            )
            return _summarize_tti_rollout(plan, final_state, outputs, n_ttis, n_users)

        case unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# Cognitive Radar vs. Jammer Zero-Sum Minimax Game
# ---------------------------------------------------------------------------


@final
class CognitiveRadarJammerGamePlan(StrictModule, NonTrainableState):
    """Differentiable zero-sum cognitive radar vs. jammer power-allocation game.

    Radar chooses subband/beam power ``p in Delta(P_R)`` to maximize ``J(p, q)``
    while the jammer chooses interference ``q in Delta(P_J)`` to minimize ``J(p, q)``:

    - ``"mutual-information"``: ``sum_k ln(1 + g_k p_k / (sigma_k^2 + h_k q_k))``
    - ``"sinr-sum"``: ``sum_k g_k p_k / (sigma_k^2 + h_k q_k)``

    Solved via entropic Mirror-Prox extragradient on the product simplex with exact
    water-filling best-response verification and direct export to
    :class:`phydrax.control.games.NonlinearOpenLoopGameProblem`.
    """

    __strict_contract__ = True

    payoff: RadarJammerPayoffKind = eqx.field(static=True)
    radar_power_budget: float = eqx.field(static=True)
    jammer_power_budget: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    step_size: float | None = eqx.field(static=True)
    bisection_steps: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        payoff: RadarJammerPayoffKind = "mutual-information",
        radar_power_budget: float = 1.0,
        jammer_power_budget: float = 1.0,
        max_iterations: int = 400,
        step_size: float | None = None,
        bisection_steps: int = 64,
        tolerance: float = 1.0e-5,
    ) -> None:
        parsed_payoff = parse(payoff, RadarJammerPayoffKind, "payoff")
        p_r = positive_finite_float(radar_power_budget, "radar_power_budget")
        p_j = positive_finite_float(jammer_power_budget, "jammer_power_budget")
        n_iter = positive_integer(max_iterations, "max_iterations")
        eta = None if step_size is None else positive_finite_float(step_size, "step_size")
        n_bis = positive_integer(bisection_steps, "bisection_steps")
        tol = positive_finite_float(tolerance, "tolerance")
        self.payoff = parsed_payoff
        self.radar_power_budget = p_r
        self.jammer_power_budget = p_j
        self.max_iterations = n_iter
        self.step_size = eta
        self.bisection_steps = n_bis
        self.tolerance = tol
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rf-cognitive-radar-jammer-game-plan",
                "payoff": parsed_payoff,
                "radar_power_budget": p_r,
                "jammer_power_budget": p_j,
                "max_iterations": n_iter,
                "step_size": eta,
                "bisection_steps": n_bis,
                "tolerance": tol,
            }
        )

    def payoff_value(
        self,
        radar_power: ArrayLike,
        jammer_power: ArrayLike,
        radar_gains: ArrayLike,
        jammer_gains: ArrayLike,
        noise_powers: ArrayLike,
        /,
    ) -> Array:
        """Evaluate zero-sum payoff ``J(p, q)`` (radar maximizes, jammer minimizes)."""
        p = jnp.asarray(radar_power, dtype=jnp.float64)
        q = jnp.asarray(jammer_power, dtype=jnp.float64)
        g = jnp.asarray(radar_gains, dtype=jnp.float64)
        h = jnp.asarray(jammer_gains, dtype=jnp.float64)
        s = jnp.asarray(noise_powers, dtype=jnp.float64)
        return _radar_jammer_payoff(self.payoff, p, q, g, h, s)

    def to_open_loop_game_problem(
        self,
        radar_gains: ArrayLike,
        jammer_gains: ArrayLike,
        noise_powers: ArrayLike,
        /,
        *,
        problem_id: str = "cognitive-radar-jammer-game",
    ) -> NonlinearOpenLoopGameProblem:
        """Export this zero-sum game as a canonical ``NonlinearOpenLoopGameProblem``."""
        g, h, s = _parse_game_channel_arrays(radar_gains, jammer_gains, noise_powers)
        n_sub = g.shape[0]
        payoff_kind = self.payoff
        p_r = jnp.asarray(self.radar_power_budget, dtype=jnp.float64)
        p_j = jnp.asarray(self.jammer_power_budget, dtype=jnp.float64)
        partition = PlayerControlPartition(("radar", "jammer"), (n_sub, n_sub))

        def transition(
            context: DiscreteStepContext,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del context, control, args
            return state

        def radar_stage_cost(
            context: DiscreteStepContext,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del context, state, args
            return -_radar_jammer_payoff(
                payoff_kind, control[:n_sub], control[n_sub:], g, h, s
            )

        def jammer_stage_cost(
            context: DiscreteStepContext,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del context, state, args
            return _radar_jammer_payoff(
                payoff_kind, control[:n_sub], control[n_sub:], g, h, s
            )

        def zero_terminal(time: Array, state: Array, args: None) -> Array:
            del time, state, args
            return jnp.asarray(0.0, dtype=jnp.float64)

        def radar_budget_res(
            time: Array,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del time, state, args
            return jnp.sum(control[:n_sub]) - p_r

        def jammer_budget_res(
            time: Array,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del time, state, args
            return jnp.sum(control[n_sub:]) - p_j

        def radar_nonneg_res(
            time: Array,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del time, state, args
            return -control[:n_sub]

        def jammer_nonneg_res(
            time: Array,
            state: Array,
            control: Array,
            args: None,
        ) -> Array:
            del time, state, args
            return -control[n_sub:]

        blocks = (
            GameConstraintBlock(
                BoundedPathConstraint(
                    radar_budget_res,
                    lower=0.0,
                    upper=0.0,
                    constraint_id=f"{problem_id}:radar-budget",
                ),
                scope=GameConstraintScope.PLAYER_LOCAL,
                participants=("radar",),
                owner="radar",
                site=GameConstraintSite.PATH,
                equality=True,
                residual_shape=(),
                time_dependent=False,
                state_dependent=False,
                control_dependencies=("radar",),
            ),
            GameConstraintBlock(
                BoundedPathConstraint(
                    jammer_budget_res,
                    lower=0.0,
                    upper=0.0,
                    constraint_id=f"{problem_id}:jammer-budget",
                ),
                scope=GameConstraintScope.PLAYER_LOCAL,
                participants=("jammer",),
                owner="jammer",
                site=GameConstraintSite.PATH,
                equality=True,
                residual_shape=(),
                time_dependent=False,
                state_dependent=False,
                control_dependencies=("jammer",),
            ),
            GameConstraintBlock(
                BoundedPathConstraint(
                    radar_nonneg_res,
                    lower=-jnp.inf,
                    upper=0.0,
                    constraint_id=f"{problem_id}:radar-nonneg",
                ),
                scope=GameConstraintScope.PLAYER_LOCAL,
                participants=("radar",),
                owner="radar",
                site=GameConstraintSite.PATH,
                equality=False,
                residual_shape=(n_sub,),
                time_dependent=False,
                state_dependent=False,
                control_dependencies=("radar",),
            ),
            GameConstraintBlock(
                BoundedPathConstraint(
                    jammer_nonneg_res,
                    lower=-jnp.inf,
                    upper=0.0,
                    constraint_id=f"{problem_id}:jammer-nonneg",
                ),
                scope=GameConstraintScope.PLAYER_LOCAL,
                participants=("jammer",),
                owner="jammer",
                site=GameConstraintSite.PATH,
                equality=False,
                residual_shape=(n_sub,),
                time_dependent=False,
                state_dependent=False,
                control_dependencies=("jammer",),
            ),
        )
        system = DiscreteSystem(
            transition,
            state_layout=StateLayout((1,)),
            input_layout=InputLayout((2 * n_sub,), roles="control"),
            system_id=f"{problem_id}:dynamics",
        )
        return NonlinearOpenLoopGameProblem(
            DiscreteControlDynamics(system),
            TimeGrid(
                jnp.asarray([0.0, 1.0], dtype=jnp.float64),
                time_id=f"{problem_id}:time",
            ),
            jnp.zeros((1,), dtype=jnp.float64),
            partition,
            stage_costs=(radar_stage_cost, jammer_stage_cost),
            terminal_costs=(zero_terminal, zero_terminal),
            constraints=OpenLoopGameConstraints(partition, blocks),
            problem_id=problem_id,
        )


@final
class RadarJammerMinimaxResult(StrictModule, NonTrainableState):
    """Nash saddle-point solution and exact best-response duality-gap evidence."""

    __strict_contract__ = True

    radar_power: Float64[SubbandDim]
    jammer_power: Float64[SubbandDim]
    subband_sinr: Float64[SubbandDim]
    saddle_value: Float64[Scalar]
    radar_best_response: Float64[SubbandDim]
    jammer_best_response: Float64[SubbandDim]
    radar_best_response_gap: Float64[Scalar]
    jammer_best_response_gap: Float64[Scalar]
    best_response_gap: Float64[Scalar]
    converged: Bool[Scalar]
    valid: Bool[Scalar]
    num_subbands: Size[SubbandDim] = eqx.field(static=True)
    payoff: RadarJammerPayoffKind = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)


def _parse_game_channel_arrays(
    radar_gains: ArrayLike,
    jammer_gains: ArrayLike,
    noise_powers: ArrayLike,
) -> tuple[Array, Array, Array]:
    scope = Scope()
    g = as_array(radar_gains, Float64[SubbandDim], "radar_gains", scope=scope)
    h = as_array(jammer_gains, Float64[SubbandDim], "jammer_gains", scope=scope)
    s = as_array(noise_powers, Float64[SubbandDim], "noise_powers", scope=scope)
    if g.shape[0] < 1:
        raise ValueError("radar_gains must contain at least one subband.")
    return g, h, s


def _radar_jammer_payoff(
    kind: RadarJammerPayoffKind,
    p: Array,
    q: Array,
    g: Array,
    h: Array,
    s: Array,
) -> Array:
    denom = jnp.maximum(s + h * q, jnp.asarray(1.0e-30, dtype=jnp.float64))
    sinr = (g * p) / denom
    match kind:
        case "mutual-information":
            return jnp.sum(
                jnp.log1p(jnp.maximum(sinr, jnp.asarray(0.0, dtype=jnp.float64)))
            )
        case "sinr-sum":
            return jnp.sum(sinr)
        case unreachable:
            assert_never(unreachable)


def _radar_jammer_grads(
    kind: RadarJammerPayoffKind,
    p: Array,
    q: Array,
    g: Array,
    h: Array,
    s: Array,
) -> tuple[Array, Array]:
    denom = jnp.maximum(s + h * q, jnp.asarray(1.0e-30, dtype=jnp.float64))
    match kind:
        case "mutual-information":
            num_plus = denom + g * p
            grad_p = g / num_plus
            grad_q = -(h * g * p) / (denom * num_plus)
            return grad_p, grad_q
        case "sinr-sum":
            grad_p = g / denom
            grad_q = -(h * g * p) / (denom * denom)
            return grad_p, grad_q
        case unreachable:
            assert_never(unreachable)


def _bisect_monotone_decreasing(
    eval_sum: Callable[[Array], Array],
    target: Array,
    lo_init: Array,
    hi_init: Array,
    n_steps: int,
) -> Array:
    """Bisect a decreasing positive function ``eval_sum(lam) == target``."""

    def body(
        carry: tuple[Array, Array], _unused: None
    ) -> tuple[tuple[Array, Array], None]:
        lo, hi = carry
        mid = jnp.asarray(0.5, dtype=jnp.float64) * (lo + hi)
        val = eval_sum(mid)
        too_high = val > target
        return (jnp.where(too_high, mid, lo), jnp.where(too_high, hi, mid)), None

    (lo_f, hi_f), _ = jax.lax.scan(
        body, (lo_init, hi_init), xs=None, length=nonnegative_integer(n_steps, "n_steps")
    )
    return jnp.asarray(0.5, dtype=jnp.float64) * (lo_f + hi_f)


def _exact_radar_best_response(
    plan: CognitiveRadarJammerGamePlan,
    q: Array,
    g: Array,
    h: Array,
    s: Array,
) -> Array:
    """Compute exact radar best response ``argmax_{p in Delta(P_R)} J(p, q)``."""
    p_r = jnp.asarray(plan.radar_power_budget, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    denom = jnp.maximum(s + h * q, jnp.asarray(1.0e-30, dtype=jnp.float64))
    match plan.payoff:
        case "sinr-sum":
            best_k = jnp.argmax(g / denom)
            return jax.nn.one_hot(best_k, g.shape[0], dtype=jnp.float64) * p_r
        case "mutual-information":
            # Water-filling: p_k(water_level) = max(0, water_level - denom_k / g_k)
            floor_k = denom / jnp.maximum(g, jnp.asarray(1.0e-30, dtype=jnp.float64))
            w_lo = jnp.min(floor_k)
            w_hi = jnp.max(floor_k) + p_r

            def body(
                carry: tuple[Array, Array], _unused: None
            ) -> tuple[tuple[Array, Array], None]:
                lo, hi = carry
                mid = jnp.asarray(0.5, dtype=jnp.float64) * (lo + hi)
                tot = jnp.sum(jnp.maximum(zero, mid - floor_k))
                too_low = tot < p_r
                return (jnp.where(too_low, mid, lo), jnp.where(too_low, hi, mid)), None

            (lo_f, hi_f), _ = jax.lax.scan(
                body, (w_lo, w_hi), xs=None, length=plan.bisection_steps
            )
            w_star = jnp.asarray(0.5, dtype=jnp.float64) * (lo_f + hi_f)
            return jnp.maximum(zero, w_star - floor_k)
        case unreachable:
            assert_never(unreachable)


def _exact_jammer_best_response(
    plan: CognitiveRadarJammerGamePlan,
    p: Array,
    g: Array,
    h: Array,
    s: Array,
) -> Array:
    """Compute exact jammer best response ``argmin_{q in Delta(P_J)} J(p, q)``."""
    p_j = jnp.asarray(plan.jammer_power_budget, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    tiny = jnp.asarray(1.0e-30, dtype=jnp.float64)
    h_safe = jnp.maximum(h, tiny)
    s_safe = jnp.maximum(s, tiny)
    c_k = jnp.maximum(g * p, zero)

    match plan.payoff:
        case "mutual-information":
            max_slope = jnp.max((h_safe * c_k) / (s_safe * (s_safe + c_k)))
            min_slope = jnp.min(
                (h_safe * c_k) / ((s_safe + h_safe * p_j) * (s_safe + h_safe * p_j + c_k))
            )

            def q_of_lam(lam: Array) -> Array:
                lam_s = jnp.maximum(lam, tiny)
                disc = (
                    c_k * c_k
                    + jnp.asarray(4.0, dtype=jnp.float64) * (h_safe * c_k) / lam_s
                )
                u_k = jnp.asarray(0.5, dtype=jnp.float64) * (-c_k + jnp.sqrt(disc))
                return jnp.maximum(zero, (u_k - s_safe) / h_safe)

            lam_star = _bisect_monotone_decreasing(
                lambda lam: jnp.sum(q_of_lam(lam)),
                p_j,
                jnp.maximum(min_slope * jnp.asarray(0.5, dtype=jnp.float64), tiny),
                jnp.maximum(max_slope * jnp.asarray(2.0, dtype=jnp.float64), tiny),
                plan.bisection_steps,
            )
            raw_q = q_of_lam(lam_star)
        case "sinr-sum":
            max_slope = jnp.max((h_safe * c_k) / (s_safe * s_safe))
            min_slope = jnp.min((h_safe * c_k) / ((s_safe + h_safe * p_j) ** 2))

            def q_of_lam_sinr(lam: Array) -> Array:
                lam_s = jnp.maximum(lam, tiny)
                return jnp.maximum(
                    zero, (jnp.sqrt((h_safe * c_k) / lam_s) - s_safe) / h_safe
                )

            lam_star = _bisect_monotone_decreasing(
                lambda lam: jnp.sum(q_of_lam_sinr(lam)),
                p_j,
                jnp.maximum(min_slope * jnp.asarray(0.5, dtype=jnp.float64), tiny),
                jnp.maximum(max_slope * jnp.asarray(2.0, dtype=jnp.float64), tiny),
                plan.bisection_steps,
            )
            raw_q = q_of_lam_sinr(lam_star)
        case unreachable:
            assert_never(unreachable)

    total_q = jnp.sum(raw_q)
    uniform_q = jnp.full_like(
        raw_q, p_j / jnp.asarray(float(raw_q.shape[0]), dtype=jnp.float64)
    )
    return jnp.where(
        total_q > tiny, raw_q * (p_j / jnp.maximum(total_q, tiny)), uniform_q
    )


def _initial_mirror_prox_step_size(
    plan: CognitiveRadarJammerGamePlan,
    g: Array,
    h: Array,
    s: Array,
) -> Array:
    if plan.step_size is not None:
        return jnp.asarray(plan.step_size, dtype=jnp.float64)
    p_r = jnp.asarray(plan.radar_power_budget, dtype=jnp.float64)
    p_j = jnp.asarray(plan.jammer_power_budget, dtype=jnp.float64)
    inv_k = jnp.asarray(1.0 / float(g.shape[0]), dtype=jnp.float64)
    # Typical simplex-interior l1 -> l_inf smoothness scale of J(P_R x, P_J y).
    denom_mid = jnp.maximum(
        s + h * (p_j * inv_k) + g * (p_r * inv_k),
        jnp.asarray(1.0e-12, dtype=jnp.float64),
    )
    l_est = jnp.max((g * p_r + h * p_j) / denom_mid)
    return jnp.asarray(0.5, dtype=jnp.float64) / jnp.maximum(
        l_est, jnp.asarray(1.0, dtype=jnp.float64)
    )


def _solve_sinr_sum_saddle(
    plan: CognitiveRadarJammerGamePlan,
    g: Array,
    h: Array,
    s: Array,
) -> tuple[Array, Array]:
    """Solve exact minimax saddle for ``sum_k g_k p_k / (s_k + h_k q_k)``."""
    p_r = jnp.asarray(plan.radar_power_budget, dtype=jnp.float64)
    p_j = jnp.asarray(plan.jammer_power_budget, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    tiny = jnp.asarray(1.0e-30, dtype=jnp.float64)
    h_safe = jnp.maximum(h, tiny)
    s_safe = jnp.maximum(s, tiny)
    # Minimax level v* = max_k g_k / (s_k + h_k q_k*): q_k = max(0, (g_k/v - s_k)/h_k).
    v_lo = jnp.min(g / (s_safe + h_safe * p_j)) * jnp.asarray(0.5, dtype=jnp.float64)
    v_hi = jnp.max(g / s_safe) * jnp.asarray(1.01, dtype=jnp.float64)

    def q_of_v(v_level: Array) -> Array:
        v_s = jnp.maximum(v_level, tiny)
        return jnp.maximum(zero, (g / v_s - s_safe) / h_safe)

    v_star = _bisect_monotone_decreasing(
        lambda v_lvl: jnp.sum(q_of_v(v_lvl)),
        p_j,
        jnp.maximum(v_lo, tiny),
        jnp.maximum(v_hi, tiny),
        plan.bisection_steps,
    )
    q_raw = q_of_v(v_star)
    q_sum = jnp.sum(q_raw)
    q_star = q_raw * (p_j / jnp.maximum(q_sum, tiny))

    # KKT wrt q: on jammed subbands (q_k* > 0), p_k* is proportional to g_k / h_k.
    tol_q = p_j * jnp.asarray(1.0e-12, dtype=jnp.float64)
    active = q_star > tol_q
    ratio = g / h_safe
    p_weights = jnp.where(active, ratio, zero)
    w_tot = jnp.sum(p_weights)
    fallback_idx = jnp.argmax(g / (s_safe + h_safe * q_star))
    fallback_p = jax.nn.one_hot(fallback_idx, g.shape[0], dtype=jnp.float64) * p_r
    p_star = jnp.where(
        w_tot > tiny,
        p_weights * (p_r / jnp.maximum(w_tot, tiny)),
        fallback_p,
    )
    return p_star, q_star


def _solve_mutual_info_mirror_prox(
    plan: CognitiveRadarJammerGamePlan,
    g: Array,
    h: Array,
    s: Array,
) -> tuple[Array, Array, Array, Array]:
    """Solve concave-convex mutual-information game via adaptive entropic Mirror-Prox."""
    n_sub = g.shape[0]
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    p_r = jnp.asarray(plan.radar_power_budget, dtype=jnp.float64)
    p_j = jnp.asarray(plan.jammer_power_budget, dtype=jnp.float64)
    eta_init = jax.lax.stop_gradient(_initial_mirror_prox_step_size(plan, g, h, s))
    fixed_step = plan.step_size is not None

    init_prob = jnp.full(
        (n_sub,),
        jnp.asarray(1.0 / float(n_sub), dtype=jnp.float64),
        dtype=jnp.float64,
    )
    burn_in = plan.max_iterations // 2

    def mp_step(
        carry: tuple[Array, Array, Array, Array, Array, Array], iter_idx: Array
    ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], None]:
        x, y, x_sum, y_sum, w_sum, eta_cur = carry
        eta_use = jax.lax.stop_gradient(eta_cur)
        gp, gq = _radar_jammer_grads(plan.payoff, p_r * x, p_j * y, g, h, s)
        x_mid = _entropic_prox_simplex(x, p_r * gp, eta_use)
        y_mid = _entropic_prox_simplex(y, -p_j * gq, eta_use)
        gp_m, gq_m = _radar_jammer_grads(plan.payoff, p_r * x_mid, p_j * y_mid, g, h, s)
        # Local simplex operator smoothness check for adaptive step size.
        dz_l1 = jnp.sum(jnp.abs(x_mid - x)) + jnp.sum(jnp.abs(y_mid - y))
        dg_linf = jnp.maximum(
            jnp.max(jnp.abs(p_r * (gp_m - gp))),
            jnp.max(jnp.abs(p_j * (gq_m - gq))),
        )
        stable = eta_use * dg_linf <= jnp.asarray(0.85, dtype=jnp.float64) * jnp.maximum(
            dz_l1, jnp.asarray(1.0e-15, dtype=jnp.float64)
        )
        x_cand = _entropic_prox_simplex(x, p_r * gp_m, eta_use)
        y_cand = _entropic_prox_simplex(y, -p_j * gq_m, eta_use)
        if fixed_step:
            x_next, y_next, eta_next = x_cand, y_cand, eta_use
        else:
            x_next = jnp.where(stable, x_cand, x)
            y_next = jnp.where(stable, y_cand, y)
            eta_grown = jnp.minimum(
                eta_use * jnp.asarray(1.05, dtype=jnp.float64),
                jnp.asarray(2.0, dtype=jnp.float64),
            )
            eta_shrunk = jnp.maximum(
                eta_use * jnp.asarray(0.5, dtype=jnp.float64),
                jnp.asarray(1.0e-5, dtype=jnp.float64),
            )
            eta_next = jax.lax.stop_gradient(jnp.where(stable, eta_grown, eta_shrunk))
        take = (
            (iter_idx >= jnp.asarray(burn_in, dtype=jnp.int32))
            & (stable | jnp.asarray(fixed_step, dtype=jnp.bool_))
        ).astype(jnp.float64)
        return (
            x_next,
            y_next,
            x_sum + take * x_mid,
            y_sum + take * y_mid,
            w_sum + take,
            eta_next,
        ), None

    (x_last, y_last, x_sum, y_sum, w_sum, _), _ = jax.lax.scan(
        mp_step,
        (
            init_prob,
            init_prob,
            jnp.zeros((n_sub,), dtype=jnp.float64),
            jnp.zeros((n_sub,), dtype=jnp.float64),
            zero,
            eta_init,
        ),
        jnp.arange(plan.max_iterations, dtype=jnp.int32),
    )
    denom_w = jnp.maximum(w_sum, jnp.asarray(1.0, dtype=jnp.float64))
    return p_r * x_last, p_j * y_last, p_r * (x_sum / denom_w), p_j * (y_sum / denom_w)


def _entropic_prox_simplex(prob: Array, grad_scaled: Array, eta: Array) -> Array:
    log_p = jnp.log(jnp.maximum(prob, jnp.asarray(1.0e-30, dtype=jnp.float64)))
    logits = log_p + eta * grad_scaled
    return jax.nn.softmax(logits - jnp.max(logits))


def _evaluate_saddle_candidate(
    plan: CognitiveRadarJammerGamePlan,
    p: Array,
    q: Array,
    g: Array,
    h: Array,
    s: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    val = _radar_jammer_payoff(plan.payoff, p, q, g, h, s)
    p_br = _exact_radar_best_response(plan, q, g, h, s)
    q_br = _exact_jammer_best_response(plan, p, g, h, s)
    v_radar_br = _radar_jammer_payoff(plan.payoff, p_br, q, g, h, s)
    v_jammer_br = _radar_jammer_payoff(plan.payoff, p, q_br, g, h, s)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    gap_r = jnp.maximum(zero, v_radar_br - val)
    gap_j = jnp.maximum(zero, val - v_jammer_br)
    return val, p_br, q_br, gap_r, gap_j, gap_r + gap_j


@checked
def solve_radar_jammer_minimax(
    plan: CognitiveRadarJammerGamePlan,
    radar_gains: ArrayLike,
    jammer_gains: ArrayLike,
    noise_powers: ArrayLike,
    /,
) -> RadarJammerMinimaxResult:
    """Solve the zero-sum radar-vs-jammer game via differentiable entropic Mirror-Prox."""
    g, h, s = _parse_game_channel_arrays(radar_gains, jammer_gains, noise_powers)
    n_sub = g.shape[0]
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    inputs_ok = (
        jnp.all(jnp.isfinite(g))
        & jnp.all(g > zero)
        & jnp.all(jnp.isfinite(h))
        & jnp.all(h > zero)
        & jnp.all(jnp.isfinite(s))
        & jnp.all(s > zero)
    )
    safe_g = jnp.where(
        jnp.isfinite(g) & (g > zero), g, jnp.asarray(1.0, dtype=jnp.float64)
    )
    safe_h = jnp.where(
        jnp.isfinite(h) & (h > zero), h, jnp.asarray(1.0, dtype=jnp.float64)
    )
    safe_s = jnp.where(
        jnp.isfinite(s) & (s > zero), s, jnp.asarray(1.0, dtype=jnp.float64)
    )

    match plan.payoff:
        case "sinr-sum":
            p_last, q_last = _solve_sinr_sum_saddle(plan, safe_g, safe_h, safe_s)
            p_avg, q_avg = p_last, q_last
        case "mutual-information":
            p_last, q_last, p_avg, q_avg = _solve_mutual_info_mirror_prox(
                plan, safe_g, safe_h, safe_s
            )
        case unreachable:
            assert_never(unreachable)

    ev_avg = _evaluate_saddle_candidate(plan, p_avg, q_avg, safe_g, safe_h, safe_s)
    ev_last = _evaluate_saddle_candidate(plan, p_last, q_last, safe_g, safe_h, safe_s)
    use_last = ev_last[5] <= ev_avg[5]

    p_star = jnp.where(use_last, p_last, p_avg)
    q_star = jnp.where(use_last, q_last, q_avg)
    saddle_val = jnp.where(use_last, ev_last[0], ev_avg[0])
    p_br = jnp.where(use_last, ev_last[1], ev_avg[1])
    q_br = jnp.where(use_last, ev_last[2], ev_avg[2])
    gap_r = jnp.where(use_last, ev_last[3], ev_avg[3])
    gap_j = jnp.where(use_last, ev_last[4], ev_avg[4])
    gap_total = jnp.where(use_last, ev_last[5], ev_avg[5])

    sinr_star = (safe_g * p_star) / (safe_s + safe_h * q_star)
    converged = inputs_ok & (gap_total <= jnp.asarray(plan.tolerance, dtype=jnp.float64))
    valid = (
        inputs_ok
        & jnp.all(jnp.isfinite(p_star))
        & jnp.all(jnp.isfinite(q_star))
        & jnp.isfinite(gap_total)
    )
    return RadarJammerMinimaxResult(
        radar_power=p_star,
        jammer_power=q_star,
        subband_sinr=sinr_star,
        saddle_value=saddle_val,
        radar_best_response=p_br,
        jammer_best_response=q_br,
        radar_best_response_gap=gap_r,
        jammer_best_response_gap=gap_j,
        best_response_gap=gap_total,
        converged=converged,
        valid=valid,
        num_subbands=n_sub,
        payoff=plan.payoff,
        plan_id=plan.plan_id,
    )


__all__ = (
    "CognitiveRadarJammerGamePlan",
    "MultiTTINetworkResult",
    "MultiTTINetworkState",
    "MultiTTISchedulerPlan",
    "OuterLoopLinkAdaptationState",
    "PHYAbstractionKind",
    "PHYAbstractionModel",
    "PRGDim",
    "RadarJammerMinimaxResult",
    "RadarJammerPayoffKind",
    "SchedulerMode",
    "SubbandDim",
    "TTIDim",
    "UserDim",
    "run_multi_tti_network_loop",
    "solve_radar_jammer_minimax",
    "step_olla",
)
