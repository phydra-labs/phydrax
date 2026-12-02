#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contiguous interval partitioning space, Exact DP oracle, and HybridRidingPeaks."""

from __future__ import annotations

from numbers import Integral
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import PyTree

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..typing import checked
from ._method import (
    AbstractLinearCombinatorialMethod,
    CombinatorialPlan,
    make_combinatorial_plan,
)
from ._problem import AbstractCombinatorialSpace, LinearCombinatorialProblem
from ._types import (
    CombinatorialCertificate,
    CombinatorialCertification,
    CombinatorialFeasibility,
    CombinatorialMethodCapabilities,
    CombinatorialProvenance,
    CombinatorialResult,
    CombinatorialStatus,
)


@final
class ContiguousPartitionDecision(StrictModule):
    """Canonical block owners and per-agent contiguous interval bounds [start, end)."""

    assignments: Array
    interval_starts: Array
    interval_ends: Array


def _derive_intervals(assignments: Array, num_agents: int) -> tuple[Array, Array]:
    batch_shape = assignments.shape[:-1]
    num_blocks = assignments.shape[-1]
    extra = len(batch_shape)
    block_idx = jnp.arange(num_blocks, dtype=jnp.int32).reshape(
        (1,) * extra + (1, num_blocks)
    )
    agents = jnp.arange(num_agents, dtype=jnp.int32).reshape(
        (1,) * extra + (num_agents, 1)
    )
    matches = assignments[..., None, :] == agents  # (*batch, U, R)
    has_any = jnp.any(matches, axis=-1)
    first_idx = jnp.min(
        jnp.where(matches, block_idx, jnp.asarray(num_blocks, dtype=jnp.int32)),
        axis=-1,
    )
    last_idx = jnp.max(
        jnp.where(matches, block_idx, jnp.asarray(-1, dtype=jnp.int32)),
        axis=-1,
    )
    neg_one = jnp.asarray(-1, dtype=jnp.int32)
    starts = jnp.where(has_any, first_idx, neg_one).reshape(batch_shape + (num_agents,))
    ends = jnp.where(has_any, last_idx + 1, neg_one).reshape(batch_shape + (num_agents,))
    return starts, ends


@final
class ContiguousPartitionSpace(AbstractCombinatorialSpace):
    """Contiguous non-overlapping partition of [0, num_blocks) among competing agents."""

    num_agents: int = eqx.field(static=True)
    num_blocks: int = eqx.field(static=True)
    max_active_agents: int = eqx.field(static=True)
    _structure_id: str = eqx.field(static=True)

    def __init__(
        self,
        num_agents: int,
        num_blocks: int,
        /,
        *,
        max_active_agents: int | None = None,
    ) -> None:
        if isinstance(num_agents, bool) or not isinstance(num_agents, Integral):
            raise TypeError("num_agents must be a positive integer.")
        if isinstance(num_blocks, bool) or not isinstance(num_blocks, Integral):
            raise TypeError("num_blocks must be a positive integer.")
        u_count = int(num_agents)
        r_count = int(num_blocks)
        if u_count < 1:
            raise ValueError("num_agents must be positive.")
        if r_count < 1:
            raise ValueError("num_blocks must be positive.")
        if max_active_agents is None:
            m_count = min(u_count, r_count)
        else:
            if isinstance(max_active_agents, bool) or not isinstance(
                max_active_agents, Integral
            ):
                raise TypeError("max_active_agents must be a positive integer or None.")
            m_count = int(max_active_agents)
            if m_count < 1 or m_count > u_count:
                raise ValueError("max_active_agents must lie in [1, num_agents].")
            m_count = min(m_count, r_count)
        self.num_agents = u_count
        self.num_blocks = r_count
        self.max_active_agents = m_count
        self._structure_id = canonical_fingerprint(
            {
                "kind": "contiguous-partition-space",
                "num_agents": u_count,
                "num_blocks": r_count,
                "max_active_agents": m_count,
            }
        )

    @property
    def structure_id(self) -> str:
        return self._structure_id

    def decision_spec(self, /) -> PyTree[jax.ShapeDtypeStruct]:
        u_count = self.num_agents
        r_count = self.num_blocks
        return jax.eval_shape(
            lambda: ContiguousPartitionDecision(
                jnp.zeros((r_count,), dtype=jnp.int32),
                jnp.zeros((u_count,), dtype=jnp.int32),
                jnp.zeros((u_count,), dtype=jnp.int32),
            )
        )

    def feature_spec(self, /) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((self.num_agents, self.num_blocks), jnp.float64)

    @checked
    def canonicalize(
        self, decision: ContiguousPartitionDecision, /
    ) -> ContiguousPartitionDecision:
        assign = jnp.asarray(decision.assignments, dtype=jnp.int32)
        if assign.shape[-1:] != (self.num_blocks,):
            raise ValueError(
                f"assignments must end with shape {(self.num_blocks,)}; got {assign.shape}."
            )
        in_range = (assign >= 0) & (assign < self.num_agents)
        cleaned = jnp.where(in_range, assign, jnp.asarray(-1, dtype=jnp.int32))
        starts, ends = _derive_intervals(cleaned, self.num_agents)
        return ContiguousPartitionDecision(cleaned, starts, ends)

    @checked
    def encode(self, decision: ContiguousPartitionDecision, /) -> Array:
        canonical = self.canonicalize(decision)
        assign = canonical.assignments
        extra = assign.ndim - 1
        agents = jnp.arange(self.num_agents, dtype=jnp.int32).reshape(
            (1,) * extra + (self.num_agents, 1)
        )
        return (assign[..., None, :] == agents).astype(jnp.float64)

    @checked
    def audit(self, decision: ContiguousPartitionDecision, /) -> CombinatorialFeasibility:
        assign = jnp.asarray(decision.assignments, dtype=jnp.int32)
        if assign.shape[-1:] != (self.num_blocks,):
            raise ValueError(
                f"assignments must end with shape {(self.num_blocks,)}; got {assign.shape}."
            )
        in_range = (assign >= 0) & (assign < self.num_agents)
        invalid_blocks = jnp.sum(~in_range, axis=-1, dtype=jnp.int32)
        extra = assign.ndim - 1
        agents = jnp.arange(self.num_agents, dtype=jnp.int32).reshape(
            (1,) * extra + (self.num_agents, 1)
        )
        matches = assign[..., None, :] == agents  # (*batch, U, R)
        if self.num_blocks > 1:
            starts_run = matches[..., 1:] & ~matches[..., :-1]
            run_counts = matches[..., 0].astype(jnp.int32) + jnp.sum(
                starts_run.astype(jnp.int32), axis=-1, dtype=jnp.int32
            )
        else:
            run_counts = matches[..., 0].astype(jnp.int32)
        noncontiguous = jnp.sum(jnp.maximum(run_counts - 1, 0), axis=-1, dtype=jnp.int32)
        active_agents = jnp.sum(
            (run_counts > 0).astype(jnp.int32), axis=-1, dtype=jnp.int32
        )
        excess_agents = jnp.maximum(active_agents - self.max_active_agents, 0)
        residual = (invalid_blocks + noncontiguous + excess_agents).astype(jnp.float64)
        return CombinatorialFeasibility(residual == 0.0, residual)


def _exact_dp_single(
    costs: Array,
    num_agents: int,
    num_blocks: int,
    max_active: int,
) -> tuple[Array, Array]:
    """Exact O(R * U * 2^U) DP minimizing sum_r costs[a_r, r] with contiguous intervals."""
    dtype = costs.dtype
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    if num_blocks == 1:
        best_u = jnp.argmin(costs[:, 0]).astype(jnp.int32)
        return best_u[None], costs[best_u, 0]

    num_masks = 1 << num_agents
    masks = np.arange(num_masks, dtype=np.int32)
    popcounts = np.asarray([int(m).bit_count() for m in masks], dtype=np.int32)
    admissible_mask = jnp.asarray(popcounts <= max_active, dtype=jnp.bool_)
    agent_bits = (masks[:, None] >> np.arange(num_agents, dtype=np.int32)[None, :]) & 1
    in_mask = jnp.asarray(agent_bits == 1, dtype=jnp.bool_)  # (2^U, U)
    prev_masks_host = masks[:, None] ^ (
        1 << np.arange(num_agents, dtype=np.int32)[None, :]
    )
    prev_masks = jnp.asarray(prev_masks_host, dtype=jnp.int32)  # (2^U, U)

    # r = 0 initialization: single-bit masks 1 << u
    dp_init = jnp.full((num_masks, num_agents), inf, dtype=dtype)
    single_masks = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.int32), jnp.arange(num_agents, dtype=jnp.int32)
    )
    dp_init = dp_init.at[single_masks, jnp.arange(num_agents, dtype=jnp.int32)].set(
        costs[:, 0]
    )

    def fwd_step(dp_prev: Array, cost_col: Array) -> tuple[Array, tuple[Array, Array]]:
        # For each mask m, best previous agent v and its value:
        best_prev_agent = jnp.argmin(dp_prev, axis=-1).astype(jnp.int32)  # (2^U,)
        best_prev_val = jnp.take_along_axis(dp_prev, best_prev_agent[:, None], axis=-1)[
            ..., 0
        ]
        # Switch cost into (mask, u) comes from prev_masks[mask, u]
        switch_val = best_prev_val[prev_masks]
        switch_agent = best_prev_agent[prev_masks]
        stay_val = dp_prev
        # Deterministic tie breaking: prefer staying on equal cost
        choose_stay = stay_val <= switch_val
        best_val = jnp.where(choose_stay, stay_val, switch_val) + cost_col[None, :]
        valid_state = in_mask & admissible_mask[:, None]
        dp_next = jnp.where(valid_state, best_val, inf)
        bp_prev_agent = jnp.where(
            choose_stay,
            jnp.broadcast_to(
                jnp.arange(num_agents, dtype=jnp.int32)[None, :], (num_masks, num_agents)
            ),
            switch_agent,
        )
        bp_prev_mask = jnp.where(
            choose_stay,
            jnp.broadcast_to(
                jnp.arange(num_masks, dtype=jnp.int32)[:, None], (num_masks, num_agents)
            ),
            prev_masks,
        )
        return dp_next, (bp_prev_mask, bp_prev_agent)

    dp_final, (bp_masks, bp_agents) = jax.lax.scan(fwd_step, dp_init, costs[:, 1:].T)
    flat_final = dp_final.reshape((-1,))
    best_flat = jnp.argmin(flat_final).astype(jnp.int32)
    best_mask = best_flat // num_agents
    best_agent = best_flat % num_agents
    best_obj = flat_final[best_flat]

    def tb_step(
        carry: tuple[Array, Array], ptrs: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], Array]:
        cur_m, cur_u = carry
        pm_table, pu_table = ptrs
        prev_m = pm_table[cur_m, cur_u]
        prev_u = pu_table[cur_m, cur_u]
        return (prev_m, prev_u), prev_u

    _, prev_rev = jax.lax.scan(
        tb_step,
        (best_mask, best_agent),
        (bp_masks[::-1], bp_agents[::-1]),
    )
    assignments = jnp.concatenate([prev_rev[::-1], best_agent[None]], axis=0)
    return assignments, best_obj


def _build_result(
    problem: LinearCombinatorialProblem,
    space: ContiguousPartitionSpace,
    plan: CombinatorialPlan,
    method_id: str,
    assignments: Array,
    incumbent_objective: Array,
    exact: bool,
    iterations: Array,
    work: Array,
) -> CombinatorialResult:
    costs = jax.tree_util.tree_leaves(problem.costs)[0]
    batch_shape = problem.batch_shape
    finite = jnp.all(jnp.isfinite(costs), axis=(-2, -1))
    starts, ends = _derive_intervals(assignments, space.num_agents)
    decision = ContiguousPartitionDecision(assignments, starts, ends)
    features = space.encode(decision).astype(costs.dtype)
    objective = problem.objective(features)
    feasibility = space.audit(decision)
    obj_consistent = (
        jnp.isfinite(objective)
        & jnp.isfinite(incumbent_objective)
        & (
            jnp.abs(objective - incumbent_objective)
            <= plan.certification.threshold(objective, incumbent_objective)
        )
    )
    ok = finite & feasibility.feasible & obj_consistent
    if exact:
        status = jnp.where(
            ~finite,
            jnp.asarray(int(CombinatorialStatus.NONFINITE_INPUT), dtype=jnp.int32),
            jnp.where(
                ok,
                jnp.asarray(int(CombinatorialStatus.OPTIMAL), dtype=jnp.int32),
                jnp.asarray(
                    int(CombinatorialStatus.CERTIFICATION_FAILED), dtype=jnp.int32
                ),
            ),
        )
        valid = status == int(CombinatorialStatus.OPTIMAL)
        opt_proven = valid
    else:
        status = jnp.where(
            ~finite,
            jnp.asarray(int(CombinatorialStatus.NONFINITE_INPUT), dtype=jnp.int32),
            jnp.where(
                ok,
                jnp.asarray(int(CombinatorialStatus.FEASIBLE), dtype=jnp.int32),
                jnp.asarray(
                    int(CombinatorialStatus.CERTIFICATION_FAILED), dtype=jnp.int32
                ),
            ),
        )
        valid = status == int(CombinatorialStatus.FEASIBLE)
        opt_proven = jnp.zeros(batch_shape, dtype=jnp.bool_)

    zero = jnp.zeros(batch_shape, dtype=costs.dtype)
    nan = jnp.full(batch_shape, jnp.nan, dtype=costs.dtype)
    false_arr = jnp.zeros(batch_shape, dtype=jnp.bool_)
    certificate = CombinatorialCertificate(
        finite=finite,
        feasible=feasibility.feasible,
        objective_consistent=obj_consistent,
        optimality_proven=opt_proven,
        primal_residual=feasibility.residual.astype(costs.dtype),
        dual_residual=zero,
        absolute_gap=jnp.where(opt_proven, zero, nan),
        relative_gap=jnp.where(opt_proven, zero, nan),
        tie_margin=nan,
        dual_available=false_arr,
        gap_available=opt_proven,
        tie_available=false_arr,
    )
    provenance = CombinatorialProvenance(
        problem_id=problem.problem_id,
        structure_id=problem.structure_id,
        method_id=method_id,
        plan_id=plan.plan_id,
        implementation="phydrax-native-jax",
        tie_policy=(
            "stay-then-lowest-mask-and-agent"
            if exact
            else "lowest-anchor-index-then-leftmost-boundary"
        ),
        certificate_kind=plan.certificate_kind,
        exact=exact,
        signed_costs=True,
        configuration=plan.configuration,
    )
    masked_assign = jnp.where(
        valid[..., None], decision.assignments, jnp.asarray(-1, dtype=jnp.int32)
    )
    m_starts = jnp.where(valid[..., None], starts, -1)
    m_ends = jnp.where(valid[..., None], ends, -1)
    final_decision = ContiguousPartitionDecision(masked_assign, m_starts, m_ends)
    final_features = jnp.where(valid[..., None, None], features, jnp.zeros_like(features))
    return CombinatorialResult(
        decision=final_decision,
        features=final_features,
        objective_value=jnp.where(valid, objective, jnp.nan),
        status=status,
        valid=valid,
        certificate=certificate,
        iterations=iterations,
        work=work,
        provenance=provenance,
        batch_shape=batch_shape,
    )


@final
class ExactContiguousPartition(AbstractLinearCombinatorialMethod):
    """Exact subset dynamic programming oracle for contiguous resource partitioning."""

    max_agents: int = eqx.field(static=True)

    def __init__(self, *, max_agents: int = 12) -> None:
        if isinstance(max_agents, bool) or not isinstance(max_agents, Integral):
            raise TypeError("max_agents must be a positive integer.")
        m = int(max_agents)
        if m < 1 or m > 18:
            raise ValueError("max_agents must lie in [1, 18].")
        self.max_agents = m

    @property
    def method_id(self) -> str:
        return "native-exact-contiguous-partition"

    @property
    def capabilities(self) -> CombinatorialMethodCapabilities:
        return CombinatorialMethodCapabilities(
            exact=True,
            jax_native=True,
            jit=True,
            batched=True,
            signed_costs=True,
            deterministic_ties=True,
            optimality_certificate=True,
            surrogate_pullback=True,
            bound_restrictions=False,
        )

    @property
    def configuration(self) -> tuple[tuple[str, str], ...]:
        return (("max_agents", str(self.max_agents)),)

    def plan(
        self,
        problem: LinearCombinatorialProblem,
        certification: CombinatorialCertification,
        /,
    ) -> CombinatorialPlan:
        if not isinstance(problem.space, ContiguousPartitionSpace):
            raise TypeError("ExactContiguousPartition requires ContiguousPartitionSpace.")
        space = problem.space
        if space.num_agents > self.max_agents:
            raise ValueError(
                f"num_agents={space.num_agents} exceeds exact DP cap max_agents={self.max_agents}."
            )
        state_count = space.num_agents * (1 << space.num_agents)
        work = problem.batch_size * (
            space.num_agents if space.num_blocks == 1 else space.num_blocks * state_count
        )
        workspace = (
            problem.batch_size * state_count * (1 + 2 * (space.num_blocks - 1))
            if space.num_blocks > 1
            else 0
        )
        return make_combinatorial_plan(
            problem,
            self,
            certification,
            work_estimate=work,
            workspace_elements=workspace,
            certificate_kind="dynamic-programming-exact",
        )

    def solve(
        self,
        problem: LinearCombinatorialProblem,
        plan: CombinatorialPlan,
        /,
    ) -> CombinatorialResult:
        if not isinstance(problem.space, ContiguousPartitionSpace):
            raise TypeError("ExactContiguousPartition requires ContiguousPartitionSpace.")
        space = problem.space
        costs = jax.tree_util.tree_leaves(problem.costs)[0]
        batch_shape = problem.batch_shape
        if not batch_shape:
            assign, incumbent = _exact_dp_single(
                costs, space.num_agents, space.num_blocks, space.max_active_agents
            )
        else:
            flat = costs.reshape((-1, space.num_agents, space.num_blocks))
            assign, incumbent = jax.vmap(
                lambda c: _exact_dp_single(
                    c, space.num_agents, space.num_blocks, space.max_active_agents
                )
            )(flat)
            assign = assign.reshape(batch_shape + (space.num_blocks,))
            incumbent = incumbent.reshape(batch_shape)
        work = jnp.full(
            batch_shape,
            plan.work_estimate // max(problem.batch_size, 1),
            dtype=jnp.int64,
        )
        iters = jnp.full(batch_shape, space.num_blocks, dtype=jnp.int32)
        return _build_result(
            problem, space, plan, self.method_id, assign, incumbent, True, iters, work
        )


def _riding_peaks_single(
    costs: Array,
    num_agents: int,
    num_blocks: int,
    max_active: int,
    refinement_sweeps: int,
) -> Array:
    """Anchor peak selection + parallel per-gap prefix-sum boundary marching."""
    dtype = costs.dtype
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    if num_agents == 1:
        return jnp.zeros((num_blocks,), dtype=jnp.int32)
    if num_blocks == 1:
        return jnp.argmin(costs[:, 0]).astype(jnp.int32)[None]

    if max_active == 1:
        best = jnp.argmin(jnp.sum(costs, axis=-1)).astype(jnp.int32)
        return jnp.full((num_blocks,), best, dtype=jnp.int32)

    # Compute per-agent advantage over best competitor at each block:
    # advantage[u, r] = min_{v != u} C[v, r] - C[u, r]
    argmin_u = jnp.argmin(costs, axis=0).astype(jnp.int32)  # (R,)
    min1 = jnp.take_along_axis(costs, argmin_u[None, :], axis=0)[0]  # (R,)
    agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[:, None]
    is_min1 = agent_ids == argmin_u[None, :]
    min2 = jnp.min(jnp.where(is_min1, inf, costs), axis=0)  # (R,)
    comp_best = jnp.where(is_min1, min2[None, :], min1[None, :])
    advantage = comp_best - costs  # (U, R)

    # Phase 1: Select up to max_active anchor peaks (agent, block)
    def pick_anchor(
        carry: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
        used_u, used_r = carry
        avail = (~used_u[:, None]) & (~used_r[None, :])
        scores = jnp.where(avail, advantage, neg_inf)
        flat_idx = jnp.argmax(scores.reshape((-1,))).astype(jnp.int32)
        best_score = scores.reshape((-1,))[flat_idx]
        u_star = flat_idx // num_blocks
        r_star = flat_idx % num_blocks
        valid = jnp.isfinite(best_score)
        next_u = used_u.at[u_star].set(used_u[u_star] | valid)
        next_r = used_r.at[r_star].set(used_r[r_star] | valid)
        return (next_u, next_r), (u_star, r_star, valid)

    _, (anchor_u, anchor_r, anchor_valid) = jax.lax.scan(
        pick_anchor,
        (
            jnp.zeros((num_agents,), dtype=jnp.bool_),
            jnp.zeros((num_blocks,), dtype=jnp.bool_),
        ),
        xs=None,
        length=max_active,
    )
    # Sort anchors by block position ascending (invalid anchors placed at end)
    sort_keys = jnp.where(
        anchor_valid, anchor_r, jnp.asarray(num_blocks + 1, dtype=jnp.int32)
    )
    order = jnp.argsort(sort_keys)
    ordered_u = anchor_u[order]
    ordered_r = anchor_r[order]
    ordered_valid = anchor_valid[order]

    # Prefix sums of costs for O(1) interval cost evaluation: pref[u, b] = sum_{r=0}^{b-1} C[u, r]
    pref = jnp.concatenate(
        [jnp.zeros((num_agents, 1), dtype=dtype), jnp.cumsum(costs, axis=1)], axis=1
    )  # (U, R + 1)
    k_len = max_active
    b_grid = jnp.arange(num_blocks + 1, dtype=jnp.int32)  # 0..R

    # Phase 2: Parallel per-gap boundary marching between every adjacent anchor pair
    # boundaries has length k_len + 1: b[0] = 0, b[k_len] = R, internal b[1..k_len-1]

    def gap_opt(k_idx: Array) -> Array:
        u_l = ordered_u[k_idx]
        u_r = ordered_u[k_idx + 1]
        r_l = ordered_r[k_idx]
        r_r = ordered_r[k_idx + 1]
        v_r = ordered_valid[k_idx + 1]
        # Candidate split b in [r_l, r_r]
        in_gap = (b_grid >= r_l) & (b_grid <= r_r)
        split_cost = (pref[u_l, b_grid] - pref[u_l, r_l]) + (
            pref[u_r, r_r] - pref[u_r, b_grid]
        )
        best_b = jnp.argmin(jnp.where(in_gap, split_cost, inf)).astype(jnp.int32)
        return jnp.where(v_r, best_b, jnp.asarray(num_blocks, dtype=jnp.int32))

    internal_b = jax.vmap(gap_opt)(jnp.arange(k_len - 1, dtype=jnp.int32))
    bounds = jnp.concatenate(
        [
            jnp.asarray([0], dtype=jnp.int32),
            internal_b,
            jnp.asarray([num_blocks], dtype=jnp.int32),
        ]
    )

    # Optional parallel even-odd boundary refinement sweeps (allows shrinking unhelpful intervals to 0)
    def refine_pass(cur_b: Array, _: None) -> tuple[Array, None]:
        def update_parity(b_vec: Array, parity: int) -> Array:
            def opt_one(k_idx: Array) -> Array:
                left_lim = b_vec[k_idx]
                right_lim = b_vec[k_idx + 2]
                u_l = ordered_u[k_idx]
                u_r = ordered_u[k_idx + 1]
                v_r = ordered_valid[k_idx + 1]
                in_win = (b_grid >= left_lim) & (b_grid <= right_lim)
                c_split = (pref[u_l, b_grid] - pref[u_l, left_lim]) + (
                    pref[u_r, right_lim] - pref[u_r, b_grid]
                )
                best_b = jnp.argmin(jnp.where(in_win, c_split, inf)).astype(jnp.int32)
                is_parity = (k_idx % 2) == parity
                return jnp.where(is_parity & v_r, best_b, b_vec[k_idx + 1])

            updated_internal = jax.vmap(opt_one)(jnp.arange(k_len - 1, dtype=jnp.int32))
            return b_vec.at[1:k_len].set(updated_internal)

        after_even = update_parity(cur_b, 0)
        after_odd = update_parity(after_even, 1)
        return after_odd, None

    if refinement_sweeps > 0:
        bounds, _ = jax.lax.scan(refine_pass, bounds, xs=None, length=refinement_sweeps)

    # Materialize assignments from [bounds[k], bounds[k+1]) -> ordered_u[k]
    r_idx = jnp.arange(num_blocks, dtype=jnp.int32)
    in_seg = (r_idx[:, None] >= bounds[None, :-1]) & (r_idx[:, None] < bounds[None, 1:])
    seg_idx = jnp.argmax(in_seg.astype(jnp.int32), axis=-1)
    return ordered_u[seg_idx]


@final
class HybridRidingPeaks(AbstractLinearCombinatorialMethod):
    """Vectorized anchor-peak selection and parallel per-gap boundary marching heuristic."""

    refinement_sweeps: int = eqx.field(static=True)

    def __init__(self, *, refinement_sweeps: int = 2) -> None:
        if isinstance(refinement_sweeps, bool) or not isinstance(
            refinement_sweeps, Integral
        ):
            raise TypeError("refinement_sweeps must be a non-negative integer.")
        sweeps = int(refinement_sweeps)
        if sweeps < 0:
            raise ValueError("refinement_sweeps must be non-negative.")
        self.refinement_sweeps = sweeps

    @property
    def method_id(self) -> str:
        return "native-hybrid-riding-peaks"

    @property
    def capabilities(self) -> CombinatorialMethodCapabilities:
        return CombinatorialMethodCapabilities(
            exact=False,
            jax_native=True,
            jit=True,
            batched=True,
            signed_costs=True,
            deterministic_ties=True,
            optimality_certificate=False,
            surrogate_pullback=False,
            bound_restrictions=False,
        )

    @property
    def configuration(self) -> tuple[tuple[str, str], ...]:
        return (("refinement_sweeps", str(self.refinement_sweeps)),)

    def plan(
        self,
        problem: LinearCombinatorialProblem,
        certification: CombinatorialCertification,
        /,
    ) -> CombinatorialPlan:
        if not isinstance(problem.space, ContiguousPartitionSpace):
            raise TypeError("HybridRidingPeaks requires ContiguousPartitionSpace.")
        space = problem.space
        work = (
            problem.batch_size
            * space.max_active_agents
            * space.num_agents
            * space.num_blocks
        )
        workspace = problem.batch_size * space.num_agents * space.num_blocks
        return make_combinatorial_plan(
            problem,
            self,
            certification,
            work_estimate=work,
            workspace_elements=workspace,
            certificate_kind="feasible-contiguous-partition",
        )

    def solve(
        self,
        problem: LinearCombinatorialProblem,
        plan: CombinatorialPlan,
        /,
    ) -> CombinatorialResult:
        if not isinstance(problem.space, ContiguousPartitionSpace):
            raise TypeError("HybridRidingPeaks requires ContiguousPartitionSpace.")
        space = problem.space
        costs = jax.tree_util.tree_leaves(problem.costs)[0]
        batch_shape = problem.batch_shape
        if not batch_shape:
            assign = _riding_peaks_single(
                costs,
                space.num_agents,
                space.num_blocks,
                space.max_active_agents,
                self.refinement_sweeps,
            )
        else:
            flat = costs.reshape((-1, space.num_agents, space.num_blocks))
            assign = jax.vmap(
                lambda c: _riding_peaks_single(
                    c,
                    space.num_agents,
                    space.num_blocks,
                    space.max_active_agents,
                    self.refinement_sweeps,
                )
            )(flat)
            assign = assign.reshape(batch_shape + (space.num_blocks,))
        work = jnp.full(
            batch_shape,
            space.max_active_agents * space.num_agents * space.num_blocks,
            dtype=jnp.int64,
        )
        iters = jnp.full(batch_shape, 1 + self.refinement_sweeps, dtype=jnp.int32)
        incumbent = jnp.sum(
            jnp.take_along_axis(costs, assign[..., None, :], axis=-2)[..., 0, :],
            axis=-1,
        )
        return _build_result(
            problem, space, plan, self.method_id, assign, incumbent, False, iters, work
        )


__all__ = [
    "ContiguousPartitionDecision",
    "ContiguousPartitionSpace",
    "ExactContiguousPartition",
    "HybridRidingPeaks",
]
