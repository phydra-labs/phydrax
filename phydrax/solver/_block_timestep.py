#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hierarchical power-of-2 block timestepping with XLA static capacity ladders and wake-up limiting."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState


type SubsetEvaluationFn = Callable[[Array, Array], Array]
type StepAccelerationFn = Callable[[Array, Array, Array], Array]

_MAX_SUPPORTED_BINS = 20


def build_capacity_ladder(
    particle_capacity: int,
    /,
    *,
    min_capacity: int = 16,
) -> tuple[int, ...]:
    """Build strictly increasing geometric power-of-2 capacities ending at ``particle_capacity``.

    Guarantees ``len(ladder) <= ceil(log2(particle_capacity)) + 1`` so active
    particle subsets execute with minimal padding and ``O(log N)`` static XLA
    bucket shapes.
    """
    n_cap = int(particle_capacity)
    min_cap = int(min_capacity)
    if n_cap < 1:
        raise ValueError("particle_capacity must be at least 1.")
    if min_cap < 1:
        raise ValueError("min_capacity must be at least 1.")
    if min_cap >= n_cap:
        return (n_cap,)
    # Snap initial rung to a power of two <= n_cap.
    rung = 1
    while rung < min_cap and (rung << 1) <= n_cap:
        rung <<= 1
    ladder: list[int] = [rung]
    while ladder[-1] < n_cap:
        nxt = min(ladder[-1] * 2, n_cap)
        ladder.append(nxt)
    return tuple(ladder)


def scatter_pair_max(
    values: ArrayLike,
    pair_i: ArrayLike,
    pair_j: ArrayLike,
    /,
    *,
    pair_valid: ArrayLike | None = None,
) -> Array:
    """Compute per-particle maximum neighbor integer value across undirected pairs."""
    vals = jnp.asarray(values, dtype=jnp.int32)
    if vals.ndim != 1 or vals.shape[0] < 1:
        raise ValueError("values must be a non-empty 1-D integer array.")
    idx_i = jnp.asarray(pair_i, dtype=jnp.int32)
    idx_j = jnp.asarray(pair_j, dtype=jnp.int32)
    if idx_i.shape != idx_j.shape or idx_i.ndim != 1:
        raise ValueError("pair_i and pair_j must be 1-D arrays of equal length.")
    valid = (
        jnp.ones(idx_i.shape, dtype=jnp.bool_)
        if pair_valid is None
        else jnp.asarray(pair_valid, dtype=jnp.bool_)
    )
    if valid.shape != idx_i.shape:
        raise ValueError("pair_valid must match pair_i shape.")
    n = vals.shape[0]
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).min, dtype=jnp.int32)
    in_bounds = valid & (idx_i >= 0) & (idx_i < n) & (idx_j >= 0) & (idx_j < n)
    safe_i = jnp.clip(idx_i, 0, n - 1)
    safe_j = jnp.clip(idx_j, 0, n - 1)
    result = jnp.full((n,), sentinel, dtype=jnp.int32)
    result = result.at[safe_i].max(jnp.where(in_bounds, vals[safe_j], sentinel))
    result = result.at[safe_j].max(jnp.where(in_bounds, vals[safe_i], sentinel))
    return result


@final
class CapacityLadderSelection(StrictModule, NonTrainableState):
    """Static capacity-ladder bucket selection telemetry for one active subset."""

    active_count: Array
    bucket_index: Array
    bucket_capacity: Array
    utilization: Array
    ladder_size: int = eqx.field(static=True)


@final
class WakeUpLimiterResult(StrictModule):
    """Output of Durier-Dalla Vecchia (2012) wake-up limiter and kick-rewind."""

    bins: Array
    velocities: Array
    drift_correction: Array
    woken_mask: Array
    immediate_active_mask: Array
    old_dt: Array
    new_dt: Array
    max_observed_bin_gap: Array
    smoothness_satisfied: Array
    woken_count: Array
    finite: Array
    successful: Array


@final
class BlockMacroStepResult(StrictModule):
    """Result and bucket-cache telemetry for one synchronized block macro-step."""

    positions: Array
    velocities: Array
    accelerations: Array
    bins: Array
    kick_counts: Array
    bucket_histogram: Array
    unique_buckets_used: Array
    total_active_evaluations: Array
    total_padded_evaluations: Array
    finite: Array
    successful: Array


@final
class StaticCapacityLadderBlockStepperPlan(StrictModule, NonTrainableState):
    """Power-of-2 hierarchical block timestepper with XLA static capacity ladders.

    Assigns each particle to discrete rung ``bin_i = ceil(log2(dt_max / dt_i))``
    clamped to ``[0, max_bins - 1]`` with ``dt_bin = dt_max / 2**bin_i``.
    Active subsets at substep ``k`` are dispatched through ``O(log N)`` static
    prefix capacities (``capacity_ladder``) via ``jax.lax.switch`` to eliminate
    XLA recompilation storms while keeping per-substep work proportional to the
    active count. Includes Durier & Dalla Vecchia (2012) neighborhood rung
    smoothness and symplectic kick-rewind wake-up limiting.
    """

    particle_capacity: int = eqx.field(static=True)
    dt_max: float = eqx.field(static=True)
    max_bins: int = eqx.field(static=True)
    max_bin_gap: int = eqx.field(static=True)
    min_ladder_capacity: int = eqx.field(static=True)
    capacity_ladder: tuple[int, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        particle_capacity: int,
        dt_max: float,
        /,
        *,
        max_bins: int = 8,
        max_bin_gap: int = 2,
        min_ladder_capacity: int = 16,
        capacity_ladder: tuple[int, ...] | None = None,
    ) -> None:
        n_cap = int(particle_capacity)
        dt_m = float(dt_max)
        bins_n = int(max_bins)
        gap = int(max_bin_gap)
        min_cap = int(min_ladder_capacity)
        invalid = (
            n_cap < 1
            or not math.isfinite(dt_m)
            or dt_m <= 0.0
            or bins_n < 1
            or bins_n > _MAX_SUPPORTED_BINS
            or gap < 0
            or min_cap < 1
        )
        if invalid:
            raise ValueError(
                "StaticCapacityLadderBlockStepperPlan parameters are invalid."
            )
        if capacity_ladder is None:
            ladder = build_capacity_ladder(n_cap, min_capacity=min_cap)
        else:
            ladder = tuple(int(v) for v in capacity_ladder)
            if (
                not ladder
                or any(v < 1 for v in ladder)
                or any(a >= b for a, b in zip(ladder, ladder[1:], strict=False))
                or ladder[-1] != n_cap
            ):
                raise ValueError(
                    "capacity_ladder must be strictly increasing positive integers "
                    "ending at particle_capacity."
                )
        self.particle_capacity = n_cap
        self.dt_max = dt_m
        self.max_bins = bins_n
        self.max_bin_gap = gap
        self.min_ladder_capacity = min_cap
        self.capacity_ladder = ladder
        self.plan_id = canonical_fingerprint(
            {
                "kind": "static-capacity-ladder-block-stepper",
                "particle_capacity": n_cap,
                "dt_max": dt_m,
                "max_bins": bins_n,
                "max_bin_gap": gap,
                "min_ladder_capacity": min_cap,
                "capacity_ladder": list(ladder),
            }
        )

    @property
    def substep_count(self) -> int:
        return 1 << (self.max_bins - 1)

    @property
    def dt_min(self) -> float:
        return self.dt_max / float(self.substep_count)

    def bin_timesteps(
        self, bins: ArrayLike, /, *, dtype: jnp.dtype = jnp.dtype(jnp.float64)
    ) -> Array:
        """Return exact power-of-2 timesteps ``dt_max / 2**bin``."""
        bin_arr = jnp.asarray(bins, dtype=jnp.int32)
        return jnp.asarray(self.dt_max, dtype=dtype) * jnp.exp2(-bin_arr.astype(dtype))

    def assign_bins(
        self,
        dt_particles: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> Array:
        """Assign each particle to discrete rung ``ceil(log2(dt_max / dt_i))``."""
        dt_arr = jnp.asarray(dt_particles)
        if dt_arr.shape != (self.particle_capacity,):
            raise ValueError(f"dt_particles must have shape ({self.particle_capacity},).")
        dtype = dt_arr.dtype
        active = (
            jnp.ones((self.particle_capacity,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != (self.particle_capacity,):
            raise ValueError("active_mask must match particle_capacity.")
        dt_max_arr = jnp.asarray(self.dt_max, dtype=dtype)
        safe_dt = jnp.where(
            active & jnp.isfinite(dt_arr) & (dt_arr > 0.0), dt_arr, dt_max_arr
        )
        ratio = dt_max_arr / safe_dt
        raw_bin = jnp.ceil(jnp.log2(jnp.maximum(ratio, jnp.asarray(1.0, dtype=dtype))))
        clamped = jnp.clip(raw_bin.astype(jnp.int32), 0, self.max_bins - 1)
        return jnp.where(active, clamped, 0).astype(jnp.int32)

    def active_mask_at_substep(
        self,
        bins: ArrayLike,
        substep: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> Array:
        """Return exact power-of-2 active-rung mask at substep ``k``.

        A particle in rung ``bin_i`` is active at substep ``k`` iff
        ``(k & ((1 << (max_bins - 1 - bin_i)) - 1)) == 0``.
        """
        bin_arr = jnp.asarray(bins, dtype=jnp.int32)
        k = jnp.asarray(substep, dtype=jnp.int32)
        shift = (self.max_bins - 1) - jnp.clip(bin_arr, 0, self.max_bins - 1)
        period_mask = (jnp.int32(1) << shift) - jnp.int32(1)
        scheduled = (k & period_mask) == jnp.int32(0)
        if active_mask is None:
            return scheduled
        return scheduled & jnp.asarray(active_mask, dtype=jnp.bool_)

    def select_ladder_capacity(
        self, active_count: ArrayLike, /
    ) -> CapacityLadderSelection:
        """Select the tightest static prefix capacity bucket for ``active_count``."""
        count = jnp.asarray(active_count, dtype=jnp.int32)
        ladder_arr = jnp.asarray(self.capacity_ladder, dtype=jnp.int32)
        n_buckets = len(self.capacity_ladder)
        idx = jnp.clip(
            jnp.searchsorted(ladder_arr, jnp.maximum(count, 1), side="left"),
            0,
            n_buckets - 1,
        ).astype(jnp.int32)
        capacity = ladder_arr[idx]
        utilization = count.astype(jnp.float64) / jnp.maximum(
            capacity.astype(jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)
        )
        return CapacityLadderSelection(
            active_count=count,
            bucket_index=idx,
            bucket_capacity=capacity,
            utilization=utilization,
            ladder_size=n_buckets,
        )

    def pack_active_subset(
        self, active_mask: ArrayLike, capacity: int, /
    ) -> tuple[Array, Array, Array]:
        """Pack active particle indices into a static prefix array of length ``capacity``."""
        mask = jnp.asarray(active_mask, dtype=jnp.bool_)
        cap = int(capacity)
        if mask.shape != (self.particle_capacity,):
            raise ValueError("active_mask must match particle_capacity.")
        active_count = jnp.sum(mask, dtype=jnp.int32)
        indices = jnp.nonzero(mask, size=cap, fill_value=0)[0].astype(jnp.int32)
        slot_valid = jnp.arange(cap, dtype=jnp.int32) < jnp.minimum(active_count, cap)
        return indices, slot_valid, active_count

    def execute_on_ladder(
        self,
        active_mask: ArrayLike,
        evaluate_subset: SubsetEvaluationFn,
        /,
        *,
        fallback_value: ArrayLike,
    ) -> tuple[Array, CapacityLadderSelection]:
        """Execute ``evaluate_subset`` at the tightest static ladder bucket via ``lax.switch``.

        ``evaluate_subset(packed_indices, slot_valid)`` receives static-shape
        arrays of length ``bucket_capacity`` and returns per-slot updates of
        shape ``(bucket_capacity, *trailing)``. Inactive particles retain
        ``fallback_value``.
        """
        mask = jnp.asarray(active_mask, dtype=jnp.bool_)
        base = jnp.asarray(fallback_value)
        if (
            mask.shape != (self.particle_capacity,)
            or base.shape[0] != self.particle_capacity
        ):
            raise ValueError(
                "active_mask and fallback_value must match particle_capacity."
            )
        active_count = jnp.sum(mask, dtype=jnp.int32)
        selection = self.select_ladder_capacity(active_count)

        def make_branch(cap: int) -> Callable[[tuple[Array, Array]], Array]:
            def run_bucket(operand: tuple[Array, Array]) -> Array:
                cur_mask, cur_base = operand
                indices, slot_valid, _ = self.pack_active_subset(cur_mask, cap)
                subset_vals = jnp.asarray(
                    evaluate_subset(indices, slot_valid), dtype=cur_base.dtype
                )
                trailing = (1,) * (cur_base.ndim - 1)
                valid_nd = slot_valid.reshape((cap,) + trailing)
                safe_idx = jnp.where(slot_valid, indices, self.particle_capacity)
                return cur_base.at[safe_idx].set(
                    jnp.where(valid_nd, subset_vals, 0.0), mode="drop"
                )

            return run_bucket

        branches = tuple(make_branch(cap) for cap in self.capacity_ladder)
        has_active = active_count > jnp.asarray(0, dtype=jnp.int32)

        def run_active(operand: tuple[Array, Array]) -> Array:
            return jax.lax.switch(selection.bucket_index, branches, operand)

        def skip_empty(operand: tuple[Array, Array]) -> Array:
            return operand[1]

        updated = jax.lax.cond(has_active, run_active, skip_empty, (mask, base))
        return updated, selection

    def _propagate_smooth_bins(
        self,
        initial_bins: Array,
        pair_i: Array,
        pair_j: Array,
        valid_pairs: Array,
        active: Array,
        passes: int,
    ) -> Array:
        max_b = jnp.asarray(self.max_bins - 1, dtype=jnp.int32)
        gap = jnp.asarray(self.max_bin_gap, dtype=jnp.int32)
        max_passes = jnp.asarray(passes, dtype=jnp.int32)

        def cond(carry: tuple[Array, Array, Array]) -> Array:
            _, step, changed = carry
            return (step < max_passes) & changed

        def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            cur_bins, step, _ = carry
            nbr_max = scatter_pair_max(cur_bins, pair_i, pair_j, pair_valid=valid_pairs)
            min_allowed = jnp.clip(nbr_max - gap, jnp.asarray(0, dtype=jnp.int32), max_b)
            raised = jnp.maximum(cur_bins, min_allowed)
            next_bins = jnp.where(active, raised, cur_bins)
            return (
                next_bins,
                step + jnp.asarray(1, dtype=jnp.int32),
                jnp.any(next_bins != cur_bins),
            )

        final_bins, _, _ = jax.lax.while_loop(
            cond,
            body,
            (
                initial_bins,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(True, dtype=jnp.bool_),
            ),
        )
        return final_bins

    def enforce_wakeup_limiter(
        self,
        bins: ArrayLike,
        velocities: ArrayLike,
        accelerations: ArrayLike,
        pair_i: ArrayLike,
        pair_j: ArrayLike,
        /,
        *,
        pair_valid: ArrayLike | None = None,
        active_mask: ArrayLike | None = None,
        step_active_mask: ArrayLike | None = None,
        elapsed_time: ArrayLike | None = None,
        max_propagation_passes: int | None = None,
    ) -> WakeUpLimiterResult:
        """Enforce Durier & Dalla Vecchia (2012) wake-up smoothness and kick-rewind.

        Raises slow particle rungs via ``scatter_pair_max`` until every valid
        neighbor pair satisfies ``|bin_i - bin_j| <= max_bin_gap``. For every
        inactive slow particle woken up mid-step, computes the exact symplectic
        kick-rewind and re-kick velocity correction:
        ``v_wake = v_i + 0.5 * (dt_new - dt_old) * a_i``.
        """
        old_bins = jnp.asarray(bins, dtype=jnp.int32)
        vel = jnp.asarray(velocities)
        dtype = vel.dtype
        accel = jnp.asarray(accelerations, dtype=dtype)
        n_cap = self.particle_capacity
        if old_bins.shape != (n_cap,) or vel.ndim != 2 or vel.shape[0] != n_cap:
            raise ValueError("Wake-up limiter bins/velocities shape mismatch.")
        if accel.shape != vel.shape:
            raise ValueError("accelerations must match velocities shape.")
        active = (
            jnp.ones((n_cap,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        step_active = (
            jnp.zeros((n_cap,), dtype=jnp.bool_)
            if step_active_mask is None
            else jnp.asarray(step_active_mask, dtype=jnp.bool_)
        )
        p_i = jnp.asarray(pair_i, dtype=jnp.int32)
        p_j = jnp.asarray(pair_j, dtype=jnp.int32)
        p_val = (
            jnp.ones(p_i.shape, dtype=jnp.bool_)
            if pair_valid is None
            else jnp.asarray(pair_valid, dtype=jnp.bool_)
        )
        safe_i = jnp.clip(p_i, 0, n_cap - 1)
        safe_j = jnp.clip(p_j, 0, n_cap - 1)
        valid_pairs = (
            p_val
            & (p_i >= 0)
            & (p_i < n_cap)
            & (p_j >= 0)
            & (p_j < n_cap)
            & active[safe_i]
            & active[safe_j]
        )
        default_passes = (
            max(n_cap - 1, 1)
            if self.max_bin_gap == 0
            else (self.max_bins // max(self.max_bin_gap, 1)) + 2
        )
        passes = (
            default_passes
            if max_propagation_passes is None
            else int(max_propagation_passes)
        )
        if passes < 1:
            raise ValueError("max_propagation_passes must be at least 1.")

        new_bins = self._propagate_smooth_bins(
            old_bins, p_i, p_j, valid_pairs, active, passes
        )
        woken = active & ~step_active & (new_bins > old_bins)
        old_dt = self.bin_timesteps(old_bins, dtype=dtype)
        rung_dt = self.bin_timesteps(new_bins, dtype=dtype)

        if elapsed_time is None:
            eff_dt = jnp.where(woken, rung_dt, old_dt)
            immediate = woken
            drift_corr = jnp.zeros_like(vel)
        else:
            elapsed = jnp.asarray(elapsed_time, dtype=dtype)
            if elapsed.shape != (n_cap,):
                raise ValueError("elapsed_time must have shape (particle_capacity,).")
            exceeded = elapsed >= rung_dt
            woken_dt = jnp.where(exceeded, elapsed, rung_dt)
            eff_dt = jnp.where(woken, woken_dt, old_dt)
            immediate = woken & exceeded
            drift_corr = jnp.where(
                woken[:, None],
                0.5 * (elapsed * (eff_dt - old_dt))[:, None] * accel,
                0.0,
            )

        kick_corr = jnp.where(
            woken[:, None], 0.5 * (eff_dt - old_dt)[:, None] * accel, 0.0
        )
        new_vel = vel + kick_corr

        pair_gaps = jnp.where(
            valid_pairs, jnp.abs(new_bins[safe_i] - new_bins[safe_j]), 0
        )
        max_gap = jnp.max(pair_gaps, initial=0).astype(jnp.int32)
        smooth_ok = max_gap <= jnp.int32(self.max_bin_gap)
        finite = (
            jnp.all(jnp.isfinite(new_vel))
            & jnp.all(jnp.isfinite(drift_corr))
            & jnp.all(jnp.isfinite(eff_dt))
        )
        return WakeUpLimiterResult(
            bins=new_bins,
            velocities=new_vel,
            drift_correction=drift_corr,
            woken_mask=woken,
            immediate_active_mask=immediate,
            old_dt=old_dt,
            new_dt=eff_dt,
            max_observed_bin_gap=max_gap,
            smoothness_satisfied=smooth_ok,
            woken_count=jnp.sum(woken, dtype=jnp.int32),
            finite=finite,
            successful=finite & smooth_ok,
        )

    def step_macro(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        accelerations: ArrayLike,
        bins: ArrayLike,
        compute_subset_acceleration: StepAccelerationFn,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> BlockMacroStepResult:
        """Advance all particles one synchronized KDK macro-step ``dt_max`` on the ladder.

        Every active particle in rung ``b`` executes exactly ``2**b`` KDK
        kick-drift-kick substeps of size ``dt_max / 2**b`` using only the
        ``O(log N)`` static prefix capacities of ``capacity_ladder``.
        """
        pos = jnp.asarray(positions)
        dtype = pos.dtype
        vel = jnp.asarray(velocities, dtype=dtype)
        accel = jnp.asarray(accelerations, dtype=dtype)
        bin_arr = jnp.asarray(bins, dtype=jnp.int32)
        n_cap = self.particle_capacity
        if (
            pos.ndim != 2
            or pos.shape[0] != n_cap
            or vel.shape != pos.shape
            or accel.shape != pos.shape
        ):
            raise ValueError(
                "Macro-step positions, velocities, and accelerations mismatch."
            )
        if bin_arr.shape != (n_cap,):
            raise ValueError("bins must match particle_capacity.")
        active = (
            jnp.ones((n_cap,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        dt_bins = self.bin_timesteps(bin_arr, dtype=dtype)
        dt_tick = jnp.asarray(self.dt_min, dtype=dtype)
        num_ticks = self.substep_count
        n_buckets = len(self.capacity_ladder)

        # Opening half-kick at t = 0 for all active particles.
        vel0 = vel + jnp.where(active[:, None], 0.5 * dt_bins[:, None] * accel, 0.0)
        init_carry = (
            pos,
            vel0,
            accel,
            jnp.zeros((n_cap,), dtype=jnp.int32),
            jnp.zeros((n_buckets,), dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def tick_body(
            tick: Array,
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            cur_pos, cur_vel, cur_acc, kicks, hist, act_evals, pad_evals = carry
            nxt_pos = cur_pos + jnp.where(active[:, None], dt_tick * cur_vel, 0.0)
            closing_tick = tick + jnp.int32(1)
            closing = self.active_mask_at_substep(
                bin_arr, closing_tick, active_mask=active
            )
            has_any = jnp.any(closing)

            def run_closing(
                operand: tuple[Array, Array, Array],
            ) -> tuple[Array, CapacityLadderSelection]:
                pos_in, mask_in, acc_in = operand
                return self.execute_on_ladder(
                    mask_in,
                    lambda idx, valid: compute_subset_acceleration(pos_in, idx, valid),
                    fallback_value=acc_in,
                )

            def skip_closing(
                operand: tuple[Array, Array, Array],
            ) -> tuple[Array, CapacityLadderSelection]:
                _, _, acc_in = operand
                return acc_in, self.select_ladder_capacity(jnp.int32(0))

            nxt_acc, sel = jax.lax.cond(
                has_any,
                run_closing,
                skip_closing,
                (nxt_pos, closing, cur_acc),
            )
            # Closing half-kick for finished substeps.
            nxt_vel = cur_vel + jnp.where(
                closing[:, None], 0.5 * dt_bins[:, None] * nxt_acc, 0.0
            )
            # Re-open next substep for particles closing before end of macro-step.
            not_final = closing_tick < jnp.int32(num_ticks)
            reopen = closing & not_final
            nxt_vel = nxt_vel + jnp.where(
                reopen[:, None], 0.5 * dt_bins[:, None] * nxt_acc, 0.0
            )
            nxt_hist = hist.at[sel.bucket_index].add(has_any.astype(jnp.int32))
            return (
                nxt_pos,
                nxt_vel,
                nxt_acc,
                kicks + closing.astype(jnp.int32),
                nxt_hist,
                act_evals + sel.active_count,
                pad_evals + jnp.where(has_any, sel.bucket_capacity, jnp.int32(0)),
            )

        final_pos, final_vel, final_acc, kick_counts, bucket_hist, act_tot, pad_tot = (
            jax.lax.fori_loop(0, num_ticks, tick_body, init_carry)
        )
        finite = (
            jnp.all(jnp.isfinite(final_pos))
            & jnp.all(jnp.isfinite(final_vel))
            & jnp.all(jnp.isfinite(final_acc))
        )
        return BlockMacroStepResult(
            positions=final_pos,
            velocities=final_vel,
            accelerations=final_acc,
            bins=bin_arr,
            kick_counts=kick_counts,
            bucket_histogram=bucket_hist,
            unique_buckets_used=jnp.sum(bucket_hist > 0, dtype=jnp.int32),
            total_active_evaluations=act_tot,
            total_padded_evaluations=pad_tot,
            finite=finite,
            successful=finite,
        )


__all__ = [
    "BlockMacroStepResult",
    "CapacityLadderSelection",
    "StaticCapacityLadderBlockStepperPlan",
    "StepAccelerationFn",
    "SubsetEvaluationFn",
    "WakeUpLimiterResult",
    "build_capacity_ladder",
    "scatter_pair_max",
]
