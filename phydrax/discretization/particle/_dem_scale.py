#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Large-scale DEM precision, family masks, contact wildcards, and predictive Verlet horizons.

Provides:
- :class:`QuantizedVoxelCoordinatePlan`: ``int64`` fixed-point coordinates with
  exact integer relative subtraction, FP64 near-edge bin guard, and cell-local
  ``poscell`` coordinates;
- :class:`ParticleFamilyPlan`: 256-family compact bitmask collision filters,
  per-family extra detection margins, and pure-JAX state-driven family transitions;
- :class:`ContactWildcardManager`: arbitrary PyTree per-contact/per-owner wildcard
  propagation across rebuilds with persistent contact pinning and fail-closed
  ``lost_active_contact_count`` sentry;
- :class:`PredictiveVerletHorizonPlan` & :class:`FutureDriftRegulator`: quadratic
  + rotational kinematic rebuild horizon and asymmetric EMA skin regulation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse
from ._pair_state import (
    INTERACTION_KEY_WIDTH,
    match_particle_pair_keys,
    ParticlePairRemap,
    remap_particle_pair_values,
)


MAX_PARTICLE_FAMILIES = 256
_BITMASK_WORDS = MAX_PARTICLE_FAMILIES // 32


# ---------------------------------------------------------------------------
# 1. Quantized int64 Sub-Voxel Coordinates + Near-Edge Guard + poscell
# ---------------------------------------------------------------------------


@final
class QuantizedCoordinates(StrictModule):
    """Fixed-point ``int64`` ticks, integer cell indices, cell-local coords, and edge flags."""

    ticks: Array
    cell_indices: Array
    cell_local_position: Array
    near_edge: Array
    successful: Array


@final
class QuantizedVoxelCoordinatePlan(StrictModule, NonTrainableState):
    """``int64`` fixed-point coordinate representation eliminating large-offset cancellation.

    Relative displacements compute ``(tick_i - tick_j).astype(eval_dtype) * resolution``
    using exact ``int64`` subtraction first, preserving sub-nanometer precision even
    at ``1e6 m`` global offsets in FP32 kernels.
    """

    resolution: float = eqx.field(static=True)
    cell_size: float = eqx.field(static=True)
    ticks_per_cell: int = eqx.field(static=True)
    near_edge_epsilon: float = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    origin: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        resolution: float,
        cell_size: float,
        *,
        near_edge_epsilon: float = 1.0e-6,
        ambient_dimension: int = 3,
        origin: ArrayLike | None = None,
    ) -> None:
        res = float(resolution)
        csize = float(cell_size)
        eps = float(near_edge_epsilon)
        dim = int(ambient_dimension)
        if not np.isfinite(res) or res <= 0.0:
            raise ValueError("resolution must be finite and positive.")
        if not np.isfinite(csize) or csize < res:
            raise ValueError("cell_size must be finite and at least resolution.")
        if not np.isfinite(eps) or eps < 0.0 or eps >= 0.5 * csize:
            raise ValueError("near_edge_epsilon must lie in [0, 0.5 * cell_size).")
        if dim not in (2, 3):
            raise ValueError("ambient_dimension must be 2 or 3.")
        ticks_cell = max(1, round(csize / res))
        exact_cell = float(ticks_cell) * res
        orig = (
            np.zeros((dim,), dtype=np.float64)
            if origin is None
            else np.asarray(origin, dtype=np.float64)
        )
        if orig.shape != (dim,) or np.any(~np.isfinite(orig)):
            raise ValueError(f"origin must be a finite length-{dim} vector.")

        self.resolution = res
        self.cell_size = exact_cell
        self.ticks_per_cell = ticks_cell
        self.near_edge_epsilon = eps
        self.ambient_dimension = dim
        self.origin = jnp.asarray(orig, dtype=jnp.float64)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "quantized-voxel-coordinate-plan",
                "resolution": res,
                "cell_size": exact_cell,
                "ticks_per_cell": ticks_cell,
                "near_edge_epsilon": eps,
                "ambient_dimension": dim,
                "origin": array_tree_fingerprint(orig),
            }
        )

    def quantize(
        self,
        positions: ArrayLike,
        /,
        *,
        eval_dtype: DTypeLike = jnp.float64,
    ) -> QuantizedCoordinates:
        """Quantize positions into ``int64`` ticks, integer bins, ``poscell``, and edge mask."""
        pos = jnp.asarray(positions, dtype=jnp.float64)
        if pos.ndim != 2 or pos.shape[1] != self.ambient_dimension:
            raise ValueError(f"positions must have shape (N, {self.ambient_dimension}).")
        shifted = pos - self.origin[None, :]
        scaled = shifted / self.resolution
        max_tick = jnp.asarray(np.iinfo(np.int64).max // 4, dtype=jnp.float64)
        in_range = jnp.all(jnp.isfinite(scaled) & (jnp.abs(scaled) <= max_tick))
        safe_scaled = jnp.where(
            jnp.isfinite(scaled), jnp.clip(scaled, -max_tick, max_tick), 0.0
        )
        ticks = jnp.round(safe_scaled).astype(jnp.int64)
        return self.from_ticks(ticks, eval_dtype=eval_dtype, extra_valid=in_range)

    def from_ticks(
        self,
        ticks: ArrayLike,
        /,
        *,
        eval_dtype: DTypeLike = jnp.float64,
        extra_valid: ArrayLike | None = None,
    ) -> QuantizedCoordinates:
        """Compute integer cell indices, cell-local ``poscell``, and ``near_edge`` from ticks."""
        t = jnp.asarray(ticks, dtype=jnp.int64)
        if t.ndim != 2 or t.shape[1] != self.ambient_dimension:
            raise ValueError(f"ticks must have shape (N, {self.ambient_dimension}).")
        tpc = jnp.asarray(self.ticks_per_cell, dtype=jnp.int64)
        cell_idx = jnp.floor_divide(t, tpc)
        local_ticks = t - cell_idx * tpc
        res_eval = jnp.asarray(self.resolution, dtype=eval_dtype)
        poscell = local_ticks.astype(eval_dtype) * res_eval

        # Flag particles within near_edge_epsilon of either face of any cell axis.
        local_f64 = local_ticks.astype(jnp.float64) * self.resolution
        dist_to_face = jnp.minimum(local_f64, self.cell_size - local_f64)
        near_edge = jnp.any(dist_to_face <= self.near_edge_epsilon, axis=-1)
        valid = (
            jnp.asarray(True)
            if extra_valid is None
            else jnp.asarray(extra_valid, dtype=jnp.bool_)
        )
        successful = valid & jnp.all(jnp.isfinite(poscell))
        return QuantizedCoordinates(
            ticks=t,
            cell_indices=cell_idx,
            cell_local_position=poscell,
            near_edge=near_edge,
            successful=successful,
        )

    def pairwise_displacement(
        self,
        ticks_left: ArrayLike,
        ticks_right: ArrayLike,
        /,
        *,
        eval_dtype: DTypeLike = jnp.float32,
    ) -> Array:
        """Exact ``int64`` relative subtraction followed by scaling into ``eval_dtype``."""
        left = jnp.asarray(ticks_left, dtype=jnp.int64)
        right = jnp.asarray(ticks_right, dtype=jnp.int64)
        if left.shape != right.shape or left.shape[-1] != self.ambient_dimension:
            raise ValueError("ticks_left and ticks_right must share shape (..., d).")
        delta_ticks = left - right
        return delta_ticks.astype(eval_dtype) * jnp.asarray(
            self.resolution, dtype=eval_dtype
        )

    def advance_ticks(self, ticks: ArrayLike, displacement: ArrayLike, /) -> Array:
        """Increment ``int64`` ticks by quantized step displacement."""
        t = jnp.asarray(ticks, dtype=jnp.int64)
        dx = jnp.asarray(displacement, dtype=jnp.float64)
        if t.shape != dx.shape:
            raise ValueError("ticks and displacement must share one shape.")
        delta_ticks = jnp.round(dx / self.resolution).astype(jnp.int64)
        return t + delta_ticks

    def dequantize(self, ticks: ArrayLike, /) -> Array:
        """Recover float64 global coordinates from ``int64`` ticks."""
        t = jnp.asarray(ticks, dtype=jnp.int64)
        if t.shape[-1] != self.ambient_dimension:
            raise ValueError(
                f"ticks must end in ambient_dimension={self.ambient_dimension}."
            )
        return self.origin + t.astype(jnp.float64) * self.resolution

    def assign_bins_guarded(self, positions_f64: ArrayLike, /) -> tuple[Array, Array]:
        """Assign cell bins with explicit FP64 promotion for particles flagged ``near_edge``."""
        pos64 = jnp.asarray(positions_f64, dtype=jnp.float64)
        if pos64.ndim != 2 or pos64.shape[1] != self.ambient_dimension:
            raise ValueError(f"positions must have shape (N, {self.ambient_dimension}).")
        shifted64 = pos64 - self.origin[None, :]
        # Fast FP32 bin estimate vs guarded FP64 bin assignment near cell faces.
        scaled32 = shifted64.astype(jnp.float32) / jnp.asarray(
            self.cell_size, dtype=jnp.float32
        )
        bins32 = jnp.floor(scaled32).astype(jnp.int64)
        scaled64 = shifted64 / self.cell_size
        bins64 = jnp.floor(scaled64).astype(jnp.int64)
        frac64 = scaled64 - bins64.astype(jnp.float64)
        dist_face = jnp.minimum(frac64, 1.0 - frac64) * self.cell_size
        near_edge = jnp.any(dist_face <= self.near_edge_epsilon, axis=-1) | jnp.any(
            bins32 != bins64, axis=-1
        )
        bins = jnp.where(near_edge[:, None], bins64, bins32)
        return bins, near_edge


# ---------------------------------------------------------------------------
# 2. 256-Family Collision Bitmask, Detection Margins & Dynamic Transitions
# ---------------------------------------------------------------------------


FamilyTransitionCriterion: TypeAlias = Literal[
    "force_above", "position_above", "position_below", "time_above"
]


@final
class FamilyTransitionRule(StrictModule, NonTrainableState):
    """Pure-JAX state-driven transition rule changing ``source_family -> target_family``."""

    source_family: int = eqx.field(static=True)
    target_family: int = eqx.field(static=True)
    criterion: FamilyTransitionCriterion = eqx.field(static=True)
    threshold: float = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    rule_id: str = eqx.field(static=True)

    def __init__(
        self,
        source_family: int,
        target_family: int,
        criterion: FamilyTransitionCriterion,
        threshold: float,
        /,
        *,
        axis: int = 0,
    ) -> None:
        src = int(source_family)
        dst = int(target_family)
        if not (0 <= src < MAX_PARTICLE_FAMILIES) or not (
            0 <= dst < MAX_PARTICLE_FAMILIES
        ):
            raise ValueError(f"Family IDs must lie in [0, {MAX_PARTICLE_FAMILIES - 1}].")
        crit = parse(criterion, FamilyTransitionCriterion, "criterion")
        thresh = float(threshold)
        ax = int(axis)
        if not np.isfinite(thresh):
            raise ValueError("threshold must be finite.")
        if ax < 0 or ax > 2:
            raise ValueError("axis must be 0, 1, or 2.")
        self.source_family = src
        self.target_family = dst
        self.criterion = crit
        self.threshold = thresh
        self.axis = ax
        self.rule_id = canonical_fingerprint(
            {
                "kind": "family-transition-rule",
                "source_family": src,
                "target_family": dst,
                "criterion": crit,
                "threshold": thresh,
                "axis": ax,
            }
        )


def _pack_symmetric_bitmask(matrix: np.ndarray, /) -> np.ndarray:
    """Pack symmetric ``bool[256, 256]`` matrix into compact ``uint32[256, 8]`` bitmask."""
    packed = np.zeros((MAX_PARTICLE_FAMILIES, _BITMASK_WORDS), dtype=np.uint32)
    for word in range(_BITMASK_WORDS):
        chunk = matrix[:, word * 32 : (word + 1) * 32].astype(np.uint32)
        bits = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
        packed[:, word] = np.bitwise_or.reduce(chunk * bits, axis=1)
    return packed


@final
class ParticleFamilyPlan(StrictModule, NonTrainableState):
    """256-family symmetric collision bitmask, extra margins, and dynamic transition rules."""

    interaction_bitmask: Array
    detection_margins: Array
    transition_rules: tuple[FamilyTransitionRule, ...]
    family_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        family_count: int = MAX_PARTICLE_FAMILIES,
        /,
        *,
        interaction_matrix: ArrayLike | None = None,
        detection_margins: ArrayLike | None = None,
        transition_rules: Sequence[FamilyTransitionRule] = (),
    ) -> None:
        count = int(family_count)
        if not (1 <= count <= MAX_PARTICLE_FAMILIES):
            raise ValueError(f"family_count must lie in [1, {MAX_PARTICLE_FAMILIES}].")
        full_mask = np.zeros(
            (MAX_PARTICLE_FAMILIES, MAX_PARTICLE_FAMILIES), dtype=np.bool_
        )
        if interaction_matrix is None:
            full_mask[:count, :count] = True
        else:
            mat = np.asarray(interaction_matrix, dtype=np.bool_)
            if mat.shape != (count, count):
                raise ValueError(
                    f"interaction_matrix must have shape ({count}, {count})."
                )
            if not np.array_equal(mat, mat.T):
                raise ValueError("interaction_matrix must be symmetric.")
            full_mask[:count, :count] = mat

        full_margins = np.zeros((MAX_PARTICLE_FAMILIES,), dtype=np.float64)
        if detection_margins is not None:
            margins = np.asarray(detection_margins, dtype=np.float64)
            if margins.shape != (count,):
                raise ValueError(f"detection_margins must have shape ({count},).")
            if np.any(~np.isfinite(margins)) or np.any(margins < 0.0):
                raise ValueError("detection_margins must be finite and nonnegative.")
            full_margins[:count] = margins

        rules = tuple(transition_rules)
        if any(not isinstance(rule, FamilyTransitionRule) for rule in rules):
            raise TypeError(
                "transition_rules must contain FamilyTransitionRule instances."
            )
        packed = _pack_symmetric_bitmask(full_mask)
        self.interaction_bitmask = jnp.asarray(packed, dtype=jnp.uint32)
        self.detection_margins = jnp.asarray(full_margins, dtype=jnp.float64)
        self.transition_rules = rules
        self.family_count = count
        self.plan_id = canonical_fingerprint(
            {
                "kind": "particle-family-plan",
                "family_count": count,
                "bitmask": array_tree_fingerprint(packed),
                "margins": array_tree_fingerprint(full_margins),
                "rules": [rule.rule_id for rule in rules],
            }
        )

    def can_interact(self, family_left: ArrayLike, family_right: ArrayLike, /) -> Array:
        """Evaluate O(1) bitmask collision permission for pairs of family IDs."""
        f_i = jnp.asarray(family_left, dtype=jnp.int32)
        f_j = jnp.asarray(family_right, dtype=jnp.int32)
        in_range = (
            (f_i >= 0)
            & (f_i < self.family_count)
            & (f_j >= 0)
            & (f_j < self.family_count)
        )
        safe_i = jnp.clip(f_i, 0, MAX_PARTICLE_FAMILIES - 1)
        safe_j = jnp.clip(f_j, 0, MAX_PARTICLE_FAMILIES - 1)
        word = safe_j >> 5
        bit = (safe_j & 31).astype(jnp.uint32)
        words = self.interaction_bitmask[safe_i, word]
        enabled = ((words >> bit) & jnp.asarray(1, dtype=jnp.uint32)) != 0
        return in_range & enabled

    def pair_detection_margin(
        self, family_left: ArrayLike, family_right: ArrayLike, /
    ) -> Array:
        """Return symmetric additive extra contact detection margin ``m[f_i] + m[f_j]``."""
        f_i = jnp.clip(
            jnp.asarray(family_left, dtype=jnp.int32), 0, MAX_PARTICLE_FAMILIES - 1
        )
        f_j = jnp.clip(
            jnp.asarray(family_right, dtype=jnp.int32), 0, MAX_PARTICLE_FAMILIES - 1
        )
        return self.detection_margins[f_i] + self.detection_margins[f_j]

    def _rule_trigger(
        self,
        rule: FamilyTransitionRule,
        shape: tuple[int, ...],
        force_magnitude: ArrayLike | None,
        positions: ArrayLike | None,
        time: ArrayLike | None,
        /,
    ) -> Array:
        match rule.criterion:
            case "force_above":
                if force_magnitude is None:
                    raise ValueError("force_above rule requires force_magnitude.")
                return jnp.asarray(force_magnitude) > rule.threshold
            case "position_above":
                if positions is None:
                    raise ValueError("position_above rule requires positions.")
                pos = jnp.asarray(positions)
                if pos.ndim != 2 or rule.axis >= pos.shape[1]:
                    raise ValueError(
                        f"position_above rule axis {rule.axis} exceeds position dimension {pos.shape}."
                    )
                return pos[:, rule.axis] > rule.threshold
            case "position_below":
                if positions is None:
                    raise ValueError("position_below rule requires positions.")
                pos = jnp.asarray(positions)
                if pos.ndim != 2 or rule.axis >= pos.shape[1]:
                    raise ValueError(
                        f"position_below rule axis {rule.axis} exceeds position dimension {pos.shape}."
                    )
                return pos[:, rule.axis] < rule.threshold
            case "time_above":
                if time is None:
                    raise ValueError("time_above rule requires time.")
                return jnp.broadcast_to(jnp.asarray(time) > rule.threshold, shape)
            case _:
                assert_never(rule.criterion)

    def apply_transitions(
        self,
        family_ids: ArrayLike,
        /,
        *,
        force_magnitude: ArrayLike | None = None,
        positions: ArrayLike | None = None,
        time: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Apply all declared state-driven family transitions in pure JAX."""
        current = jnp.asarray(family_ids, dtype=jnp.int32)
        if current.ndim != 1:
            raise ValueError("family_ids must be a rank-1 integer array.")
        next_ids = current
        for rule in self.transition_rules:
            matches_src = next_ids == rule.source_family
            triggered = self._rule_trigger(
                rule, current.shape, force_magnitude, positions, time
            )
            next_ids = jnp.where(matches_src & triggered, rule.target_family, next_ids)
        transitioned = next_ids != current
        return next_ids, transitioned


# ---------------------------------------------------------------------------
# 3. Auxiliary Contact Wildcards, Persistent Pinning & Lost-Contact Sentry
# ---------------------------------------------------------------------------


@final
class AuxiliaryContactWildcardState(StrictModule):
    """Per-contact and per-owner arbitrary PyTree wildcard state aligned to pair keys."""

    contact_wildcards: Any
    owner_wildcards: Any
    pair_keys: Array
    valid: Array
    active: Array
    pinned: Array


@final
class WildcardRebuildResult(StrictModule):
    """Remapped wildcard state, merged contact keys, and fail-closed loss sentries."""

    next_state: AuxiliaryContactWildcardState
    merged_keys: Array
    merged_valid: Array
    remap: ParticlePairRemap
    lost_active_contact_count: Array
    lost_pinned_contact_count: Array
    pinned_retained_count: Array
    successful: Array


@final
class ContactWildcardManager(StrictModule, NonTrainableState):
    """Propagates arbitrary contact/owner wildcard PyTrees across rebuilds with pinning."""

    pair_capacity: int = eqx.field(static=True)
    fail_on_lost_active: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        pair_capacity: int,
        /,
        *,
        fail_on_lost_active: bool = True,
    ) -> None:
        cap = int(pair_capacity)
        if cap <= 0:
            raise ValueError("pair_capacity must be positive.")
        if not isinstance(fail_on_lost_active, bool):
            raise TypeError("fail_on_lost_active must be a bool.")
        self.pair_capacity = cap
        self.fail_on_lost_active = fail_on_lost_active
        self.plan_id = canonical_fingerprint(
            {
                "kind": "contact-wildcard-manager",
                "pair_capacity": cap,
                "fail_on_lost_active": fail_on_lost_active,
            }
        )

    def rebuild(
        self,
        state: AuxiliaryContactWildcardState,
        candidate_keys: ArrayLike,
        candidate_valid: ArrayLike,
        /,
        *,
        fill_value: ArrayLike = 0,
    ) -> WildcardRebuildResult:
        """Rebuild contact table, retain pinned contacts, remap wildcards, and audit losses."""
        if not isinstance(state, AuxiliaryContactWildcardState):
            raise TypeError("state must be an AuxiliaryContactWildcardState.")
        cand_keys = jnp.asarray(candidate_keys, dtype=jnp.int64)
        cand_valid = jnp.asarray(candidate_valid, dtype=jnp.bool_)
        cap = self.pair_capacity
        if cand_keys.shape != (cap, INTERACTION_KEY_WIDTH) or cand_valid.shape != (cap,):
            raise ValueError(
                f"candidate_keys must have shape ({cap}, {INTERACTION_KEY_WIDTH}) and valid ({cap},)."
            )

        # 1. Identify pinned old contacts absent from the broadphase candidate list.
        old_in_cand = match_particle_pair_keys(
            cand_keys, cand_valid, state.pair_keys, state.valid
        )
        missing_pinned = state.valid & state.pinned & ~old_in_cand.continued
        missing_count = jnp.sum(missing_pinned, dtype=jnp.int32)
        packed_indices = jax.lax.stop_gradient(
            jnp.nonzero(missing_pinned, size=cap, fill_value=0)[0]
        )
        packed_keys = state.pair_keys[packed_indices]

        # 2. Inject missing pinned contacts into free slots of candidate table.
        free_mask = ~cand_valid
        free_rank = jnp.cumsum(free_mask.astype(jnp.int32)) - 1
        inject = free_mask & (free_rank < missing_count)
        safe_rank = jnp.clip(free_rank, 0, cap - 1)
        merged_keys = jnp.where(inject[:, None], packed_keys[safe_rank], cand_keys)
        merged_valid = cand_valid | inject

        # 3. Match old keys to merged keys and remap contact wildcard PyTree.
        remap = match_particle_pair_keys(
            state.pair_keys, state.valid, merged_keys, merged_valid
        )
        contact_leaves = jax.tree.leaves(state.contact_wildcards)
        if contact_leaves:
            remapped_wildcards = remap_particle_pair_values(
                remap, state.contact_wildcards, fill_value=fill_value
            )
        else:
            remapped_wildcards = state.contact_wildcards

        remapped_active, remapped_pinned = remap_particle_pair_values(
            remap, (state.active, state.pinned), fill_value=False
        )
        remapped_active = remapped_active.astype(jnp.bool_) & merged_valid
        remapped_pinned = remapped_pinned.astype(jnp.bool_) & merged_valid

        # 4. Fail-closed sentry checking whether any active or pinned contact was lost.
        final_rev = match_particle_pair_keys(
            merged_keys, merged_valid, state.pair_keys, state.valid
        )
        survived = final_rev.continued
        lost_active = jnp.sum(state.valid & state.active & ~survived, dtype=jnp.int32)
        lost_pinned = jnp.sum(state.valid & state.pinned & ~survived, dtype=jnp.int32)
        pinned_retained = jnp.sum(state.valid & state.pinned & survived, dtype=jnp.int32)

        next_state = AuxiliaryContactWildcardState(
            contact_wildcards=remapped_wildcards,
            owner_wildcards=state.owner_wildcards,
            pair_keys=jnp.where(merged_valid[:, None], merged_keys, -1),
            valid=merged_valid,
            active=remapped_active,
            pinned=remapped_pinned,
        )
        active_ok = (lost_active == 0) if self.fail_on_lost_active else jnp.asarray(True)
        successful = (
            remap.successful & final_rev.successful & (lost_pinned == 0) & active_ok
        )
        return WildcardRebuildResult(
            next_state=next_state,
            merged_keys=merged_keys,
            merged_valid=merged_valid,
            remap=remap,
            lost_active_contact_count=lost_active,
            lost_pinned_contact_count=lost_pinned,
            pinned_retained_count=pinned_retained,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 4. Predictive Quadratic+Rotational Verlet Horizon & FutureDriftRegulator
# ---------------------------------------------------------------------------


@final
class VerletHorizonEvaluation(StrictModule):
    """Exact kinematic time horizon and discrete rebuild step horizon."""

    time_horizon: Array
    step_horizon: Array
    effective_surface_speed: Array
    rebuild_required: Array
    successful: Array


@final
class PredictiveVerletHorizonPlan(StrictModule, NonTrainableState):
    """Quadratic + rotational kinematic Verlet rebuild horizon estimator.

    Solves ``0.5 a_max t^2 + (v_max + omega_max R_max) t <= 0.5 skin`` cleanly
    via the cancellation-free Citardauq root
    ``t = skin / (v_eff + sqrt(v_eff^2 + a_max * skin))``.
    """

    maximum_horizon_steps: int = eqx.field(static=True)
    safety_factor: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_horizon_steps: int = 1000,
        safety_factor: float = 1.0,
    ) -> None:
        max_steps = int(maximum_horizon_steps)
        factor = float(safety_factor)
        if max_steps <= 0:
            raise ValueError("maximum_horizon_steps must be positive.")
        if not np.isfinite(factor) or not (0.0 < factor <= 1.0):
            raise ValueError("safety_factor must lie in (0, 1].")
        self.maximum_horizon_steps = max_steps
        self.safety_factor = factor
        self.plan_id = canonical_fingerprint(
            {
                "kind": "predictive-verlet-horizon-plan",
                "maximum_horizon_steps": max_steps,
                "safety_factor": factor,
            }
        )

    def evaluate(
        self,
        skin: ArrayLike,
        max_speed: ArrayLike,
        max_acceleration: ArrayLike,
        max_angular_speed: ArrayLike,
        max_radius: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> VerletHorizonEvaluation:
        s = jnp.asarray(skin)
        dtype = s.dtype
        v_max = jnp.asarray(max_speed, dtype=dtype)
        a_max = jnp.asarray(max_acceleration, dtype=dtype)
        w_max = jnp.asarray(max_angular_speed, dtype=dtype)
        r_max = jnp.asarray(max_radius, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)

        valid = (
            jnp.isfinite(s)
            & (s > 0.0)
            & jnp.isfinite(v_max)
            & (v_max >= 0.0)
            & jnp.isfinite(a_max)
            & (a_max >= 0.0)
            & jnp.isfinite(w_max)
            & (w_max >= 0.0)
            & jnp.isfinite(r_max)
            & (r_max >= 0.0)
            & jnp.isfinite(dt)
            & (dt > 0.0)
        )
        eff_skin = self.safety_factor * jnp.maximum(s, 0.0)
        v_eff = jnp.maximum(v_max, 0.0) + jnp.maximum(w_max, 0.0) * jnp.maximum(
            r_max, 0.0
        )
        disc = v_eff * v_eff + jnp.maximum(a_max, 0.0) * eff_skin
        disc_pos = disc > 0.0
        denom = v_eff + jnp.where(disc_pos, jnp.sqrt(jnp.where(disc_pos, disc, 1.0)), 0.0)
        static_system = denom <= 0.0
        safe_denom = jnp.where(static_system, 1.0, denom)
        t_horizon = jnp.where(static_system, jnp.inf, eff_skin / safe_denom)

        safe_dt = jnp.where(dt > 0.0, dt, 1.0)
        max_steps_val = jnp.asarray(self.maximum_horizon_steps, dtype=dtype)
        raw_steps = jnp.floor(jnp.minimum(t_horizon / safe_dt, max_steps_val))
        step_horizon = jnp.where(
            valid,
            jnp.clip(raw_steps, 0.0, max_steps_val).astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        rebuild_required = step_horizon < 1
        return VerletHorizonEvaluation(
            time_horizon=jnp.where(valid, t_horizon, jnp.nan),
            step_horizon=step_horizon,
            effective_surface_speed=v_eff,
            rebuild_required=rebuild_required,
            successful=valid,
        )


@final
class DriftRegulatorState(StrictModule):
    """Asymmetric EMA drift rate and adapted Verlet skin budget."""

    ema_drift_rate: Array
    recommended_skin: Array
    step_count: Array


@final
class FutureDriftRegulator(StrictModule, NonTrainableState):
    """Asymmetric EMA skin-budget regulator (fast upward reaction, slow downward decay)."""

    increase_alpha: float = eqx.field(static=True)
    decay_alpha: float = eqx.field(static=True)
    safety_multiplier: float = eqx.field(static=True)
    minimum_skin: float = eqx.field(static=True)
    maximum_skin: float = eqx.field(static=True)
    target_rebuild_steps: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        increase_alpha: float = 0.5,
        decay_alpha: float = 0.05,
        safety_multiplier: float = 1.25,
        minimum_skin: float = 1.0e-6,
        maximum_skin: float = 1.0,
        target_rebuild_steps: int = 10,
    ) -> None:
        inc = float(increase_alpha)
        dec = float(decay_alpha)
        mult = float(safety_multiplier)
        s_min = float(minimum_skin)
        s_max = float(maximum_skin)
        steps = int(target_rebuild_steps)
        if not np.isfinite(inc) or not np.isfinite(dec) or not (0.0 < dec <= inc <= 1.0):
            raise ValueError("Require 0 < decay_alpha <= increase_alpha <= 1.")
        if not np.isfinite(mult) or mult < 1.0:
            raise ValueError("safety_multiplier must be finite and at least 1.0.")
        if not np.isfinite(s_min) or not np.isfinite(s_max) or not (0.0 < s_min <= s_max):
            raise ValueError("Require 0 < minimum_skin <= maximum_skin.")
        if steps <= 0:
            raise ValueError("target_rebuild_steps must be positive.")
        self.increase_alpha = inc
        self.decay_alpha = dec
        self.safety_multiplier = mult
        self.minimum_skin = s_min
        self.maximum_skin = s_max
        self.target_rebuild_steps = steps
        self.plan_id = canonical_fingerprint(
            {
                "kind": "future-drift-regulator",
                "increase_alpha": inc,
                "decay_alpha": dec,
                "safety_multiplier": mult,
                "minimum_skin": s_min,
                "maximum_skin": s_max,
                "target_rebuild_steps": steps,
            }
        )

    def initialize_state(
        self,
        initial_drift_rate: ArrayLike = 0.0,
        initial_skin: ArrayLike | None = None,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> DriftRegulatorState:
        drift = jnp.maximum(jnp.asarray(initial_drift_rate, dtype=dtype), 0.0)
        skin = (
            jnp.asarray(self.minimum_skin, dtype=dtype)
            if initial_skin is None
            else jnp.clip(
                jnp.asarray(initial_skin, dtype=dtype),
                self.minimum_skin,
                self.maximum_skin,
            )
        )
        return DriftRegulatorState(
            ema_drift_rate=drift,
            recommended_skin=skin,
            step_count=jnp.zeros((), dtype=jnp.int32),
        )

    def update(
        self,
        state: DriftRegulatorState,
        observed_drift_rate: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> DriftRegulatorState:
        dtype = state.ema_drift_rate.dtype
        obs = jnp.maximum(jnp.asarray(observed_drift_rate, dtype=dtype), 0.0)
        dt = jnp.maximum(jnp.asarray(step_size, dtype=dtype), 0.0)
        rising = obs > state.ema_drift_rate
        alpha = jnp.where(rising, self.increase_alpha, self.decay_alpha)
        next_ema = (1.0 - alpha) * state.ema_drift_rate + alpha * obs
        raw_skin = (
            2.0 * self.safety_multiplier * next_ema * self.target_rebuild_steps * dt
        )
        next_skin = jnp.clip(raw_skin, self.minimum_skin, self.maximum_skin)
        return DriftRegulatorState(
            ema_drift_rate=next_ema,
            recommended_skin=next_skin,
            step_count=state.step_count + jnp.asarray(1, dtype=jnp.int32),
        )


__all__ = [
    "AuxiliaryContactWildcardState",
    "ContactWildcardManager",
    "DriftRegulatorState",
    "FamilyTransitionCriterion",
    "FamilyTransitionRule",
    "FutureDriftRegulator",
    "MAX_PARTICLE_FAMILIES",
    "ParticleFamilyPlan",
    "PredictiveVerletHorizonPlan",
    "QuantizedCoordinates",
    "QuantizedVoxelCoordinatePlan",
    "VerletHorizonEvaluation",
    "WildcardRebuildResult",
]
