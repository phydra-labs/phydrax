#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from phydrax._fingerprint import canonical_fingerprint
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.sparse import EdgeRelation

from ._plane_schedule import MortonPlaneSchedulePlan, MortonPlaneScheduleState


class MortonPlaneInteractionEvidence(NonTrainableState, StrictModule):
    """Capacity and geometric evidence for one dual-tree traversal."""

    successful: jax.Array
    schedule_successful: jax.Array
    required_queue: jax.Array
    queue_capacity: jax.Array
    queue_overflow: jax.Array
    required_far: jax.Array
    far_capacity: jax.Array
    far_overflow: jax.Array
    required_near: jax.Array
    near_capacity: jax.Array
    near_overflow: jax.Array
    maximum_accepted_ratio: jax.Array
    finite: jax.Array
    complete: jax.Array


class MortonPlaneInteractionState(NonTrainableState, StrictModule):
    """Accepted node interactions and exact leaf-completion routes."""

    far: EdgeRelation
    near: EdgeRelation
    evidence: MortonPlaneInteractionEvidence


def _pack_queue(
    sources: jax.Array,
    targets: jax.Array,
    valid: jax.Array,
    capacity: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    flat_sources = sources.reshape((-1,)).astype(jnp.int32)
    flat_targets = targets.reshape((-1,)).astype(jnp.int32)
    flat_valid = valid.reshape((-1,))
    required = jnp.sum(flat_valid, dtype=jnp.int32)
    selected = jnp.nonzero(flat_valid, size=capacity, fill_value=0)[0]
    active = jnp.arange(capacity, dtype=jnp.int32) < jnp.minimum(required, capacity)
    return flat_sources[selected], flat_targets[selected], active, required


def _append_far(
    buffer_sources: jax.Array,
    buffer_targets: jax.Array,
    required: jax.Array,
    sources: jax.Array,
    targets: jax.Array,
    valid: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Append the stable accepted prefix without retaining traversal steps."""
    valid = valid.reshape((-1,))
    ranks = jnp.cumsum(valid, dtype=jnp.int32)
    slots = jnp.where(valid, required + ranks - 1, buffer_sources.size)
    return (
        buffer_sources.at[slots].set(sources.reshape((-1,)), mode="drop"),
        buffer_targets.at[slots].set(targets.reshape((-1,)), mode="drop"),
        required + jnp.sum(valid, dtype=jnp.int32),
    )


class MortonPlaneInteractionPlan(StrictModule):
    """Build exact far/near coverage by deterministic dual-tree refinement."""

    source_schedule_plan: MortonPlaneSchedulePlan
    target_schedule_plan: MortonPlaneSchedulePlan
    opening_angle: float = eqx.field(static=True)
    queue_capacity: int = eqx.field(static=True)
    frontier_widths: tuple[int, ...] = eqx.field(static=True)
    far_capacity: int = eqx.field(static=True)
    near_capacity: int = eqx.field(static=True)
    maximum_node_radius: float | None = eqx.field(static=True)
    interaction_cutoff: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        source_schedule_plan: MortonPlaneSchedulePlan,
        target_schedule_plan: MortonPlaneSchedulePlan | None = None,
        *,
        opening_angle: float,
        queue_capacity: int,
        far_capacity: int,
        near_capacity: int,
        maximum_node_radius: float | None = None,
        interaction_cutoff: float | None = None,
        frontier_widths: tuple[int, ...] | None = None,
    ) -> None:
        theta = float(opening_angle)
        queue = int(queue_capacity)
        far = int(far_capacity)
        near = int(near_capacity)
        node_radius = None if maximum_node_radius is None else float(maximum_node_radius)
        cutoff = None if interaction_cutoff is None else float(interaction_cutoff)
        target_plan = (
            source_schedule_plan if target_schedule_plan is None else target_schedule_plan
        )
        if (
            source_schedule_plan.address_plan.dimension
            != target_plan.address_plan.dimension
        ):
            raise ValueError("Source and target schedule dimensions must match.")
        if (
            source_schedule_plan.address_plan.lower != target_plan.address_plan.lower
            or source_schedule_plan.address_plan.upper != target_plan.address_plan.upper
            or source_schedule_plan.address_plan.periodic_axes
            != target_plan.address_plan.periodic_axes
        ):
            raise ValueError(
                "Source and target schedules must share one physical address domain."
            )
        if not 0.0 < theta < 1.0:
            raise ValueError("opening_angle must lie strictly between zero and one.")
        if queue < 1 or far < 1 or near < 1:
            raise ValueError("Dual-tree interaction capacities must be positive.")
        # Count every refinement's candidates before narrowing runtime counters.
        source_children = source_schedule_plan.coarsening_factor
        target_children = target_plan.coarsening_factor
        expanded_capacity = queue * max(source_children, target_children)
        far_count_bound = queue * (
            1
            + (source_schedule_plan.plane_count - 1) * source_children
            + (target_plan.plane_count - 1) * target_children
        )
        seed_capacity = (
            source_schedule_plan.plane_capacities[-1] * target_plan.plane_capacities[-1]
        )
        if (
            max(queue, far, near, expanded_capacity, far_count_bound, seed_capacity)
            > jnp.iinfo(jnp.int32).max
        ):
            raise ValueError(
                "Dual-tree interaction capacities and traversal counters must fit in int32."
            )
        widths = (queue,) if frontier_widths is None else frontier_widths
        if (
            not isinstance(widths, tuple)
            or not widths
            or any(type(width) is not int or width < 1 for width in widths)
            or any(left >= right for left, right in zip(widths, widths[1:]))
            or widths[-1] != queue
        ):
            raise ValueError(
                "frontier_widths must be increasing positive integer widths ending "
                "at queue_capacity."
            )
        if node_radius is not None and (
            not math.isfinite(node_radius) or node_radius <= 0.0
        ):
            raise ValueError("maximum_node_radius must be finite and positive.")
        if cutoff is not None and (not math.isfinite(cutoff) or cutoff <= 0.0):
            raise ValueError("interaction_cutoff must be finite and positive.")
        self.source_schedule_plan = source_schedule_plan
        self.target_schedule_plan = target_plan
        self.opening_angle = theta
        self.queue_capacity = queue
        self.frontier_widths = widths
        self.far_capacity = far
        self.near_capacity = near
        self.maximum_node_radius = node_radius
        self.interaction_cutoff = cutoff
        self.plan_id = canonical_fingerprint(
            {
                "kind": "morton-plane-interaction-plan",
                "source_schedule_plan_id": source_schedule_plan.plan_id,
                "target_schedule_plan_id": target_plan.plan_id,
                "opening_angle": theta,
                "queue_capacity": queue,
                "frontier_widths": widths,
                "far_capacity": far,
                "near_capacity": near,
                "maximum_node_radius": node_radius,
                "interaction_cutoff": cutoff,
            }
        )

    def _classify(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
        source_nodes: jax.Array,
        target_nodes: jax.Array,
        active: jax.Array,
        same: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        source_center = source_schedule.node_centers[source_nodes]
        target_center = target.node_centers[target_nodes]
        source_half_width = source_schedule.node_half_widths[source_nodes]
        target_half_width = target.node_half_widths[target_nodes]
        geometry_finite = (
            jnp.all(jnp.isfinite(source_center), axis=-1)
            & jnp.all(jnp.isfinite(target_center), axis=-1)
            & jnp.all(jnp.isfinite(source_half_width), axis=-1)
            & jnp.all(jnp.isfinite(target_half_width), axis=-1)
        )
        center_distance = jnp.sqrt(jnp.sum((target_center - source_center) ** 2, axis=-1))
        extent = jnp.sqrt(jnp.sum((source_half_width + target_half_width) ** 2, axis=-1))
        ratio = extent / jnp.maximum(
            center_distance, jnp.asarray(jnp.finfo(center_distance.dtype).tiny)
        )
        geometry_finite = (
            geometry_finite
            & jnp.isfinite(center_distance)
            & jnp.isfinite(extent)
            & jnp.isfinite(ratio)
        )
        source_radius = jnp.sqrt(jnp.sum(source_half_width**2, axis=-1))
        target_radius = jnp.sqrt(jnp.sum(target_half_width**2, axis=-1))
        resolved = (
            jnp.asarray(True)
            if self.maximum_node_radius is None
            else (source_radius <= self.maximum_node_radius)
            & (target_radius <= self.maximum_node_radius)
        )
        distinct = jnp.asarray(not same) | (source_nodes != target_nodes)
        if self.interaction_cutoff is None:
            outside = jnp.zeros_like(active)
            fully_inside = jnp.ones_like(active)
        else:
            outside = jnp.maximum(center_distance - extent, 0.0) > self.interaction_cutoff
            fully_inside = center_distance + extent <= self.interaction_cutoff
        accept = (
            active
            & geometry_finite
            & distinct
            & resolved
            & fully_inside
            & (extent < self.opening_angle * center_distance)
        )
        return (
            accept,
            active & ~accept & ~outside,
            ratio,
            jnp.all(~active | geometry_finite),
        )

    def recheck(
        self,
        source_schedule: MortonPlaneScheduleState,
        target_schedule: MortonPlaneScheduleState | None = None,
        /,
        *,
        interactions: MortonPlaneInteractionState,
        same_support: bool | None = None,
    ) -> MortonPlaneInteractionEvidence:
        """Recheck retained far pairs against current geometry.

        The caller must establish unchanged schedule topology and membership.
        Cutoff traversals require rebuilding: retained pairs cannot certify
        coverage of previously omitted pairs after motion.
        """
        target = source_schedule if target_schedule is None else target_schedule
        same = target_schedule is None if same_support is None else bool(same_support)
        self._validate_schedules(source_schedule, target, target_schedule, same)
        if (
            interactions.far.source_size != self.source_schedule_plan.node_capacity
            or interactions.far.target_size != self.target_schedule_plan.node_capacity
            or interactions.near.source_size != self.source_schedule_plan.node_capacity
            or interactions.near.target_size != self.target_schedule_plan.node_capacity
        ):
            raise ValueError("interactions do not match the interaction plan.")
        accepted, _, ratios, finite = self._classify(
            source_schedule,
            target,
            interactions.far.source_indices,
            interactions.far.target_indices,
            interactions.far.valid,
            same,
        )
        finite = finite & self._geometry_finite(source_schedule, target)
        schedule_successful = (
            source_schedule.evidence.successful & target.evidence.successful
        )
        complete = (
            interactions.evidence.complete
            & interactions.evidence.successful
            & schedule_successful
            & finite
            & jnp.all(~interactions.far.valid | accepted)
            & jnp.asarray(self.interaction_cutoff is None)
        )
        return eqx.tree_at(
            lambda evidence: (
                evidence.successful,
                evidence.schedule_successful,
                evidence.maximum_accepted_ratio,
                evidence.finite,
                evidence.complete,
            ),
            interactions.evidence,
            (
                complete,
                schedule_successful,
                jnp.max(jnp.where(interactions.far.valid, ratios, 0.0), initial=0.0),
                finite,
                complete,
            ),
        )

    def _geometry_finite(
        self,
        source: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
    ) -> jax.Array:
        return jnp.all(
            ~source.node_active
            | (
                jnp.all(jnp.isfinite(source.node_centers), axis=-1)
                & jnp.all(jnp.isfinite(source.node_half_widths), axis=-1)
            )
        ) & jnp.all(
            ~target.node_active
            | (
                jnp.all(jnp.isfinite(target.node_centers), axis=-1)
                & jnp.all(jnp.isfinite(target.node_half_widths), axis=-1)
            )
        )

    def _validate_schedules(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
        target_schedule: MortonPlaneScheduleState | None,
        same: bool,
    ) -> None:
        if (
            same
            and target_schedule is not None
            and target_schedule is not source_schedule
        ):
            raise ValueError("same_support requires one aliased source/target schedule.")
        if source_schedule.node_active.shape != (
            self.source_schedule_plan.node_capacity,
        ):
            raise ValueError("source_schedule does not match the interaction plan.")
        if target.node_active.shape != (self.target_schedule_plan.node_capacity,):
            raise ValueError("target_schedule does not match the interaction plan.")

    def build(
        self,
        source_schedule: MortonPlaneScheduleState,
        target_schedule: MortonPlaneScheduleState | None = None,
        /,
        *,
        same_support: bool | None = None,
    ) -> MortonPlaneInteractionState:
        target = source_schedule if target_schedule is None else target_schedule
        same = target_schedule is None if same_support is None else bool(same_support)
        self._validate_schedules(source_schedule, target, target_schedule, same)
        source_top_plane = self.source_schedule_plan.plane_count - 1
        target_top_plane = self.target_schedule_plan.plane_count - 1
        source_top_capacity = self.source_schedule_plan.plane_capacities[-1]
        target_top_capacity = self.target_schedule_plan.plane_capacities[-1]
        source_top_rank = jnp.arange(source_top_capacity, dtype=jnp.int32)
        target_top_rank = jnp.arange(target_top_capacity, dtype=jnp.int32)
        source_top_nodes = (
            source_schedule.plane_offsets[source_top_plane] + source_top_rank
        )
        target_top_nodes = target.plane_offsets[target_top_plane] + target_top_rank
        source_top_valid = (
            source_top_rank < source_schedule.plane_active_counts[source_top_plane]
        )
        target_top_valid = target_top_rank < target.plane_active_counts[target_top_plane]
        seed_sources = jnp.broadcast_to(
            source_top_nodes[None, :],
            (target_top_capacity, source_top_capacity),
        )
        seed_targets = jnp.broadcast_to(
            target_top_nodes[:, None],
            (target_top_capacity, source_top_capacity),
        )
        seed_valid = target_top_valid[:, None] & source_top_valid[None, :]
        sources, targets, queue_valid, seed_required = _pack_queue(
            seed_sources,
            seed_targets,
            seed_valid,
            self.queue_capacity,
        )
        maximum_required_queue = seed_required
        queue_overflow = seed_required > self.queue_capacity
        far_sources = jnp.zeros((self.far_capacity,), dtype=jnp.int32)
        far_targets = jnp.zeros((self.far_capacity,), dtype=jnp.int32)
        required_far = jnp.asarray(0, dtype=jnp.int32)
        maximum_ratio = jnp.asarray(0.0, dtype=source_schedule.node_centers.dtype)
        finite = self._geometry_finite(source_schedule, target)
        target_offsets = jnp.arange(
            self.target_schedule_plan.coarsening_factor, dtype=jnp.int32
        )
        source_offsets = jnp.arange(
            self.source_schedule_plan.coarsening_factor, dtype=jnp.int32
        )

        def split_target(
            source_nodes: jax.Array,
            target_nodes: jax.Array,
            active: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            has_children = target.node_planes[target_nodes] > 0
            starts = jnp.where(
                has_children,
                target.node_child_starts[target_nodes],
                target_nodes,
            )
            counts = jnp.where(
                has_children,
                target.node_child_counts[target_nodes],
                1,
            )
            expanded_targets = starts[:, None] + target_offsets[None, :]
            expanded_sources = jnp.broadcast_to(
                source_nodes[:, None], expanded_targets.shape
            )
            expanded_valid = active[:, None] & (target_offsets[None, :] < counts[:, None])
            return expanded_sources, expanded_targets, expanded_valid

        def split_source(
            source_nodes: jax.Array,
            target_nodes: jax.Array,
            active: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            has_children = source_schedule.node_planes[source_nodes] > 0
            starts = jnp.where(
                has_children,
                source_schedule.node_child_starts[source_nodes],
                source_nodes,
            )
            counts = jnp.where(
                has_children,
                source_schedule.node_child_counts[source_nodes],
                1,
            )
            expanded_sources = starts[:, None] + source_offsets[None, :]
            expanded_targets = jnp.broadcast_to(
                target_nodes[:, None], expanded_sources.shape
            )
            expanded_valid = active[:, None] & (source_offsets[None, :] < counts[:, None])
            return expanded_sources, expanded_targets, expanded_valid

        def step(
            state: tuple[jax.Array, ...],
            split: Callable[
                [jax.Array, jax.Array, jax.Array],
                tuple[jax.Array, jax.Array, jax.Array],
            ]
            | None,
        ) -> tuple[jax.Array, ...]:
            def branch_for_width(
                width: int,
            ) -> Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]]:
                def branch(operand: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                    (
                        current_sources,
                        current_targets,
                        current_valid,
                        maximum_required,
                        overflow,
                        buffer_sources,
                        buffer_targets,
                        far_required,
                        ratio_maximum,
                        geometry_finite,
                    ) = operand
                    expanded_sources = current_sources[:width]
                    expanded_targets = current_targets[:width]
                    expanded_valid = current_valid[:width]
                    if split is not None:
                        expanded_sources, expanded_targets, expanded_valid = split(
                            expanded_sources, expanded_targets, expanded_valid
                        )
                    accept, opened, ratios, step_finite = self._classify(
                        source_schedule,
                        target,
                        expanded_sources,
                        expanded_targets,
                        expanded_valid,
                        same,
                    )
                    buffer_sources, buffer_targets, far_required = _append_far(
                        buffer_sources,
                        buffer_targets,
                        far_required,
                        expanded_sources,
                        expanded_targets,
                        accept,
                    )
                    next_sources, next_targets, next_valid, required = _pack_queue(
                        expanded_sources,
                        expanded_targets,
                        opened,
                        self.queue_capacity,
                    )
                    return (
                        next_sources,
                        next_targets,
                        next_valid,
                        jnp.maximum(maximum_required, required),
                        overflow | (required > self.queue_capacity),
                        buffer_sources,
                        buffer_targets,
                        far_required,
                        jnp.maximum(
                            ratio_maximum,
                            jnp.max(jnp.where(accept, ratios, 0.0), initial=0.0),
                        ),
                        geometry_finite & step_finite,
                    )

                return branch

            if len(self.frontier_widths) == 1:
                return branch_for_width(self.queue_capacity)(state)
            live_count = jnp.sum(state[2], dtype=jnp.int32)
            rung = jnp.sum(
                live_count > jnp.asarray(self.frontier_widths[:-1], dtype=jnp.int32),
                dtype=jnp.int32,
            )
            return jax.lax.switch(
                rung,
                tuple(branch_for_width(width) for width in self.frontier_widths),
                state,
            )

        state = (
            sources,
            targets,
            queue_valid,
            maximum_required_queue,
            queue_overflow,
            far_sources,
            far_targets,
            required_far,
            maximum_ratio,
            finite,
        )
        state = step(state, None)
        for _ in range(self.target_schedule_plan.plane_count - 1):
            state = step(state, split_target)
        for _ in range(self.source_schedule_plan.plane_count - 1):
            state = step(state, split_source)
        (
            sources,
            targets,
            queue_valid,
            maximum_required_queue,
            queue_overflow,
            far_sources,
            far_targets,
            required_far,
            maximum_ratio,
            finite,
        ) = state
        far_valid = jnp.arange(self.far_capacity, dtype=jnp.int32) < jnp.minimum(
            required_far, self.far_capacity
        )
        far_overflow = required_far > self.far_capacity

        required_near = jnp.sum(queue_valid, dtype=jnp.int32)
        near_selected = jnp.nonzero(queue_valid, size=self.near_capacity, fill_value=0)[0]
        near_valid = jnp.arange(self.near_capacity, dtype=jnp.int32) < jnp.minimum(
            required_near, self.near_capacity
        )
        near_overflow = required_near > self.near_capacity
        finite = finite & jnp.isfinite(maximum_ratio)
        complete = (
            source_schedule.evidence.successful
            & target.evidence.successful
            & ~queue_overflow
            & ~far_overflow
            & ~near_overflow
            & finite
        )
        far_valid = far_valid & complete
        near_valid = near_valid & complete
        far = EdgeRelation(
            jnp.where(far_valid, far_sources, 0),
            jnp.where(far_valid, far_targets, 0),
            source_size=self.source_schedule_plan.node_capacity,
            target_size=self.target_schedule_plan.node_capacity,
            valid=far_valid,
        )
        near = EdgeRelation(
            jnp.where(near_valid, sources[near_selected], 0),
            jnp.where(near_valid, targets[near_selected], 0),
            source_size=self.source_schedule_plan.node_capacity,
            target_size=self.target_schedule_plan.node_capacity,
            valid=near_valid,
        )
        evidence = MortonPlaneInteractionEvidence(
            successful=complete,
            schedule_successful=(
                source_schedule.evidence.successful & target.evidence.successful
            ),
            required_queue=maximum_required_queue,
            queue_capacity=jnp.asarray(self.queue_capacity, dtype=jnp.int32),
            queue_overflow=queue_overflow,
            required_far=required_far,
            far_capacity=jnp.asarray(self.far_capacity, dtype=jnp.int32),
            far_overflow=far_overflow,
            required_near=required_near,
            near_capacity=jnp.asarray(self.near_capacity, dtype=jnp.int32),
            near_overflow=near_overflow,
            maximum_accepted_ratio=maximum_ratio,
            finite=finite,
            complete=complete,
        )
        return MortonPlaneInteractionState(far=far, near=near, evidence=evidence)


def _dehnen_error_numerator(
    source_powers: jax.Array,
    target_radius: jax.Array,
    source_radius: jax.Array,
    center_distance: jax.Array,
    *,
    expansion_order: int,
    gravitational_constant: float,
    safety_factor: float,
) -> jax.Array:
    """Compute Dehnen (2014) cell-pair error numerator ``E_BA(M_A, r_B, R)``.

    The physical acceleration truncation bound is ``E_BA / R**p``, so comparing
    ``E_BA <= epsilon * a_min * R**p`` guarantees per-interaction acceleration
    error bounded by ``epsilon * a_min``.
    """
    dtype = center_distance.dtype
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    safe_distance = jnp.maximum(center_distance, tiny)
    rho = (source_radius + target_radius) / safe_distance
    tail_denominator = jnp.maximum(1.0 - rho, jnp.asarray(1.0e-6, dtype=dtype))
    weighted_sum = jnp.zeros_like(center_distance)
    for k in range(expansion_order + 1):
        binomial = float(math.comb(expansion_order, k))
        weighted_sum = weighted_sum + (
            jnp.asarray(binomial, dtype=dtype)
            * source_powers[..., k]
            * (target_radius ** (expansion_order - k))
        )
    prefactor = jnp.asarray(
        gravitational_constant * safety_factor * float(expansion_order + 1),
        dtype=dtype,
    ) / (safe_distance * safe_distance * tail_denominator)
    return prefactor * weighted_sum


def _validate_dehnen_mac_params(
    expansion_order: int,
    tolerance: float,
    theta_max: float,
    fallback_opening_angle: float | None,
    gravitational_constant: float,
    safety_factor: float,
) -> tuple[int, float, float, float, float, float]:
    order = int(expansion_order)
    epsilon = float(tolerance)
    theta_cap = float(theta_max)
    fallback_theta = (
        theta_cap if fallback_opening_angle is None else float(fallback_opening_angle)
    )
    gravity = float(gravitational_constant)
    safety = float(safety_factor)
    invalid = (
        order < 1
        or not math.isfinite(epsilon)
        or epsilon <= 0.0
        or not (0.0 < theta_cap < 1.0)
        or not (0.0 < fallback_theta < 1.0)
        or not math.isfinite(gravity)
        or gravity <= 0.0
        or not math.isfinite(safety)
        or safety <= 0.0
    )
    if invalid:
        raise ValueError("Dehnen error-bound MAC parameters are invalid.")
    return order, epsilon, theta_cap, fallback_theta, gravity, safety


def _dehnen_directional_ok(
    error_numerator: jax.Array,
    safe_r_pow: jax.Array,
    min_acceleration: ArrayLike | None,
    geometric_ok: jax.Array,
    fallback_ok: jax.Array,
    epsilon: float,
) -> jax.Array:
    if min_acceleration is None:
        return fallback_ok
    dtype = error_numerator.dtype
    a_min = jnp.asarray(min_acceleration, dtype=dtype)
    has_accel = jnp.isfinite(a_min) & (a_min > 0.0)
    dehnen_ok = error_numerator <= jnp.asarray(epsilon, dtype=dtype) * a_min * safe_r_pow
    return jnp.where(has_accel, geometric_ok & dehnen_ok, fallback_ok)


def dehnen_mac_admissible(
    source_centers: ArrayLike,
    target_centers: ArrayLike,
    source_radii: ArrayLike,
    target_radii: ArrayLike,
    source_multipole_powers: ArrayLike,
    target_min_acceleration: ArrayLike | None,
    /,
    *,
    expansion_order: int,
    tolerance: float,
    theta_max: float = 0.7,
    fallback_opening_angle: float | None = None,
    gravitational_constant: float = 1.0,
    safety_factor: float = 1.0,
    active: ArrayLike | None = None,
    distinct: ArrayLike | None = None,
    target_multipole_powers: ArrayLike | None = None,
    source_min_acceleration: ArrayLike | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate Dehnen (2014) acceleration-adaptive error-bound MAC admissibility.

    Tests ``E_BA(M_A, r_B, R) <= tolerance * a_min * R**p`` together with the
    geometric convergence ceiling ``(r_A + r_B) < theta_max * R``. On step 0
    (``target_min_acceleration is None`` or non-positive ``a_min``), falls back
    to the geometric MAC with ``fallback_opening_angle`` (defaulting to
    ``theta_max``).

    When ``target_multipole_powers`` and ``source_min_acceleration`` are also
    provided, enforces symmetric admissibility in both directions ``A -> B``
    and ``B -> A``.

    Returns ``(admissible, error_bound, geometric_ratio)`` where
    ``error_bound = E_BA / R**p`` has units of acceleration and
    ``geometric_ratio = (r_A + r_B) / R``.
    """
    order, epsilon, theta_cap, fallback_theta, gravity, safety = (
        _validate_dehnen_mac_params(
            expansion_order,
            tolerance,
            theta_max,
            fallback_opening_angle,
            gravitational_constant,
            safety_factor,
        )
    )
    src_center = jnp.asarray(source_centers)
    dtype = src_center.dtype
    tgt_center = jnp.asarray(target_centers, dtype=dtype)
    src_radius = jnp.asarray(source_radii, dtype=dtype)
    tgt_radius = jnp.asarray(target_radii, dtype=dtype)
    src_powers = jnp.asarray(source_multipole_powers, dtype=dtype)
    if src_powers.shape[-1] != order + 1:
        raise ValueError(
            f"source_multipole_powers must have trailing size {order + 1}; "
            f"got {src_powers.shape[-1]}."
        )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    dist_sq = jnp.sum((tgt_center - src_center) ** 2, axis=-1)
    dist_pos = dist_sq > zero
    center_distance = jnp.where(
        dist_pos,
        jnp.sqrt(jnp.where(dist_pos, dist_sq, one)),
        zero,
    )
    extent = src_radius + tgt_radius
    ratio = extent / jnp.maximum(center_distance, tiny)
    finite = (
        jnp.all(jnp.isfinite(src_center), axis=-1)
        & jnp.all(jnp.isfinite(tgt_center), axis=-1)
        & jnp.isfinite(src_radius)
        & jnp.isfinite(tgt_radius)
        & jnp.all(jnp.isfinite(src_powers), axis=-1)
        & jnp.isfinite(center_distance)
        & jnp.isfinite(ratio)
    )
    active_mask = (
        jnp.ones(center_distance.shape, dtype=jnp.bool_)
        if active is None
        else jnp.asarray(active, dtype=jnp.bool_)
    )
    distinct_mask = (
        jnp.ones(center_distance.shape, dtype=jnp.bool_)
        if distinct is None
        else jnp.asarray(distinct, dtype=jnp.bool_)
    )
    geometric_ok = extent < theta_cap * center_distance
    fallback_ok = extent < fallback_theta * center_distance
    e_ba = _dehnen_error_numerator(
        src_powers,
        tgt_radius,
        src_radius,
        center_distance,
        expansion_order=order,
        gravitational_constant=gravity,
        safety_factor=safety,
    )
    safe_r_pow = jnp.maximum(center_distance, tiny) ** order
    error_bound = e_ba / safe_r_pow
    forward_ok = _dehnen_directional_ok(
        e_ba, safe_r_pow, target_min_acceleration, geometric_ok, fallback_ok, epsilon
    )
    if target_multipole_powers is not None:
        tgt_powers = jnp.asarray(target_multipole_powers, dtype=dtype)
        if tgt_powers.shape[-1] != order + 1:
            raise ValueError(
                f"target_multipole_powers must have trailing size {order + 1}; "
                f"got {tgt_powers.shape[-1]}."
            )
        finite = finite & jnp.all(jnp.isfinite(tgt_powers), axis=-1)
        e_ab = _dehnen_error_numerator(
            tgt_powers,
            src_radius,
            tgt_radius,
            center_distance,
            expansion_order=order,
            gravitational_constant=gravity,
            safety_factor=safety,
        )
        error_bound = jnp.maximum(error_bound, e_ab / safe_r_pow)
        reverse_ok = _dehnen_directional_ok(
            e_ab, safe_r_pow, source_min_acceleration, geometric_ok, fallback_ok, epsilon
        )
        forward_ok = forward_ok & reverse_ok
    admissible = active_mask & distinct_mask & finite & forward_ok
    return admissible, error_bound, ratio


def _split_plane_side(
    schedule: MortonPlaneScheduleState,
    nodes: jax.Array,
    other_nodes: jax.Array,
    active: jax.Array,
    offsets: jax.Array,
    *,
    split_target: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    has_children = schedule.node_planes[nodes] > 0
    starts = jnp.where(has_children, schedule.node_child_starts[nodes], nodes)
    counts = jnp.where(has_children, schedule.node_child_counts[nodes], 1)
    expanded_side = starts[:, None] + offsets[None, :]
    expanded_other = jnp.broadcast_to(other_nodes[:, None], expanded_side.shape)
    expanded_valid = active[:, None] & (offsets[None, :] < counts[:, None])
    if split_target:
        return expanded_other, expanded_side, expanded_valid
    return expanded_side, expanded_other, expanded_valid


def _split_plane_both(
    source_schedule: MortonPlaneScheduleState,
    target_schedule: MortonPlaneScheduleState,
    source_nodes: jax.Array,
    target_nodes: jax.Array,
    active: jax.Array,
    source_offsets: jax.Array,
    target_offsets: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    src_has = source_schedule.node_planes[source_nodes] > 0
    tgt_has = target_schedule.node_planes[target_nodes] > 0
    src_starts = jnp.where(
        src_has, source_schedule.node_child_starts[source_nodes], source_nodes
    )
    src_counts = jnp.where(src_has, source_schedule.node_child_counts[source_nodes], 1)
    tgt_starts = jnp.where(
        tgt_has, target_schedule.node_child_starts[target_nodes], target_nodes
    )
    tgt_counts = jnp.where(tgt_has, target_schedule.node_child_counts[target_nodes], 1)
    exp_src = src_starts[:, None, None] + source_offsets[None, None, :]
    exp_tgt = tgt_starts[:, None, None] + target_offsets[None, :, None]
    shape = (source_nodes.shape[0], target_offsets.shape[0], source_offsets.shape[0])
    exp_src = jnp.broadcast_to(exp_src, shape)
    exp_tgt = jnp.broadcast_to(exp_tgt, shape)
    exp_valid = (
        active[:, None, None]
        & (target_offsets[None, :, None] < tgt_counts[:, None, None])
        & (source_offsets[None, None, :] < src_counts[:, None, None])
    )
    return exp_src, exp_tgt, exp_valid


def _validate_dehnen_capacities(
    source_plan: MortonPlaneSchedulePlan,
    target_plan: MortonPlaneSchedulePlan,
    queue: int,
    far: int,
    near: int,
    symmetric: bool,
) -> None:
    if queue < 1 or far < 1 or near < 1:
        raise ValueError("Dehnen MAC interaction capacities must be positive.")
    src_factor = source_plan.coarsening_factor
    tgt_factor = target_plan.coarsening_factor
    branch = src_factor * tgt_factor if symmetric else max(src_factor, tgt_factor)
    expanded_capacity = queue * branch
    seed_capacity = source_plan.plane_capacities[-1] * target_plan.plane_capacities[-1]
    if max(queue, far, near, expanded_capacity, seed_capacity) > jnp.iinfo(jnp.int32).max:
        raise ValueError(
            "Dehnen MAC interaction capacities and traversal counters must fit in int32."
        )


@final
class DehnenErrorBoundMACPlan(StrictModule, NonTrainableState):
    """Dual-tree interaction builder using Dehnen (2014) error-bound MAC.

    Replaces fixed geometric opening angles with the exact acceleration-adaptive
    multipole error criterion ``E_BA(M_A, r_B, R) <= tolerance * a_min * R**p``
    (falling back to ``fallback_opening_angle`` on step 0 when no previous
    acceleration is supplied). Alternating or level-synchronous splits keep
    source and target scales matched, cutting far-field M2L counts while
    preserving exact near/far partition coverage.
    """

    source_schedule_plan: MortonPlaneSchedulePlan
    target_schedule_plan: MortonPlaneSchedulePlan
    expansion_order: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    theta_max: float = eqx.field(static=True)
    fallback_opening_angle: float = eqx.field(static=True)
    gravitational_constant: float = eqx.field(static=True)
    queue_capacity: int = eqx.field(static=True)
    far_capacity: int = eqx.field(static=True)
    near_capacity: int = eqx.field(static=True)
    symmetric: bool = eqx.field(static=True)
    safety_factor: float = eqx.field(static=True)
    interaction_cutoff: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        source_schedule_plan: MortonPlaneSchedulePlan,
        target_schedule_plan: MortonPlaneSchedulePlan | None = None,
        *,
        expansion_order: int,
        tolerance: float,
        theta_max: float = 0.75,
        fallback_opening_angle: float | None = None,
        gravitational_constant: float = 1.0,
        queue_capacity: int,
        far_capacity: int,
        near_capacity: int,
        symmetric: bool = False,
        safety_factor: float = 1.0,
        interaction_cutoff: float | None = None,
    ) -> None:
        target_plan = (
            source_schedule_plan if target_schedule_plan is None else target_schedule_plan
        )
        if (
            source_schedule_plan.address_plan.dimension
            != target_plan.address_plan.dimension
        ):
            raise ValueError("Source and target schedule dimensions must match.")
        if (
            source_schedule_plan.address_plan.lower != target_plan.address_plan.lower
            or source_schedule_plan.address_plan.upper != target_plan.address_plan.upper
            or source_schedule_plan.address_plan.periodic_axes
            != target_plan.address_plan.periodic_axes
        ):
            raise ValueError(
                "Source and target schedules must share one physical address domain."
            )
        order = int(expansion_order)
        epsilon = float(tolerance)
        theta_cap = float(theta_max)
        fallback = (
            min(theta_cap, 0.5)
            if fallback_opening_angle is None
            else float(fallback_opening_angle)
        )
        gravity = float(gravitational_constant)
        safety = float(safety_factor)
        cutoff = None if interaction_cutoff is None else float(interaction_cutoff)
        queue = int(queue_capacity)
        far = int(far_capacity)
        near = int(near_capacity)
        sym = bool(symmetric)
        if order < 1:
            raise ValueError("expansion_order must be at least 1.")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("tolerance must be finite and positive.")
        if not (0.0 < theta_cap < 1.0) or not (0.0 < fallback < 1.0):
            raise ValueError("theta_max and fallback_opening_angle must lie in (0, 1).")
        if not math.isfinite(gravity) or gravity <= 0.0:
            raise ValueError("gravitational_constant must be finite and positive.")
        if not math.isfinite(safety) or safety <= 0.0:
            raise ValueError("safety_factor must be finite and positive.")
        if cutoff is not None and (not math.isfinite(cutoff) or cutoff <= 0.0):
            raise ValueError("interaction_cutoff must be finite and positive.")
        _validate_dehnen_capacities(
            source_schedule_plan, target_plan, queue, far, near, sym
        )
        self.source_schedule_plan = source_schedule_plan
        self.target_schedule_plan = target_plan
        self.expansion_order = order
        self.tolerance = epsilon
        self.theta_max = theta_cap
        self.fallback_opening_angle = fallback
        self.gravitational_constant = gravity
        self.queue_capacity = queue
        self.far_capacity = far
        self.near_capacity = near
        self.symmetric = sym
        self.safety_factor = safety
        self.interaction_cutoff = cutoff
        self.plan_id = canonical_fingerprint(
            {
                "kind": "dehnen-error-bound-mac-plan",
                "source_schedule_plan_id": source_schedule_plan.plan_id,
                "target_schedule_plan_id": target_plan.plan_id,
                "expansion_order": order,
                "tolerance": epsilon,
                "theta_max": theta_cap,
                "fallback_opening_angle": fallback,
                "gravitational_constant": gravity,
                "queue_capacity": queue,
                "far_capacity": far,
                "near_capacity": near,
                "symmetric": sym,
                "safety_factor": safety,
                "interaction_cutoff": cutoff,
            }
        )

    def _classify_pairs(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
        source_nodes: jax.Array,
        target_nodes: jax.Array,
        active: jax.Array,
        same: bool,
        src_powers: jax.Array,
        tgt_min_accel: jax.Array | None,
        tgt_powers: jax.Array | None,
        src_min_accel: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        src_center = source_schedule.node_centers[source_nodes]
        tgt_center = target.node_centers[target_nodes]
        src_hw = source_schedule.node_half_widths[source_nodes]
        tgt_hw = target.node_half_widths[target_nodes]
        dtype = src_hw.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        src_hw_sq = jnp.sum(src_hw * src_hw, axis=-1)
        tgt_hw_sq = jnp.sum(tgt_hw * tgt_hw, axis=-1)
        src_rad = jnp.where(
            src_hw_sq > zero,
            jnp.sqrt(jnp.where(src_hw_sq > zero, src_hw_sq, one)),
            zero,
        )
        tgt_rad = jnp.where(
            tgt_hw_sq > zero,
            jnp.sqrt(jnp.where(tgt_hw_sq > zero, tgt_hw_sq, one)),
            zero,
        )
        distinct = jnp.asarray(not same) | (source_nodes != target_nodes)
        admissible, _, ratio = dehnen_mac_admissible(
            src_center,
            tgt_center,
            src_rad,
            tgt_rad,
            src_powers[source_nodes],
            None if tgt_min_accel is None else tgt_min_accel[target_nodes],
            expansion_order=self.expansion_order,
            tolerance=self.tolerance,
            theta_max=self.theta_max,
            fallback_opening_angle=self.fallback_opening_angle,
            gravitational_constant=self.gravitational_constant,
            safety_factor=self.safety_factor,
            active=active,
            distinct=distinct,
            target_multipole_powers=(
                None if tgt_powers is None else tgt_powers[target_nodes]
            ),
            source_min_acceleration=(
                None if src_min_accel is None else src_min_accel[source_nodes]
            ),
        )
        geometry_finite = (
            jnp.all(jnp.isfinite(src_center), axis=-1)
            & jnp.all(jnp.isfinite(tgt_center), axis=-1)
            & jnp.isfinite(src_rad)
            & jnp.isfinite(tgt_rad)
            & jnp.isfinite(ratio)
        )
        if self.interaction_cutoff is None:
            outside = jnp.zeros_like(active)
            fully_inside = jnp.ones_like(active)
        else:
            cutoff_arr = jnp.asarray(self.interaction_cutoff, dtype=dtype)
            dist_sq = jnp.sum((tgt_center - src_center) ** 2, axis=-1)
            dist_pos = dist_sq > zero
            center_distance = jnp.where(
                dist_pos,
                jnp.sqrt(jnp.where(dist_pos, dist_sq, one)),
                zero,
            )
            extent = src_rad + tgt_rad
            outside = jnp.maximum(center_distance - extent, zero) > cutoff_arr
            fully_inside = center_distance + extent <= cutoff_arr
        accepted = admissible & fully_inside
        return (
            accepted,
            active & ~accepted & ~outside,
            ratio,
            jnp.all(~active | geometry_finite),
        )

    def _seed_top_pairs(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        src_top = self.source_schedule_plan.plane_count - 1
        tgt_top = self.target_schedule_plan.plane_count - 1
        src_cap = self.source_schedule_plan.plane_capacities[-1]
        tgt_cap = self.target_schedule_plan.plane_capacities[-1]
        src_rank = jnp.arange(src_cap, dtype=jnp.int32)
        tgt_rank = jnp.arange(tgt_cap, dtype=jnp.int32)
        src_nodes = source_schedule.plane_offsets[src_top] + src_rank
        tgt_nodes = target.plane_offsets[tgt_top] + tgt_rank
        src_valid = src_rank < source_schedule.plane_active_counts[src_top]
        tgt_valid = tgt_rank < target.plane_active_counts[tgt_top]
        seed_sources = jnp.broadcast_to(src_nodes[None, :], (tgt_cap, src_cap))
        seed_targets = jnp.broadcast_to(tgt_nodes[:, None], (tgt_cap, src_cap))
        seed_valid = tgt_valid[:, None] & src_valid[None, :]
        return _pack_queue(seed_sources, seed_targets, seed_valid, self.queue_capacity)

    def _validate_build_inputs(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
        target_schedule: MortonPlaneScheduleState | None,
        same: bool,
        source_multipole_powers: ArrayLike,
        target_min_acceleration: ArrayLike | None,
        target_multipole_powers: ArrayLike | None,
        source_min_acceleration: ArrayLike | None,
    ) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
        if (
            same
            and target_schedule is not None
            and target_schedule is not source_schedule
        ):
            raise ValueError("same_support requires one aliased source/target schedule.")
        src_node_cap = self.source_schedule_plan.node_capacity
        tgt_node_cap = self.target_schedule_plan.node_capacity
        if source_schedule.node_active.shape != (src_node_cap,):
            raise ValueError("source_schedule does not match the Dehnen MAC plan.")
        if target.node_active.shape != (tgt_node_cap,):
            raise ValueError("target_schedule does not match the Dehnen MAC plan.")
        dtype = source_schedule.node_centers.dtype
        src_powers = jnp.asarray(source_multipole_powers, dtype=dtype)
        if src_powers.shape != (src_node_cap, self.expansion_order + 1):
            raise ValueError(
                "source_multipole_powers shape must match (node_capacity, order + 1)."
            )
        tgt_min_accel = (
            None
            if target_min_acceleration is None
            else jnp.asarray(target_min_acceleration, dtype=dtype)
        )
        if tgt_min_accel is not None and tgt_min_accel.shape != (tgt_node_cap,):
            raise ValueError("target_min_acceleration must match target node_capacity.")
        if not self.symmetric:
            return src_powers, tgt_min_accel, None, None
        tgt_powers = (
            src_powers
            if (target_multipole_powers is None and same)
            else (
                None
                if target_multipole_powers is None
                else jnp.asarray(target_multipole_powers, dtype=dtype)
            )
        )
        src_min_accel = (
            tgt_min_accel
            if (source_min_acceleration is None and same)
            else (
                None
                if source_min_acceleration is None
                else jnp.asarray(source_min_acceleration, dtype=dtype)
            )
        )
        return src_powers, tgt_min_accel, tgt_powers, src_min_accel

    def _run_splits(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
        state: tuple[jax.Array, ...],
        classify_and_pack: Callable[..., tuple[jax.Array, ...]],
    ) -> tuple[jax.Array, ...]:
        src_offsets = jnp.arange(
            self.source_schedule_plan.coarsening_factor, dtype=jnp.int32
        )
        tgt_offsets = jnp.arange(
            self.target_schedule_plan.coarsening_factor, dtype=jnp.int32
        )
        src_splits = self.source_schedule_plan.plane_count - 1
        tgt_splits = self.target_schedule_plan.plane_count - 1
        if self.symmetric:
            matched = min(src_splits, tgt_splits)
            for _ in range(matched):
                exp_src, exp_tgt, exp_valid = _split_plane_both(
                    source_schedule,
                    target,
                    state[0],
                    state[1],
                    state[2],
                    src_offsets,
                    tgt_offsets,
                )
                state = classify_and_pack(exp_src, exp_tgt, exp_valid, *state[3:])
            for _ in range(tgt_splits - matched):
                exp_src, exp_tgt, exp_valid = _split_plane_side(
                    target, state[1], state[0], state[2], tgt_offsets, split_target=True
                )
                state = classify_and_pack(exp_src, exp_tgt, exp_valid, *state[3:])
            for _ in range(src_splits - matched):
                exp_src, exp_tgt, exp_valid = _split_plane_side(
                    source_schedule,
                    state[0],
                    state[1],
                    state[2],
                    src_offsets,
                    split_target=False,
                )
                state = classify_and_pack(exp_src, exp_tgt, exp_valid, *state[3:])
            return state
        rem_tgt = tgt_splits
        rem_src = src_splits
        while rem_tgt > 0 or rem_src > 0:
            if rem_tgt >= rem_src and rem_tgt > 0:
                exp_src, exp_tgt, exp_valid = _split_plane_side(
                    target, state[1], state[0], state[2], tgt_offsets, split_target=True
                )
                state = classify_and_pack(exp_src, exp_tgt, exp_valid, *state[3:])
                rem_tgt -= 1
            if rem_src > 0:
                exp_src, exp_tgt, exp_valid = _split_plane_side(
                    source_schedule,
                    state[0],
                    state[1],
                    state[2],
                    src_offsets,
                    split_target=False,
                )
                state = classify_and_pack(exp_src, exp_tgt, exp_valid, *state[3:])
                rem_src -= 1
        return state

    def _finalize_interactions(
        self,
        source_schedule: MortonPlaneScheduleState,
        target: MortonPlaneScheduleState,
        state: tuple[jax.Array, ...],
    ) -> MortonPlaneInteractionState:
        (
            sources,
            targets,
            queue_valid,
            max_queue,
            queue_overflow,
            far_sources,
            far_targets,
            required_far,
            max_ratio,
            finite,
        ) = state
        src_node_cap = self.source_schedule_plan.node_capacity
        tgt_node_cap = self.target_schedule_plan.node_capacity
        far_valid = jnp.arange(self.far_capacity, dtype=jnp.int32) < jnp.minimum(
            required_far, self.far_capacity
        )
        far_overflow = required_far > self.far_capacity
        required_near = jnp.sum(queue_valid, dtype=jnp.int32)
        near_selected = jnp.nonzero(queue_valid, size=self.near_capacity, fill_value=0)[0]
        near_valid = jnp.arange(self.near_capacity, dtype=jnp.int32) < jnp.minimum(
            required_near, self.near_capacity
        )
        near_overflow = required_near > self.near_capacity
        finite = finite & jnp.isfinite(max_ratio)
        complete = (
            source_schedule.evidence.successful
            & target.evidence.successful
            & ~queue_overflow
            & ~far_overflow
            & ~near_overflow
            & finite
        )
        far_valid = far_valid & complete
        near_valid = near_valid & complete
        far = EdgeRelation(
            jnp.where(far_valid, far_sources, 0),
            jnp.where(far_valid, far_targets, 0),
            source_size=src_node_cap,
            target_size=tgt_node_cap,
            valid=far_valid,
        )
        near = EdgeRelation(
            jnp.where(near_valid, sources[near_selected], 0),
            jnp.where(near_valid, targets[near_selected], 0),
            source_size=src_node_cap,
            target_size=tgt_node_cap,
            valid=near_valid,
        )
        evidence = MortonPlaneInteractionEvidence(
            successful=complete,
            schedule_successful=(
                source_schedule.evidence.successful & target.evidence.successful
            ),
            required_queue=max_queue,
            queue_capacity=jnp.asarray(self.queue_capacity, dtype=jnp.int32),
            queue_overflow=queue_overflow,
            required_far=required_far,
            far_capacity=jnp.asarray(self.far_capacity, dtype=jnp.int32),
            far_overflow=far_overflow,
            required_near=required_near,
            near_capacity=jnp.asarray(self.near_capacity, dtype=jnp.int32),
            near_overflow=near_overflow,
            maximum_accepted_ratio=max_ratio,
            finite=finite,
            complete=complete,
        )
        return MortonPlaneInteractionState(far=far, near=near, evidence=evidence)

    def build(
        self,
        source_schedule: MortonPlaneScheduleState,
        target_schedule: MortonPlaneScheduleState | None = None,
        /,
        *,
        source_multipole_powers: ArrayLike,
        target_min_acceleration: ArrayLike | None = None,
        target_multipole_powers: ArrayLike | None = None,
        source_min_acceleration: ArrayLike | None = None,
        same_support: bool | None = None,
    ) -> MortonPlaneInteractionState:
        """Build exact far/near coverage under the Dehnen (2014) error-bound MAC."""
        target = source_schedule if target_schedule is None else target_schedule
        same = target_schedule is None if same_support is None else bool(same_support)
        src_powers, tgt_min_accel, tgt_powers, src_min_accel = (
            self._validate_build_inputs(
                source_schedule,
                target,
                target_schedule,
                same,
                source_multipole_powers,
                target_min_acceleration,
                target_multipole_powers,
                source_min_acceleration,
            )
        )
        dtype = source_schedule.node_centers.dtype
        sources, targets, queue_valid, seed_required = self._seed_top_pairs(
            source_schedule, target
        )
        finite = jnp.all(
            ~source_schedule.node_active
            | (
                jnp.all(jnp.isfinite(source_schedule.node_centers), axis=-1)
                & jnp.all(jnp.isfinite(source_schedule.node_half_widths), axis=-1)
            )
        ) & jnp.all(
            ~target.node_active
            | (
                jnp.all(jnp.isfinite(target.node_centers), axis=-1)
                & jnp.all(jnp.isfinite(target.node_half_widths), axis=-1)
            )
        )

        def classify_and_pack(
            exp_sources: jax.Array,
            exp_targets: jax.Array,
            exp_valid: jax.Array,
            cur_max_queue: jax.Array,
            cur_overflow: jax.Array,
            buf_sources: jax.Array,
            buf_targets: jax.Array,
            cur_far_req: jax.Array,
            cur_max_ratio: jax.Array,
            cur_finite: jax.Array,
        ) -> tuple[jax.Array, ...]:
            accept, opened, ratios, step_finite = self._classify_pairs(
                source_schedule,
                target,
                exp_sources,
                exp_targets,
                exp_valid,
                same,
                src_powers,
                tgt_min_accel,
                tgt_powers,
                src_min_accel,
            )
            buf_sources, buf_targets, cur_far_req = _append_far(
                buf_sources,
                buf_targets,
                cur_far_req,
                exp_sources,
                exp_targets,
                accept,
            )
            nxt_src, nxt_tgt, nxt_valid, req = _pack_queue(
                exp_sources, exp_targets, opened, self.queue_capacity
            )
            return (
                nxt_src,
                nxt_tgt,
                nxt_valid,
                jnp.maximum(cur_max_queue, req),
                cur_overflow | (req > self.queue_capacity),
                buf_sources,
                buf_targets,
                cur_far_req,
                jnp.maximum(
                    cur_max_ratio,
                    jnp.max(jnp.where(accept, ratios, 0.0), initial=0.0),
                ),
                cur_finite & step_finite,
            )

        state = classify_and_pack(
            sources,
            targets,
            queue_valid,
            seed_required,
            seed_required > self.queue_capacity,
            jnp.zeros((self.far_capacity,), dtype=jnp.int32),
            jnp.zeros((self.far_capacity,), dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=dtype),
            finite,
        )
        state = self._run_splits(source_schedule, target, state, classify_and_pack)
        return self._finalize_interactions(source_schedule, target, state)


__all__ = [
    "DehnenErrorBoundMACPlan",
    "MortonPlaneInteractionEvidence",
    "MortonPlaneInteractionPlan",
    "MortonPlaneInteractionState",
    "dehnen_mac_admissible",
]
