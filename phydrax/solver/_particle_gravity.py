#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from itertools import product
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..backends.spatial import spatial_leaf_pair_fragment
from ..discretization.spatial import (
    MortonAddressPlan,
    MortonPointHierarchyPlan,
    MortonPointHierarchyState,
    MortonRadiusRelationPlan,
    MortonSourcePlan,
    SpatialDistanceBackend,
)
from ..discretization.spatial._plane_interactions import (
    dehnen_mac_admissible,
    DehnenErrorBoundMACPlan,
    MortonPlaneInteractionEvidence,
    MortonPlaneInteractionPlan,
    MortonPlaneInteractionState,
)
from ..discretization.spatial._plane_schedule import (
    MortonPlaneSchedulePlan,
    MortonPlaneScheduleState,
)
from ..linalg import SmallLinearSolvePlan, solve_small_linear
from ..operators.integral.multipole._cartesian_radial import (
    monomial,
    multi_binomial,
    multi_index_factorial,
    plummer_scaled_cartesian_derivatives,
    treepm_scaled_cartesian_derivatives,
)
from ..sparse import (
    EdgeRelation,
    KeyGroupAccumulation,
    PreparedStreamedRelation,
    RelationAccumulation,
    route_reduce,
    RowRelation,
    StreamedFragment,
    StreamedPayloadSpec,
    StreamedRelationEvidence,
    StreamedRelationPlan,
)
from ..sparse._streamed import _input_link, _poison
from ..typing import checked


_TargetInputs: TypeAlias = tuple[Array, Array, Array]
_TargetOutputs: TypeAlias = tuple[Array, Array, Array, Array, Array]
_TraversalState: TypeAlias = tuple[Array, Array, Array, Array, Array, Array, Array, Array]
_DirectLeafState: TypeAlias = tuple[Array, Array, Array]


class NewtonianPairKernel(StrictModule, NonTrainableState):
    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    cutoff: float | None = eqx.field(static=True)
    kernel_id: str = eqx.field(static=True)

    def __init__(
        self,
        gravitational_constant: float,
        /,
        *,
        softening: float,
        cutoff: float | None = None,
    ) -> None:
        gravity = float(gravitational_constant)
        epsilon = float(softening)
        cutoff_ = None if cutoff is None else float(cutoff)
        if (
            not np.isfinite(gravity)
            or gravity <= 0.0
            or not np.isfinite(epsilon)
            or epsilon <= 0.0
            or (cutoff_ is not None and (not np.isfinite(cutoff_) or cutoff_ <= 0.0))
        ):
            raise ValueError("Newtonian pair kernel is invalid.")
        self.gravitational_constant = gravity
        self.softening = epsilon
        self.cutoff = cutoff_
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "newtonian-pair-kernel",
                "gravitational_constant": gravity,
                "softening": epsilon,
                "cutoff": cutoff_,
            }
        )

    def acceleration(
        self,
        target_positions: ArrayLike,
        source_positions: ArrayLike,
        source_masses: ArrayLike,
        /,
        *,
        exclude_diagonal: bool = False,
    ) -> Array:
        targets = jnp.asarray(target_positions)
        sources = jnp.asarray(source_positions, dtype=targets.dtype)
        masses = jnp.asarray(source_masses, dtype=targets.dtype)
        if (
            targets.ndim != 2
            or sources.ndim != 2
            or targets.shape[1] != sources.shape[1]
            or masses.shape != (sources.shape[0],)
        ):
            raise ValueError("Pair-kernel source/target shapes are invalid.")
        displacement = sources[None, :, :] - targets[:, None, :]
        radius_squared = jnp.sum(displacement**2, axis=-1) + self.softening**2
        mask = jnp.ones(radius_squared.shape, dtype=jnp.bool_)
        if exclude_diagonal:
            if targets.shape[0] != sources.shape[0]:
                raise ValueError(
                    "Diagonal exclusion requires equal source/target counts."
                )
            mask = mask & ~jnp.eye(targets.shape[0], dtype=jnp.bool_)
        if self.cutoff is not None:
            mask = mask & (radius_squared <= self.cutoff**2 + self.softening**2)
        contribution = (
            self.gravitational_constant
            * masses[None, :, None]
            * displacement
            / radius_squared[..., None] ** 1.5
        )
        return jnp.sum(jnp.where(mask[..., None], contribution, 0.0), axis=1)


class TreePMShortRangeKernel(StrictModule, NonTrainableState):
    """Exact compact-support TreePM short-range Plummer force policy."""

    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    split_scale: float = eqx.field(static=True)
    cutoff: float = eqx.field(static=True)
    kernel_id: str = eqx.field(static=True)

    def __init__(
        self,
        gravitational_constant: float,
        softening: float,
        split_scale: float,
        cutoff: float,
        /,
    ) -> None:
        gravity = float(gravitational_constant)
        epsilon = float(softening)
        split = float(split_scale)
        cutoff_ = float(cutoff)
        if (
            not np.isfinite(gravity)
            or gravity <= 0.0
            or not np.isfinite(epsilon)
            or epsilon <= 0.0
            or not np.isfinite(split)
            or split <= 0.0
            or not np.isfinite(cutoff_)
            or cutoff_ <= max(split, epsilon)
        ):
            raise ValueError("TreePM short-range kernel is invalid.")
        self.gravitational_constant = gravity
        self.softening = epsilon
        self.split_scale = split
        self.cutoff = cutoff_
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "treepm-short-range-kernel",
                "gravitational_constant": gravity,
                "softening": epsilon,
                "split_scale": split,
                "cutoff": cutoff_,
            }
        )

    def factor(self, distance: ArrayLike, /) -> Array:
        """Return the radial inverse-cube factor before mass and displacement."""
        radius = jnp.asarray(distance)
        argument = radius / (2.0 * self.split_scale)
        return radius**-3 * (
            jax.scipy.special.erfc(argument)
            + radius / (self.split_scale * jnp.sqrt(jnp.pi)) * jnp.exp(-(argument**2))
        )


class ParticleGravityEvidence(StrictModule):
    net_force: Array
    maximum_acceleration: Array
    interaction_count: Array
    approximation_error: Array
    finite: Array
    successful: Array


class DirectParticleGravityPlan(StrictModule, NonTrainableState):
    kernel: NewtonianPairKernel

    def __init__(self, kernel: NewtonianPairKernel, /) -> None:
        self.kernel = kernel

    def evaluate(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        active_mask: ArrayLike | None = None,
        /,
    ) -> tuple[Array, ParticleGravityEvidence]:
        position = jnp.asarray(positions)
        mass = jnp.asarray(masses, dtype=position.dtype)
        active = (
            jnp.ones((position.shape[0],), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        acceleration = self.kernel.acceleration(
            position,
            position,
            jnp.where(active, mass, 0.0),
            exclude_diagonal=True,
        )
        acceleration = jnp.where(active[:, None], acceleration, 0.0)
        finite = jnp.all(jnp.isfinite(acceleration))
        evidence = ParticleGravityEvidence(
            jnp.sum(mass[:, None] * acceleration, axis=0),
            jnp.max(jnp.sqrt(jnp.sum(acceleration**2, axis=-1))),
            jnp.sum(active) * jnp.maximum(jnp.sum(active) - 1, 0),
            jnp.asarray(0.0, dtype=position.dtype),
            finite,
            finite,
        )
        return acceleration, evidence


class DistributedParticleLayout(StrictModule, NonTrainableState):
    device_count: int = eqx.field(static=True)
    capacity_per_device: int = eqx.field(static=True)
    key_boundaries: Array
    layout_id: str = eqx.field(static=True)

    def __init__(
        self,
        device_count: int,
        capacity_per_device: int,
        key_boundaries: ArrayLike,
        /,
    ) -> None:
        devices = int(device_count)
        capacity = int(capacity_per_device)
        boundaries = jnp.asarray(key_boundaries, dtype=jnp.uint32)
        if devices <= 0 or capacity <= 0 or boundaries.shape != (devices + 1,):
            raise ValueError("Distributed particle layout is invalid.")
        boundaries = eqx.error_if(
            boundaries,
            jnp.any(boundaries[1:] < boundaries[:-1]),
            "Distributed Morton boundaries must be increasing.",
        )
        self.device_count = devices
        self.capacity_per_device = capacity
        self.key_boundaries = boundaries
        self.layout_id = canonical_fingerprint(
            {
                "kind": "distributed-particle-layout",
                "device_count": devices,
                "capacity_per_device": capacity,
                "boundaries": np.asarray(boundaries).tolist(),
            }
        )

    def owners(self, morton_keys: ArrayLike, /) -> Array:
        keys = jnp.asarray(morton_keys, dtype=jnp.uint32)
        return jnp.clip(
            jnp.searchsorted(self.key_boundaries[1:], keys, side="right"),
            0,
            self.device_count - 1,
        )


class PreparedParticleOctree3D(StrictModule):
    """Particle payloads, sparse octree topology, and node multipoles."""

    positions: Array
    masses: Array
    active_mask: Array
    morton_keys: Array
    permutation: Array
    leaf_indices: Array
    leaf_mass: Array
    leaf_center_of_mass: Array
    leaf_quadrupole: Array
    leaf_centers: Array
    leaf_half_size: Array
    hierarchy: MortonPointHierarchyState
    box_size: tuple[float, float, float] = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    target_leaf_occupancy: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)


class ParticleOctreePlan3D(StrictModule, NonTrainableState):
    """Prepare a sparse occupied octree without a dense finest-level lattice."""

    address_plan: MortonAddressPlan
    box_size: tuple[float, float, float] = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    leaf_count: int = eqx.field(static=True)
    target_leaf_occupancy: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        box_size: tuple[float, float, float],
        depth: int,
        /,
        *,
        target_leaf_occupancy: int = 4,
    ) -> None:
        lengths = tuple(float(value) for value in box_size)
        depth_ = int(depth)
        target = int(target_leaf_occupancy)
        if len(lengths) != 3 or any(
            not np.isfinite(value) or value <= 0.0 for value in lengths
        ):
            raise ValueError("Particle octree requires a finite positive 3-D box.")
        if depth_ < 1 or depth_ > 10:
            raise ValueError("Particle octree depth must lie in [1,10].")
        if target < 1:
            raise ValueError("target_leaf_occupancy must be positive.")
        self.address_plan = MortonAddressPlan((0.0, 0.0, 0.0), lengths, depth_)
        self.box_size = lengths
        self.depth = depth_
        self.leaf_count = (1 << depth_) ** 3
        self.target_leaf_occupancy = target
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sparse-particle-octree-3d",
                "box_size": list(lengths),
                "depth": depth_,
                "target_leaf_occupancy": target,
            }
        )

    def prepare(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        active_mask: ArrayLike | None = None,
        /,
    ) -> PreparedParticleOctree3D:
        position = jnp.asarray(positions)
        mass = jnp.asarray(masses, dtype=position.dtype)
        active = (
            jnp.ones((position.shape[0],), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if (
            position.ndim != 2
            or position.shape[1] != 3
            or mass.shape != active.shape
            or mass.shape != (position.shape[0],)
        ):
            raise ValueError(
                "Particle octree positions, masses, and active mask disagree."
            )
        invalid_payload = (
            jnp.any(jnp.where(active[:, None], ~jnp.isfinite(position), False))
            | jnp.any(jnp.where(active, ~jnp.isfinite(mass), False))
            | jnp.any(jnp.where(active, mass <= 0.0, False))
        )
        safe_position = jnp.where(active[:, None], position, 0.0)
        hierarchy_plan = MortonPointHierarchyPlan(
            self.address_plan,
            position.shape[0],
            node_capacity=(self.depth + 1) * position.shape[0],
            target_leaf_occupancy=self.target_leaf_occupancy,
        )
        hierarchy = hierarchy_plan.build(
            safe_position,
            active_mask=active,
            stable_ids=jnp.arange(position.shape[0], dtype=jnp.int64),
        )
        position = eqx.error_if(
            safe_position,
            invalid_payload | ~hierarchy.evidence.successful,
            "Active octree particles must be finite, positive-mass, and inside the box.",
        )
        sorted_position = position[hierarchy.storage_to_logical]
        sorted_mass = mass[hierarchy.storage_to_logical]
        sorted_active = hierarchy.sorted_active
        node_capacity = hierarchy.node_active.size
        sorted_leaf_indices = hierarchy.sorted_point_leaf_slots
        safe_point_leaf = jnp.maximum(sorted_leaf_indices, 0)
        safe_mass = jnp.where(sorted_active, sorted_mass, 0.0)
        node_mass = (
            jnp.zeros((node_capacity,), dtype=mass.dtype)
            .at[safe_point_leaf]
            .add(safe_mass)
        )
        weighted_position = (
            jnp.zeros((node_capacity, 3), dtype=position.dtype)
            .at[safe_point_leaf]
            .add(safe_mass[:, None] * sorted_position)
        )
        safe_node_mass = jnp.where(node_mass > 0.0, node_mass, 1.0)
        node_center = weighted_position / safe_node_mass[:, None]
        centered = sorted_position - node_center[safe_point_leaf]
        outer = centered[:, :, None] * centered[:, None, :]
        radius_squared = jnp.sum(centered**2, axis=-1)
        particle_quadrupole = safe_mass[:, None, None] * (
            3.0 * outer - radius_squared[:, None, None] * jnp.eye(3, dtype=position.dtype)
        )
        node_quadrupole = (
            jnp.zeros((node_capacity, 3, 3), dtype=position.dtype)
            .at[safe_point_leaf]
            .add(particle_quadrupole)
        )
        identity = jnp.eye(3, dtype=position.dtype)
        for level in range(self.depth - 1, -1, -1):
            internal = (
                hierarchy.node_active
                & ~hierarchy.node_is_leaf
                & (hierarchy.node_levels == level)
            )
            children = hierarchy.node_children
            child_valid = children >= 0
            safe_children = jnp.maximum(children, 0)
            child_mass = jnp.where(child_valid, node_mass[safe_children], 0.0)
            parent_mass = jnp.sum(child_mass, axis=1)
            child_center = node_center[safe_children]
            parent_center = (
                jnp.sum(child_mass[..., None] * child_center, axis=1)
                / jnp.where(parent_mass > 0.0, parent_mass, 1.0)[:, None]
            )
            displacement = child_center - parent_center[:, None, :]
            displacement_outer = displacement[..., :, None] * displacement[..., None, :]
            displacement_squared = jnp.sum(displacement**2, axis=-1)
            translation = child_mass[..., None, None] * (
                3.0 * displacement_outer
                - displacement_squared[..., None, None] * identity
            )
            child_quadrupole = jnp.where(
                child_valid[..., None, None],
                node_quadrupole[safe_children],
                0.0,
            )
            parent_quadrupole = jnp.sum(child_quadrupole + translation, axis=1)
            node_mass = jnp.where(internal, parent_mass, node_mass)
            node_center = jnp.where(internal[:, None], parent_center, node_center)
            node_quadrupole = jnp.where(
                internal[:, None, None], parent_quadrupole, node_quadrupole
            )
        leaf_indices = hierarchy.logical_point_leaf_slots
        morton_keys = hierarchy.sorted_codes[hierarchy.logical_to_storage]
        return PreparedParticleOctree3D(
            positions=position,
            masses=mass,
            active_mask=active,
            morton_keys=morton_keys,
            permutation=hierarchy.storage_to_logical,
            leaf_indices=leaf_indices,
            leaf_mass=node_mass,
            leaf_center_of_mass=node_center,
            leaf_quadrupole=node_quadrupole,
            leaf_centers=hierarchy.node_centers.astype(position.dtype),
            leaf_half_size=hierarchy.node_half_widths.astype(position.dtype),
            hierarchy=hierarchy,
            box_size=self.box_size,
            depth=self.depth,
            target_leaf_occupancy=self.target_leaf_occupancy,
            prepared_id=canonical_fingerprint(
                {
                    "kind": "prepared-sparse-particle-octree",
                    "plan": self.plan_id,
                    "capacity": position.shape[0],
                }
            ),
        )


class TreeGravityEvidence(StrictModule):
    net_force: Array
    maximum_acceleration: Array
    accepted_leaf_interactions: Array
    direct_particle_interactions: Array
    maximum_opening_indicator: Array
    traversal_complete: Array
    active_nodes: Array
    finite: Array
    successful: Array


class CartesianFMMResourceEvidence(StrictModule):
    expansion_order: Array
    opening_angle: Array
    required_nodes: Array
    node_capacity: Array
    required_queue: Array
    queue_capacity: Array
    required_far: Array
    far_capacity: Array
    required_near: Array
    near_capacity: Array
    minimum_scale_exponent: Array
    maximum_scale_exponent: Array
    p2m_count: Array
    m2m_count: Array
    m2l_count: Array
    l2l_count: Array
    l2p_count: Array
    p2p_count: Array
    successful: Array
    accumulation: RelationAccumulation = eqx.field(static=True)


class TreeGravityResult(StrictModule):
    acceleration: Array
    evidence: TreeGravityEvidence
    successful: Array
    fmm_evidence: CartesianFMMResourceEvidence | None = None


class BarnesHutGravityPlan(StrictModule, NonTrainableState):
    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    opening_angle: float = eqx.field(static=True)
    use_quadrupole: bool = eqx.field(static=True)
    direct_chunk_size: int = eqx.field(static=True)
    target_batch_size: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        gravitational_constant: float,
        /,
        *,
        softening: float,
        opening_angle: float = 0.5,
        use_quadrupole: bool = True,
        direct_chunk_size: int = 32,
        target_batch_size: int = 32,
    ) -> None:
        gravity = float(gravitational_constant)
        epsilon = float(softening)
        theta = float(opening_angle)
        chunk = int(direct_chunk_size)
        target_batch = int(target_batch_size)
        if (
            not np.isfinite(gravity)
            or gravity <= 0.0
            or not np.isfinite(epsilon)
            or epsilon <= 0.0
            or not np.isfinite(theta)
            or theta < 0.0
            or theta >= 1.0
            or chunk <= 0
            or target_batch <= 0
        ):
            raise ValueError("Barnes-Hut policy is invalid.")
        self.gravitational_constant = gravity
        self.softening = epsilon
        self.opening_angle = theta
        self.use_quadrupole = bool(use_quadrupole)
        self.direct_chunk_size = chunk
        self.target_batch_size = target_batch
        self.plan_id = canonical_fingerprint(
            {
                "kind": "barnes-hut-gravity",
                "gravitational_constant": gravity,
                "softening": epsilon,
                "opening_angle": theta,
                "use_quadrupole": bool(use_quadrupole),
                "direct_chunk_size": chunk,
                "target_batch_size": target_batch,
            }
        )

    def _evaluate_branchless(
        self,
        tree: PreparedParticleOctree3D,
        /,
        *,
        short_range_scale: float | None,
        cutoff: float | None,
    ) -> TreeGravityResult:
        position = tree.positions
        hierarchy = tree.hierarchy
        point_capacity = position.shape[0]
        node_capacity = hierarchy.node_active.size
        sorted_logical = hierarchy.storage_to_logical
        sorted_position = position[sorted_logical]
        sorted_mass = tree.masses[sorted_logical]
        sorted_active = hierarchy.sorted_active
        sorted_leaf = tree.leaf_indices[sorted_logical]
        scale = (
            None
            if short_range_scale is None
            else jnp.asarray(short_range_scale, dtype=position.dtype)
        )
        cutoff_value = (
            None if cutoff is None else jnp.asarray(cutoff, dtype=position.dtype)
        )

        def radial_kernel(distance_squared: Array, distance: Array) -> Array:
            kernel = distance_squared ** (-1.5)
            if scale is not None:
                argument = distance / (2.0 * scale)
                kernel = kernel * (
                    jax.scipy.special.erfc(argument)
                    + distance / (scale * jnp.sqrt(jnp.pi)) * jnp.exp(-(argument**2))
                )
            return kernel

        def evaluate_target(inputs: _TargetInputs) -> _TargetOutputs:
            target_position, target_storage, target_active = inputs
            node_displacement = tree.leaf_center_of_mass - target_position
            node_distance_squared = (
                jnp.sum(node_displacement**2, axis=-1) + self.softening**2
            )
            node_distance = jnp.sqrt(node_distance_squared)
            node_radius = jnp.sqrt(jnp.sum(hierarchy.node_half_widths**2, axis=-1))
            node_size = 2.0 * jnp.max(hierarchy.node_half_widths, axis=-1)
            opening_indicator = node_size / node_distance
            contains_target = (target_storage >= hierarchy.node_item_starts) & (
                target_storage < hierarchy.node_item_starts + hierarchy.node_item_counts
            )
            node_valid = hierarchy.node_active & (tree.leaf_mass > 0.0)
            outside_cutoff = jnp.zeros((node_capacity,), dtype=jnp.bool_)
            fully_inside_cutoff = jnp.ones((node_capacity,), dtype=jnp.bool_)
            if cutoff_value is not None:
                outside_cutoff = node_distance - node_radius > cutoff_value
                fully_inside_cutoff = node_distance + node_radius <= cutoff_value
            accept = (
                node_valid
                & ~hierarchy.node_is_leaf
                & ~contains_target
                & (opening_indicator < self.opening_angle)
                & fully_inside_cutoff
            )
            terminal = accept | (node_valid & outside_cutoff)

            def propagate_blocked(node: Array, blocked: Array) -> Array:
                parent = hierarchy.node_parents[node]
                safe_parent = jnp.maximum(parent, 0)
                value = (parent >= 0) & (blocked[safe_parent] | terminal[safe_parent])
                return blocked.at[node].set(value)

            blocked = jax.lax.fori_loop(
                0,
                node_capacity,
                propagate_blocked,
                jnp.zeros((node_capacity,), dtype=jnp.bool_),
            )
            selected_far = target_active & accept & ~blocked
            selected_leaf = (
                target_active
                & node_valid
                & hierarchy.node_is_leaf
                & ~outside_cutoff
                & ~blocked
            )
            far_kernel = radial_kernel(node_distance_squared, node_distance)
            far_contribution = (
                self.gravitational_constant
                * tree.leaf_mass[:, None]
                * node_displacement
                * far_kernel[:, None]
            )
            if self.use_quadrupole:
                q_r = contract(
                    "nij,nj->ni",
                    tree.leaf_quadrupole,
                    node_displacement,
                )
                r_q_r = jnp.sum(node_displacement * q_r, axis=-1)
                far_contribution = far_contribution + self.gravitational_constant * (
                    2.5 * r_q_r[:, None] * node_displacement / node_distance[:, None] ** 7
                    - q_r / node_distance[:, None] ** 5
                )
            far_acceleration = jnp.sum(
                jnp.where(selected_far[:, None], far_contribution, 0.0),
                axis=0,
            )
            safe_sorted_leaf = jnp.maximum(sorted_leaf, 0)
            direct_mask = (
                target_active
                & sorted_active
                & selected_leaf[safe_sorted_leaf]
                & (jnp.arange(point_capacity, dtype=jnp.int32) != target_storage)
            )
            source_displacement = sorted_position - target_position
            source_distance_squared = (
                jnp.sum(source_displacement**2, axis=-1) + self.softening**2
            )
            source_distance = jnp.sqrt(source_distance_squared)
            if cutoff_value is not None:
                direct_mask = direct_mask & (source_distance <= cutoff_value)
            direct_contribution = (
                self.gravitational_constant
                * sorted_mass[:, None]
                * source_displacement
                * radial_kernel(source_distance_squared, source_distance)[:, None]
            )
            direct_acceleration = jnp.sum(
                jnp.where(direct_mask[:, None], direct_contribution, 0.0),
                axis=0,
            )
            return (
                far_acceleration + direct_acceleration,
                jnp.sum(selected_far, dtype=jnp.int32),
                jnp.sum(direct_mask, dtype=jnp.int32),
                jnp.max(
                    jnp.where(selected_far, opening_indicator, 0.0),
                    initial=0.0,
                ),
                hierarchy.evidence.successful,
            )

        (
            sorted_acceleration,
            accepted,
            direct,
            indicator,
            complete,
        ) = jax.lax.map(
            evaluate_target,
            (
                sorted_position,
                jnp.arange(point_capacity, dtype=jnp.int32),
                sorted_active,
            ),
            batch_size=min(self.target_batch_size, point_capacity),
        )
        acceleration = (
            jnp.zeros_like(position).at[sorted_logical].set(sorted_acceleration)
        )
        acceleration = jnp.where(tree.active_mask[:, None], acceleration, 0.0)
        finite = jnp.all(jnp.isfinite(acceleration))
        traversal_complete = jnp.all(complete)
        successful = hierarchy.evidence.successful & traversal_complete & finite
        evidence = TreeGravityEvidence(
            net_force=jnp.sum(
                jnp.where(tree.active_mask, tree.masses, 0.0)[:, None] * acceleration,
                axis=0,
            ),
            maximum_acceleration=jnp.max(
                jnp.sqrt(jnp.sum(acceleration**2, axis=-1)),
                initial=0.0,
            ),
            accepted_leaf_interactions=jnp.sum(accepted, dtype=jnp.int32),
            direct_particle_interactions=jnp.sum(direct, dtype=jnp.int32),
            maximum_opening_indicator=jnp.max(indicator, initial=0.0),
            traversal_complete=traversal_complete,
            active_nodes=hierarchy.evidence.active_nodes,
            finite=finite,
            successful=successful,
        )
        return TreeGravityResult(acceleration, evidence, successful)

    def _evaluate_impl(
        self,
        tree: PreparedParticleOctree3D,
        /,
        *,
        short_range_scale: float | None,
        cutoff: float | None,
        fixed_iterations: bool,
    ) -> TreeGravityResult:
        if tree.positions.shape[0] <= 4096:
            return self._evaluate_branchless(
                tree,
                short_range_scale=short_range_scale,
                cutoff=cutoff,
            )
        position = tree.positions
        hierarchy = tree.hierarchy
        point_capacity = position.shape[0]
        node_capacity = hierarchy.node_active.size
        stack_capacity = 1 + 7 * tree.depth
        sorted_logical = hierarchy.storage_to_logical
        sorted_position = position[sorted_logical]
        sorted_mass = tree.masses[sorted_logical]
        sorted_active = hierarchy.sorted_active
        chunk_offsets = jnp.arange(self.direct_chunk_size, dtype=jnp.int32)
        scale = (
            None
            if short_range_scale is None
            else jnp.asarray(short_range_scale, dtype=position.dtype)
        )
        cutoff_value = (
            None if cutoff is None else jnp.asarray(cutoff, dtype=position.dtype)
        )

        def radial_kernel(distance_squared: Array, distance: Array) -> Array:
            kernel = distance_squared ** (-1.5)
            if scale is not None:
                argument = distance / (2.0 * scale)
                kernel = kernel * (
                    jax.scipy.special.erfc(argument)
                    + distance / (scale * jnp.sqrt(jnp.pi)) * jnp.exp(-(argument**2))
                )
            return kernel

        def evaluate_target(inputs: _TargetInputs) -> _TargetOutputs:
            target_position, target_storage, target_active = inputs
            stack = jnp.zeros((stack_capacity,), dtype=jnp.int32)
            has_root = target_active & (hierarchy.root_slot >= 0)
            stack = stack.at[0].set(jnp.maximum(hierarchy.root_slot, 0))
            initial = (
                stack,
                has_root.astype(jnp.int32),
                jnp.zeros((3,), dtype=position.dtype),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0.0, dtype=position.dtype),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(False),
            )

            def traversal_body(state: _TraversalState) -> _TraversalState:
                (
                    current_stack,
                    top,
                    acceleration,
                    accepted_count,
                    direct_count,
                    maximum_indicator,
                    visits,
                    overflow,
                ) = state
                next_top = top - 1
                node = current_stack[next_top]
                node_mass = tree.leaf_mass[node]
                displacement = tree.leaf_center_of_mass[node] - target_position
                distance_squared = jnp.sum(displacement**2) + self.softening**2
                distance = jnp.sqrt(distance_squared)
                node_radius = jnp.sqrt(jnp.sum(hierarchy.node_half_widths[node] ** 2))
                node_size = 2.0 * jnp.max(hierarchy.node_half_widths[node])
                opening_indicator = node_size / distance
                contains_target = (target_storage >= hierarchy.node_item_starts[node]) & (
                    target_storage
                    < hierarchy.node_item_starts[node] + hierarchy.node_item_counts[node]
                )
                node_valid = hierarchy.node_active[node] & (node_mass > 0.0)
                outside_cutoff = jnp.asarray(False)
                fully_inside_cutoff = jnp.asarray(True)
                if cutoff_value is not None:
                    outside_cutoff = distance - node_radius > cutoff_value
                    fully_inside_cutoff = distance + node_radius <= cutoff_value
                accept = (
                    node_valid
                    & ~hierarchy.node_is_leaf[node]
                    & ~contains_target
                    & (opening_indicator < self.opening_angle)
                    & fully_inside_cutoff
                )
                far_kernel = radial_kernel(distance_squared, distance)
                far_contribution = (
                    self.gravitational_constant * node_mass * displacement * far_kernel
                )
                if self.use_quadrupole:
                    q_r = tree.leaf_quadrupole[node] @ displacement
                    r_q_r = jnp.sum(displacement * q_r)
                    far_contribution = far_contribution + self.gravitational_constant * (
                        2.5 * r_q_r * displacement / distance**7 - q_r / distance**5
                    )
                acceleration = acceleration + jnp.where(accept, far_contribution, 0.0)
                accepted_count = accepted_count + accept.astype(jnp.int32)
                maximum_indicator = jnp.maximum(
                    maximum_indicator,
                    jnp.where(accept, opening_indicator, 0.0),
                )

                evaluate_leaf = (
                    node_valid & hierarchy.node_is_leaf[node] & ~outside_cutoff
                )

                def direct_leaf(direct_state: _DirectLeafState) -> _DirectLeafState:
                    offset, direct_acceleration, interactions = direct_state
                    source_storage = (
                        hierarchy.node_item_starts[node] + offset + chunk_offsets
                    )
                    source_in_leaf = (
                        source_storage
                        < hierarchy.node_item_starts[node]
                        + hierarchy.node_item_counts[node]
                    ) & (source_storage < point_capacity)
                    safe_storage = jnp.minimum(source_storage, point_capacity - 1)
                    source_displacement = sorted_position[safe_storage] - target_position
                    source_distance_squared = (
                        jnp.sum(source_displacement**2, axis=-1) + self.softening**2
                    )
                    source_distance = jnp.sqrt(source_distance_squared)
                    source_valid = (
                        source_in_leaf
                        & sorted_active[safe_storage]
                        & (source_storage != target_storage)
                    )
                    if cutoff_value is not None:
                        source_valid = source_valid & (source_distance <= cutoff_value)
                    contribution = (
                        self.gravitational_constant
                        * sorted_mass[safe_storage, None]
                        * source_displacement
                        * radial_kernel(source_distance_squared, source_distance)[:, None]
                    )
                    direct_acceleration = direct_acceleration + jnp.sum(
                        jnp.where(source_valid[:, None], contribution, 0.0),
                        axis=0,
                    )
                    return (
                        offset + self.direct_chunk_size,
                        direct_acceleration,
                        interactions + jnp.sum(source_valid, dtype=jnp.int32),
                    )

                direct_initial = (
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.zeros((3,), dtype=position.dtype),
                    jnp.asarray(0, dtype=jnp.int32),
                )

                def evaluate_direct_leaf(_operand: None) -> tuple[Array, Array]:
                    if not fixed_iterations:
                        _, leaf_acceleration, leaf_interactions = jax.lax.while_loop(
                            lambda direct_state: (
                                direct_state[0] < hierarchy.node_item_counts[node]
                            ),
                            direct_leaf,
                            direct_initial,
                        )
                        return leaf_acceleration, leaf_interactions

                    def run_chunks(chunk_count: int) -> tuple[Array, Array]:
                        _, leaf_acceleration, leaf_interactions = jax.lax.fori_loop(
                            0,
                            chunk_count,
                            lambda _, direct_state: direct_leaf(direct_state),
                            direct_initial,
                        )
                        return leaf_acceleration, leaf_interactions

                    return jax.lax.cond(
                        hierarchy.node_item_counts[node] > tree.target_leaf_occupancy,
                        lambda: run_chunks(
                            (point_capacity + self.direct_chunk_size - 1)
                            // self.direct_chunk_size
                        ),
                        lambda: run_chunks(
                            (tree.target_leaf_occupancy + self.direct_chunk_size - 1)
                            // self.direct_chunk_size
                        ),
                    )

                leaf_acceleration, leaf_interactions = jax.lax.cond(
                    evaluate_leaf,
                    evaluate_direct_leaf,
                    lambda _: (
                        jnp.zeros((3,), dtype=position.dtype),
                        jnp.asarray(0, dtype=jnp.int32),
                    ),
                    operand=None,
                )
                acceleration = acceleration + leaf_acceleration
                direct_count = direct_count + leaf_interactions

                descend = (
                    node_valid & ~hierarchy.node_is_leaf[node] & ~accept & ~outside_cutoff
                )
                children = hierarchy.node_children[node]
                for child_index in range(children.shape[0]):
                    child = children[child_index]
                    push = descend & (child >= 0)
                    has_capacity = next_top < stack_capacity
                    write = push & has_capacity
                    safe_top = jnp.minimum(next_top, stack_capacity - 1)
                    current_stack = current_stack.at[safe_top].set(
                        jnp.where(write, child, current_stack[safe_top])
                    )
                    next_top = next_top + write.astype(jnp.int32)
                    overflow = overflow | (push & ~has_capacity)
                return (
                    current_stack,
                    next_top,
                    acceleration,
                    accepted_count,
                    direct_count,
                    maximum_indicator,
                    visits + 1,
                    overflow,
                )

            if fixed_iterations:

                def traversal_iteration(
                    _: Array, state: _TraversalState
                ) -> _TraversalState:
                    active_step = (state[1] > 0) & ~state[7]
                    return jax.lax.cond(
                        active_step,
                        traversal_body,
                        lambda current: current,
                        state,
                    )

                final = jax.lax.fori_loop(
                    0,
                    node_capacity,
                    traversal_iteration,
                    initial,
                )
            else:
                final = jax.lax.while_loop(
                    lambda state: (state[1] > 0) & (state[6] < node_capacity) & ~state[7],
                    traversal_body,
                    initial,
                )
            _, remaining, acceleration, accepted, direct, indicator, visits, overflow = (
                final
            )
            complete = (remaining == 0) & ~overflow & (visits <= node_capacity)
            return acceleration, accepted, direct, indicator, complete

        (
            sorted_acceleration,
            accepted,
            direct,
            indicator,
            complete,
        ) = jax.lax.map(
            evaluate_target,
            (
                sorted_position,
                jnp.arange(point_capacity, dtype=jnp.int32),
                sorted_active,
            ),
            batch_size=min(self.target_batch_size, point_capacity),
        )
        acceleration = (
            jnp.zeros_like(position).at[sorted_logical].set(sorted_acceleration)
        )
        acceleration = jnp.where(tree.active_mask[:, None], acceleration, 0.0)
        finite = jnp.all(jnp.isfinite(acceleration))
        traversal_complete = jnp.all(complete)
        successful = hierarchy.evidence.successful & traversal_complete & finite
        evidence = TreeGravityEvidence(
            net_force=jnp.sum(
                jnp.where(tree.active_mask, tree.masses, 0.0)[:, None] * acceleration,
                axis=0,
            ),
            maximum_acceleration=jnp.max(
                jnp.sqrt(jnp.sum(acceleration**2, axis=-1)),
                initial=0.0,
            ),
            accepted_leaf_interactions=jnp.sum(accepted, dtype=jnp.int32),
            direct_particle_interactions=jnp.sum(direct, dtype=jnp.int32),
            maximum_opening_indicator=jnp.max(indicator, initial=0.0),
            traversal_complete=traversal_complete,
            active_nodes=hierarchy.evidence.active_nodes,
            finite=finite,
            successful=successful,
        )
        return TreeGravityResult(acceleration, evidence, successful)

    def evaluate(
        self,
        tree: PreparedParticleOctree3D,
        /,
        *,
        short_range_scale: float | None = None,
        cutoff: float | None = None,
    ) -> TreeGravityResult:
        plan = self

        @jax.custom_vjp
        def run(current_tree: PreparedParticleOctree3D) -> TreeGravityResult:
            return plan._evaluate_impl(
                current_tree,
                short_range_scale=short_range_scale,
                cutoff=cutoff,
                fixed_iterations=False,
            )

        def forward(
            current_tree: PreparedParticleOctree3D,
        ) -> tuple[TreeGravityResult, PreparedParticleOctree3D]:
            result = plan._evaluate_impl(
                current_tree,
                short_range_scale=short_range_scale,
                cutoff=cutoff,
                fixed_iterations=False,
            )
            return result, current_tree

        def backward(
            current_tree: PreparedParticleOctree3D, cotangent: TreeGravityResult
        ) -> tuple[PreparedParticleOctree3D]:
            _, pullback = jax.vjp(
                lambda value: plan._evaluate_impl(
                    value,
                    short_range_scale=short_range_scale,
                    cutoff=cutoff,
                    fixed_iterations=True,
                ),
                current_tree,
            )
            return (pullback(cotangent)[0],)

        run.defvjp(forward, backward)
        return run(tree)


class CartesianExpansionSpace(StrictModule, NonTrainableState):
    """Graded three-dimensional Cartesian multi-index coefficient layout."""

    order: int = eqx.field(static=True)
    exponents: tuple[tuple[int, int, int], ...] = eqx.field(static=True)
    degrees: tuple[int, ...] = eqx.field(static=True)
    factorials: tuple[int, ...] = eqx.field(static=True)
    coefficient_count: int = eqx.field(static=True)

    def __init__(self, order: int, /) -> None:
        order_ = int(order)
        if order_ < 1 or order_ > 7:
            raise ValueError("Cartesian FMM order must lie in [1,7].")
        exponents = tuple(
            (i, j, k)
            for total in range(order_ + 1)
            for i in range(total + 1)
            for j in range(total - i + 1)
            for k in (total - i - j,)
        )
        self.order = order_
        self.exponents = exponents
        self.degrees = tuple(sum(exponent) for exponent in exponents)
        self.factorials = tuple(multi_index_factorial(exponent) for exponent in exponents)
        self.coefficient_count = len(exponents)


class CartesianFMMOperators(StrictModule, NonTrainableState):
    """Scale-normalized Cartesian P2M/M2M/M2L/L2L/L2P/P2P operators."""

    expansion: CartesianExpansionSpace
    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    short_range_scale: float | None = eqx.field(static=True)
    short_range_cutoff: float | None = eqx.field(static=True)

    def __init__(
        self,
        expansion: CartesianExpansionSpace,
        gravitational_constant: float,
        softening: float,
        /,
        *,
        short_range_scale: float | None = None,
        short_range_cutoff: float | None = None,
    ) -> None:
        gravity = float(gravitational_constant)
        epsilon = float(softening)
        split = None if short_range_scale is None else float(short_range_scale)
        cutoff = None if short_range_cutoff is None else float(short_range_cutoff)
        if (
            not np.isfinite(gravity)
            or gravity <= 0.0
            or not np.isfinite(epsilon)
            or epsilon <= 0.0
            or (split is None) != (cutoff is None)
            or (
                split is not None
                and cutoff is not None
                and (
                    not np.isfinite(split)
                    or split <= 0.0
                    or not np.isfinite(cutoff)
                    or cutoff <= max(split, epsilon)
                )
            )
        ):
            raise ValueError("Cartesian FMM operator constants are invalid.")
        self.expansion = expansion
        self.gravitational_constant = gravity
        self.softening = epsilon
        self.short_range_scale = split
        self.short_range_cutoff = cutoff

    def p2m(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        center: ArrayLike,
        /,
        *,
        scale: ArrayLike = 1.0,
    ) -> Array:
        position = jnp.asarray(positions)
        mass = jnp.asarray(masses, dtype=position.dtype)
        center_ = jnp.broadcast_to(
            jnp.asarray(center, dtype=position.dtype), position.shape
        )
        scale_ = jnp.asarray(scale, dtype=position.dtype)
        relative = (position - center_) / scale_
        coefficients = [
            jnp.sum(
                mass
                * jax.vmap(lambda value, exponent=exponent: monomial(value, exponent))(
                    relative
                )
            )
            for exponent in self.expansion.exponents
        ]
        return jnp.stack(coefficients)

    def m2m(
        self,
        coefficients: ArrayLike,
        shift: ArrayLike,
        /,
        *,
        source_scale: ArrayLike = 1.0,
        target_scale: ArrayLike = 1.0,
    ) -> Array:
        values = jnp.asarray(coefficients)
        shift_ = jnp.asarray(shift, dtype=values.dtype)
        source_scale_ = jnp.asarray(source_scale, dtype=values.dtype)
        target_scale_ = jnp.asarray(target_scale, dtype=values.dtype)
        normalized_shift = shift_ / target_scale_
        scale_ratio = source_scale_ / target_scale_
        output = []
        for alpha in self.expansion.exponents:
            total = jnp.asarray(0.0, dtype=values.dtype)
            for index, beta in enumerate(self.expansion.exponents):
                if all(beta[axis] <= alpha[axis] for axis in range(3)):
                    difference = (
                        alpha[0] - beta[0],
                        alpha[1] - beta[1],
                        alpha[2] - beta[2],
                    )
                    total = (
                        total
                        + multi_binomial(alpha, beta)
                        * monomial(normalized_shift, difference)
                        * scale_ratio ** sum(beta)
                        * values[index]
                    )
            output.append(total)
        return jnp.stack(output)

    def m2l(
        self,
        multipole: ArrayLike,
        source_center: ArrayLike,
        target_center: ArrayLike,
        /,
        *,
        source_scale: ArrayLike = 1.0,
        target_scale: ArrayLike = 1.0,
    ) -> Array:
        values = jnp.asarray(multipole)
        source = jnp.asarray(source_center, dtype=values.dtype)
        target = jnp.asarray(target_center, dtype=values.dtype)
        source_scale_ = jnp.asarray(source_scale, dtype=values.dtype)
        target_scale_ = jnp.asarray(target_scale, dtype=values.dtype)
        displacement = target - source
        distance = jnp.sqrt(jnp.sum(displacement * displacement))
        common_extent = jnp.maximum(
            jnp.maximum(source_scale_, target_scale_),
            jnp.maximum(distance, jnp.asarray(self.softening, dtype=values.dtype)),
        )
        common_scale = jnp.exp2(jnp.ceil(jnp.log2(common_extent)))
        if self.short_range_scale is None:
            derivatives = plummer_scaled_cartesian_derivatives(
                self.expansion.exponents,
                displacement,
                self.softening,
                self.gravitational_constant,
                common_scale,
            )
        else:
            derivatives = treepm_scaled_cartesian_derivatives(
                self.expansion.exponents,
                displacement,
                self.softening,
                self.gravitational_constant,
                common_scale,
                self.short_range_scale,
            )
        source_ratio = source_scale_ / common_scale
        target_ratio = target_scale_ / common_scale
        output = []
        for beta_index, beta in enumerate(self.expansion.exponents):
            beta_degree = self.expansion.degrees[beta_index]
            total = jnp.asarray(0.0, dtype=values.dtype)
            for alpha_index, alpha in enumerate(self.expansion.exponents):
                alpha_degree = self.expansion.degrees[alpha_index]
                if alpha_degree + beta_degree <= self.expansion.order:
                    derivative_exponent = tuple(
                        alpha[axis] + beta[axis] for axis in range(3)
                    )
                    derivative_index = self.expansion.exponents.index(derivative_exponent)
                    total = total + (-1) ** alpha_degree * values[
                        alpha_index
                    ] * derivatives[
                        derivative_index
                    ] * source_ratio**alpha_degree * target_ratio**beta_degree / (
                        common_scale
                        * self.expansion.factorials[alpha_index]
                        * self.expansion.factorials[beta_index]
                    )
            output.append(total)
        return jnp.stack(output)

    def l2l(
        self,
        local: ArrayLike,
        shift: ArrayLike,
        /,
        *,
        source_scale: ArrayLike = 1.0,
        target_scale: ArrayLike = 1.0,
    ) -> Array:
        values = jnp.asarray(local)
        shift_ = jnp.asarray(shift, dtype=values.dtype)
        source_scale_ = jnp.asarray(source_scale, dtype=values.dtype)
        target_scale_ = jnp.asarray(target_scale, dtype=values.dtype)
        normalized_shift = shift_ / source_scale_
        scale_ratio = target_scale_ / source_scale_
        output = []
        for beta in self.expansion.exponents:
            total = jnp.asarray(0.0, dtype=values.dtype)
            for alpha_index, alpha in enumerate(self.expansion.exponents):
                if all(beta[axis] <= alpha[axis] for axis in range(3)):
                    difference = (
                        alpha[0] - beta[0],
                        alpha[1] - beta[1],
                        alpha[2] - beta[2],
                    )
                    total = (
                        total
                        + multi_binomial(alpha, beta)
                        * monomial(normalized_shift, difference)
                        * scale_ratio ** sum(beta)
                        * values[alpha_index]
                    )
            output.append(total)
        return jnp.stack(output)

    def l2p(
        self,
        local: ArrayLike,
        displacement: ArrayLike,
        /,
        *,
        scale: ArrayLike = 1.0,
    ) -> tuple[Array, Array]:
        values = jnp.asarray(local)
        offset = jnp.asarray(displacement, dtype=values.dtype)
        scale_ = jnp.asarray(scale, dtype=values.dtype)
        normalized = offset / scale_
        potential = jnp.asarray(0.0, dtype=values.dtype)
        gradient = jnp.zeros((3,), dtype=values.dtype)
        for index, exponent in enumerate(self.expansion.exponents):
            potential = potential + values[index] * monomial(normalized, exponent)
            for axis in range(3):
                if exponent[axis] > 0:
                    reduced = list(exponent)
                    reduced[axis] -= 1
                    gradient = gradient.at[axis].add(
                        values[index]
                        * exponent[axis]
                        * monomial(normalized, (reduced[0], reduced[1], reduced[2]))
                        / scale_
                    )
        return potential, -gradient

    def p2p(
        self,
        target: ArrayLike,
        source_positions: ArrayLike,
        source_masses: ArrayLike,
        /,
    ) -> Array:
        target_ = jnp.asarray(target)
        source = jnp.asarray(source_positions, dtype=target_.dtype)
        mass = jnp.asarray(source_masses, dtype=target_.dtype)
        displacement = source - target_
        radius_squared = jnp.sum(displacement**2, axis=-1) + self.softening**2
        radius = jnp.sqrt(radius_squared)
        factor = radius_squared ** (-1.5)
        split = self.short_range_scale
        cutoff = self.short_range_cutoff
        if split is not None and cutoff is not None:
            argument = radius / (2.0 * split)
            factor = factor * (
                jax.scipy.special.erfc(argument)
                + radius / (split * jnp.sqrt(jnp.pi)) * jnp.exp(-(argument**2))
            )
            factor = jnp.where(
                radius <= cutoff,
                factor,
                0.0,
            )
        return jnp.sum(
            self.gravitational_constant * mass[:, None] * displacement * factor[:, None],
            axis=0,
        )


class PreparedUniformFMMStructure(StrictModule):
    """Position-dependent Cartesian FMM topology reused across source strengths.

    Owns the compact Morton plane schedule and receiver-major bounded sparse
    streams of accepted far node pairs and near leaf pairs. Particle-pair
    working storage is fragment-local, never proportional to near capacity.
    Strengths enter only at evaluation. ``positions`` are box coordinates
    with origin ``(0, 0, 0)`` and inactive rows zeroed.
    """

    positions: Array
    active_mask: Array
    schedule: MortonPlaneScheduleState
    interactions: MortonPlaneInteractionState
    far_execution: PreparedStreamedRelation
    near_execution: PreparedStreamedRelation
    interaction_plan: MortonPlaneInteractionPlan
    schedule_plan: MortonPlaneSchedulePlan
    box_size: tuple[float, float, float] = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    structure_id: str = eqx.field(static=True)


@final
class UniformFMMStructureTransition(StrictModule):
    """Atomic geometry update; a refused candidate never replaces acceptance."""

    candidate: PreparedUniformFMMStructure
    accepted: PreparedUniformFMMStructure
    successful: Array
    reused_topology: Array
    rebuilt: Array


class LaplaceMonopoleFieldResult(StrictModule):
    """Signed softened Laplace monopole potential and its true gradient.

    ``potential[i] = G * sum_{j != i, active} q[j] / sqrt(|x[i] - x[j]|**2 + eps**2)``
    and ``gradient[i]`` is its derivative with respect to ``x[i]``. Inactive
    rows are zero. ``successful`` is false when any schedule, traversal, or
    reduction capacity is exhausted, an active point lies outside the box, or
    the field is non-finite.
    """

    potential: Array
    gradient: Array
    evidence: CartesianFMMResourceEvidence
    successful: Array


class _UniformFMMField(StrictModule):
    """Logical-order field of one strength vector over a prepared structure."""

    gradient: Array
    potential: Array | None
    m2m_count: Array
    l2l_count: Array
    direct_count: Array
    finite: Array
    successful: Array


def _fmm_epilogue(
    parameters: tuple[()],
    receiver: tuple[Array, ...],
    aggregate: Array,
    /,
) -> Array:
    return aggregate


def _near_epilogue(
    parameters: tuple[()],
    receiver: tuple[Array, ...],
    aggregate: tuple[Array, Array],
    /,
) -> tuple[Array, Array]:
    return aggregate


def _broadcast_owner_rows(
    rows: Array,
    members: Array,
    owned: Array,
    capacity: int,
    /,
) -> Array:
    """Copy each owner row onto its distinct members, leaving others zero.

    ``members[i, k]`` with ``owned[i, k]`` names distinct members, so every
    member receives one nonzero contribution. The adjoint is a gather followed
    by a bounded per-owner sum, not a duplicate-index scatter of member
    cotangents into owners.
    """
    payload = (1,) * (rows.ndim - 1)
    material = jnp.where(
        owned.reshape(owned.shape + payload), rows[:, None], jnp.zeros((), rows.dtype)
    )
    return (
        jnp.zeros((capacity,) + rows.shape[1:], dtype=rows.dtype)
        .at[members]
        .add(material)
    )


@final
class _CartesianFarEvent(StrictModule):
    operators: CartesianFMMOperators

    def __call__(
        self,
        parameters: tuple[()],
        source: tuple[Array, Array, Array],
        target: tuple[Array, Array],
        edge: tuple[()],
        /,
    ) -> Array:
        moment, source_center, source_scale = source
        target_center, target_scale = target
        return self.operators.m2l(
            moment,
            source_center,
            target_center,
            source_scale=source_scale,
            target_scale=target_scale,
        )


@final
class _NearFragmentAggregation(StrictModule):
    softening: float = eqx.field(static=True)
    coefficient: float = eqx.field(static=True)
    short_range_scale: float | None = eqx.field(static=True)
    short_range_cutoff: float | None = eqx.field(static=True)
    backend: SpatialDistanceBackend = eqx.field(static=True)
    pallas_interpret: bool = eqx.field(static=True)

    def __call__(
        self,
        parameters: tuple[()],
        sources: tuple[Array, Array, Array, Array],
        receivers: tuple[Array, Array, Array],
        edges: tuple[()],
        fragment: StreamedFragment,
        seed: tuple[KeyGroupAccumulation, KeyGroupAccumulation],
        /,
    ) -> tuple[KeyGroupAccumulation, KeyGroupAccumulation]:
        field = spatial_leaf_pair_fragment(
            sources,
            receivers,
            fragment,
            seed[0],
            softening=self.softening,
            coefficient=self.coefficient,
            short_range_scale=self.short_range_scale,
            short_range_cutoff=self.short_range_cutoff,
            backend=self.backend,
            pallas_interpret=self.pallas_interpret,
        )
        source_position, _, source_mask, source_ids = sources
        target_position, target_mask, target_ids = receivers
        senders = fragment.lane_sources
        slots = fragment.lane_slots
        pair = (
            fragment.lane_use[:, None, None]
            & target_mask[slots, :, None]
            & source_mask[senders, None, :]
            & (target_ids[slots, :, None] != source_ids[senders, None, :])
        )
        if self.short_range_cutoff is not None:
            delta = (
                source_position[senders, None, :, :] - target_position[slots, :, None, :]
            )
            radius_squared = jnp.sum(delta * delta, axis=-1) + self.softening**2
            pair = pair & (jnp.sqrt(radius_squared) <= self.short_range_cutoff)
        counts = jnp.sum(pair, axis=(1, 2), dtype=jnp.int32)
        return field, fragment.reduce(counts, seed[1])


class UniformFMMPlan(StrictModule, NonTrainableState):
    """Scale-normalized Cartesian FMM over compact Morton execution planes."""

    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    expansion: CartesianExpansionSpace
    opening_angle: float = eqx.field(static=True)
    maximum_nodes: int | None = eqx.field(static=True)
    maximum_queue_interactions: int | None = eqx.field(static=True)
    maximum_far_interactions: int | None = eqx.field(static=True)
    maximum_near_interactions: int | None = eqx.field(static=True)
    maximum_leaf_occupancy: int = eqx.field(static=True)
    coarsening_factor: int = eqx.field(static=True)
    target_top_nodes: int = eqx.field(static=True)
    accumulation: RelationAccumulation = eqx.field(static=True)
    execution_backend: SpatialDistanceBackend = eqx.field(static=True)
    pallas_interpret: bool = eqx.field(static=True)
    short_range_scale: float | None = eqx.field(static=True)
    short_range_cutoff: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        gravitational_constant: float,
        expansion: CartesianExpansionSpace,
        /,
        *,
        softening: float,
        opening_angle: float = 0.6,
        maximum_nodes: int | None = None,
        maximum_queue_interactions: int | None = None,
        maximum_far_interactions: int | None = None,
        maximum_near_interactions: int | None = None,
        maximum_leaf_occupancy: int = 16,
        coarsening_factor: int = 8,
        target_top_nodes: int = 32,
        accumulation: RelationAccumulation = "deterministic",
        execution_backend: SpatialDistanceBackend = "jax",
        pallas_interpret: bool = False,
        short_range_scale: float | None = None,
        short_range_cutoff: float | None = None,
    ) -> None:
        gravity = float(gravitational_constant)
        epsilon = float(softening)
        theta = float(opening_angle)
        node_capacity = None if maximum_nodes is None else int(maximum_nodes)
        queue_capacity = (
            None
            if maximum_queue_interactions is None
            else int(maximum_queue_interactions)
        )
        far_capacity = (
            None if maximum_far_interactions is None else int(maximum_far_interactions)
        )
        near_capacity = (
            None if maximum_near_interactions is None else int(maximum_near_interactions)
        )
        leaf_occupancy = int(maximum_leaf_occupancy)
        coarse = int(coarsening_factor)
        top_nodes = int(target_top_nodes)
        split = None if short_range_scale is None else float(short_range_scale)
        cutoff = None if short_range_cutoff is None else float(short_range_cutoff)
        if (
            not np.isfinite(gravity)
            or gravity <= 0.0
            or not np.isfinite(epsilon)
            or epsilon <= 0.0
            or not 0.0 < theta < 1.0
            or (node_capacity is not None and node_capacity <= 0)
            or (queue_capacity is not None and queue_capacity <= 0)
            or (far_capacity is not None and far_capacity <= 0)
            or (near_capacity is not None and near_capacity <= 0)
            or leaf_occupancy <= 0
            or coarse < 2
            or top_nodes <= 0
            or accumulation not in ("fast", "deterministic", "compensated")
            or execution_backend not in ("jax", "pallas")
            or (split is None) != (cutoff is None)
            or (
                split is not None
                and cutoff is not None
                and (
                    not np.isfinite(split)
                    or split <= 0.0
                    or not np.isfinite(cutoff)
                    or cutoff <= max(split, epsilon)
                )
            )
        ):
            raise ValueError("Cartesian FMM policy is invalid.")
        self.gravitational_constant = gravity
        self.softening = epsilon
        self.expansion = expansion
        self.opening_angle = theta
        self.maximum_nodes = node_capacity
        self.maximum_queue_interactions = queue_capacity
        self.maximum_far_interactions = far_capacity
        self.maximum_near_interactions = near_capacity
        self.maximum_leaf_occupancy = leaf_occupancy
        self.coarsening_factor = coarse
        self.target_top_nodes = top_nodes
        self.accumulation = accumulation
        self.execution_backend = execution_backend
        self.pallas_interpret = bool(pallas_interpret)
        self.short_range_scale = split
        self.short_range_cutoff = cutoff
        self.plan_id = canonical_fingerprint(
            {
                "kind": "plane-cartesian-fmm",
                "gravitational_constant": gravity,
                "softening": epsilon,
                "order": expansion.order,
                "opening_angle": theta,
                "maximum_nodes": node_capacity,
                "maximum_queue_interactions": queue_capacity,
                "maximum_far_interactions": far_capacity,
                "maximum_near_interactions": near_capacity,
                "maximum_leaf_occupancy": leaf_occupancy,
                "coarsening_factor": coarse,
                "target_top_nodes": top_nodes,
                "accumulation": accumulation,
                "execution_backend": execution_backend,
                "pallas_interpret": bool(pallas_interpret),
                "short_range_scale": split,
                "short_range_cutoff": cutoff,
                "stream": {
                    "receiver_tile": 8,
                    "edge_tile": 32,
                    "replay": "step",
                    "capacity_bounded": True,
                    "near_message": "leaf-potential-gradient",
                },
            }
        )

    def prepare_structure(
        self,
        positions: ArrayLike,
        /,
        *,
        box_size: tuple[float, float, float],
        depth: int,
        active_mask: ArrayLike | None = None,
    ) -> PreparedUniformFMMStructure:
        """Prepare the position-dependent FMM topology reused across strengths.

        ``positions`` are box coordinates in ``[0, box_size)`` with origin
        ``(0, 0, 0)`` and ``depth`` is the Morton address depth. The compact
        plane schedule and receiver-major far/near streams are built once.
        Node, queue, far, and near capacity exhaustion and out-of-box points
        are reported through the evaluated result's evidence instead of raised.
        """
        position = jnp.asarray(positions)
        if position.ndim != 2 or position.shape[1] != 3 or position.shape[0] < 1:
            raise ValueError("FMM positions must have shape (N, 3) with N >= 1.")
        if position.dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
            raise TypeError("FMM positions must have float32 or float64 dtype.")
        active = (
            jnp.ones((position.shape[0],), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != (position.shape[0],):
            raise ValueError("FMM active_mask must have one flag per position.")
        if len(box_size) != 3:
            raise ValueError("FMM box_size must contain three lengths.")
        lengths = (float(box_size[0]), float(box_size[1]), float(box_size[2]))
        point_capacity = position.shape[0]
        schedule_plan = MortonPlaneSchedulePlan(
            MortonAddressPlan((0.0, 0.0, 0.0), lengths, depth),
            point_capacity,
            node_capacity=self.maximum_nodes,
            maximum_leaf_occupancy=self.maximum_leaf_occupancy,
            coarsening_factor=self.coarsening_factor,
            target_top_nodes=self.target_top_nodes,
        )
        leaf_capacity = schedule_plan.plane_capacities[0]
        maximum_leaf_pairs = max(leaf_capacity * leaf_capacity, 1)
        interaction_plan = MortonPlaneInteractionPlan(
            schedule_plan,
            opening_angle=self.opening_angle,
            queue_capacity=(
                maximum_leaf_pairs
                if self.maximum_queue_interactions is None
                else self.maximum_queue_interactions
            ),
            far_capacity=(
                maximum_leaf_pairs
                if self.maximum_far_interactions is None
                else self.maximum_far_interactions
            ),
            near_capacity=(
                maximum_leaf_pairs
                if self.maximum_near_interactions is None
                else self.maximum_near_interactions
            ),
            interaction_cutoff=(
                None
                if self.short_range_cutoff is None
                else float(np.sqrt(self.short_range_cutoff**2 - self.softening**2))
            ),
        )
        safe_position = jnp.where(active[:, None], position, 0.0)
        schedule = schedule_plan.build(
            safe_position,
            active_mask=active,
            stable_ids=jnp.arange(point_capacity, dtype=jnp.int64),
        )
        interactions = interaction_plan.build(schedule)
        far_execution, near_execution = self._prepare_streams(
            schedule_plan, interactions, epoch=schedule.epoch
        )
        return PreparedUniformFMMStructure(
            positions=safe_position,
            active_mask=active,
            schedule=schedule,
            interactions=interactions,
            far_execution=far_execution,
            near_execution=near_execution,
            interaction_plan=interaction_plan,
            schedule_plan=schedule_plan,
            box_size=lengths,
            depth=schedule_plan.address_plan.maximum_depth,
            plan_id=self.plan_id,
            structure_id=canonical_fingerprint(
                {
                    "kind": "prepared-uniform-fmm-structure",
                    "plan": self.plan_id,
                    "schedule_plan": schedule_plan.plan_id,
                    "interaction_plan": interaction_plan.plan_id,
                }
            ),
        )

    def _prepare_streams(
        self,
        schedule_plan: MortonPlaneSchedulePlan,
        interactions: MortonPlaneInteractionState,
        /,
        *,
        epoch: Array,
    ) -> tuple[PreparedStreamedRelation, PreparedStreamedRelation]:
        """Bind bounded leaf/node streams with host/JIT-compatible extents."""
        owner = canonical_fingerprint(
            {
                "kind": "uniform-fmm-stream-topology",
                "plan_id": self.plan_id,
                "schedule_plan_id": schedule_plan.plan_id,
            }
        )
        far = StreamedRelationPlan(
            receiver_tile=8,
            edge_tile=32,
            channel_capacity=self.expansion.coefficient_count,
            accumulation=self.accumulation,
        ).prepare(
            interactions.far,
            owner_id=owner,
            epoch=epoch,
            capacity_bounded=True,
        )
        leaf_capacity = schedule_plan.plane_capacities[0]
        near_relation = EdgeRelation(
            interactions.near.source_indices,
            interactions.near.target_indices,
            source_size=leaf_capacity,
            target_size=leaf_capacity,
            valid=interactions.near.valid,
        )
        near = StreamedRelationPlan(
            receiver_tile=8,
            edge_tile=32,
            channel_capacity=4 * schedule_plan.maximum_leaf_occupancy + 1,
            accumulation=self.accumulation,
        ).prepare(
            near_relation,
            owner_id=owner,
            epoch=epoch,
            capacity_bounded=True,
        )
        return far, near

    @checked
    def refresh_structure(
        self,
        previous_structure: PreparedUniformFMMStructure,
        positions: ArrayLike,
        /,
        *,
        box_size: tuple[float, float, float],
        depth: int,
        active_mask: ArrayLike | None = None,
    ) -> UniformFMMStructureTransition:
        """Refit admitted geometry or rebuild; reject updates atomically.

        Omitted activity retains the previous mask. Reuse requires the plane
        owner's unchanged membership/order certificate and current acceptance
        of every retained far pair. Moving cutoff geometry always rebuilds.
        """
        previous = previous_structure
        if previous.plan_id != self.plan_id:
            raise ValueError("The FMM structure belongs to a different plan.")
        if tuple(box_size) != previous.box_size or depth != previous.depth:
            raise ValueError("FMM refresh must retain its box and Morton depth.")
        position = jnp.asarray(positions)
        if position.shape != previous.positions.shape:
            raise ValueError("FMM refresh must retain particle capacity and dimension.")
        if position.dtype != previous.positions.dtype:
            raise TypeError("FMM refresh must retain its floating geometry dtype.")
        active = (
            previous.active_mask
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != previous.active_mask.shape:
            raise ValueError("FMM active_mask must have one flag per position.")
        safe_position = jnp.where(active[:, None], position, 0.0)
        transition = previous.schedule_plan.refresh(
            previous.schedule,
            safe_position,
            active_mask=active,
            stable_ids=previous.schedule.point_order.stable_ids,
        )
        schedule = transition.candidate
        moved = jnp.any(safe_position != previous.positions)
        if self.short_range_cutoff is None:
            evidence = previous.interaction_plan.recheck(
                schedule, interactions=previous.interactions
            )
            reusable = transition.refitted & evidence.successful
        else:
            evidence = previous.interactions.evidence
            reusable = transition.refitted & ~moved & evidence.successful
        retained = MortonPlaneInteractionState(
            far=previous.interactions.far,
            near=previous.interactions.near,
            evidence=evidence,
        )

        def reuse(
            _: None,
        ) -> tuple[
            MortonPlaneInteractionState,
            PreparedStreamedRelation,
            PreparedStreamedRelation,
        ]:
            return retained, previous.far_execution, previous.near_execution

        def rebuild(
            _: None,
        ) -> tuple[
            MortonPlaneInteractionState,
            PreparedStreamedRelation,
            PreparedStreamedRelation,
        ]:
            interactions = previous.interaction_plan.build(schedule)
            far, near = self._prepare_streams(
                previous.schedule_plan, interactions, epoch=schedule.epoch
            )
            return interactions, far, near

        interactions, far, near = jax.lax.cond(reusable, reuse, rebuild, None)
        candidate = eqx.tree_at(
            lambda value: (
                value.positions,
                value.active_mask,
                value.schedule,
                value.interactions,
                value.far_execution,
                value.near_execution,
            ),
            previous,
            (safe_position, active, schedule, interactions, far, near),
        )
        successful = (
            transition.accepted_candidate
            & interactions.evidence.successful
            & far.schedule.successful
            & near.schedule.successful
        )
        accepted = jax.lax.cond(successful, lambda _: candidate, lambda _: previous, None)
        return UniformFMMStructureTransition(
            candidate=candidate,
            accepted=accepted,
            successful=successful,
            reused_topology=successful & reusable,
            rebuilt=~reusable,
        )

    def _upward_pass(
        self,
        structure: PreparedUniformFMMStructure,
        normalized_relative: Array,
        sorted_strength: Array,
        operators: CartesianFMMOperators,
        /,
    ) -> tuple[Array, Array]:
        """P2M into leaf nodes, then M2M up the compact planes."""
        schedule = structure.schedule
        schedule_plan = structure.schedule_plan
        node_capacity = schedule_plan.node_capacity
        if self.accumulation == "fast":
            safe_point_leaf = jnp.maximum(schedule.sorted_point_leaf_slots, 0)
            multipole = jnp.zeros(
                (node_capacity, self.expansion.coefficient_count),
                dtype=structure.positions.dtype,
            )
            for coefficient, exponent in enumerate(self.expansion.exponents):
                particle_coefficient = sorted_strength
                for axis in range(3):
                    particle_coefficient = (
                        particle_coefficient
                        * normalized_relative[:, axis] ** exponent[axis]
                    )
                multipole = multipole.at[safe_point_leaf, coefficient].add(
                    particle_coefficient
                )
        else:
            # Ordered P2M sums each leaf's storage row in slot order through the
            # shared sparse row reducer instead of a duplicate-index scatter.
            safe_storage, mask = self._ordered_leaf_rows(structure)
            retained = mask.shape[0]
            leaf_relative = normalized_relative[safe_storage]
            leaf_strength = jnp.where(mask, sorted_strength[safe_storage], 0.0)
            coefficients = []
            for exponent in self.expansion.exponents:
                particle_coefficient = leaf_strength
                for axis in range(3):
                    particle_coefficient = (
                        particle_coefficient * leaf_relative[..., axis] ** exponent[axis]
                    )
                coefficients.append(particle_coefficient)
            rows = RowRelation(
                safe_storage, source_size=schedule_plan.point_capacity, valid=mask
            )
            leaf_multipole = route_reduce(
                rows,
                jnp.stack(coefficients, axis=-1),
                accumulation=self.accumulation,
            )
            multipole = jnp.concatenate(
                (
                    leaf_multipole,
                    jnp.zeros(
                        (node_capacity - retained, leaf_multipole.shape[1]),
                        dtype=leaf_multipole.dtype,
                    ),
                )
            )

        child_offsets = jnp.arange(schedule_plan.coarsening_factor, dtype=jnp.int32)
        m2m_count = jnp.asarray(0, dtype=jnp.int32)
        for plane in range(1, schedule_plan.plane_count):
            at_plane = schedule.node_active & (schedule.node_planes == plane)
            children = schedule.node_child_starts[:, None] + child_offsets[None, :]
            child_valid = at_plane[:, None] & (
                child_offsets[None, :] < schedule.node_child_counts[:, None]
            )
            safe_children = jnp.clip(children, 0, node_capacity - 1)
            child_values = multipole[safe_children]
            shifts = (
                schedule.node_centers[safe_children] - schedule.node_centers[:, None, :]
            )
            source_scales = schedule.node_scales[safe_children]
            target_scales = jnp.broadcast_to(
                schedule.node_scales[:, None], source_scales.shape
            )
            translated = jax.vmap(
                jax.vmap(
                    lambda value, shift, source_scale, target_scale: operators.m2m(
                        value,
                        shift,
                        source_scale=source_scale,
                        target_scale=target_scale,
                    )
                )
            )(child_values, shifts, source_scales, target_scales)
            parent_values = jnp.sum(
                jnp.where(child_valid[..., None], translated, 0.0),
                axis=1,
            )
            multipole = jnp.where(at_plane[:, None], parent_values, multipole)
            m2m_count = m2m_count + jnp.sum(child_valid, dtype=jnp.int32)
        return multipole, m2m_count

    def _downward_pass(
        self,
        structure: PreparedUniformFMMStructure,
        multipole: Array,
        operators: CartesianFMMOperators,
        /,
    ) -> tuple[Array, StreamedRelationEvidence, Array]:
        """M2L over accepted far node pairs, then L2L down the compact planes."""
        schedule = structure.schedule
        shape = jax.ShapeDtypeStruct(
            (self.expansion.coefficient_count,), structure.positions.dtype
        )
        result = structure.far_execution.evaluate(
            StreamedPayloadSpec(shape, shape),
            _CartesianFarEvent(operators),
            _fmm_epilogue,
            (),
            (multipole, schedule.node_centers, schedule.node_scales),
            (schedule.node_centers, schedule.node_scales),
            (),
        )
        local, far_reduction = result.receiver_outputs, result.evidence

        l2l_count = jnp.asarray(0, dtype=jnp.int32)
        for plane in range(structure.schedule_plan.plane_count - 2, -1, -1):
            at_plane = schedule.node_active & (schedule.node_planes == plane)
            parents = jnp.maximum(schedule.node_parents, 0)
            parent_local = (
                local[parents]
                if self.accumulation == "fast"
                else self._ordered_parent_local(structure, local, plane)
            )
            inherited = jax.vmap(
                lambda value, shift, source_scale, target_scale: operators.l2l(
                    value,
                    shift,
                    source_scale=source_scale,
                    target_scale=target_scale,
                )
            )(
                parent_local,
                schedule.node_centers - schedule.node_centers[parents],
                schedule.node_scales[parents],
                schedule.node_scales,
            )
            local = local + jnp.where(at_plane[:, None], inherited, 0.0)
            l2l_count = l2l_count + jnp.sum(at_plane, dtype=jnp.int32)
        return local, far_reduction, l2l_count

    @staticmethod
    def _ordered_parent_local(
        structure: PreparedUniformFMMStructure,
        local: Array,
        plane: int,
        /,
    ) -> Array:
        """Parent local rows of plane nodes, broadcast from contiguous child ranges."""
        schedule = structure.schedule
        plan = structure.schedule_plan
        offsets = jnp.arange(plan.coarsening_factor, dtype=jnp.int32)
        children = jnp.clip(
            schedule.node_child_starts[:, None] + offsets[None, :],
            0,
            plan.node_capacity - 1,
        )
        owns = (schedule.node_active & (schedule.node_planes == plane + 1))[:, None] & (
            offsets[None, :] < schedule.node_child_counts[:, None]
        )
        return _broadcast_owner_rows(local, children, owns, plan.node_capacity)

    @staticmethod
    def _leaf_rows(
        structure: PreparedUniformFMMStructure,
        /,
    ) -> tuple[Array, Array]:
        """Leaf-major storage rows: clipped point slots and live-slot mask."""
        schedule = structure.schedule
        plan = structure.schedule_plan
        offsets = jnp.arange(plan.maximum_leaf_occupancy, dtype=jnp.int32)
        leaf_slots = jnp.arange(plan.plane_capacities[0], dtype=jnp.int32)
        leaf_nodes = jnp.minimum(leaf_slots, plan.node_capacity - 1)
        storage = schedule.node_item_starts[leaf_nodes, None] + offsets[None, :]
        safe_storage = jnp.clip(storage, 0, plan.point_capacity - 1)
        mask = (
            (leaf_slots[:, None] < plan.node_capacity)
            & schedule.node_active[leaf_nodes, None]
            & (offsets[None, :] < schedule.node_item_counts[leaf_nodes, None])
            & (storage < plan.point_capacity)
            & schedule.point_order.sorted_active[safe_storage]
        )
        return safe_storage, mask

    @classmethod
    def _ordered_leaf_rows(
        cls,
        structure: PreparedUniformFMMStructure,
        /,
    ) -> tuple[Array, Array]:
        """Leaf rows owning distinct points: plane-0 nodes below the node capacity.

        Low packed slots past the active leaves hold coarser nodes whose item
        ranges overlap their leaves, so they are masked here.
        """
        plan = structure.schedule_plan
        retained = min(plan.plane_capacities[0], plan.node_capacity)
        safe_storage, mask = cls._leaf_rows(structure)
        leaf = structure.schedule.node_planes[:retained, None] == 0
        return safe_storage[:retained], mask[:retained] & leaf

    def _point_local(
        self,
        structure: PreparedUniformFMMStructure,
        local: Array,
        /,
    ) -> Array:
        """Each storage point's leaf local expansion for L2P."""
        if self.accumulation == "fast":
            return local[jnp.maximum(structure.schedule.sorted_point_leaf_slots, 0)]
        safe_storage, mask = self._ordered_leaf_rows(structure)
        return _broadcast_owner_rows(
            local[: mask.shape[0]],
            safe_storage,
            mask,
            structure.schedule_plan.point_capacity,
        )

    def _near_field(
        self,
        structure: PreparedUniformFMMStructure,
        sorted_position: Array,
        sorted_strength: Array,
        /,
        *,
        with_potential: bool,
    ) -> tuple[Array, Array | None, StreamedRelationEvidence, Array]:
        """Complete exact P2P through bounded receiver-major leaf fragments."""
        schedule = structure.schedule
        plan = structure.schedule_plan
        width = plan.maximum_leaf_occupancy
        safe_storage, mask = self._leaf_rows(structure)
        leaf_position = jnp.where(mask[..., None], sorted_position[safe_storage], 0.0)
        leaf_strength = jnp.where(mask, sorted_strength[safe_storage], 0.0)
        field_shape = jax.ShapeDtypeStruct((width, 4), sorted_position.dtype)
        count_shape = jax.ShapeDtypeStruct((), jnp.int32)
        result = structure.near_execution.evaluate_fragments(
            StreamedPayloadSpec((field_shape, count_shape), (field_shape, count_shape)),
            _NearFragmentAggregation(
                self.softening,
                self.gravitational_constant,
                self.short_range_scale,
                self.short_range_cutoff,
                self.execution_backend,
                self.pallas_interpret,
            ),
            _near_epilogue,
            (),
            (leaf_position, leaf_strength, mask, safe_storage),
            (leaf_position, mask, safe_storage),
            (),
        )
        leaf_field, leaf_count = result.receiver_outputs
        point_leaf = jnp.maximum(schedule.sorted_point_leaf_slots, 0)
        point_offset = (
            jnp.arange(plan.point_capacity, dtype=jnp.int32)
            - schedule.node_item_starts[point_leaf]
        )
        point_field = leaf_field[point_leaf, jnp.clip(point_offset, 0, width - 1)]
        point_field = jnp.where(
            schedule.point_order.sorted_active[:, None], point_field, 0.0
        )
        return (
            point_field[:, :3],
            point_field[:, 3] if with_potential else None,
            result.evidence,
            jnp.sum(leaf_count, dtype=jnp.int32),
        )

    def _field(
        self,
        structure: PreparedUniformFMMStructure,
        strengths: Array,
        /,
        *,
        with_potential: bool,
    ) -> _UniformFMMField:
        """Run P2M/M2M/M2L/L2L/L2P/P2P for one strength vector."""
        operators = CartesianFMMOperators(
            self.expansion,
            self.gravitational_constant,
            self.softening,
            short_range_scale=self.short_range_scale,
            short_range_cutoff=self.short_range_cutoff,
        )
        schedule = structure.schedule
        sorted_logical = schedule.point_order.storage_to_logical
        sorted_position = schedule.point_order.sorted_coordinates
        sorted_active = schedule.point_order.sorted_active
        safe_point_leaf = jnp.maximum(schedule.sorted_point_leaf_slots, 0)
        point_scale = schedule.node_scales[safe_point_leaf]
        relative = sorted_position - schedule.node_centers[safe_point_leaf]
        sorted_strength = jnp.where(sorted_active, strengths[sorted_logical], 0.0)
        multipole, m2m_count = self._upward_pass(
            structure,
            relative / point_scale[:, None],
            sorted_strength,
            operators,
        )
        local, far_reduction, l2l_count = self._downward_pass(
            structure,
            multipole,
            operators,
        )
        point_local = self._point_local(structure, local)
        local_potential, local_gradient = jax.vmap(
            lambda value, offset, scale: operators.l2p(
                value,
                offset,
                scale=scale,
            )
        )(point_local, relative, point_scale)
        local_gradient = jnp.where(sorted_active[:, None], local_gradient, 0.0)
        near_gradient, near_potential, near_reduction, direct_count = self._near_field(
            structure,
            sorted_position,
            sorted_strength,
            with_potential=with_potential,
        )
        active = structure.active_mask
        gradient = (
            jnp.zeros_like(structure.positions)
            .at[sorted_logical]
            .set(local_gradient + near_gradient)
        )
        gradient = jnp.where(active[:, None], gradient, 0.0)
        finite = (
            jnp.all(jnp.isfinite(gradient))
            & jnp.all(jnp.where(active, jnp.isfinite(strengths), True))
            & far_reduction.finite
            & near_reduction.finite
        )
        potential = None
        if near_potential is not None:
            # Locals expand the gravitational potential -G/r, so the far
            # monopole potential is the negated L2P value.
            sorted_potential = (
                jnp.where(sorted_active, -local_potential, 0.0) + near_potential
            )
            potential = (
                jnp.zeros(active.shape, dtype=structure.positions.dtype)
                .at[sorted_logical]
                .set(sorted_potential)
            )
            potential = jnp.where(active, potential, 0.0)
            finite = finite & jnp.all(jnp.isfinite(potential))
        successful = (
            schedule.evidence.successful
            & structure.interactions.evidence.successful
            & far_reduction.successful
            & near_reduction.successful
            & finite
        )
        link = _input_link(
            (structure.positions, strengths),
            (gradient.dtype,) if potential is None else (gradient.dtype, potential.dtype),
        )
        gradient = _poison(gradient, successful, link)
        if potential is not None:
            potential = _poison(potential, successful, link)
        finite = finite & successful
        return _UniformFMMField(
            gradient=gradient,
            potential=potential,
            m2m_count=m2m_count,
            l2l_count=l2l_count,
            direct_count=direct_count,
            finite=finite,
            successful=successful,
        )

    def _resource_evidence(
        self,
        structure: PreparedUniformFMMStructure,
        field: _UniformFMMField,
        /,
    ) -> CartesianFMMResourceEvidence:
        schedule = structure.schedule.evidence
        interactions = structure.interactions.evidence
        return CartesianFMMResourceEvidence(
            expansion_order=jnp.asarray(self.expansion.order, dtype=jnp.int32),
            opening_angle=jnp.asarray(
                self.opening_angle, dtype=structure.positions.dtype
            ),
            required_nodes=schedule.required_nodes,
            node_capacity=schedule.node_capacity,
            required_queue=interactions.required_queue,
            queue_capacity=interactions.queue_capacity,
            required_far=interactions.required_far,
            far_capacity=interactions.far_capacity,
            required_near=interactions.required_near,
            near_capacity=interactions.near_capacity,
            minimum_scale_exponent=schedule.minimum_scale_exponent,
            maximum_scale_exponent=schedule.maximum_scale_exponent,
            p2m_count=schedule.active_points,
            m2m_count=field.m2m_count,
            m2l_count=interactions.required_far,
            l2l_count=field.l2l_count,
            l2p_count=schedule.active_points,
            p2p_count=field.direct_count,
            successful=field.successful,
            accumulation=self.accumulation,
        )

    def _evaluate_impl(self, tree: PreparedParticleOctree3D, /) -> TreeGravityResult:
        structure = self.prepare_structure(
            tree.positions,
            box_size=tree.box_size,
            depth=tree.depth,
            active_mask=tree.active_mask,
        )
        field = self._field(structure, tree.masses, with_potential=False)
        acceleration = field.gradient
        interactions = structure.interactions.evidence
        evidence = TreeGravityEvidence(
            net_force=jnp.sum(
                jnp.where(tree.active_mask, tree.masses, 0.0)[:, None] * acceleration,
                axis=0,
            ),
            maximum_acceleration=jnp.max(
                jnp.sqrt(jnp.sum(acceleration**2, axis=-1)),
                initial=0.0,
            ),
            accepted_leaf_interactions=interactions.required_far,
            direct_particle_interactions=field.direct_count,
            maximum_opening_indicator=interactions.maximum_accepted_ratio,
            traversal_complete=interactions.complete,
            active_nodes=structure.schedule.evidence.active_nodes,
            finite=field.finite,
            successful=field.successful,
        )
        return TreeGravityResult(
            acceleration,
            evidence,
            field.successful,
            self._resource_evidence(structure, field),
        )

    def evaluate(self, tree: PreparedParticleOctree3D, /) -> TreeGravityResult:
        """Evaluate with a whole-FMM rematerializing reverse rule."""
        plan = self

        @jax.custom_vjp
        def run(current_tree: PreparedParticleOctree3D) -> TreeGravityResult:
            return plan._evaluate_impl(current_tree)

        def forward(
            current_tree: PreparedParticleOctree3D,
        ) -> tuple[TreeGravityResult, PreparedParticleOctree3D]:
            result = plan._evaluate_impl(current_tree)
            return result, current_tree

        def backward(
            current_tree: PreparedParticleOctree3D, cotangent: TreeGravityResult
        ) -> tuple[PreparedParticleOctree3D]:
            _, pullback = jax.vjp(
                lambda value: plan._evaluate_impl(value).acceleration,
                current_tree,
            )
            return (pullback(cotangent.acceleration)[0],)

        run.defvjp(forward, backward)
        return run(tree)

    @checked
    def evaluate_monopole(
        self,
        structure: PreparedUniformFMMStructure,
        strengths: ArrayLike,
        /,
    ) -> LaplaceMonopoleFieldResult:
        """Evaluate the signed softened Laplace monopole field on a prepared structure.

        ``potential[i] = G * sum_{j != i} q[j] / sqrt(|x[i] - x[j]|**2 + eps**2)``
        over active sources, with ``G = gravitational_constant`` and
        ``eps = softening``. ``gradient[i]`` is the true derivative of
        ``potential[i]`` with respect to ``x[i]``,
        ``G * sum_j q[j] * (x[j] - x[i]) / (|x[i] - x[j]|**2 + eps**2)**1.5``,
        which is the acceleration ``evaluate`` returns for masses equal to the
        strengths. Strengths are signed and are the only per-call input, so
        one prepared structure serves every strength refresh. Both near
        potential and gradient use the selected bounded fragment backend;
        Pallas derivatives execute the same fragment's JAX reference.
        """
        if self.short_range_scale is not None:
            raise ValueError(
                "The Laplace monopole route requires a UniformFMMPlan without "
                "short_range_scale."
            )
        if structure.plan_id != self.plan_id:
            raise ValueError(
                "The FMM structure was prepared by a different UniformFMMPlan."
            )
        strength = jnp.asarray(strengths, dtype=structure.positions.dtype)
        if strength.shape != structure.active_mask.shape:
            raise ValueError(
                "Monopole strengths must have one value per prepared position."
            )
        field = self._field(structure, strength, with_potential=True)
        if field.potential is None:
            raise RuntimeError("The FMM monopole field did not produce a potential.")
        return LaplaceMonopoleFieldResult(
            potential=field.potential,
            gradient=field.gradient,
            evidence=self._resource_evidence(structure, field),
            successful=field.successful,
        )


class PeriodicEwaldEvidence(StrictModule):
    real_space_acceleration: Array
    reciprocal_acceleration: Array
    net_force: Array
    required_real_pairs: Array
    real_pair_capacity: Array
    real_pair_overflow: Array
    real_cutoff: Array
    finite: Array
    successful: Array
    real_space_execution: Literal["direct_shells", "screened_radius"] = eqx.field(
        static=True
    )


class PeriodicEwaldResult(StrictModule):
    acceleration: Array
    evidence: PeriodicEwaldEvidence
    successful: Array


class PeriodicEwaldForcePlan(StrictModule, NonTrainableState):
    """Periodic Ewald force with explicit finite-shell real-space execution."""

    box_size: tuple[float, ...] = eqx.field(static=True)
    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    real_offsets: Array
    wavevectors: Array
    volume: float = eqx.field(static=True)
    real_space_execution: Literal["direct_shells", "screened_radius"] = eqx.field(
        static=True
    )
    real_cutoff: float | None = eqx.field(static=True)
    maximum_real_pairs: int | None = eqx.field(static=True)
    real_address_lower: tuple[float, ...] = eqx.field(static=True)
    real_address_upper: tuple[float, ...] = eqx.field(static=True)
    zero_offset_index: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        box_size: tuple[float, ...],
        gravitational_constant: float,
        /,
        *,
        softening: float,
        alpha: float,
        real_shells: int = 2,
        reciprocal_modes: int = 4,
        real_space_execution: Literal["direct_shells", "screened_radius"] = (
            "direct_shells"
        ),
        real_cutoff: float | None = None,
        maximum_real_pairs: int | None = None,
    ) -> None:
        lengths = tuple(float(value) for value in box_size)
        gravity = float(gravitational_constant)
        epsilon = float(softening)
        alpha_ = float(alpha)
        real = int(real_shells)
        reciprocal = int(reciprocal_modes)
        cutoff = None if real_cutoff is None else float(real_cutoff)
        pair_capacity = None if maximum_real_pairs is None else int(maximum_real_pairs)
        if (
            not lengths
            or any(not np.isfinite(value) or value <= 0.0 for value in lengths)
            or not np.isfinite(gravity)
            or gravity <= 0.0
            or not np.isfinite(epsilon)
            or epsilon <= 0.0
            or not np.isfinite(alpha_)
            or alpha_ <= 0.0
            or real < 0
            or reciprocal < 1
            or real_space_execution not in ("direct_shells", "screened_radius")
            or (
                real_space_execution == "screened_radius"
                and (cutoff is None or not np.isfinite(cutoff) or cutoff <= 0.0)
            )
            or (
                real_space_execution == "direct_shells"
                and (cutoff is not None or pair_capacity is not None)
            )
            or (pair_capacity is not None and pair_capacity <= 0)
        ):
            raise ValueError("Periodic Ewald policy is invalid.")
        dimension = len(lengths)
        integer_offsets = np.asarray(
            tuple(product(range(-real, real + 1), repeat=dimension)),
            dtype=np.float64,
        )
        offset_vectors = integer_offsets * np.asarray(lengths)[None, :]
        reciprocal_indices = np.asarray(
            tuple(
                index
                for index in product(range(-reciprocal, reciprocal + 1), repeat=dimension)
                if any(value != 0 for value in index)
            ),
            dtype=np.float64,
        )
        wavevectors = 2.0 * np.pi * reciprocal_indices / np.asarray(lengths)[None, :]
        lower = np.min(offset_vectors, axis=0)
        upper = np.max(offset_vectors, axis=0) + np.asarray(lengths)
        zero_index = int(np.nonzero(np.all(integer_offsets == 0.0, axis=1))[0][0])
        self.box_size = lengths
        self.gravitational_constant = gravity
        self.softening = epsilon
        self.alpha = alpha_
        self.real_offsets = jnp.asarray(offset_vectors)
        self.wavevectors = jnp.asarray(wavevectors)
        self.volume = float(np.prod(lengths))
        self.real_space_execution = real_space_execution
        self.real_cutoff = cutoff
        self.maximum_real_pairs = pair_capacity
        self.real_address_lower = tuple(float(value) for value in lower)
        self.real_address_upper = tuple(float(value) for value in upper)
        self.zero_offset_index = zero_index
        self.plan_id = canonical_fingerprint(
            {
                "kind": "periodic-ewald-force",
                "box_size": list(lengths),
                "gravitational_constant": gravity,
                "softening": epsilon,
                "alpha": alpha_,
                "real_shells": real,
                "reciprocal_modes": reciprocal,
                "real_space_execution": real_space_execution,
                "real_cutoff": cutoff,
                "maximum_real_pairs": pair_capacity,
            }
        )

    def _screening(self, distance: Array, /) -> Array:
        return jax.scipy.special.erfc(self.alpha * distance) + (
            2.0
            * self.alpha
            * distance
            / jnp.sqrt(jnp.pi)
            * jnp.exp(-((self.alpha * distance) ** 2))
        )

    def _direct_real_space(
        self,
        position: Array,
        mass: Array,
        active: Array,
    ) -> tuple[Array, Array, Array, Array]:
        target = position[:, None, None, :]
        source = position[None, :, None, :] + self.real_offsets[None, None, :, :]
        displacement = source - target
        distance_squared = jnp.sum(displacement**2, axis=-1) + self.softening**2
        distance = jnp.sqrt(distance_squared)
        zero_offset = (
            jnp.arange(self.real_offsets.shape[0], dtype=jnp.int32)
            == self.zero_offset_index
        )
        active_pair = active[:, None, None] & active[None, :, None]
        self_pair = (
            jnp.eye(position.shape[0], dtype=jnp.bool_)[:, :, None]
            & zero_offset[None, None, :]
        )
        excluded = ~active_pair | self_pair
        inverse_cube = jnp.where(
            excluded,
            0.0,
            self._screening(distance) / distance**3,
        )
        acceleration = jnp.sum(
            self.gravitational_constant
            * mass[None, :, None, None]
            * displacement
            * inverse_cube[..., None],
            axis=(1, 2),
        )
        required = jnp.sum(~excluded, dtype=jnp.int32)
        active_count = jnp.sum(active, dtype=jnp.int32)
        capacity = (active_count * active_count * self.real_offsets.shape[0]).astype(
            jnp.int32
        )
        return acceleration, required, capacity, jnp.asarray(False)

    def _screened_radius_real_space(
        self,
        position: Array,
        mass: Array,
        active: Array,
    ) -> tuple[Array, Array, Array, Array]:
        real_cutoff = self.real_cutoff
        # __init__ requires real_cutoff for screened_radius execution.
        if not (real_cutoff is not None):
            raise RuntimeError("Internal invariant failed: real_cutoff is not None.")
        count = position.shape[0]
        capacity = (
            count * count * self.real_offsets.shape[0]
            if self.maximum_real_pairs is None
            else self.maximum_real_pairs
        )
        per_offset_capacity = min(capacity, count * count)
        source_plan = MortonSourcePlan(
            MortonAddressPlan(
                self.real_address_lower,
                self.real_address_upper,
                21,
            ),
            count,
        )
        relation_plan = MortonRadiusRelationPlan(
            source_plan,
            count,
            per_offset_capacity,
            inclusive=True,
        )
        lengths = jnp.asarray(self.box_size, dtype=position.dtype)
        wrapped = jnp.mod(position, lengths)
        identifiers = jnp.arange(count, dtype=jnp.int64)
        acceleration = jnp.zeros_like(position)
        required = jnp.asarray(0, dtype=jnp.int32)
        route_success = jnp.asarray(True)
        for offset_index in range(self.real_offsets.shape[0]):
            offset = self.real_offsets[offset_index].astype(position.dtype)
            sources = source_plan.prepare(
                wrapped + offset, active_mask=active, stable_ids=identifiers
            )
            relation_result = relation_plan.query(
                sources,
                wrapped,
                real_cutoff,
                target_mask=active,
                target_stable_ids=identifiers,
                exclude_self=offset_index == self.zero_offset_index,
            )
            relation = relation_result.relation
            source_indices = relation.source_indices
            target_indices = relation.target_indices
            displacement = wrapped[source_indices] + offset - wrapped[target_indices]
            distance = jnp.sqrt(
                jnp.sum(displacement * displacement, axis=-1) + self.softening**2
            )
            contribution = (
                self.gravitational_constant
                * mass[source_indices, None]
                * displacement
                * (self._screening(distance) / distance**3)[:, None]
            )
            acceleration = acceleration.at[target_indices].add(
                jnp.where(relation.valid[:, None], contribution, 0.0)
            )
            required = required + relation_result.evidence.required_pairs
            route_success = route_success & relation_result.evidence.successful
        overflow = (required > capacity) | ~route_success
        acceleration = jnp.where(overflow, jnp.zeros_like(acceleration), acceleration)
        return (
            acceleration,
            required,
            jnp.asarray(capacity, dtype=jnp.int32),
            overflow,
        )

    def evaluate(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> PeriodicEwaldResult:
        position = jnp.asarray(positions)
        mass = jnp.asarray(masses, dtype=position.dtype)
        if (
            position.ndim != 2
            or position.shape[1] != len(self.box_size)
            or mass.shape != (position.shape[0],)
        ):
            raise ValueError("Periodic Ewald positions/masses have incompatible shapes.")
        active = (
            jnp.ones(mass.shape, dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != mass.shape:
            raise ValueError("Periodic Ewald active_mask must match masses.")
        invalid = jnp.any(
            jnp.where(active[:, None], ~jnp.isfinite(position), False)
        ) | jnp.any(jnp.where(active, ~jnp.isfinite(mass) | (mass <= 0.0), False))
        position = eqx.error_if(
            position,
            invalid,
            "Active periodic Ewald inputs must be finite with positive masses.",
        )
        position = jnp.where(active[:, None], position, 0.0)
        mass = jnp.where(active, mass, 0.0)
        if self.real_space_execution == "direct_shells":
            (
                real_acceleration,
                required_pairs,
                pair_capacity,
                pair_overflow,
            ) = self._direct_real_space(position, mass, active)
            reciprocal_position = position
            real_cutoff = jnp.asarray(jnp.inf, dtype=position.dtype)
        else:
            (
                real_acceleration,
                required_pairs,
                pair_capacity,
                pair_overflow,
            ) = self._screened_radius_real_space(position, mass, active)
            reciprocal_position = jnp.mod(
                position,
                jnp.asarray(self.box_size, dtype=position.dtype),
            )
            real_cutoff = jnp.asarray(self.real_cutoff, dtype=position.dtype)
        k = self.wavevectors.astype(position.dtype)
        k_squared = jnp.sum(k**2, axis=-1)
        source_phase = contract("kd,nd->kn", k, reciprocal_position)
        density_real = contract("n,kn->k", mass, jnp.cos(source_phase))
        density_imag = -contract("n,kn->k", mass, jnp.sin(source_phase))
        target_phase = source_phase.T
        real_product = -density_real[None, :] * jnp.sin(target_phase) - density_imag[
            None, :
        ] * jnp.cos(target_phase)
        coefficient = (
            4.0
            * jnp.pi
            * self.gravitational_constant
            / self.volume
            * jnp.exp(-k_squared / (4.0 * self.alpha**2))
            / k_squared
        )
        reciprocal_acceleration = contract(
            "k,nk,kd->nd",
            coefficient,
            real_product,
            k,
        )
        reciprocal_acceleration = jnp.where(active[:, None], reciprocal_acceleration, 0.0)
        acceleration = real_acceleration + reciprocal_acceleration
        acceleration = jnp.where(
            pair_overflow,
            jnp.zeros_like(acceleration),
            acceleration,
        )
        net_force = jnp.sum(mass[:, None] * acceleration, axis=0)
        finite = jnp.all(jnp.isfinite(acceleration))
        successful = finite & ~pair_overflow
        evidence = PeriodicEwaldEvidence(
            real_acceleration,
            reciprocal_acceleration,
            net_force,
            required_pairs,
            pair_capacity,
            pair_overflow,
            real_cutoff,
            finite,
            successful,
            self.real_space_execution,
        )
        return PeriodicEwaldResult(acceleration, evidence, successful)


class PeriodicBarnesHutPlan(StrictModule, NonTrainableState):
    """Barnes-Hut plus an exact small-N Ewald-minus-direct periodic correction."""

    barnes_hut: BarnesHutGravityPlan
    ewald: Any

    def __init__(self, barnes_hut: BarnesHutGravityPlan, ewald: Any, /) -> None:
        if (
            barnes_hut.gravitational_constant != ewald.gravitational_constant
            or barnes_hut.softening != ewald.softening
        ):
            raise ValueError("Barnes-Hut and Ewald kernels must match.")
        self.barnes_hut = barnes_hut
        self.ewald = ewald

    def evaluate(self, tree: PreparedParticleOctree3D, /) -> TreeGravityResult:
        approximate = self.barnes_hut.evaluate(tree)
        position = tree.positions
        displacement = position[None, :, :] - position[:, None, :]
        squared = jnp.sum(displacement**2, axis=-1) + self.barnes_hut.softening**2
        direct = jnp.sum(
            jnp.where(
                (
                    tree.active_mask[:, None]
                    & tree.active_mask[None, :]
                    & ~jnp.eye(position.shape[0], dtype=jnp.bool_)
                )[..., None],
                self.barnes_hut.gravitational_constant
                * tree.masses[None, :, None]
                * displacement
                / squared[..., None] ** 1.5,
                0.0,
            ),
            axis=1,
        )
        periodic = self.ewald.evaluate(
            position, tree.masses, active_mask=tree.active_mask
        )
        acceleration = jnp.where(
            tree.active_mask[:, None],
            approximate.acceleration + periodic.acceleration - direct,
            0.0,
        )
        finite = (
            approximate.successful
            & periodic.successful
            & jnp.all(jnp.isfinite(acceleration))
        )
        evidence = TreeGravityEvidence(
            net_force=jnp.sum(tree.masses[:, None] * acceleration, axis=0),
            maximum_acceleration=jnp.max(
                jnp.sqrt(jnp.sum(acceleration**2, axis=-1)), initial=0.0
            ),
            accepted_leaf_interactions=(approximate.evidence.accepted_leaf_interactions),
            direct_particle_interactions=(
                approximate.evidence.direct_particle_interactions
            ),
            maximum_opening_indicator=(approximate.evidence.maximum_opening_indicator),
            traversal_complete=approximate.evidence.traversal_complete,
            active_nodes=approximate.evidence.active_nodes,
            finite=finite,
            successful=finite,
        )
        return TreeGravityResult(acceleration, evidence, finite)


class MeshComplementCalibrationEvidence(StrictModule):
    maximum_absolute_residual: Array
    rms_residual: Array
    tolerance_met: Array
    finite: Array
    successful: Array


class MeshComplementCalibrationPlan(StrictModule, NonTrainableState):
    tolerance: float = eqx.field(static=True)

    def __init__(self, tolerance: float, /) -> None:
        value = float(tolerance)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("Mesh-complement tolerance must be finite and positive.")
        self.tolerance = value

    def qualify(
        self,
        reference_acceleration: ArrayLike,
        long_range_acceleration: ArrayLike,
        short_range_acceleration: ArrayLike,
        /,
    ) -> MeshComplementCalibrationEvidence:
        reference = jnp.asarray(reference_acceleration)
        long_range = jnp.asarray(long_range_acceleration, dtype=reference.dtype)
        short_range = jnp.asarray(short_range_acceleration, dtype=reference.dtype)
        if long_range.shape != reference.shape or short_range.shape != reference.shape:
            raise ValueError("Mesh-complement accelerations must have equal shapes.")
        residual = long_range + short_range - reference
        norm = jnp.sqrt(jnp.sum(residual**2, axis=-1))
        maximum = jnp.max(norm)
        rms = jnp.sqrt(jnp.mean(norm**2))
        finite = jnp.all(jnp.isfinite(residual))
        tolerance_met = maximum <= self.tolerance
        return MeshComplementCalibrationEvidence(
            maximum, rms, tolerance_met, finite, finite & tolerance_met
        )


class TreePMSplitPolicy(StrictModule, NonTrainableState):
    split_scale: float = eqx.field(static=True)
    cutoff: float = eqx.field(static=True)
    compensation_id: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self, split_scale: float, cutoff: float, compensation_id: str, /
    ) -> None:
        split = float(split_scale)
        cutoff_ = float(cutoff)
        compensation = str(compensation_id).strip()

        if (
            not np.isfinite(split)
            or split <= 0.0
            or not np.isfinite(cutoff_)
            or cutoff_ <= split
            or not compensation
        ):
            raise ValueError("TreePM split policy is invalid.")
        self.split_scale = split
        self.cutoff = cutoff_
        self.compensation_id = compensation
        self.policy_id = canonical_fingerprint(
            {
                "kind": "treepm-split-policy",
                "split_scale": split,
                "cutoff": cutoff_,
                "compensation_id": compensation,
            }
        )


class TreePMResult(StrictModule):
    long_range_acceleration: Array
    short_range_acceleration: Array
    total_acceleration: Array
    short_evidence: TreeGravityEvidence
    finite: Array
    successful: Array


class TreePMPlan(StrictModule, NonTrainableState):
    """Calibrated mesh complement with Barnes--Hut or Cartesian FMM short range."""

    short_range: BarnesHutGravityPlan | UniformFMMPlan
    split: TreePMSplitPolicy
    short_range_kernel: TreePMShortRangeKernel
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        short_range: BarnesHutGravityPlan | UniformFMMPlan,
        split: TreePMSplitPolicy,
        /,
    ) -> None:
        if not isinstance(short_range, (BarnesHutGravityPlan, UniformFMMPlan)):
            raise TypeError(
                "short_range must be a BarnesHutGravityPlan or UniformFMMPlan."
            )
        kernel = TreePMShortRangeKernel(
            short_range.gravitational_constant,
            short_range.softening,
            split.split_scale,
            split.cutoff,
        )
        if isinstance(short_range, UniformFMMPlan) and (
            short_range.short_range_scale != split.split_scale
            or short_range.short_range_cutoff != split.cutoff
        ):
            raise ValueError(
                "UniformFMMPlan must be prepared with this TreePM split scale and cutoff."
            )
        self.short_range = short_range
        self.split = split
        self.short_range_kernel = kernel
        self.plan_id = canonical_fingerprint(
            {
                "kind": "single-device-treepm",
                "short_range": short_range.plan_id,
                "split": split.policy_id,
                "kernel": kernel.kernel_id,
            }
        )

    def evaluate(
        self,
        tree: PreparedParticleOctree3D,
        long_range_acceleration: ArrayLike,
        /,
    ) -> TreePMResult:
        long_range = jnp.asarray(long_range_acceleration, dtype=tree.positions.dtype)
        if long_range.shape != tree.positions.shape:
            raise ValueError("TreePM long-range acceleration must match particles.")
        if isinstance(self.short_range, BarnesHutGravityPlan):
            short = self.short_range.evaluate(
                tree,
                short_range_scale=self.split.split_scale,
                cutoff=self.split.cutoff,
            )
        else:
            short = self.short_range.evaluate(tree)
        total = long_range + short.acceleration
        finite = jnp.all(jnp.isfinite(total))
        return TreePMResult(
            long_range,
            short.acceleration,
            total,
            short.evidence,
            finite,
            finite & short.successful,
        )


def compute_multipole_powers(
    multipoles: ArrayLike,
    node_scales: ArrayLike,
    expansion: CartesianExpansionSpace,
    /,
) -> Array:
    """Compute SO(3)-invariant physical multipole norms ``P_k`` for Dehnen MAC.

    For scale-normalized Cartesian multipoles ``M_tilde_alpha``, physical
    moments are ``M_alpha = scale**|alpha| * M_tilde_alpha`` and
    ``P_k = sqrt(sum_{|alpha|=k} (k! / alpha!) * M_alpha**2)``.
    """
    values = jnp.asarray(multipoles)
    scales = jnp.asarray(node_scales, dtype=values.dtype)
    if values.shape[-1] != expansion.coefficient_count:
        raise ValueError(
            "multipoles trailing axis must match expansion.coefficient_count."
        )
    powers: list[Array] = []
    for degree in range(expansion.order + 1):
        degree_fact = float(math.factorial(degree))
        squared = jnp.zeros(values.shape[:-1], dtype=values.dtype)
        for idx, exponent in enumerate(expansion.exponents):
            if expansion.degrees[idx] == degree:
                weight = degree_fact / float(expansion.factorials[idx])
                squared = squared + jnp.asarray(weight, dtype=values.dtype) * (
                    values[..., idx] ** 2
                )
        safe_sq = jnp.where(squared > 0.0, squared, 1.0)
        norm = jnp.where(squared > 0.0, jnp.sqrt(safe_sq), 0.0)
        powers.append((scales**degree) * norm)
    return jnp.stack(powers, axis=-1)


def compute_node_min_accelerations(
    schedule: MortonPlaneScheduleState,
    schedule_plan: MortonPlaneSchedulePlan,
    previous_accelerations: ArrayLike,
    /,
) -> Array:
    """Reduce previous-step particle acceleration magnitudes to node ``a_min``."""
    accel = jnp.asarray(previous_accelerations)
    if accel.ndim != 2 or accel.shape[0] != schedule_plan.point_capacity:
        raise ValueError(
            "previous_accelerations must have shape (point_capacity, dimension)."
        )
    dtype = accel.dtype
    sorted_accel = accel[schedule.point_order.storage_to_logical]
    sq_norm = jnp.sum(sorted_accel * sorted_accel, axis=-1)
    safe_sq = jnp.where(sq_norm > 0.0, sq_norm, 1.0)
    magnitudes = jnp.where(sq_norm > 0.0, jnp.sqrt(safe_sq), 0.0)
    sorted_active = schedule.point_order.sorted_active
    node_capacity = schedule_plan.node_capacity
    leaf_capacity = schedule_plan.plane_capacities[0]
    width = schedule_plan.maximum_leaf_occupancy
    offsets = jnp.arange(width, dtype=jnp.int32)
    leaf_slots = jnp.arange(leaf_capacity, dtype=jnp.int32)
    leaf_nodes = jnp.minimum(leaf_slots, node_capacity - 1)
    storage = schedule.node_item_starts[leaf_nodes, None] + offsets[None, :]
    safe_storage = jnp.clip(storage, 0, schedule_plan.point_capacity - 1)
    leaf_mask = (
        (leaf_slots[:, None] < node_capacity)
        & schedule.node_active[leaf_nodes, None]
        & (schedule.node_planes[leaf_nodes, None] == 0)
        & (offsets[None, :] < schedule.node_item_counts[leaf_nodes, None])
        & (storage < schedule_plan.point_capacity)
        & sorted_active[safe_storage]
    )
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    leaf_min = jnp.min(jnp.where(leaf_mask, magnitudes[safe_storage], inf), axis=1)
    has_leaf = jnp.any(leaf_mask, axis=1)
    leaf_min = jnp.where(has_leaf, leaf_min, 0.0)
    retained = min(leaf_capacity, node_capacity)
    node_min = (
        jnp.zeros((node_capacity,), dtype=dtype).at[:retained].set(leaf_min[:retained])
    )
    child_offsets = jnp.arange(schedule_plan.coarsening_factor, dtype=jnp.int32)
    for plane in range(1, schedule_plan.plane_count):
        at_plane = schedule.node_active & (schedule.node_planes == plane)
        children = schedule.node_child_starts[:, None] + child_offsets[None, :]
        child_valid = at_plane[:, None] & (
            child_offsets[None, :] < schedule.node_child_counts[:, None]
        )
        safe_children = jnp.clip(children, 0, node_capacity - 1)
        child_vals = node_min[safe_children]
        valid_pos = child_valid & (child_vals > 0.0)
        parent_min = jnp.min(jnp.where(valid_pos, child_vals, inf), axis=1)
        parent_min = jnp.where(jnp.any(valid_pos, axis=1), parent_min, 0.0)
        node_min = jnp.where(at_plane, parent_min, node_min)
    return node_min


def evaluate_dehnen_fmm(
    plan: UniformFMMPlan,
    positions: ArrayLike,
    masses: ArrayLike,
    /,
    *,
    box_size: tuple[float, float, float],
    depth: int,
    tolerance: float,
    previous_accelerations: ArrayLike | None = None,
    theta_max: float = 0.75,
    fallback_opening_angle: float | None = None,
    symmetric: bool = False,
    safety_factor: float = 1.0,
    active_mask: ArrayLike | None = None,
) -> TreeGravityResult:
    """Evaluate Cartesian FMM gravity using Dehnen (2014) error-bound MAC.

    Builds the compact Morton plane schedule, computes upward multipoles and
    their SO(3)-invariant norms ``P_k``, selects far/near pairs via
    `DehnenErrorBoundMACPlan` (using ``previous_accelerations`` or falling back
    to ``fallback_opening_angle`` on step 0), and evaluates downward M2L/L2L/L2P
    plus near P2P.
    """
    position = jnp.asarray(positions)
    if position.ndim != 2 or position.shape[1] != 3 or position.shape[0] < 1:
        raise ValueError("Dehnen FMM positions must have shape (N, 3) with N >= 1.")
    mass = jnp.asarray(masses, dtype=position.dtype)
    if mass.shape != (position.shape[0],):
        raise ValueError("Dehnen FMM masses must match particle count.")
    active = (
        jnp.ones((position.shape[0],), dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    if active.shape != (position.shape[0],):
        raise ValueError("Dehnen FMM active_mask must match particle count.")
    lengths = (float(box_size[0]), float(box_size[1]), float(box_size[2]))
    point_capacity = position.shape[0]
    schedule_plan = MortonPlaneSchedulePlan(
        MortonAddressPlan((0.0, 0.0, 0.0), lengths, depth),
        point_capacity,
        node_capacity=plan.maximum_nodes,
        maximum_leaf_occupancy=plan.maximum_leaf_occupancy,
        coarsening_factor=plan.coarsening_factor,
        target_top_nodes=plan.target_top_nodes,
    )
    safe_position = jnp.where(active[:, None], position, 0.0)
    schedule = schedule_plan.build(
        safe_position,
        active_mask=active,
        stable_ids=jnp.arange(point_capacity, dtype=jnp.int64),
    )
    leaf_capacity = schedule_plan.plane_capacities[0]
    max_pairs = max(leaf_capacity * leaf_capacity, 1)
    q_cap = (
        max_pairs
        if plan.maximum_queue_interactions is None
        else plan.maximum_queue_interactions
    )
    f_cap = (
        max_pairs
        if plan.maximum_far_interactions is None
        else plan.maximum_far_interactions
    )
    n_cap = (
        max_pairs
        if plan.maximum_near_interactions is None
        else plan.maximum_near_interactions
    )
    # Build dummy placeholder structure for upward pass reuse.
    placeholder_interaction_plan = MortonPlaneInteractionPlan(
        schedule_plan,
        opening_angle=plan.opening_angle,
        queue_capacity=q_cap,
        far_capacity=f_cap,
        near_capacity=n_cap,
    )
    operators = CartesianFMMOperators(
        plan.expansion,
        plan.gravitational_constant,
        plan.softening,
        short_range_scale=plan.short_range_scale,
        short_range_cutoff=plan.short_range_cutoff,
    )
    sorted_logical = schedule.point_order.storage_to_logical
    sorted_position = schedule.point_order.sorted_coordinates
    sorted_active = schedule.point_order.sorted_active
    safe_point_leaf = jnp.maximum(schedule.sorted_point_leaf_slots, 0)
    point_scale = schedule.node_scales[safe_point_leaf]
    relative = sorted_position - schedule.node_centers[safe_point_leaf]
    sorted_mass = jnp.where(sorted_active, mass[sorted_logical], 0.0)
    dummy_far = EdgeRelation(
        jnp.zeros((1,), dtype=jnp.int32),
        jnp.zeros((1,), dtype=jnp.int32),
        source_size=schedule_plan.node_capacity,
        target_size=schedule_plan.node_capacity,
        valid=jnp.zeros((1,), dtype=jnp.bool_),
    )
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    dummy_evidence = MortonPlaneInteractionEvidence(
        successful=false_b,
        schedule_successful=schedule.evidence.successful,
        required_queue=zero_i32,
        queue_capacity=jnp.asarray(q_cap, dtype=jnp.int32),
        queue_overflow=false_b,
        required_far=zero_i32,
        far_capacity=jnp.asarray(f_cap, dtype=jnp.int32),
        far_overflow=false_b,
        required_near=zero_i32,
        near_capacity=jnp.asarray(n_cap, dtype=jnp.int32),
        near_overflow=false_b,
        maximum_accepted_ratio=jnp.asarray(0.0, dtype=position.dtype),
        finite=jnp.asarray(True, dtype=jnp.bool_),
        complete=false_b,
    )
    dummy_interactions = MortonPlaneInteractionState(
        far=dummy_far,
        near=dummy_far,
        evidence=dummy_evidence,
    )
    dummy_far_exec, dummy_near_exec = plan._prepare_streams(
        schedule_plan, dummy_interactions, epoch=schedule.epoch
    )
    scratch_structure = PreparedUniformFMMStructure(
        positions=safe_position,
        active_mask=active,
        schedule=schedule,
        interactions=dummy_interactions,
        far_execution=dummy_far_exec,
        near_execution=dummy_near_exec,
        interaction_plan=placeholder_interaction_plan,
        schedule_plan=schedule_plan,
        box_size=lengths,
        depth=schedule_plan.address_plan.maximum_depth,
        plan_id=plan.plan_id,
        structure_id=plan.plan_id,
    )
    multipole, m2m_count = plan._upward_pass(
        scratch_structure, relative / point_scale[:, None], sorted_mass, operators
    )
    powers = compute_multipole_powers(multipole, schedule.node_scales, plan.expansion)
    node_min_accel = (
        None
        if previous_accelerations is None
        else compute_node_min_accelerations(
            schedule, schedule_plan, previous_accelerations
        )
    )
    dehnen_plan = DehnenErrorBoundMACPlan(
        schedule_plan,
        expansion_order=plan.expansion.order,
        tolerance=tolerance,
        theta_max=theta_max,
        fallback_opening_angle=fallback_opening_angle,
        gravitational_constant=plan.gravitational_constant,
        queue_capacity=q_cap,
        far_capacity=f_cap,
        near_capacity=n_cap,
        symmetric=symmetric,
        safety_factor=safety_factor,
        interaction_cutoff=plan.short_range_cutoff,
    )
    interactions = dehnen_plan.build(
        schedule,
        source_multipole_powers=powers,
        target_min_acceleration=node_min_accel,
    )
    far_exec, near_exec = plan._prepare_streams(
        schedule_plan, interactions, epoch=schedule.epoch
    )
    structure = eqx.tree_at(
        lambda s: (s.interactions, s.far_execution, s.near_execution),
        scratch_structure,
        (interactions, far_exec, near_exec),
    )
    local, far_reduction, l2l_count = plan._downward_pass(structure, multipole, operators)
    point_local = plan._point_local(structure, local)
    _, local_gradient = jax.vmap(
        lambda value, offset, scale: operators.l2p(value, offset, scale=scale)
    )(point_local, relative, point_scale)
    local_gradient = jnp.where(sorted_active[:, None], local_gradient, 0.0)
    near_gradient, _, near_reduction, direct_count = plan._near_field(
        structure, sorted_position, sorted_mass, with_potential=False
    )
    acceleration = (
        jnp.zeros_like(safe_position)
        .at[sorted_logical]
        .set(local_gradient + near_gradient)
    )
    acceleration = jnp.where(active[:, None], acceleration, 0.0)
    finite = (
        jnp.all(jnp.isfinite(acceleration))
        & jnp.all(jnp.where(active, jnp.isfinite(mass), True))
        & far_reduction.finite
        & near_reduction.finite
    )
    successful = (
        schedule.evidence.successful
        & interactions.evidence.successful
        & far_reduction.successful
        & near_reduction.successful
        & finite
    )
    link = _input_link((safe_position, mass), (acceleration.dtype,))
    acceleration = _poison(acceleration, successful, link)
    field = _UniformFMMField(
        gradient=acceleration,
        potential=None,
        m2m_count=m2m_count,
        l2l_count=l2l_count,
        direct_count=direct_count,
        finite=finite & successful,
        successful=successful,
    )
    acc_zero = jnp.asarray(0.0, dtype=acceleration.dtype)
    acc_one = jnp.asarray(1.0, dtype=acceleration.dtype)
    acc_sq = jnp.sum(acceleration * acceleration, axis=-1)
    acc_pos = acc_sq > acc_zero
    acc_mag = jnp.where(acc_pos, jnp.sqrt(jnp.where(acc_pos, acc_sq, acc_one)), acc_zero)
    evidence = TreeGravityEvidence(
        net_force=jnp.sum(
            jnp.where(active, mass, acc_zero)[:, None] * acceleration, axis=0
        ),
        maximum_acceleration=jnp.max(acc_mag, initial=acc_zero),
        accepted_leaf_interactions=interactions.evidence.required_far,
        direct_particle_interactions=direct_count,
        maximum_opening_indicator=interactions.evidence.maximum_accepted_ratio,
        traversal_complete=interactions.evidence.complete,
        active_nodes=schedule.evidence.active_nodes,
        finite=field.finite,
        successful=successful,
    )
    return TreeGravityResult(
        acceleration,
        evidence,
        successful,
        plan._resource_evidence(structure, field),
    )


def _exponents_up_to(order: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (i, j, k)
        for total in range(order + 1)
        for i in range(total + 1)
        for j in range(total - i + 1)
        for k in (total - i - j,)
    )


def marcello_tco_pair_force(
    multipole_a: ArrayLike,
    multipole_b: ArrayLike,
    center_a: ArrayLike,
    center_b: ArrayLike,
    expansion: CartesianExpansionSpace,
    gravitational_constant: float,
    softening: float,
    /,
    *,
    scale_a: ArrayLike = 1.0,
    scale_b: ArrayLike = 1.0,
) -> Array:
    """Compute Marcello (2017) analytical order-``p`` pairwise TCO force on B from A.

    Returns the exact order-``p`` boundary force term
    ``Delta F_TCO(B <- A)_d = -sum_{|alpha|+|beta|=p} (-1)^|alpha| / (alpha! beta!)
    * M_{A,alpha} * M_{B,beta} * D^{alpha+beta+e_d} phi(z_B - z_A)``,
    which is strictly anti-symmetric under ``A <-> B`` and cancels the exact
    Cartesian FMM spin-vs-orbital angular momentum residual when cells expand
    about their centers of mass.
    """
    m_a = jnp.asarray(multipole_a)
    dtype = m_a.dtype
    m_b = jnp.asarray(multipole_b, dtype=dtype)
    z_a = jnp.asarray(center_a, dtype=dtype)
    z_b = jnp.asarray(center_b, dtype=dtype)
    s_a = jnp.asarray(scale_a, dtype=dtype)
    s_b = jnp.asarray(scale_b, dtype=dtype)
    displacement = z_b - z_a
    distance = jnp.sqrt(jnp.sum(displacement * displacement))
    common_extent = jnp.maximum(
        jnp.maximum(s_a, s_b),
        jnp.maximum(distance, jnp.asarray(softening, dtype=dtype)),
    )
    common_scale = jnp.exp2(jnp.ceil(jnp.log2(common_extent)))
    deriv_exponents = _exponents_up_to(expansion.order + 1)
    deriv_index = {exp: idx for idx, exp in enumerate(deriv_exponents)}
    derivatives = plummer_scaled_cartesian_derivatives(
        deriv_exponents,
        displacement,
        softening,
        gravitational_constant,
        common_scale,
    )
    ratio_a = s_a / common_scale
    ratio_b = s_b / common_scale
    inv_scale_sq = 1.0 / (common_scale * common_scale)
    components: list[Array] = []
    for axis in range(3):
        total = jnp.asarray(0.0, dtype=dtype)
        for alpha_idx, alpha in enumerate(expansion.exponents):
            alpha_deg = expansion.degrees[alpha_idx]
            for beta_idx, beta in enumerate(expansion.exponents):
                beta_deg = expansion.degrees[beta_idx]
                if alpha_deg + beta_deg == expansion.order:
                    gamma = (
                        alpha[0] + beta[0] + (1 if axis == 0 else 0),
                        alpha[1] + beta[1] + (1 if axis == 1 else 0),
                        alpha[2] + beta[2] + (1 if axis == 2 else 0),
                    )
                    sign = -1.0 if (alpha_deg % 2 == 0) else 1.0
                    denom = float(
                        expansion.factorials[alpha_idx] * expansion.factorials[beta_idx]
                    )
                    coeff = jnp.asarray(sign / denom, dtype=dtype)
                    total = total + (
                        coeff
                        * m_a[alpha_idx]
                        * m_b[beta_idx]
                        * (ratio_a**alpha_deg)
                        * (ratio_b**beta_deg)
                        * derivatives[deriv_index[gamma]]
                        * inv_scale_sq
                    )
        components.append(total)
    return jnp.stack(components)


@final
class MarcelloTCOResult(StrictModule):
    """Accelerations and conservation diagnostics after Marcello TCO correction."""

    acceleration: Array
    force_correction: Array
    initial_net_force: Array
    corrected_net_force: Array
    initial_net_torque: Array
    corrected_net_torque: Array
    finite: Array
    successful: Array


def tco_angular_momentum_correction(
    positions: ArrayLike,
    masses: ArrayLike,
    accelerations: ArrayLike,
    /,
    *,
    active_mask: ArrayLike | None = None,
) -> MarcelloTCOResult:
    """Restore exact discrete linear and angular momentum conservation.

    Applies the minimum mass-weighted linear acceleration shift (canceling
    ``sum m_i a_i``) followed by the exact rigid-body angular acceleration
    couple ``alpha x (x_i - x_com)`` solved via ``phydrax.linalg.solve_small_linear``
    on the system inertia tensor (canceling ``sum x_i x (m_i a_i)`` while
    adding identically zero net force).
    """
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    mass = jnp.asarray(masses, dtype=dtype)
    accel = jnp.asarray(accelerations, dtype=dtype)
    if pos.ndim != 2 or pos.shape[1] != 3 or accel.shape != pos.shape:
        raise ValueError("TCO correction requires (N, 3) positions and accelerations.")
    if mass.shape != (pos.shape[0],):
        raise ValueError("TCO masses must have shape (N,).")
    active = (
        jnp.ones((pos.shape[0],), dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    if active.shape != (pos.shape[0],):
        raise ValueError("TCO active_mask must match particle count.")
    eff_mass = jnp.where(active, mass, 0.0)
    eff_accel = jnp.where(active[:, None], accel, 0.0)
    forces = eff_mass[:, None] * eff_accel
    initial_net_force = jnp.sum(forces, axis=0)
    initial_net_torque = jnp.sum(jnp.cross(pos, forces), axis=0)
    total_mass = jnp.sum(eff_mass)
    has_mass = total_mass > 0.0
    safe_total_mass = jnp.where(has_mass, total_mass, 1.0)
    com = jnp.sum(eff_mass[:, None] * pos, axis=0) / safe_total_mass
    delta_lin = jnp.where(has_mass, -initial_net_force / safe_total_mass, 0.0)
    accel_lin = eff_accel + jnp.where(active[:, None], delta_lin[None, :], 0.0)
    rel = pos - com[None, :]
    residual_torque = jnp.sum(jnp.cross(rel, eff_mass[:, None] * accel_lin), axis=0)
    r_sq = jnp.sum(rel * rel, axis=-1)
    eye3 = jnp.eye(3, dtype=dtype)
    inertia = jnp.sum(eff_mass * r_sq) * eye3 - contract(
        "n,ni,nj->ij", eff_mass, rel, rel
    )
    solve_res = solve_small_linear(SmallLinearSolvePlan(3), inertia, -residual_torque)
    angular_accel = jnp.where(solve_res.successful, solve_res.value, 0.0)
    delta_rot = jnp.where(active[:, None], jnp.cross(angular_accel[None, :], rel), 0.0)
    corrected_accel = jnp.where(active[:, None], accel_lin + delta_rot, 0.0)
    # Polish residual linear drift from floating-point rounding of delta_rot.
    polish_force = jnp.sum(eff_mass[:, None] * corrected_accel, axis=0)
    polish_lin = jnp.where(has_mass, -polish_force / safe_total_mass, 0.0)
    corrected_accel = jnp.where(
        active[:, None], corrected_accel + polish_lin[None, :], 0.0
    )
    corrected_forces = eff_mass[:, None] * corrected_accel
    corrected_net_force = jnp.sum(corrected_forces, axis=0)
    corrected_net_torque = jnp.sum(jnp.cross(pos, corrected_forces), axis=0)
    finite = (
        jnp.all(jnp.isfinite(corrected_accel))
        & jnp.all(jnp.isfinite(corrected_net_force))
        & jnp.all(jnp.isfinite(corrected_net_torque))
    )
    torque_scale = jnp.maximum(
        jnp.sqrt(jnp.sum(initial_net_torque**2)), jnp.asarray(1.0, dtype=dtype)
    )
    torque_solved = solve_res.successful | (
        jnp.sqrt(jnp.sum(residual_torque**2)) <= 1.0e-14 * torque_scale
    )
    successful = finite & has_mass & torque_solved
    return MarcelloTCOResult(
        acceleration=corrected_accel,
        force_correction=eff_mass[:, None] * (corrected_accel - eff_accel),
        initial_net_force=initial_net_force,
        corrected_net_force=corrected_net_force,
        initial_net_torque=initial_net_torque,
        corrected_net_torque=corrected_net_torque,
        finite=finite,
        successful=successful,
    )


def apply_marcello_tco_correction(
    positions: ArrayLike,
    masses: ArrayLike,
    accelerations: ArrayLike,
    /,
    *,
    pair_source_cells: ArrayLike | None = None,
    pair_target_cells: ArrayLike | None = None,
    pair_valid: ArrayLike | None = None,
    cell_multipoles: ArrayLike | None = None,
    cell_centers: ArrayLike | None = None,
    cell_scales: ArrayLike | None = None,
    cell_masses: ArrayLike | None = None,
    particle_cells: ArrayLike | None = None,
    expansion: CartesianExpansionSpace | None = None,
    gravitational_constant: float = 1.0,
    softening: float = 1.0e-3,
    active_mask: ArrayLike | None = None,
    enforce_exact_residual_projection: bool = True,
) -> MarcelloTCOResult:
    """Apply Marcello (2017) pairwise M2L TCO force/torque correction.

    When pairwise cell multipole data are provided, accumulates the exact
    anti-symmetric Marcello (2017) order-``p`` pairwise boundary force
    ``Delta F_TCO(B <- A)`` onto every mutually interacting cell pair ``(A, B)``.
    When ``enforce_exact_residual_projection=True`` (default), also removes any
    remaining linear or angular momentum residual (for example from geometric
    non-CoM cell centers or asymmetric interaction lists) via
    `tco_angular_momentum_correction`.
    """
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    mass = jnp.asarray(masses, dtype=dtype)
    accel = jnp.asarray(accelerations, dtype=dtype)
    active = (
        jnp.ones((pos.shape[0],), dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    eff_mass = jnp.where(active, mass, 0.0)
    eff_accel = jnp.where(active[:, None], accel, 0.0)
    initial_forces = eff_mass[:, None] * eff_accel
    initial_net_force = jnp.sum(initial_forces, axis=0)
    initial_net_torque = jnp.sum(jnp.cross(pos, initial_forces), axis=0)

    updated_accel = eff_accel
    if (
        pair_source_cells is not None
        and pair_target_cells is not None
        and cell_multipoles is not None
        and cell_centers is not None
        and cell_masses is not None
        and particle_cells is not None
        and expansion is not None
    ):
        src_cells = jnp.asarray(pair_source_cells, dtype=jnp.int32)
        tgt_cells = jnp.asarray(pair_target_cells, dtype=jnp.int32)
        valid_pairs = (
            jnp.ones(src_cells.shape, dtype=jnp.bool_)
            if pair_valid is None
            else jnp.asarray(pair_valid, dtype=jnp.bool_)
        )
        multipoles = jnp.asarray(cell_multipoles, dtype=dtype)
        centers = jnp.asarray(cell_centers, dtype=dtype)
        scales = (
            jnp.ones((centers.shape[0],), dtype=dtype)
            if cell_scales is None
            else jnp.asarray(cell_scales, dtype=dtype)
        )
        c_masses = jnp.asarray(cell_masses, dtype=dtype)
        p_cells = jnp.asarray(particle_cells, dtype=jnp.int32)
        pair_forces = jax.vmap(
            lambda a_idx, b_idx: marcello_tco_pair_force(
                multipoles[a_idx],
                multipoles[b_idx],
                centers[a_idx],
                centers[b_idx],
                expansion,
                gravitational_constant,
                softening,
                scale_a=scales[a_idx],
                scale_b=scales[b_idx],
            )
        )(src_cells, tgt_cells)
        pair_forces = jnp.where(valid_pairs[:, None], pair_forces, 0.0)
        cell_force_corr = (
            jnp.zeros((centers.shape[0], 3), dtype=dtype).at[tgt_cells].add(pair_forces)
        )
        safe_c_mass = jnp.where(c_masses > 0.0, c_masses, 1.0)
        cell_accel_corr = jnp.where(
            (c_masses > 0.0)[:, None], cell_force_corr / safe_c_mass[:, None], 0.0
        )
        safe_p_cells = jnp.clip(p_cells, 0, centers.shape[0] - 1)
        particle_corr = jnp.where(
            (active & (p_cells >= 0))[:, None], cell_accel_corr[safe_p_cells], 0.0
        )
        updated_accel = eff_accel + particle_corr

    if enforce_exact_residual_projection:
        projected = tco_angular_momentum_correction(
            pos, mass, updated_accel, active_mask=active
        )
        return MarcelloTCOResult(
            acceleration=projected.acceleration,
            force_correction=eff_mass[:, None] * (projected.acceleration - eff_accel),
            initial_net_force=initial_net_force,
            corrected_net_force=projected.corrected_net_force,
            initial_net_torque=initial_net_torque,
            corrected_net_torque=projected.corrected_net_torque,
            finite=projected.finite,
            successful=projected.successful,
        )

    corrected_forces = eff_mass[:, None] * updated_accel
    corrected_net_force = jnp.sum(corrected_forces, axis=0)
    corrected_net_torque = jnp.sum(jnp.cross(pos, corrected_forces), axis=0)
    finite = (
        jnp.all(jnp.isfinite(updated_accel))
        & jnp.all(jnp.isfinite(corrected_net_force))
        & jnp.all(jnp.isfinite(corrected_net_torque))
    )
    return MarcelloTCOResult(
        acceleration=updated_accel,
        force_correction=eff_mass[:, None] * (updated_accel - eff_accel),
        initial_net_force=initial_net_force,
        corrected_net_force=corrected_net_force,
        initial_net_torque=initial_net_torque,
        corrected_net_torque=corrected_net_torque,
        finite=finite,
        successful=finite,
    )


def evaluate_com_cartesian_fmm_tco(
    positions: ArrayLike,
    masses: ArrayLike,
    cell_assignments: ArrayLike,
    num_cells: int,
    /,
    *,
    expansion_order: int = 3,
    gravitational_constant: float = 1.0,
    softening: float = 0.01,
    opening_angle: float = 0.6,
    apply_tco: bool = True,
) -> MarcelloTCOResult:
    """Evaluate CoM-centered symmetric Cartesian FMM with analytical Marcello TCO.

    Expands every occupied cell about its exact center of mass (so dipoles
    vanish identically), classifies all cell pairs symmetrically as far (M2L)
    or near (exact P2P), and when ``apply_tco=True`` adds Marcello (2017)'s
    analytical pairwise order-``p`` TCO force without global projection,
    achieving machine-precision linear AND angular momentum conservation.
    """
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    mass = jnp.asarray(masses, dtype=dtype)
    cells = jnp.asarray(cell_assignments, dtype=jnp.int32)
    n_cells = int(num_cells)
    expansion = CartesianExpansionSpace(expansion_order)
    operators = CartesianFMMOperators(expansion, gravitational_constant, softening)

    cell_mass = jnp.zeros((n_cells,), dtype=dtype).at[cells].add(mass)
    cell_occupied = cell_mass > 0.0
    safe_cm = jnp.where(cell_occupied, cell_mass, 1.0)
    cell_com = (
        jnp.zeros((n_cells, 3), dtype=dtype).at[cells].add(mass[:, None] * pos)
        / safe_cm[:, None]
    )
    rel = pos - cell_com[cells]
    p_rad = jnp.sqrt(jnp.sum(rel * rel, axis=-1))
    cell_radius = jnp.zeros((n_cells,), dtype=dtype).at[cells].max(p_rad)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    cell_scale = jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(cell_radius, tiny))))
    norm_rel = rel / cell_scale[cells, None]

    multipoles = jnp.zeros((n_cells, expansion.coefficient_count), dtype=dtype)
    for idx, exp in enumerate(expansion.exponents):
        term = mass
        for axis in range(3):
            term = term * (norm_rel[:, axis] ** exp[axis])
        multipoles = multipoles.at[cells, idx].add(term)

    disp_c = cell_com[None, :, :] - cell_com[:, None, :]
    dist_c = jnp.sqrt(jnp.sum(disp_c * disp_c, axis=-1))
    rad_sum = cell_radius[:, None] + cell_radius[None, :]
    both_occ = cell_occupied[:, None] & cell_occupied[None, :]
    not_self_cell = ~jnp.eye(n_cells, dtype=jnp.bool_)
    far_mask = both_occ & not_self_cell & (rad_sum < opening_angle * dist_c)
    near_mask = both_occ & ~far_mask

    # M2L across symmetric far cell pairs: far_mask[a, b] means source a -> target b.
    def m2l_pair(a_idx: Array, b_idx: Array) -> Array:
        return operators.m2l(
            multipoles[a_idx],
            cell_com[a_idx],
            cell_com[b_idx],
            source_scale=cell_scale[a_idx],
            target_scale=cell_scale[b_idx],
        )

    cell_idx = jnp.arange(n_cells, dtype=jnp.int32)
    m2l_grid = jax.vmap(lambda a: jax.vmap(lambda b: m2l_pair(a, b))(cell_idx))(cell_idx)
    local = jnp.sum(jnp.where(far_mask[:, :, None], m2l_grid, 0.0), axis=0)
    _, far_accel = jax.vmap(lambda loc, off, sc: operators.l2p(loc, off, scale=sc))(
        local[cells], rel, cell_scale[cells]
    )

    # Exact symmetric P2P for near cell pairs.
    disp_p = pos[None, :, :] - pos[:, None, :]
    r2_p = jnp.sum(disp_p * disp_p, axis=-1) + softening**2
    p_near = near_mask[cells[:, None], cells[None, :]] & ~jnp.eye(
        pos.shape[0], dtype=jnp.bool_
    )
    near_weight = jnp.where(
        p_near, gravitational_constant * mass[None, :] * (r2_p ** (-1.5)), 0.0
    )
    near_accel = contract("ij,ijd->id", near_weight, disp_p)
    base_accel = far_accel + near_accel

    src_grid = jnp.broadcast_to(cell_idx[:, None], (n_cells, n_cells)).reshape(-1)
    tgt_grid = jnp.broadcast_to(cell_idx[None, :], (n_cells, n_cells)).reshape(-1)
    far_flat = far_mask.reshape(-1)
    if not apply_tco:
        forces = mass[:, None] * base_accel
        net_f = jnp.sum(forces, axis=0)
        net_t = jnp.sum(jnp.cross(pos, forces), axis=0)
        fin = jnp.all(jnp.isfinite(base_accel))
        return MarcelloTCOResult(
            acceleration=base_accel,
            force_correction=jnp.zeros_like(base_accel),
            initial_net_force=net_f,
            corrected_net_force=net_f,
            initial_net_torque=net_t,
            corrected_net_torque=net_t,
            finite=fin,
            successful=fin,
        )
    return apply_marcello_tco_correction(
        pos,
        mass,
        base_accel,
        pair_source_cells=src_grid,
        pair_target_cells=tgt_grid,
        pair_valid=far_flat,
        cell_multipoles=multipoles,
        cell_centers=cell_com,
        cell_scales=cell_scale,
        cell_masses=cell_mass,
        particle_cells=cells,
        expansion=expansion,
        gravitational_constant=gravitational_constant,
        softening=softening,
        enforce_exact_residual_projection=False,
    )


def cubic_spline_density_kernel(
    distance: ArrayLike,
    softening_length: ArrayLike,
    /,
) -> tuple[Array, Array, Array]:
    """3-D M4 cubic-spline SPH density kernel ``(W, dW_dr_over_r, dW_dh)``.

    Compact support ``q = r / h in [0, 2]``, normalized so
    ``int_0^{2h} 4 pi r^2 W(r, h) dr = 1``. Returns ``dW_dr_over_r = (dW/dr)/r``
    which is finite at ``r = 0``.
    """
    r = jnp.asarray(distance)
    dtype = r.dtype
    h = jnp.asarray(softening_length, dtype=dtype)
    q = r / h
    inv_pi = jnp.asarray(1.0 / math.pi, dtype=dtype)
    inv_h3 = inv_pi / (h**3)
    inv_h4 = inv_pi / (h**4)
    inv_h5 = inv_pi / (h**5)

    w_inner = 1.0 - 1.5 * q**2 + 0.75 * q**3
    w_outer = 0.25 * (2.0 - q) ** 3
    w = inv_h3 * jnp.where(q < 1.0, w_inner, jnp.where(q < 2.0, w_outer, 0.0))

    # dW/dr / r: finite at q = 0!
    safe_q = jnp.where(q >= 1.0, q, 1.0)
    dw_over_r_inner = -3.0 + 2.25 * q
    dw_over_r_outer = -0.75 * ((2.0 - safe_q) ** 2) / safe_q
    dw_dr_over_r = inv_h5 * jnp.where(
        q < 1.0, dw_over_r_inner, jnp.where(q < 2.0, dw_over_r_outer, 0.0)
    )

    # dW/dh = -(3 W + r dW/dr) / h = -(3 w + q dw/dq) / (pi h^4).
    dw_dh_inner = -3.0 + 7.5 * q**2 - 4.5 * q**3
    dw_dh_outer = -0.75 * ((2.0 - q) ** 2) * (2.0 - 2.0 * q)
    dw_dh = inv_h4 * jnp.where(q < 1.0, dw_dh_inner, jnp.where(q < 2.0, dw_dh_outer, 0.0))
    return w, dw_dr_over_r, dw_dh


def cubic_spline_softening_kernel(
    distance: ArrayLike,
    softening_length: ArrayLike,
    /,
) -> tuple[Array, Array, Array]:
    """Price & Monaghan (2007) Appendix A cubic-spline softening kernels.

    Returns ``(phi, phi_prime_over_r, dphi_dh)`` for ``q = r / h`` where
    ``phi(r, h) = -1/r`` for ``q >= 2`` and ``phi_prime_over_r = (dphi/dr)/r``
    is finite at ``r = 0``.
    """
    r = jnp.asarray(distance)
    dtype = r.dtype
    h = jnp.asarray(softening_length, dtype=dtype)
    q = r / h
    safe_q1 = jnp.where(q >= 1.0, q, 1.0)
    safe_q2 = jnp.where(q >= 2.0, q, 1.0)

    phi_inner = ((2.0 / 3.0) * q**2 - 0.3 * q**4 + 0.1 * q**5 - 1.4) / h
    phi_outer = (
        (4.0 / 3.0) * safe_q1**2
        - safe_q1**3
        + 0.3 * safe_q1**4
        - (1.0 / 30.0) * safe_q1**5
        - 1.6
        + 1.0 / (15.0 * safe_q1)
    ) / h
    phi_far = -1.0 / (h * safe_q2)
    phi = jnp.where(q < 1.0, phi_inner, jnp.where(q < 2.0, phi_outer, phi_far))

    # (dphi/dr) / r = m_enc(q) / r^3
    f_inner = ((4.0 / 3.0) - 1.2 * q**2 + 0.5 * q**3) / (h**3)
    f_outer = (
        (8.0 / 3.0)
        - 3.0 * safe_q1
        + 1.2 * safe_q1**2
        - (1.0 / 6.0) * safe_q1**3
        - 1.0 / (15.0 * safe_q1**3)
    ) / (h**3)
    f_far = 1.0 / ((h * safe_q2) ** 3)
    phi_prime_over_r = jnp.where(q < 1.0, f_inner, jnp.where(q < 2.0, f_outer, f_far))

    # dphi/dh = -(phi + r * phi') / h (exact, vanishes smoothly for q >= 2)
    dphi_dh_inner = (1.4 - 2.0 * q**2 + 1.5 * q**4 - 0.6 * q**5) / (h**2)
    dphi_dh_outer = (1.6 - 4.0 * q**2 + 4.0 * q**3 - 1.5 * q**4 + 0.2 * q**5) / (h**2)
    dphi_dh = jnp.where(q < 1.0, dphi_dh_inner, jnp.where(q < 2.0, dphi_dh_outer, 0.0))
    return phi, phi_prime_over_r, dphi_dh


def solve_adaptive_softening_lengths(
    positions: ArrayLike,
    masses: ArrayLike,
    /,
    *,
    eta: float = 1.2,
    initial_h: ArrayLike | None = None,
    h_min: float = 1.0e-6,
    h_max: float = 1.0e3,
    max_iterations: int = 30,
    active_mask: ArrayLike | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Solve self-consistent SPH softening lengths ``h_i = eta * (m_i / rho_i)^(1/3)``.

    Uses fixed-iteration damped Newton-Raphson inside ``jax.lax.fori_loop``
    (zero host sync, ``jax.jit``-compatible) and returns
    ``(softening_lengths, density, dh_drho, omega)``.
    """
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    mass = jnp.asarray(masses, dtype=dtype)
    if pos.ndim != 2 or pos.shape[1] != 3 or mass.shape != (pos.shape[0],):
        raise ValueError("Adaptive softening requires (N, 3) positions and (N,) masses.")
    eta_val = float(eta)
    h_lo = float(h_min)
    h_hi = float(h_max)
    iters = int(max_iterations)
    if (
        not math.isfinite(eta_val)
        or eta_val <= 0.0
        or h_lo <= 0.0
        or h_hi <= h_lo
        or iters < 1
    ):
        raise ValueError("Adaptive softening solver parameters are invalid.")
    active = (
        jnp.ones((pos.shape[0],), dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    eff_mass = jnp.where(active, mass, 0.0)
    disp = pos[:, None, :] - pos[None, :, :]
    r_sq = jnp.sum(disp * disp, axis=-1)
    safe_r_sq = jnp.where(r_sq > 0.0, r_sq, 1.0)
    dist = jnp.where(r_sq > 0.0, jnp.sqrt(safe_r_sq), 0.0)
    if initial_h is None:
        # Estimate initial h from nearest neighbor distance.
        eye = jnp.eye(pos.shape[0], dtype=jnp.bool_)
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        nearest = jnp.min(jnp.where(eye | ~active[None, :], inf, dist), axis=1)
        h0 = jnp.where(jnp.isfinite(nearest) & (nearest > 0.0), eta_val * nearest, 1.0)
    else:
        h0 = jnp.asarray(initial_h, dtype=dtype)
    h0 = jnp.clip(h0, h_lo, h_hi)
    eta3 = jnp.asarray(eta_val**3, dtype=dtype)

    def newton_step(_: Array, h_cur: Array) -> Array:
        w, _, dw_dh = cubic_spline_density_kernel(dist, h_cur[:, None])
        rho = contract("ij,j->i", w, eff_mass)
        drho_dh = contract("ij,j->i", dw_dh, eff_mass)
        target_rho = eff_mass * eta3 / (h_cur**3)
        dtarget_dh = -3.0 * target_rho / h_cur
        residual = rho - target_rho
        deriv = drho_dh - dtarget_dh
        safe_deriv = jnp.where(jnp.abs(deriv) > 1.0e-30, deriv, 1.0)
        step = jnp.where(active & (jnp.abs(deriv) > 1.0e-30), -residual / safe_deriv, 0.0)
        # Bound per-iteration relative step to preserve positivity and fast convergence.
        step = jnp.clip(step, -0.5 * h_cur, 0.5 * h_cur)
        return jnp.clip(h_cur + step, h_lo, h_hi)

    h_final = jax.lax.fori_loop(0, iters, newton_step, h0)
    w, _, dw_dh = cubic_spline_density_kernel(dist, h_final[:, None])
    rho = contract("ij,j->i", w, eff_mass)
    drho_dh = contract("ij,j->i", dw_dh, eff_mass)
    safe_rho = jnp.where(rho > 0.0, rho, 1.0)
    dh_drho = jnp.where(active & (rho > 0.0), -h_final / (3.0 * safe_rho), 0.0)
    omega = jnp.where(active, 1.0 - dh_drho * drho_dh, 1.0)
    return h_final, rho, dh_drho, omega


@final
class AdaptiveSofteningGravityResult(StrictModule):
    """Force, potential, energy, and Price-Monaghan grad-h diagnostics."""

    acceleration: Array
    potential: Array
    potential_energy: Array
    zeta: Array
    omega: Array
    softening_lengths: Array
    net_force: Array
    finite: Array
    successful: Array


def price_monaghan_adaptive_softening_force(
    positions: ArrayLike,
    masses: ArrayLike,
    softening_lengths: ArrayLike,
    /,
    *,
    gravitational_constant: float = 1.0,
    dh_drho: ArrayLike | None = None,
    omega: ArrayLike | None = None,
    include_zeta: bool = True,
    include_self_potential: bool = False,
    active_mask: ArrayLike | None = None,
) -> AdaptiveSofteningGravityResult:
    """Evaluate Price & Monaghan (2007) multi-softening + adaptive ``zeta_i`` gravity.

    Computes the symmetric cubic-spline potential
    ``Phi_i = 0.5 * G * sum_{j != i} m_j * (phi(r_ij, h_i) + phi(r_ij, h_j))``,
    symmetric direct force
    ``a_direct_i = 0.5 * G * sum_{j != i} m_j * (phi'(r_ij, h_i) + phi'(r_ij, h_j)) * r_hat_ji``,
    and the variational Price-Monaghan grad-h correction
    ``zeta_i = (d h_i / d rho_i) * sum_j m_j * (d phi(r_ij, h_i) / d h_i)``,
    guaranteeing exact Newton-3 linear/angular momentum conservation and exact
    variational energy conservation ``m_i a_i = -grad_{x_i} Phi_tot``.
    """
    gravity = float(gravitational_constant)
    if not math.isfinite(gravity) or gravity <= 0.0:
        raise ValueError("gravitational_constant must be finite and positive.")
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    mass = jnp.asarray(masses, dtype=dtype)
    h = jnp.asarray(softening_lengths, dtype=dtype)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3).")
    n_particles = pos.shape[0]
    if mass.shape != (n_particles,) or h.shape != (n_particles,):
        raise ValueError("masses and softening_lengths must have shape (N,).")
    active = (
        jnp.ones((n_particles,), dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    if active.shape != (n_particles,):
        raise ValueError("active_mask must have shape (N,).")
    eff_mass = jnp.where(active, mass, 0.0)
    safe_h = jnp.where(active & (h > 0.0), h, 1.0)
    h_valid = jnp.all(~active | (jnp.isfinite(h) & (h > 0.0)))

    # Displacement x_i - x_j: shape (N, N, 3)
    disp_ij = pos[:, None, :] - pos[None, :, :]
    r_sq = jnp.sum(disp_ij * disp_ij, axis=-1)
    safe_r_sq = jnp.where(r_sq > 0.0, r_sq, 1.0)
    dist = jnp.where(r_sq > 0.0, jnp.sqrt(safe_r_sq), 0.0)
    not_self = ~jnp.eye(n_particles, dtype=jnp.bool_)
    pair_mask = active[:, None] & active[None, :] & not_self
    pot_mask = (
        (active[:, None] & active[None, :]) if include_self_potential else pair_mask
    )

    phi_i, f_over_r_i, dphi_dh_i = cubic_spline_softening_kernel(dist, safe_h[:, None])
    phi_j = phi_i.T
    f_over_r_j = f_over_r_i.T

    g_const = jnp.asarray(gravity, dtype=dtype)
    sym_phi = jnp.where(pot_mask, 0.5 * (phi_i + phi_j), 0.0)
    potential = g_const * contract("ij,j->i", sym_phi, eff_mass)
    potential = jnp.where(active, potential, 0.0)
    potential_energy = 0.5 * jnp.sum(eff_mass * potential)

    # Direct attractive acceleration: -0.5 * G * sum_{j!=i} m_j (f_i + f_j) * (x_i - x_j)
    sym_f = jnp.where(pair_mask, 0.5 * (f_over_r_i + f_over_r_j), 0.0)
    direct_weight = -g_const * sym_f * eff_mass[None, :]
    accel_direct = contract("ij,ijd->id", direct_weight, disp_ij)

    w_i, dw_dr_over_r_i, dw_dh_i = cubic_spline_density_kernel(dist, safe_h[:, None])
    if dh_drho is None:
        rho_i = contract("ij,j->i", w_i, eff_mass)
        safe_rho = jnp.where(rho_i > 0.0, rho_i, 1.0)
        dh_drho_arr = jnp.where(active & (rho_i > 0.0), -safe_h / (3.0 * safe_rho), 0.0)
    else:
        dh_drho_arr = jnp.asarray(dh_drho, dtype=dtype)
        if dh_drho_arr.shape != (n_particles,):
            raise ValueError("dh_drho must have shape (N,).")
    if omega is None:
        drho_dh_i = contract("ij,j->i", dw_dh_i, eff_mass)
        omega_arr = jnp.where(active, 1.0 - dh_drho_arr * drho_dh_i, 1.0)
    else:
        omega_arr = jnp.asarray(omega, dtype=dtype)
        if omega_arr.shape != (n_particles,):
            raise ValueError("omega must have shape (N,).")

    dphi_sum = contract("ij,j->i", jnp.where(pot_mask, dphi_dh_i, 0.0), eff_mass)
    zeta = jnp.where(active, dh_drho_arr * dphi_sum, 0.0)

    if include_zeta:
        safe_omega = jnp.where(jnp.abs(omega_arr) > 1.0e-30, omega_arr, 1.0)
        z_over_o = jnp.where(
            active & (jnp.abs(omega_arr) > 1.0e-30), zeta / safe_omega, 0.0
        )
        dw_dr_over_r_j = dw_dr_over_r_i.T
        # grad_{x_i} W(r_ij, h) = (dW/dr / r) * (x_i - x_j)
        zeta_term = (
            z_over_o[:, None] * dw_dr_over_r_i + z_over_o[None, :] * dw_dr_over_r_j
        )
        zeta_weight = (
            -0.5 * g_const * jnp.where(pair_mask, zeta_term, 0.0) * eff_mass[None, :]
        )
        accel_zeta = contract("ij,ijd->id", zeta_weight, disp_ij)
        acceleration = jnp.where(active[:, None], accel_direct + accel_zeta, 0.0)
    else:
        acceleration = jnp.where(active[:, None], accel_direct, 0.0)

    net_force = jnp.sum(eff_mass[:, None] * acceleration, axis=0)
    finite = (
        h_valid
        & jnp.all(jnp.isfinite(acceleration))
        & jnp.all(jnp.isfinite(potential))
        & jnp.isfinite(potential_energy)
        & jnp.all(jnp.isfinite(zeta))
        & jnp.all(jnp.isfinite(omega_arr))
    )
    return AdaptiveSofteningGravityResult(
        acceleration=acceleration,
        potential=potential,
        potential_energy=potential_energy,
        zeta=zeta,
        omega=omega_arr,
        softening_lengths=h,
        net_force=net_force,
        finite=finite,
        successful=finite,
    )


@final
class DriftedMultipoleMoments(StrictModule):
    """Cell multipole moments drifted across a lazy-rebuild substep."""

    masses: Array
    center_of_mass: Array
    dipole: Array
    quadrupole: Array
    multipole_coefficients: Array | None
    displacement: Array
    finite: Array
    successful: Array


def _taylor_shift_cartesian_multipoles(
    coefficients: Array,
    displacement: Array,
    node_scales: Array,
    expansion: CartesianExpansionSpace,
) -> Array:
    """Shift scale-normalized Cartesian multipoles by ``displacement`` (fixed center)."""
    dtype = coefficients.dtype
    norm_shift = displacement / node_scales[..., None]
    output: list[Array] = []
    for alpha in expansion.exponents:
        total = jnp.zeros(coefficients.shape[:-1], dtype=dtype)
        for beta_idx, beta in enumerate(expansion.exponents):
            if all(beta[axis] <= alpha[axis] for axis in range(3)):
                diff = (alpha[0] - beta[0], alpha[1] - beta[1], alpha[2] - beta[2])
                coeff = float(multi_binomial(alpha, beta))
                mono = jnp.ones(coefficients.shape[:-1], dtype=dtype)
                for axis in range(3):
                    mono = mono * (norm_shift[..., axis] ** diff[axis])
                total = (
                    total
                    + jnp.asarray(coeff, dtype=dtype) * mono * coefficients[..., beta_idx]
                )
        output.append(total)
    return jnp.stack(output, axis=-1)


def drift_multipole_moments(
    masses: ArrayLike,
    center_of_mass: ArrayLike,
    com_velocities: ArrayLike,
    dt: ArrayLike,
    /,
    *,
    dipole: ArrayLike | None = None,
    quadrupole: ArrayLike | None = None,
    quadrupole_rate: ArrayLike | None = None,
    quadrupole_second_rate: ArrayLike | None = None,
    shift_center: bool = True,
    expansion: CartesianExpansionSpace | None = None,
    multipole_coefficients: ArrayLike | None = None,
    node_scales: ArrayLike | None = None,
) -> DriftedMultipoleMoments:
    """Drift stored cell centers of mass and multipoles across lazy-rebuild steps.

    Advances ``x_com(t + dt) = x_com(t) + v_com * dt``. When ``shift_center=True``
    (CoM-centered cells), applies optional ballistic internal quadrupole drift
    ``Q + dt * Q_dot + 0.5 * dt**2 * Q_ddot``. When ``shift_center=False``
    (fixed cell expansion centers), shifts dipole ``D' = D + M * dx``,
    applies the exact Steiner parallel-axis shift to traceless quadrupole ``Q``,
    and applies the exact Cartesian Taylor shift to ``multipole_coefficients``
    when provided.
    """
    mass = jnp.asarray(masses)
    dtype = mass.dtype
    com = jnp.asarray(center_of_mass, dtype=dtype)
    vel = jnp.asarray(com_velocities, dtype=dtype)
    dt_val = jnp.asarray(dt, dtype=dtype)
    if com.shape != vel.shape or com.shape[-1] != 3 or mass.shape != com.shape[:-1]:
        raise ValueError("Multipole drift inputs have incompatible shapes.")
    displacement = vel * dt_val
    new_com = com + displacement
    dip = jnp.zeros_like(com) if dipole is None else jnp.asarray(dipole, dtype=dtype)
    quad = (
        jnp.zeros(com.shape[:-1] + (3, 3), dtype=dtype)
        if quadrupole is None
        else jnp.asarray(quadrupole, dtype=dtype)
    )
    if shift_center:
        new_dipole = dip
        new_quad = quad
        if quadrupole_rate is not None:
            new_quad = new_quad + dt_val * jnp.asarray(quadrupole_rate, dtype=dtype)
        if quadrupole_second_rate is not None:
            new_quad = new_quad + 0.5 * (dt_val**2) * jnp.asarray(
                quadrupole_second_rate, dtype=dtype
            )
    else:
        new_dipole = dip + mass[..., None] * displacement
        eye3 = jnp.eye(3, dtype=dtype).reshape((1,) * (com.ndim - 1) + (3, 3))
        d_dot_dx = jnp.sum(dip * displacement, axis=-1)
        dx_sq = jnp.sum(displacement * displacement, axis=-1)
        cross_term = (
            3.0
            * (
                dip[..., :, None] * displacement[..., None, :]
                + displacement[..., :, None] * dip[..., None, :]
            )
            - 2.0 * d_dot_dx[..., None, None] * eye3
        )
        steiner_term = mass[..., None, None] * (
            3.0 * displacement[..., :, None] * displacement[..., None, :]
            - dx_sq[..., None, None] * eye3
        )
        new_quad = quad + cross_term + steiner_term

    drifted_coeffs: Array | None = None
    if multipole_coefficients is not None:
        coeffs = jnp.asarray(multipole_coefficients, dtype=dtype)
        if expansion is None:
            raise ValueError(
                "expansion is required when drifting multipole_coefficients."
            )
        scales = (
            jnp.ones(mass.shape, dtype=dtype)
            if node_scales is None
            else jnp.asarray(node_scales, dtype=dtype)
        )
        drifted_coeffs = (
            coeffs
            if shift_center
            else _taylor_shift_cartesian_multipoles(
                coeffs, displacement, scales, expansion
            )
        )

    finite = (
        jnp.all(jnp.isfinite(new_com))
        & jnp.all(jnp.isfinite(new_dipole))
        & jnp.all(jnp.isfinite(new_quad))
        & (
            jnp.asarray(True)
            if drifted_coeffs is None
            else jnp.all(jnp.isfinite(drifted_coeffs))
        )
    )
    return DriftedMultipoleMoments(
        masses=mass,
        center_of_mass=new_com,
        dipole=new_dipole,
        quadrupole=new_quad,
        multipole_coefficients=drifted_coeffs,
        displacement=displacement,
        finite=finite,
        successful=finite,
    )


def drift_prepared_octree(
    tree: PreparedParticleOctree3D,
    particle_velocities: ArrayLike,
    dt: ArrayLike,
    /,
) -> PreparedParticleOctree3D:
    """Drift particle positions and octree CoM/quadrupole moments without rebuild."""
    vel = jnp.asarray(particle_velocities, dtype=tree.positions.dtype)
    dt_val = jnp.asarray(dt, dtype=tree.positions.dtype)
    if vel.shape != tree.positions.shape:
        raise ValueError("particle_velocities must match tree.positions shape.")
    hierarchy = tree.hierarchy
    sorted_logical = hierarchy.storage_to_logical
    sorted_pos = tree.positions[sorted_logical]
    sorted_vel = vel[sorted_logical]
    sorted_mass = jnp.where(hierarchy.sorted_active, tree.masses[sorted_logical], 0.0)
    node_cap = hierarchy.node_active.size
    safe_leaf = jnp.maximum(hierarchy.sorted_point_leaf_slots, 0)
    node_mom = (
        jnp.zeros((node_cap, 3), dtype=tree.positions.dtype)
        .at[safe_leaf]
        .add(sorted_mass[:, None] * sorted_vel)
    )
    for level in range(tree.depth - 1, -1, -1):
        internal = (
            hierarchy.node_active
            & ~hierarchy.node_is_leaf
            & (hierarchy.node_levels == level)
        )
        children = hierarchy.node_children
        valid = children >= 0
        safe_children = jnp.maximum(children, 0)
        parent_mom = jnp.sum(
            jnp.where(valid[..., None], node_mom[safe_children], 0.0), axis=1
        )
        node_mom = jnp.where(internal[:, None], parent_mom, node_mom)
    safe_mass = jnp.where(tree.leaf_mass > 0.0, tree.leaf_mass, 1.0)
    node_v_com = jnp.where(
        (tree.leaf_mass > 0.0)[:, None], node_mom / safe_mass[:, None], 0.0
    )
    # Leaf-level ballistic quadrupole rate & second rate for internal shear.
    eye3 = jnp.eye(3, dtype=tree.positions.dtype)
    eye3_p = eye3[None, :, :]
    eye3_c = eye3[None, None, :, :]
    rel_x = sorted_pos - tree.leaf_center_of_mass[safe_leaf]
    rel_v = sorted_vel - node_v_com[safe_leaf]
    xv_dot = jnp.sum(rel_x * rel_v, axis=-1)
    vv_dot = jnp.sum(rel_v * rel_v, axis=-1)
    p_qdot = sorted_mass[:, None, None] * (
        3.0
        * (rel_x[:, :, None] * rel_v[:, None, :] + rel_v[:, :, None] * rel_x[:, None, :])
        - 2.0 * xv_dot[:, None, None] * eye3_p
    )
    p_qddot = (
        2.0
        * sorted_mass[:, None, None]
        * (3.0 * (rel_v[:, :, None] * rel_v[:, None, :]) - vv_dot[:, None, None] * eye3_p)
    )
    node_qdot = (
        jnp.zeros((node_cap, 3, 3), dtype=tree.positions.dtype).at[safe_leaf].add(p_qdot)
    )
    node_qddot = (
        jnp.zeros((node_cap, 3, 3), dtype=tree.positions.dtype).at[safe_leaf].add(p_qddot)
    )
    for level in range(tree.depth - 1, -1, -1):
        internal = (
            hierarchy.node_active
            & ~hierarchy.node_is_leaf
            & (hierarchy.node_levels == level)
        )
        children = hierarchy.node_children
        valid = children >= 0
        safe_children = jnp.maximum(children, 0)
        c_mass = jnp.where(valid, tree.leaf_mass[safe_children], 0.0)
        dx = (
            tree.leaf_center_of_mass[safe_children] - tree.leaf_center_of_mass[:, None, :]
        )
        dv = node_v_com[safe_children] - node_v_com[:, None, :]
        dxdv = jnp.sum(dx * dv, axis=-1)
        dvdv = jnp.sum(dv * dv, axis=-1)
        t_qdot = c_mass[..., None, None] * (
            3.0
            * (dx[..., :, None] * dv[..., None, :] + dv[..., :, None] * dx[..., None, :])
            - 2.0 * dxdv[..., None, None] * eye3_c
        )
        t_qddot = (
            2.0
            * c_mass[..., None, None]
            * (
                3.0 * (dv[..., :, None] * dv[..., None, :])
                - dvdv[..., None, None] * eye3_c
            )
        )
        p_dot = jnp.sum(
            jnp.where(valid[..., None, None], node_qdot[safe_children] + t_qdot, 0.0),
            axis=1,
        )
        p_ddot = jnp.sum(
            jnp.where(valid[..., None, None], node_qddot[safe_children] + t_qddot, 0.0),
            axis=1,
        )
        node_qdot = jnp.where(internal[:, None, None], p_dot, node_qdot)
        node_qddot = jnp.where(internal[:, None, None], p_ddot, node_qddot)

    drifted = drift_multipole_moments(
        tree.leaf_mass,
        tree.leaf_center_of_mass,
        node_v_com,
        dt_val,
        quadrupole=tree.leaf_quadrupole,
        quadrupole_rate=node_qdot,
        quadrupole_second_rate=node_qddot,
        shift_center=True,
    )
    new_positions = jnp.where(
        tree.active_mask[:, None], tree.positions + dt_val * vel, tree.positions
    )
    dtype = tree.positions.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    new_sorted_pos = new_positions[sorted_logical]
    p_lo = jnp.where(hierarchy.sorted_active[:, None], new_sorted_pos, inf)
    p_hi = jnp.where(hierarchy.sorted_active[:, None], new_sorted_pos, neg_inf)
    node_lo = jnp.full((node_cap, 3), inf, dtype=dtype).at[safe_leaf].min(p_lo)
    node_hi = jnp.full((node_cap, 3), neg_inf, dtype=dtype).at[safe_leaf].max(p_hi)
    node_has_pts = (
        jnp.zeros((node_cap,), dtype=jnp.bool_).at[safe_leaf].max(hierarchy.sorted_active)
    )
    for level in range(tree.depth - 1, -1, -1):
        internal = (
            hierarchy.node_active
            & ~hierarchy.node_is_leaf
            & (hierarchy.node_levels == level)
        )
        children = hierarchy.node_children
        valid = children >= 0
        safe_children = jnp.maximum(children, 0)
        c_lo = jnp.where(valid[..., None], node_lo[safe_children], inf)
        c_hi = jnp.where(valid[..., None], node_hi[safe_children], neg_inf)
        c_has = jnp.any(valid & node_has_pts[safe_children], axis=1)
        node_lo = jnp.where(internal[:, None], jnp.min(c_lo, axis=1), node_lo)
        node_hi = jnp.where(internal[:, None], jnp.max(c_hi, axis=1), node_hi)
        node_has_pts = jnp.where(internal, c_has, node_has_pts)

    new_centers = jnp.where(
        node_has_pts[:, None],
        tree.leaf_centers + dt_val * node_v_com,
        tree.leaf_centers,
    )
    safe_lo = jnp.where(node_has_pts[:, None], node_lo, new_centers)
    safe_hi = jnp.where(node_has_pts[:, None], node_hi, new_centers)
    needed_hw = jnp.maximum(
        jnp.maximum(safe_hi - new_centers, new_centers - safe_lo), zero
    )
    new_half_size = jnp.where(
        node_has_pts[:, None],
        jnp.maximum(tree.leaf_half_size, needed_hw),
        tree.leaf_half_size,
    )
    new_hierarchy = eqx.tree_at(
        lambda h: (h.node_centers, h.node_half_widths),
        tree.hierarchy,
        (
            new_centers.astype(tree.hierarchy.node_centers.dtype),
            new_half_size.astype(tree.hierarchy.node_half_widths.dtype),
        ),
    )
    return eqx.tree_at(
        lambda t: (
            t.positions,
            t.leaf_center_of_mass,
            t.leaf_quadrupole,
            t.leaf_centers,
            t.leaf_half_size,
            t.hierarchy,
        ),
        tree,
        (
            new_positions,
            drifted.center_of_mass,
            drifted.quadrupole,
            new_centers,
            new_half_size,
            new_hierarchy,
        ),
    )


__all__ = [
    "AdaptiveSofteningGravityResult",
    "BarnesHutGravityPlan",
    "CartesianExpansionSpace",
    "CartesianFMMOperators",
    "CartesianFMMResourceEvidence",
    "DehnenErrorBoundMACPlan",
    "DirectParticleGravityPlan",
    "DistributedParticleLayout",
    "DriftedMultipoleMoments",
    "LaplaceMonopoleFieldResult",
    "MarcelloTCOResult",
    "MeshComplementCalibrationEvidence",
    "MeshComplementCalibrationPlan",
    "NewtonianPairKernel",
    "ParticleGravityEvidence",
    "ParticleOctreePlan3D",
    "PeriodicBarnesHutPlan",
    "PeriodicEwaldEvidence",
    "PeriodicEwaldForcePlan",
    "PeriodicEwaldResult",
    "PreparedParticleOctree3D",
    "PreparedUniformFMMStructure",
    "TreeGravityEvidence",
    "TreeGravityResult",
    "TreePMPlan",
    "TreePMResult",
    "TreePMSplitPolicy",
    "TreePMShortRangeKernel",
    "UniformFMMPlan",
    "UniformFMMStructureTransition",
    "apply_marcello_tco_correction",
    "compute_multipole_powers",
    "compute_node_min_accelerations",
    "cubic_spline_density_kernel",
    "cubic_spline_softening_kernel",
    "dehnen_mac_admissible",
    "drift_multipole_moments",
    "drift_prepared_octree",
    "evaluate_com_cartesian_fmm_tco",
    "evaluate_dehnen_fmm",
    "marcello_tco_pair_force",
    "price_monaghan_adaptive_softening_force",
    "solve_adaptive_softening_lengths",
    "tco_angular_momentum_correction",
]
