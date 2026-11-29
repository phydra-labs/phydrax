#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ._bipartite_neighborhood import BipartiteNeighborhoodState
from ._multiphase import (
    multiphase_interface_interaction,
    MultiphaseInteractionResult,
    MultiphaseWCSPHPlan,
    PhaseDefinition,
)
from ._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._production_boundaries import ContactAnglePlan
from ._smoothing import AbstractSPHSmoothingKernel
from ._wall import PreparedWallParticles


@final
class PhaseInterfaceGeometryState(StrictModule):
    target_color: Array
    source_color: Array
    target_normal: Array
    source_normal: Array
    target_curvature: Array
    source_curvature: Array
    target_delta: Array
    source_delta: Array
    confidence: Array


def _safe_norm(vectors: Array, /) -> Array:
    sq = jnp.sum(vectors * vectors, axis=-1)
    zero = jnp.asarray(0.0, dtype=sq.dtype)
    one = jnp.asarray(1.0, dtype=sq.dtype)
    return jnp.where(sq > zero, jnp.sqrt(jnp.where(sq > zero, sq, one)), zero)


def _unit_vectors(vectors: Array, /) -> Array:
    norm = _safe_norm(vectors)
    zero = jnp.asarray(0.0, dtype=norm.dtype)
    one = jnp.asarray(1.0, dtype=norm.dtype)
    return vectors / jnp.where(norm > zero, norm, one)[:, None]


def _apply_wall_contact_angle(
    positions: Array,
    normals: Array,
    delta: Array,
    wall: PreparedWallParticles,
    contact_angle: ContactAnglePlan,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    box: ParticleBox | None,
    minimum_normal_magnitude: float,
    *,
    flip_normal: bool,
) -> Array:
    displacement = positions[:, None, :] - wall.positions[None, :, :]
    if box is not None:
        displacement = box.minimum_image(displacement)
    distance = _safe_norm(displacement)
    support = kernel.support_radius(smoothing_length)
    valid = distance < support
    weights = jnp.where(valid, kernel.value(distance, smoothing_length), 0.0)
    weighted_volume = weights * wall.volumes[None, :]
    support_sum = jnp.sum(weighted_volume, axis=1)
    raw_wall_normal = jnp.sum(
        weighted_volume[:, :, None] * wall.normals[None, :, :], axis=1
    )
    wall_normal_norm = _safe_norm(raw_wall_normal)
    wall_normal = (
        raw_wall_normal
        / jnp.where(wall_normal_norm > 0.0, wall_normal_norm, 1.0)[:, None]
    )
    near_wall = (
        (support_sum > 0.0)
        & (wall_normal_norm > 0.0)
        & (delta > minimum_normal_magnitude)
    )
    oriented = -normals if flip_normal else normals
    rotated = _unit_vectors(contact_angle.apply(oriented, wall_normal))
    if flip_normal:
        rotated = -rotated
    return jnp.where(near_wall[:, None], rotated, normals)


def _prepare_same_phase_pairs(
    phase: PhaseDefinition,
    positions: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    box: ParticleBox | None,
    /,
) -> tuple[ParticlePairRelation, ParticlePairGeometry, Array, Array]:
    neighborhood = phase.dynamics.neighborhood.build(positions)
    positions_ = neighborhood.require_success(positions)
    pairs = neighborhood.pair_relation
    geometry = particle_pair_geometry(
        positions_,
        pairs,
        box=phase.dynamics.neighborhood.box if box is None else box,
    )
    valid = geometry.valid & (geometry.distance < kernel.support_radius(smoothing_length))
    gradient = kernel.gradient(geometry.displacement, geometry.distance, smoothing_length)
    return pairs, geometry, valid, gradient


def _same_phase_divergence_terms(
    phase: PhaseDefinition,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    valid: Array,
    gradient: Array,
    volumes: Array,
    normals: Array,
    has_normal: Array,
    /,
) -> tuple[Array, Array]:
    left = pairs.left_indices
    right = pairs.right_indices
    radial_dot = -jnp.sum(geometry.displacement * gradient, axis=-1)
    # Same-phase reproducing divergence uses phi_ab = +1: (n_a - n_b) . grad_a W_ab.
    diff_lr = normals[left] - normals[right]
    numer_left = jnp.sum(diff_lr * gradient, axis=-1) * volumes[right]
    # For right particle r: (n_r - n_l) . grad_r W_rl = (-diff_lr) . (-gradient) = +diff_lr . gradient.
    numer_right = jnp.sum(diff_lr * gradient, axis=-1) * volumes[left]
    left_mask = valid & has_normal[right]
    right_mask = valid & has_normal[left]
    accumulation = phase.dynamics.execution.accumulation
    capacity = phase.dynamics.particles.capacity
    numer = scatter_pair_sum(
        pairs,
        jnp.where(left_mask, numer_left, 0.0),
        jnp.where(right_mask, numer_right, 0.0),
        size=capacity,
        accumulation=accumulation,
        valid=valid,
    )
    denom_abs = scatter_pair_sum(
        pairs,
        jnp.where(left_mask, radial_dot * volumes[right], 0.0),
        jnp.where(right_mask, radial_dot * volumes[left], 0.0),
        size=capacity,
        accumulation=accumulation,
        valid=valid,
    )
    return numer, denom_abs


def _same_phase_css_force(
    phase: PhaseDefinition,
    pairs: ParticlePairRelation,
    valid: Array,
    gradient: Array,
    volumes: Array,
    tensor: Array,
    /,
) -> Array:
    """Evaluate strictly conservative same-phase CSS divergence pair exchange."""
    left = pairs.left_indices
    right = pairs.right_indices
    zero = jnp.asarray(0.0, dtype=tensor.dtype)
    pair_vol = volumes[left] ** 2 + volumes[right] ** 2
    pair_tensor = jnp.asarray(0.5, dtype=tensor.dtype) * (tensor[left] + tensor[right])
    pair_force = pair_vol[:, None] * contract("eij,ej->ei", pair_tensor, gradient)
    pair_force = jnp.where(valid[:, None], pair_force, zero)
    return scatter_pair_exchange(
        pairs,
        pair_force,
        size=phase.dynamics.particles.capacity,
        accumulation=phase.dynamics.execution.accumulation,
        valid=valid,
    )


def _corrected_phase_interface_geometry_with_pairs(
    target: PhaseDefinition,
    source: PhaseDefinition,
    relation_state: BipartiteNeighborhoodState,
    target_state: ArrayLike,
    source_state: ArrayLike,
    /,
    *,
    box: ParticleBox | None = None,
    contact_angle: ContactAnglePlan | None = None,
    wall: PreparedWallParticles | None = None,
    minimum_normal_magnitude: float = 1e-6,
) -> tuple[
    PhaseInterfaceGeometryState,
    tuple[ParticlePairRelation, ParticlePairGeometry, Array, Array],
    tuple[ParticlePairRelation, ParticlePairGeometry, Array, Array],
]:
    tq, _, trho = target.dynamics.state_layout.unpack(target_state)
    sq, _, srho = source.dynamics.state_layout.unpack(source_state)
    if trho is None or srho is None:
        raise ValueError("Multiphase WCSPH requires continuity-density phases.")
    relation = relation_state.relation
    ti = relation.target_indices
    sj = relation.source_indices
    displacement = tq[ti] - sq[sj]
    if box is not None:
        displacement = box.minimum_image(displacement)
    distance = _safe_norm(displacement)
    h = 0.5 * (
        target.dynamics.method.smoothing_length + source.dynamics.method.smoothing_length
    )
    kernel = target.dynamics.method.kernel
    valid = relation.valid & (distance < kernel.support_radius(h))
    gradient = kernel.gradient(displacement, distance, h)
    target_volume = target.dynamics.particles.safe_masses / trho
    source_volume = source.dynamics.particles.safe_masses / srho
    target_gradient = (
        jnp.zeros_like(tq)
        .at[ti]
        .add(jnp.where(valid[:, None], source_volume[sj, None] * gradient, 0.0))
    )
    source_gradient = (
        jnp.zeros_like(sq)
        .at[sj]
        .add(jnp.where(valid[:, None], target_volume[ti, None] * gradient, 0.0))
    )
    target_delta = _safe_norm(target_gradient)
    source_delta = _safe_norm(source_gradient)
    target_normal = (
        target_gradient / jnp.where(target_delta > 0.0, target_delta, 1.0)[:, None]
    )
    source_normal = (
        -source_gradient / jnp.where(source_delta > 0.0, source_delta, 1.0)[:, None]
    )
    if contact_angle is not None and wall is not None:
        target_normal = _apply_wall_contact_angle(
            tq,
            target_normal,
            target_delta,
            wall,
            contact_angle,
            kernel,
            h,
            box,
            minimum_normal_magnitude,
            flip_normal=False,
        )
        source_normal = _apply_wall_contact_angle(
            sq,
            source_normal,
            source_delta,
            wall,
            contact_angle,
            kernel,
            h,
            box,
            minimum_normal_magnitude,
            flip_normal=True,
        )
    target_has_normal = target_delta > minimum_normal_magnitude
    source_has_normal = source_delta > minimum_normal_magnitude
    # Adami (2010) reproducing-divergence curvature combining same-phase (phi=+1)
    # and opposite-phase (phi=-1, since source_normal opposes target_normal) pairs.
    target_same = _prepare_same_phase_pairs(target, tq, kernel, h, box)
    source_same = _prepare_same_phase_pairs(source, sq, kernel, h, box)
    target_same_numer, target_same_denom = _same_phase_divergence_terms(
        target, *target_same, target_volume, target_normal, target_has_normal
    )
    source_same_numer, source_same_denom = _same_phase_divergence_terms(
        source, *source_same, source_volume, source_normal, source_has_normal
    )
    cross_sum_normal = target_normal[ti] + source_normal[sj]
    cross_normal_dot = jnp.sum(cross_sum_normal * gradient, axis=-1)
    cross_radial_dot = -jnp.sum(displacement * gradient, axis=-1)
    target_cross_valid = valid & source_has_normal[sj]
    source_cross_valid = valid & target_has_normal[ti]
    target_numer = target_same_numer.at[ti].add(
        jnp.where(target_cross_valid, cross_normal_dot * source_volume[sj], 0.0)
    )
    target_denom_abs = target_same_denom.at[ti].add(
        jnp.where(target_cross_valid, cross_radial_dot * source_volume[sj], 0.0)
    )
    # For source s, grad_s W_st = -grad_t W_ts, so (n_s + n_t) . grad_s W_st = -cross_normal_dot.
    source_numer = source_same_numer.at[sj].add(
        jnp.where(source_cross_valid, -cross_normal_dot * target_volume[ti], 0.0)
    )
    source_denom_abs = source_same_denom.at[sj].add(
        jnp.where(source_cross_valid, cross_radial_dot * target_volume[ti], 0.0)
    )
    dimension = jnp.asarray(tq.shape[-1], dtype=tq.dtype)
    eps = jnp.asarray(1e-12, dtype=tq.dtype)
    target_curvature = jnp.where(
        target_has_normal & (target_denom_abs > eps),
        dimension * (-target_numer) / jnp.maximum(target_denom_abs, eps),
        0.0,
    )
    source_curvature = jnp.where(
        source_has_normal & (source_denom_abs > eps),
        dimension * (-source_numer) / jnp.maximum(source_denom_abs, eps),
        0.0,
    )
    target_color = jnp.clip(target_delta * h, 0.0, 1.0)
    source_color = jnp.clip(source_delta * h, 0.0, 1.0)
    confidence = jnp.minimum(
        jnp.max(target_color, initial=0.0), jnp.max(source_color, initial=0.0)
    )
    state = PhaseInterfaceGeometryState(
        target_color,
        source_color,
        target_normal,
        source_normal,
        target_curvature,
        source_curvature,
        target_delta,
        source_delta,
        confidence,
    )
    return state, target_same, source_same


def corrected_phase_interface_geometry(
    target: PhaseDefinition,
    source: PhaseDefinition,
    relation_state: BipartiteNeighborhoodState,
    target_state: ArrayLike,
    source_state: ArrayLike,
    /,
    *,
    box: ParticleBox | None = None,
    contact_angle: ContactAnglePlan | None = None,
    wall: PreparedWallParticles | None = None,
    minimum_normal_magnitude: float = 1e-6,
) -> PhaseInterfaceGeometryState:
    state, _, _ = _corrected_phase_interface_geometry_with_pairs(
        target,
        source,
        relation_state,
        target_state,
        source_state,
        box=box,
        contact_angle=contact_angle,
        wall=wall,
        minimum_normal_magnitude=minimum_normal_magnitude,
    )
    return state


@final
class ContinuumSurfaceStressPlan(StrictModule, NonTrainableState):
    surface_tension: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, surface_tension: float, /) -> None:
        tension = float(surface_tension)
        if tension < 0.0 or not np.isfinite(tension):
            raise ValueError("surface_tension must be finite and non-negative.")
        self.surface_tension = tension
        self.plan_id = canonical_fingerprint(
            {"kind": "continuum-surface-stress", "surface_tension": tension}
        )


@final
class BalancedInterfaceForcePlan(StrictModule, NonTrainableState):
    pressure_plan: MultiphaseWCSPHPlan
    surface_stress: ContinuumSurfaceStressPlan
    contact_angle: ContactAnglePlan | None
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        pressure_plan: MultiphaseWCSPHPlan,
        surface_stress: ContinuumSurfaceStressPlan,
        /,
        *,
        contact_angle: ContactAnglePlan | None = None,
    ) -> None:
        self.pressure_plan = pressure_plan
        self.surface_stress = surface_stress
        self.contact_angle = contact_angle
        self.plan_id = canonical_fingerprint(
            {
                "kind": "balanced-interface-force",
                "pressure": pressure_plan.plan_id,
                "surface_stress": surface_stress.plan_id,
                "contact_angle": None if contact_angle is None else contact_angle.plan_id,
            }
        )


@final
class BalancedInterfaceResult(StrictModule):
    base: MultiphaseInteractionResult
    target_surface_force: Array
    source_surface_force: Array
    total_action_reaction_defect: Array
    surface_power: Array


def balanced_interface_force(
    plan: BalancedInterfaceForcePlan,
    target: PhaseDefinition,
    source: PhaseDefinition,
    relation_state: BipartiteNeighborhoodState,
    target_state: ArrayLike,
    source_state: ArrayLike,
    /,
    *,
    box: ParticleBox | None = None,
    wall: PreparedWallParticles | None = None,
) -> BalancedInterfaceResult:
    base = multiphase_interface_interaction(
        plan.pressure_plan,
        target,
        source,
        relation_state,
        target_state,
        source_state,
        box=box,
    )
    geometry, target_same, source_same = _corrected_phase_interface_geometry_with_pairs(
        target,
        source,
        relation_state,
        target_state,
        source_state,
        box=box,
        contact_angle=plan.contact_angle,
        wall=wall,
    )
    tq, tv, trho = target.dynamics.state_layout.unpack(target_state)
    sq, sv, srho = source.dynamics.state_layout.unpack(source_state)
    if trho is None or srho is None:
        raise ValueError("Multiphase WCSPH requires continuity-density phases.")
    relation = relation_state.relation
    ti = relation.target_indices
    sj = relation.source_indices
    displacement = tq[ti] - sq[sj]
    if box is not None:
        displacement = box.minimum_image(displacement)
    distance = _safe_norm(displacement)
    h = 0.5 * (
        target.dynamics.method.smoothing_length + source.dynamics.method.smoothing_length
    )
    kernel = target.dynamics.method.kernel
    valid = relation.valid & (distance < kernel.support_radius(h))
    gradient = kernel.gradient(displacement, distance, h)
    target_volume = target.dynamics.particles.safe_masses / trho
    source_volume = source.dynamics.particles.safe_masses / srho
    dimension = tq.shape[-1]
    identity = jnp.eye(dimension, dtype=tq.dtype)[None, :, :]
    target_tensor = (
        plan.surface_stress.surface_tension
        * (
            identity
            - contract("ni,nj->nij", geometry.target_normal, geometry.target_normal)
        )
        * geometry.target_delta[:, None, None]
    )
    source_tensor = (
        plan.surface_stress.surface_tension
        * (
            identity
            - contract("ni,nj->nij", geometry.source_normal, geometry.source_normal)
        )
        * geometry.source_delta[:, None, None]
    )
    pair_volume_factor = target_volume[ti] ** 2 + source_volume[sj] ** 2
    pair_tensor = 0.5 * (target_tensor[ti] + source_tensor[sj])
    pair_force = pair_volume_factor[:, None] * contract(
        "eij,ej->ei", pair_tensor, gradient
    )
    pair_force = jnp.where(valid[:, None], pair_force, 0.0)
    target_pairs, _, target_valid, target_grad = target_same
    source_pairs, _, source_valid, source_grad = source_same
    target_same_force = _same_phase_css_force(
        target, target_pairs, target_valid, target_grad, target_volume, target_tensor
    )
    source_same_force = _same_phase_css_force(
        source, source_pairs, source_valid, source_grad, source_volume, source_tensor
    )
    target_force = jnp.zeros_like(tq).at[ti].add(pair_force) + target_same_force
    source_force = jnp.zeros_like(sq).at[sj].add(-pair_force) + source_same_force
    defect = jnp.sum(target_force, axis=0) + jnp.sum(source_force, axis=0)
    power = jnp.sum(target_force * tv) + jnp.sum(source_force * sv)
    return BalancedInterfaceResult(base, target_force, source_force, defect, power)


__all__ = [
    "BalancedInterfaceForcePlan",
    "BalancedInterfaceResult",
    "ContinuumSurfaceStressPlan",
    "PhaseInterfaceGeometryState",
    "balanced_interface_force",
    "corrected_phase_interface_geometry",
]
