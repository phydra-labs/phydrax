#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from typing import final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...nonlinear import LocalRootPlan
from ...typing import checked, parse
from ._dem_cohesion import (
    AbstractDEMCohesionPlan,
    BagheriCapillaryBridgePlan,
    CompositeDEMCohesionPlan,
    DEMCohesionComponentHistory,
)


DEMBarrierGeometryPolicy: TypeAlias = Literal["planar", "isotropic_curvature"]
DEMBarrierCapillaryLaw: TypeAlias = Literal["linear", "bagheri"]


class DEMBarrierCapillaryPlan(StrictModule, NonTrainableState):
    """Certified sphere-surface capillary binding and liquid endpoint split."""

    barrier_id: str = eqx.field(static=True)
    geometry_policy: DEMBarrierGeometryPolicy = eqx.field(static=True)
    law: DEMBarrierCapillaryLaw = eqx.field(static=True)
    particle_liquid_fraction: float = eqx.field(static=True)
    initial_barrier_film_volume: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        barrier_id: str,
        *,
        geometry_policy: DEMBarrierGeometryPolicy,
        particle_liquid_fraction: float,
        initial_barrier_film_volume: float,
        law: DEMBarrierCapillaryLaw = "bagheri",
    ) -> None:
        identifier = str(barrier_id)
        if not identifier:
            raise ValueError("barrier_id must be nonempty.")
        geometry_policy = parse(
            geometry_policy, DEMBarrierGeometryPolicy, "geometry_policy"
        )
        law = parse(law, DEMBarrierCapillaryLaw, "law")
        fraction = float(particle_liquid_fraction)
        reservoir = float(initial_barrier_film_volume)
        if not np.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
            raise ValueError("particle_liquid_fraction must lie in [0, 1].")
        if not np.isfinite(reservoir) or reservoir < 0.0:
            raise ValueError(
                "initial_barrier_film_volume must be finite and nonnegative."
            )
        self.barrier_id = identifier
        self.geometry_policy = geometry_policy
        self.law = law
        self.particle_liquid_fraction = fraction
        self.initial_barrier_film_volume = reservoir
        self.plan_id = canonical_fingerprint(
            {
                "kind": "dem-barrier-capillary",
                "barrier_id": identifier,
                "geometry_policy": geometry_policy,
                "law": law,
                "particle_fraction": fraction,
                "initial_reservoir": reservoir,
            }
        )

    def effective_radius(
        self,
        particle_radius: ArrayLike,
        wall_curvature: ArrayLike,
        isotropy_defect: ArrayLike,
        curvature_valid: ArrayLike,
        /,
        *,
        tolerance: float = 1.0e-12,
    ) -> tuple[Array, Array, Array]:
        radius = jnp.asarray(particle_radius)
        curvature = jnp.asarray(wall_curvature, dtype=radius.dtype)
        defect = jnp.asarray(isotropy_defect, dtype=radius.dtype)
        certified = jnp.asarray(curvature_valid, dtype=jnp.bool_)
        if curvature.shape != radius.shape or defect.shape != radius.shape:
            raise ValueError("Barrier curvature arrays must match particle radii.")
        if self.geometry_policy == "planar":
            certified = certified & (jnp.abs(curvature) <= tolerance)
            curvature = jnp.zeros_like(curvature)
        else:
            certified = certified & (defect <= tolerance)
        denominator = 1.0 / radius + curvature
        valid = (
            certified
            & jnp.isfinite(radius)
            & (radius > 0.0)
            & jnp.isfinite(denominator)
            & (denominator > tolerance)
        )
        effective = jnp.where(valid, 1.0 / denominator, 0.0)
        margin = jnp.minimum(denominator, tolerance - defect)
        if self.geometry_policy == "planar":
            margin = jnp.minimum(denominator, tolerance - jnp.abs(curvature))
        return effective, margin, valid


class DEMBarrierLiquidAllocation(StrictModule):
    bridge_volume: Array
    particle_withdrawal: Array
    barrier_withdrawal: Array
    film_volume: Array
    barrier_reservoir_volume: Array
    successful: Array


class DEMBarrierLiquidEvaluation(StrictModule):
    allocated_bridge_volume: Array
    released_bridge_volume: Array
    evaporated_bridge_volume: Array
    evaporated_ruptures: Array
    bridge_volume: Array
    particle_return: Array
    barrier_return: Array
    next_state: DEMLiquidState
    successful: Array


class DEMLiquidState(StrictModule):
    film_volume: Array
    barrier_reservoir_volume: Array
    cumulative_evaporated_volume: Array
    initial_total_volume: Array
    balance_residual: Array
    successful: Array


class DEMLiquidAllocation(StrictModule):
    bridge_volume: Array
    film_volume: Array
    successful: Array


class DEMLiquidEvaluation(StrictModule):
    allocated_bridge_volume: Array
    released_bridge_volume: Array
    evaporated_bridge_volume: Array
    evaporated_ruptures: Array
    bridge_volume: Array
    next_state: DEMLiquidState
    successful: Array


class ConservedLiquidBridgeProcessPlan(StrictModule, NonTrainableState):
    initial_film_volume: Array
    barrier_capillaries: tuple[DEMBarrierCapillaryPlan, ...]
    evaporation_flux: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        initial_film_volume: ArrayLike,
        /,
        *,
        barrier_capillaries: Sequence[DEMBarrierCapillaryPlan] = (),
        evaporation_flux: float = 0.0,
        plan_id: str | None = None,
    ) -> None:
        initial = np.asarray(initial_film_volume)
        flux = float(evaporation_flux)
        if initial.ndim not in (0, 1):
            raise ValueError(
                "initial_film_volume must be scalar or particle-capacity shaped."
            )
        if np.any(~np.isfinite(initial)) or np.any(initial < 0.0):
            raise ValueError("initial_film_volume must be finite and nonnegative.")
        if not np.isfinite(flux) or flux < 0.0:
            raise ValueError("evaporation_flux must be finite and nonnegative.")
        barriers = tuple(barrier_capillaries)
        if any(not isinstance(value, DEMBarrierCapillaryPlan) for value in barriers):
            raise TypeError(
                "barrier_capillaries must contain DEMBarrierCapillaryPlan values."
            )
        barrier_ids = tuple(value.barrier_id for value in barriers)
        if len(set(barrier_ids)) != len(barrier_ids):
            raise ValueError("Barrier capillary IDs must be unique.")
        generated = canonical_fingerprint(
            {
                "kind": "conserved-liquid-bridge-process",
                "initial_film_volume": array_tree_fingerprint(initial),
                "evaporation_flux": flux,
                "barrier_capillaries": [value.plan_id for value in barriers],
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.initial_film_volume = jnp.asarray(initial)
        self.barrier_capillaries = barriers
        self.evaporation_flux = flux
        self.plan_id = identifier

    def initialize(
        self, capacity: int, dtype: DTypeLike, active_mask: ArrayLike, /
    ) -> DEMLiquidState:
        count = int(capacity)
        active = jnp.asarray(active_mask, dtype=jnp.bool_)
        if active.shape != (count,):
            raise ValueError("Liquid active mask must have particle-capacity shape.")
        if self.initial_film_volume.ndim == 0:
            film = jnp.full((count,), self.initial_film_volume, dtype=dtype)
        elif self.initial_film_volume.shape == (count,):
            film = self.initial_film_volume.astype(dtype)
        else:
            raise ValueError("initial_film_volume does not match particle capacity.")
        film = jnp.where(active, film, 0.0)
        zero = jnp.zeros((), dtype=dtype)
        reservoirs = jnp.asarray(
            tuple(
                value.initial_barrier_film_volume for value in self.barrier_capillaries
            ),
            dtype=dtype,
        )
        total = jnp.sum(film) + jnp.sum(reservoirs)
        return DEMLiquidState(film, reservoirs, zero, total, zero, jnp.asarray(True))

    @checked
    def allocate(
        self,
        state: DEMLiquidState,
        left: Array,
        right: Array,
        requested_volume: Array,
        minimum_volume: Array,
        birth_candidates: Array,
        particle_capacity: int,
        /,
    ) -> DEMLiquidAllocation:
        request = jnp.where(birth_candidates, requested_volume, 0.0)
        half_request = 0.5 * request
        requested_by_particle = (
            jnp.zeros((particle_capacity,), dtype=request.dtype)
            .at[left]
            .add(half_request)
        )
        requested_by_particle = requested_by_particle.at[right].add(half_request)
        scale = jnp.where(
            requested_by_particle > 0.0,
            jnp.minimum(state.film_volume / requested_by_particle, 1.0),
            1.0,
        )
        allocated = request * jnp.minimum(scale[left], scale[right])
        allocated = jnp.where(allocated >= minimum_volume, allocated, 0.0)
        contribution = 0.5 * allocated
        withdrawal = (
            jnp.zeros((particle_capacity,), dtype=request.dtype)
            .at[left]
            .add(contribution)
        )
        withdrawal = withdrawal.at[right].add(contribution)
        film = state.film_volume - withdrawal
        tolerance = (
            64.0
            * jnp.finfo(film.dtype).eps
            * jnp.maximum(jnp.max(state.film_volume, initial=0.0), 1.0)
        )
        successful = (
            state.successful
            & jnp.all(jnp.isfinite(allocated))
            & jnp.all(jnp.isfinite(film))
            & jnp.all(film >= -tolerance)
        )
        return DEMLiquidAllocation(allocated, jnp.maximum(film, 0.0), successful)

    @checked
    def advance(
        self,
        state: DEMLiquidState,
        allocation: DEMLiquidAllocation,
        component: DEMCohesionComponentHistory,
        left: Array,
        right: Array,
        released_volume: Array,
        surface_area: Array,
        minimum_volume: Array,
        step_size: ArrayLike,
        particle_capacity: int,
        /,
        *,
        additional_bridge_volume: ArrayLike = 0.0,
    ) -> tuple[DEMCohesionComponentHistory, DEMLiquidEvaluation]:
        release = jnp.where(released_volume > 0.0, released_volume, 0.0)
        returned = (
            jnp.zeros((particle_capacity,), dtype=release.dtype)
            .at[left]
            .add(0.5 * release)
        )
        returned = returned.at[right].add(0.5 * release)
        film = allocation.film_volume + returned
        dt = jnp.maximum(jnp.asarray(step_size, dtype=release.dtype), 0.0)
        raw_loss = self.evaporation_flux * surface_area * dt
        loss = jnp.where(
            component.active,
            jnp.minimum(raw_loss, component.bridge_volume),
            0.0,
        )
        remaining = component.bridge_volume - loss
        evaporated_rupture = (
            component.active & (remaining < minimum_volume) & (loss > 0.0)
        )
        loss = jnp.where(evaporated_rupture, component.bridge_volume, loss)
        remaining = jnp.where(evaporated_rupture, 0.0, remaining)
        active = component.active & ~evaporated_rupture
        next_component = DEMCohesionComponentHistory(
            active,
            jnp.where(active, remaining, 0.0),
            component.previous_gap,
            jnp.where(active, component.birth_step, -1),
        )
        cumulative_evaporated = state.cumulative_evaporated_volume + jnp.sum(loss)
        bridge_total = jnp.sum(next_component.bridge_volume)
        total = (
            jnp.sum(film)
            + jnp.sum(state.barrier_reservoir_volume)
            + bridge_total
            + jnp.sum(jnp.asarray(additional_bridge_volume, dtype=film.dtype))
            + cumulative_evaporated
        )
        residual = total - state.initial_total_volume
        scale = jnp.maximum(state.initial_total_volume, 1.0)
        tolerance = 128.0 * jnp.finfo(film.dtype).eps * scale
        successful = (
            state.successful
            & allocation.successful
            & jnp.all(jnp.isfinite(film))
            & jnp.all(jnp.isfinite(next_component.bridge_volume))
            & jnp.all(film >= 0.0)
            & jnp.all(next_component.bridge_volume >= 0.0)
            & jnp.isfinite(residual)
            & (jnp.abs(residual) <= tolerance)
        )
        next_state = DEMLiquidState(
            film,
            state.barrier_reservoir_volume,
            cumulative_evaporated,
            state.initial_total_volume,
            residual,
            successful,
        )
        evaluation = DEMLiquidEvaluation(
            allocation.bridge_volume,
            release,
            loss,
            evaporated_rupture,
            next_component.bridge_volume,
            next_state,
            successful,
        )
        return next_component, evaluation

    @checked
    def allocate_barriers(
        self,
        state: DEMLiquidState,
        particle_indices: Array,
        barrier_indices: Array,
        requested_volume: Array,
        minimum_volume: Array,
        birth_candidates: Array,
        particle_capacity: int,
        /,
    ) -> DEMBarrierLiquidAllocation:
        """Allocate simultaneous particle-wall births without ordering bias."""

        width = requested_volume.shape[0]
        expected = (width,)
        if (
            particle_indices.shape != expected
            or barrier_indices.shape != expected
            or minimum_volume.shape != expected
            or birth_candidates.shape != expected
        ):
            raise ValueError("Barrier liquid route arrays must share one shape.")
        if state.barrier_reservoir_volume.shape != (len(self.barrier_capillaries),):
            raise ValueError("Liquid state has the wrong barrier reservoir shape.")
        fractions = jnp.asarray(
            tuple(value.particle_liquid_fraction for value in self.barrier_capillaries),
            dtype=requested_volume.dtype,
        )
        safe_barrier = jnp.maximum(barrier_indices, 0)
        safe_particle = jnp.maximum(particle_indices, 0)
        route_valid = (
            birth_candidates
            & (particle_indices >= 0)
            & (particle_indices < particle_capacity)
            & (barrier_indices >= 0)
            & (barrier_indices < len(self.barrier_capillaries))
        )
        request = jnp.where(route_valid, requested_volume, 0.0)
        particle_share = request * fractions[safe_barrier]
        barrier_share = request - particle_share
        particle_demand = (
            jnp.zeros((particle_capacity,), dtype=request.dtype)
            .at[safe_particle]
            .add(particle_share)
        )
        barrier_demand = (
            jnp.zeros((len(self.barrier_capillaries),), dtype=request.dtype)
            .at[safe_barrier]
            .add(barrier_share)
        )
        particle_scale = jnp.where(
            particle_demand > 0.0,
            jnp.minimum(state.film_volume / particle_demand, 1.0),
            1.0,
        )
        barrier_scale = jnp.where(
            barrier_demand > 0.0,
            jnp.minimum(
                state.barrier_reservoir_volume / barrier_demand,
                1.0,
            ),
            1.0,
        )
        allocation_scale = jnp.minimum(
            particle_scale[safe_particle], barrier_scale[safe_barrier]
        )
        allocated = request * allocation_scale
        allocated = jnp.where(allocated >= minimum_volume, allocated, 0.0)
        allocated_particle = allocated * fractions[safe_barrier]
        allocated_barrier = allocated - allocated_particle
        particle_withdrawal = (
            jnp.zeros((particle_capacity,), dtype=request.dtype)
            .at[safe_particle]
            .add(allocated_particle)
        )
        barrier_withdrawal = (
            jnp.zeros((len(self.barrier_capillaries),), dtype=request.dtype)
            .at[safe_barrier]
            .add(allocated_barrier)
        )
        film = state.film_volume - particle_withdrawal
        reservoir = state.barrier_reservoir_volume - barrier_withdrawal
        tolerance = (
            128.0
            * jnp.finfo(request.dtype).eps
            * jnp.maximum(state.initial_total_volume, 1.0)
        )
        successful = (
            state.successful
            & jnp.all(jnp.isfinite(allocated))
            & jnp.all(jnp.isfinite(film))
            & jnp.all(jnp.isfinite(reservoir))
            & jnp.all(film >= -tolerance)
            & jnp.all(reservoir >= -tolerance)
        )
        return DEMBarrierLiquidAllocation(
            allocated,
            particle_withdrawal,
            barrier_withdrawal,
            jnp.maximum(film, 0.0),
            jnp.maximum(reservoir, 0.0),
            successful,
        )

    @checked
    def advance_barriers(
        self,
        state: DEMLiquidState,
        allocation: DEMBarrierLiquidAllocation,
        particle_indices: Array,
        barrier_indices: Array,
        bridge_volume: Array,
        released_volume: Array,
        surface_area: Array,
        minimum_volume: Array,
        step_size: ArrayLike,
        particle_capacity: int,
        /,
        *,
        other_bridge_volume: ArrayLike = 0.0,
    ) -> DEMBarrierLiquidEvaluation:
        """Commit returns/evaporation and certify the full liquid inventory."""

        width = bridge_volume.shape[0]
        expected = (width,)
        if (
            particle_indices.shape != expected
            or barrier_indices.shape != expected
            or released_volume.shape != expected
            or surface_area.shape != expected
            or minimum_volume.shape != expected
        ):
            raise ValueError("Barrier liquid evaluation arrays must share one shape.")
        safe_particle = jnp.maximum(particle_indices, 0)
        safe_barrier = jnp.maximum(barrier_indices, 0)
        fractions = jnp.asarray(
            tuple(value.particle_liquid_fraction for value in self.barrier_capillaries),
            dtype=bridge_volume.dtype,
        )
        release = jnp.maximum(released_volume, 0.0)
        particle_return_route = release * fractions[safe_barrier]
        barrier_return_route = release - particle_return_route
        particle_return = (
            jnp.zeros((particle_capacity,), dtype=bridge_volume.dtype)
            .at[safe_particle]
            .add(particle_return_route)
        )
        barrier_return = (
            jnp.zeros((len(self.barrier_capillaries),), dtype=bridge_volume.dtype)
            .at[safe_barrier]
            .add(barrier_return_route)
        )
        film = allocation.film_volume + particle_return
        reservoir = allocation.barrier_reservoir_volume + barrier_return
        dt = jnp.maximum(jnp.asarray(step_size, dtype=bridge_volume.dtype), 0.0)
        loss = jnp.minimum(
            self.evaporation_flux * surface_area * dt,
            jnp.maximum(bridge_volume, 0.0),
        )
        remaining = jnp.maximum(bridge_volume - loss, 0.0)
        evaporated_ruptures = (remaining < minimum_volume) & (loss > 0.0)
        loss = jnp.where(evaporated_ruptures, bridge_volume, loss)
        remaining = jnp.where(evaporated_ruptures, 0.0, remaining)
        cumulative = state.cumulative_evaporated_volume + jnp.sum(loss)
        total = (
            jnp.sum(film)
            + jnp.sum(reservoir)
            + jnp.sum(remaining)
            + jnp.sum(jnp.asarray(other_bridge_volume))
            + cumulative
        )
        residual = total - state.initial_total_volume
        tolerance = (
            256.0
            * jnp.finfo(bridge_volume.dtype).eps
            * jnp.maximum(state.initial_total_volume, 1.0)
        )
        successful = (
            state.successful
            & allocation.successful
            & jnp.all(jnp.isfinite(film))
            & jnp.all(jnp.isfinite(reservoir))
            & jnp.all(jnp.isfinite(remaining))
            & jnp.all(film >= 0.0)
            & jnp.all(reservoir >= 0.0)
            & jnp.all(remaining >= 0.0)
            & jnp.isfinite(residual)
            & (jnp.abs(residual) <= tolerance)
        )
        next_state = DEMLiquidState(
            film,
            reservoir,
            cumulative,
            state.initial_total_volume,
            residual,
            successful,
        )
        return DEMBarrierLiquidEvaluation(
            allocation.bridge_volume,
            release,
            loss,
            evaporated_ruptures,
            remaining,
            particle_return,
            barrier_return,
            next_state,
            successful,
        )


def conserved_bagheri_component(
    cohesion: AbstractDEMCohesionPlan | None, /
) -> tuple[BagheriCapillaryBridgePlan, int]:
    if isinstance(cohesion, BagheriCapillaryBridgePlan):
        if not cohesion.conserve_liquid:
            raise ValueError("Liquid process requires conserve_liquid=True.")
        return cohesion, 0
    if isinstance(cohesion, CompositeDEMCohesionPlan):
        matches = tuple(
            (component, index)
            for index, component in enumerate(cohesion.components)
            if isinstance(component, BagheriCapillaryBridgePlan)
            and component.conserve_liquid
        )
        if len(matches) != 1:
            raise ValueError(
                "Liquid process requires exactly one conserved Bagheri component."
            )
        return matches[0]
    raise ValueError("Liquid process requires a conserved Bagheri cohesion law.")


# ---------------------------------------------------------------------------
# Implicit Log-Gap Lubrication (Normal theta-method + Tangential/Rolling)
# ---------------------------------------------------------------------------


def _solve_log_gap_step(
    root_plan: LocalRootPlan,
    u_0: Array,
    alpha: Array,
    rhs: Array,
    /,
) -> Array:
    """Solve ``u_0 * expm1(delta_d) + alpha * delta_d = rhs`` for ``delta_d``.

    Because ``G(delta_d)`` is strictly increasing and strictly convex on all of
    ``R`` with ``G'(delta_d) >= alpha > 0``, starting Newton at an upper bound
    ``x_0 >= x*`` guarantees monotonic global quadratic convergence without
    overflow or sign flip.
    """
    pos_rhs = jnp.maximum(rhs, 0.0)
    safe_u0 = jnp.maximum(u_0, jnp.finfo(u_0.dtype).tiny)
    safe_alpha = jnp.maximum(alpha, jnp.finfo(alpha.dtype).tiny)
    upper_pos = jnp.minimum(jnp.log1p(pos_rhs / safe_u0), pos_rhs / safe_alpha)
    guess = jnp.where(rhs > 0.0, upper_pos, 0.0)

    def solve_one(u_val: Array, a_val: Array, r_val: Array, x_init: Array) -> Array:
        def residual(delta_d: Array) -> Array:
            clipped = jnp.clip(delta_d, -500.0, 500.0)
            return u_val * jnp.expm1(clipped) + a_val * delta_d - r_val

        return root_plan.solve(residual, x_init)

    flat_u = u_0.reshape((-1,))
    flat_a = alpha.reshape((-1,))
    flat_r = rhs.reshape((-1,))
    flat_g = guess.reshape((-1,))
    solved = jax.vmap(solve_one)(flat_u, flat_a, flat_r, flat_g)
    return solved.reshape(u_0.shape)


@final
class ImplicitLogGapLubricationEvaluation(StrictModule):
    """Next gap/velocity and normal/tangential/rolling squeeze-film lubrication forces."""

    next_gap: Array
    next_log_gap: Array
    next_normal_velocity: Array
    normal_lubrication_force: Array
    tangential_lubrication_force: Array
    rolling_lubrication_torque: Array
    tangential_resistance: Array
    rolling_resistance: Array
    dissipation_rate: Array
    active: Array
    successful: Array


@final
class ImplicitLogGapLubricationPlan(StrictModule, NonTrainableState):
    """Implicit log-gap ``d = ln(u / a)`` theta-method + tangential/rolling lubrication.

    Solving the stiff squeeze-film ODE in ``d = ln(max(u, u_rough) / a)`` removes
    the ``1 / u`` singularity algebraically (``F_lub = -6 pi mu R*^2 dd/dt``) and
    guarantees ``u_next > 0`` unconditionally as ``u -> 0``.
    """

    dynamic_viscosity: float = eqx.field(static=True)
    cutoff_ratio: float = eqx.field(static=True)
    roughness_ratio: float = eqx.field(static=True)
    theta: float = eqx.field(static=True)
    root_plan: LocalRootPlan
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dynamic_viscosity: float,
        *,
        cutoff_ratio: float = 0.25,
        roughness_ratio: float = 1.0e-12,
        theta: float = 1.0,
        maximum_root_steps: int = 30,
        root_tolerance: float = 1.0e-12,
    ) -> None:
        mu = float(dynamic_viscosity)
        cut = float(cutoff_ratio)
        rough = float(roughness_ratio)
        th = float(theta)
        if not np.isfinite(mu) or mu <= 0.0:
            raise ValueError("dynamic_viscosity must be finite and positive.")
        if not np.isfinite(cut) or not np.isfinite(rough) or not (0.0 < rough < cut):
            raise ValueError("Require 0 < roughness_ratio < cutoff_ratio.")
        if not np.isfinite(th) or not (0.5 <= th <= 1.0):
            raise ValueError("theta must lie in [0.5, 1.0] for unconditional stability.")
        plan = LocalRootPlan(
            maximum_steps=maximum_root_steps,
            tolerance=root_tolerance,
            minimum_derivative=1.0e-14,
            plan_id="implicit-log-gap-lubrication",
        )
        self.dynamic_viscosity = mu
        self.cutoff_ratio = cut
        self.roughness_ratio = rough
        self.theta = th
        self.root_plan = plan
        self.plan_id = canonical_fingerprint(
            {
                "kind": "implicit-log-gap-lubrication",
                "dynamic_viscosity": mu,
                "cutoff_ratio": cut,
                "roughness_ratio": rough,
                "theta": th,
                "root_plan": plan.plan_id,
            }
        )

    def evaluate_step(
        self,
        gap: ArrayLike,
        normal_velocity: ArrayLike,
        tangential_velocity: ArrayLike,
        rolling_velocity: ArrayLike,
        effective_radius: ArrayLike,
        effective_mass: ArrayLike,
        external_normal_force: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> ImplicitLogGapLubricationEvaluation:
        u = jnp.asarray(gap)
        dtype = u.dtype
        v_n = jnp.asarray(normal_velocity, dtype=dtype)
        v_t = jnp.asarray(tangential_velocity, dtype=dtype)
        omega_r = jnp.asarray(rolling_velocity, dtype=dtype)
        r_star = jnp.asarray(effective_radius, dtype=dtype)
        m_star = jnp.asarray(effective_mass, dtype=dtype)
        f_ext = jnp.asarray(external_normal_force, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        valid_mask = (
            jnp.ones(u.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if (
            v_n.shape != u.shape
            or r_star.shape != u.shape
            or m_star.shape != u.shape
            or f_ext.shape != u.shape
            or v_t.shape[:-1] != u.shape
            or omega_r.shape[:-1] != u.shape
            or valid_mask.shape != u.shape
        ):
            raise ValueError(
                "ImplicitLogGapLubricationPlan input shapes are incompatible."
            )

        safe_r = jnp.where(r_star > 0.0, r_star, 1.0)
        safe_m = jnp.where(m_star > 0.0, m_star, 1.0)
        safe_dt = jnp.where(dt > 0.0, dt, 1.0)
        u_rough = self.roughness_ratio * safe_r
        u_cut = self.cutoff_ratio * safe_r
        active = valid_mask & (r_star > 0.0) & (m_star > 0.0) & (u > 0.0) & (u < u_cut)

        u_0 = jnp.maximum(jnp.where(active, u, u_rough), u_rough)
        c_lub = 6.0 * jnp.pi * self.dynamic_viscosity * (safe_r * safe_r)
        alpha = self.theta * safe_dt * c_lub / safe_m
        v_free = v_n + (safe_dt / safe_m) * f_ext
        rhs = safe_dt * (self.theta * v_free + (1.0 - self.theta) * v_n)

        delta_d = jnp.where(
            active & (dt > 0.0),
            _solve_log_gap_step(self.root_plan, u_0, alpha, rhs),
            0.0,
        )
        d_prev = jnp.log(u_0 / safe_r)
        d_next = d_prev + delta_d
        u_next = jnp.where(
            active,
            jnp.maximum(
                u_0 * jnp.exp(jnp.clip(delta_d, -500.0, 500.0)), jnp.finfo(dtype).tiny
            ),
            u,
        )
        v_next = jnp.where(active, v_free - (c_lub / safe_m) * delta_d, v_n)
        f_lub_n = jnp.where(active & (dt > 0.0), -c_lub * delta_d / safe_dt, 0.0)

        # Tangential sliding and rolling asymptotic lubrication resistance
        # (Goldman, Cox & Brenner 1967 in reduced radius R*).
        u_mid = jnp.maximum(0.5 * (u_0 + u_next), u_rough)
        ln_ratio = jnp.maximum(jnp.log(safe_r / u_mid), 0.0)
        c_t = jnp.where(
            active,
            6.0
            * jnp.pi
            * self.dynamic_viscosity
            * safe_r
            * ((8.0 / 15.0) * ln_ratio + 0.9588),
            0.0,
        )
        c_r = jnp.where(
            active,
            8.0
            * jnp.pi
            * self.dynamic_viscosity
            * (safe_r**3)
            * ((2.0 / 5.0) * ln_ratio + 0.3817),
            0.0,
        )
        f_lub_t = -c_t[..., None] * v_t
        m_lub_r = -c_r[..., None] * omega_r

        v_mid = self.theta * v_next + (1.0 - self.theta) * v_n
        p_norm = jnp.maximum(-f_lub_n * v_mid, 0.0)
        p_tang = c_t * jnp.sum(v_t * v_t, axis=-1)
        p_roll = c_r * jnp.sum(omega_r * omega_r, axis=-1)
        dissipation = jnp.where(active, p_norm + p_tang + p_roll, 0.0)

        successful = (
            (dt >= 0.0)
            & jnp.all(jnp.isfinite(u_next))
            & jnp.all(jnp.isfinite(v_next))
            & jnp.all(jnp.isfinite(f_lub_n))
            & jnp.all(jnp.isfinite(f_lub_t))
            & jnp.all(jnp.isfinite(m_lub_r))
            & jnp.all(~active | (u_next > 0.0))
        )
        return ImplicitLogGapLubricationEvaluation(
            next_gap=u_next,
            next_log_gap=d_next,
            next_normal_velocity=v_next,
            normal_lubrication_force=f_lub_n,
            tangential_lubrication_force=f_lub_t,
            rolling_lubrication_torque=m_lub_r,
            tangential_resistance=c_t,
            rolling_resistance=c_r,
            dissipation_rate=dissipation,
            active=active,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Polydisperse Radius-Weighted Capillary Bridge Rupture Split
# ---------------------------------------------------------------------------


@final
class PolydisperseBridgeSplitEvaluation(StrictModule):
    """Exact conserved liquid split across unequal spheres upon bridge rupture."""

    left_volume: Array
    right_volume: Array
    left_fraction: Array
    conservation_residual: Array
    successful: Array


def split_ruptured_bridge_volume(
    bridge_volume: ArrayLike,
    left_radius: ArrayLike,
    right_radius: ArrayLike,
    /,
    *,
    radius_exponent: float = 2.0,
    ruptured: ArrayLike | None = None,
) -> PolydisperseBridgeSplitEvaluation:
    """Split ruptured bridge volume ``V_b`` via ``V_i = V_b * R_i^p / (R_i^p + R_j^p)``."""
    exponent = float(radius_exponent)
    if not np.isfinite(exponent) or exponent < 0.0:
        raise ValueError("radius_exponent must be finite and nonnegative.")
    vol = jnp.asarray(bridge_volume)
    dtype = vol.dtype
    r_i = jnp.asarray(left_radius, dtype=dtype)
    r_j = jnp.asarray(right_radius, dtype=dtype)
    mask = (
        jnp.ones(vol.shape, dtype=jnp.bool_)
        if ruptured is None
        else jnp.asarray(ruptured, dtype=jnp.bool_)
    )
    if r_i.shape != vol.shape or r_j.shape != vol.shape or mask.shape != vol.shape:
        raise ValueError("Bridge split arrays must share one shape.")

    valid = mask & (vol > 0.0) & (r_i > 0.0) & (r_j > 0.0)
    v_eff = jnp.where(valid, vol, 0.0)
    w_i = jnp.where(valid, jnp.maximum(r_i, 0.0) ** exponent, 1.0)
    w_j = jnp.where(valid, jnp.maximum(r_j, 0.0) ** exponent, 1.0)
    denom = w_i + w_j
    frac_i = jnp.where(valid, w_i / jnp.where(denom > 0.0, denom, 1.0), 0.5)
    v_i = v_eff * frac_i
    v_j = v_eff - v_i
    residual = jnp.sum(v_i + v_j - v_eff)
    tol = 64.0 * jnp.finfo(dtype).eps * jnp.maximum(jnp.sum(v_eff), 1.0)
    successful = (
        jnp.all(jnp.isfinite(v_i))
        & jnp.all(jnp.isfinite(v_j))
        & jnp.all(~mask | ((vol >= 0.0) & (r_i > 0.0) & (r_j > 0.0)))
        & (jnp.abs(residual) <= tol)
    )
    return PolydisperseBridgeSplitEvaluation(
        left_volume=v_i,
        right_volume=v_j,
        left_fraction=frac_i,
        conservation_residual=residual,
        successful=successful,
    )


# ---------------------------------------------------------------------------
# Solidifying Bridge-to-Bond Crystallization
# ---------------------------------------------------------------------------


@final
class SolidifyingBridgeState(StrictModule):
    """Solute-bearing capillary bridge state evolving toward a solid neck bond."""

    liquid_volume: Array
    solute_mass: Array
    solid_bond_volume: Array
    solidification_fraction: Array
    bond_converted: Array


@final
class SolidifyingBridgeEvaluation(StrictModule):
    """Crystallization update, solid neck geometry, and solute-mass conservation check."""

    solute_concentration: Array
    precipitated_mass: Array
    neck_radius: Array
    bond_stiffness: Array
    bond_tensile_strength: Array
    solute_mass_residual: Array
    next_state: SolidifyingBridgeState
    successful: Array


@final
class SolidifyingBridgePlan(StrictModule, NonTrainableState):
    """Solute crystallization model converting a drying capillary bridge to a solid bond."""

    saturation_concentration: float = eqx.field(static=True)
    solid_density: float = eqx.field(static=True)
    crystallization_rate: float = eqx.field(static=True)
    solid_young_modulus: float = eqx.field(static=True)
    solid_tensile_strength: float = eqx.field(static=True)
    conversion_threshold: float = eqx.field(static=True)
    minimum_neck_length: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        saturation_concentration: float,
        solid_density: float,
        crystallization_rate: float,
        solid_young_modulus: float,
        solid_tensile_strength: float,
        *,
        conversion_threshold: float = 0.95,
        minimum_neck_length: float = 1.0e-6,
    ) -> None:
        c_sat = float(saturation_concentration)
        rho_s = float(solid_density)
        k_cryst = float(crystallization_rate)
        e_s = float(solid_young_modulus)
        sig_s = float(solid_tensile_strength)
        thresh = float(conversion_threshold)
        l_min = float(minimum_neck_length)
        for name, val in (
            ("saturation_concentration", c_sat),
            ("solid_density", rho_s),
            ("crystallization_rate", k_cryst),
            ("solid_young_modulus", e_s),
            ("solid_tensile_strength", sig_s),
            ("minimum_neck_length", l_min),
        ):
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(thresh) or not (0.0 < thresh <= 1.0):
            raise ValueError("conversion_threshold must lie in (0, 1].")
        self.saturation_concentration = c_sat
        self.solid_density = rho_s
        self.crystallization_rate = k_cryst
        self.solid_young_modulus = e_s
        self.solid_tensile_strength = sig_s
        self.conversion_threshold = thresh
        self.minimum_neck_length = l_min
        self.plan_id = canonical_fingerprint(
            {
                "kind": "solidifying-bridge-plan",
                "saturation_concentration": c_sat,
                "solid_density": rho_s,
                "crystallization_rate": k_cryst,
                "solid_young_modulus": e_s,
                "solid_tensile_strength": sig_s,
                "conversion_threshold": thresh,
                "minimum_neck_length": l_min,
            }
        )

    def initialize_state(
        self,
        initial_liquid_volume: ArrayLike,
        initial_concentration: ArrayLike,
        /,
    ) -> SolidifyingBridgeState:
        vol = jnp.asarray(initial_liquid_volume)
        conc = jnp.asarray(initial_concentration, dtype=vol.dtype)
        if conc.shape != vol.shape:
            raise ValueError(
                "Initial liquid volume and concentration must share one shape."
            )
        solute = jnp.maximum(vol, 0.0) * jnp.maximum(conc, 0.0)
        zeros = jnp.zeros_like(vol)
        return SolidifyingBridgeState(
            liquid_volume=jnp.maximum(vol, 0.0),
            solute_mass=solute,
            solid_bond_volume=zeros,
            solidification_fraction=zeros,
            bond_converted=jnp.zeros(vol.shape, dtype=jnp.bool_),
        )

    def step(
        self,
        state: SolidifyingBridgeState,
        evaporated_volume: ArrayLike,
        gap: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> SolidifyingBridgeEvaluation:
        evap = jnp.maximum(
            jnp.asarray(evaporated_volume, dtype=state.liquid_volume.dtype), 0.0
        )
        u = jnp.asarray(gap, dtype=state.liquid_volume.dtype)
        dt = jnp.maximum(jnp.asarray(step_size, dtype=state.liquid_volume.dtype), 0.0)
        if (
            evap.shape != state.liquid_volume.shape
            or u.shape != state.liquid_volume.shape
        ):
            raise ValueError("SolidifyingBridgePlan step inputs must share bridge shape.")

        initial_total_solute = (
            state.solute_mass + self.solid_density * state.solid_bond_volume
        )
        next_liquid = jnp.maximum(state.liquid_volume - evap, 0.0)

        # Excess dissolved solute above saturation crystallizes into solid neck.
        max_dissolved = self.saturation_concentration * next_liquid
        excess_mass = jnp.maximum(state.solute_mass - max_dissolved, 0.0)
        dry_out = next_liquid <= 0.0
        rate_fraction = 1.0 - jnp.exp(-self.crystallization_rate * dt)
        precipitated = jnp.where(dry_out, state.solute_mass, excess_mass * rate_fraction)
        precipitated = jnp.minimum(precipitated, state.solute_mass)

        next_solute = state.solute_mass - precipitated
        next_solid_vol = state.solid_bond_volume + precipitated / self.solid_density
        final_total_solute = next_solute + self.solid_density * next_solid_vol

        safe_total = jnp.where(initial_total_solute > 0.0, initial_total_solute, 1.0)
        solid_frac = jnp.where(
            initial_total_solute > 0.0,
            jnp.clip((self.solid_density * next_solid_vol) / safe_total, 0.0, 1.0),
            0.0,
        )
        converted = state.bond_converted | (
            (next_solid_vol > 0.0) & ((solid_frac >= self.conversion_threshold) | dry_out)
        )
        safe_liq = jnp.where(next_liquid > 0.0, next_liquid, 1.0)
        concentration = jnp.where(next_liquid > 0.0, next_solute / safe_liq, 0.0)

        neck_len = jnp.maximum(u, self.minimum_neck_length)
        neck_area = next_solid_vol / neck_len
        neck_radius = jnp.sqrt(jnp.maximum(neck_area / jnp.pi, 0.0))
        bond_stiffness = self.solid_young_modulus * neck_area / neck_len
        bond_strength = self.solid_tensile_strength * neck_area

        residual = final_total_solute - initial_total_solute
        tol = (
            64.0
            * jnp.finfo(state.liquid_volume.dtype).eps
            * jnp.maximum(jnp.max(initial_total_solute, initial=0.0), 1.0)
        )
        next_state = SolidifyingBridgeState(
            liquid_volume=next_liquid,
            solute_mass=next_solute,
            solid_bond_volume=next_solid_vol,
            solidification_fraction=solid_frac,
            bond_converted=converted,
        )
        successful = (
            jnp.all(jnp.isfinite(next_liquid))
            & jnp.all(jnp.isfinite(next_solid_vol))
            & jnp.all(jnp.abs(residual) <= tol)
        )
        return SolidifyingBridgeEvaluation(
            solute_concentration=concentration,
            precipitated_mass=precipitated,
            neck_radius=neck_radius,
            bond_stiffness=bond_stiffness,
            bond_tensile_strength=bond_strength,
            solute_mass_residual=residual,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Azmir Coupled Convective Drying ODE
# ---------------------------------------------------------------------------


@final
class AzmirDryingEvaluation(StrictModule):
    """Evaporative bridge volume reduction, mass flux, and latent heat removal."""

    next_bridge_volume: Array
    evaporated_volume: Array
    evaporation_rate: Array
    latent_heat_rate: Array
    dry_ruptured: Array
    successful: Array


@final
class AzmirDryingPlan(StrictModule, NonTrainableState):
    """Azmir-type convective mass-transfer drying ODE for capillary liquid bridges.

    Evolves ``dV_b/dt = -(h_m * A_b / rho_l) * max(C_v_surf(T_p) - RH * C_v_surf(T_g), 0)``
    with Clausius-Clapeyron vapor density and coupled evaporative latent heat flux.
    """

    liquid_density: float = eqx.field(static=True)
    vapor_diffusivity: float = eqx.field(static=True)
    molar_mass: float = eqx.field(static=True)
    latent_heat: float = eqx.field(static=True)
    reference_temperature: float = eqx.field(static=True)
    reference_vapor_pressure: float = eqx.field(static=True)
    minimum_bridge_volume: float = eqx.field(static=True)
    gas_constant: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        liquid_density: float = 997.0,
        vapor_diffusivity: float = 2.5e-5,
        molar_mass: float = 0.01801528,
        latent_heat: float = 2.257e6,
        reference_temperature: float = 373.15,
        reference_vapor_pressure: float = 101325.0,
        minimum_bridge_volume: float = 0.0,
        gas_constant: float = 8.31446261815324,
    ) -> None:
        rho = float(liquid_density)
        dv = float(vapor_diffusivity)
        mw = float(molar_mass)
        h_fg = float(latent_heat)
        t_ref = float(reference_temperature)
        p_ref = float(reference_vapor_pressure)
        v_min = float(minimum_bridge_volume)
        r_gas = float(gas_constant)
        for name, val in (
            ("liquid_density", rho),
            ("vapor_diffusivity", dv),
            ("molar_mass", mw),
            ("latent_heat", h_fg),
            ("reference_temperature", t_ref),
            ("reference_vapor_pressure", p_ref),
            ("gas_constant", r_gas),
        ):
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(v_min) or v_min < 0.0:
            raise ValueError("minimum_bridge_volume must be finite and nonnegative.")
        self.liquid_density = rho
        self.vapor_diffusivity = dv
        self.molar_mass = mw
        self.latent_heat = h_fg
        self.reference_temperature = t_ref
        self.reference_vapor_pressure = p_ref
        self.minimum_bridge_volume = v_min
        self.gas_constant = r_gas
        self.plan_id = canonical_fingerprint(
            {
                "kind": "azmir-drying-plan",
                "liquid_density": rho,
                "vapor_diffusivity": dv,
                "molar_mass": mw,
                "latent_heat": h_fg,
                "reference_temperature": t_ref,
                "reference_vapor_pressure": p_ref,
                "minimum_bridge_volume": v_min,
                "gas_constant": r_gas,
            }
        )

    def saturation_vapor_density(self, temperature: ArrayLike, /) -> Array:
        """Clausius-Clapeyron saturation vapor concentration ``C_v(T)`` [kg/m^3]."""
        temp = jnp.asarray(temperature)
        safe_t = jnp.maximum(temp, 1.0)
        exponent = -(self.latent_heat * self.molar_mass / self.gas_constant) * (
            1.0 / safe_t - 1.0 / self.reference_temperature
        )
        p_sat = self.reference_vapor_pressure * jnp.exp(jnp.clip(exponent, -700.0, 50.0))
        return jnp.where(
            temp > 0.0, p_sat * self.molar_mass / (self.gas_constant * safe_t), 0.0
        )

    def step(
        self,
        bridge_volume: ArrayLike,
        bridge_surface_area: ArrayLike,
        characteristic_diameter: ArrayLike,
        sherwood_number: ArrayLike,
        bridge_temperature: ArrayLike,
        gas_temperature: ArrayLike,
        relative_humidity: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> AzmirDryingEvaluation:
        vol = jnp.asarray(bridge_volume)
        dtype = vol.dtype
        area = jnp.asarray(bridge_surface_area, dtype=dtype)
        diam = jnp.asarray(characteristic_diameter, dtype=dtype)
        sh = jnp.asarray(sherwood_number, dtype=dtype)
        t_b = jnp.asarray(bridge_temperature, dtype=dtype)
        t_g = jnp.asarray(gas_temperature, dtype=dtype)
        rh = jnp.asarray(relative_humidity, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        if any(arr.shape != vol.shape for arr in (area, diam, sh, t_b, t_g, rh)):
            raise ValueError("AzmirDryingPlan inputs must share one bridge shape.")

        safe_d = jnp.where(diam > 0.0, diam, 1.0)
        h_m = jnp.where(diam > 0.0, sh * self.vapor_diffusivity / safe_d, 0.0)
        c_surf = self.saturation_vapor_density(t_b)
        c_inf = jnp.clip(rh, 0.0, 1.0) * self.saturation_vapor_density(t_g)
        driving = jnp.maximum(c_surf - c_inf, 0.0)
        vol_rate = jnp.where(
            (vol > 0.0) & (area > 0.0),
            (h_m * area / self.liquid_density) * driving,
            0.0,
        )
        raw_evap = vol_rate * jnp.maximum(dt, 0.0)
        evap = jnp.minimum(raw_evap, jnp.maximum(vol, 0.0))
        remaining = jnp.maximum(vol - evap, 0.0)
        dry_ruptured = (
            (vol > 0.0) & (remaining <= self.minimum_bridge_volume) & (evap > 0.0)
        )
        evap = jnp.where(dry_ruptured, jnp.maximum(vol, 0.0), evap)
        remaining = jnp.where(dry_ruptured, 0.0, remaining)
        effective_rate = jnp.where(dt > 0.0, evap / jnp.where(dt > 0.0, dt, 1.0), 0.0)
        latent_rate = self.liquid_density * self.latent_heat * effective_rate

        successful = (
            (dt >= 0.0)
            & jnp.all(jnp.isfinite(remaining))
            & jnp.all(jnp.isfinite(latent_rate))
            & jnp.all((t_b > 0.0) & (t_g > 0.0) & (rh >= 0.0) & (rh <= 1.0))
        )
        return AzmirDryingEvaluation(
            next_bridge_volume=remaining,
            evaporated_volume=evap,
            evaporation_rate=effective_rate,
            latent_heat_rate=latent_rate,
            dry_ruptured=dry_ruptured,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Suction-Controlled Young–Laplace Capillarity, Meniscus Fusion & Duriez–Wan Stress
# ---------------------------------------------------------------------------


def _toroidal_curvatures(
    phi: Array, half_gap_ratio: Array, theta: float, /
) -> tuple[Array, Array, Array]:
    """Dimensionless toroidal radii ``(r1/R*, r2/R*)`` and suction ``P* = R*/r1 - R*/r2``."""
    cos_pt = jnp.cos(phi + theta)
    sin_pt = jnp.sin(phi + theta)
    safe_cos = jnp.maximum(cos_pt, 1.0e-12)
    r1 = (half_gap_ratio + 1.0 - jnp.cos(phi)) / safe_cos
    r2 = jnp.sin(phi) - r1 * (1.0 - sin_pt)
    p_star = (1.0 / jnp.maximum(r1, 1.0e-15)) - (1.0 / jnp.maximum(r2, 1.0e-15))
    return r1, r2, p_star


def _solve_suction_filling_angle(
    root_plan: LocalRootPlan,
    p_star_target: Array,
    half_gap_ratio: Array,
    theta: float,
    /,
) -> tuple[Array, Array]:
    """Find filling angle ``phi`` where ``P*(phi) = p_star_target`` on the stable branch."""
    phi_max = 0.5 * np.pi - theta - 1.0e-4

    def solve_one(p_targ: Array, s_ratio: Array) -> tuple[Array, Array]:
        # Sample a coarse monotone grid to locate the peak suction and bracket the root.
        grid = jnp.linspace(1.0e-4, phi_max, 64, dtype=p_targ.dtype)
        r1_g, r2_g, p_g = jax.vmap(lambda ph: _toroidal_curvatures(ph, s_ratio, theta))(
            grid
        )
        valid_g = (r1_g > 0.0) & (r2_g > 1.0e-9)
        p_valid = jnp.where(valid_g, p_g, -jnp.inf)
        peak_idx = jnp.argmax(p_valid)
        phi_low = grid[peak_idx]
        p_peak = p_valid[peak_idx]
        feasible = (p_targ > 0.0) & (p_targ <= p_peak) & (p_valid[-1] < p_targ)

        # Bisection narrows onto the decreasing branch [phi_low, phi_max], then Newton polishes.
        def bisect_step(_step: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
            lo, hi = bounds
            mid = 0.5 * (lo + hi)
            _r1_m, r2_m, p_m = _toroidal_curvatures(mid, s_ratio, theta)
            above = (r2_m > 1.0e-9) & (p_m > p_targ)
            return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

        lo_b, hi_b = jax.lax.fori_loop(
            0, 24, bisect_step, (phi_low, jnp.asarray(phi_max, dtype=p_targ.dtype))
        )
        guess = 0.5 * (lo_b + hi_b)

        def residual(ph: Array) -> Array:
            ph_clamped = jnp.clip(ph, phi_low, phi_max)
            _, _, p_val = _toroidal_curvatures(ph_clamped, s_ratio, theta)
            return p_val - p_targ

        phi_root = jnp.clip(root_plan.solve(residual, guess), phi_low, phi_max)
        return jnp.where(feasible, phi_root, 0.0), feasible

    flat_p = p_star_target.reshape((-1,))
    flat_s = half_gap_ratio.reshape((-1,))
    phi_flat, feas_flat = jax.vmap(solve_one)(flat_p, flat_s)
    return phi_flat.reshape(p_star_target.shape), feas_flat.reshape(p_star_target.shape)


@final
class YoungLaplaceSuctionEvaluation(StrictModule):
    """Filling angle, meniscus radii, force, and volume under suction control."""

    capillary_force_magnitude: Array
    filling_angle: Array
    meridional_radius: Array
    neck_radius: Array
    bridge_volume: Array
    active: Array
    successful: Array


@final
class YoungLaplaceSuctionCapillaryPlan(StrictModule, NonTrainableState):
    """Suction-controlled toroidal Young–Laplace capillary bridge law."""

    surface_tension: float = eqx.field(static=True)
    contact_angle: float = eqx.field(static=True)
    root_plan: LocalRootPlan
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        surface_tension: float,
        contact_angle: float = 0.0,
        *,
        maximum_root_steps: int = 20,
        root_tolerance: float = 1.0e-11,
    ) -> None:
        gamma = float(surface_tension)
        theta = float(contact_angle)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("surface_tension must be finite and positive.")
        if not np.isfinite(theta) or not (0.0 <= theta < 0.45 * np.pi):
            raise ValueError("contact_angle must lie in [0, 0.45 pi).")
        plan = LocalRootPlan(
            maximum_steps=maximum_root_steps,
            tolerance=root_tolerance,
            minimum_derivative=1.0e-12,
            plan_id="young-laplace-suction-capillary",
        )
        self.surface_tension = gamma
        self.contact_angle = theta
        self.root_plan = plan
        self.plan_id = canonical_fingerprint(
            {
                "kind": "young-laplace-suction-capillary",
                "surface_tension": gamma,
                "contact_angle": theta,
                "root_plan": plan.plan_id,
            }
        )

    def evaluate(
        self,
        suction_pressure: ArrayLike,
        gap: ArrayLike,
        effective_radius: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> YoungLaplaceSuctionEvaluation:
        p_c = jnp.asarray(suction_pressure)
        dtype = p_c.dtype
        u = jnp.asarray(gap, dtype=dtype)
        r_star = jnp.asarray(effective_radius, dtype=dtype)
        valid_mask = (
            jnp.ones(p_c.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if (
            u.shape != p_c.shape
            or r_star.shape != p_c.shape
            or valid_mask.shape != p_c.shape
        ):
            raise ValueError(
                "YoungLaplaceSuctionCapillaryPlan inputs must share one shape."
            )

        # Convert reduced radius R* = R1 R2 / (R1 + R2) to equivalent equal-sphere
        # harmonic radius R_eq = 2 R* so the touching limit equals 4 pi gamma R* cos(theta)
        # = 2 pi gamma R_eq cos(theta) and toroidal volumes match equal-R_eq spheres.
        safe_r_harm = jnp.where(r_star > 0.0, 2.0 * r_star, 1.0)
        p_star = p_c * safe_r_harm / self.surface_tension
        s_ratio = 0.5 * jnp.maximum(u, 0.0) / safe_r_harm
        phi, feasible = _solve_suction_filling_angle(
            self.root_plan, p_star, s_ratio, self.contact_angle
        )
        active = valid_mask & (r_star > 0.0) & (p_c > 0.0) & feasible

        r1_dim, r2_dim, _ = _toroidal_curvatures(phi, s_ratio, self.contact_angle)
        r1 = jnp.where(active, r1_dim * safe_r_harm, 0.0)
        r2 = jnp.where(active, r2_dim * safe_r_harm, 0.0)
        sin_phi = jnp.sin(phi)
        sin_pt = jnp.sin(phi + self.contact_angle)
        force = jnp.where(
            active,
            2.0 * jnp.pi * safe_r_harm * self.surface_tension * sin_phi * sin_pt
            + jnp.pi * ((safe_r_harm * sin_phi) ** 2) * p_c,
            0.0,
        )

        # Exact toroidal bridge volume minus two spherical caps of radius R_eq.
        alpha_max = jnp.maximum(0.5 * jnp.pi - phi - self.contact_angle, 0.0)
        sin_a = jnp.sin(alpha_max)
        rho_c = r2 + r1
        v_torus = (
            2.0
            * jnp.pi
            * r1
            * (
                (rho_c * rho_c) * sin_a
                - 2.0 * rho_c * r1 * (0.5 * alpha_max + 0.25 * jnp.sin(2.0 * alpha_max))
                + (r1 * r1) * (sin_a - (1.0 / 3.0) * (sin_a**3))
            )
        )
        h_cap = safe_r_harm * (1.0 - jnp.cos(phi))
        v_caps = (2.0 * jnp.pi / 3.0) * (h_cap * h_cap) * (3.0 * safe_r_harm - h_cap)
        bridge_volume = jnp.where(active, jnp.maximum(v_torus - v_caps, 0.0), 0.0)

        successful = (
            jnp.all(jnp.isfinite(force))
            & jnp.all(jnp.isfinite(bridge_volume))
            & jnp.all(jnp.isfinite(phi))
        )
        return YoungLaplaceSuctionEvaluation(
            capillary_force_magnitude=force,
            filling_angle=jnp.where(active, phi, 0.0),
            meridional_radius=r1,
            neck_radius=r2,
            bridge_volume=bridge_volume,
            active=active,
            successful=successful,
        )


@final
class MeniscusFusionEvaluation(StrictModule):
    """Pairwise overlap check detecting funicular meniscus fusion on a grain."""

    fused_bridge_pairs: Array
    bridge_fused_mask: Array
    fused_pair_count: Array
    successful: Array


def _safe_arccos(cos_val: Array, /) -> Array:
    """Reverse-mode AD-safe arccos with finite zero derivative at ``+/- 1``."""
    c = jnp.clip(cos_val, -1.0, 1.0)
    sin_sq = 1.0 - c * c
    pos = sin_sq > 0.0
    sin_val = jnp.where(pos, jnp.sqrt(jnp.where(pos, sin_sq, 1.0)), 0.0)
    return jnp.arctan2(sin_val, c)


def detect_meniscus_fusion(
    left_indices: ArrayLike,
    right_indices: ArrayLike,
    contact_normals: ArrayLike,
    filling_angles: ArrayLike,
    /,
    *,
    active: ArrayLike | None = None,
) -> MeniscusFusionEvaluation:
    """Detect capillary meniscus fusion where ``phi_a + phi_b > angle(n_a, n_b)`` on a shared grain."""
    left = jnp.asarray(left_indices, dtype=jnp.int32)
    right = jnp.asarray(right_indices, dtype=jnp.int32)
    normals = jnp.asarray(contact_normals)
    angles = jnp.asarray(filling_angles, dtype=normals.dtype)
    count = left.shape[0]
    active_mask = (
        jnp.ones((count,), dtype=jnp.bool_)
        if active is None
        else jnp.asarray(active, dtype=jnp.bool_)
    )
    if (
        left.ndim != 1
        or right.shape != (count,)
        or normals.ndim != 2
        or normals.shape[0] != count
        or angles.shape != (count,)
        or active_mask.shape != (count,)
    ):
        raise ValueError("Meniscus fusion inputs have incompatible shapes.")

    # Normalize directions defensively.
    norm_sq = jnp.sum(normals * normals, axis=-1)
    norm_pos = norm_sq > jnp.finfo(normals.dtype).tiny
    norm_len = jnp.where(
        norm_pos,
        jnp.sqrt(jnp.where(norm_pos, norm_sq, 1.0)),
        1.0,
    )
    unit = jnp.where(norm_pos[:, None], normals / norm_len[:, None], 0.0)

    # Compare every pair of bridges (a, b) with a != b that share a grain endpoint.
    same_ll = left[:, None] == left[None, :]
    same_lr = left[:, None] == right[None, :]
    same_rl = right[:, None] == left[None, :]
    same_rr = right[:, None] == right[None, :]

    # Outward direction from the shared grain flips sign when the grain is right vs left.
    dot_mat = contract("ad,bd->ab", unit, unit)
    ang_same = _safe_arccos(dot_mat)
    ang_opp = _safe_arccos(-dot_mat)

    angle_sum = angles[:, None] + angles[None, :]
    distinct = ~jnp.eye(count, dtype=jnp.bool_)
    both_active = active_mask[:, None] & active_mask[None, :] & distinct
    fused_same = (same_ll | same_rr) & (angle_sum > ang_same)
    fused_opp = (same_lr | same_rl) & (angle_sum > ang_opp)
    fused_pairs = both_active & (fused_same | fused_opp)
    bridge_fused = jnp.any(fused_pairs, axis=1)
    fused_pair_count = jnp.sum(jnp.triu(fused_pairs, k=1), dtype=jnp.int32)
    successful = jnp.all(jnp.isfinite(angles)) & jnp.all(jnp.isfinite(normals))
    return MeniscusFusionEvaluation(
        fused_bridge_pairs=fused_pairs,
        bridge_fused_mask=bridge_fused,
        fused_pair_count=fused_pair_count,
        successful=successful,
    )


@final
class CapillaryStressEvaluation(StrictModule):
    """Duriez–Wan capillary stress tensor decomposition."""

    capillary_stress: Array
    force_fabric_stress: Array
    suction_volume_stress: Array
    mean_capillary_stress: Array
    symmetry_defect: Array
    successful: Array


def duriez_wan_capillary_stress(
    capillary_force: ArrayLike,
    branch_vector: ArrayLike,
    suction_pressure: ArrayLike,
    bridge_volume: ArrayLike,
    volume: ArrayLike,
    /,
    *,
    active: ArrayLike | None = None,
) -> CapillaryStressEvaluation:
    """Compute Duriez–Wan capillary stress ``sigma_cap = (1/V) sum_b [F_cap otimes l_b + p_c V_b I]``."""
    force = jnp.asarray(capillary_force)
    dtype = force.dtype
    branch = jnp.asarray(branch_vector, dtype=dtype)
    suction = jnp.asarray(suction_pressure, dtype=dtype)
    bvol = jnp.asarray(bridge_volume, dtype=dtype)
    vol = jnp.asarray(volume, dtype=dtype)
    if (
        force.ndim != 2
        or branch.shape != force.shape
        or suction.shape != (force.shape[0],)
        or bvol.shape != (force.shape[0],)
    ):
        raise ValueError("Duriez–Wan capillary stress inputs have incompatible shapes.")
    dimension = force.shape[1]
    active_mask = (
        jnp.ones((force.shape[0],), dtype=jnp.bool_)
        if active is None
        else jnp.asarray(active, dtype=jnp.bool_)
    )
    if active_mask.shape != (force.shape[0],):
        raise ValueError("active mask must match bridge count.")

    safe_vol = jnp.where(vol > 0.0, vol, 1.0)
    f_act = jnp.where(active_mask[:, None], force, 0.0)
    l_act = jnp.where(active_mask[:, None], branch, 0.0)
    pv_act = jnp.where(active_mask, suction * bvol, 0.0)

    force_fabric = contract("bi,bj->ij", f_act, l_act) / safe_vol
    suction_iso = (jnp.sum(pv_act) / safe_vol) * jnp.eye(dimension, dtype=dtype)
    total = force_fabric + suction_iso
    mean_stress = jnp.trace(total) / dimension
    asym_sq = jnp.sum((total - total.T) ** 2)
    asym_pos = asym_sq > 0.0
    sym_defect = jnp.where(asym_pos, jnp.sqrt(jnp.where(asym_pos, asym_sq, 1.0)), 0.0)
    successful = jnp.isfinite(vol) & (vol > 0.0) & jnp.all(jnp.isfinite(total))
    return CapillaryStressEvaluation(
        capillary_stress=total,
        force_fabric_stress=force_fabric,
        suction_volume_stress=suction_iso,
        mean_capillary_stress=mean_stress,
        symmetry_defect=sym_defect,
        successful=successful,
    )


__all__ = [
    "AzmirDryingEvaluation",
    "AzmirDryingPlan",
    "CapillaryStressEvaluation",
    "ConservedLiquidBridgeProcessPlan",
    "DEMBarrierCapillaryLaw",
    "DEMBarrierCapillaryPlan",
    "DEMBarrierGeometryPolicy",
    "DEMBarrierLiquidAllocation",
    "DEMBarrierLiquidEvaluation",
    "DEMLiquidAllocation",
    "DEMLiquidEvaluation",
    "DEMLiquidState",
    "ImplicitLogGapLubricationEvaluation",
    "ImplicitLogGapLubricationPlan",
    "MeniscusFusionEvaluation",
    "PolydisperseBridgeSplitEvaluation",
    "SolidifyingBridgeEvaluation",
    "SolidifyingBridgePlan",
    "SolidifyingBridgeState",
    "YoungLaplaceSuctionCapillaryPlan",
    "YoungLaplaceSuctionEvaluation",
    "conserved_bagheri_component",
    "detect_meniscus_fusion",
    "duriez_wan_capillary_stress",
    "split_ruptured_bridge_volume",
]
