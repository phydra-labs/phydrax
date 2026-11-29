#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Dynamic spatial MPM–DEM two-way frictional coupling with Verlet search and subcycling."""

from __future__ import annotations

from math import isfinite
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..particle._pairwise import ParticleBox
from ..particle._rigid_body import RigidBodyLoad
from ..particle._rigid_sphere import (
    PreparedRigidSphereSet,
    RigidSphereKinematics,
    sphere_lever_torque,
    sphere_spin_velocity,
)
from ..splatting import ParticleGridSplatState, PreparedParticleGridSplat


def _safe_norm(vec: Array, /) -> Array:
    """Double-where Euclidean norm with finite zero gradient at the origin."""
    sq = jnp.sum(vec * vec, axis=-1)
    zero = jnp.zeros_like(sq)
    pos = sq > zero
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, jnp.ones_like(sq))), zero)


def _lookup_previous_tangential(
    current_keys: Array,
    current_valid: Array,
    history: SpatialMPMDEMContactHistory,
    /,
) -> tuple[Array, Array]:
    """Retrieve persisted tangential spring vectors matched by canonical pair key."""
    matches = (
        current_valid[:, None]
        & history.active[None, :]
        & (current_keys[:, None] == history.pair_keys[None, :])
    )
    found = jnp.any(matches, axis=1)
    slot = jnp.argmax(matches.astype(jnp.int32), axis=1)
    prev_disp = jnp.where(found[:, None], history.tangential_displacement[slot], 0.0)
    return prev_disp, found


def _transport_tangential_displacement(
    previous_displacement: Array,
    normal: Array,
    found: Array,
    tolerance: float,
    /,
) -> Array:
    """Rotate previous tangential spring onto the current tangent plane preserving norm."""
    dtype = normal.dtype
    tol = jnp.asarray(tolerance, dtype=dtype)
    proj = (
        previous_displacement
        - jnp.sum(previous_displacement * normal, axis=-1)[:, None] * normal
    )
    prev_norm = _safe_norm(previous_displacement)
    proj_norm = _safe_norm(proj)
    rescale = jnp.where(
        proj_norm > tol, prev_norm / jnp.where(proj_norm > tol, proj_norm, 1.0), 0.0
    )
    return jnp.where(found[:, None], proj * rescale[:, None], 0.0)


def _scatter_mp_payload_to_grid(
    splat: PreparedParticleGridSplat,
    routes: ParticleGridSplatState,
    mp_vector: Array,
    /,
) -> tuple[Array, Array]:
    """Scatter per-material-point vector forces/impulses onto structured MPM grid nodes."""
    dtype = mp_vector.dtype
    payload = jnp.where(
        routes.stencil.valid[:, :, None],
        routes.stencil.weights.astype(dtype)[:, :, None] * mp_vector[:, None, :],
        0.0,
    )

    def do_scatter(
        operands: tuple[ParticleGridSplatState, Array],
    ) -> tuple[Array, Array]:
        route_state, route_payload = operands
        res = splat.scatter_route_payload(route_state, route_payload)
        return res.values.astype(dtype), res.successful

    def do_reject(
        _: tuple[ParticleGridSplatState, Array],
    ) -> tuple[Array, Array]:
        return (
            jnp.zeros(splat.target_shape + (splat.ambient_dimension,), dtype=dtype),
            jnp.asarray(False, dtype=jnp.bool_),
        )

    return jax.lax.cond(
        routes.successful,
        do_scatter,
        do_reject,
        operand=(routes, payload),
    )


@final
class SpatialMPMDEMContactHistory(StrictModule):
    """Persistent tangential-spring contact history keyed by canonical (mp, dem) pairs."""

    pair_keys: Array
    tangential_displacement: Array
    active: Array


@final
class SpatialMPMDEMCandidatePairs(StrictModule):
    """Fixed-capacity Verlet candidate contact pair list between MPM points and DEM spheres."""

    mp_indices: Array
    dem_indices: Array
    pair_keys: Array
    valid: Array
    pair_count: Array
    overflow: Array
    reference_mp_positions: Array
    reference_dem_positions: Array
    verlet_skin: float = eqx.field(static=True)

    def needs_rebuild(
        self,
        mp_positions: ArrayLike,
        dem_positions: ArrayLike,
        /,
        *,
        box: ParticleBox | None = None,
    ) -> Array:
        """Return whether cumulative relative motion has reached the Verlet skin."""
        mp_x = jnp.asarray(mp_positions, dtype=self.reference_mp_positions.dtype)
        dem_x = jnp.asarray(dem_positions, dtype=self.reference_dem_positions.dtype)
        mp_diff = mp_x - self.reference_mp_positions
        dem_diff = dem_x - self.reference_dem_positions
        if box is not None:
            mp_diff = box.minimum_image(mp_diff)
            dem_diff = box.minimum_image(dem_diff)
        mp_disp = jnp.max(_safe_norm(mp_diff))
        dem_disp = jnp.max(_safe_norm(dem_diff))
        total_disp = mp_disp + dem_disp
        skin = jnp.asarray(self.verlet_skin, dtype=mp_x.dtype)
        zero = jnp.asarray(0.0, dtype=mp_x.dtype)
        return jnp.where(skin > zero, total_disp >= skin, total_disp > zero)


@final
class SpatialMPMDEMEvaluation(StrictModule):
    """Single-step dynamic MPM–DEM contact forces, grid scatter, and conservation ledger."""

    candidates: SpatialMPMDEMCandidatePairs
    next_history: SpatialMPMDEMContactHistory
    pair_normal_force: Array
    pair_tangential_force: Array
    pair_force: Array
    pair_active: Array
    pair_sliding: Array
    mp_force: Array
    mp_impulse: Array
    grid_force: Array
    grid_impulse: Array
    dem_load: RigidBodyLoad
    dem_impulse: Array
    dem_angular_impulse: Array
    linear_momentum_residual: Array
    angular_momentum_residual: Array
    grid_scatter_residual: Array
    net_force_defect: Array
    net_torque_defect: Array
    successful: Array


@final
class _SubcycleCarry(StrictModule):
    mp_positions: Array
    dem_kinematics: RigidSphereKinematics
    history: SpatialMPMDEMContactHistory
    candidates: SpatialMPMDEMCandidatePairs
    mp_impulse: Array
    dem_impulse: Array
    dem_angular_impulse: Array
    mp_origin_angular_impulse: Array
    dem_origin_angular_impulse: Array
    successful: Array


@final
class SpatialMPMDEMSubcycleResult(StrictModule):
    """Subcycled MPM–DEM step result with DEM kinematics and exact conservation defects."""

    next_dem_kinematics: RigidSphereKinematics
    next_history: SpatialMPMDEMContactHistory
    candidates: SpatialMPMDEMCandidatePairs
    mp_impulse: Array
    grid_impulse: Array
    dem_impulse: Array
    dem_angular_impulse: Array
    linear_momentum_defect: Array
    angular_momentum_defect: Array
    grid_scatter_defect: Array
    successful: Array


def _validate_spatial_coupling_scalars(
    normal_stiffness: float,
    normal_damping: float,
    tangential_stiffness: float,
    tangential_damping: float,
    friction_coefficient: float,
    verlet_skin: float,
    maximum_contact_pairs: int,
    dem_substeps: int,
    distance_tolerance: float,
    /,
) -> tuple[float, float, float, float, float, float, int, int, float]:
    kn = float(normal_stiffness)
    cn = float(normal_damping)
    kt = float(tangential_stiffness)
    ct = float(tangential_damping)
    mu = float(friction_coefficient)
    skin = float(verlet_skin)
    max_pairs = int(maximum_contact_pairs)
    substeps = int(dem_substeps)
    tol = float(distance_tolerance)
    if not isfinite(kn) or kn <= 0.0:
        raise ValueError("normal_stiffness must be finite and positive.")
    if any(not isfinite(v) or v < 0.0 for v in (cn, kt, ct, mu, skin)):
        raise ValueError(
            "Damping, tangential stiffness, friction, and verlet_skin must be finite and non-negative."
        )
    if max_pairs <= 0 or substeps <= 0:
        raise ValueError("maximum_contact_pairs and dem_substeps must be positive.")
    if not isfinite(tol) or tol <= 0.0:
        raise ValueError("distance_tolerance must be finite and positive.")
    return kn, cn, kt, ct, mu, skin, max_pairs, substeps, tol


@final
class SpatialMPMDEMCouplingPlan(StrictModule, NonTrainableState):
    """Dynamic spatial two-way MPM–DEM frictional coupling with Verlet search and subcycling."""

    splat: PreparedParticleGridSplat
    spheres: PreparedRigidSphereSet
    mp_radii: Array
    normal_stiffness: float = eqx.field(static=True)
    normal_damping: float = eqx.field(static=True)
    tangential_stiffness: float = eqx.field(static=True)
    tangential_damping: float = eqx.field(static=True)
    friction_coefficient: float = eqx.field(static=True)
    verlet_skin: float = eqx.field(static=True)
    maximum_contact_pairs: int = eqx.field(static=True)
    dem_substeps: int = eqx.field(static=True)
    distance_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        splat: PreparedParticleGridSplat,
        spheres: PreparedRigidSphereSet,
        mp_radii: ArrayLike,
        /,
        *,
        normal_stiffness: float,
        normal_damping: float = 0.0,
        tangential_stiffness: float = 0.0,
        tangential_damping: float = 0.0,
        friction_coefficient: float = 0.0,
        verlet_skin: float | None = None,
        maximum_contact_pairs: int = 256,
        dem_substeps: int = 1,
        distance_tolerance: float = 1.0e-12,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(splat, PreparedParticleGridSplat):
            raise TypeError("splat must be a PreparedParticleGridSplat.")
        if not isinstance(spheres, PreparedRigidSphereSet):
            raise TypeError("spheres must be a PreparedRigidSphereSet.")
        if splat.ambient_dimension != spheres.ambient_dimension:
            raise ValueError("MPM splat and DEM rigid-sphere dimensions must match.")
        if splat.ambient_dimension not in (2, 3):
            raise ValueError("Spatial MPM–DEM coupling requires dimension 2 or 3.")

        radii_host = np.asarray(mp_radii, dtype=np.float64)
        if radii_host.ndim == 0:
            radii_host = np.full(
                (splat.source_capacity,), float(radii_host), dtype=np.float64
            )
        if (
            radii_host.shape != (splat.source_capacity,)
            or np.any(~np.isfinite(radii_host))
            or np.any(radii_host <= 0.0)
        ):
            raise ValueError(
                "mp_radii must be positive and finite with MPM particle capacity shape."
            )

        sphere_radii_host = np.asarray(spheres.radii, dtype=np.float64)
        min_radius = float(min(np.min(radii_host), np.min(sphere_radii_host)))
        resolved_skin = 0.25 * min_radius if verlet_skin is None else float(verlet_skin)
        kn, cn, kt, ct, mu, skin, max_pairs, substeps, tol = (
            _validate_spatial_coupling_scalars(
                normal_stiffness,
                normal_damping,
                tangential_stiffness,
                tangential_damping,
                friction_coefficient,
                resolved_skin,
                maximum_contact_pairs,
                dem_substeps,
                distance_tolerance,
            )
        )

        generated = canonical_fingerprint(
            {
                "kind": "spatial-mpm-dem-coupling-plan",
                "splat": splat.prepared_id,
                "spheres": spheres.prepared_id,
                "mp_radii": array_tree_fingerprint(radii_host),
                "normal_stiffness": kn,
                "normal_damping": cn,
                "tangential_stiffness": kt,
                "tangential_damping": ct,
                "friction_coefficient": mu,
                "verlet_skin": skin,
                "maximum_contact_pairs": max_pairs,
                "dem_substeps": substeps,
                "distance_tolerance": tol,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")

        self.splat = splat
        self.spheres = spheres
        self.mp_radii = jnp.asarray(radii_host, dtype=jnp.float64)
        self.normal_stiffness = kn
        self.normal_damping = cn
        self.tangential_stiffness = kt
        self.tangential_damping = ct
        self.friction_coefficient = mu
        self.verlet_skin = skin
        self.maximum_contact_pairs = max_pairs
        self.dem_substeps = substeps
        self.distance_tolerance = tol
        self.plan_id = identifier

    @property
    def ambient_dimension(self) -> int:
        return self.splat.ambient_dimension

    @property
    def angular_dimension(self) -> int:
        return self.spheres.angular_dimension

    def initialize_history(
        self, dtype: DTypeLike = jnp.float64, /
    ) -> SpatialMPMDEMContactHistory:
        """Create an empty fixed-capacity persistent tangential contact history."""
        return SpatialMPMDEMContactHistory(
            pair_keys=jnp.full((self.maximum_contact_pairs,), -1, dtype=jnp.int64),
            tangential_displacement=jnp.zeros(
                (self.maximum_contact_pairs, self.ambient_dimension), dtype=dtype
            ),
            active=jnp.zeros((self.maximum_contact_pairs,), dtype=jnp.bool_),
        )

    def build_candidates(
        self,
        mp_positions: ArrayLike,
        dem_positions: ArrayLike,
        /,
        *,
        mp_active: ArrayLike | None = None,
        dem_active: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> SpatialMPMDEMCandidatePairs:
        """Build fixed-capacity Verlet candidate pairs between MPM points and DEM spheres."""
        mp_x = jnp.asarray(mp_positions)
        dtype = mp_x.dtype
        dem_x = jnp.asarray(dem_positions, dtype=dtype)
        n_mp = self.splat.source_capacity
        n_dem = self.spheres.capacity
        dim = self.ambient_dimension
        if mp_x.shape != (n_mp, dim) or dem_x.shape != (n_dem, dim):
            raise ValueError("MPM or DEM position shapes do not match the coupling plan.")

        mp_mask = (
            self.splat.source_active_mask
            if mp_active is None
            else self.splat.source_active_mask & jnp.asarray(mp_active, dtype=jnp.bool_)
        )
        dem_mask = (
            self.spheres.particles.active_mask
            if dem_active is None
            else self.spheres.particles.active_mask
            & jnp.asarray(dem_active, dtype=jnp.bool_)
        )
        disp = mp_x[:, None, :] - dem_x[None, :, :]
        if box is not None:
            disp = box.minimum_image(disp)
        dist_sq = jnp.sum(disp * disp, axis=-1)
        reach = (
            self.mp_radii.astype(dtype)[:, None]
            + self.spheres.radii.astype(dtype)[None, :]
            + jnp.asarray(self.verlet_skin, dtype=dtype)
        )
        candidate_mask = mp_mask[:, None] & dem_mask[None, :] & (dist_sq <= reach * reach)
        flat_mask = candidate_mask.reshape((-1,))
        total_found = jnp.sum(flat_mask, dtype=jnp.int32)
        overflow = total_found > self.maximum_contact_pairs
        selected_flat = jax.lax.stop_gradient(
            jnp.nonzero(flat_mask, size=self.maximum_contact_pairs, fill_value=0)[0]
        )
        pair_count = jnp.minimum(total_found, self.maximum_contact_pairs)
        valid = jnp.arange(self.maximum_contact_pairs, dtype=jnp.int32) < pair_count
        mp_idx = (selected_flat // n_dem).astype(jnp.int32)
        dem_idx = (selected_flat % n_dem).astype(jnp.int32)
        keys = jnp.where(
            valid,
            mp_idx.astype(jnp.int64) * jnp.asarray(n_dem, dtype=jnp.int64)
            + dem_idx.astype(jnp.int64),
            jnp.asarray(-1, dtype=jnp.int64),
        )
        return SpatialMPMDEMCandidatePairs(
            mp_indices=mp_idx,
            dem_indices=dem_idx,
            pair_keys=keys,
            valid=valid,
            pair_count=pair_count,
            overflow=overflow,
            reference_mp_positions=mp_x,
            reference_dem_positions=dem_x,
            verlet_skin=self.verlet_skin,
        )

    def _evaluate_pair_contacts(
        self,
        mp_x: Array,
        mp_v: Array,
        dem_kin: RigidSphereKinematics,
        candidates: SpatialMPMDEMCandidatePairs,
        history: SpatialMPMDEMContactHistory,
        dt: Array,
        box: ParticleBox | None,
        /,
    ) -> tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        SpatialMPMDEMContactHistory,
    ]:
        dtype = mp_x.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        tol = jnp.asarray(self.distance_tolerance, dtype=dtype)
        mp_i = candidates.mp_indices
        dem_j = candidates.dem_indices

        disp = mp_x[mp_i] - dem_kin.position[dem_j]
        if box is not None:
            disp = box.minimum_image(disp)
        dist = _safe_norm(disp)
        safe_dist = jnp.where(dist > tol, dist, jnp.asarray(1.0, dtype=dtype))
        normal = jnp.where((dist > tol)[:, None], disp / safe_dist[:, None], zero)

        r_sum = (
            self.mp_radii.astype(dtype)[mp_i] + self.spheres.radii.astype(dtype)[dem_j]
        )
        overlap = jnp.maximum(r_sum - dist, zero)
        pair_active = (
            candidates.valid & (~candidates.overflow) & (dist > tol) & (overlap > zero)
        )

        # Reaction lever arm is (x_mp - x_dem) so MP-point + DEM angular momentum is exact.
        dem_arm = disp
        dem_contact_v = dem_kin.velocity[dem_j] + sphere_spin_velocity(
            dem_kin.angular_velocity[dem_j], dem_arm, self.ambient_dimension
        )
        v_rel = mp_v[mp_i] - dem_contact_v
        v_n = jnp.sum(v_rel * normal, axis=-1)
        v_t = v_rel - v_n[:, None] * normal

        kn = jnp.asarray(self.normal_stiffness, dtype=dtype)
        cn = jnp.asarray(self.normal_damping, dtype=dtype)
        fn_mag = jnp.where(pair_active, jnp.maximum(kn * overlap - cn * v_n, zero), zero)
        pair_fn = fn_mag[:, None] * normal

        prev_xi, found = _lookup_previous_tangential(
            candidates.pair_keys, pair_active, history
        )
        xi_proj = _transport_tangential_displacement(
            prev_xi, normal, found, self.distance_tolerance
        )
        xi_trial = xi_proj + dt * v_t

        kt = jnp.asarray(self.tangential_stiffness, dtype=dtype)
        ct = jnp.asarray(self.tangential_damping, dtype=dtype)
        mu = jnp.asarray(self.friction_coefficient, dtype=dtype)
        ft_trial = -kt * xi_trial - ct * v_t
        ft_norm = _safe_norm(ft_trial)
        ft_cap = mu * fn_mag
        sliding = pair_active & (ft_norm > ft_cap) & (ft_norm > tol)
        scale = jnp.where(
            sliding,
            ft_cap / jnp.where(ft_norm > tol, ft_norm, jnp.asarray(1.0, dtype=dtype)),
            jnp.asarray(1.0, dtype=dtype),
        )
        pair_ft = jnp.where(pair_active[:, None], ft_trial * scale[:, None], zero)
        safe_kt = jnp.where(kt > zero, kt, jnp.asarray(1.0, dtype=dtype))
        # Standard Cundall–Strack tangential spring reset: -k_t * xi_clamped == pair_ft
        # (never subtract c_t * v_t, which reverses spring sign under strong damping).
        xi_clamped = jnp.where(kt > zero, -pair_ft / safe_kt, zero)
        xi_next = jnp.where(
            pair_active[:, None],
            jnp.where(sliding[:, None], xi_clamped, xi_trial),
            zero,
        )
        pair_force = pair_fn + pair_ft
        next_history = SpatialMPMDEMContactHistory(
            pair_keys=jnp.where(
                pair_active, candidates.pair_keys, jnp.asarray(-1, dtype=jnp.int64)
            ),
            tangential_displacement=xi_next,
            active=pair_active,
        )
        return (
            pair_fn,
            pair_ft,
            pair_force,
            dem_arm,
            pair_active,
            sliding,
            next_history,
        )

    def evaluate(
        self,
        mp_positions: ArrayLike,
        mp_velocities: ArrayLike,
        dem_kinematics: RigidSphereKinematics,
        history: SpatialMPMDEMContactHistory,
        step_size: ArrayLike,
        /,
        *,
        candidates: SpatialMPMDEMCandidatePairs | None = None,
        mp_active: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> SpatialMPMDEMEvaluation:
        """Evaluate two-way MPM–DEM contact forces, grid scatter, and conservation checks."""
        if not isinstance(dem_kinematics, RigidSphereKinematics):
            raise TypeError("dem_kinematics must be a RigidSphereKinematics.")
        if not isinstance(history, SpatialMPMDEMContactHistory):
            raise TypeError("history must be a SpatialMPMDEMContactHistory.")
        mp_x = jnp.asarray(mp_positions)
        dtype = mp_x.dtype
        mp_v = jnp.asarray(mp_velocities, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        dim = self.ambient_dimension
        if mp_x.shape != (self.splat.source_capacity, dim) or mp_v.shape != mp_x.shape:
            raise ValueError("MPM positions and velocities must match splat capacity.")
        if dem_kinematics.position.shape != (self.spheres.capacity, dim):
            raise ValueError("DEM kinematics shape does not match spheres capacity.")

        cand = (
            self.build_candidates(
                mp_x, dem_kinematics.position, mp_active=mp_active, box=box
            )
            if candidates is None
            else candidates
        )
        (
            pair_fn,
            pair_ft,
            pair_force,
            dem_arm,
            pair_active,
            pair_sliding,
            next_history,
        ) = self._evaluate_pair_contacts(
            mp_x, mp_v, dem_kinematics, cand, history, dt, box
        )

        mp_force = jnp.zeros_like(mp_x).at[cand.mp_indices].add(pair_force)
        dem_force = (
            jnp.zeros_like(dem_kinematics.position).at[cand.dem_indices].add(-pair_force)
        )
        pair_torque = sphere_lever_torque(dem_arm, -pair_force, dim)
        dem_torque = (
            jnp.zeros_like(dem_kinematics.angular_velocity)
            .at[cand.dem_indices]
            .add(pair_torque)
        )
        dem_load = RigidBodyLoad(dem_force, dem_torque)

        routes = self.splat.build(mp_x)
        grid_force, grid_ok = _scatter_mp_payload_to_grid(self.splat, routes, mp_force)

        mp_impulse = dt * mp_force
        grid_impulse = dt * grid_force
        dem_impulse = dt * dem_force
        dem_angular_impulse = dt * dem_torque

        mp_tot = compensated_sum(mp_force, axis=0)
        dem_tot = compensated_sum(dem_force, axis=0)
        grid_tot = compensated_sum(
            grid_force.reshape((self.splat.target_size, dim)), axis=0
        )
        lin_residual = mp_tot + dem_tot
        grid_scatter_residual = grid_tot - mp_tot

        mp_moment = compensated_sum(sphere_lever_torque(mp_x, mp_force, dim), axis=0)
        dem_moment = compensated_sum(
            sphere_lever_torque(dem_kinematics.position.astype(dtype), dem_force, dim)
            + dem_torque,
            axis=0,
        )
        ang_residual = mp_moment + dem_moment

        successful = (
            (~cand.overflow)
            & grid_ok
            & jnp.isfinite(dt)
            & (dt > 0.0)
            & jnp.all(jnp.isfinite(mp_force))
            & jnp.all(jnp.isfinite(dem_force))
            & jnp.all(jnp.isfinite(dem_torque))
            & jnp.all(jnp.isfinite(grid_force))
        )
        return SpatialMPMDEMEvaluation(
            candidates=cand,
            next_history=next_history,
            pair_normal_force=pair_fn,
            pair_tangential_force=pair_ft,
            pair_force=pair_force,
            pair_active=pair_active,
            pair_sliding=pair_sliding,
            mp_force=mp_force,
            mp_impulse=mp_impulse,
            grid_force=grid_force,
            grid_impulse=grid_impulse,
            dem_load=dem_load,
            dem_impulse=dem_impulse,
            dem_angular_impulse=dem_angular_impulse,
            linear_momentum_residual=lin_residual,
            angular_momentum_residual=ang_residual,
            grid_scatter_residual=grid_scatter_residual,
            net_force_defect=_safe_norm(lin_residual),
            net_torque_defect=_safe_norm(ang_residual),
            successful=successful,
        )

    def step_subcycled(
        self,
        mp_positions: ArrayLike,
        mp_velocities: ArrayLike,
        dem_kinematics: RigidSphereKinematics,
        history: SpatialMPMDEMContactHistory,
        step_size: ArrayLike,
        /,
        *,
        dem_substeps: int | None = None,
        dem_external_force: ArrayLike | None = None,
        mp_active: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> SpatialMPMDEMSubcycleResult:
        """Advance DEM and trial MPM kinematics over substeps and scatter exact MPM impulse."""
        if not isinstance(dem_kinematics, RigidSphereKinematics):
            raise TypeError("dem_kinematics must be a RigidSphereKinematics.")
        if not isinstance(history, SpatialMPMDEMContactHistory):
            raise TypeError("history must be a SpatialMPMDEMContactHistory.")
        if dem_substeps is None:
            substeps = self.dem_substeps
        else:
            if isinstance(dem_substeps, bool) or not isinstance(
                dem_substeps, (int, np.integer)
            ):
                raise TypeError("dem_substeps must be a positive static integer.")
            substeps = int(dem_substeps)
        if substeps <= 0:
            raise ValueError("dem_substeps must be positive.")

        mp_x = jnp.asarray(mp_positions)
        dtype = mp_x.dtype
        mp_v = jnp.asarray(mp_velocities, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        dt_sub = dt / jnp.asarray(substeps, dtype=dtype)
        dim = self.ambient_dimension
        ext_dem = (
            jnp.zeros_like(dem_kinematics.position, dtype=dtype)
            if dem_external_force is None
            else jnp.asarray(dem_external_force, dtype=dtype)
        )
        if ext_dem.shape != dem_kinematics.position.shape:
            raise ValueError("dem_external_force must match DEM position shape.")

        inv_m = self.spheres.inverse_masses.astype(dtype)
        inv_i = self.spheres.inverse_inertias.astype(dtype)
        mobile = (self.spheres.particles.active_mask & ~self.spheres.fixed_mask)[:, None]
        mp_mobile = (
            self.splat.source_active_mask
            if mp_active is None
            else self.splat.source_active_mask & jnp.asarray(mp_active, dtype=jnp.bool_)
        )[:, None]
        init_cand = self.build_candidates(
            mp_x, dem_kinematics.position, mp_active=mp_active, box=box
        )

        init_carry = _SubcycleCarry(
            mp_positions=mp_x,
            dem_kinematics=dem_kinematics,
            history=history,
            candidates=init_cand,
            mp_impulse=jnp.zeros_like(mp_x),
            dem_impulse=jnp.zeros_like(dem_kinematics.position, dtype=dtype),
            dem_angular_impulse=jnp.zeros_like(
                dem_kinematics.angular_velocity, dtype=dtype
            ),
            mp_origin_angular_impulse=jnp.zeros((self.angular_dimension,), dtype=dtype),
            dem_origin_angular_impulse=jnp.zeros((self.angular_dimension,), dtype=dtype),
            successful=jnp.asarray(True, dtype=jnp.bool_),
        )

        def substep_body(_: Array, carry: _SubcycleCarry) -> _SubcycleCarry:
            mp_x_sub = carry.mp_positions
            kin = carry.dem_kinematics
            cand = jax.lax.cond(
                carry.candidates.needs_rebuild(mp_x_sub, kin.position, box=box),
                lambda _: self.build_candidates(
                    mp_x_sub, kin.position, mp_active=mp_active, box=box
                ),
                lambda _: carry.candidates,
                operand=None,
            )
            _, _, pair_force, dem_arm, _, _, next_hist = self._evaluate_pair_contacts(
                mp_x_sub, mp_v, kin, cand, carry.history, dt_sub, box
            )
            mp_f = jnp.zeros_like(mp_x_sub).at[cand.mp_indices].add(pair_force)
            dem_f = jnp.zeros_like(kin.position).at[cand.dem_indices].add(-pair_force)
            pair_tau = sphere_lever_torque(dem_arm, -pair_force, dim)
            dem_tau = (
                jnp.zeros_like(kin.angular_velocity).at[cand.dem_indices].add(pair_tau)
            )
            sub_mp_origin_ang = compensated_sum(
                sphere_lever_torque(mp_x_sub, mp_f, dim), axis=0
            )
            sub_dem_origin_ang = compensated_sum(
                sphere_lever_torque(kin.position.astype(dtype), dem_f, dim) + dem_tau,
                axis=0,
            )
            next_v = jnp.where(
                mobile,
                kin.velocity + dt_sub * (dem_f + ext_dem) * inv_m[:, None],
                0.0,
            )
            next_x = jnp.where(mobile, kin.position + dt_sub * next_v, kin.position)
            next_w = jnp.where(
                mobile,
                kin.angular_velocity + dt_sub * dem_tau * inv_i[:, None],
                0.0,
            )
            next_mp_x = jnp.where(mp_mobile, mp_x_sub + dt_sub * mp_v, mp_x_sub)
            next_kin = RigidSphereKinematics(next_x, next_v, next_w)
            sub_ok = (
                carry.successful
                & (~cand.overflow)
                & jnp.all(jnp.isfinite(mp_f))
                & jnp.all(jnp.isfinite(next_x))
                & jnp.all(jnp.isfinite(next_v))
                & jnp.all(jnp.isfinite(next_w))
            )
            return _SubcycleCarry(
                mp_positions=next_mp_x,
                dem_kinematics=next_kin,
                history=next_hist,
                candidates=cand,
                mp_impulse=carry.mp_impulse + dt_sub * mp_f,
                dem_impulse=carry.dem_impulse + dt_sub * dem_f,
                dem_angular_impulse=carry.dem_angular_impulse + dt_sub * dem_tau,
                mp_origin_angular_impulse=carry.mp_origin_angular_impulse
                + dt_sub * sub_mp_origin_ang,
                dem_origin_angular_impulse=carry.dem_origin_angular_impulse
                + dt_sub * sub_dem_origin_ang,
                successful=sub_ok,
            )

        out = jax.lax.fori_loop(0, substeps, substep_body, init_carry)
        next_kin = out.dem_kinematics
        next_hist = out.history
        final_cand = out.candidates
        mp_imp = out.mp_impulse
        dem_imp = out.dem_impulse
        dem_ang_imp = out.dem_angular_impulse
        mp_origin_ang = out.mp_origin_angular_impulse
        dem_origin_ang = out.dem_origin_angular_impulse
        loop_ok = out.successful

        routes = self.splat.build(mp_x)
        grid_imp, grid_ok = _scatter_mp_payload_to_grid(self.splat, routes, mp_imp)

        mp_tot = compensated_sum(mp_imp, axis=0)
        dem_tot = compensated_sum(dem_imp, axis=0)
        grid_tot = compensated_sum(
            grid_imp.reshape((self.splat.target_size, dim)), axis=0
        )
        lin_defect = _safe_norm(mp_tot + dem_tot)
        grid_defect = _safe_norm(grid_tot - mp_tot)
        ang_defect = _safe_norm(mp_origin_ang + dem_origin_ang)

        successful = loop_ok & grid_ok & jnp.isfinite(dt) & (dt > 0.0)
        return SpatialMPMDEMSubcycleResult(
            next_dem_kinematics=next_kin,
            next_history=next_hist,
            candidates=final_cand,
            mp_impulse=mp_imp,
            grid_impulse=grid_imp,
            dem_impulse=dem_imp,
            dem_angular_impulse=dem_ang_imp,
            linear_momentum_defect=lin_defect,
            angular_momentum_defect=ang_defect,
            grid_scatter_defect=grid_defect,
            successful=successful,
        )


__all__ = [
    "SpatialMPMDEMCandidatePairs",
    "SpatialMPMDEMContactHistory",
    "SpatialMPMDEMCouplingPlan",
    "SpatialMPMDEMEvaluation",
    "SpatialMPMDEMSubcycleResult",
]
