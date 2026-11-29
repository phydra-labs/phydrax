#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Low-dissipation Mach-limited acoustic Riemann-SPH and one-sided Riemann walls."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse
from ._assembly import ParticleInteractionLedger
from ._bipartite_neighborhood import BipartiteNeighborhoodState
from ._core import ParticleDiscretization
from ._pairwise import (
    ParticleBox,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_operators import _resolve_kernel_gradient_and_mask, _validated_active_density
from ._wall import PreparedWallParticles, PrescribedWallMotion


WallNormalOrientation: TypeAlias = Literal["auto", "into-wall", "into-fluid"]


@final
class AcousticRiemannResult(StrictModule):
    """Conservative forces, density rates, and Riemann interface diagnostics."""

    force: Array
    acceleration: Array
    density_rate: Array
    pair_p_star: Array
    pair_u_star: Array
    pair_beta: Array
    pair_dissipation_pressure: Array
    net_force: Array
    dissipation_rate: Array


@final
class AcousticRiemannBipartiteResult(StrictModule):
    """Two-population impedance-weighted acoustic Riemann interaction result."""

    target_force: Array
    source_force: Array
    target_density_rate: Array
    source_density_rate: Array
    pair_p_star: Array
    pair_u_star: Array
    pair_beta: Array
    ledger: ParticleInteractionLedger


@final
class OneSidedRiemannWallResult(StrictModule):
    """One-sided boundary Riemann wall forces, density rate, reaction, and torque."""

    fluid_force: Array
    wall_reaction: Array
    fluid_density_rate: Array
    pair_p_star: Array
    pair_smoothing_length: Array
    wall_position: Array
    wall_velocity: Array
    ledger: ParticleInteractionLedger
    successful: Array

    def torque(self, reference_point: ArrayLike, /) -> Array:
        """Compute net hydrodynamic torque sum_w (x_w - x_ref) x F_w on the wall."""
        reference = jnp.asarray(reference_point, dtype=self.wall_position.dtype)
        dimension = self.wall_position.shape[-1]
        if reference.shape != (dimension,):
            raise ValueError(
                "Torque reference_point must match the wall ambient dimension."
            )
        arm = self.wall_position - reference[None, :]
        if dimension == 2:
            return compensated_sum(
                arm[:, 0] * self.wall_reaction[:, 1]
                - arm[:, 1] * self.wall_reaction[:, 0]
            )
        if dimension == 3:
            return compensated_sum(jnp.cross(arm, self.wall_reaction), axis=0)
        raise ValueError("Wall torque is defined in 2D and 3D.")


def _acoustic_riemann_star_state(
    rho_l: Array,
    rho_r: Array,
    c_l: Array,
    c_r: Array,
    p_l: Array,
    p_r: Array,
    v_l: Array,
    v_r: Array,
    displacement: Array,
    direction: Array,
    valid: Array,
    *,
    dissipation_limiter: float,
    sound_speed_floor: float,
    impedance_floor: float,
    gravity: Array | None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute impedance-weighted low-dissipation acoustic Riemann star states."""
    dtype = rho_l.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    z_l = rho_l * c_l
    z_r = rho_r * c_r
    z_sum = jnp.maximum(z_l + z_r, jnp.asarray(impedance_floor, dtype=dtype))
    # Pair direction points from right to left (x_L - x_R)/r; L->R normal is -direction.
    e_lr = -direction
    u_l = jnp.sum(v_l * e_lr, axis=-1)
    u_r = jnp.sum(v_r * e_lr, axis=-1)
    du = u_l - u_r
    dp_face = p_l - p_r
    if gravity is not None:
        dp_face = dp_face - half * (rho_l + rho_r) * jnp.sum(
            gravity[None, :] * displacement, axis=-1
        )
    u_star = (z_l * u_l + z_r * u_r + dp_face) / z_sum
    c_min = jnp.minimum(c_l, c_r)
    limiter = jnp.asarray(dissipation_limiter, dtype=dtype)
    beta_lim = jnp.minimum(limiter * jnp.maximum(du, zero), c_min)
    c_safe = jnp.maximum(c_min, jnp.asarray(sound_speed_floor, dtype=dtype))
    p_avg = (z_r * p_l + z_l * p_r) / z_sum
    p_diss = (z_l * z_r / z_sum) * (beta_lim / c_safe) * du
    p_star = p_avg + p_diss
    v_avg = half * (v_l + v_r)
    v_avg_n = jnp.sum(v_avg * e_lr, axis=-1)
    v_star = v_avg + (u_star - v_avg_n)[:, None] * e_lr
    return (
        jnp.where(valid, p_star, zero),
        jnp.where(valid, u_star, zero),
        jnp.where(valid, beta_lim, zero),
        jnp.where(valid, p_diss, zero),
        jnp.where(valid[:, None], v_star, zero),
    )


def _expand_per_particle_smoothing(
    value: ArrayLike,
    count: int,
    dtype: DTypeLike,
    name: str,
    /,
) -> Array:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.shape == ():
        return jnp.broadcast_to(arr, (count,))
    if arr.shape == (count,):
        return arr
    raise ValueError(f"{name} must be scalar or shape ({count},).")


def _orient_wall_normal(
    wall_normals: Array,
    displacement: Array,
    orientation: WallNormalOrientation,
    /,
) -> Array:
    dtype = wall_normals.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    norm_sq = jnp.sum(wall_normals * wall_normals, axis=-1)
    has_norm = norm_sq > zero
    unit_n = jnp.where(
        has_norm[:, None],
        wall_normals / jnp.sqrt(jnp.where(has_norm, norm_sq, one))[:, None],
        zero,
    )
    match orientation:
        case "into-wall":
            return unit_n
        case "into-fluid":
            return -unit_n
        case "auto":
            # displacement = x_f - x_w; positive dot means unit_n points into fluid.
            into_fluid = jnp.sum(displacement * unit_n, axis=-1) >= zero
            return jnp.where(into_fluid[:, None], -unit_n, unit_n)
        case _:
            assert_never(orientation)


@final
class AcousticRiemannSPHPlan(StrictModule, NonTrainableState):
    """Zhang-Hu-Adams (2017) low-dissipation Mach-limited acoustic Riemann-SPH."""

    dissipation_limiter: float = eqx.field(static=True)
    sound_speed_floor: float = eqx.field(static=True)
    impedance_floor: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        dissipation_limiter: float = 3.0,
        sound_speed_floor: float = 1e-12,
        impedance_floor: float = 1e-30,
        plan_id: str | None = None,
    ) -> None:
        limiter = float(dissipation_limiter)
        c_floor = float(sound_speed_floor)
        z_floor = float(impedance_floor)
        if not isfinite(limiter) or limiter < 0.0:
            raise ValueError("dissipation_limiter must be finite and non-negative.")
        if not isfinite(c_floor) or c_floor <= 0.0:
            raise ValueError("sound_speed_floor must be finite and positive.")
        if not isfinite(z_floor) or z_floor <= 0.0:
            raise ValueError("impedance_floor must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "acoustic-riemann-sph-plan",
                "dissipation_limiter": limiter,
                "sound_speed_floor": c_floor,
                "impedance_floor": z_floor,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.dissipation_limiter = limiter
        self.sound_speed_floor = c_floor
        self.impedance_floor = z_floor
        self.plan_id = identifier

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity: ArrayLike,
        density: ArrayLike,
        pressure: ArrayLike,
        sound_speed: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel | None = None,
        smoothing_length: ArrayLike | None = None,
        physical_pairs: ArrayLike | None = None,
        kernel_gradient: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> AcousticRiemannResult:
        """Evaluate pairwise-conservative acoustic Riemann forces and density rates."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        if not isinstance(pairs, ParticlePairRelation):
            raise TypeError("pairs must be a ParticlePairRelation.")
        if not isinstance(geometry, ParticlePairGeometry):
            raise TypeError("geometry must be a ParticlePairGeometry.")
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        count = particles.capacity
        dimension = particles.ambient_dimension
        vel = precision_.evaluation(velocity)
        rho = precision_.evaluation(density)
        press = precision_.evaluation(pressure)
        sound = precision_.evaluation(sound_speed)
        if vel.shape != (count, dimension):
            raise ValueError("velocity must have shape (particles, dimension).")
        if rho.shape != (count,) or press.shape != (count,) or sound.shape != (count,):
            raise ValueError(
                "density, pressure, and sound_speed must have shape (particles,)."
            )
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        active = particles.active_mask
        safe_rho = _validated_active_density(rho, active)
        sound = eqx.error_if(
            sound,
            jnp.any(jnp.where(active, (~jnp.isfinite(sound)) | (sound <= zero), False)),
            "Active particle sound speeds must be finite and positive.",
        )
        safe_sound = jnp.where(active, sound, jnp.asarray(1.0, dtype=dtype))
        gravity_arr: Array | None = None
        if gravity is not None:
            gravity_arr = jnp.asarray(gravity, dtype=dtype)
            if gravity_arr.shape != (dimension,):
                raise ValueError("gravity must match particle ambient dimension.")
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs,
            geometry,
            kernel,
            smoothing_length,
            physical_pairs,
            kernel_gradient,
            precision_,
        )
        left = pairs.left_indices
        right = pairs.right_indices
        valid = valid & active[left] & active[right] & (geometry.distance > zero)
        masses = precision_.evaluation(particles.safe_masses)
        volume = jnp.where(active, masses / safe_rho, zero)
        displacement = precision_.evaluation(geometry.displacement)
        direction = precision_.evaluation(geometry.direction)
        p_star, u_star, beta_lim, p_diss, v_star = _acoustic_riemann_star_state(
            safe_rho[left],
            safe_rho[right],
            safe_sound[left],
            safe_sound[right],
            press[left],
            press[right],
            vel[left],
            vel[right],
            displacement,
            direction,
            valid,
            dissipation_limiter=self.dissipation_limiter,
            sound_speed_floor=self.sound_speed_floor,
            impedance_floor=self.impedance_floor,
            gravity=gravity_arr,
        )
        pair_vol = volume[left] * volume[right]
        pair_force = jnp.where(
            valid[:, None],
            (-two * pair_vol * p_star)[:, None] * grad_w,
            zero,
        )
        pair_force_diss = jnp.where(
            valid[:, None],
            (-two * pair_vol * p_diss)[:, None] * grad_w,
            zero,
        )
        force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation(pair_force),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        force = jnp.where(active[:, None], force, zero)
        left_drho = (
            two
            * safe_rho[left]
            * volume[right]
            * jnp.sum((vel[left] - v_star) * grad_w, axis=-1)
        )
        right_drho = (
            two
            * safe_rho[right]
            * volume[left]
            * jnp.sum((v_star - vel[right]) * grad_w, axis=-1)
        )
        density_rate = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(left_drho),
                precision_.accumulation(right_drho),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        density_rate = jnp.where(active, density_rate, zero)
        acceleration = jnp.where(active[:, None], force / masses[:, None], zero)
        dv = vel[left] - vel[right]
        diss_power = precision_.certification(
            jnp.where(valid, jnp.sum(dv * pair_force_diss, axis=-1), zero)
        )
        return AcousticRiemannResult(
            force=precision_.output(force),
            acceleration=precision_.output(acceleration),
            density_rate=precision_.output(density_rate),
            pair_p_star=precision_.output(p_star),
            pair_u_star=precision_.output(u_star),
            pair_beta=precision_.output(beta_lim),
            pair_dissipation_pressure=precision_.output(p_diss),
            net_force=compensated_sum(precision_.certification(force), axis=0),
            dissipation_rate=-compensated_sum(diss_power),
        )

    def evaluate_bipartite(
        self,
        target_particles: ParticleDiscretization,
        source_particles: ParticleDiscretization,
        relation_state: BipartiteNeighborhoodState,
        target_position: ArrayLike,
        source_position: ArrayLike,
        target_velocity: ArrayLike,
        source_velocity: ArrayLike,
        target_density: ArrayLike,
        source_density: ArrayLike,
        target_pressure: ArrayLike,
        source_pressure: ArrayLike,
        target_sound_speed: ArrayLike,
        source_sound_speed: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        target_smoothing_length: ArrayLike,
        source_smoothing_length: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        box: ParticleBox | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> AcousticRiemannBipartiteResult:
        """Evaluate impedance-weighted Riemann exchange across two particle phases."""
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        x_t = precision_.evaluation(target_position)
        x_s = precision_.evaluation(source_position)
        v_t = precision_.evaluation(target_velocity)
        v_s = precision_.evaluation(source_velocity)
        rho_t = _validated_active_density(
            precision_.evaluation(target_density), target_particles.active_mask
        )
        rho_s = _validated_active_density(
            precision_.evaluation(source_density), source_particles.active_mask
        )
        p_t = precision_.evaluation(target_pressure)
        p_s = precision_.evaluation(source_pressure)
        c_t = precision_.evaluation(target_sound_speed)
        c_s = precision_.evaluation(source_sound_speed)
        dtype = x_t.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        h_t = _expand_per_particle_smoothing(
            target_smoothing_length,
            target_particles.capacity,
            dtype,
            "target_smoothing_length",
        )
        h_s = _expand_per_particle_smoothing(
            target_smoothing_length
            if source_smoothing_length is None
            else source_smoothing_length,
            source_particles.capacity,
            dtype,
            "source_smoothing_length",
        )
        relation = relation_state.relation
        ti = relation.target_indices
        sj = relation.source_indices
        displacement = x_t[ti] - x_s[sj]
        if box is not None:
            displacement = box.minimum_image(displacement)
        dist_sq = jnp.sum(displacement * displacement, axis=-1)
        distance = jnp.where(
            dist_sq > zero,
            jnp.sqrt(jnp.where(dist_sq > zero, dist_sq, one)),
            zero,
        )
        h_ij = jnp.maximum(h_t[ti], h_s[sj])
        valid = (
            jnp.asarray(relation_state.successful, dtype=jnp.bool_)
            & relation.valid
            & target_particles.active_mask[ti]
            & source_particles.active_mask[sj]
            & (distance > zero)
            & (distance < kernel.support_radius(h_ij))
        )
        safe_dist = jnp.where(valid, distance, one)
        direction = jnp.where(valid[:, None], displacement / safe_dist[:, None], zero)
        grad_w = precision_.evaluation(kernel.gradient(displacement, distance, h_ij))
        gravity_arr = None if gravity is None else jnp.asarray(gravity, dtype=dtype)
        p_star, u_star, beta_lim, _, v_star = _acoustic_riemann_star_state(
            rho_t[ti],
            rho_s[sj],
            c_t[ti],
            c_s[sj],
            p_t[ti],
            p_s[sj],
            v_t[ti],
            v_s[sj],
            displacement,
            direction,
            valid,
            dissipation_limiter=self.dissipation_limiter,
            sound_speed_floor=self.sound_speed_floor,
            impedance_floor=self.impedance_floor,
            gravity=gravity_arr,
        )
        vol_t = precision_.evaluation(target_particles.safe_masses) / rho_t
        vol_s = precision_.evaluation(source_particles.safe_masses) / rho_s
        pair_force = jnp.where(
            valid[:, None],
            (-two * vol_t[ti] * vol_s[sj] * p_star)[:, None] * grad_w,
            zero,
        )
        target_force = jnp.zeros_like(x_t).at[ti].add(pair_force)
        source_force = jnp.zeros_like(x_s).at[sj].add(-pair_force)
        drho_t_pair = jnp.where(
            valid,
            two * rho_t[ti] * vol_s[sj] * jnp.sum((v_t[ti] - v_star) * grad_w, axis=-1),
            zero,
        )
        drho_s_pair = jnp.where(
            valid,
            two * rho_s[sj] * vol_t[ti] * jnp.sum((v_star - v_s[sj]) * grad_w, axis=-1),
            zero,
        )
        target_drho = (
            jnp.zeros((target_particles.capacity,), dtype=dtype).at[ti].add(drho_t_pair)
        )
        source_drho = (
            jnp.zeros((source_particles.capacity,), dtype=dtype).at[sj].add(drho_s_pair)
        )
        ledger = ParticleInteractionLedger.from_forces(
            target_force,
            source_force,
            v_t,
            v_s,
            jnp.sum(valid),
        )
        return AcousticRiemannBipartiteResult(
            target_force=precision_.output(target_force),
            source_force=precision_.output(source_force),
            target_density_rate=precision_.output(target_drho),
            source_density_rate=precision_.output(source_drho),
            pair_p_star=precision_.output(p_star),
            pair_u_star=precision_.output(u_star),
            pair_beta=precision_.output(beta_lim),
            ledger=ledger,
        )


@final
class OneSidedRiemannWallPlan(StrictModule, NonTrainableState):
    """One-sided acoustic Riemann wall/FSI boundary with h_ij = max(h_i, h_j) (Zhang et al. 2017)."""

    dissipation_limiter: float = eqx.field(static=True)
    kinematic_viscosity: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    normal_orientation: WallNormalOrientation = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        dissipation_limiter: float = 3.0,
        kinematic_viscosity: float = 0.0,
        regularization: float = 0.01,
        normal_orientation: WallNormalOrientation = "auto",
        plan_id: str | None = None,
    ) -> None:
        limiter = float(dissipation_limiter)
        nu = float(kinematic_viscosity)
        reg = float(regularization)
        orientation = parse(
            normal_orientation, WallNormalOrientation, "normal_orientation"
        )
        if not isfinite(limiter) or limiter < 0.0:
            raise ValueError("dissipation_limiter must be finite and non-negative.")
        if not isfinite(nu) or nu < 0.0:
            raise ValueError("kinematic_viscosity must be finite and non-negative.")
        if not isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "one-sided-riemann-wall-plan",
                "dissipation_limiter": limiter,
                "kinematic_viscosity": nu,
                "regularization": reg,
                "normal_orientation": orientation,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.dissipation_limiter = limiter
        self.kinematic_viscosity = nu
        self.regularization = reg
        self.normal_orientation = orientation
        self.plan_id = identifier

    def evaluate(
        self,
        wall: PreparedWallParticles,
        relation_state: BipartiteNeighborhoodState,
        fluid_position: ArrayLike,
        fluid_velocity: ArrayLike,
        fluid_density: ArrayLike,
        fluid_pressure: ArrayLike,
        fluid_sound_speed: ArrayLike,
        fluid_mass: ArrayLike,
        kernel: AbstractSPHSmoothingKernel,
        fluid_smoothing_length: ArrayLike,
        /,
        *,
        wall_smoothing_length: ArrayLike | None = None,
        time: ArrayLike = 0.0,
        args: object = None,
        motion: PrescribedWallMotion | None = None,
        gravity: ArrayLike | None = None,
        box: ParticleBox | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> OneSidedRiemannWallResult:
        """Evaluate one-sided Riemann wall forces without wall-pressure extrapolation."""
        if not isinstance(wall, PreparedWallParticles):
            raise TypeError("wall must be a PreparedWallParticles instance.")
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        relation_ok = jnp.asarray(relation_state.successful, dtype=jnp.bool_)
        relation = relation_state.relation
        fluid_x = precision_.evaluation(fluid_position)
        fluid_v = precision_.evaluation(fluid_velocity)
        density = precision_.evaluation(fluid_density)
        pressure = precision_.evaluation(fluid_pressure)
        sound = precision_.evaluation(fluid_sound_speed)
        mass = precision_.evaluation(fluid_mass)
        dtype = fluid_x.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        fluid_count = fluid_x.shape[0]
        wall_count = wall.positions.shape[0]
        motion_ = PrescribedWallMotion.stationary() if motion is None else motion
        time_ = jnp.asarray(time, dtype=dtype)
        wall_x = precision_.evaluation(motion_.position(time_, wall.positions, args))
        wall_v = precision_.evaluation(motion_.velocity(time_, wall.positions, args))
        wall_a = precision_.evaluation(motion_.acceleration(time_, wall.positions, args))
        wall_n = precision_.evaluation(
            motion_.normal(time_, wall.normals.astype(dtype), args)
        )

        h_f = _expand_per_particle_smoothing(
            fluid_smoothing_length, fluid_count, dtype, "fluid_smoothing_length"
        )
        h_w = _expand_per_particle_smoothing(
            fluid_smoothing_length
            if wall_smoothing_length is None
            else wall_smoothing_length,
            wall_count,
            dtype,
            "wall_smoothing_length",
        )
        target = relation.target_indices
        source = relation.source_indices
        displacement = fluid_x[target] - wall_x[source]
        if box is not None:
            displacement = box.minimum_image(displacement)
        dist_sq = jnp.sum(displacement * displacement, axis=-1)
        distance = jnp.where(
            dist_sq > zero,
            jnp.sqrt(jnp.where(dist_sq > zero, dist_sq, one)),
            zero,
        )
        h_ij = jnp.maximum(h_f[target], h_w[source])
        valid = (
            relation_ok
            & relation.valid
            & (distance > zero)
            & (distance < kernel.support_radius(h_ij))
        )
        grad_w = precision_.evaluation(kernel.gradient(displacement, distance, h_ij))
        n_into_wall = _orient_wall_normal(
            wall_n[source],
            displacement,
            self.normal_orientation,
        )
        rel_vel = fluid_v[target] - wall_v[source]
        u_approach = jnp.sum(rel_vel * n_into_wall, axis=-1)
        limiter = jnp.asarray(self.dissipation_limiter, dtype=dtype)
        beta_lim = jnp.minimum(limiter * jnp.maximum(u_approach, zero), sound[target])
        gravity_vec = (
            jnp.zeros((fluid_x.shape[-1],), dtype=dtype)
            if gravity is None
            else jnp.asarray(gravity, dtype=dtype)
        )
        # Midpoint hydrostatic head: p_w = p_f + rho_f (g - a_w) . (x_w - x_f),
        # so p_star_hydro = 0.5 * (p_f + p_w) = p_f + 0.5 * rho_f (g - a_w) . (-displacement).
        p_hydro = (
            half
            * density[target]
            * jnp.sum((gravity_vec[None, :] - wall_a[source]) * (-displacement), axis=-1)
        )
        p_star = pressure[target] + p_hydro + density[target] * beta_lim * u_approach
        fluid_volume = mass / density
        wall_volume = wall.volumes.astype(dtype)
        pair_force = (-two * fluid_volume[target] * wall_volume[source] * p_star)[
            :, None
        ] * grad_w
        if self.kinematic_viscosity > 0.0:
            radial = jnp.sum(displacement * grad_w, axis=-1)
            denom = (
                distance * distance
                + jnp.asarray(self.regularization, dtype=dtype) * h_ij * h_ij
            )
            visc_scalar = (
                two
                * jnp.asarray(self.kinematic_viscosity, dtype=dtype)
                * density[target]
                * (fluid_volume[target] * wall_volume[source])
                * two
                * radial
                / denom
            )
            pair_force = pair_force + visc_scalar[:, None] * rel_vel
        pair_force = jnp.where(valid[:, None], pair_force, zero)
        fluid_force = jnp.zeros_like(fluid_x).at[target].add(pair_force)
        wall_reaction = jnp.zeros_like(wall_x).at[source].add(-pair_force)
        drho_pair = jnp.where(
            valid,
            two
            * density[target]
            * wall_volume[source]
            * jnp.sum(rel_vel * grad_w, axis=-1),
            zero,
        )
        fluid_density_rate = (
            jnp.zeros((fluid_count,), dtype=dtype).at[target].add(drho_pair)
        )
        ledger = ParticleInteractionLedger.from_forces(
            fluid_force,
            wall_reaction,
            fluid_v,
            wall_v,
            jnp.sum(valid),
        )
        successful = (
            relation_ok
            & jnp.all(jnp.isfinite(fluid_force))
            & jnp.all(jnp.isfinite(wall_reaction))
            & jnp.all(jnp.isfinite(fluid_density_rate))
        )
        return OneSidedRiemannWallResult(
            fluid_force=precision_.output(fluid_force),
            wall_reaction=precision_.output(wall_reaction),
            fluid_density_rate=precision_.output(fluid_density_rate),
            pair_p_star=precision_.output(jnp.where(valid, p_star, zero)),
            pair_smoothing_length=precision_.output(h_ij),
            wall_position=precision_.output(wall_x),
            wall_velocity=precision_.output(wall_v),
            ledger=ledger,
            successful=successful,
        )


__all__ = [
    "AcousticRiemannBipartiteResult",
    "AcousticRiemannResult",
    "AcousticRiemannSPHPlan",
    "OneSidedRiemannWallPlan",
    "OneSidedRiemannWallResult",
    "WallNormalOrientation",
]
