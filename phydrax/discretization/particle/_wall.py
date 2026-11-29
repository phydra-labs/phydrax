#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal, Self, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse
from ._assembly import ParticleInteractionLedger
from ._bipartite_neighborhood import BipartiteNeighborhoodState
from ._core import ParticleDiscretization, ParticleSetPlan
from ._pairwise import ParticleBox
from ._smoothing import AbstractSPHSmoothingKernel


WallSlipPolicy: TypeAlias = Literal["no-slip", "free-slip"]


@final
class WallParticleQualityReport(StrictModule):
    particle_count: int = eqx.field(static=True)
    minimum_volume: Array
    maximum_volume: Array
    minimum_spacing: Array
    normal_defect: Array
    report_id: str = eqx.field(static=True)


@final
class PreparedWallParticles(StrictModule, NonTrainableState):
    positions: Array
    normals: Array
    volumes: Array
    particles: ParticleDiscretization
    quality: WallParticleQualityReport
    prepared_id: str = eqx.field(static=True)


@final
class WallParticleGenerationPlan(StrictModule, NonTrainableState):
    geometry: Any
    kernel: AbstractSPHSmoothingKernel
    spacing: float = eqx.field(static=True)
    smoothing_length: float = eqx.field(static=True)
    layers: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        geometry: Any,
        kernel: AbstractSPHSmoothingKernel,
        spacing: float,
        smoothing_length: float,
        /,
        *,
        layers: int = 2,
    ) -> None:
        spacing_ = float(spacing)
        smoothing = float(smoothing_length)
        layers_ = int(layers)
        if spacing_ <= 0.0 or smoothing <= 0.0 or layers_ <= 0:
            raise ValueError(
                "Wall spacing, smoothing length, and layers must be positive."
            )
        if kernel.dimension <= 0:
            raise ValueError("Wall kernel dimension must be positive.")
        self.geometry = geometry
        self.kernel = kernel
        self.spacing = spacing_
        self.smoothing_length = smoothing
        self.layers = layers_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "wall-particle-generation",
                "kernel": kernel.kernel_id,
                "spacing": spacing_,
                "smoothing_length": smoothing,
                "layers": layers_,
            }
        )

    def prepare(self) -> PreparedWallParticles:
        bounds = np.asarray(self.geometry.bounds, dtype=np.float64)
        if bounds.shape != (2, self.kernel.dimension):
            raise ValueError("Geometry bounds must have shape (2, dimension).")
        axes = tuple(
            np.arange(bounds[0, axis], bounds[1, axis] + 0.5 * self.spacing, self.spacing)
            for axis in range(self.kernel.dimension)
        )
        grid = np.meshgrid(*axes, indexing="ij")
        candidates = np.stack(tuple(axis.reshape(-1) for axis in grid), axis=-1)
        field = np.asarray(self.geometry.signed_distance(jnp.asarray(candidates)))
        selected = np.abs(field) <= 0.55 * self.spacing
        if not np.any(selected):
            raise ValueError("Wall generation found no boundary samples.")
        surface_candidates = candidates[selected]
        distance = field[selected]
        normal = np.asarray(
            self.geometry.boundary_normal(jnp.asarray(surface_candidates)),
            dtype=np.float64,
        )
        surface = surface_candidates - distance[:, None] * normal
        positions = np.concatenate(
            tuple(
                surface + layer * self.spacing * normal for layer in range(self.layers)
            ),
            axis=0,
        )
        normals = np.concatenate((normal,) * self.layers, axis=0)
        quantized = np.round(positions / (0.1 * self.spacing)).astype(np.int64)
        _, unique = np.unique(quantized, axis=0, return_index=True)
        positions = positions[np.sort(unique)]
        normals = normals[np.sort(unique)]
        displacement = positions[:, None, :] - positions[None, :, :]
        distance_matrix = np.sqrt(np.sum(displacement * displacement, axis=-1))
        kernel_sum = np.sum(
            np.asarray(
                self.kernel.value(jnp.asarray(distance_matrix), self.smoothing_length)
            ),
            axis=1,
        )
        if np.any(kernel_sum <= 0.0) or np.any(~np.isfinite(kernel_sum)):
            raise ValueError("Wall volume kernel sum is invalid.")
        volumes = 1.0 / kernel_sum
        pair_distance = np.where(
            np.eye(positions.shape[0], dtype=np.bool_), np.inf, distance_matrix
        )
        minimum_spacing = np.min(pair_distance)
        normal_norm = np.sqrt(np.sum(normals * normals, axis=-1))
        normal_defect = np.max(np.abs(normal_norm - 1.0))
        particles = ParticleSetPlan(
            np.arange(positions.shape[0]),
            volumes,
            ambient_dimension=self.kernel.dimension,
            name="wall-particles",
        ).prepare()
        report_id = canonical_fingerprint(
            {
                "kind": "wall-particle-quality",
                "plan": self.plan_id,
                "particle_count": positions.shape[0],
                "minimum_volume": float(np.min(volumes)),
                "maximum_volume": float(np.max(volumes)),
                "minimum_spacing": float(minimum_spacing),
                "normal_defect": float(normal_defect),
            }
        )
        quality = WallParticleQualityReport(
            positions.shape[0],
            jnp.asarray(np.min(volumes)),
            jnp.asarray(np.max(volumes)),
            jnp.asarray(minimum_spacing),
            jnp.asarray(normal_defect),
            report_id,
        )
        prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-wall-particles",
                "plan": self.plan_id,
                "particles": particles.prepared_id,
                "quality": report_id,
            }
        )
        return PreparedWallParticles(
            jnp.asarray(positions),
            jnp.asarray(normals),
            jnp.asarray(volumes),
            particles,
            quality,
            prepared_id,
        )


def _rotate_rigid_offset(
    offset: Array, angular_velocity: Array, elapsed: Array, dimension: int, /
) -> Array:
    if dimension == 2:
        angle = angular_velocity * elapsed
        cosine = jnp.cos(angle)
        sine = jnp.sin(angle)
        return jnp.stack(
            (
                cosine * offset[..., 0] - sine * offset[..., 1],
                sine * offset[..., 0] + cosine * offset[..., 1],
            ),
            axis=-1,
        )
    phi = angular_velocity * elapsed
    dtype = offset.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    phi_sq = jnp.sum(phi * phi)
    eps_sq = jnp.asarray(1e-8, dtype=dtype)
    non_small = phi_sq > eps_sq
    safe_phi_sq = jnp.where(non_small, phi_sq, one)
    theta = jnp.sqrt(safe_phi_sq)
    c1 = jnp.where(
        non_small,
        jnp.sin(theta) / theta,
        one
        - phi_sq / jnp.asarray(6.0, dtype=dtype)
        + (phi_sq * phi_sq) / jnp.asarray(120.0, dtype=dtype),
    )
    c2 = jnp.where(
        non_small,
        (one - jnp.cos(theta)) / safe_phi_sq,
        jnp.asarray(0.5, dtype=dtype)
        - phi_sq / jnp.asarray(24.0, dtype=dtype)
        + (phi_sq * phi_sq) / jnp.asarray(720.0, dtype=dtype),
    )
    phi_broadcast = jnp.broadcast_to(phi, offset.shape)
    first_cross = jnp.cross(phi_broadcast, offset)
    second_cross = jnp.cross(phi_broadcast, first_cross)
    return offset + c1 * first_cross + c2 * second_cross


@final
class _StationaryWallPosition(StrictModule, NonTrainableState):
    def __call__(self, time: Array, reference: Array, args: Any, /) -> Array:
        del time, args
        return reference


@final
class _StationaryWallZero(StrictModule, NonTrainableState):
    def __call__(self, time: Array, reference: Array, args: Any, /) -> Array:
        del time, args
        return jnp.zeros_like(reference)


@final
class _RotatingWallPosition(StrictModule, NonTrainableState):
    center: Array
    angular_velocity: Array
    dimension: int = eqx.field(static=True)
    reference_time: float = eqx.field(static=True)

    def __call__(self, time: Array, reference: Array, args: Any, /) -> Array:
        del args
        if reference.ndim < 1 or reference.shape[-1] != self.dimension:
            raise ValueError("Wall reference positions must match rotation dimension.")
        center = jnp.broadcast_to(self.center.astype(reference.dtype), reference.shape)
        omega = self.angular_velocity.astype(reference.dtype)
        elapsed = jnp.asarray(time, dtype=reference.dtype) - jnp.asarray(
            self.reference_time, dtype=reference.dtype
        )
        rotated = _rotate_rigid_offset(reference - center, omega, elapsed, self.dimension)
        return center + rotated


@final
class _RotatingWallVelocity(StrictModule, NonTrainableState):
    center: Array
    angular_velocity: Array
    dimension: int = eqx.field(static=True)
    reference_time: float = eqx.field(static=True)

    def __call__(self, time: Array, reference: Array, args: Any, /) -> Array:
        del args
        if reference.ndim < 1 or reference.shape[-1] != self.dimension:
            raise ValueError("Wall reference positions must match rotation dimension.")
        center = jnp.broadcast_to(self.center.astype(reference.dtype), reference.shape)
        omega = self.angular_velocity.astype(reference.dtype)
        elapsed = jnp.asarray(time, dtype=reference.dtype) - jnp.asarray(
            self.reference_time, dtype=reference.dtype
        )
        rotated = _rotate_rigid_offset(reference - center, omega, elapsed, self.dimension)
        if self.dimension == 2:
            return omega * jnp.stack((-rotated[..., 1], rotated[..., 0]), axis=-1)
        return jnp.cross(jnp.broadcast_to(omega, rotated.shape), rotated)


@final
class _RotatingWallAcceleration(StrictModule, NonTrainableState):
    center: Array
    angular_velocity: Array
    dimension: int = eqx.field(static=True)
    reference_time: float = eqx.field(static=True)

    def __call__(self, time: Array, reference: Array, args: Any, /) -> Array:
        del args
        if reference.ndim < 1 or reference.shape[-1] != self.dimension:
            raise ValueError("Wall reference positions must match rotation dimension.")
        center = jnp.broadcast_to(self.center.astype(reference.dtype), reference.shape)
        omega = self.angular_velocity.astype(reference.dtype)
        elapsed = jnp.asarray(time, dtype=reference.dtype) - jnp.asarray(
            self.reference_time, dtype=reference.dtype
        )
        rotated = _rotate_rigid_offset(reference - center, omega, elapsed, self.dimension)
        if self.dimension == 2:
            return -(omega**2) * rotated
        omega_broadcast = jnp.broadcast_to(omega, rotated.shape)
        return jnp.cross(omega_broadcast, jnp.cross(omega_broadcast, rotated))


@final
class _RotatingWallNormal(StrictModule, NonTrainableState):
    angular_velocity: Array
    dimension: int = eqx.field(static=True)
    reference_time: float = eqx.field(static=True)

    def __call__(self, time: Array, reference_normal: Array, args: Any, /) -> Array:
        del args
        if reference_normal.ndim < 1 or reference_normal.shape[-1] != self.dimension:
            raise ValueError("Wall reference normals must match rotation dimension.")
        omega = self.angular_velocity.astype(reference_normal.dtype)
        elapsed = jnp.asarray(time, dtype=reference_normal.dtype) - jnp.asarray(
            self.reference_time, dtype=reference_normal.dtype
        )
        return _rotate_rigid_offset(reference_normal, omega, elapsed, self.dimension)


@final
class PrescribedWallMotion(StrictModule, NonTrainableState):
    position: Callable[[Array, Array, Any], Array]
    velocity: Callable[[Array, Array, Any], Array]
    acceleration: Callable[[Array, Array, Any], Array]
    motion_id: str = eqx.field(static=True)
    normal: Callable[[Array, Array, Any], Array] = eqx.field(
        default_factory=_StationaryWallPosition
    )

    @classmethod
    def stationary(cls) -> Self:
        identity = _StationaryWallPosition()
        zero = _StationaryWallZero()
        return cls(identity, zero, zero, "wall-motion:stationary", identity)

    @classmethod
    def rotating(
        cls,
        center: ArrayLike,
        angular_velocity: ArrayLike,
        /,
        *,
        reference_time: float = 0.0,
    ) -> Self:
        center_host = np.asarray(center, dtype=np.float64)
        if center_host.ndim != 1 or center_host.shape[0] not in (2, 3):
            raise ValueError("Rotating wall center must be a 2D or 3D vector.")
        if not np.all(np.isfinite(center_host)):
            raise ValueError("Rotating wall center must be finite.")
        ref_time = float(reference_time)
        if not np.isfinite(ref_time):
            raise ValueError("reference_time must be finite.")
        dimension = center_host.shape[0]
        omega_host = np.asarray(angular_velocity, dtype=np.float64)
        if not np.all(np.isfinite(omega_host)):
            raise ValueError("Rotating wall angular_velocity must be finite.")
        if dimension == 2:
            if omega_host.ndim == 0 or omega_host.shape == (1,):
                omega_host = omega_host.reshape(())
            else:
                raise ValueError("2D rotating wall angular_velocity must be a scalar.")
        elif omega_host.shape != (3,):
            raise ValueError("3D rotating wall angular_velocity must have shape (3,).")
        center_arr = jnp.asarray(center_host)
        omega_arr = jnp.asarray(omega_host)
        motion_id = canonical_fingerprint(
            {
                "kind": "wall-motion:rotating",
                "dimension": dimension,
                "center": array_tree_fingerprint(center_host),
                "angular_velocity": array_tree_fingerprint(omega_host),
                "reference_time": ref_time,
            }
        )
        return cls(
            _RotatingWallPosition(center_arr, omega_arr, dimension, ref_time),
            _RotatingWallVelocity(center_arr, omega_arr, dimension, ref_time),
            _RotatingWallAcceleration(center_arr, omega_arr, dimension, ref_time),
            motion_id,
            _RotatingWallNormal(omega_arr, dimension, ref_time),
        )


@final
class AdamiWallBoundaryPlan(StrictModule, NonTrainableState):
    material: Any
    slip: WallSlipPolicy = eqx.field(static=True)
    atmospheric_pressure: float = eqx.field(static=True)
    kinematic_viscosity: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        material: Any,
        /,
        *,
        slip: WallSlipPolicy = "no-slip",
        atmospheric_pressure: float = 0.0,
        kinematic_viscosity: float = 0.0,
    ) -> None:
        slip = parse(slip, WallSlipPolicy, "slip")
        if (
            not np.isfinite(atmospheric_pressure)
            or not np.isfinite(kinematic_viscosity)
            or kinematic_viscosity < 0.0
        ):
            raise ValueError("Wall pressure and viscosity must be finite and valid.")
        self.material = material
        self.slip = slip
        self.atmospheric_pressure = float(atmospheric_pressure)
        self.kinematic_viscosity = float(kinematic_viscosity)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "adami-wall-boundary",
                "material": material.material_id,
                "slip": slip,
                "atmospheric_pressure": atmospheric_pressure,
                "kinematic_viscosity": kinematic_viscosity,
            }
        )


@final
class WallInteractionResult(StrictModule):
    fluid_force: Array
    wall_reaction: Array
    wall_pressure: Array
    wall_density: Array
    wall_velocity: Array
    support_denominator: Array
    ledger: ParticleInteractionLedger
    successful: Array
    wall_position: Array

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
            return jnp.sum(
                arm[:, 0] * self.wall_reaction[:, 1]
                - arm[:, 1] * self.wall_reaction[:, 0]
            )
        if dimension == 3:
            return jnp.sum(jnp.cross(arm, self.wall_reaction), axis=0)
        raise ValueError("Wall torque is defined in 2D and 3D.")


def evaluate_wall_interaction(
    plan: AdamiWallBoundaryPlan,
    wall: PreparedWallParticles,
    relation_state: BipartiteNeighborhoodState,
    fluid_position: ArrayLike,
    fluid_velocity: ArrayLike,
    fluid_density: ArrayLike,
    fluid_pressure: ArrayLike,
    fluid_mass: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    /,
    *,
    time: ArrayLike = 0.0,
    args: Any = None,
    motion: PrescribedWallMotion | None = None,
    gravity: ArrayLike | None = None,
    box: ParticleBox | None = None,
) -> WallInteractionResult:
    relation_ok = jnp.asarray(relation_state.successful, dtype=jnp.bool_)
    relation = relation_state.relation
    fluid_x = jnp.asarray(fluid_position)
    fluid_v = jnp.asarray(fluid_velocity)
    density = jnp.asarray(fluid_density)
    pressure = jnp.asarray(fluid_pressure)
    mass = jnp.asarray(fluid_mass)
    motion_ = PrescribedWallMotion.stationary() if motion is None else motion
    time_ = jnp.asarray(time, dtype=fluid_x.dtype)
    wall_x = motion_.position(time_, wall.positions, args)
    wall_v = motion_.velocity(time_, wall.positions, args)
    wall_a = motion_.acceleration(time_, wall.positions, args)
    wall_n = motion_.normal(time_, wall.normals.astype(fluid_x.dtype), args)
    target = relation.target_indices
    source = relation.source_indices
    displacement = fluid_x[target] - wall_x[source]
    if box is not None:
        displacement = box.minimum_image(displacement)
    dist_sq = jnp.sum(displacement * displacement, axis=-1)
    zero = jnp.asarray(0.0, dtype=dist_sq.dtype)
    one = jnp.asarray(1.0, dtype=dist_sq.dtype)
    distance = jnp.where(
        dist_sq > zero,
        jnp.sqrt(jnp.where(dist_sq > zero, dist_sq, one)),
        zero,
    )
    valid = (
        relation_ok
        & relation.valid
        & (distance < kernel.support_radius(smoothing_length))
    )
    weights = jnp.where(valid, kernel.value(distance, smoothing_length), 0.0)
    fluid_volume = mass / density
    gravity_ = (
        jnp.zeros((fluid_x.shape[-1],), dtype=fluid_x.dtype)
        if gravity is None
        else jnp.asarray(gravity, dtype=fluid_x.dtype)
    )
    hydrostatic = jnp.sum((gravity_[None, :] - wall_a[source]) * (-displacement), axis=-1)
    denominator = (
        jnp.zeros((wall.positions.shape[0],), dtype=fluid_x.dtype)
        .at[source]
        .add(fluid_volume[target] * weights)
    )
    pressure_numerator = (
        jnp.zeros_like(denominator)
        .at[source]
        .add(
            fluid_volume[target]
            * (pressure[target] + density[target] * hydrostatic)
            * weights
        )
    )
    safe_denominator = jnp.where(denominator > 0.0, denominator, 1.0)
    wall_pressure = jnp.where(
        denominator > 0.0,
        pressure_numerator / safe_denominator,
        jnp.asarray(plan.atmospheric_pressure, dtype=fluid_x.dtype),
    )
    wall_density = plan.material.density_from_pressure(wall_pressure)
    velocity_numerator = (
        jnp.zeros_like(wall_v)
        .at[source]
        .add(fluid_volume[target, None] * fluid_v[target] * weights[:, None])
    )
    averaged_velocity = velocity_numerator / safe_denominator[:, None]
    match plan.slip:
        case "no-slip":
            ghost_velocity = 2.0 * wall_v - averaged_velocity
        case "free-slip":
            relative = averaged_velocity - wall_v
            ghost_velocity = (
                averaged_velocity
                - 2.0 * jnp.sum(relative * wall_n, axis=-1)[:, None] * wall_n
            )
        case _:
            assert_never(plan.slip)
    gradient = kernel.gradient(displacement, distance, smoothing_length)
    fluid_pair_volume = fluid_volume[target]
    wall_pair_volume = wall.volumes[source]
    pressure_average = (
        wall_density[source] * pressure[target] + density[target] * wall_pressure[source]
    ) / (density[target] + wall_density[source])
    pair_force = (
        -(fluid_pair_volume**2 + wall_pair_volume**2)[:, None]
        * pressure_average[:, None]
        * gradient
    )
    if plan.kinematic_viscosity > 0.0:
        velocity_difference = fluid_v[target] - ghost_velocity[source]
        radial = jnp.sum(displacement * gradient, axis=-1)
        denominator_viscous = distance**2 + 0.01 * smoothing_length**2
        # Adami et al. (2012) Eq. (8): 0.5 * nu * (rho_f + rho_w) * (V_f^2 + V_w^2) matches
        # Morris viscosity 2 * rho * nu * V^2 for equal volumes and densities.
        viscous_scalar = (
            jnp.asarray(0.5 * plan.kinematic_viscosity, dtype=fluid_x.dtype)
            * (density[target] + wall_density[source])
            * (fluid_pair_volume**2 + wall_pair_volume**2)
            * radial
            / denominator_viscous
        )
        pair_force = pair_force + viscous_scalar[:, None] * velocity_difference
    pair_force = jnp.where(valid[:, None], pair_force, 0.0)
    fluid_force = jnp.zeros_like(fluid_x).at[target].add(pair_force)
    wall_reaction = jnp.zeros_like(wall_x).at[source].add(-pair_force)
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
        & jnp.all(jnp.isfinite(wall_pressure))
    )
    return WallInteractionResult(
        fluid_force,
        wall_reaction,
        wall_pressure,
        wall_density,
        ghost_velocity,
        denominator,
        ledger,
        successful,
        wall_x,
    )


__all__ = [
    "AdamiWallBoundaryPlan",
    "PrescribedWallMotion",
    "PreparedWallParticles",
    "WallInteractionResult",
    "WallParticleGenerationPlan",
    "WallParticleQualityReport",
    "WallSlipPolicy",
    "evaluate_wall_interaction",
]
