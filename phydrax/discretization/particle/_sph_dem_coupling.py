#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Resolved & semi-resolved Lagrangian SPH–DEM couplings and polydisperse WCSPH."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...typing import parse
from ._bipartite_neighborhood import BipartiteNeighborhoodState
from ._core import ParticleDiscretization, ParticleSetPlan
from ._hierarchical_cell_list import (
    HGridOptimizationResult,
    HierarchicalRadiusParticleNeighborhoodPlan,
    optimize_hgrid_levels,
)
from ._moment_regularization import invert_regularized_moment_matrix
from ._neighborhood import ParticleNeighborhoodState
from ._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._riemann_sph import OneSidedRiemannWallPlan
from ._rigid_body import (
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodyLoad,
)
from ._rigid_marker import PreparedRigidMarkerMap, RigidMarkerMapPlan
from ._rigid_sphere import PreparedRigidSphereSet, sphere_lever_torque
from ._smoothing import AbstractSPHSmoothingKernel
from ._sphere_clump import PreparedRigidSphereClumpSet
from ._wall import (
    AdamiWallBoundaryPlan,
    evaluate_wall_interaction,
    PreparedWallParticles,
    PrescribedWallMotion,
    WallParticleQualityReport,
)
from ._wcsph import BarotropicMaterialProtocol


if TYPE_CHECKING:
    from ...equations._cfd_dem import (
        AbstractInterphaseDragLaw,
        InterphaseDragEvaluation,
    )


ResolvedWallCouplingKind: TypeAlias = Literal["adami", "one-sided-riemann"]


@final
class _DirectMarkerArrayMotion(StrictModule, NonTrainableState):
    """Prescribed motion wrapper returning pre-evaluated world marker kinematics."""

    value: Array

    def __call__(self, time: Array, reference: Array, args: object, /) -> Array:
        del time, reference, args
        return self.value


def _body_point_cross(arm: Array, vector: Array, dimension: int, /) -> Array:
    """Compute lever-arm torque or spin velocity in 2D or 3D."""
    return sphere_lever_torque(arm, vector, dimension)


def _body_spin_velocity(
    angular_velocity: Array, offset: Array, dimension: int, /
) -> Array:
    if dimension == 2:
        omega = angular_velocity[..., 0]
        return jnp.stack((-omega * offset[..., 1], omega * offset[..., 0]), axis=-1)
    if dimension == 3:
        return jnp.cross(angular_velocity, offset)
    raise ValueError("Rigid-body spin requires ambient dimension 2 or 3.")


def _body_centripetal_acceleration(
    angular_velocity: Array, offset: Array, dimension: int, /
) -> Array:
    if dimension == 2:
        omega = angular_velocity[..., 0]
        return -(omega * omega)[..., None] * offset
    if dimension == 3:
        return jnp.cross(angular_velocity, jnp.cross(angular_velocity, offset))
    raise ValueError("Rigid-body centripetal acceleration requires dimension 2 or 3.")


def _rotate_body_vectors(
    orientation: Array, owner: Array, vectors: Array, dimension: int, /
) -> Array:
    if dimension == 2:
        angle = orientation[owner, 0]
        cosine = jnp.cos(angle)
        sine = jnp.sin(angle)
        return jnp.stack(
            (
                cosine * vectors[:, 0] - sine * vectors[:, 1],
                sine * vectors[:, 0] + cosine * vectors[:, 1],
            ),
            axis=-1,
        )
    if dimension == 3:
        rot = quaternion_rotation_matrix(orientation)[owner]
        return contract("mij,mj->mi", rot, vectors)
    raise ValueError("Rigid-body rotation requires ambient dimension 2 or 3.")


def _sample_sphere_local_markers(
    radius: float,
    spacing: float,
    dimension: int,
    fill_interior: bool,
    layers: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate body-local marker positions, outward unit normals, and volumes."""
    if fill_interior:
        half_n = int(np.ceil(radius / spacing))
        axis = np.arange(-half_n, half_n + 1, dtype=np.float64) * spacing
        grid = np.meshgrid(*((axis,) * dimension), indexing="ij")
        pts = np.stack(tuple(arr.reshape(-1) for arr in grid), axis=-1)
        dist = np.sqrt(np.sum(pts * pts, axis=-1))
        inside = dist <= radius + 1.0e-12 * spacing
        pts = pts[inside]
        dist = dist[inside]
        if pts.shape[0] == 0:
            pts = np.zeros((1, dimension), dtype=np.float64)
            dist = np.zeros((1,), dtype=np.float64)
        fallback_normal = np.zeros((dimension,), dtype=np.float64)
        fallback_normal[0] = 1.0
        normals = np.where(
            dist[:, None] > 1.0e-12,
            pts / np.where(dist > 1.0e-12, dist, 1.0)[:, None],
            fallback_normal[None, :],
        )
        exact_volume = (
            np.pi * radius**2 if dimension == 2 else (4.0 / 3.0) * np.pi * radius**3
        )
        volumes = np.full((pts.shape[0],), exact_volume / pts.shape[0], dtype=np.float64)
        return pts, normals, volumes

    shell_pts: list[np.ndarray] = []
    shell_normals: list[np.ndarray] = []
    for layer in range(layers):
        r_layer = radius - (layer + 0.5) * spacing
        if r_layer <= 0.0:
            break
        if dimension == 2:
            count = max(int(np.round(2.0 * np.pi * r_layer / spacing)), 8)
            angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
            n_dir = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        else:
            count = max(int(np.round(4.0 * np.pi * r_layer * r_layer / spacing**2)), 12)
            idx = np.arange(count, dtype=np.float64) + 0.5
            z = 1.0 - 2.0 * idx / count
            r_xy = np.sqrt(np.maximum(1.0 - z * z, 0.0))
            golden = np.pi * (3.0 - np.sqrt(5.0))
            phi = golden * idx
            n_dir = np.stack((r_xy * np.cos(phi), r_xy * np.sin(phi), z), axis=-1)
        shell_pts.append(r_layer * n_dir)
        shell_normals.append(n_dir)
    if not shell_pts:
        fallback_n = np.zeros((1, dimension), dtype=np.float64)
        fallback_n[0, 0] = 1.0
        exact_vol = (
            np.pi * radius**2 if dimension == 2 else (4.0 / 3.0) * np.pi * radius**3
        )
        return (
            np.zeros((1, dimension), dtype=np.float64),
            fallback_n,
            np.asarray([exact_vol], dtype=np.float64),
        )
    pts_all = np.concatenate(shell_pts, axis=0)
    normals_all = np.concatenate(shell_normals, axis=0)
    volumes_all = np.full((pts_all.shape[0],), spacing**dimension, dtype=np.float64)
    return pts_all, normals_all, volumes_all


def _build_marker_quality_report(
    positions: np.ndarray,
    normals: np.ndarray,
    volumes: np.ndarray,
    tag: str,
    /,
) -> WallParticleQualityReport:
    n_m = positions.shape[0]
    if n_m > 1:
        disp = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt(np.sum(disp * disp, axis=-1))
        dist = np.where(np.eye(n_m, dtype=np.bool_), np.inf, dist)
        min_spacing = float(np.min(dist))
    else:
        min_spacing = float(
            np.cbrt(volumes[0]) if positions.shape[1] == 3 else np.sqrt(volumes[0])
        )
    norm_defect = float(np.max(np.abs(np.sqrt(np.sum(normals * normals, axis=-1)) - 1.0)))
    min_vol = float(np.min(volumes))
    max_vol = float(np.max(volumes))
    report_id = canonical_fingerprint(
        {
            "kind": "rigid-body-wall-marker-quality",
            "tag": tag,
            "count": n_m,
            "minimum_volume": min_vol,
            "maximum_volume": max_vol,
            "minimum_spacing": min_spacing,
            "normal_defect": norm_defect,
        }
    )
    return WallParticleQualityReport(
        n_m,
        jnp.asarray(min_vol, dtype=jnp.float64),
        jnp.asarray(max_vol, dtype=jnp.float64),
        jnp.asarray(min_spacing, dtype=jnp.float64),
        jnp.asarray(norm_defect, dtype=jnp.float64),
        report_id,
    )


@final
class RigidBodyWallMarkerSet(StrictModule, NonTrainableState):
    """Body-local boundary/volume markers attached to DEM rigid bodies."""

    local_positions: Array
    local_normals: Array
    volumes: Array
    marker_owner: Array
    particles: ParticleDiscretization
    quality: WallParticleQualityReport
    body_count: int = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    marker_set_id: str = eqx.field(static=True)

    def __init__(
        self,
        local_positions: ArrayLike,
        local_normals: ArrayLike,
        volumes: ArrayLike,
        marker_owner: ArrayLike,
        body_count: int,
        /,
        *,
        marker_set_id: str | None = None,
    ) -> None:
        pos = np.asarray(local_positions, dtype=np.float64)
        norm = np.asarray(local_normals, dtype=np.float64)
        vol = np.asarray(volumes, dtype=np.float64)
        owner = np.asarray(marker_owner)
        if pos.ndim != 2 or pos.shape[0] == 0 or pos.shape[1] not in (2, 3):
            raise ValueError("local_positions must have shape (markers, 2|3).")
        count, dimension = pos.shape
        if norm.shape != (count, dimension):
            raise ValueError("local_normals must match local_positions shape.")
        if vol.shape != (count,) or np.any(~np.isfinite(vol)) or np.any(vol <= 0.0):
            raise ValueError("volumes must be finite and positive with marker shape.")
        if owner.shape != (count,) or not np.issubdtype(owner.dtype, np.integer):
            raise TypeError("marker_owner must be a rank-1 integer array.")
        bodies = int(body_count)
        if bodies <= 0 or np.any(owner < 0) or np.any(owner >= bodies):
            raise ValueError("marker_owner indices must lie in [0, body_count).")
        if np.any(~np.isfinite(pos)) or np.any(~np.isfinite(norm)):
            raise ValueError("Marker positions and normals must be finite.")
        norm_len = np.sqrt(np.sum(norm * norm, axis=-1))
        if np.any(norm_len <= 1.0e-12):
            raise ValueError("Marker normals must be non-zero vectors.")
        unit_norm = norm / norm_len[:, None]
        particles = ParticleSetPlan(
            np.arange(count, dtype=np.int64),
            vol,
            ambient_dimension=dimension,
            name="rigid-body-wall-markers",
        ).prepare()
        generated = canonical_fingerprint(
            {
                "kind": "rigid-body-wall-marker-set",
                "body_count": bodies,
                "dimension": dimension,
                "data": array_tree_fingerprint(
                    {
                        "local_positions": pos,
                        "local_normals": unit_norm,
                        "volumes": vol,
                        "marker_owner": owner.astype(np.int32),
                    }
                ),
            }
        )
        identifier = generated if marker_set_id is None else str(marker_set_id)
        if not identifier:
            raise ValueError("marker_set_id must be non-empty.")
        quality = _build_marker_quality_report(pos, unit_norm, vol, identifier)
        self.local_positions = jnp.asarray(pos, dtype=jnp.float64)
        self.local_normals = jnp.asarray(unit_norm, dtype=jnp.float64)
        self.volumes = jnp.asarray(vol, dtype=jnp.float64)
        self.marker_owner = jnp.asarray(owner, dtype=jnp.int32)
        self.particles = particles
        self.quality = quality
        self.body_count = bodies
        self.ambient_dimension = dimension
        self.marker_set_id = identifier

    @property
    def marker_count(self) -> int:
        return self.local_positions.shape[0]

    @classmethod
    def from_rigid_spheres(
        cls,
        spheres: PreparedRigidSphereSet,
        spacing: float,
        /,
        *,
        fill_interior: bool = True,
        layers: int = 1,
    ) -> RigidBodyWallMarkerSet:
        """Discretize each active rigid sphere into body-local SPH wall markers."""
        if not isinstance(spheres, PreparedRigidSphereSet):
            raise TypeError("spheres must be a PreparedRigidSphereSet.")
        dx = float(spacing)
        layers_ = int(layers)
        if not isfinite(dx) or dx <= 0.0 or layers_ <= 0:
            raise ValueError("spacing and layers must be positive.")
        radii_host = np.asarray(spheres.radii, dtype=np.float64)
        active_host = np.asarray(spheres.particles.active_mask, dtype=np.bool_)
        dimension = spheres.ambient_dimension
        pos_list: list[np.ndarray] = []
        norm_list: list[np.ndarray] = []
        vol_list: list[np.ndarray] = []
        owner_list: list[np.ndarray] = []
        for body_idx in range(spheres.capacity):
            if not active_host[body_idx]:
                continue
            pts, norms, vols = _sample_sphere_local_markers(
                float(radii_host[body_idx]), dx, dimension, fill_interior, layers_
            )
            pos_list.append(pts)
            norm_list.append(norms)
            vol_list.append(vols)
            owner_list.append(np.full((pts.shape[0],), body_idx, dtype=np.int32))
        if not pos_list:
            raise ValueError("No active rigid spheres found to generate markers.")
        return cls(
            np.concatenate(pos_list, axis=0),
            np.concatenate(norm_list, axis=0),
            np.concatenate(vol_list, axis=0),
            np.concatenate(owner_list, axis=0),
            spheres.capacity,
        )

    @classmethod
    def from_sphere_clumps(
        cls,
        clumps: PreparedRigidSphereClumpSet,
        spacing: float,
        /,
        *,
        fill_interior: bool = True,
        layers: int = 1,
    ) -> RigidBodyWallMarkerSet:
        """Discretize rigid sphere clumps into non-overlapping body-local markers."""
        if not isinstance(clumps, PreparedRigidSphereClumpSet):
            raise TypeError("clumps must be a PreparedRigidSphereClumpSet.")
        dx = float(spacing)
        layers_ = int(layers)
        if not isfinite(dx) or dx <= 0.0 or layers_ <= 0:
            raise ValueError("spacing and layers must be positive.")
        offsets = np.asarray(clumps.component_offset, dtype=np.float64)
        radii = np.asarray(clumps.component_radius, dtype=np.float64)
        valid = np.asarray(clumps.component_valid, dtype=np.bool_)
        active = np.asarray(clumps.bodies.particles.active_mask, dtype=np.bool_)
        dimension = clumps.bodies.ambient_dimension
        pos_list: list[np.ndarray] = []
        norm_list: list[np.ndarray] = []
        vol_list: list[np.ndarray] = []
        owner_list: list[np.ndarray] = []
        for body_idx in range(clumps.bodies.capacity):
            if not active[body_idx]:
                continue
            comp_mask = valid[body_idx]
            comp_off = offsets[body_idx, comp_mask]
            comp_rad = radii[body_idx, comp_mask]
            body_pts: list[np.ndarray] = []
            body_norms: list[np.ndarray] = []
            body_vols: list[np.ndarray] = []
            for c_idx in range(comp_off.shape[0]):
                pts, norms, vols = _sample_sphere_local_markers(
                    float(comp_rad[c_idx]), dx, dimension, fill_interior, layers_
                )
                world_local = pts + comp_off[c_idx][None, :]
                keep = np.ones((world_local.shape[0],), dtype=np.bool_)
                for other in range(c_idx):
                    d_other = np.sqrt(
                        np.sum(
                            (world_local - comp_off[other][None, :]) ** 2,
                            axis=-1,
                        )
                    )
                    keep = keep & (d_other >= comp_rad[other] - 0.25 * dx)
                if np.any(keep):
                    body_pts.append(world_local[keep])
                    body_norms.append(norms[keep])
                    body_vols.append(vols[keep])
            if body_pts:
                pts_cat = np.concatenate(body_pts, axis=0)
                pos_list.append(pts_cat)
                norm_list.append(np.concatenate(body_norms, axis=0))
                vol_list.append(np.concatenate(body_vols, axis=0))
                owner_list.append(np.full((pts_cat.shape[0],), body_idx, dtype=np.int32))
        if not pos_list:
            raise ValueError("No active clump markers were generated.")
        return cls(
            np.concatenate(pos_list, axis=0),
            np.concatenate(norm_list, axis=0),
            np.concatenate(vol_list, axis=0),
            np.concatenate(owner_list, axis=0),
            clumps.bodies.capacity,
        )

    @classmethod
    def from_marker_map(
        cls,
        marker_map: RigidMarkerMapPlan | PreparedRigidMarkerMap,
        local_normals: ArrayLike,
        /,
        *,
        volumes: ArrayLike | None = None,
    ) -> RigidBodyWallMarkerSet:
        """Build a wall-marker set directly from a native RigidMarkerMapPlan."""
        if isinstance(marker_map, RigidMarkerMapPlan):
            prepared = marker_map.prepare()
        elif isinstance(marker_map, PreparedRigidMarkerMap):
            prepared = marker_map
        else:
            raise TypeError(
                "marker_map must be a RigidMarkerMapPlan or PreparedRigidMarkerMap."
            )
        active = np.asarray(prepared.markers.active_mask, dtype=np.bool_)
        ref_pos = np.asarray(prepared.markers.reference_position, dtype=np.float64)[
            active
        ]
        owners = np.asarray(prepared.marker_owner, dtype=np.int32)[active]
        normals = np.asarray(local_normals, dtype=np.float64)
        if normals.shape == prepared.markers.reference_position.shape:
            normals = normals[active]
        vols = (
            np.asarray(prepared.markers.plan.quadrature_weight, dtype=np.float64)[active]
            if volumes is None
            else np.asarray(volumes, dtype=np.float64)
        )
        if vols.shape == (prepared.markers.capacity,):
            vols = vols[active]
        return cls(ref_pos, normals, vols, owners, prepared.bodies.capacity)

    def world_kinematics(
        self,
        kinematics: RigidBodyKinematics,
        /,
        *,
        linear_acceleration: ArrayLike | None = None,
        angular_acceleration: ArrayLike | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        """Map rigid-body poses and twists to world-frame marker kinematics."""
        dtype = kinematics.position.dtype
        owner = self.marker_owner
        local_pos = self.local_positions.astype(dtype)
        local_norm = self.local_normals.astype(dtype)
        offset = _rotate_body_vectors(
            kinematics.orientation, owner, local_pos, self.ambient_dimension
        )
        world_normals = _rotate_body_vectors(
            kinematics.orientation, owner, local_norm, self.ambient_dimension
        )
        world_pos = kinematics.position[owner] + offset
        omega = kinematics.angular_velocity[owner]
        world_vel = kinematics.velocity[owner] + _body_spin_velocity(
            omega, offset, self.ambient_dimension
        )
        world_acc = _body_centripetal_acceleration(omega, offset, self.ambient_dimension)
        if linear_acceleration is not None:
            lin_acc = jnp.asarray(linear_acceleration, dtype=dtype)
            if lin_acc.shape != kinematics.position.shape:
                raise ValueError("linear_acceleration must match body position shape.")
            world_acc = world_acc + lin_acc[owner]
        if angular_acceleration is not None:
            ang_acc = jnp.asarray(angular_acceleration, dtype=dtype)
            if ang_acc.shape != kinematics.angular_velocity.shape:
                raise ValueError(
                    "angular_acceleration must match body angular_velocity shape."
                )
            world_acc = world_acc + _body_spin_velocity(
                ang_acc[owner], offset, self.ambient_dimension
            )
        return world_pos, world_normals, world_vel, world_acc


@final
class ResolvedSPHDEMLedger(StrictModule):
    """Exact linear and angular action-reaction conservation ledger."""

    fluid_force_total: Array
    body_force_total: Array
    net_force_defect: Array
    fluid_torque_about_origin: Array
    marker_torque_about_origin: Array
    body_torque_about_origin: Array
    aggregation_torque_defect: Array
    net_torque_defect: Array
    pair_count: Array


@final
class ResolvedSPHDEMResult(StrictModule):
    """Resolved SPH–DEM hydrodynamic forces, body loads, and conservation ledger."""

    fluid_force: Array
    marker_reaction: Array
    body_load: RigidBodyLoad
    fluid_density_rate: Array | None
    marker_positions: Array
    marker_velocities: Array
    marker_normals: Array
    ledger: ResolvedSPHDEMLedger
    successful: Array


def _validate_resolved_evaluate_inputs(
    markers: RigidBodyWallMarkerSet,
    rigid_kinematics: RigidBodyKinematics,
    kernel: AbstractSPHSmoothingKernel,
    fluid_position: ArrayLike,
    /,
) -> Array:
    if not isinstance(markers, RigidBodyWallMarkerSet):
        raise TypeError("markers must be a RigidBodyWallMarkerSet.")
    if not isinstance(rigid_kinematics, RigidBodyKinematics):
        raise TypeError("rigid_kinematics must be a RigidBodyKinematics.")
    if not isinstance(kernel, AbstractSPHSmoothingKernel):
        raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
    fluid_x = jnp.asarray(fluid_position)
    dim = markers.ambient_dimension
    if fluid_x.ndim != 2 or fluid_x.shape[1] != dim:
        raise ValueError("fluid_position must have shape (fluid_count, dimension).")
    if rigid_kinematics.position.shape != (markers.body_count, dim):
        raise ValueError("rigid_kinematics does not match marker body count/dim.")
    return fluid_x


def _expand_scalar_or_count(
    value: ArrayLike, count: int, dtype: jnp.dtype, name: str, /
) -> Array:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (count,))
    if arr.shape == (count,):
        return arr
    raise ValueError(f"{name} must be scalar or shape ({count},).")


def _validate_semi_resolved_inputs(
    kernel: AbstractSPHSmoothingKernel,
    fluid_position: ArrayLike,
    fluid_velocity: ArrayLike,
    fluid_density: ArrayLike,
    fluid_pressure: ArrayLike,
    fluid_mass: ArrayLike,
    dynamic_viscosity: ArrayLike,
    grain_position: ArrayLike,
    grain_velocity: ArrayLike,
    grain_radius: ArrayLike,
    grain_mass: ArrayLike,
    coupling_smoothing_length: ArrayLike,
    grain_active: ArrayLike | None,
    /,
) -> tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
]:
    if not isinstance(kernel, AbstractSPHSmoothingKernel):
        raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
    x_f = jnp.asarray(fluid_position)
    dtype = x_f.dtype
    v_f = jnp.asarray(fluid_velocity, dtype=dtype)
    rho_f = jnp.asarray(fluid_density, dtype=dtype)
    p_f = jnp.asarray(fluid_pressure, dtype=dtype)
    m_f = jnp.asarray(fluid_mass, dtype=dtype)
    x_p = jnp.asarray(grain_position, dtype=dtype)
    v_p = jnp.asarray(grain_velocity, dtype=dtype)
    r_p = jnp.asarray(grain_radius, dtype=dtype)
    m_p = jnp.asarray(grain_mass, dtype=dtype)
    n_f, dim = x_f.shape
    n_p = x_p.shape[0]
    if (
        v_f.shape != (n_f, dim)
        or rho_f.shape != (n_f,)
        or p_f.shape != (n_f,)
        or m_f.shape != (n_f,)
    ):
        raise ValueError("Fluid arrays have incompatible shapes.")
    if (
        x_p.shape != (n_p, dim)
        or v_p.shape != (n_p, dim)
        or r_p.shape != (n_p,)
        or m_p.shape != (n_p,)
    ):
        raise ValueError("Grain arrays have incompatible shapes.")
    mu_f = _expand_scalar_or_count(dynamic_viscosity, n_f, dtype, "dynamic_viscosity")
    h_p = _expand_scalar_or_count(
        coupling_smoothing_length, n_p, dtype, "coupling_smoothing_length"
    )
    active = (
        jnp.ones((n_p,), dtype=jnp.bool_)
        if grain_active is None
        else jnp.asarray(grain_active, dtype=jnp.bool_)
    )
    if active.shape != (n_p,):
        raise ValueError("grain_active must have shape (grain_count,).")
    return x_f, v_f, rho_f, p_f, m_f, mu_f, x_p, v_p, r_p, m_p, h_p, active


def _assemble_grain_external_force(
    n_p: int,
    dim: int,
    dtype: jnp.dtype,
    m_p: Array,
    active: Array,
    gravity: ArrayLike | None,
    grain_external_force: ArrayLike | None,
    /,
) -> Array:
    f_ext = jnp.zeros((n_p, dim), dtype=dtype)
    if gravity is not None:
        g_vec = jnp.asarray(gravity, dtype=dtype)
        if g_vec.shape != (dim,):
            raise ValueError("gravity must match spatial dimension.")
        f_ext = f_ext + jnp.where(active[:, None], m_p[:, None] * g_vec[None, :], 0.0)
    if grain_external_force is not None:
        ext_in = jnp.asarray(grain_external_force, dtype=dtype)
        if ext_in.shape != (n_p, dim):
            raise ValueError("grain_external_force must have shape (grains, dim).")
        f_ext = f_ext + jnp.where(active[:, None], ext_in, 0.0)
    return f_ext


@final
class ResolvedSPHDEMCouplingPlan(StrictModule, NonTrainableState):
    """Direct resolved Lagrangian SPH–DEM coupling via Adami or one-sided Riemann walls."""

    coupling_kind: ResolvedWallCouplingKind = eqx.field(static=True)
    adami_plan: AdamiWallBoundaryPlan | None
    riemann_plan: OneSidedRiemannWallPlan | None
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        coupling_kind: ResolvedWallCouplingKind = "one-sided-riemann",
        adami_plan: AdamiWallBoundaryPlan | None = None,
        riemann_plan: OneSidedRiemannWallPlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        selected = parse(coupling_kind, ResolvedWallCouplingKind, "coupling_kind")
        adami: AdamiWallBoundaryPlan | None = None
        riemann: OneSidedRiemannWallPlan | None = None
        match selected:
            case "adami":
                if not isinstance(adami_plan, AdamiWallBoundaryPlan):
                    raise TypeError(
                        "coupling_kind='adami' requires an AdamiWallBoundaryPlan."
                    )
                adami = adami_plan
            case "one-sided-riemann":
                if riemann_plan is None:
                    riemann = OneSidedRiemannWallPlan()
                elif isinstance(riemann_plan, OneSidedRiemannWallPlan):
                    riemann = riemann_plan
                else:
                    raise TypeError(
                        "riemann_plan must be a OneSidedRiemannWallPlan or None."
                    )
            case _:
                assert_never(selected)
        generated = canonical_fingerprint(
            {
                "kind": "resolved-sph-dem-coupling-plan",
                "coupling_kind": selected,
                "adami": None if adami is None else adami.plan_id,
                "riemann": None if riemann is None else riemann.plan_id,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.coupling_kind = selected
        self.adami_plan = adami
        self.riemann_plan = riemann
        self.plan_id = identifier

    def evaluate(
        self,
        markers: RigidBodyWallMarkerSet,
        rigid_kinematics: RigidBodyKinematics,
        relation_state: BipartiteNeighborhoodState,
        fluid_position: ArrayLike,
        fluid_velocity: ArrayLike,
        fluid_density: ArrayLike,
        fluid_pressure: ArrayLike,
        fluid_mass: ArrayLike,
        kernel: AbstractSPHSmoothingKernel,
        fluid_smoothing_length: ArrayLike,
        /,
        *,
        fluid_sound_speed: ArrayLike | None = None,
        wall_smoothing_length: ArrayLike | None = None,
        body_linear_acceleration: ArrayLike | None = None,
        body_angular_acceleration: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        box: ParticleBox | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> ResolvedSPHDEMResult:
        """Evaluate fluid-marker forces and aggregate exact rigid-body loads."""
        fluid_x = _validate_resolved_evaluate_inputs(
            markers, rigid_kinematics, kernel, fluid_position
        )
        dtype = fluid_x.dtype
        dim = markers.ambient_dimension

        world_x, world_n, world_v, world_a = markers.world_kinematics(
            rigid_kinematics,
            linear_acceleration=body_linear_acceleration,
            angular_acceleration=body_angular_acceleration,
        )
        wall = PreparedWallParticles(
            world_x,
            world_n,
            markers.volumes.astype(dtype),
            markers.particles,
            markers.quality,
            markers.marker_set_id,
        )
        motion = PrescribedWallMotion(
            _DirectMarkerArrayMotion(world_x),
            _DirectMarkerArrayMotion(world_v),
            _DirectMarkerArrayMotion(world_a),
            f"rigid-body-markers:{markers.marker_set_id}",
        )
        fluid_drho: Array | None = None
        match self.coupling_kind:
            case "adami":
                if self.adami_plan is None:
                    raise ValueError("AdamiWallBoundaryPlan is missing.")
                h_scalar = jnp.asarray(fluid_smoothing_length, dtype=dtype).reshape(())
                wall_res = evaluate_wall_interaction(
                    self.adami_plan,
                    wall,
                    relation_state,
                    fluid_x,
                    fluid_velocity,
                    fluid_density,
                    fluid_pressure,
                    fluid_mass,
                    kernel,
                    h_scalar,
                    motion=motion,
                    gravity=gravity,
                    box=box,
                )
                fluid_force = wall_res.fluid_force
                marker_reaction = wall_res.wall_reaction
                pair_count = wall_res.ledger.pair_count
                wall_ok = (
                    wall_res.successful
                    & jnp.asarray(relation_state.successful, dtype=jnp.bool_)
                    & jnp.all(jnp.isfinite(fluid_force))
                    & jnp.all(jnp.isfinite(marker_reaction))
                )
            case "one-sided-riemann":
                if self.riemann_plan is None:
                    raise ValueError("OneSidedRiemannWallPlan is missing.")
                if fluid_sound_speed is None:
                    raise ValueError(
                        "coupling_kind='one-sided-riemann' requires fluid_sound_speed."
                    )
                riemann_res = self.riemann_plan.evaluate(
                    wall,
                    relation_state,
                    fluid_x,
                    fluid_velocity,
                    fluid_density,
                    fluid_pressure,
                    fluid_sound_speed,
                    fluid_mass,
                    kernel,
                    fluid_smoothing_length,
                    wall_smoothing_length=wall_smoothing_length,
                    motion=motion,
                    gravity=gravity,
                    box=box,
                    precision=precision,
                )
                fluid_force = riemann_res.fluid_force
                marker_reaction = riemann_res.wall_reaction
                fluid_drho = riemann_res.fluid_density_rate
                pair_count = riemann_res.ledger.pair_count
                wall_ok = riemann_res.successful
            case _:
                assert_never(self.coupling_kind)

        owner = markers.marker_owner
        body_x = rigid_kinematics.position.astype(dtype)
        lever = world_x - body_x[owner]
        marker_torque = _body_point_cross(lever, marker_reaction, dim)
        ang_dim = 1 if dim == 2 else 3
        body_force = (
            jnp.zeros((markers.body_count, dim), dtype=dtype)
            .at[owner]
            .add(marker_reaction)
        )
        body_torque = (
            jnp.zeros((markers.body_count, ang_dim), dtype=dtype)
            .at[owner]
            .add(marker_torque)
        )
        body_load = RigidBodyLoad(body_force, body_torque)

        fluid_f_tot = compensated_sum(fluid_force, axis=0)
        body_f_tot = compensated_sum(body_force, axis=0)
        net_force_defect = jnp.linalg.norm(fluid_f_tot + body_f_tot)

        fluid_tau_o = compensated_sum(
            _body_point_cross(fluid_x, fluid_force, dim), axis=0
        )
        marker_tau_o = compensated_sum(
            _body_point_cross(world_x, marker_reaction, dim), axis=0
        )
        body_tau_o = compensated_sum(
            _body_point_cross(body_x, body_force, dim) + body_torque, axis=0
        )
        agg_torque_defect = jnp.linalg.norm(body_tau_o - marker_tau_o)
        net_torque_defect = jnp.linalg.norm(fluid_tau_o + body_tau_o)

        ledger = ResolvedSPHDEMLedger(
            fluid_force_total=fluid_f_tot,
            body_force_total=body_f_tot,
            net_force_defect=net_force_defect,
            fluid_torque_about_origin=fluid_tau_o,
            marker_torque_about_origin=marker_tau_o,
            body_torque_about_origin=body_tau_o,
            aggregation_torque_defect=agg_torque_defect,
            net_torque_defect=net_torque_defect,
            pair_count=pair_count,
        )
        successful = (
            wall_ok
            & jnp.all(jnp.isfinite(body_force))
            & jnp.all(jnp.isfinite(body_torque))
            & jnp.isfinite(net_force_defect)
            & jnp.isfinite(agg_torque_defect)
        )
        return ResolvedSPHDEMResult(
            fluid_force=fluid_force,
            marker_reaction=marker_reaction,
            body_load=body_load,
            fluid_density_rate=fluid_drho,
            marker_positions=world_x,
            marker_velocities=world_v,
            marker_normals=world_n,
            ledger=ledger,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Semi-Resolved / Unresolved Lagrangian SPH–DEM Coupling (Crank–Nicolson Drag)
# ---------------------------------------------------------------------------


@final
class SemiResolvedSPHDEMResult(StrictModule):
    """Semi-resolved SPH–DEM implicit drag, buoyancy, and reciprocal scatter result."""

    next_grain_velocity: Array
    next_fluid_velocity: Array
    grain_interphase_impulse: Array
    fluid_interphase_impulse: Array
    grain_drag_force: Array
    grain_buoyancy_force: Array
    fluid_porosity: Array
    grain_porosity: Array
    interpolated_fluid_velocity: Array
    interpolated_fluid_density: Array
    interpolated_pressure_gradient: Array
    drag: InterphaseDragEvaluation
    momentum_residual: Array
    net_momentum_defect: Array
    successful: Array


def _safe_norm(vec: Array, /) -> Array:
    """Double-where Euclidean norm with finite zero gradient at the origin."""
    sq = jnp.sum(vec * vec, axis=-1)
    zero = jnp.zeros_like(sq)
    pos = sq > zero
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, jnp.ones_like(sq))), zero)


def _grain_volumes_from_radii(radii: Array, dimension: int, /) -> Array:
    pi_val = jnp.asarray(np.pi, dtype=radii.dtype)
    if dimension == 2:
        return pi_val * radii * radii
    if dimension == 3:
        return jnp.asarray(4.0 / 3.0, dtype=radii.dtype) * pi_val * (radii**3)
    raise ValueError("Semi-resolved SPH–DEM supports dimensions 2 and 3.")


def _interpolate_fluid_to_grains(
    relation_state: BipartiteNeighborhoodState,
    x_f: Array,
    v_f: Array,
    rho_f: Array,
    p_f: Array,
    m_f: Array,
    mu_f: Array,
    x_p: Array,
    vol_p: Array,
    h_p: Array,
    active: Array,
    kernel: AbstractSPHSmoothingKernel,
    minimum_porosity: float,
    maximum_porosity: float,
    include_pressure_gradient: bool,
    correct_pressure_gradient: bool,
    box: ParticleBox | None,
    /,
) -> tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
]:
    """Interpolate fluid fields, porosity, pressure gradient, and effective mass to grains."""
    dtype = x_f.dtype
    n_f, dim = x_f.shape
    n_p = x_p.shape[0]
    relation = relation_state.relation
    ti = relation.target_indices
    sj = relation.source_indices
    displacement = x_f[ti] - x_p[sj]
    if box is not None:
        displacement = box.minimum_image(displacement)
    distance = _safe_norm(displacement)
    h_pair = h_p[sj]
    valid = (
        jnp.asarray(relation_state.successful, dtype=jnp.bool_)
        & relation.valid
        & active[sj]
        & (distance < kernel.support_radius(h_pair))
    )
    w_val = jnp.where(valid, kernel.value(distance, h_pair).astype(dtype), 0.0)
    vol_f = m_f / jnp.where(rho_f > 0.0, rho_f, 1.0)

    solid_frac_f = (
        jnp.zeros((n_f,), dtype=dtype)
        .at[ti]
        .add(jnp.where(valid, vol_p[sj] * w_val, 0.0))
    )
    eps_min = jnp.asarray(minimum_porosity, dtype=dtype)
    eps_max = jnp.asarray(maximum_porosity, dtype=dtype)
    fluid_porosity = jnp.clip(1.0 - solid_frac_f, eps_min, eps_max)

    raw_weight = jnp.where(valid, vol_f[ti] * w_val, 0.0)
    w_sum = jnp.zeros((n_p,), dtype=dtype).at[sj].add(raw_weight)
    supported = active & (w_sum > 0.0)
    safe_w_sum = jnp.where(supported, w_sum, 1.0)
    alpha = jnp.where(supported[sj], raw_weight / safe_w_sum[sj], 0.0)

    u_f_loc = jnp.zeros((n_p, dim), dtype=dtype).at[sj].add(alpha[:, None] * v_f[ti])
    rho_f_loc = jnp.zeros((n_p,), dtype=dtype).at[sj].add(alpha * rho_f[ti])
    p_f_loc = jnp.zeros((n_p,), dtype=dtype).at[sj].add(alpha * p_f[ti])
    mu_f_loc = jnp.zeros((n_p,), dtype=dtype).at[sj].add(alpha * mu_f[ti])
    eps_p_raw = jnp.zeros((n_p,), dtype=dtype).at[sj].add(alpha * fluid_porosity[ti])
    grain_porosity = jnp.where(supported, jnp.clip(eps_p_raw, eps_min, eps_max), eps_max)

    grad_p = _evaluate_grain_pressure_gradient(
        ti,
        sj,
        displacement,
        distance,
        h_pair,
        alpha,
        vol_f,
        p_f,
        p_f_loc,
        valid,
        kernel,
        n_p,
        correct_pressure_gradient,
    )
    grad_p = jnp.where(supported[:, None], grad_p, 0.0)
    buoyancy_force = (
        jnp.where(supported[:, None], -vol_p[:, None] * grad_p, 0.0)
        if include_pressure_gradient
        else jnp.zeros((n_p, dim), dtype=dtype)
    )

    # Galerkin effective fluid mass matched to normalized scatter weights alpha_ij.
    grain_load_f = jnp.zeros((n_f,), dtype=dtype).at[ti].add(alpha)
    share_f = jnp.maximum(grain_load_f, 1.0)
    inv_m_eff = (
        jnp.zeros((n_p,), dtype=dtype)
        .at[sj]
        .add(alpha * alpha * share_f[ti] / jnp.where(m_f[ti] > 0.0, m_f[ti], 1.0))
    )
    m_f_eff = jnp.where(
        inv_m_eff > 0.0, 1.0 / jnp.where(inv_m_eff > 0.0, inv_m_eff, 1.0), 1.0
    )
    return (
        ti,
        sj,
        supported,
        alpha,
        fluid_porosity,
        grain_porosity,
        u_f_loc,
        rho_f_loc,
        mu_f_loc,
        grad_p,
        buoyancy_force,
        m_f_eff,
    )


def _evaluate_grain_pressure_gradient(
    ti: Array,
    sj: Array,
    displacement: Array,
    distance: Array,
    h_pair: Array,
    alpha: Array,
    fluid_volume: Array,
    fluid_pressure: Array,
    grain_pressure: Array,
    valid: Array,
    kernel: AbstractSPHSmoothingKernel,
    grain_count: int,
    correct: bool,
    /,
) -> Array:
    """Compute fluid pressure gradient at DEM grain centers (optionally 1st-order corrected)."""
    dtype = displacement.dtype
    dim = displacement.shape[-1]
    # displacement = x_f - x_p; grad_{x_p} W(x_p - x_f) = -grad_{x_f} W(x_f - x_p).
    grad_p_w = -kernel.gradient(displacement, distance, h_pair).astype(dtype)
    dp = fluid_pressure[ti] - grain_pressure[sj]
    pair_contrib = jnp.where(
        valid[:, None], (fluid_volume[ti] * dp)[:, None] * grad_p_w, 0.0
    )
    raw_grad = jnp.zeros((grain_count, dim), dtype=dtype).at[sj].add(pair_contrib)
    if not correct:
        return raw_grad
    # Center displacement by the same Shepard mean used for grain_pressure so
    # linear fields p(x) = p0 + g . x satisfy dp == g . (displacement - mean_disp)
    # identically even on truncated boundary supports.
    mean_disp = (
        jnp.zeros((grain_count, dim), dtype=dtype)
        .at[sj]
        .add(alpha[:, None] * displacement)
    )
    centered_disp = displacement - mean_disp[sj]
    pair_moment = jnp.where(
        valid[:, None, None],
        fluid_volume[ti, None, None] * contract("pi,pj->pij", grad_p_w, centered_disp),
        0.0,
    )
    moment = jnp.zeros((grain_count, dim, dim), dtype=dtype).at[sj].add(pair_moment)
    inv_res = invert_regularized_moment_matrix(moment)
    return contract("gij,gj->gi", inv_res.inverse, raw_grad)


@final
class SemiResolvedSPHDEMCouplingPlan(StrictModule, NonTrainableState):
    """Semi-resolved Lagrangian SPH–DEM with implicit Crank–Nicolson interphase drag."""

    drag_law: AbstractInterphaseDragLaw
    theta: float = eqx.field(static=True)
    include_pressure_gradient: bool = eqx.field(static=True)
    minimum_porosity: float = eqx.field(static=True)
    maximum_porosity: float = eqx.field(static=True)
    correct_pressure_gradient: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        drag_law: AbstractInterphaseDragLaw,
        /,
        *,
        theta: float = 0.5,
        include_pressure_gradient: bool = True,
        minimum_porosity: float = 1.0e-3,
        maximum_porosity: float = 1.0,
        correct_pressure_gradient: bool = True,
        plan_id: str | None = None,
    ) -> None:
        from ...equations._cfd_dem import AbstractInterphaseDragLaw

        if not isinstance(drag_law, AbstractInterphaseDragLaw):
            raise TypeError("drag_law must be an AbstractInterphaseDragLaw.")
        th = float(theta)
        min_eps = float(minimum_porosity)
        max_eps = float(maximum_porosity)
        if not isfinite(th) or not (0.5 <= th <= 1.0):
            raise ValueError("theta must lie in [0.5, 1.0] for unconditional stability.")
        if not (
            isfinite(min_eps) and isfinite(max_eps) and 0.0 < min_eps < max_eps <= 1.0
        ):
            raise ValueError("Porosity bounds must satisfy 0 < min < max <= 1.")
        generated = canonical_fingerprint(
            {
                "kind": "semi-resolved-sph-dem-coupling-plan",
                "drag_law": drag_law.law_id,
                "theta": th,
                "include_pressure_gradient": bool(include_pressure_gradient),
                "porosity_bounds": [min_eps, max_eps],
                "correct_pressure_gradient": bool(correct_pressure_gradient),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.drag_law = drag_law
        self.theta = th
        self.include_pressure_gradient = bool(include_pressure_gradient)
        self.minimum_porosity = min_eps
        self.maximum_porosity = max_eps
        self.correct_pressure_gradient = bool(correct_pressure_gradient)
        self.plan_id = identifier

    def step(
        self,
        relation_state: BipartiteNeighborhoodState,
        fluid_position: ArrayLike,
        fluid_velocity: ArrayLike,
        fluid_density: ArrayLike,
        fluid_pressure: ArrayLike,
        fluid_mass: ArrayLike,
        dynamic_viscosity: ArrayLike,
        grain_position: ArrayLike,
        grain_velocity: ArrayLike,
        grain_radius: ArrayLike,
        grain_mass: ArrayLike,
        kernel: AbstractSPHSmoothingKernel,
        coupling_smoothing_length: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        grain_active: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        grain_external_force: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> SemiResolvedSPHDEMResult:
        """Advance coupled SPH–DEM interphase momentum exchange over ``step_size``."""
        x_f, v_f, rho_f, p_f, m_f, mu_f, x_p, v_p, r_p, m_p, h_p, active = (
            _validate_semi_resolved_inputs(
                kernel,
                fluid_position,
                fluid_velocity,
                fluid_density,
                fluid_pressure,
                fluid_mass,
                dynamic_viscosity,
                grain_position,
                grain_velocity,
                grain_radius,
                grain_mass,
                coupling_smoothing_length,
                grain_active,
            )
        )
        dtype = x_f.dtype
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        n_f, dim = x_f.shape
        n_p = x_p.shape[0]
        vol_p = _grain_volumes_from_radii(r_p, dim)

        (
            ti,
            sj,
            supported,
            alpha,
            fluid_porosity,
            grain_porosity,
            u_f_loc,
            rho_f_loc,
            mu_f_loc,
            grad_p,
            buoyancy_force,
            m_f_eff,
        ) = _interpolate_fluid_to_grains(
            relation_state,
            x_f,
            v_f,
            rho_f,
            p_f,
            m_f,
            mu_f,
            x_p,
            vol_p,
            h_p,
            active,
            kernel,
            self.minimum_porosity,
            self.maximum_porosity,
            self.include_pressure_gradient,
            self.correct_pressure_gradient,
            box,
        )

        slip = u_f_loc - v_p
        slip_speed = jnp.where(
            supported, _safe_norm(slip), jnp.zeros((n_p,), dtype=dtype)
        )
        drag = self.drag_law.evaluate(
            jnp.where(supported, grain_porosity, jnp.asarray(0.9, dtype=dtype)),
            slip_speed,
            jnp.where(supported, 2.0 * r_p, 1.0),
            jnp.where(supported, mu_f_loc, 1.0),
            jnp.where(supported, rho_f_loc, 1.0),
            jnp.where(supported, vol_p, 1.0),
        )
        k_d = jnp.where(supported, drag.particle_drag_coefficient.astype(dtype), 0.0)

        f_ext = _assemble_grain_external_force(
            n_p, dim, dtype, m_p, active, gravity, grain_external_force
        )

        from ...equations._cfd_dem import step_crank_nicolson_interphase

        # Pass active=active (not supported) so airborne grains with no fluid neighbors
        # (k_d == 0, buoyancy == 0) still integrate gravity and external forces!
        cn = step_crank_nicolson_interphase(
            v_p,
            u_f_loc,
            m_p,
            m_f_eff,
            k_d,
            jnp.arange(n_p, dtype=jnp.int32),
            dt,
            theta=self.theta,
            active=active,
            particle_external_force=f_ext + buoyancy_force,
        )
        next_vp = cn.particle_velocity
        grain_drag_impulse = jnp.where(
            supported[:, None],
            m_p[:, None] * (next_vp - v_p) - dt * (f_ext + buoyancy_force),
            0.0,
        )
        safe_dt = jnp.where(dt > 0.0, dt, 1.0)
        grain_drag_force = jnp.where(dt > 0.0, grain_drag_impulse / safe_dt, 0.0)
        grain_interphase_impulse = grain_drag_impulse + dt * buoyancy_force

        fluid_interphase_impulse = (
            jnp.zeros((n_f, dim), dtype=dtype)
            .at[ti]
            .add(-alpha[:, None] * grain_interphase_impulse[sj])
        )
        next_vf = v_f + fluid_interphase_impulse / jnp.where(m_f > 0.0, m_f, 1.0)[:, None]

        delta_p_grains = compensated_sum(
            jnp.where(active[:, None], m_p[:, None] * (next_vp - v_p), 0.0), axis=0
        )
        delta_p_fluid = compensated_sum(m_f[:, None] * (next_vf - v_f), axis=0)
        external_impulse = compensated_sum(
            jnp.where(active[:, None], dt * f_ext, 0.0), axis=0
        )
        momentum_residual = delta_p_grains + delta_p_fluid - external_impulse
        net_momentum_defect = _safe_norm(momentum_residual)

        successful = (
            jnp.asarray(relation_state.successful, dtype=jnp.bool_)
            & cn.successful
            & jnp.all(jnp.where(supported, drag.admissible, True))
            & jnp.all(jnp.isfinite(next_vp))
            & jnp.all(jnp.isfinite(next_vf))
            & jnp.all(jnp.isfinite(grad_p))
        )
        return SemiResolvedSPHDEMResult(
            next_grain_velocity=next_vp,
            next_fluid_velocity=next_vf,
            grain_interphase_impulse=grain_interphase_impulse,
            fluid_interphase_impulse=fluid_interphase_impulse,
            grain_drag_force=grain_drag_force,
            grain_buoyancy_force=buoyancy_force,
            fluid_porosity=fluid_porosity,
            grain_porosity=grain_porosity,
            interpolated_fluid_velocity=u_f_loc,
            interpolated_fluid_density=rho_f_loc,
            interpolated_pressure_gradient=grad_p,
            drag=drag,
            momentum_residual=momentum_residual,
            net_momentum_defect=net_momentum_defect,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Variable-Smoothing-Length Polydisperse WCSPH on Hierarchical Cell Lists
# ---------------------------------------------------------------------------


@final
class PolydisperseWCSPHResult(StrictModule):
    """Conservative variable-h WCSPH forces, continuity rates, and momentum defect."""

    force: Array
    acceleration: Array
    pressure_force: Array
    viscous_force: Array
    density_rate: Array
    pressure: Array
    sound_speed: Array
    net_force: Array
    net_force_defect: Array
    successful: Array


@final
class PolydisperseWCSPHPlan(StrictModule, NonTrainableState):
    """Variable-h polydisperse WCSPH with symmetric gather-scatter kernel averaging."""

    material: BarotropicMaterialProtocol
    kernel: AbstractSPHSmoothingKernel
    kinematic_viscosity: float = eqx.field(static=True)
    artificial_viscosity_alpha: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        material: BarotropicMaterialProtocol,
        kernel: AbstractSPHSmoothingKernel,
        /,
        *,
        kinematic_viscosity: float = 0.0,
        artificial_viscosity_alpha: float = 0.0,
        regularization: float = 0.01,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        nu = float(kinematic_viscosity)
        alpha = float(artificial_viscosity_alpha)
        reg = float(regularization)
        if not isfinite(nu) or nu < 0.0:
            raise ValueError("kinematic_viscosity must be finite and non-negative.")
        if not isfinite(alpha) or alpha < 0.0:
            raise ValueError(
                "artificial_viscosity_alpha must be finite and non-negative."
            )
        if not isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "polydisperse-wcsph-plan",
                "material": material.material_id,
                "kernel": kernel.kernel_id,
                "kinematic_viscosity": nu,
                "artificial_viscosity_alpha": alpha,
                "regularization": reg,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.material = material
        self.kernel = kernel
        self.kinematic_viscosity = nu
        self.artificial_viscosity_alpha = alpha
        self.regularization = reg
        self.plan_id = identifier

    def build_neighborhood_plan(
        self,
        smoothing_lengths: ArrayLike,
        box: ParticleBox,
        /,
        *,
        maximum_particles_per_cell: int,
        maximum_pairs: int,
        skin: float = 0.0,
        max_levels: int = 8,
        min_ratio: float = 1.05,
        volume_fraction: float = 0.5,
        maximum_candidate_slots: int = 10_000_000,
    ) -> tuple[HierarchicalRadiusParticleNeighborhoodPlan, HGridOptimizationResult]:
        """Construct an Ogarko–Luding optimized hierarchical radius neighborhood plan."""
        h_host = np.asarray(smoothing_lengths, dtype=np.float64)
        if (
            h_host.ndim != 1
            or h_host.size == 0
            or np.any(~np.isfinite(h_host))
            or np.any(h_host <= 0.0)
        ):
            raise ValueError("smoothing_lengths must be a finite positive 1D array.")
        support_radii = self.kernel.support_factor * h_host
        opt = optimize_hgrid_levels(
            support_radii,
            max_levels=max_levels,
            min_ratio=min_ratio,
            dimension=box.ambient_dimension,
            skin=skin,
            volume_fraction=volume_fraction,
        )
        neighborhood_plan = HierarchicalRadiusParticleNeighborhoodPlan(
            support_radii,
            opt.level_edges,
            maximum_particles_per_cell,
            maximum_pairs,
            box,
            skin=skin,
            maximum_candidate_slots=maximum_candidate_slots,
        )
        return neighborhood_plan, opt

    def evaluate(
        self,
        particles: ParticleDiscretization,
        neighborhood_state: ParticleNeighborhoodState,
        positions: ArrayLike,
        velocity: ArrayLike,
        density: ArrayLike,
        smoothing_lengths: ArrayLike,
        /,
        *,
        gravity: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> PolydisperseWCSPHResult:
        """Evaluate pairwise-conservative variable-h WCSPH forces and continuity rate."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        if not isinstance(neighborhood_state, ParticleNeighborhoodState):
            raise TypeError("neighborhood_state must be a ParticleNeighborhoodState.")
        execution_ = (
            ParticleExecutionPolicy(accumulation="compensated")
            if execution is None
            else execution
        )
        precision_ = ParticlePrecisionPolicy() if precision is None else precision

        pos = precision_.evaluation(positions)
        vel = precision_.evaluation(velocity)
        rho = precision_.evaluation(density)
        h = precision_.evaluation(smoothing_lengths)
        count = particles.capacity
        dim = particles.ambient_dimension
        if pos.shape != (count, dim) or vel.shape != (count, dim):
            raise ValueError("positions and velocity must have shape (particles, dim).")
        if rho.shape != (count,) or h.shape != (count,):
            raise ValueError(
                "density and smoothing_lengths must have shape (particles,)."
            )

        dtype = pos.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        active = particles.active_mask
        safe_rho = jnp.where(active & (rho > zero), rho, jnp.asarray(1.0, dtype=dtype))
        safe_h = jnp.where(active & (h > zero), h, jnp.asarray(1.0, dtype=dtype))
        masses = precision_.evaluation(particles.safe_masses)

        pressure = jnp.where(active, self.material.pressure(safe_rho).astype(dtype), zero)
        sound = jnp.where(active, self.material.sound_speed(safe_rho).astype(dtype), zero)

        pairs = neighborhood_state.pair_relation
        geometry = particle_pair_geometry(pos, pairs, box=neighborhood_state.box)
        left = pairs.left_indices
        right = pairs.right_indices
        h_l = safe_h[left]
        h_r = safe_h[right]
        support_l = self.kernel.support_radius(h_l)
        support_r = self.kernel.support_radius(h_r)
        valid = (
            neighborhood_state.successful
            & pairs.valid
            & geometry.valid
            & active[left]
            & active[right]
            & (geometry.distance > zero)
            & (geometry.distance < jnp.maximum(support_l, support_r))
        )

        # Symmetric gather-scatter kernel gradient: 0.5 * (gradW(r_ij, h_i) + gradW(r_ij, h_j)).
        grad_l = self.kernel.gradient(
            geometry.displacement, geometry.distance, h_l
        ).astype(dtype)
        grad_r = self.kernel.gradient(
            geometry.displacement, geometry.distance, h_r
        ).astype(dtype)
        grad_sym = half * (grad_l + grad_r)

        p_over_rho2 = pressure / (safe_rho * safe_rho)
        m_pair = masses[left] * masses[right]
        pair_pressure = jnp.where(
            valid[:, None],
            (-m_pair * (p_over_rho2[left] + p_over_rho2[right]))[:, None] * grad_sym,
            zero,
        )

        dv = vel[left] - vel[right]
        h_avg = half * (h_l + h_r)
        r_sq = geometry.distance * geometry.distance
        denom = r_sq + jnp.asarray(self.regularization, dtype=dtype) * h_avg * h_avg
        pair_viscous = jnp.zeros_like(pair_pressure)
        if self.kinematic_viscosity > 0.0:
            mu_l = jnp.asarray(self.kinematic_viscosity, dtype=dtype) * safe_rho[left]
            mu_r = jnp.asarray(self.kinematic_viscosity, dtype=dtype) * safe_rho[right]
            radial = jnp.sum(geometry.displacement * grad_sym, axis=-1)
            visc_coeff = (
                m_pair
                * (mu_l + mu_r)
                / (safe_rho[left] * safe_rho[right])
                * radial
                / denom
            )
            pair_viscous = pair_viscous + jnp.where(
                valid[:, None], visc_coeff[:, None] * dv, zero
            )
        if self.artificial_viscosity_alpha > 0.0:
            v_dot_r = jnp.sum(dv * geometry.displacement, axis=-1)
            approaching = v_dot_r < zero
            c_avg = half * (sound[left] + sound[right])
            rho_avg = half * (safe_rho[left] + safe_rho[right])
            mu_ij = h_avg * jnp.minimum(v_dot_r, zero) / denom
            pi_ij = jnp.where(
                approaching,
                -jnp.asarray(self.artificial_viscosity_alpha, dtype=dtype)
                * c_avg
                * mu_ij
                / rho_avg,
                zero,
            )
            pair_viscous = pair_viscous + jnp.where(
                valid[:, None], (-m_pair * pi_ij)[:, None] * grad_sym, zero
            )

        pressure_force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation(pair_pressure),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        viscous_force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation(pair_viscous),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        internal_force = jnp.where(active[:, None], pressure_force + viscous_force, zero)
        total_force = internal_force
        if gravity is not None:
            g_vec = jnp.asarray(gravity, dtype=dtype)
            if g_vec.shape != (dim,):
                raise ValueError("gravity must match particle ambient dimension.")
            total_force = total_force + jnp.where(
                active[:, None], masses[:, None] * g_vec[None, :], zero
            )

        pair_v_grad = jnp.sum(dv * grad_sym, axis=-1)
        density_rate = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(masses[right] * pair_v_grad),
                precision_.accumulation(masses[left] * pair_v_grad),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        density_rate = jnp.where(active, density_rate, zero)
        acceleration = jnp.where(active[:, None], total_force / masses[:, None], zero)

        # Pairwise internal force conservation certificate (excluding external gravity).
        net_internal = compensated_sum(precision_.certification(internal_force), axis=0)
        net_force_defect = jnp.linalg.norm(net_internal)
        successful = (
            neighborhood_state.successful
            & jnp.all(jnp.where(active, rho > zero, True))
            & jnp.all(jnp.where(active, h > zero, True))
            & jnp.all(jnp.isfinite(total_force))
            & jnp.all(jnp.isfinite(density_rate))
        )
        return PolydisperseWCSPHResult(
            force=precision_.output(total_force),
            acceleration=precision_.output(acceleration),
            pressure_force=precision_.output(
                jnp.where(active[:, None], pressure_force, zero)
            ),
            viscous_force=precision_.output(
                jnp.where(active[:, None], viscous_force, zero)
            ),
            density_rate=precision_.output(density_rate),
            pressure=precision_.output(pressure),
            sound_speed=precision_.output(sound),
            net_force=net_internal,
            net_force_defect=net_force_defect,
            successful=successful,
        )


__all__ = [
    "PolydisperseWCSPHPlan",
    "PolydisperseWCSPHResult",
    "ResolvedSPHDEMCouplingPlan",
    "ResolvedSPHDEMLedger",
    "ResolvedSPHDEMResult",
    "ResolvedWallCouplingKind",
    "RigidBodyWallMarkerSet",
    "SemiResolvedSPHDEMCouplingPlan",
    "SemiResolvedSPHDEMResult",
]
