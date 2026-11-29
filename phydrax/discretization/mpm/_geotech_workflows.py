#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Geotechnical MPM boundary, equilibrium, staged construction, and ALE workflows.

Implements:
  - ``BasalFrictionField``, ``MaterialInducedBoundaryFrictionPlan`` (MIBF), and
    ``AdhesiveMPMContactPlan`` (tensile bond cutoff + Coulomb friction).
  - ``KelvinVoigtBoundaryPlan``: elastic spring restoring traction composed onto
    ``LysmerKuhlemeyerDashpot`` to eliminate low-frequency static drift.
  - ``geostatic_k0_state``: exact depth-integrated geostatic ``K_0`` stress and
    hydrostatic pore-pressure initializer with zero initial nodal imbalance.
  - ``CundallDynamicRelaxationPlan``: Cundall local non-viscous damping with
    unbalanced-force ratio convergence diagnostics.
  - ``StagedExcavationConstructionPlan``: cohort activation/excavation built on
    ``MPMParticleLifecyclePlan`` active masks.
  - ``MovingWindowGridOffsetPlan``: ALE integer-cell sliding grid-origin tracker
    for long-runout landslides and avalanches without remeshing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from math import inf, isfinite, isnan, pi
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from ._contact import MPMGridConstraintResult
from ._lifecycle_amr import MPMLifecycleState, MPMParticleLifecyclePlan
from ._loads import LysmerKuhlemeyerDashpot
from ._types import MPMParticleState


def _scalar_float(value: float, name: str, /) -> float:
    if isinstance(value, Tracer):
        raise TypeError(f"{name} must be a static host float, not a JAX tracer.")
    out = float(value)
    if not isfinite(out):
        raise ValueError(f"{name} must be finite.")
    return out


def _safe_sqrt(sq: Array, /) -> Array:
    pos = sq > 0.0
    return jnp.where(
        pos,
        jnp.sqrt(jnp.where(pos, sq, jnp.ones_like(sq))),
        jnp.zeros_like(sq),
    )


def _geometry_identity(geometry: Any, /) -> dict[str, Any]:
    _, treedef = jax.tree_util.tree_flatten(geometry)
    return {
        "type": f"{type(geometry).__module__}.{type(geometry).__qualname__}",
        "structure": repr(treedef),
        "leaves": array_tree_fingerprint(geometry),
    }


# ---------------------------------------------------------------------------
# 1. BasalFrictionField, MIBF, and AdhesiveMPMContactPlan
# ---------------------------------------------------------------------------


@final
class BasalFrictionField(StrictModule, NonTrainableState):
    """Spatially varying basal Coulomb friction coefficient ``mu(x) >= 0``.

    Supports structured-grid multilinear interpolation (``from_grid``) or an
    explicit callable evaluator (``from_callable``).
    """

    origin: Array | None
    spacing: Array | None
    grid_values: Array | None
    evaluator: Callable[[Array], ArrayLike] | None
    dimension: int = eqx.field(static=True)
    field_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        dimension: int,
        origin: Array | None = None,
        spacing: Array | None = None,
        grid_values: Array | None = None,
        evaluator: Callable[[Array], ArrayLike] | None = None,
        field_id: str,
    ) -> None:
        dim = int(dimension)
        if dim not in (1, 2, 3):
            raise ValueError("BasalFrictionField supports dimensions 1, 2, and 3.")
        if (grid_values is None) == (evaluator is None):
            raise ValueError("Provide either grid_values or evaluator, not both.")
        if not field_id:
            raise ValueError("field_id must be non-empty.")
        self.origin = origin
        self.spacing = spacing
        self.grid_values = grid_values
        self.evaluator = evaluator
        self.dimension = dim
        self.field_id = str(field_id)

    @classmethod
    def from_grid(
        cls,
        origin: ArrayLike,
        spacing: ArrayLike,
        values: ArrayLike,
        /,
    ) -> BasalFrictionField:
        orig = np.asarray(origin, dtype=np.float64)
        dx = np.asarray(spacing, dtype=np.float64)
        vals = np.asarray(values, dtype=np.float64)
        if orig.ndim != 1 or orig.size not in (1, 2, 3) or dx.shape != orig.shape:
            raise ValueError("origin and spacing must be matching 1D vectors (1..3).")
        if vals.ndim != orig.size or any(s < 2 for s in vals.shape):
            raise ValueError(
                "grid values must have shape matching dimension with size >= 2."
            )
        if (
            np.any(~np.isfinite(orig))
            or np.any(~np.isfinite(dx))
            or np.any(dx <= 0.0)
            or np.any(~np.isfinite(vals))
            or np.any(vals < 0.0)
        ):
            raise ValueError("BasalFrictionField grid geometry/values are invalid.")
        fid = canonical_fingerprint(
            {
                "kind": "basal-friction-grid",
                "origin": array_tree_fingerprint(orig),
                "spacing": array_tree_fingerprint(dx),
                "values": array_tree_fingerprint(vals),
            }
        )
        return cls(
            dimension=orig.size,
            origin=jnp.asarray(orig),
            spacing=jnp.asarray(dx),
            grid_values=jnp.asarray(vals),
            field_id=fid,
        )

    @classmethod
    def from_callable(
        cls,
        evaluator: Callable[[Array], ArrayLike],
        /,
        *,
        dimension: int,
        field_id: str,
    ) -> BasalFrictionField:
        if not callable(evaluator):
            raise TypeError("evaluator must be callable.")
        if not field_id:
            raise ValueError("Callable BasalFrictionField requires a non-empty field_id.")
        return cls(
            dimension=dimension,
            evaluator=evaluator,
            field_id=canonical_fingerprint(
                {
                    "kind": "basal-friction-callable",
                    "dimension": int(dimension),
                    "field_id": str(field_id),
                }
            ),
        )

    def evaluate(self, coordinates: ArrayLike, /) -> Array:
        coords = jnp.asarray(coordinates)
        if coords.ndim < 1 or coords.shape[-1] != self.dimension:
            raise ValueError(f"Coordinates must end in dimension {self.dimension}.")
        dtype = coords.dtype
        if self.evaluator is not None:
            result = jnp.asarray(self.evaluator(coords), dtype=dtype)
            return jnp.broadcast_to(result, coords.shape[:-1])
        origin = self.origin
        spacing = self.spacing
        values = self.grid_values
        if origin is None or spacing is None or values is None:
            raise RuntimeError("BasalFrictionField grid storage is uninitialized.")
        flat = coords.reshape((-1, self.dimension))
        rel = (flat - origin.astype(dtype)[None, :]) / spacing.astype(dtype)[None, :]
        lowers: list[Array] = []
        uppers: list[Array] = []
        fracs: list[Array] = []
        zero = jnp.asarray(0.0, dtype=dtype)
        zero_i32 = jnp.asarray(0, dtype=jnp.int32)
        for axis in range(self.dimension):
            n_axis = values.shape[axis]
            upper_bound = jnp.asarray(n_axis - 1, dtype=dtype)
            clamped = jnp.clip(rel[:, axis], zero, upper_bound)
            lo = jnp.clip(
                jnp.floor(clamped).astype(jnp.int32),
                zero_i32,
                jnp.asarray(n_axis - 2, dtype=jnp.int32),
            )
            hi = lo + 1
            frac = clamped - lo.astype(dtype)
            lowers.append(lo)
            uppers.append(hi)
            fracs.append(frac)
        accum = jnp.zeros((flat.shape[0],), dtype=dtype)
        vals_typed = values.astype(dtype)
        for corner in product((0, 1), repeat=self.dimension):
            idx = tuple(uppers[a] if side else lowers[a] for a, side in enumerate(corner))
            weight = jnp.ones((flat.shape[0],), dtype=dtype)
            for a, side in enumerate(corner):
                weight = weight * (fracs[a] if side else 1.0 - fracs[a])
            accum = accum + weight * vals_typed[idx]
        return accum.reshape(coords.shape[:-1])


@final
class MaterialInducedBoundaryFrictionPlan(StrictModule, NonTrainableState):
    """Material-Induced Boundary Friction (MIBF) with spatially varying ``mu(x)``.

    Caps boundary friction at the internal soil friction coefficient
    ``mu_eff(x) = min(tan(phi_material), basal_friction(x))`` and supports
    optional boundary cohesion ``boundary_cohesion * nodal_area * dt``.
    """

    geometry: Any
    basal_friction: BasalFrictionField
    material_friction_angle: float = eqx.field(static=True)
    boundary_cohesion: float = eqx.field(static=True)
    contact_band: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        geometry: Any,
        basal_friction: BasalFrictionField,
        /,
        *,
        material_friction_angle: float,
        boundary_cohesion: float = 0.0,
        contact_band: float = 0.0,
    ) -> None:
        if geometry is None:
            raise TypeError("geometry must provide signed_distance and boundary_normal.")
        phi = _scalar_float(material_friction_angle, "material_friction_angle")
        coh = _scalar_float(boundary_cohesion, "boundary_cohesion")
        band = _scalar_float(contact_band, "contact_band")
        if phi < 0.0 or phi >= pi / 2.0 or coh < 0.0 or band < 0.0:
            raise ValueError("MIBF friction angle, cohesion, or contact band invalid.")
        self.geometry = geometry
        self.basal_friction = basal_friction
        self.material_friction_angle = phi
        self.boundary_cohesion = coh
        self.contact_band = band
        self.plan_id = canonical_fingerprint(
            {
                "kind": "material-induced-boundary-friction",
                "geometry": _geometry_identity(geometry),
                "basal_friction": basal_friction.field_id,
                "material_friction_angle": phi,
                "boundary_cohesion": coh,
                "contact_band": band,
            }
        )

    def effective_friction(self, coordinates: ArrayLike, /) -> Array:
        basal = self.basal_friction.evaluate(coordinates)
        mu_mat = jnp.tan(jnp.asarray(self.material_friction_angle, dtype=basal.dtype))
        return jnp.minimum(basal, mu_mat)

    def apply(
        self,
        coordinates: ArrayLike,
        velocity: ArrayLike,
        mass: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        nodal_area: ArrayLike | None = None,
    ) -> MPMGridConstraintResult:
        coords = jnp.asarray(coordinates)
        vel = jnp.asarray(velocity)
        dtype = vel.dtype
        mass_ = jnp.asarray(mass, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        if coords.shape != vel.shape or mass_.shape != vel.shape[:-1]:
            raise ValueError("MIBF coordinate, velocity, and mass shapes must align.")
        distance = self.geometry.signed_distance(coords)
        normal = self.geometry.boundary_normal(coords)
        n_norm = _safe_sqrt(jnp.sum(normal * normal, axis=-1))
        reliable = jnp.isfinite(n_norm) & (n_norm > 1.0e-12)
        normal = normal / jnp.where(reliable, n_norm, 1.0)[..., None]

        mu_eff = self.effective_friction(coords).astype(dtype)
        mu_valid = jnp.all(jnp.isfinite(mu_eff) & (mu_eff >= 0.0))
        normal_speed = jnp.sum(vel * normal, axis=-1)
        occupied = mass_ > 0.0
        safe_mass = jnp.where(occupied, mass_, jnp.ones_like(mass_))
        contact_req = occupied & (distance <= jnp.asarray(self.contact_band, dtype=dtype))
        j_n = mass_ * jnp.maximum(-normal_speed, 0.0)
        active = contact_req & reliable & (j_n > 0.0)

        tangential = vel - normal_speed[..., None] * normal
        v_t_sq = jnp.sum(tangential * tangential, axis=-1)
        v_t = _safe_sqrt(v_t_sq)
        t_dir = tangential / jnp.where(v_t > 0.0, v_t, 1.0)[..., None]

        area = (
            jnp.zeros_like(mass_)
            if nodal_area is None
            else jnp.broadcast_to(jnp.asarray(nodal_area, dtype=dtype), mass_.shape)
        )
        coh_impulse = (
            jnp.asarray(self.boundary_cohesion, dtype=dtype) * area * jnp.maximum(dt, 0.0)
        )
        cap_t = mu_eff * j_n + coh_impulse
        stick_smooth = (cap_t > 0.0) & (mass_ * v_t <= cap_t)
        j_t_vec = jnp.where(
            stick_smooth[..., None],
            mass_[..., None] * tangential,
            cap_t[..., None] * t_dir,
        )
        impulse = jnp.where(
            active[..., None],
            j_n[..., None] * normal - j_t_vec,
            0.0,
        )
        next_vel = vel + impulse / safe_mass[..., None]
        kinetic_delta = (
            0.5
            * mass_
            * (jnp.sum(next_vel * next_vel, axis=-1) - jnp.sum(vel * vel, axis=-1))
        )
        work = compensated_sum(jnp.where(active, kinetic_delta, 0.0))
        # Exact impulsive tangential kinetic-energy loss: j_t * (v_t - 0.5 * j_t / m).
        tangential_diss = jnp.where(
            stick_smooth,
            0.5 * mass_ * v_t_sq,
            cap_t * (v_t - 0.5 * cap_t / safe_mass),
        )
        dissipation = compensated_sum(jnp.where(active, tangential_diss, 0.0))
        total_impulse = compensated_sum(impulse.reshape((-1, vel.shape[-1])), axis=0)
        sticking = active & (mass_ * v_t <= cap_t)
        mode = jnp.where(active, jnp.where(sticking, 1, 2), 0).astype(jnp.int32)
        successful = (
            mu_valid
            & jnp.all(~contact_req | reliable)
            & jnp.isfinite(dt)
            & (dt >= 0.0)
            & jnp.all(jnp.isfinite(next_vel))
        )
        return MPMGridConstraintResult(
            next_vel,
            total_impulse,
            work,
            dissipation,
            jnp.asarray(jnp.inf, dtype=dtype),
            active,
            mode,
            successful,
        )


@final
class AdhesiveMPMContactResult(StrictModule):
    """Adhesive contact constraint result plus updated nodal bond state."""

    constraint: MPMGridConstraintResult
    bonded: Array
    debonded_count: Array


@final
class AdhesiveMPMContactPlan(StrictModule, NonTrainableState):
    """Rigid MPM contact with tensile adhesive bond cutoff and Coulomb friction."""

    geometry: Any
    friction_coefficient: float = eqx.field(static=True)
    tensile_bond_strength: float = eqx.field(static=True)
    contact_band: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        geometry: Any,
        /,
        *,
        friction_coefficient: float,
        tensile_bond_strength: float,
        contact_band: float = 0.0,
    ) -> None:
        if geometry is None:
            raise TypeError("geometry must provide signed_distance and boundary_normal.")
        mu = _scalar_float(friction_coefficient, "friction_coefficient")
        sigma_adh = _scalar_float(tensile_bond_strength, "tensile_bond_strength")
        band = _scalar_float(contact_band, "contact_band")
        if mu < 0.0 or sigma_adh < 0.0 or band < 0.0:
            raise ValueError("Adhesive contact parameters must be nonnegative.")
        self.geometry = geometry
        self.friction_coefficient = mu
        self.tensile_bond_strength = sigma_adh
        self.contact_band = band
        self.plan_id = canonical_fingerprint(
            {
                "kind": "adhesive-mpm-contact",
                "geometry": _geometry_identity(geometry),
                "friction_coefficient": mu,
                "tensile_bond_strength": sigma_adh,
                "contact_band": band,
            }
        )

    def apply(
        self,
        coordinates: ArrayLike,
        velocity: ArrayLike,
        mass: ArrayLike,
        bonded: ArrayLike,
        nodal_area: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> AdhesiveMPMContactResult:
        coords = jnp.asarray(coordinates)
        vel = jnp.asarray(velocity)
        dtype = vel.dtype
        mass_ = jnp.asarray(mass, dtype=dtype)
        bonded_ = jnp.asarray(bonded, dtype=jnp.bool_)
        area = jnp.broadcast_to(jnp.asarray(nodal_area, dtype=dtype), mass_.shape)
        dt = jnp.asarray(step_size, dtype=dtype)
        if (
            coords.shape != vel.shape
            or mass_.shape != vel.shape[:-1]
            or bonded_.shape != mass_.shape
        ):
            raise ValueError("Adhesive contact inputs must share nodal shapes.")

        distance = self.geometry.signed_distance(coords)
        normal = self.geometry.boundary_normal(coords)
        n_norm = _safe_sqrt(jnp.sum(normal * normal, axis=-1))
        reliable = jnp.isfinite(n_norm) & (n_norm > 1.0e-12)
        normal = normal / jnp.where(reliable, n_norm, 1.0)[..., None]

        v_n = jnp.sum(vel * normal, axis=-1)
        occupied = mass_ > 0.0
        safe_mass = jnp.where(occupied, mass_, jnp.ones_like(mass_))
        contact_req = occupied & (distance <= jnp.asarray(self.contact_band, dtype=dtype))
        in_band = contact_req & reliable

        # Compressive normal impulse (v_n < 0).
        comp_active = in_band & (v_n < 0.0)
        j_n_comp = jnp.where(comp_active, mass_ * (-v_n), 0.0)

        # Tensile adhesive bond impulse (v_n > 0 while bonded).
        j_bond_max = (
            jnp.asarray(self.tensile_bond_strength, dtype=dtype)
            * area
            * jnp.maximum(dt, 0.0)
        )
        bonded_in_band = in_band & bonded_
        tens_cand = bonded_in_band & (v_n > 0.0)
        j_pull_req = mass_ * jnp.maximum(v_n, 0.0)
        debonded = tens_cand & (j_pull_req > j_bond_max)
        j_n_tens = jnp.where(tens_cand, -jnp.minimum(j_pull_req, j_bond_max), 0.0)
        bonded_next = bonded_ & ~debonded

        j_n = j_n_comp + j_n_tens
        # Include intact bonded nodes at v_n == 0 so tangential shear stays continuous.
        active = comp_active | bonded_in_band

        # Coulomb friction on compressive contact and intact bonded shear.
        tangential = vel - v_n[..., None] * normal
        v_t_sq = jnp.sum(tangential * tangential, axis=-1)
        v_t = _safe_sqrt(v_t_sq)
        t_dir = tangential / jnp.where(v_t > 0.0, v_t, 1.0)[..., None]
        mu = jnp.asarray(self.friction_coefficient, dtype=dtype)
        friction_cap = mu * j_n_comp + jnp.where(
            in_band & bonded_next, mu * j_bond_max, 0.0
        )
        stick_smooth = (friction_cap > 0.0) & (mass_ * v_t <= friction_cap)
        j_t_vec = jnp.where(
            stick_smooth[..., None],
            mass_[..., None] * tangential,
            friction_cap[..., None] * t_dir,
        )

        impulse = jnp.where(
            active[..., None],
            j_n[..., None] * normal - j_t_vec,
            0.0,
        )
        next_vel = vel + impulse / safe_mass[..., None]
        kinetic_delta = (
            0.5
            * mass_
            * (jnp.sum(next_vel * next_vel, axis=-1) - jnp.sum(vel * vel, axis=-1))
        )
        work = compensated_sum(jnp.where(active, kinetic_delta, 0.0))
        tangential_diss = jnp.where(
            stick_smooth,
            0.5 * mass_ * v_t_sq,
            friction_cap * (v_t - 0.5 * friction_cap / safe_mass),
        )
        dissipation = compensated_sum(jnp.where(active, tangential_diss, 0.0))
        total_impulse = compensated_sum(impulse.reshape((-1, vel.shape[-1])), axis=0)
        mode = jnp.where(
            comp_active,
            1,
            jnp.where(bonded_in_band & ~debonded, 3, jnp.where(debonded, 4, 0)),
        ).astype(jnp.int32)
        successful = (
            jnp.all(~contact_req | reliable)
            & jnp.isfinite(dt)
            & (dt >= 0.0)
            & jnp.all(area >= 0.0)
            & jnp.all(jnp.isfinite(next_vel))
        )
        constraint = MPMGridConstraintResult(
            next_vel,
            total_impulse,
            work,
            dissipation,
            jnp.asarray(jnp.inf, dtype=dtype),
            active,
            mode,
            successful,
        )
        return AdhesiveMPMContactResult(
            constraint=constraint,
            bonded=bonded_next,
            debonded_count=jnp.sum(debonded, dtype=jnp.int32),
        )


# ---------------------------------------------------------------------------
# 2. KelvinVoigtBoundaryPlan (Dashpot + Elastic Spring)
# ---------------------------------------------------------------------------


@final
class KelvinVoigtBoundaryResult(StrictModule):
    """Combined radiation-absorbing dashpot + elastic restoring spring traction."""

    force: Array
    dashpot_force: Array
    spring_force: Array
    impulse: Array
    work: Array
    dissipation: Array
    spring_potential_energy: Array
    successful: Array


@final
class KelvinVoigtBoundaryPlan(StrictModule, NonTrainableState):
    """Kelvin-Voigt absorbing boundary composing ``LysmerKuhlemeyerDashpot`` + spring.

    Adds elastic restoring traction ``t_spring = -(k_t u + (k_n - k_t)(u . n) n)``
    integrated over nodal boundary areas ``|A_i|`` onto the viscous dashpot
    traction, eliminating low-frequency static rigid-body drift under sustained
    or seismic loading while preserving wave absorption.
    """

    dashpot: LysmerKuhlemeyerDashpot
    normal_stiffness: Array
    tangential_stiffness: Array
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        dashpot: LysmerKuhlemeyerDashpot,
        normal_stiffness: ArrayLike,
        tangential_stiffness: ArrayLike,
    ) -> None:
        k_n = np.broadcast_to(
            np.asarray(normal_stiffness, dtype=np.float64), dashpot.nodal_shape
        )
        k_t = np.broadcast_to(
            np.asarray(tangential_stiffness, dtype=np.float64), dashpot.nodal_shape
        )
        if (
            np.any(~np.isfinite(k_n))
            or np.any(~np.isfinite(k_t))
            or np.any(k_n < 0.0)
            or np.any(k_t < 0.0)
        ):
            raise ValueError(
                "Kelvin-Voigt spring stiffnesses must be finite and nonnegative."
            )
        self.dashpot = dashpot
        self.normal_stiffness = jnp.asarray(k_n)
        self.tangential_stiffness = jnp.asarray(k_t)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "kelvin-voigt-boundary",
                "dashpot": dashpot.prepared_id,
                "normal_stiffness": array_tree_fingerprint(k_n),
                "tangential_stiffness": array_tree_fingerprint(k_t),
            }
        )

    def evaluate(
        self,
        grid_displacement: ArrayLike,
        grid_velocity: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> KelvinVoigtBoundaryResult:
        vel = jnp.asarray(grid_velocity)
        dtype = vel.dtype
        disp = jnp.asarray(grid_displacement, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        if disp.shape != vel.shape:
            raise ValueError("Boundary displacement and velocity must share shape.")
        dash_res = self.dashpot.evaluate(vel, dt)

        shape = vel.shape[:-1]
        dim = self.dashpot.dimension
        areas = self.dashpot.nodal_area_vectors.reshape(shape + (dim,)).astype(dtype)
        mag = _safe_sqrt(jnp.sum(areas * areas, axis=-1))
        normal = areas / jnp.where(mag > 0.0, mag, 1.0)[..., None]
        k_n = self.normal_stiffness.reshape(shape).astype(dtype)
        k_t = self.tangential_stiffness.reshape(shape).astype(dtype)

        u_n = jnp.sum(disp * normal, axis=-1)
        spring_force = -(
            mag[..., None]
            * (k_t[..., None] * disp + (k_n - k_t)[..., None] * u_n[..., None] * normal)
        )
        total_force = dash_res.force + spring_force
        spring_energy = 0.5 * jnp.sum(-spring_force * disp)
        total_work = dt * jnp.sum(total_force * vel)
        successful = (
            dash_res.successful
            & jnp.all(jnp.isfinite(disp))
            & jnp.all(jnp.isfinite(spring_force))
            & jnp.isfinite(spring_energy)
        )
        return KelvinVoigtBoundaryResult(
            force=total_force,
            dashpot_force=dash_res.force,
            spring_force=spring_force,
            impulse=dt * total_force,
            work=total_work,
            dissipation=dash_res.dissipation,
            spring_potential_energy=spring_energy,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 3. geostatic_k0_state (Exact depth-integrated K0 equilibrium initializer)
# ---------------------------------------------------------------------------


@final
class GeostaticK0State(StrictModule):
    """Exact depth-integrated geostatic ``K_0`` stress and pore-pressure state."""

    effective_stress: Array
    total_stress: Array
    pore_pressure: Array
    vertical_stress_effective: Array
    horizontal_stress_effective: Array
    prestressed_state: Any
    admissible: Array


def geostatic_k0_state(
    positions: ArrayLike,
    surface_elevation: ArrayLike,
    bulk_density: ArrayLike,
    k0: ArrayLike,
    /,
    *,
    gravity: ArrayLike = 9.81,
    vertical_axis: int = -1,
    water_table_elevation: ArrayLike | None = None,
    fluid_density: ArrayLike = 1000.0,
    layer_top_elevations: ArrayLike | None = None,
    layer_densities: ArrayLike | None = None,
    constitutive_plan: Any = None,
    parameters: Any = None,
    init_kwargs: dict[str, Any] | None = None,
) -> GeostaticK0State:
    """Compute exact depth-integrated geostatic ``K_0`` stresses with zero imbalance.

    Supports either scalar/uniform ``bulk_density`` or piecewise-constant
    stratigraphy given by ``layer_top_elevations`` (descending from surface)
    and ``layer_densities``. Tension-positive convention:
      ``sigma_v_total(z) = -int_z^{z_surf} rho(z') g dz' <= 0``,
      ``p_w(z) = rho_w g max(z_wt - z, 0) >= 0``,
      ``sigma_v_eff = sigma_v_total + p_w``,
      ``sigma_h_eff = K_0 * sigma_v_eff``.
    """
    pos = jnp.asarray(positions)
    if not jnp.issubdtype(pos.dtype, jnp.inexact):
        pos = pos.astype(jnp.float64)
    dtype = pos.dtype
    if pos.ndim == 1:
        z = pos
        v_axis = 2
    elif pos.ndim == 2 and pos.shape[1] in (1, 2, 3):
        v_axis = vertical_axis if vertical_axis >= 0 else pos.shape[1] + vertical_axis
        if not 0 <= v_axis < pos.shape[1]:
            raise ValueError("vertical_axis is out of bounds for positions.")
        z = pos[:, v_axis]
    else:
        raise ValueError("positions must have shape (N,) or (N, dim) with dim in 1..3.")

    n_pts = z.shape[0]
    z_surf = jnp.asarray(surface_elevation, dtype=dtype)
    grav = jnp.asarray(gravity, dtype=dtype)
    k0_arr = jnp.broadcast_to(jnp.asarray(k0, dtype=dtype), (n_pts,))

    if (layer_top_elevations is None) != (layer_densities is None):
        raise ValueError(
            "Provide both layer_top_elevations and layer_densities, or neither."
        )
    if layer_top_elevations is not None and layer_densities is not None:
        tops = jnp.asarray(layer_top_elevations, dtype=dtype)
        rhos = jnp.asarray(layer_densities, dtype=dtype)
        if tops.ndim != 1 or rhos.shape != tops.shape or tops.size == 0:
            raise ValueError("layer_top_elevations and layer_densities must match 1D.")
        tops_descending = jnp.all(jnp.isfinite(tops)) & (
            jnp.all(tops[:-1] > tops[1:]) if tops.size > 1 else jnp.asarray(True)
        )
        # Each layer k spans [bottom_k, top_k]; bottom of lowest layer is -inf.
        bottoms = jnp.concatenate((tops[1:], jnp.asarray((-jnp.inf,), dtype=dtype)))
        # Overlap of [z, z_surf] with each layer [bottom_k, top_k].
        upper = jnp.minimum(z_surf, tops)[None, :]
        lower = jnp.maximum(z[:, None], bottoms[None, :])
        thickness = jnp.maximum(upper - lower, 0.0)
        sigma_v_total = -grav * jnp.sum(thickness * rhos[None, :], axis=1)
        density_ok = tops_descending & jnp.all(jnp.isfinite(rhos) & (rhos > 0.0))
    else:
        rho = jnp.broadcast_to(jnp.asarray(bulk_density, dtype=dtype), (n_pts,))
        depth = jnp.maximum(z_surf - z, 0.0)
        sigma_v_total = -rho * grav * depth
        density_ok = jnp.all(jnp.isfinite(rho) & (rho > 0.0))

    if water_table_elevation is None:
        pw = jnp.zeros((n_pts,), dtype=dtype)
        rho_w_ok = jnp.asarray(True)
    else:
        z_wt = jnp.asarray(water_table_elevation, dtype=dtype)
        rho_w = jnp.asarray(fluid_density, dtype=dtype)
        # Include overburden weight of ponded water above surface_elevation.
        ponded_depth = jnp.maximum(z_wt - jnp.maximum(z, z_surf), 0.0)
        sigma_v_total = sigma_v_total - rho_w * grav * ponded_depth
        pw = rho_w * grav * jnp.maximum(z_wt - z, 0.0)
        rho_w_ok = jnp.isfinite(rho_w) & (rho_w > 0.0) & jnp.isfinite(z_wt)

    sigma_v_eff = sigma_v_total + pw
    sigma_h_eff = k0_arr * sigma_v_eff

    # Assemble 3x3 diagonal tensors with vertical stress on v_axis (or axis 2 for 1D).
    diag_axis = v_axis if pos.ndim == 2 else 2
    eff_diag = (
        jnp.repeat(sigma_h_eff[:, None], 3, axis=1).at[:, diag_axis].set(sigma_v_eff)
    )
    eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
    eff_stress = eff_diag[:, :, None] * eye3
    tot_stress = eff_stress - pw[:, None, None] * eye3

    prestressed = None
    prestress_ok = jnp.asarray(True)
    if constitutive_plan is not None and parameters is not None:
        kwargs = {} if init_kwargs is None else dict(init_kwargs)
        prestressed = constitutive_plan.initialize_state_from_stress(
            eff_stress, parameters, **kwargs
        )
        prestress_ok = jnp.all(prestressed.admissible)

    admissible = (
        density_ok
        & rho_w_ok
        & jnp.isfinite(grav)
        & (grav >= 0.0)
        & jnp.all(jnp.isfinite(k0_arr) & (k0_arr > 0.0))
        & jnp.all(jnp.isfinite(eff_stress))
        & prestress_ok
    )
    return GeostaticK0State(
        effective_stress=eff_stress,
        total_stress=tot_stress,
        pore_pressure=pw,
        vertical_stress_effective=sigma_v_eff,
        horizontal_stress_effective=sigma_h_eff,
        prestressed_state=prestressed,
        admissible=admissible,
    )


# ---------------------------------------------------------------------------
# 4. CundallDynamicRelaxationPlan
# ---------------------------------------------------------------------------


@final
class CundallRelaxationResult(StrictModule):
    """Cundall local non-viscous damped nodal update and convergence evidence."""

    velocity: Array
    damped_force: Array
    damping_force: Array
    kinetic_energy: Array
    damping_dissipation: Array
    unbalanced_force_ratio: Array
    converged: Array
    successful: Array


@final
class CundallDynamicRelaxationPlan(StrictModule, NonTrainableState):
    """Cundall (1987) local non-viscous damping for quasi-static equilibrium.

    Applies ``f_damp = -alpha_d * |f_unbal| * sign(v)`` componentwise to
    rapidly damp kinetic energy toward static gravity equilibrium while leaving
    zero-velocity equilibrium states completely unperturbed.
    """

    damping_factor: float = eqx.field(static=True)
    force_tolerance: float = eqx.field(static=True)
    kinetic_tolerance: float = eqx.field(static=True)
    velocity_scale: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        damping_factor: float = 0.75,
        /,
        *,
        force_tolerance: float = 1.0e-3,
        kinetic_tolerance: float = inf,
        velocity_scale: float = 0.0,
    ) -> None:
        alpha = _scalar_float(damping_factor, "damping_factor")
        f_tol = _scalar_float(force_tolerance, "force_tolerance")
        v_scale = _scalar_float(velocity_scale, "velocity_scale")
        if isinstance(kinetic_tolerance, Tracer):
            raise TypeError(
                "kinetic_tolerance must be a static host float, not a JAX tracer."
            )
        k_tol = float(kinetic_tolerance)
        if (
            alpha < 0.0
            or alpha >= 1.0
            or f_tol <= 0.0
            or v_scale < 0.0
            or isnan(k_tol)
            or k_tol <= 0.0
        ):
            raise ValueError("Cundall dynamic relaxation parameters are inadmissible.")
        self.damping_factor = alpha
        self.force_tolerance = f_tol
        self.kinetic_tolerance = k_tol
        self.velocity_scale = v_scale
        self.plan_id = canonical_fingerprint(
            {
                "kind": "cundall-dynamic-relaxation",
                "damping_factor": alpha,
                "force_tolerance": f_tol,
                "kinetic_tolerance": "inf" if not isfinite(k_tol) else k_tol,
                "velocity_scale": v_scale,
            }
        )

    def apply(
        self,
        internal_force: ArrayLike,
        external_force: ArrayLike,
        nodal_velocity: ArrayLike,
        nodal_mass: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> CundallRelaxationResult:
        vel = jnp.asarray(nodal_velocity)
        if not jnp.issubdtype(vel.dtype, jnp.inexact):
            vel = vel.astype(jnp.float64)
        dtype = vel.dtype
        f_int = jnp.asarray(internal_force, dtype=dtype)
        f_ext = jnp.asarray(external_force, dtype=dtype)
        mass = jnp.asarray(nodal_mass, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        if (
            f_int.shape != vel.shape
            or f_ext.shape != vel.shape
            or mass.shape != vel.shape[:-1]
        ):
            raise ValueError(
                "Cundall relaxation force, velocity, and mass shapes differ."
            )

        occupied = mass > 0.0
        if active_mask is not None:
            occupied = occupied & jnp.asarray(active_mask, dtype=jnp.bool_)
        mask = occupied[..., None]

        f_unbal = jnp.where(mask, f_int + f_ext, jnp.zeros_like(vel))
        if self.velocity_scale > 0.0:
            sign_v = jnp.tanh(vel / jnp.asarray(self.velocity_scale, dtype=dtype))
        else:
            sign_v = jnp.sign(vel)
        alpha = jnp.asarray(self.damping_factor, dtype=dtype)
        f_damp = -alpha * jnp.abs(f_unbal) * sign_v
        f_total = jnp.where(mask, f_unbal + f_damp, jnp.zeros_like(vel))

        safe_mass = jnp.where(occupied, mass, jnp.ones_like(mass))
        next_vel = jnp.where(mask, vel + dt * f_total / safe_mass[..., None], 0.0)
        kinetic_energy = 0.5 * jnp.sum(
            jnp.where(occupied, mass * jnp.sum(next_vel * next_vel, axis=-1), 0.0)
        )
        dissipation = jnp.maximum(-dt * jnp.sum(jnp.where(mask, f_damp * vel, 0.0)), 0.0)

        f_unbal_norm = _safe_sqrt(jnp.sum(f_unbal * f_unbal))
        f_int_norm = _safe_sqrt(jnp.sum(jnp.where(mask, f_int, 0.0) ** 2))
        f_ext_norm = _safe_sqrt(jnp.sum(jnp.where(mask, f_ext, 0.0) ** 2))
        ref_norm = jnp.maximum(0.5 * (f_int_norm + f_ext_norm), 1.0e-30)
        unbal_ratio = f_unbal_norm / ref_norm

        converged = (unbal_ratio <= jnp.asarray(self.force_tolerance, dtype=dtype)) & (
            kinetic_energy <= jnp.asarray(self.kinetic_tolerance, dtype=dtype)
        )
        successful = (
            jnp.isfinite(dt)
            & (dt >= 0.0)
            & jnp.all(jnp.isfinite(next_vel))
            & jnp.isfinite(unbal_ratio)
            & jnp.isfinite(kinetic_energy)
        )
        return CundallRelaxationResult(
            velocity=next_vel,
            damped_force=f_total,
            damping_force=f_damp,
            kinetic_energy=kinetic_energy,
            damping_dissipation=dissipation,
            unbalanced_force_ratio=unbal_ratio,
            converged=converged & successful,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 5. StagedExcavationConstructionPlan
# ---------------------------------------------------------------------------


@final
class StagedConstructionResult(StrictModule):
    """Updated particle lifecycle and audited mass accounting for one stage."""

    particles: MPMParticleState
    lifecycle: MPMLifecycleState
    stage_index: Array
    active_mass_before: Array
    active_mass_after: Array
    added_mass: Array
    removed_mass: Array
    mass_balance_defect: Array
    activated_count: Array
    excavated_count: Array
    active_count: Array
    successful: Array


@final
class StagedExcavationConstructionPlan(StrictModule, NonTrainableState):
    """Multi-stage excavation/construction cohort activation via lifecycle masks."""

    lifecycle_plan: MPMParticleLifecyclePlan
    cohort_ids: Array
    stage_active_masks: Array
    stage_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        lifecycle_plan: MPMParticleLifecyclePlan,
        cohort_ids: ArrayLike,
        stage_active_cohorts: Sequence[Sequence[int]],
        /,
    ) -> None:
        cohorts = np.asarray(cohort_ids, dtype=np.int32)
        if cohorts.shape != (lifecycle_plan.capacity,):
            raise ValueError("cohort_ids must match lifecycle_plan capacity.")
        if not stage_active_cohorts:
            raise ValueError("Provide at least one excavation/construction stage.")
        masks = np.zeros(
            (len(stage_active_cohorts), lifecycle_plan.capacity), dtype=np.bool_
        )
        canonical_stages: list[tuple[int, ...]] = []
        for idx, active_list in enumerate(stage_active_cohorts):
            ids = tuple(sorted(set(int(c) for c in active_list)))
            canonical_stages.append(ids)
            if ids:
                masks[idx] = np.isin(cohorts, np.asarray(ids, dtype=np.int32))
        self.lifecycle_plan = lifecycle_plan
        self.cohort_ids = jnp.asarray(cohorts, dtype=jnp.int32)
        self.stage_active_masks = jnp.asarray(masks, dtype=jnp.bool_)
        self.stage_count = len(canonical_stages)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "staged-excavation-construction",
                "lifecycle": lifecycle_plan.plan_id,
                "cohorts": array_tree_fingerprint(cohorts),
                "stages": tuple(canonical_stages),
            }
        )

    def apply_stage(
        self,
        particles: MPMParticleState,
        lifecycle: MPMLifecycleState,
        stage_index: ArrayLike,
        /,
    ) -> StagedConstructionResult:
        idx = jnp.asarray(stage_index, dtype=jnp.int32)
        in_range = (idx >= 0) & (idx < self.stage_count)
        safe_idx = jnp.clip(idx, 0, self.stage_count - 1)
        target_active = self.stage_active_masks[safe_idx]

        before_active = lifecycle.active
        newly_activated = target_active & ~before_active
        newly_excavated = before_active & ~target_active

        mass_before = jnp.sum(jnp.where(before_active, lifecycle.masses, 0.0))
        added_mass = jnp.sum(jnp.where(newly_activated, lifecycle.masses, 0.0))
        removed_mass = jnp.sum(jnp.where(newly_excavated, lifecycle.masses, 0.0))

        next_active = jnp.where(in_range, target_active, before_active)
        next_lifecycle = MPMLifecycleState(
            lifecycle.particle_ids,
            lifecycle.masses,
            next_active,
            lifecycle.parent_ids,
            lifecycle.generation + in_range.astype(jnp.int32),
        )
        mass_after = jnp.sum(jnp.where(next_active, lifecycle.masses, 0.0))
        expected_after = jnp.where(
            in_range, mass_before + added_mass - removed_mass, mass_before
        )
        defect = jnp.abs(mass_after - expected_after)
        masses_valid = jnp.all(
            jnp.where(
                next_active,
                jnp.isfinite(lifecycle.masses) & (lifecycle.masses > 0.0),
                True,
            )
        )
        successful = (
            in_range
            & masses_valid
            & (defect <= 1.0e-12 * jnp.maximum(mass_before + added_mass, 1.0))
        )
        return StagedConstructionResult(
            particles=particles,
            lifecycle=next_lifecycle,
            stage_index=idx,
            active_mass_before=mass_before,
            active_mass_after=mass_after,
            added_mass=jnp.where(in_range, added_mass, 0.0),
            removed_mass=jnp.where(in_range, removed_mass, 0.0),
            mass_balance_defect=defect,
            activated_count=jnp.sum(newly_activated & in_range, dtype=jnp.int32),
            excavated_count=jnp.sum(newly_excavated & in_range, dtype=jnp.int32),
            active_count=jnp.sum(next_active, dtype=jnp.int32),
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 6. MovingWindowGridOffsetPlan (ALE sliding grid-origin tracker)
# ---------------------------------------------------------------------------


@final
class MovingWindowGridState(StrictModule):
    """ALE sliding grid-window origin and cumulative integer cell shifts."""

    grid_origin_offset: Array
    integer_cell_shift: Array
    shift_count: Array


@final
class MovingWindowUpdateResult(StrictModule):
    """Updated sliding grid-window state and incremental cell shift."""

    state: MovingWindowGridState
    delta_cells: Array
    delta_offset: Array
    shifted: Array
    window_positions: Array
    successful: Array


@final
class MovingWindowGridOffsetPlan(StrictModule, NonTrainableState):
    """ALE integer-cell sliding grid-origin tracker for long-runout flows.

    Shifts ``grid_origin_offset`` strictly by integer multiples of
    ``cell_spacing`` along enabled axes whenever the active particle centroid
    drifts beyond ``recenter_margin_cells`` from the window center. Integer-cell
    shifting preserves exact particle-to-node fractional coordinates with zero
    remeshing interpolation error.
    """

    cell_spacing: Array
    window_size_cells: tuple[int, ...] = eqx.field(static=True)
    axis_mask: tuple[bool, ...] = eqx.field(static=True)
    recenter_margin_cells: float = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        cell_spacing: ArrayLike,
        window_size_cells: Sequence[int],
        /,
        *,
        axis_mask: Sequence[bool] | None = None,
        recenter_margin_cells: float = 1.0,
    ) -> None:
        dx = np.asarray(cell_spacing, dtype=np.float64)
        sizes = tuple(int(s) for s in window_size_cells)
        dim = len(sizes)
        if (
            dim not in (1, 2, 3)
            or dx.shape != (dim,)
            or np.any(~np.isfinite(dx))
            or np.any(dx <= 0.0)
            or any(s <= 0 for s in sizes)
        ):
            raise ValueError("MovingWindowGridOffsetPlan geometry is invalid.")
        mask = (True,) * dim if axis_mask is None else tuple(bool(m) for m in axis_mask)
        if len(mask) != dim:
            raise ValueError("axis_mask length must match spatial dimension.")
        margin = _scalar_float(recenter_margin_cells, "recenter_margin_cells")
        if margin < 0.0:
            raise ValueError("recenter_margin_cells must be nonnegative.")
        self.cell_spacing = jnp.asarray(dx)
        self.window_size_cells = sizes
        self.axis_mask = mask
        self.recenter_margin_cells = margin
        self.dimension = dim
        self.plan_id = canonical_fingerprint(
            {
                "kind": "moving-window-grid-offset",
                "cell_spacing": array_tree_fingerprint(dx),
                "window_size_cells": sizes,
                "axis_mask": mask,
                "recenter_margin_cells": margin,
            }
        )

    def initialize(
        self, initial_origin: ArrayLike | None = None, /, *, dtype: Any = jnp.float64
    ) -> MovingWindowGridState:
        origin = (
            jnp.zeros((self.dimension,), dtype=dtype)
            if initial_origin is None
            else jnp.asarray(initial_origin, dtype=dtype)
        )
        if origin.shape != (self.dimension,):
            raise ValueError("initial_origin must have shape (dimension,).")
        return MovingWindowGridState(
            grid_origin_offset=origin,
            integer_cell_shift=jnp.zeros((self.dimension,), dtype=jnp.int32),
            shift_count=jnp.zeros((), dtype=jnp.int32),
        )

    def world_to_window(
        self, world_positions: ArrayLike, state: MovingWindowGridState, /
    ) -> Array:
        pos = jnp.asarray(world_positions)
        offset = jnp.broadcast_to(state.grid_origin_offset.astype(pos.dtype), pos.shape)
        return pos - offset

    def window_to_world(
        self, window_positions: ArrayLike, state: MovingWindowGridState, /
    ) -> Array:
        pos = jnp.asarray(window_positions)
        offset = jnp.broadcast_to(state.grid_origin_offset.astype(pos.dtype), pos.shape)
        return pos + offset

    def update(
        self,
        world_positions: ArrayLike,
        state: MovingWindowGridState,
        /,
        *,
        active_mask: ArrayLike | None = None,
        weights: ArrayLike | None = None,
    ) -> MovingWindowUpdateResult:
        pos = jnp.asarray(world_positions)
        if pos.ndim != 2 or pos.shape[1] != self.dimension:
            raise ValueError("world_positions must have shape (particles, dimension).")
        dtype = pos.dtype
        n_pts = pos.shape[0]
        w = (
            jnp.ones((n_pts,), dtype=dtype)
            if weights is None
            else jnp.asarray(weights, dtype=dtype)
        )
        if active_mask is not None:
            w = jnp.where(jnp.asarray(active_mask, dtype=jnp.bool_), w, 0.0)
        w_sum = jnp.sum(w)
        has_active = w_sum > 0.0
        centroid = jnp.where(
            has_active,
            jnp.sum(pos * w[:, None], axis=0) / jnp.where(has_active, w_sum, 1.0),
            state.grid_origin_offset.astype(dtype),
        )
        dx = self.cell_spacing.astype(dtype)
        half_window = 0.5 * jnp.asarray(self.window_size_cells, dtype=dtype) * dx
        window_center = state.grid_origin_offset.astype(dtype) + half_window
        drift_cells = (centroid - window_center) / dx

        enabled = jnp.asarray(self.axis_mask, dtype=jnp.bool_)
        margin = jnp.asarray(self.recenter_margin_cells, dtype=dtype)
        should_shift = enabled & (jnp.abs(drift_cells) >= margin)
        # Round half away from zero to the nearest integer cell so sub-cell
        # margins (0.5 <= margin < |drift| < 1.0) shift without oscillation.
        raw_shift = (
            jnp.sign(drift_cells) * jnp.floor(jnp.abs(drift_cells) + 0.5)
        ).astype(jnp.int32)
        delta_cells = jnp.where(
            should_shift & has_active, raw_shift, jnp.zeros_like(raw_shift)
        )
        delta_offset = delta_cells.astype(dtype) * dx
        shifted = jnp.any(delta_cells != 0)
        next_state = MovingWindowGridState(
            grid_origin_offset=state.grid_origin_offset.astype(dtype) + delta_offset,
            integer_cell_shift=state.integer_cell_shift + delta_cells,
            shift_count=state.shift_count + shifted.astype(jnp.int32),
        )
        window_pos = pos - next_state.grid_origin_offset[None, :]
        successful = jnp.all(jnp.isfinite(pos)) & jnp.all(
            jnp.isfinite(next_state.grid_origin_offset)
        )
        return MovingWindowUpdateResult(
            state=next_state,
            delta_cells=delta_cells,
            delta_offset=delta_offset,
            shifted=shifted,
            window_positions=window_pos,
            successful=successful,
        )

    def shift_nodal_field(
        self,
        nodal_field: ArrayLike,
        delta_cells: ArrayLike,
        /,
        *,
        fill_value: ArrayLike = 0.0,
    ) -> Array:
        """Shift a structured nodal grid array by ``delta_cells`` with zero-fill inflow."""
        field = jnp.asarray(nodal_field)
        shifts = jnp.asarray(delta_cells, dtype=jnp.int32)
        if field.ndim < self.dimension or shifts.shape != (self.dimension,):
            raise ValueError("nodal_field leading axes must match window dimension.")
        fill = jnp.asarray(fill_value, dtype=field.dtype)
        out = field
        for axis in range(self.dimension):
            n_axis = out.shape[axis]
            idx = jnp.arange(n_axis, dtype=jnp.int32) + shifts[axis]
            in_bounds = (idx >= 0) & (idx < n_axis)
            safe_idx = jnp.clip(idx, 0, n_axis - 1)
            gathered = jnp.take(out, safe_idx, axis=axis)
            mask_shape = [1] * out.ndim
            mask_shape[axis] = n_axis
            out = jnp.where(in_bounds.reshape(mask_shape), gathered, fill)
        return out


__all__ = [
    "AdhesiveMPMContactPlan",
    "AdhesiveMPMContactResult",
    "BasalFrictionField",
    "CundallDynamicRelaxationPlan",
    "CundallRelaxationResult",
    "GeostaticK0State",
    "KelvinVoigtBoundaryPlan",
    "KelvinVoigtBoundaryResult",
    "MaterialInducedBoundaryFrictionPlan",
    "MovingWindowGridOffsetPlan",
    "MovingWindowGridState",
    "MovingWindowUpdateResult",
    "StagedConstructionResult",
    "StagedExcavationConstructionPlan",
    "geostatic_k0_state",
]
