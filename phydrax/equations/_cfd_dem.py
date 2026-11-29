#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unresolved drag with bulk and point-particle resistance kept distinct.

Re = rho*d*w/mu is interstitial; Di Felice, Wen--Yu and Beetstra fits use
Rs = epsilon*Re (superficial flux). Schiller & Naumann, VDI 77:318 (1933);
Di Felice, IJMF 20:153--159 (1994), doi:10.1016/0301-9322(94)90011-6;
Ergun, Chem. Eng. Prog. 48:89--94 (1952); Wen & Yu, CEP Symp. Ser.
62:100--111 (1966); Gidaspow, Multiphase Flow and Fluidization (1994);
Huilin & Gidaspow, CES 58:3777--3792 (2003),
doi:10.1016/S0009-2509(03)00238-0; Beetstra et al., AIChE J. 53:489--501
(2007), doi:10.1002/aic.11065, Eqs. 1, 2 and 17.

Derivation: beta = 18*mu*(1-epsilon)*B/d**2. Di Felice's same-flux
definition gives B = Cd(Rs)*Rs/24 * epsilon**(1-chi); Dallavalle uses
Cd(Rs)*Rs = (0.63*sqrt(Rs)+4.8)**2. Wen--Yu gives
B = Cd(Rs)*Rs/24 * epsilon**-2.65. Ergun gives
B = (150*(1-epsilon)/epsilon + 1.75*Re)/18. Beetstra gives
B = epsilon*(f0+fRe). The Huilin--Gidaspow Ergun weight is
s = 0.5 + atan(150*1.75*((1-epsilon)-0.2))/pi, not a tunable sigmoid.
The original closed-access Di Felice and Huilin tables were inaccessible;
their coefficient transcription is supported by the secondary sources
explicitly recorded in the CFD--DEM guide, not claimed primary-verified.

No beta clipping or domain repair is performed. Admission is evidence, not
permission to extrapolate. Fractional-power coefficient limits at zero slip
are value-defined but do not certify derivatives there.
"""

from __future__ import annotations

import abc
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization.particle import (
    DEMRuntimeState,
    PreparedCompliantDEMDynamics,
    PreparedRigidSphereSet,
)
from ..discretization.splatting import (
    MeshSplatRoutes,
    PreparedMeshParticleGridSplat,
)
from ..typing import checked, parse, PRNGKey


def _schiller_naumann_resistance(reynolds: Array, /) -> Array:
    """Cd Re / 24, with the analytic value limit and no 24 / Re at rest."""
    positive = reynolds > 0.0
    argument = jnp.where(positive, reynolds, 1.0)
    return jnp.where(positive, 1.0 + 0.15 * argument**0.687, 1.0)


def _wen_yu_resistance(porosity: Array, reynolds: Array, /) -> Array:
    superficial_reynolds = porosity * reynolds
    isolated = jnp.where(
        superficial_reynolds < 1000.0,
        _schiller_naumann_resistance(superficial_reynolds),
        0.44 * superficial_reynolds / 24.0,
    )
    return isolated * porosity**-2.65


def _di_felice_resistance(porosity: Array, reynolds: Array, /) -> Array:
    superficial_reynolds = porosity * reynolds
    positive = superficial_reynolds > 0.0
    argument = jnp.where(positive, superficial_reynolds, 1.0)
    exponent = jnp.where(
        positive,
        3.7 - 0.65 * jnp.exp(-0.5 * (1.5 - jnp.log10(argument)) ** 2),
        3.7,
    )
    cd_reynolds = jnp.where(positive, (0.63 * jnp.sqrt(argument) + 4.8) ** 2, 4.8**2)
    return cd_reynolds / 24.0 * porosity ** (1.0 - exponent)


def _beetstra_resistance(porosity: Array, reynolds: Array, /) -> Array:
    """Beetstra et al. (2007), Eq. 17, with their superficial Reynolds number."""
    solid_fraction = 1.0 - porosity
    superficial_reynolds = porosity * reynolds
    positive = superficial_reynolds > 0.0
    argument = jnp.where(positive, superficial_reynolds, 1.0)
    power = (5.0 - 4.0 * porosity) / 2.0
    creeping = 10.0 * solid_fraction / porosity**2 + porosity**2 * (
        1.0 + 1.5 * jnp.sqrt(solid_fraction)
    )
    # Multiplication by Re**power removes both negative powers in Eq. 17.
    inertial = (
        0.413
        / (24.0 * porosity**2)
        * (
            (1.0 / porosity + 3.0 * solid_fraction * porosity) * argument ** (1.0 + power)
            + 8.4 * argument ** (power + 0.657)
        )
        / (argument**power + 10.0 ** (3.0 * solid_fraction))
    )
    return porosity * (creeping + jnp.where(positive, inertial, 0.0))


class FluidParticleSample(StrictModule):
    velocity: Array
    density: Array
    dynamic_viscosity: Array
    pressure_gradient: Array
    porosity: Array


type InterphaseDragCorrelation = Literal[
    "stokes",
    "schiller_naumann",
    "di_felice",
    "ergun",
    "wen_yu",
    "gidaspow",
    "huilin_gidaspow",
    "beetstra",
]


@final
class InterphaseDragEvaluation(StrictModule):
    beta: Array
    particle_drag_coefficient: Array
    reynolds_number: Array
    branch_code: Array
    branch_margin: Array
    derivative_valid: Array
    admissible: Array
    successful: Array
    law_id: str = eqx.field(static=True)


class AbstractInterphaseDragLaw(StrictModule, NonTrainableState):
    correlation: eqx.AbstractVar[InterphaseDragCorrelation]
    law_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def evaluate(
        self,
        porosity: ArrayLike,
        relative_speed: ArrayLike,
        particle_diameter: ArrayLike,
        dynamic_viscosity: ArrayLike,
        fluid_density: ArrayLike,
        particle_volume: ArrayLike,
        /,
    ) -> InterphaseDragEvaluation:
        raise NotImplementedError


@final
class InterphaseDragLawPlan(AbstractInterphaseDragLaw):
    correlation: InterphaseDragCorrelation = eqx.field(static=True)
    maximum_reynolds: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        correlation: InterphaseDragCorrelation,
        /,
        *,
        maximum_reynolds: float | None = None,
    ) -> None:
        selected = parse(correlation, InterphaseDragCorrelation, "correlation")
        match selected:
            case "stokes":
                published_maximum = 1.0
            case "schiller_naumann" | "beetstra":
                published_maximum = 1000.0
            case "di_felice" | "ergun" | "wen_yu" | "gidaspow" | "huilin_gidaspow":
                published_maximum = np.inf
            case _:
                assert_never(selected)
        maximum = (
            published_maximum if maximum_reynolds is None else float(maximum_reynolds)
        )
        if maximum_reynolds is not None and (
            not np.isfinite(maximum) or not 0.0 < maximum <= published_maximum
        ):
            raise ValueError("maximum_reynolds must be positive and tighten the domain.")
        self.correlation = selected
        self.maximum_reynolds = maximum
        self.law_id = canonical_fingerprint(
            {
                "kind": "interphase-drag-law",
                "correlation": selected,
                "maximum_reynolds": maximum if np.isfinite(maximum) else None,
                "reynolds_convention": "published-fit",
            }
        )

    def evaluate(
        self,
        porosity: ArrayLike,
        relative_speed: ArrayLike,
        particle_diameter: ArrayLike,
        dynamic_viscosity: ArrayLike,
        fluid_density: ArrayLike,
        particle_volume: ArrayLike,
        /,
    ) -> InterphaseDragEvaluation:
        epsilon, speed, diameter, viscosity, density, volume = jnp.broadcast_arrays(
            *(
                jnp.asarray(value)
                for value in (
                    porosity,
                    relative_speed,
                    particle_diameter,
                    dynamic_viscosity,
                    fluid_density,
                    particle_volume,
                )
            )
        )
        reynolds = density * diameter * speed / viscosity
        factor, code, margin, smooth, supported, fit_reynolds = _drag_resistance(
            self.correlation, epsilon, reynolds
        )
        beta = 18.0 * viscosity * (1.0 - epsilon) / diameter**2 * factor
        match self.correlation:
            case "stokes" | "schiller_naumann" | "di_felice":
                coefficient = 3.0 * jnp.pi * viscosity * diameter * factor
            case "ergun" | "wen_yu" | "gidaspow" | "huilin_gidaspow" | "beetstra":
                coefficient = volume * 18.0 * viscosity / diameter**2 * factor
            case _:
                assert_never(self.correlation)
        physical = (
            jnp.isfinite(epsilon)
            & (epsilon > 0.0)
            & (epsilon <= 1.0)
            & jnp.isfinite(speed)
            & (speed >= 0.0)
            & jnp.isfinite(diameter)
            & (diameter > 0.0)
            & jnp.isfinite(viscosity)
            & (viscosity > 0.0)
            & jnp.isfinite(density)
            & (density > 0.0)
            & jnp.isfinite(volume)
            & (volume > 0.0)
        )
        admissible = (
            physical
            & supported
            & jnp.isfinite(reynolds)
            & (fit_reynolds <= self.maximum_reynolds)
            & jnp.isfinite(beta)
            & jnp.isfinite(coefficient)
        )
        return InterphaseDragEvaluation(
            beta,
            coefficient,
            reynolds,
            code,
            margin,
            admissible & smooth,
            admissible,
            jnp.all(admissible),
            self.law_id,
        )


def _drag_resistance(
    correlation: InterphaseDragCorrelation, epsilon: Array, reynolds: Array, /
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Dimensionless beta resistance, source branches and admission evidence."""
    code = jnp.zeros_like(reynolds, dtype=jnp.int32)
    margin = jnp.full_like(reynolds, jnp.inf)
    supported = jnp.ones_like(reynolds, dtype=jnp.bool_)
    smooth = reynolds > 0.0
    fit_reynolds = reynolds
    match correlation:
        case "stokes":
            factor = jnp.ones_like(reynolds)
            smooth = supported
        case "schiller_naumann":
            factor = _schiller_naumann_resistance(reynolds)
            margin = 1000.0 - reynolds
        case "di_felice":
            factor = _di_felice_resistance(epsilon, reynolds)
            fit_reynolds = epsilon * reynolds
        case "ergun":
            factor = (150.0 * (1.0 - epsilon) / epsilon + 1.75 * reynolds) / 18.0
            smooth = supported
        case "wen_yu":
            fit_reynolds = epsilon * reynolds
            factor = _wen_yu_resistance(epsilon, reynolds)
            code = jnp.asarray(fit_reynolds >= 1000.0, dtype=jnp.int32)
            margin = fit_reynolds - 1000.0
            smooth = smooth & (fit_reynolds != 1000.0)
            supported = epsilon > 0.8
        case "gidaspow":
            ergun = (150.0 * (1.0 - epsilon) / epsilon + 1.75 * reynolds) / 18.0
            wen_yu = _wen_yu_resistance(epsilon, reynolds)
            margin = epsilon - 0.8
            dense = epsilon <= 0.8
            fit_reynolds = jnp.where(dense, reynolds, epsilon * reynolds)
            factor = jnp.where(dense, ergun, wen_yu)
            code = jnp.asarray(~dense, dtype=jnp.int32)
            smooth = (margin != 0.0) & (dense | (smooth & (fit_reynolds != 1000.0)))
        case "huilin_gidaspow":
            ergun = (150.0 * (1.0 - epsilon) / epsilon + 1.75 * reynolds) / 18.0
            wen_yu = _wen_yu_resistance(epsilon, reynolds)
            # Both branches have nonzero weight; admission must cover both fits.
            fit_reynolds = jnp.maximum(reynolds, epsilon * reynolds)
            margin = epsilon - 0.8
            ergun_weight = 0.5 + jnp.arctan(150.0 * 1.75 * (0.8 - epsilon)) / jnp.pi
            factor = ergun_weight * ergun + (1.0 - ergun_weight) * wen_yu
            code = jnp.full_like(code, 2)
            smooth = smooth & (epsilon * reynolds != 1000.0)
        case "beetstra":
            fit_reynolds = epsilon * reynolds
            factor = _beetstra_resistance(epsilon, reynolds)
            margin = 1000.0 - fit_reynolds
            supported = (epsilon >= 0.35) & (epsilon <= 0.9)
        case _:
            assert_never(correlation)
    return factor, code, margin, smooth, supported, fit_reynolds


class UnresolvedCFDEMCouplingPlan(StrictModule, NonTrainableState):
    dynamics: PreparedCompliantDEMDynamics
    transfer: PreparedMeshParticleGridSplat
    drag_law: AbstractInterphaseDragLaw
    include_pressure_gradient: bool = eqx.field(static=True)
    minimum_porosity: float = eqx.field(static=True)
    maximum_porosity: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        dynamics: PreparedCompliantDEMDynamics,
        transfer: PreparedMeshParticleGridSplat,
        drag_law: AbstractInterphaseDragLaw,
        /,
        *,
        include_pressure_gradient: bool = True,
        minimum_porosity: float = 1.0e-3,
        maximum_porosity: float = 1.0,
    ) -> None:
        if not isinstance(dynamics.shapes, PreparedRigidSphereSet):
            raise ValueError(
                "Unresolved CFD–DEM coupling requires sphere contact shapes."
            )
        particle_ids = dynamics.bodies.particles.particle_ids
        if transfer.particle_capacity != dynamics.bodies.capacity or not bool(
            jnp.all(transfer.stable_source_ids == particle_ids)
        ):
            raise ValueError(
                "CFD-DEM transfer and dynamics use different particle identities."
            )
        minimum = float(minimum_porosity)
        maximum = float(maximum_porosity)
        if not 0.0 < minimum < maximum <= 1.0:
            raise ValueError("Porosity bounds must satisfy 0 < min < max <= 1.")
        self.dynamics = dynamics
        self.transfer = transfer
        self.drag_law = drag_law
        self.include_pressure_gradient = bool(include_pressure_gradient)
        self.minimum_porosity = minimum
        self.maximum_porosity = maximum
        self.plan_id = canonical_fingerprint(
            {
                "kind": "unresolved-cfd-dem-coupling-plan",
                "dynamics": dynamics.prepared_id,
                "transfer": transfer.prepared_id,
                "drag_law": drag_law.law_id,
                "include_pressure_gradient": self.include_pressure_gradient,
                "porosity": [minimum, maximum],
            }
        )


class CFDEMCouplingEvaluation(StrictModule):
    relation: MeshSplatRoutes
    particle_force: Array
    particle_torque: Array
    fluid_momentum_source_rate: Array
    particle_impulse: Array
    fluid_impulse: Array
    porosity: Array
    solid_velocity: Array
    momentum_residual: Array
    drag: InterphaseDragEvaluation
    successful: Array
    plan_id: str = eqx.field(static=True)


def evaluate_unresolved_cfd_dem(
    plan: UnresolvedCFDEMCouplingPlan,
    dem_state: DEMRuntimeState,
    fluid_velocity: ArrayLike,
    fluid_density: ArrayLike,
    dynamic_viscosity: ArrayLike,
    pressure_gradient: ArrayLike,
    particle_volume: ArrayLike,
    step_size: ArrayLike,
    /,
) -> CFDEMCouplingEvaluation:
    if not isinstance(plan, UnresolvedCFDEMCouplingPlan):
        raise TypeError("plan must be an UnresolvedCFDEMCouplingPlan.")
    transfer = plan.transfer
    active = dem_state.body_properties.active
    relation = transfer.routes(dem_state.kinematics.position, active)
    velocity = jnp.asarray(fluid_velocity)
    density = jnp.asarray(fluid_density)
    viscosity = jnp.asarray(dynamic_viscosity)
    pressure = jnp.asarray(pressure_gradient)
    volume = jnp.asarray(particle_volume, dtype=velocity.dtype)
    cell_count = transfer.target.entity_count
    dimension = plan.dynamics.bodies.ambient_dimension
    if velocity.shape != (cell_count, dimension) or pressure.shape != velocity.shape:
        raise ValueError("Fluid velocity/pressure-gradient shape is invalid.")
    if density.shape != (cell_count,) or viscosity.shape != density.shape:
        raise ValueError("Fluid density/viscosity shape is invalid.")
    if volume.shape != (plan.dynamics.bodies.capacity,):
        raise ValueError("particle_volume shape is invalid.")
    solid_volume_result = transfer.deposit(dem_state.kinematics.position, active, volume)
    solid_volume = solid_volume_result.content
    porosity = 1.0 - solid_volume / transfer.target.measure.weights.astype(
        solid_volume.dtype
    )
    momentum_result = transfer.deposit(
        dem_state.kinematics.position,
        active,
        volume[:, None] * dem_state.kinematics.velocity,
    )
    momentum = momentum_result.content
    solid_velocity = momentum / jnp.where(solid_volume > 0.0, solid_volume, 1.0)[:, None]
    porosity_result = transfer.gather(dem_state.kinematics.position, active, porosity)
    velocity_result = transfer.gather(dem_state.kinematics.position, active, velocity)
    density_result = transfer.gather(dem_state.kinematics.position, active, density)
    viscosity_result = transfer.gather(dem_state.kinematics.position, active, viscosity)
    pressure_result = transfer.gather(dem_state.kinematics.position, active, pressure)
    sample = FluidParticleSample(
        velocity_result.values,
        density_result.values,
        viscosity_result.values,
        pressure_result.values,
        porosity_result.values,
    )
    shapes = plan.dynamics.shapes
    if not isinstance(shapes, PreparedRigidSphereSet):
        raise ValueError("Unresolved CFD–DEM coupling requires sphere contact shapes.")
    slip = sample.velocity - dem_state.kinematics.velocity
    drag = plan.drag_law.evaluate(
        # Inactive capacity slots have no physical phase; benign inputs only
        # avoid evaluating undefined denominators in the masked lanes.
        jnp.where(active, sample.porosity, 0.9),
        jnp.where(active, jnp.linalg.norm(slip, axis=-1), 0.0),
        jnp.where(
            active, 2.0 * shapes.radii * dem_state.body_properties.shape_scale, 1.0
        ),
        jnp.where(active, sample.dynamic_viscosity, 1.0),
        jnp.where(active, sample.density, 1.0),
        jnp.where(active, volume, 1.0),
    )
    drag_force = drag.particle_drag_coefficient[:, None] * slip
    pressure_force = (
        -volume[:, None] * sample.pressure_gradient
        if plan.include_pressure_gradient
        else jnp.zeros_like(drag_force)
    )
    particle_force = jnp.where(active[:, None], drag_force + pressure_force, 0.0)
    angular_dimension = 1 if dimension == 2 else 3
    particle_torque = jnp.zeros(
        (plan.dynamics.bodies.capacity, angular_dimension), dtype=velocity.dtype
    )
    fluid_source_result = transfer.deposit(
        dem_state.kinematics.position, active, -particle_force
    )
    fluid_source = fluid_source_result.content
    dt = jnp.asarray(step_size, dtype=velocity.dtype)
    particle_impulse = dt * particle_force
    fluid_impulse = dt * fluid_source
    momentum_residual = jnp.sum(particle_impulse, axis=0) + jnp.sum(fluid_impulse, axis=0)
    porosity_valid = jnp.all(
        jnp.isfinite(porosity)
        & (porosity >= plan.minimum_porosity)
        & (porosity <= plan.maximum_porosity)
    )
    successful = (
        jnp.all(relation.evidence.complete)
        & solid_volume_result.successful
        & momentum_result.successful
        & porosity_result.successful
        & velocity_result.successful
        & density_result.successful
        & viscosity_result.successful
        & pressure_result.successful
        & fluid_source_result.successful
        & jnp.all(jnp.where(active, drag.admissible, True))
        & jnp.all(jnp.isfinite(particle_force))
        & porosity_valid
        & jnp.all(jnp.isfinite(solid_velocity))
        & (jnp.linalg.norm(momentum_residual) <= 1.0e-10)
    )
    return CFDEMCouplingEvaluation(
        relation,
        particle_force,
        particle_torque,
        fluid_source,
        particle_impulse,
        fluid_impulse,
        porosity,
        solid_velocity,
        momentum_residual,
        drag,
        successful,
        plan.plan_id,
    )


# ---------------------------------------------------------------------------
# Crank–Nicolson Implicit Interphase Drag, Heat & Species Coupling
# ---------------------------------------------------------------------------


def _schur_cn_couple(
    p_value: Array,
    f_value: Array,
    p_capacity: Array,
    f_capacity: Array,
    conductance: Array,
    cell_index: Array,
    active: Array,
    p_source: Array,
    f_source: Array,
    dt: Array,
    theta: float,
    /,
) -> tuple[Array, Array, Array]:
    """Closed-form Schur-complement theta-method interphase coupling.

    Conserves ``sum(f_capacity * f_value) + sum(p_capacity * p_value)`` to
    machine precision and remains unconditionally stable as ``tau_p -> 0``.
    Works uniformly for scalar ``(N,)`` and vector/multi-species ``(N, K)`` fields.
    """
    is_scalar = p_value.ndim == 1
    p_val = p_value[:, None] if is_scalar else p_value
    f_val = f_value[:, None] if is_scalar else f_value
    p_src = p_source[:, None] if is_scalar else p_source
    f_src = f_source[:, None] if is_scalar else f_source

    cell_count = f_val.shape[0]
    safe_cell = jnp.clip(cell_index, 0, max(cell_count - 1, 0))
    safe_p_cap = jnp.where(active & (p_capacity > 0.0), p_capacity, 1.0)
    k_eff = jnp.where(active & (p_capacity > 0.0), jnp.maximum(conductance, 0.0), 0.0)
    a_p = theta * dt * k_eff / safe_p_cap
    b_p = (1.0 - theta) * dt * k_eff / safe_p_cap
    denom_p = 1.0 + a_p
    p_cap_act = jnp.where(active, p_capacity, 0.0)

    f_at_p = f_val[safe_cell]
    added_mass = p_cap_act * (a_p / denom_p)
    cell_eff_capacity = f_capacity + jnp.zeros_like(f_capacity).at[safe_cell].add(
        added_mass
    )

    p_rhs_contrib = (
        p_cap_act[:, None] * a_p[:, None] * p_val
        - p_cap_act[:, None] * b_p[:, None] * (f_at_p - p_val)
        + a_p[:, None] * dt * p_src
    ) / denom_p[:, None]
    cell_rhs = (
        f_capacity[:, None] * f_val
        + dt * f_src
        + jnp.zeros_like(f_val).at[safe_cell].add(p_rhs_contrib)
    )
    safe_cell_cap = jnp.where(cell_eff_capacity > 0.0, cell_eff_capacity, 1.0)
    next_f = jnp.where(
        cell_eff_capacity[:, None] > 0.0,
        cell_rhs / safe_cell_cap[:, None],
        f_val,
    )

    next_f_at_p = next_f[safe_cell]
    next_p_active = (
        p_val
        + b_p[:, None] * (f_at_p - p_val)
        + a_p[:, None] * next_f_at_p
        + (dt / safe_p_cap)[:, None] * p_src
    ) / denom_p[:, None]
    next_p = jnp.where(active[:, None], next_p_active, p_val)

    # Exact conservation residual: delta(f_cap * f + p_cap * p) - dt * sum(sources).
    delta_f = jnp.sum(f_capacity[:, None] * (next_f - f_val), axis=0)
    delta_p = jnp.sum(p_cap_act[:, None] * (next_p - p_val), axis=0)
    injected = dt * (
        jnp.sum(f_src, axis=0) + jnp.sum(jnp.where(active[:, None], p_src, 0.0), axis=0)
    )
    residual = delta_f + delta_p - injected
    if is_scalar:
        return next_p[:, 0], next_f[:, 0], residual[0]
    return next_p, next_f, residual


@final
class CrankNicolsonInterphaseResult(StrictModule):
    """Updated particle/fluid velocities, temperatures, species, and balance residuals."""

    particle_velocity: Array
    fluid_velocity: Array
    momentum_residual: Array
    particle_temperature: Array | None
    fluid_temperature: Array | None
    enthalpy_residual: Array | None
    particle_species: Array | None
    fluid_species: Array | None
    species_residual: Array | None
    successful: Array


def _couple_optional_phase_field(
    name: str,
    p_field: ArrayLike | None,
    f_field: ArrayLike | None,
    p_cap: ArrayLike | None,
    f_cap: ArrayLike | None,
    conductance: ArrayLike | None,
    p_src: ArrayLike | None,
    f_src: ArrayLike | None,
    cell_idx: Array,
    active_valid: Array,
    dt: Array,
    theta: float,
    dtype: DTypeLike,
    /,
) -> tuple[Array | None, Array | None, Array | None, Array]:
    """Optionally couple a scalar/vector interphase field via Schur Crank–Nicolson."""
    if p_field is None and f_field is None:
        return None, None, None, jnp.asarray(True)
    if (
        p_field is None
        or f_field is None
        or p_cap is None
        or f_cap is None
        or conductance is None
    ):
        raise ValueError(
            f"{name} coupling requires particle/fluid fields, capacities, and conductance."
        )
    p_arr = jnp.asarray(p_field, dtype=dtype)
    f_arr = jnp.asarray(f_field, dtype=dtype)
    pc_arr = jnp.asarray(p_cap, dtype=dtype)
    fc_arr = jnp.asarray(f_cap, dtype=dtype)
    cond_arr = jnp.asarray(conductance, dtype=dtype)
    ps_arr = jnp.zeros_like(p_arr) if p_src is None else jnp.asarray(p_src, dtype=dtype)
    fs_arr = jnp.zeros_like(f_arr) if f_src is None else jnp.asarray(f_src, dtype=dtype)
    next_p, next_f, residual = _schur_cn_couple(
        p_arr,
        f_arr,
        pc_arr,
        fc_arr,
        cond_arr,
        cell_idx,
        active_valid,
        ps_arr,
        fs_arr,
        dt,
        theta,
    )
    finite = jnp.all(jnp.isfinite(next_p)) & jnp.all(jnp.isfinite(next_f))
    return next_p, next_f, residual, finite


def step_crank_nicolson_interphase(
    particle_velocity: ArrayLike,
    fluid_velocity: ArrayLike,
    particle_mass: ArrayLike,
    fluid_cell_mass: ArrayLike,
    drag_coefficient: ArrayLike,
    particle_cell_index: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    theta: float = 0.5,
    active: ArrayLike | None = None,
    particle_external_force: ArrayLike | None = None,
    fluid_external_force: ArrayLike | None = None,
    particle_temperature: ArrayLike | None = None,
    fluid_temperature: ArrayLike | None = None,
    particle_heat_capacity: ArrayLike | None = None,
    fluid_cell_heat_capacity: ArrayLike | None = None,
    heat_conductance: ArrayLike | None = None,
    particle_heat_source: ArrayLike | None = None,
    fluid_heat_source: ArrayLike | None = None,
    particle_species: ArrayLike | None = None,
    fluid_species: ArrayLike | None = None,
    species_conductance: ArrayLike | None = None,
    particle_species_source: ArrayLike | None = None,
    fluid_species_source: ArrayLike | None = None,
) -> CrankNicolsonInterphaseResult:
    """Implicit Crank–Nicolson interphase drag, heat, and species exchange step."""
    th = float(theta)
    if not np.isfinite(th) or not (0.5 <= th <= 1.0):
        raise ValueError("theta must lie in [0.5, 1.0] for unconditional stability.")

    v_p = jnp.asarray(particle_velocity)
    dtype = v_p.dtype
    u_f = jnp.asarray(fluid_velocity, dtype=dtype)
    m_p = jnp.asarray(particle_mass, dtype=dtype)
    m_f = jnp.asarray(fluid_cell_mass, dtype=dtype)
    k_d = jnp.asarray(drag_coefficient, dtype=dtype)
    cell_idx = jnp.asarray(particle_cell_index, dtype=jnp.int32)
    dt = jnp.asarray(step_size, dtype=dtype)
    if v_p.ndim != 2 or u_f.ndim != 2 or v_p.shape[1] != u_f.shape[1]:
        raise ValueError("Particle and fluid velocities must be matching 2-D arrays.")
    n_p, n_c = v_p.shape[0], u_f.shape[0]
    if (
        m_p.shape != (n_p,)
        or k_d.shape != (n_p,)
        or cell_idx.shape != (n_p,)
        or m_f.shape != (n_c,)
    ):
        raise ValueError(
            "Particle mass, drag, fluid cell mass, or cell index shape is invalid."
        )

    active_mask = (
        jnp.ones((n_p,), dtype=jnp.bool_)
        if active is None
        else jnp.asarray(active, dtype=jnp.bool_)
    )
    in_bounds = (cell_idx >= 0) & (cell_idx < n_c)
    p_force = (
        jnp.zeros_like(v_p)
        if particle_external_force is None
        else jnp.asarray(particle_external_force, dtype=dtype)
    )
    f_force = (
        jnp.zeros_like(u_f)
        if fluid_external_force is None
        else jnp.asarray(fluid_external_force, dtype=dtype)
    )
    if (
        active_mask.shape != (n_p,)
        or p_force.shape != v_p.shape
        or f_force.shape != u_f.shape
    ):
        raise ValueError("Active mask or external force shapes are invalid.")

    active_valid = active_mask & in_bounds
    next_vp, next_uf, mom_res = _schur_cn_couple(
        v_p, u_f, m_p, m_f, k_d, cell_idx, active_valid, p_force, f_force, dt, th
    )
    next_tp, next_tf, enth_res, thermal_ok = _couple_optional_phase_field(
        "Thermal",
        particle_temperature,
        fluid_temperature,
        particle_heat_capacity,
        fluid_cell_heat_capacity,
        heat_conductance,
        particle_heat_source,
        fluid_heat_source,
        cell_idx,
        active_valid,
        dt,
        th,
        dtype,
    )
    next_yp, next_yf, spec_res, species_ok = _couple_optional_phase_field(
        "Species",
        particle_species,
        fluid_species,
        m_p,
        m_f,
        species_conductance,
        particle_species_source,
        fluid_species_source,
        cell_idx,
        active_valid,
        dt,
        th,
        dtype,
    )
    ok = (
        (dt >= 0.0)
        & jnp.all(~active_mask | in_bounds)
        & jnp.all(m_f > 0.0)
        & jnp.all(~active_mask | (m_p > 0.0))
        & jnp.all(jnp.isfinite(next_vp))
        & jnp.all(jnp.isfinite(next_uf))
        & thermal_ok
        & species_ok
    )
    return CrankNicolsonInterphaseResult(
        particle_velocity=next_vp,
        fluid_velocity=next_uf,
        momentum_residual=mom_res,
        particle_temperature=next_tp,
        fluid_temperature=next_tf,
        enthalpy_residual=enth_res,
        particle_species=next_yp,
        fluid_species=next_yf,
        species_residual=spec_res,
        successful=ok,
    )


# ---------------------------------------------------------------------------
# Hydrodynamic Auxiliary Forces, Rotational Drag & Nonspherical Drag
# ---------------------------------------------------------------------------


def added_mass_force(
    fluid_density: ArrayLike,
    particle_volume: ArrayLike,
    fluid_material_acceleration: ArrayLike,
    particle_acceleration: ArrayLike,
    /,
    *,
    virtual_mass_coefficient: float = 0.5,
) -> Array:
    """Virtual (added) mass force ``C_vm rho_f V_p (Du_f/Dt - dv_p/dt)``."""
    c_vm = float(virtual_mass_coefficient)
    if not np.isfinite(c_vm) or c_vm < 0.0:
        raise ValueError("virtual_mass_coefficient must be finite and nonnegative.")
    a_f = jnp.asarray(fluid_material_acceleration)
    dtype = a_f.dtype
    a_p = jnp.asarray(particle_acceleration, dtype=dtype)
    rho = jnp.asarray(fluid_density, dtype=dtype)
    vol = jnp.asarray(particle_volume, dtype=dtype)
    if a_p.shape != a_f.shape:
        raise ValueError("Fluid and particle accelerations must share one shape.")
    return (c_vm * rho * vol)[..., None] * (a_f - a_p)


def saffman_lift_force(
    fluid_density: ArrayLike,
    dynamic_viscosity: ArrayLike,
    particle_diameter: ArrayLike,
    slip_velocity: ArrayLike,
    fluid_vorticity: ArrayLike,
    /,
) -> Array:
    """3-D Saffman shear-lift force ``1.615 rho_f d_p^2 sqrt(nu / ||omega||) (v_slip x omega)``."""
    v_slip = jnp.asarray(slip_velocity)
    dtype = v_slip.dtype
    omega = jnp.asarray(fluid_vorticity, dtype=dtype)
    rho = jnp.asarray(fluid_density, dtype=dtype)
    mu = jnp.asarray(dynamic_viscosity, dtype=dtype)
    diam = jnp.asarray(particle_diameter, dtype=dtype)
    if v_slip.shape[-1] != 3 or omega.shape != v_slip.shape:
        raise ValueError("Saffman lift requires 3-D slip_velocity and fluid_vorticity.")
    omega_sq = jnp.sum(omega * omega, axis=-1)
    omega_pos = omega_sq > 0.0
    omega_mag = jnp.where(omega_pos, jnp.sqrt(jnp.where(omega_pos, omega_sq, 1.0)), 1.0)
    nu = mu / jnp.where(rho > 0.0, rho, 1.0)
    active = omega_pos & (rho > 0.0) & (mu > 0.0) & (diam > 0.0)
    ratio = jnp.where(active, nu / omega_mag, 1.0)
    prefactor = jnp.where(
        active,
        1.615 * rho * (diam * diam) * jnp.sqrt(ratio),
        0.0,
    )
    return prefactor[..., None] * jnp.cross(v_slip, omega)


def magnus_lift_force(
    fluid_density: ArrayLike,
    particle_radius: ArrayLike,
    slip_velocity: ArrayLike,
    particle_angular_velocity: ArrayLike,
    fluid_vorticity: ArrayLike,
    /,
) -> Array:
    """Rubinow–Keller Magnus spin-lift ``pi R^3 rho_f ((0.5 curl u_f - omega_p) x v_slip)``."""
    v_slip = jnp.asarray(slip_velocity)
    dtype = v_slip.dtype
    omega_p = jnp.asarray(particle_angular_velocity, dtype=dtype)
    omega_f = jnp.asarray(fluid_vorticity, dtype=dtype)
    rho = jnp.asarray(fluid_density, dtype=dtype)
    radius = jnp.asarray(particle_radius, dtype=dtype)
    if (
        v_slip.shape[-1] != 3
        or omega_p.shape != v_slip.shape
        or omega_f.shape != v_slip.shape
    ):
        raise ValueError(
            "Magnus lift requires 3-D velocity, angular velocity, and vorticity."
        )
    rel_spin = 0.5 * omega_f - omega_p
    prefactor = jnp.pi * (radius**3) * rho
    return prefactor[..., None] * jnp.cross(rel_spin, v_slip)


def rotational_drag_torque(
    dynamic_viscosity: ArrayLike,
    particle_radius: ArrayLike,
    particle_angular_velocity: ArrayLike,
    fluid_vorticity: ArrayLike,
    /,
) -> Array:
    """Viscous rotational drag torque ``-8 pi mu R^3 (omega_p - 0.5 curl u_f)``."""
    omega_p = jnp.asarray(particle_angular_velocity)
    dtype = omega_p.dtype
    omega_f = jnp.asarray(fluid_vorticity, dtype=dtype)
    mu = jnp.asarray(dynamic_viscosity, dtype=dtype)
    radius = jnp.asarray(particle_radius, dtype=dtype)
    if omega_f.shape != omega_p.shape:
        raise ValueError(
            "particle_angular_velocity and fluid_vorticity shapes must match."
        )
    coeff = -8.0 * jnp.pi * mu * (radius**3)
    return coeff[..., None] * (omega_p - 0.5 * omega_f)


def holzer_sommerfeld_drag_coefficient(
    reynolds: ArrayLike,
    sphericity: ArrayLike,
    /,
    *,
    crosswise_sphericity: ArrayLike | None = None,
    lengthwise_sphericity: ArrayLike | None = None,
) -> Array:
    """Hölzer–Sommerfeld (2008) drag coefficient ``C_D`` for nonspherical particles."""
    re = jnp.asarray(reynolds)
    dtype = re.dtype
    phi = jnp.asarray(sphericity, dtype=dtype)
    phi_perp = (
        phi
        if crosswise_sphericity is None
        else jnp.asarray(crosswise_sphericity, dtype=dtype)
    )
    phi_par = (
        phi_perp
        if lengthwise_sphericity is None
        else jnp.asarray(lengthwise_sphericity, dtype=dtype)
    )
    re, phi, phi_perp, phi_par = jnp.broadcast_arrays(re, phi, phi_perp, phi_par)
    safe_re = jnp.maximum(re, jnp.finfo(dtype).tiny)
    safe_phi = jnp.clip(phi, jnp.finfo(dtype).tiny, 1.0)
    safe_perp = jnp.clip(phi_perp, jnp.finfo(dtype).tiny, 1.0)
    safe_par = jnp.clip(phi_par, jnp.finfo(dtype).tiny, 1.0)
    neg_log_phi = jnp.maximum(-jnp.log10(safe_phi), 0.0)
    pos_log = neg_log_phi > 0.0
    log_pow = jnp.where(pos_log, jnp.where(pos_log, neg_log_phi, 1.0) ** 0.2, 0.0)
    inertial = 0.42 * (10.0 ** (0.4 * log_pow)) / safe_perp
    cd = (
        8.0 / (safe_re * jnp.sqrt(safe_par))
        + 16.0 / (safe_re * jnp.sqrt(safe_phi))
        + 3.0 / (jnp.sqrt(safe_re) * (safe_phi**0.75))
        + inertial
    )
    return jnp.where(re > 0.0, cd, jnp.inf)


@final
class HolzerSommerfeldDragEvaluation(StrictModule):
    """Nonspherical drag coefficient, Stokes-scaled factor, and admission evidence."""

    drag_coefficient: Array
    particle_drag_force: Array
    reynolds_number: Array
    admissible: Array
    successful: Array


@final
class HolzerSommerfeldDragPlan(StrictModule, NonTrainableState):
    """Hölzer–Sommerfeld nonspherical interphase drag plan."""

    sphericity: float = eqx.field(static=True)
    crosswise_sphericity: float = eqx.field(static=True)
    lengthwise_sphericity: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        sphericity: float,
        /,
        *,
        crosswise_sphericity: float | None = None,
        lengthwise_sphericity: float | None = None,
    ) -> None:
        phi = float(sphericity)
        phi_perp = phi if crosswise_sphericity is None else float(crosswise_sphericity)
        phi_par = None if lengthwise_sphericity is None else float(lengthwise_sphericity)
        if not np.isfinite(phi) or not (0.0 < phi <= 1.0):
            raise ValueError("sphericity must lie in (0, 1].")
        if not np.isfinite(phi_perp) or not (0.0 < phi_perp <= 1.0):
            raise ValueError("crosswise_sphericity must lie in (0, 1].")
        if phi_par is not None and (
            not np.isfinite(phi_par) or not (0.0 < phi_par <= 1.0)
        ):
            raise ValueError("lengthwise_sphericity must lie in (0, 1].")
        self.sphericity = phi
        self.crosswise_sphericity = phi_perp
        self.lengthwise_sphericity = phi_par
        self.plan_id = canonical_fingerprint(
            {
                "kind": "holzer-sommerfeld-drag-plan",
                "sphericity": phi,
                "crosswise_sphericity": phi_perp,
                "lengthwise_sphericity": phi_par,
            }
        )

    def evaluate(
        self,
        slip_velocity: ArrayLike,
        volume_equivalent_diameter: ArrayLike,
        fluid_density: ArrayLike,
        dynamic_viscosity: ArrayLike,
        /,
    ) -> HolzerSommerfeldDragEvaluation:
        slip = jnp.asarray(slip_velocity)
        dtype = slip.dtype
        diam = jnp.asarray(volume_equivalent_diameter, dtype=dtype)
        rho = jnp.asarray(fluid_density, dtype=dtype)
        mu = jnp.asarray(dynamic_viscosity, dtype=dtype)
        speed_sq = jnp.sum(slip * slip, axis=-1)
        pos_speed = speed_sq > 0.0
        speed = jnp.where(pos_speed, jnp.sqrt(jnp.where(pos_speed, speed_sq, 1.0)), 0.0)
        safe_mu = jnp.where(mu > 0.0, mu, 1.0)
        re = rho * diam * speed / safe_mu

        phi_par = (
            self.crosswise_sphericity
            if self.lengthwise_sphericity is None
            else self.lengthwise_sphericity
        )
        # Smooth Re -> 0 limit: C_D * Re / 24 approaches (1/3)/sqrt(phi_par) + (2/3)/sqrt(phi).
        stokes_nonsph = (1.0 / 3.0) / np.sqrt(phi_par) + (2.0 / 3.0) / np.sqrt(
            self.sphericity
        )
        cd = holzer_sommerfeld_drag_coefficient(
            jnp.where(re > 0.0, re, 1.0),
            self.sphericity,
            crosswise_sphericity=self.crosswise_sphericity,
            lengthwise_sphericity=self.lengthwise_sphericity,
        )
        cd_re_24 = jnp.where(re > 0.0, cd * re / 24.0, stokes_nonsph)
        drag_force = (3.0 * jnp.pi * mu * diam * cd_re_24)[..., None] * slip
        admissible = (
            jnp.isfinite(speed)
            & jnp.isfinite(diam)
            & (diam > 0.0)
            & jnp.isfinite(rho)
            & (rho > 0.0)
            & jnp.isfinite(mu)
            & (mu > 0.0)
            & jnp.all(jnp.isfinite(drag_force), axis=-1)
        )
        return HolzerSommerfeldDragEvaluation(
            drag_coefficient=jnp.where(re > 0.0, cd, jnp.inf),
            particle_drag_force=drag_force,
            reynolds_number=re,
            admissible=admissible,
            successful=jnp.all(admissible),
        )


# ---------------------------------------------------------------------------
# Hertz t_H Critical Timestep Diagnostic
# ---------------------------------------------------------------------------


@final
class HertzTimestepDiagnostic(StrictModule):
    """Hertzian elastic impact duration ``t_H`` and recommended stable timestep."""

    impact_duration: Array
    critical_timestep: Array
    safety_factor: float = eqx.field(static=True)
    successful: Array


def hertz_critical_timestep(
    effective_mass: ArrayLike,
    effective_radius: ArrayLike,
    effective_young: ArrayLike,
    maximum_impact_velocity: ArrayLike,
    /,
    *,
    safety_factor: float = 0.2,
) -> HertzTimestepDiagnostic:
    """Compute Hertz impact duration ``t_H = 2.87 (m*^2 / (R* E*^2 v_max))^(1/5)``."""
    factor = float(safety_factor)
    if not np.isfinite(factor) or not (0.0 < factor <= 1.0):
        raise ValueError("safety_factor must lie in (0, 1].")
    m_star, r_star, e_star, v_max = jnp.broadcast_arrays(
        *(
            jnp.asarray(val)
            for val in (
                effective_mass,
                effective_radius,
                effective_young,
                maximum_impact_velocity,
            )
        )
    )
    valid = (
        jnp.isfinite(m_star)
        & (m_star > 0.0)
        & jnp.isfinite(r_star)
        & (r_star > 0.0)
        & jnp.isfinite(e_star)
        & (e_star > 0.0)
        & jnp.isfinite(v_max)
        & (v_max > 0.0)
    )
    safe_denom = jnp.where(valid, r_star * (e_star * e_star) * v_max, 1.0)
    safe_num = jnp.where(valid, m_star * m_star, 1.0)
    t_h = jnp.where(valid, 2.87 * ((safe_num / safe_denom) ** 0.2), jnp.nan)
    crit = factor * t_h
    return HertzTimestepDiagnostic(
        impact_duration=t_h,
        critical_timestep=crit,
        safety_factor=factor,
        successful=jnp.all(valid & jnp.isfinite(t_h) & (t_h > 0.0)),
    )


# ---------------------------------------------------------------------------
# Continuous PDF / Extruded-Stream Particle Insertion Plan
# ---------------------------------------------------------------------------


ParticleSizeDistributionKind: TypeAlias = Literal["uniform", "lognormal", "discrete"]


@final
class ContinuousStreamState(StrictModule):
    """Fixed-capacity inactive-pool state for continuous stream particle insertion."""

    active_mask: Array
    position: Array
    velocity: Array
    radius: Array
    mass: Array
    mass_deficit: Array
    total_inserted_count: Array
    total_inserted_mass: Array


@final
class ContinuousStreamStepResult(StrictModule):
    """Insertion step result with exact mass-budget accounting and pool evidence."""

    next_state: ContinuousStreamState
    newly_inserted_mask: Array
    inserted_count: Array
    inserted_mass: Array
    pool_exhausted: Array
    successful: Array


def _validate_stream_inlet(
    inlet_origin: ArrayLike,
    inlet_tangent_basis: ArrayLike,
    inlet_extents: ArrayLike,
    mean_velocity: ArrayLike,
    velocity_std: ArrayLike | None,
    /,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    origin = np.asarray(inlet_origin, dtype=np.float64)
    basis = np.asarray(inlet_tangent_basis, dtype=np.float64)
    extents = np.asarray(inlet_extents, dtype=np.float64)
    mean_v = np.asarray(mean_velocity, dtype=np.float64)
    if origin.ndim != 1 or origin.size not in (2, 3):
        raise ValueError("inlet_origin must be a 2-D or 3-D vector.")
    dim = origin.size
    std_v = (
        np.zeros((dim,), dtype=np.float64)
        if velocity_std is None
        else np.asarray(velocity_std, dtype=np.float64)
    )
    if (
        basis.shape != (dim - 1, dim)
        or extents.shape != (dim - 1,)
        or mean_v.shape != (dim,)
        or std_v.shape != (dim,)
    ):
        raise ValueError("Inlet geometry or velocity parameter shapes are invalid.")
    if (
        np.any(~np.isfinite(origin))
        or np.any(~np.isfinite(basis))
        or np.any(~np.isfinite(extents))
        or np.any(extents < 0.0)
        or np.any(~np.isfinite(mean_v))
        or np.any(~np.isfinite(std_v))
        or np.any(std_v < 0.0)
    ):
        raise ValueError(
            "Inlet geometry and velocity parameters must be finite and valid."
        )
    return dim, origin, basis, extents, mean_v, std_v


def _validate_discrete_stream_radii(
    dist: ParticleSizeDistributionKind,
    r_min: float,
    discrete_radii: ArrayLike | None,
    discrete_probabilities: ArrayLike | None,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    if dist != "discrete":
        return np.asarray([r_min], dtype=np.float64), np.asarray([1.0], dtype=np.float64)
    if discrete_radii is None or discrete_probabilities is None:
        raise ValueError(
            "discrete distribution requires discrete_radii and discrete_probabilities."
        )
    d_rad = np.asarray(discrete_radii, dtype=np.float64)
    d_prob = np.asarray(discrete_probabilities, dtype=np.float64)
    if (
        d_rad.ndim != 1
        or d_rad.size == 0
        or d_prob.shape != d_rad.shape
        or np.any(~np.isfinite(d_rad))
        or np.any(d_rad <= 0.0)
        or np.any(~np.isfinite(d_prob))
        or np.any(d_prob < 0.0)
        or float(np.sum(d_prob)) <= 0.0
    ):
        raise ValueError("Discrete radius distribution arrays are invalid.")
    cdf = np.cumsum(d_prob / np.sum(d_prob))
    cdf[-1] = 1.0
    return d_rad, cdf


@final
class ContinuousParticleStreamPlan(StrictModule, NonTrainableState):
    """Fixed-capacity inactive-pool extruded-stream particle insertion matching mass flow & PDF."""

    particle_capacity: int = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    target_mass_flow_rate: float = eqx.field(static=True)
    particle_density: float = eqx.field(static=True)
    inlet_origin: Array
    inlet_tangent_basis: Array
    inlet_extents: Array
    mean_velocity: Array
    velocity_std: Array
    radius_distribution: ParticleSizeDistributionKind = eqx.field(static=True)
    radius_min: float = eqx.field(static=True)
    radius_max: float = eqx.field(static=True)
    lognormal_mu: float = eqx.field(static=True)
    lognormal_sigma: float = eqx.field(static=True)
    discrete_radii: Array
    discrete_cdf: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        particle_capacity: int,
        target_mass_flow_rate: float,
        particle_density: float,
        inlet_origin: ArrayLike,
        inlet_tangent_basis: ArrayLike,
        inlet_extents: ArrayLike,
        mean_velocity: ArrayLike,
        *,
        velocity_std: ArrayLike | None = None,
        radius_distribution: ParticleSizeDistributionKind = "uniform",
        radius_min: float = 1.0e-3,
        radius_max: float = 1.0e-3,
        lognormal_mu: float = 0.0,
        lognormal_sigma: float = 0.2,
        discrete_radii: ArrayLike | None = None,
        discrete_probabilities: ArrayLike | None = None,
    ) -> None:
        cap = int(particle_capacity)
        mdot = float(target_mass_flow_rate)
        rho = float(particle_density)
        if (
            cap <= 0
            or not np.isfinite(mdot)
            or mdot <= 0.0
            or not np.isfinite(rho)
            or rho <= 0.0
        ):
            raise ValueError(
                "particle_capacity, target_mass_flow_rate, and particle_density must be positive."
            )
        dim, origin, basis, extents, mean_v, std_v = _validate_stream_inlet(
            inlet_origin, inlet_tangent_basis, inlet_extents, mean_velocity, velocity_std
        )
        dist = parse(
            radius_distribution, ParticleSizeDistributionKind, "radius_distribution"
        )
        r_min, r_max = float(radius_min), float(radius_max)
        ln_mu, ln_sig = float(lognormal_mu), float(lognormal_sigma)
        if not np.isfinite(r_min) or not np.isfinite(r_max) or not (0.0 < r_min <= r_max):
            raise ValueError("Require 0 < radius_min <= radius_max.")
        if not np.isfinite(ln_mu) or not np.isfinite(ln_sig) or ln_sig < 0.0:
            raise ValueError("Lognormal parameters must be finite with sigma >= 0.")
        d_rad, cdf = _validate_discrete_stream_radii(
            dist, r_min, discrete_radii, discrete_probabilities
        )

        self.particle_capacity = cap
        self.ambient_dimension = dim
        self.target_mass_flow_rate = mdot
        self.particle_density = rho
        self.inlet_origin = jnp.asarray(origin)
        self.inlet_tangent_basis = jnp.asarray(basis)
        self.inlet_extents = jnp.asarray(extents)
        self.mean_velocity = jnp.asarray(mean_v)
        self.velocity_std = jnp.asarray(std_v)
        self.radius_distribution = dist
        self.radius_min = r_min
        self.radius_max = r_max
        self.lognormal_mu = ln_mu
        self.lognormal_sigma = ln_sig
        self.discrete_radii = jnp.asarray(d_rad)
        self.discrete_cdf = jnp.asarray(cdf)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "continuous-particle-stream-plan",
                "capacity": cap,
                "dimension": dim,
                "mass_flow_rate": mdot,
                "density": rho,
                "distribution": dist,
                "radii_bounds": [r_min, r_max],
                "lognormal_mu": ln_mu,
                "lognormal_sigma": ln_sig,
                "inlet": array_tree_fingerprint(
                    {
                        "origin": origin,
                        "basis": basis,
                        "extents": extents,
                        "v": mean_v,
                        "v_std": std_v,
                        "discrete_radii": d_rad,
                        "discrete_cdf": cdf,
                    }
                ),
            }
        )

    def initialize_state(
        self, dtype: DTypeLike = jnp.float64, /
    ) -> ContinuousStreamState:
        cap = self.particle_capacity
        dim = self.ambient_dimension
        return ContinuousStreamState(
            active_mask=jnp.zeros((cap,), dtype=jnp.bool_),
            position=jnp.zeros((cap, dim), dtype=dtype),
            velocity=jnp.zeros((cap, dim), dtype=dtype),
            radius=jnp.zeros((cap,), dtype=dtype),
            mass=jnp.zeros((cap,), dtype=dtype),
            mass_deficit=jnp.zeros((), dtype=dtype),
            total_inserted_count=jnp.zeros((), dtype=jnp.int32),
            total_inserted_mass=jnp.zeros((), dtype=dtype),
        )

    def _sample_radii(self, key: PRNGKey, dtype: DTypeLike, /) -> Array:
        cap = self.particle_capacity
        match self.radius_distribution:
            case "uniform":
                u = jax.random.uniform(key, shape=(cap,), dtype=dtype)
                return self.radius_min + (self.radius_max - self.radius_min) * u
            case "lognormal":
                z = jax.random.normal(key, shape=(cap,), dtype=dtype)
                raw = jnp.exp(self.lognormal_mu + self.lognormal_sigma * z)
                return jnp.clip(raw, self.radius_min, self.radius_max)
            case "discrete":
                u = jax.random.uniform(key, shape=(cap,), dtype=dtype)
                idx = jnp.searchsorted(self.discrete_cdf.astype(dtype), u)
                idx = jnp.clip(idx, 0, self.discrete_radii.shape[0] - 1)
                return self.discrete_radii.astype(dtype)[idx]
            case _:
                assert_never(self.radius_distribution)

    def step(
        self,
        state: ContinuousStreamState,
        key: PRNGKey,
        step_size: ArrayLike,
        /,
    ) -> ContinuousStreamStepResult:
        dtype = state.position.dtype
        dt = jnp.asarray(step_size, dtype=dtype)
        k_rad, k_pos, k_stream, k_vel = jax.random.split(key, 4)

        cand_radii = self._sample_radii(k_rad, dtype)
        if self.ambient_dimension == 3:
            cand_masses = (4.0 / 3.0) * jnp.pi * (cand_radii**3) * self.particle_density
        else:
            cand_masses = jnp.pi * (cand_radii**2) * self.particle_density

        available_budget = state.mass_deficit + self.target_mass_flow_rate * jnp.maximum(
            dt, 0.0
        )
        inactive = ~state.active_mask
        inactive_masses = jnp.where(inactive, cand_masses, 0.0)
        cumulative_mass = jnp.cumsum(inactive_masses)
        newly_inserted = inactive & (cumulative_mass <= available_budget)
        inserted_mass = jnp.sum(jnp.where(newly_inserted, cand_masses, 0.0))
        inserted_count = jnp.sum(newly_inserted, dtype=jnp.int32)
        next_deficit = available_budget - inserted_mass

        # Check if inactive pool cannot satisfy remaining mass budget.
        total_inactive_mass = jnp.sum(inactive_masses)
        pool_exhausted = available_budget > total_inactive_mass

        # Extruded inlet stream placement: uniform cross-section + streamwise jitter u * v * dt.
        u_plane = jax.random.uniform(
            k_pos, shape=(self.particle_capacity, self.ambient_dimension - 1), dtype=dtype
        )
        offsets = contract(
            "nk,kd->nd",
            u_plane * self.inlet_extents.astype(dtype)[None, :],
            self.inlet_tangent_basis.astype(dtype),
        )
        u_stream = jax.random.uniform(
            k_stream, shape=(self.particle_capacity, 1), dtype=dtype
        )
        mean_v = self.mean_velocity.astype(dtype)
        std_v = self.velocity_std.astype(dtype)
        cand_vel = mean_v[None, :] + std_v[None, :] * jax.random.normal(
            k_vel, shape=(self.particle_capacity, self.ambient_dimension), dtype=dtype
        )
        cand_pos = (
            self.inlet_origin.astype(dtype)[None, :]
            + offsets
            + u_stream * mean_v[None, :] * jnp.maximum(dt, 0.0)
        )

        next_state = ContinuousStreamState(
            active_mask=state.active_mask | newly_inserted,
            position=jnp.where(newly_inserted[:, None], cand_pos, state.position),
            velocity=jnp.where(newly_inserted[:, None], cand_vel, state.velocity),
            radius=jnp.where(newly_inserted, cand_radii, state.radius),
            mass=jnp.where(newly_inserted, cand_masses, state.mass),
            mass_deficit=next_deficit,
            total_inserted_count=state.total_inserted_count + inserted_count,
            total_inserted_mass=state.total_inserted_mass + inserted_mass,
        )
        successful = (
            (dt >= 0.0)
            & ~pool_exhausted
            & jnp.all(jnp.isfinite(next_state.position))
            & jnp.all(jnp.isfinite(next_state.velocity))
        )
        return ContinuousStreamStepResult(
            next_state=next_state,
            newly_inserted_mask=newly_inserted,
            inserted_count=inserted_count,
            inserted_mass=inserted_mass,
            pool_exhausted=pool_exhausted,
            successful=successful,
        )


__all__ = [
    "AbstractInterphaseDragLaw",
    "CFDEMCouplingEvaluation",
    "ContinuousParticleStreamPlan",
    "ContinuousStreamState",
    "ContinuousStreamStepResult",
    "CrankNicolsonInterphaseResult",
    "FluidParticleSample",
    "HertzTimestepDiagnostic",
    "HolzerSommerfeldDragEvaluation",
    "HolzerSommerfeldDragPlan",
    "InterphaseDragCorrelation",
    "InterphaseDragEvaluation",
    "InterphaseDragLawPlan",
    "ParticleSizeDistributionKind",
    "UnresolvedCFDEMCouplingPlan",
    "added_mass_force",
    "evaluate_unresolved_cfd_dem",
    "hertz_critical_timestep",
    "holzer_sommerfeld_drag_coefficient",
    "magnus_lift_force",
    "rotational_drag_torque",
    "saffman_lift_force",
    "step_crank_nicolson_interphase",
]
