#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pure-JAX two-way rigid-body immersed-boundary lattice-Boltzmann stepper.

Couples an athermal Guo-forced lattice-Boltzmann fluid solver with Lagrangian
multi-direct-forcing immersed markers and COM-centered rigid-body dynamics in a
single ``jax.jit`` and ``jax.lax.scan`` compatible step with zero host
synchronization and exact atomic rollback on failure.
"""

from __future__ import annotations

from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import tree_allfinite
from ..discretization.lattice_boltzmann._boundary_wall import (
    LatticeBoltzmannWallLedger,
)
from ..discretization.lattice_boltzmann._dynamics import (
    LatticeBoltzmannMacroscopicState,
    LatticeBoltzmannRuntimeParameters,
    PreparedLatticeBoltzmannDynamics,
)
from ..discretization.lattice_boltzmann._immersed import (
    ImmersedBoundaryForcingPlan,
    ImmersedBoundaryForcingResult,
)
from ..discretization.particle._rigid_body import (
    PreparedRigidBodySet,
    rigid_body_kick_drift_kick,
    RigidBodyKinematics,
    RigidBodyLoad,
)
from ..discretization.particle._rigid_marker import PreparedRigidMarkerMap
from ..typing import checked


type _SubstepResult = tuple[
    Array,
    RigidBodyKinematics,
    ImmersedBoundaryForcingResult,
    RigidBodyLoad,
    RigidBodyLoad,
    LatticeBoltzmannWallLedger | None,
    Array,
    Array,
    Array,
]


type _SubstepCarry = tuple[
    Array,
    RigidBodyKinematics,
    Array,
    ImmersedBoundaryForcingResult,
    Array,
    Array,
    Array,
    Array,
    LatticeBoltzmannWallLedger | None,
    Array,
    Array,
    Array,
]


def ib_lbm_acceleration(
    time: Array,
    coordinates: Array,
    force_parameters: ArrayLike | None,
    /,
) -> ArrayLike:
    """Canonical pass-through acceleration callback for Eulerian IB-LBM forcing."""
    del time
    if force_parameters is None:
        return jnp.zeros_like(coordinates)
    return force_parameters


def _constant_rigid_load(
    time: Array,
    kinematics: RigidBodyKinematics,
    load: RigidBodyLoad,
    /,
) -> RigidBodyLoad:
    del time, kinematics
    return load


def _with_force_parameters(
    runtime_parameters: LatticeBoltzmannRuntimeParameters,
    force_parameters: Array,
    /,
) -> LatticeBoltzmannRuntimeParameters:
    return LatticeBoltzmannRuntimeParameters(
        runtime_parameters.kinematic_viscosity,
        force_parameters=force_parameters,
        moving_wall_velocities=runtime_parameters.moving_wall_velocities,
        local_root_solver=runtime_parameters.local_root_solver,
        boundary_parameters=runtime_parameters.boundary_parameters,
    )


def _background_acceleration(
    runtime_parameters: LatticeBoltzmannRuntimeParameters,
    grid_shape: tuple[int, ...],
    dimension: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    expected = (*grid_shape, dimension)
    raw = runtime_parameters.force_parameters
    if raw is None:
        return jnp.zeros(expected, dtype=dtype)
    acceleration = jnp.asarray(raw, dtype=dtype)
    if acceleration.shape == (dimension,):
        return jnp.broadcast_to(acceleration, expected)
    if acceleration.shape != expected:
        raise ValueError(
            f"force_parameters must have shape {(dimension,)} or {expected}; "
            f"got {acceleration.shape}."
        )
    return acceleration


@final
class IBLatticeBoltzmannRigidState(StrictModule):
    """Coupled fluid populations and rigid-body kinematics for IB-LBM."""

    populations: Array
    body_kinematics: RigidBodyKinematics
    time: Array
    step_index: Array


@final
class IBLatticeBoltzmannRigidStepResult(StrictModule):
    """Outputs, force ledgers, and atomic-acceptance flags from one IB-LBM step."""

    state: IBLatticeBoltzmannRigidState
    macroscopic: LatticeBoltzmannMacroscopicState
    ib_result: ImmersedBoundaryForcingResult
    body_load: RigidBodyLoad
    hydrodynamic_load: RigidBodyLoad
    wall_ledger: LatticeBoltzmannWallLedger | None
    lbm_successful: Array
    body_successful: Array
    successful: Array


@final
class IBLatticeBoltzmannRigidRolloutResult(StrictModule):
    """Scanned trajectory and final coupled state from a multi-step rollout."""

    final_state: IBLatticeBoltzmannRigidState
    final_macroscopic: LatticeBoltzmannMacroscopicState
    body_positions: Array
    body_velocities: Array
    body_orientations: Array
    body_angular_velocities: Array
    hydrodynamic_forces: Array
    hydrodynamic_torques: Array
    times: Array
    step_successful: Array
    successful: Array


def _validate_ib_lbm_composition(
    dynamics: PreparedLatticeBoltzmannDynamics,
    ib_forcing: ImmersedBoundaryForcingPlan,
    rigid_markers: PreparedRigidMarkerMap,
    bodies: PreparedRigidBodySet,
    /,
) -> None:
    if ib_forcing.discretization.prepared_id != dynamics.discretization.prepared_id:
        raise ValueError(
            "Immersed-boundary forcing and LBM dynamics must share one discretization."
        )
    if rigid_markers.bodies.prepared_id != bodies.prepared_id:
        raise ValueError("Rigid marker map and rigid-body set do not match.")
    if dynamics.discretization.velocity_set.dimension != bodies.ambient_dimension:
        raise ValueError(
            "LBM lattice dimension and rigid-body ambient dimension must match."
        )
    if dynamics.method.forcing is None:
        raise ValueError("Two-way IB-LBM requires GuoForcingPlan on dynamics.method.")
    if dynamics.acceleration is None or dynamics.implicit_acceleration is not None:
        raise ValueError(
            "Two-way IB-LBM requires an explicit acceleration callback on dynamics."
        )


def _validate_fluid_density(
    fluid_density: float | None,
    dynamics: PreparedLatticeBoltzmannDynamics,
    /,
) -> float:
    reference_density = float(np.asarray(dynamics.scaling.reference_density))
    if fluid_density is None:
        return reference_density
    if isinstance(fluid_density, bool):
        raise TypeError("fluid_density must be a positive finite real float.")
    density_value = float(fluid_density)
    if not np.isfinite(density_value) or density_value <= 0.0:
        raise ValueError("fluid_density must be finite and positive.")
    if not np.isclose(density_value, reference_density, rtol=1.0e-12, atol=0.0):
        raise ValueError("fluid_density must match dynamics.scaling.reference_density.")
    return density_value


def _accumulate_wall_ledger(
    accumulated: LatticeBoltzmannWallLedger | None,
    sub_ledger: LatticeBoltzmannWallLedger | None,
    sub_ok: Array,
    /,
) -> LatticeBoltzmannWallLedger | None:
    if accumulated is None or sub_ledger is None:
        return accumulated
    return LatticeBoltzmannWallLedger(
        jnp.where(
            sub_ok,
            accumulated.fluid_impulse + sub_ledger.fluid_impulse,
            accumulated.fluid_impulse,
        ),
        jnp.where(
            sub_ok,
            accumulated.body_impulse + sub_ledger.body_impulse,
            accumulated.body_impulse,
        ),
        accumulated.force,
        jnp.where(
            sub_ok,
            accumulated.angular_impulse + sub_ledger.angular_impulse,
            accumulated.angular_impulse,
        ),
        accumulated.torque,
        jnp.where(sub_ok, accumulated.work + sub_ledger.work, accumulated.work),
        jnp.where(
            sub_ok,
            accumulated.fluid_work + sub_ledger.fluid_work,
            accumulated.fluid_work,
        ),
    )


def _finalize_wall_ledger(
    accumulated: LatticeBoltzmannWallLedger | None,
    macro_dt: Array,
    accepted: Array,
    /,
) -> LatticeBoltzmannWallLedger | None:
    if accumulated is None:
        return None
    dt_f = macro_dt.astype(accumulated.body_impulse.dtype)
    dt_t = macro_dt.astype(accumulated.angular_impulse.dtype)
    macro_force = accumulated.body_impulse / dt_f
    macro_torque = accumulated.angular_impulse / dt_t
    zero_f = jnp.zeros_like(accumulated.fluid_impulse)
    zero_b = jnp.zeros_like(accumulated.body_impulse)
    zero_a = jnp.zeros_like(accumulated.angular_impulse)
    zero_w = jnp.zeros_like(accumulated.work)
    return LatticeBoltzmannWallLedger(
        jnp.where(accepted, accumulated.fluid_impulse, zero_f),
        jnp.where(accepted, accumulated.body_impulse, zero_b),
        jnp.where(accepted, macro_force, zero_b),
        jnp.where(accepted, accumulated.angular_impulse, zero_a),
        jnp.where(accepted, macro_torque, zero_a),
        jnp.where(accepted, accumulated.work, zero_w),
        jnp.where(accepted, accumulated.fluid_work, zero_w),
    )


def _build_initial_substep_carry(
    populations: Array,
    body_kinematics: RigidBodyKinematics,
    initial_time: Array,
    sub_dt_time: Array,
    safe_sub_dt: Array,
    pops0: Array,
    kin0: RigidBodyKinematics,
    ib0: ImmersedBoundaryForcingResult,
    total_load0: RigidBodyLoad,
    hydro_load0: RigidBodyLoad,
    ledger0: LatticeBoltzmannWallLedger | None,
    lbm_ok0: Array,
    body_ok0: Array,
    ib_ok0: Array,
    /,
) -> _SubstepCarry:
    sub0_ok = lbm_ok0 & body_ok0 & ib_ok0
    init_pops = jnp.where(sub0_ok, pops0, populations)
    init_kin = jax.tree.map(
        lambda cand, orig: jnp.where(sub0_ok, cand, orig), kin0, body_kinematics
    )
    init_zero_f = jnp.zeros_like(total_load0.force)
    init_zero_t = jnp.zeros_like(total_load0.torque)
    return (
        init_pops,
        init_kin,
        initial_time + sub_dt_time,
        ib0,
        jnp.where(sub0_ok, total_load0.force, init_zero_f),
        jnp.where(sub0_ok, total_load0.torque, init_zero_t),
        jnp.where(sub0_ok, hydro_load0.force, init_zero_f),
        jnp.where(sub0_ok, hydro_load0.torque, init_zero_t),
        _finalize_wall_ledger(ledger0, safe_sub_dt, sub0_ok),
        lbm_ok0,
        body_ok0,
        ib_ok0,
    )


@final
class IBLatticeBoltzmannRigidStepPlan(StrictModule, NonTrainableState):
    """Static composition plan for a two-way rigid-body IB-LBM stepper.

    ``substep_count`` splits each macro ``step_size`` passed to
    :meth:`PreparedIBLatticeBoltzmannRigidStepper.step` into equal coupled
    substeps of duration ``step_size / substep_count`` matching
    ``dynamics.scaling.time_step``.
    """

    dynamics: PreparedLatticeBoltzmannDynamics
    ib_forcing: ImmersedBoundaryForcingPlan
    rigid_markers: PreparedRigidMarkerMap
    bodies: PreparedRigidBodySet
    fluid_density: float = eqx.field(static=True)
    substep_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        dynamics: PreparedLatticeBoltzmannDynamics,
        ib_forcing: ImmersedBoundaryForcingPlan,
        rigid_markers: PreparedRigidMarkerMap,
        bodies: PreparedRigidBodySet,
        /,
        *,
        fluid_density: float | None = None,
        substep_count: int = 1,
        plan_id: str | None = None,
    ) -> None:
        _validate_ib_lbm_composition(dynamics, ib_forcing, rigid_markers, bodies)
        density_value = _validate_fluid_density(fluid_density, dynamics)
        if (
            isinstance(substep_count, bool)
            or not isinstance(substep_count, int)
            or substep_count < 1
        ):
            raise ValueError("substep_count must be a positive integer.")
        generated = canonical_fingerprint(
            {
                "kind": "ib-lbm-rigid-step-plan",
                "dynamics": dynamics.prepared_id,
                "ib_forcing": ib_forcing.plan_id,
                "rigid_markers": rigid_markers.prepared_id,
                "bodies": bodies.prepared_id,
                "fluid_density": density_value,
                "substep_count": substep_count,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.dynamics = dynamics
        self.ib_forcing = ib_forcing
        self.rigid_markers = rigid_markers
        self.bodies = bodies
        self.fluid_density = density_value
        self.substep_count = substep_count
        self.plan_id = identifier

    def prepare(self, /) -> PreparedIBLatticeBoltzmannRigidStepper:
        return PreparedIBLatticeBoltzmannRigidStepper(self)


@final
class PreparedIBLatticeBoltzmannRigidStepper(StrictModule, NonTrainableState):
    """Prepared pure-JAX two-way rigid-body IB-LBM stepper."""

    plan: IBLatticeBoltzmannRigidStepPlan
    dynamics: PreparedLatticeBoltzmannDynamics
    ib_forcing: ImmersedBoundaryForcingPlan
    rigid_markers: PreparedRigidMarkerMap
    bodies: PreparedRigidBodySet
    fluid_density: float = eqx.field(static=True)
    substep_count: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: IBLatticeBoltzmannRigidStepPlan, /) -> None:
        self.plan = plan
        self.dynamics = plan.dynamics
        self.ib_forcing = plan.ib_forcing
        self.rigid_markers = plan.rigid_markers
        self.bodies = plan.bodies
        self.fluid_density = plan.fluid_density
        self.substep_count = plan.substep_count
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-ib-lbm-rigid-stepper",
                "plan": plan.plan_id,
            }
        )

    def _validate_state(
        self, state: IBLatticeBoltzmannRigidState, /
    ) -> tuple[Array, RigidBodyKinematics]:
        populations = self.dynamics.discretization.validate_populations(state.populations)
        kinematics = state.body_kinematics
        capacity = self.bodies.capacity
        dimension = self.bodies.ambient_dimension
        if (
            kinematics.position.shape != (capacity, dimension)
            or kinematics.velocity.shape != (capacity, dimension)
            or kinematics.orientation.shape
            != (capacity, self.bodies.orientation_dimension)
            or kinematics.angular_velocity.shape
            != (capacity, self.bodies.angular_dimension)
        ):
            raise ValueError(
                "body_kinematics shapes do not match the prepared rigid-body set."
            )
        if state.time.shape != () or state.step_index.shape != ():
            raise ValueError("state.time and state.step_index must be scalar arrays.")
        return populations, kinematics

    def _resolve_fluid_mask(self, fluid_mask: ArrayLike | None, /) -> Array:
        if fluid_mask is None:
            return self.dynamics.boundary.geometry.fluid_mask
        mask = jnp.asarray(fluid_mask, dtype=jnp.bool_)
        if mask.shape != self.dynamics.discretization.grid.shape:
            raise ValueError("fluid_mask must match the LBM grid shape.")
        return mask

    def _single_substep(
        self,
        populations: Array,
        body_kinematics: RigidBodyKinematics,
        current_time: Array,
        step_index: Array,
        runtime_parameters: LatticeBoltzmannRuntimeParameters,
        background_acceleration: Array,
        pre_parameters: LatticeBoltzmannRuntimeParameters,
        sub_dt: Array,
        safe_sub_dt: Array,
        external_load: RigidBodyLoad | None,
        active_fluid_mask: Array,
        /,
    ) -> tuple[
        Array,
        RigidBodyKinematics,
        ImmersedBoundaryForcingResult,
        RigidBodyLoad,
        RigidBodyLoad,
        LatticeBoltzmannWallLedger | None,
        Array,
        Array,
        Array,
    ]:
        dtype = populations.dtype
        body_dtype = body_kinematics.position.dtype

        pre_macro = self.dynamics.macroscopic_state(
            current_time.astype(dtype), populations, pre_parameters
        )
        rho = pre_macro.density
        velocity = pre_macro.velocity

        marker_kinematics = self.rigid_markers.evaluate(body_kinematics)
        active_markers = self.rigid_markers.markers.active_indices
        marker_positions = marker_kinematics.position[active_markers]
        marker_velocities = marker_kinematics.velocity[active_markers]
        marker_measures = self.rigid_markers.markers.material_measure.weights[
            active_markers
        ]

        ib_result = self.ib_forcing.apply(
            velocity,
            rho,
            marker_positions,
            marker_velocities,
            marker_measures,
            safe_sub_dt.astype(dtype),
            fluid_mask=active_fluid_mask,
            body_indices=self.rigid_markers.active_owner,
            body_centers=body_kinematics.position,
        )

        zero_lbm = jnp.asarray(0.0, dtype=dtype)
        safe_rho = jnp.where(
            active_fluid_mask & (rho > zero_lbm),
            rho,
            jnp.asarray(self.fluid_density, dtype=dtype),
        )
        ib_acceleration = jnp.where(
            active_fluid_mask[..., None],
            ib_result.force_density / safe_rho[..., None],
            zero_lbm,
        )
        step_parameters = _with_force_parameters(
            runtime_parameters,
            background_acceleration + ib_acceleration,
        )
        lbm_result = self.dynamics.step_detailed(
            step_index,
            current_time.astype(dtype),
            populations,
            sub_dt.astype(dtype),
            step_parameters,
        )

        hydro_load = self.bodies.load(
            ib_result.ledger.body_force,
            ib_result.ledger.body_torque,
        )
        total_load = (
            hydro_load
            if external_load is None
            else RigidBodyLoad(
                hydro_load.force + external_load.force,
                hydro_load.torque + external_load.torque,
            )
        )
        body_step = rigid_body_kick_drift_kick(
            self.bodies,
            body_kinematics,
            total_load,
            current_time.astype(body_dtype),
            safe_sub_dt.astype(body_dtype),
            _constant_rigid_load,
            total_load,
        )
        body_successful = body_step.successful & tree_allfinite(total_load)
        lbm_successful = lbm_result.successful
        ib_successful = ib_result.evidence.successful
        return (
            lbm_result.accepted_state,
            body_step.kinematics,
            ib_result,
            total_load,
            hydro_load,
            lbm_result.wall_ledger,
            lbm_successful,
            body_successful,
            ib_successful,
        )

    def _run_remaining_substeps(
        self,
        init_carry: _SubstepCarry,
        initial_step_index: Array,
        runtime_parameters: LatticeBoltzmannRuntimeParameters,
        background_acceleration: Array,
        pre_parameters: LatticeBoltzmannRuntimeParameters,
        sub_dt: Array,
        safe_sub_dt: Array,
        sub_dt_time: Array,
        external_load: RigidBodyLoad | None,
        active_fluid_mask: Array,
        /,
    ) -> _SubstepCarry:
        def loop_body(index: int, carry: _SubstepCarry) -> _SubstepCarry:
            (
                pops_,
                kin_,
                time_,
                ib_prev,
                tot_f_,
                tot_t_,
                hyd_f_,
                hyd_t_,
                ledger_,
                lbm_ok_,
                body_ok_,
                ib_ok_,
            ) = carry
            sub_step_index = initial_step_index + jnp.asarray(
                index, dtype=initial_step_index.dtype
            )
            (
                cand_pops,
                cand_kin,
                cand_ib,
                sub_total,
                sub_hydro,
                sub_ledger,
                sub_lbm_ok,
                sub_body_ok,
                sub_ib_ok,
            ) = self._single_substep(
                pops_,
                kin_,
                time_,
                sub_step_index,
                runtime_parameters,
                background_acceleration,
                pre_parameters,
                sub_dt,
                safe_sub_dt,
                external_load,
                active_fluid_mask,
            )
            next_lbm_ok = lbm_ok_ & sub_lbm_ok
            next_body_ok = body_ok_ & sub_body_ok
            next_ib_ok = ib_ok_ & sub_ib_ok
            sub_ok = next_lbm_ok & next_body_ok & next_ib_ok
            carried_pops = jnp.where(sub_ok, cand_pops, pops_)
            carried_kin = jax.tree.map(
                lambda cand, orig: jnp.where(sub_ok, cand, orig), cand_kin, kin_
            )
            carried_ib = jax.tree.map(
                lambda cand, orig: jnp.where(sub_ok, cand, orig), cand_ib, ib_prev
            )
            return (
                carried_pops,
                carried_kin,
                time_ + sub_dt_time,
                carried_ib,
                jnp.where(sub_ok, tot_f_ + sub_total.force, tot_f_),
                jnp.where(sub_ok, tot_t_ + sub_total.torque, tot_t_),
                jnp.where(sub_ok, hyd_f_ + sub_hydro.force, hyd_f_),
                jnp.where(sub_ok, hyd_t_ + sub_hydro.torque, hyd_t_),
                _accumulate_wall_ledger(ledger_, sub_ledger, sub_ok),
                next_lbm_ok,
                next_body_ok,
                next_ib_ok,
            )

        return jax.lax.fori_loop(1, self.substep_count, loop_body, init_carry)

    def _run_substeps(
        self,
        populations: Array,
        body_kinematics: RigidBodyKinematics,
        initial_time: Array,
        initial_step_index: Array,
        runtime_parameters: LatticeBoltzmannRuntimeParameters,
        background_acceleration: Array,
        pre_parameters: LatticeBoltzmannRuntimeParameters,
        sub_dt: Array,
        safe_sub_dt: Array,
        external_load: RigidBodyLoad | None,
        active_fluid_mask: Array,
        /,
    ) -> _SubstepResult:
        body_dtype = body_kinematics.position.dtype
        sub_dt_time = safe_sub_dt.astype(initial_time.dtype)
        first = self._single_substep(
            populations,
            body_kinematics,
            initial_time,
            initial_step_index,
            runtime_parameters,
            background_acceleration,
            pre_parameters,
            sub_dt,
            safe_sub_dt,
            external_load,
            active_fluid_mask,
        )
        if self.substep_count == 1:
            return first

        init_carry = _build_initial_substep_carry(
            populations,
            body_kinematics,
            initial_time,
            sub_dt_time,
            safe_sub_dt,
            *first,
        )
        (
            next_populations,
            next_kinematics,
            _end_time,
            ib_result,
            tot_f_sum,
            tot_t_sum,
            hyd_f_sum,
            hyd_t_sum,
            ledger_sum,
            lbm_ok,
            body_ok,
            ib_ok,
        ) = self._run_remaining_substeps(
            init_carry,
            initial_step_index,
            runtime_parameters,
            background_acceleration,
            pre_parameters,
            sub_dt,
            safe_sub_dt,
            sub_dt_time,
            external_load,
            active_fluid_mask,
        )
        divisor_body = jnp.asarray(float(self.substep_count), dtype=body_dtype)
        averaged_total = RigidBodyLoad(tot_f_sum / divisor_body, tot_t_sum / divisor_body)
        averaged_hydro = RigidBodyLoad(hyd_f_sum / divisor_body, hyd_t_sum / divisor_body)
        macro_dt = safe_sub_dt * jnp.asarray(
            float(self.substep_count), dtype=safe_sub_dt.dtype
        )
        wall_ledger = _finalize_wall_ledger(
            ledger_sum, macro_dt, lbm_ok & body_ok & ib_ok
        )
        return (
            next_populations,
            next_kinematics,
            ib_result,
            averaged_total,
            averaged_hydro,
            wall_ledger,
            lbm_ok,
            body_ok,
            ib_ok,
        )

    @checked
    def step(
        self,
        state: IBLatticeBoltzmannRigidState,
        runtime_parameters: LatticeBoltzmannRuntimeParameters,
        step_size: ArrayLike,
        /,
        *,
        external_body_load: RigidBodyLoad | None = None,
        fluid_mask: ArrayLike | None = None,
    ) -> IBLatticeBoltzmannRigidStepResult:
        """Advance coupled IB-LBM fluid and rigid bodies by one macro step."""
        populations, body_kinematics = self._validate_state(state)
        dtype = populations.dtype
        grid_shape = self.dynamics.discretization.grid.shape
        dimension = self.dynamics.discretization.velocity_set.dimension
        active_fluid_mask = self._resolve_fluid_mask(fluid_mask)

        dt = jnp.asarray(step_size, dtype=dtype)
        if dt.shape != ():
            raise ValueError("step_size must be a scalar.")
        dt_valid = jnp.isfinite(dt) & (dt > jnp.asarray(0.0, dtype=dtype))
        substep_divisor = jnp.asarray(float(self.substep_count), dtype=dtype)
        sub_dt = dt / substep_divisor
        expected_sub_dt = self.dynamics.scaling.time_step.astype(dtype)
        safe_sub_dt = jnp.where(dt_valid, sub_dt, expected_sub_dt)

        background_acceleration = _background_acceleration(
            runtime_parameters, grid_shape, dimension, dtype
        )
        pre_parameters = _with_force_parameters(
            runtime_parameters, background_acceleration
        )
        external_load = (
            None
            if external_body_load is None
            else self.bodies.load(external_body_load.force, external_body_load.torque)
        )
        (
            next_populations,
            next_kinematics,
            ib_result,
            averaged_load,
            averaged_hydro,
            wall_ledger,
            lbm_successful,
            body_successful,
            ib_successful,
        ) = self._run_substeps(
            populations,
            body_kinematics,
            state.time,
            state.step_index,
            runtime_parameters,
            background_acceleration,
            pre_parameters,
            sub_dt,
            safe_sub_dt,
            external_load,
            active_fluid_mask,
        )
        successful = dt_valid & lbm_successful & body_successful & ib_successful
        candidate_state = IBLatticeBoltzmannRigidState(
            populations=next_populations,
            body_kinematics=next_kinematics,
            time=state.time + dt.astype(state.time.dtype),
            step_index=state.step_index
            + jnp.asarray(self.substep_count, dtype=state.step_index.dtype),
        )
        accepted_state = jax.tree.map(
            lambda candidate, original: jnp.where(successful, candidate, original),
            candidate_state,
            state,
        )
        zero_f = jnp.zeros_like(averaged_load.force)
        zero_t = jnp.zeros_like(averaged_load.torque)
        accepted_load = RigidBodyLoad(
            jnp.where(successful, averaged_load.force, zero_f),
            jnp.where(successful, averaged_load.torque, zero_t),
        )
        accepted_hydro = RigidBodyLoad(
            jnp.where(successful, averaged_hydro.force, zero_f),
            jnp.where(successful, averaged_hydro.torque, zero_t),
        )
        macro_dt = safe_sub_dt * substep_divisor
        accepted_ledger = _finalize_wall_ledger(wall_ledger, macro_dt, successful)
        post_macro = self.dynamics.macroscopic_state(
            accepted_state.time.astype(dtype),
            accepted_state.populations,
            pre_parameters,
        )
        return IBLatticeBoltzmannRigidStepResult(
            state=accepted_state,
            macroscopic=post_macro,
            ib_result=ib_result,
            body_load=accepted_load,
            hydrodynamic_load=accepted_hydro,
            wall_ledger=accepted_ledger,
            lbm_successful=lbm_successful,
            body_successful=body_successful,
            successful=successful,
        )

    @checked
    def rollout(
        self,
        initial_state: IBLatticeBoltzmannRigidState,
        runtime_parameters: LatticeBoltzmannRuntimeParameters,
        step_size: ArrayLike,
        num_steps: int,
        /,
        *,
        external_body_load: RigidBodyLoad | None = None,
        fluid_mask: ArrayLike | None = None,
    ) -> IBLatticeBoltzmannRigidRolloutResult:
        """Advance coupled IB-LBM state over ``num_steps`` using ``jax.lax.scan``."""
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")
        populations, _ = self._validate_state(initial_state)
        dtype = populations.dtype
        grid_shape = self.dynamics.discretization.grid.shape
        dimension = self.dynamics.discretization.velocity_set.dimension
        dt = jnp.asarray(step_size, dtype=dtype)
        if dt.shape != ():
            raise ValueError("step_size must be a scalar.")
        active_fluid_mask = self._resolve_fluid_mask(fluid_mask)
        background_acceleration = _background_acceleration(
            runtime_parameters, grid_shape, dimension, dtype
        )
        pre_parameters = _with_force_parameters(
            runtime_parameters, background_acceleration
        )

        def scan_step(
            carry: tuple[IBLatticeBoltzmannRigidState, Array],
            _: None,
        ) -> tuple[
            tuple[IBLatticeBoltzmannRigidState, Array],
            tuple[Array, Array, Array, Array, Array, Array, Array, Array],
        ]:
            current_state, active_ok = carry
            step_result = self.step(
                current_state,
                runtime_parameters,
                dt,
                external_body_load=external_body_load,
                fluid_mask=active_fluid_mask,
            )
            next_ok = active_ok & step_result.successful
            next_state = jax.tree.map(
                lambda candidate, original: jnp.where(next_ok, candidate, original),
                step_result.state,
                current_state,
            )
            hydro_f = jnp.where(
                next_ok,
                step_result.hydrodynamic_load.force,
                jnp.zeros_like(step_result.hydrodynamic_load.force),
            )
            hydro_t = jnp.where(
                next_ok,
                step_result.hydrodynamic_load.torque,
                jnp.zeros_like(step_result.hydrodynamic_load.torque),
            )
            record = (
                next_state.body_kinematics.position,
                next_state.body_kinematics.velocity,
                next_state.body_kinematics.orientation,
                next_state.body_kinematics.angular_velocity,
                hydro_f,
                hydro_t,
                next_state.time,
                next_ok,
            )
            return (next_state, next_ok), record

        (
            (final_state, all_successful),
            (
                positions,
                velocities,
                orientations,
                angular_velocities,
                hydro_forces,
                hydro_torques,
                times,
                step_successful,
            ),
        ) = jax.lax.scan(
            scan_step,
            (initial_state, jnp.asarray(True, dtype=jnp.bool_)),
            None,
            length=num_steps,
        )
        final_macroscopic = self.dynamics.macroscopic_state(
            final_state.time.astype(dtype),
            final_state.populations,
            pre_parameters,
        )
        return IBLatticeBoltzmannRigidRolloutResult(
            final_state=final_state,
            final_macroscopic=final_macroscopic,
            body_positions=positions,
            body_velocities=velocities,
            body_orientations=orientations,
            body_angular_velocities=angular_velocities,
            hydrodynamic_forces=hydro_forces,
            hydrodynamic_torques=hydro_torques,
            times=times,
            step_successful=step_successful,
            successful=all_successful,
        )


__all__ = [
    "ib_lbm_acceleration",
    "IBLatticeBoltzmannRigidRolloutResult",
    "IBLatticeBoltzmannRigidState",
    "IBLatticeBoltzmannRigidStepPlan",
    "IBLatticeBoltzmannRigidStepResult",
    "PreparedIBLatticeBoltzmannRigidStepper",
]
