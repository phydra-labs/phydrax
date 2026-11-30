#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Confined magnetic helical microrobot in pulsatile Womersley flow with shape grad."""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.applications.contact import ImplicitConfinementContactPlan
from phydrax.applications.microrobotics import (
    analyze_step_out,
    make_womersley_background_velocity,
    MicrorobotBodySpec,
    MicrorobotCommand,
    MicrorobotEnvironmentSpec,
    MicrorobotSimulationPlan,
    MicrorobotState,
    PreparedMicrorobotStepper,
    StepOutAnalysis,
)
from phydrax.discretization.contact import (
    ContinuousSupportConfinementWitnessPlan,
    VesselConfinementGeometry,
)
from phydrax.discretization.particle import (
    RigidBodyKinematics,
    RigidImplicitResistanceStepPlan,
)
from phydrax.electromagnetics import (
    PermanentMagnetResponsePlan,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
)
from phydrax.equations import (
    WomersleyVelocityParameters,
    WomersleyVelocityProfilePlan,
)
from phydrax.geometry import (
    CompiledGeometry,
    HelicalScrew,
    ParameterId,
    SurfaceQuadraturePlan,
    VesselLumen,
)
from phydrax.materials import MaterialConstant, MaterialRecord, PropertyValidityRange
from phydrax.solver import MRSHydrodynamicResistancePlan
from phydrax.units import KELVIN, KILOGRAM_PER_CUBIC_METER, PASCAL_SECOND


def _make_material(
    material_id: str,
    density_kg_m3: float,
    *,
    viscosity_pa_s: float | None = None,
    validity: PropertyValidityRange | None = None,
) -> MaterialRecord:
    properties: dict[str, MaterialConstant] = {
        "density": MaterialConstant(
            density_kg_m3,
            KILOGRAM_PER_CUBIC_METER,
            source_id=f"{material_id}-density",
        )
    }
    if viscosity_pa_s is not None:
        properties["dynamic_viscosity"] = MaterialConstant(
            viscosity_pa_s,
            PASCAL_SECOND,
            source_id=f"{material_id}-viscosity",
        )
    return MaterialRecord.create(
        material_id,
        "2026.1",
        {"bulk": 1.0},
        source_ids=(f"{material_id}-spec",),
        properties=properties,
        validity=validity,
    )


def _build_helical_steppers(
    *,
    viscosity_pa_s: float,
    field_amplitude_t: float,
    target_step_out_hz: float,
) -> tuple[
    CompiledGeometry,
    PreparedMicrorobotStepper,
    PreparedMicrorobotStepper,
    StepOutAnalysis,
]:
    dtype = jnp.float64
    screw = HelicalScrew(
        radius=3.5e-5,
        length=1.8e-4,
        normalized_wavenumber=1.2,
        modulation=0.25,
        starts=3,
        center=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0, 0.0),
        feature_id="helical_swimmer",
    ).compile()
    vessel = VesselLumen(
        "straight-cylinder",
        radius=2.0e-4,
        length=4.0e-3,
        axis=(1.0, 0.0, 0.0),
        center=(0.0, 0.0, 0.0),
    ).compile()

    body_material = _make_material("ndfeb-resin", 5200.0)
    fluid_material = _make_material(
        "blood-analog",
        1050.0,
        viscosity_pa_s=viscosity_pa_s,
        validity=PropertyValidityRange(
            {"temperature": (280.0, 330.0, KELVIN)},
            source_id="blood-analog-range",
            exceedance="refuse",
        ),
    )

    waveform = UniformWaveformMagneticFieldProvider("rotating", axis=(1.0, 0.0, 0.0))
    b_init = waveform.evaluate(
        jnp.zeros((1, 3), dtype=dtype),
        UniformWaveformState(
            amplitude_t=jnp.asarray(field_amplitude_t, dtype=dtype),
            phase_rad=jnp.asarray(0.0, dtype=dtype),
            frequency_hz=jnp.asarray(0.0, dtype=dtype),
        ),
        jnp.asarray(0.0, dtype=dtype),
    ).field_t[0]
    b_unit = b_init / jnp.linalg.norm(b_init)

    surface_disc = SurfaceQuadraturePlan(
        4.0e-5,
        mode="parametric-rings",
        contact_group_count=8,
    ).prepare(screw)
    hydro = MRSHydrodynamicResistancePlan(screw, surface_disc, viscosity=viscosity_pa_s)
    res0 = hydro.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=dtype))

    # Calibrate dipole moment so analytical step-out lies at target_step_out_hz.
    r_tt = res0.resistance_6x6[:3, :3]
    r_tr = res0.resistance_6x6[:3, 3:]
    r_rr = res0.resistance_6x6[3:, 3:]
    schur_xx = float(np.asarray((r_rr - r_tr.T @ jnp.linalg.solve(r_tt, r_tr))[0, 0]))
    moment_mag = (2.0 * math.pi * target_step_out_hz * schur_xx) / field_amplitude_t
    mag_response = PermanentMagnetResponsePlan(moment_body_a_m2=moment_mag * b_unit)

    step_out = analyze_step_out(
        res0.resistance_6x6,
        mag_response,
        field_amplitude_t,
        spin_axis=(1.0, 0.0, 0.0),
    )

    womersley_plan = WomersleyVelocityProfilePlan(3, 0)
    womersley_params = WomersleyVelocityParameters(
        jnp.zeros((3,), dtype=dtype),
        2.0e-4,
        2.0 * math.pi * 1.0,
        1.5,
        5.0e-5,
    )
    womersley_fn = make_womersley_background_velocity(womersley_plan, womersley_params)

    body_spec = MicrorobotBodySpec(screw, body_material, mag_response)
    environment = MicrorobotEnvironmentSpec(
        fluid_material,
        vessel=vessel,
        background_velocity_fn=womersley_fn,
    )
    witness = ContinuousSupportConfinementWitnessPlan(
        screw,
        surface_disc,
        VesselConfinementGeometry(vessel),
        margin_m=0.0,
        activation_distance_m=2.0e-6,
    )
    confinement = ImplicitConfinementContactPlan(
        witness,
        law="inelastic-cone",
        position_projection_passes=2,
        pgs_iterations=12,
    )
    stepper = MicrorobotSimulationPlan(
        body_spec,
        environment,
        hydro,
        waveform,
        rigid_stepper=RigidImplicitResistanceStepPlan(body_spec.bodies),
        confinement_contact=confinement,
        surface_spacing_m=4.0e-5,
    ).prepare()
    # Live shape differentiation uses the exact overdamped Stokes stepper.
    grad_stepper = MicrorobotSimulationPlan(
        body_spec,
        environment,
        hydro,
        waveform,
        rigid_stepper=RigidImplicitResistanceStepPlan(
            body_spec.bodies, regime="overdamped"
        ),
        surface_spacing_m=4.0e-5,
    ).prepare()
    return screw, stepper, grad_stepper, step_out


def _compute_shape_gradient_nu(
    screw: CompiledGeometry,
    grad_stepper: PreparedMicrorobotStepper,
    command: MicrorobotCommand,
    *,
    dt_s: float,
    grad_steps: int,
) -> tuple[float, float]:
    dtype = jnp.float64
    nu_param_id = ParameterId("helical_swimmer", "normalized_wavenumber")
    # Start off-axis by y = 8e-5 m (> screw outer radius 4.4e-5 m) so every
    # quadrature point stays strictly off the tube centerline (r > 0) and
    # strictly inside the vessel lumen (clearance > 7.5e-5 m).
    grad_init_state = grad_stepper.initial_state(position=(0.0, 8.0e-5, 0.0))
    total_time = float(grad_steps) * dt_s

    def mean_swim_speed_vs_nu(nu_val: Array) -> Array:
        live_screw = screw.with_parameters({nu_param_id: nu_val})
        traj = grad_stepper.rollout(
            grad_init_state,
            command,
            dt_s,
            grad_steps,
            checkpointed=True,
            checkpoint_block_size=3,
            body_geometry=live_screw,
        )
        return (
            traj.final_state.kinematics.position[0, 0]
            - grad_init_state.kinematics.position[0, 0]
        ) / jnp.asarray(total_time, dtype=dtype)

    nu0 = jnp.asarray(1.2, dtype=dtype)
    swim_speed_center, grad_ad_arr = jax.jit(jax.value_and_grad(mean_swim_speed_vs_nu))(
        nu0
    )
    return float(np.asarray(swim_speed_center)), float(np.asarray(grad_ad_arr))


def main() -> None:
    """Run confined Womersley swimming rollout, validity audit, and d(speed)/d(nu)."""
    dtype = jnp.float64
    field_amplitude_t = 0.01
    screw, stepper, grad_stepper, step_out = _build_helical_steppers(
        viscosity_pa_s=1.0e-2,
        field_amplitude_t=field_amplitude_t,
        target_step_out_hz=10.0,
    )

    dt_s = 4.0e-3
    rollout_steps = 10
    drive_hz = 4.0
    command = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(field_amplitude_t, dtype=dtype),
        field_frequency_hz=jnp.asarray(drive_hz, dtype=dtype),
    )

    near_wall_state = MicrorobotState(
        jnp.asarray(0.0, dtype=dtype),
        RigidBodyKinematics(
            jnp.asarray([[0.0, 1.3e-4, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
            jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
        ),
    )
    rollout = jax.jit(lambda st: stepper.rollout(st, command, dt_s, rollout_steps))(
        near_wall_state
    )
    diagnostics = rollout.validity.to_diagnostics()
    swim_speed_val, grad_ad = _compute_shape_gradient_nu(
        screw, grad_stepper, command, dt_s=dt_s, grad_steps=6
    )

    summary = {
        "confined_rollout": {
            "all_within_regime": bool(np.asarray(rollout.validity.all_within_regime)),
            "diagnostic_messages": [diag.message for diag in diagnostics],
            "drive_frequency_hz": drive_hz,
            "max_phase_error_rad": float(np.asarray(jnp.max(rollout.phase_errors_rad))),
            "mean_axial_velocity_m_s": float(
                np.asarray(jnp.mean(rollout.velocities[:, 0]))
            ),
            "min_wall_gap_m": float(np.asarray(jnp.min(rollout.min_gaps_m))),
            "step_out_frequency_hz": float(np.asarray(step_out.step_out_frequency_hz)),
            "steps": rollout_steps,
        },
        "shape_gradient_nu": {
            "d_swim_speed_d_nu": grad_ad,
            "mean_swim_speed_m_s": swim_speed_val,
            "nu0": 1.2,
        },
        "stepper_id": stepper.stepper_id,
    }
    print(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
