"""Drop a native capsule bar onto a plane and inspect its contact evidence.

A horizontal capsule on a vertical prismatic joint falls 5 mm under gravity
onto a static plane with the native position-level inelastic Coulomb
hard-contact law. Each step reports its status, covered time, the two capsule
endpoint supports, capacity watermarks, and the mechanical-energy ledger
(including the explicit inelastic correction loss), followed by offline initial
model-health and rollout-health summaries. Any refused step raises instead of
being hidden.
"""

import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from phydrax import DimensionalScaleContract
from phydrax.applications.contact import (
    ArticulatedActuationMode,
    ArticulatedContactCertificatePolicy,
    ArticulatedContactStepPolicy,
    ArticulatedContactStepResult,
    ContactConeSolverPlan,
)
from phydrax.applications.robotics import (
    analyze_rollout_health,
    ArticulatedPlantState,
    ArticulatedPlantStepEvidence,
    diagnose_initial_model_health,
    InitialModelHealthReport,
    lower_native_robot_tree,
    NativeArticulatedPlantPlan,
    NativeRobotModel,
    NativeTreeJoint,
    prepare_articulated_plant,
    RobotCollisionGeometryPlan,
    RobotContactMaterialTable,
    RobotFramePlan,
    RobotNameIDMap,
    RolloutHealthReport,
)
from phydrax.discretization.contact import (
    AdmissiblePathPlan,
    ArticulatedPrimitiveKind,
    ContactCapacityWatermarks,
)
from phydrax.discretization.particle import (
    ReducedSemiImplicitVelocityEulerStepPolicy,
)
from phydrax.dynamics import PlantStepContext, PlantStepResult


GAP = 1.0e-9
STEP = 0.005
RADIUS = 0.05
ACTIVATION_DISTANCE = 0.02


def _finite_or_none(value: object, /) -> float | None:
    number = float(np.asarray(value, dtype=np.float64))
    return number if math.isfinite(number) else None


def _watermarks_summary(
    watermarks: ContactCapacityWatermarks | None, /
) -> dict[str, object] | None:
    if watermarks is None:
        return None
    return {
        "requested_per_kind": np.asarray(
            watermarks.requested_per_kind, dtype=np.int32
        ).tolist(),
        "allocated_per_kind": list(watermarks.allocated_per_kind),
        "maximum_utilization": _finite_or_none(watermarks.maximum_utilization),
        "peak_traversal_visits": int(
            np.asarray(watermarks.peak_traversal_visits, dtype=np.int32)
        ),
        "any_overflow": bool(np.asarray(watermarks.any_overflow, dtype=np.bool_)),
        "traversal_exhausted": bool(
            np.asarray(watermarks.traversal_exhausted, dtype=np.bool_)
        ),
    }


def _initial_health_summary(report: InitialModelHealthReport, /) -> dict[str, object]:
    return {
        "healthy": bool(np.asarray(report.healthy, dtype=np.bool_)),
        "initial_admissible": bool(np.asarray(report.initial_admissible, dtype=np.bool_)),
        "minimum_contact_gap": _finite_or_none(report.minimum_contact_gap),
        "minimum_stop_gap": _finite_or_none(report.minimum_stop_gap),
        "mass_ratio": _finite_or_none(report.mass_ratio),
        "maximum_inertia_aspect": _finite_or_none(report.maximum_inertia_aspect),
        "initial_contact_utilization": _finite_or_none(
            report.initial_contact_utilization
        ),
        "warnings": list(report.warnings),
    }


def _rollout_health_summary(report: RolloutHealthReport, /) -> dict[str, object]:
    return {
        "healthy": bool(np.asarray(report.healthy, dtype=np.bool_)),
        "step_count": report.step_count,
        "accepted_rate": _finite_or_none(report.accepted_rate),
        "rollback_rate": _finite_or_none(report.rollback_rate),
        "maximum_penetration": _finite_or_none(report.maximum_penetration),
        "penetration_over_half_extent": _finite_or_none(
            report.penetration_over_half_extent
        ),
        "travel_over_margin": _finite_or_none(report.travel_over_margin),
        "maximum_capacity_utilization": _finite_or_none(
            report.maximum_capacity_utilization
        ),
        "maximum_momentum_residual_energy": _finite_or_none(
            report.maximum_momentum_residual_energy
        ),
        "cumulative_energy_surplus": _finite_or_none(report.cumulative_energy_surplus),
        "cumulative_positive_contact_work": _finite_or_none(
            report.cumulative_positive_contact_work
        ),
        "maximum_velocity_burst_ratio": _finite_or_none(
            report.maximum_velocity_burst_ratio
        ),
        "frozen_frame_detected": bool(
            np.asarray(report.frozen_frame_detected, dtype=np.bool_)
        ),
        "status_histogram": {str(code): count for code, count in report.status_histogram},
        "warnings": list(report.warnings),
    }


def build_model() -> NativeRobotModel:
    bodies = RobotNameIDMap(("bar", "base"))
    bar, _ = bodies.ids
    collision = RobotCollisionGeometryPlan(
        RobotNameIDMap(("rod",)),
        (ArticulatedPrimitiveKind.CAPSULE,),
        np.asarray([bar], dtype=np.int64),
        np.asarray([[-0.4, 0.0, 0.0]]),
        np.asarray([[0.4, 0.0, 0.0]]),
        np.asarray([RADIUS]),
        np.asarray([1], dtype=np.int64),
        materials=RobotContactMaterialTable(
            np.asarray([[1, 1]], dtype=np.int64), np.asarray([0.8]), np.asarray([0.6])
        ),
        plane_names=RobotNameIDMap(("floor",)),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]]),
        plane_offsets=np.asarray([0.0]),
        plane_material_ids=np.asarray([1], dtype=np.int64),
    )
    return lower_native_robot_tree(
        "capsule-bar",
        bodies,
        np.asarray([2.0, 10.0]),
        np.stack((np.diag([0.01, 0.1, 0.1]), 0.1 * np.eye(3))),
        np.asarray([[0.0, 0.0, RADIUS], [0.0, 0.0, -1.0]]),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (2, 1)),
        "base",
        (NativeTreeJoint("lift", "prismatic", "base", "bar", axis=(0.0, 0.0, 1.0)),),
        DimensionalScaleContract.si(),
        RobotFramePlan(
            RobotNameIDMap(("bar_frame",)),
            np.asarray([bar], dtype=np.int64),
            np.zeros((1, 3)),
            np.asarray([[1.0, 0.0, 0.0, 0.0]]),
        ),
        collision=collision,
    )


def build_policy() -> ArticulatedContactStepPolicy:
    certificate = ArticulatedContactCertificatePolicy(
        contact_reference_velocity=1.0,
        hinge_reference_velocity=1.0,
        prismatic_reference_velocity=1.0,
        contact_impulse_tolerance=1.0e-9,
        hinge_impulse_tolerance=1.0e-9,
        prismatic_impulse_tolerance=1.0e-9,
        contact_gap_tolerance=GAP,
        hinge_gap_tolerance=GAP,
        prismatic_gap_tolerance=GAP,
        slip_speed_tolerance=1.0e-9,
        complementarity_work_tolerance=1.0e-8,
        friction_work_tolerance=1.0e-8,
        contact_work_tolerance=1.0e-8,
        contact_energy_tolerance=1.0e-8,
        ledger_tolerance=1.0e-8,
        energy_surplus_tolerance=1.0e-8,
        momentum_energy_tolerance=1.0e-14,
        discretization_energy_budget=1.0,
    )
    return ArticulatedContactStepPolicy(
        certificate,
        AdmissiblePathPlan(GAP),
        cone_solver=ContactConeSolverPlan(
            maximum_iterations=2000,
            absolute_tolerance=1.0e-14,
            relative_tolerance=1.0e-13,
        ),
        smooth=ReducedSemiImplicitVelocityEulerStepPolicy(
            maximum_step_size=1.0, absolute_energy_tolerance=1.0
        ),
        root_absolute_tolerance=1.0e-13,
        root_relative_tolerance=1.0e-12,
    )


def main() -> None:
    plan = NativeArticulatedPlantPlan(
        build_policy(),
        gravity=jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64),
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        activation_distance=ACTIVATION_DISTANCE,
        # Device LBVH route with explicit budgets: one capsule-plane pair has
        # two endpoint witness rows; traversal work is bounded by 256 visits.
        search_backend="lbvh",
        route_capacities=(0, 0, 0, 0, 0, 2),
        maximum_traversal_visits=256,
        initial_lifted_configuration=[0.005],
    )
    plant = prepare_articulated_plant(build_model(), plan)
    parameters = plant.bind_parameters()
    reset = plant.reset(jax.random.key(0), parameters)
    if not bool(reset.successful):
        raise RuntimeError(f"reset refused with status {int(reset.status)}")
    initial_health = diagnose_initial_model_health(plant, reset.accepted_state)
    state = reset.accepted_state
    records: list[dict[str, object]] = []
    step_results: list[PlantStepResult] = []
    for _ in range(12):
        context = PlantStepContext(state.time, state.time + STEP, state.step_index)
        # The plant's compiled step body is reused by every repeated step.
        result = plant.step(context, state, None, parameters)
        step_results.append(result)
        plant_evidence = result.evidence
        if not isinstance(plant_evidence, ArticulatedPlantStepEvidence):
            raise TypeError("Expected ArticulatedPlantStepEvidence.")
        evidence = plant_evidence.step
        if not isinstance(evidence, ArticulatedContactStepResult):
            raise TypeError("Expected certified ArticulatedContactStepResult.")
        if not bool(result.successful):
            raise RuntimeError(
                f"step {int(state.step_index)} refused with status {int(result.status)}"
            )
        payload = result.accepted_state.payload
        if not isinstance(payload, ArticulatedPlantState):
            raise TypeError("Expected ArticulatedPlantState payload.")
        segment = evidence.last_segment
        valid = np.asarray(segment.block_valid, dtype=np.bool_)
        supports = np.asarray(segment.impulse, dtype=np.float64)[valid, 0]
        records.append(
            {
                "time": float(result.accepted_state.time),
                "height": float(payload.configuration[0]),
                "velocity": float(payload.velocity[0]),
                "covered_fraction": float(evidence.covered_fraction),
                "segments": int(evidence.accepted_segments),
                "free_bypass": bool(evidence.free_bypass),
                "endpoint_supports": supports.tolist(),
                "contact_work": float(evidence.ledger.contact_work),
                "correction_loss": float(evidence.ledger.correction_loss),
                "ledger_identity_residual": float(evidence.ledger.identity_residual),
                "peak_watermarks": _watermarks_summary(evidence.peak_watermarks),
            }
        )
        state = result.accepted_state
    rollout_health = analyze_rollout_health(
        step_results,
        step_size=STEP,
        activation_distance=ACTIVATION_DISTANCE,
        characteristic_half_extent=RADIUS,
    )
    summary = {
        "steps": records,
        "initial_model_health": _initial_health_summary(initial_health),
        "rollout_health": _rollout_health_summary(rollout_health),
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
