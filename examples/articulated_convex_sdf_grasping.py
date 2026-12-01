#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Articulated convex-core and quantized-SDF grasping under Temporal Gauss-Seidel.

Demonstrates the unified contact geometry, URDF collision lowering, joint-law,
Temporal Gauss-Seidel (TGS) stepping, and posed scene-query stack using strictly
public Phydrax APIs:

1. Parses a two-finger articulated gripper URDF containing ``<box>``,
   ``<cylinder>``, and concave ``<mesh>`` collision primitives with full SE(3)
   ``<origin>`` poses via ``parse_urdf_text`` and ``URDFCollisionPolicy``
   (``mesh_collision="subgrid-sdf"``) plus torsional/rolling Coulomb friction
   (``RobotContactMaterialTable``) and unilateral joint stops.
2. Augments the native robot model with a coupled symmetric ``FixedTendonPlan``,
   effort-envelope ``ImplicitJointDrivePlan`` (``JointDrivePerformanceEnvelope``),
   and RL + back-EMF ``ElectromechanicalJointMotorPlan``.
3. Steps ``PreparedArticulatedPlant`` under ``TemporalGaussSeidelPolicy``
   (``pass_order="articulation-contact-last"``, speculative CCD, bounce
   lookahead, and torsional friction), verifying atomic rollback on a
   non-finite voltage command.
4. Refits a unified ``SceneQueryPlan`` (posed box core, cylinder core, and
   quantized subgrid SDF) to the final articulated body poses and executes
   pure-JAX ``raycast`` and convex-core ``sweep`` queries.
"""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.applications.contact import (
    ArticulatedActuationMode,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepResult,
)
from phydrax.applications.robotics import (
    ArticulatedPlantCommand,
    ArticulatedPlantState,
    ArticulatedPlantStepEvidence,
    ElectromechanicalJointMotorPlan,
    NativeArticulatedPlantPlan,
    NativeRobotModel,
    parse_urdf_text,
    prepare_articulated_plant,
    PreparedArticulatedPlant,
    RobotContactMaterialTable,
    URDFCollisionPolicy,
    URDFJointMotor,
    URDFMeshCollisionPolicy,
    URDFStaticPlane,
)
from phydrax.circuit import CoupledInductancePlan
from phydrax.discretization.contact import ArticulatedPrimitiveKind
from phydrax.discretization.particle import (
    FixedTendonPlan,
    ImplicitJointDrivePlan,
    JointDrivePerformanceEnvelope,
)
from phydrax.discretization.spatial import QuantizedSubgridSDFPlan
from phydrax.dynamics import PlantStepContext
from phydrax.geometry import (
    ConvexCoreParameters,
    prepare_scene_query,
    PreparedSceneQuery,
    SceneQueryPlan,
    SceneShapeEntry,
)


_GRIPPER_URDF = """
<robot name="convex_sdf_gripper">
  <link name="base_link">
    <inertial>
      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>
      <mass value="6.0"/>
      <inertia ixx="0.12" ixy="0.0" ixz="0.0" iyy="0.12" iyz="0.0" izz="0.12"/>
    </inertial>
    <collision name="palm_box">
      <origin xyz="0.0 0.0 0.02" rpy="0.0 0.0 0.15"/>
      <geometry>
        <box size="0.14 0.10 0.06"/>
      </geometry>
    </collision>
    <collision name="cradle_sdf">
      <origin xyz="0.0 0.0 -0.22" rpy="0.0 0.0 0.0"/>
      <geometry>
        <mesh filename="cradle_l_prism.stl" scale="1.0 1.0 1.0"/>
      </geometry>
    </collision>
  </link>

  <link name="left_finger">
    <inertial>
      <origin xyz="-0.05 0.0 -0.09" rpy="0 0 0"/>
      <mass value="0.45"/>
      <inertia ixx="0.004" ixy="0.0" ixz="0.0" iyy="0.004" iyz="0.0" izz="0.002"/>
    </inertial>
    <collision name="left_finger_box">
      <origin xyz="-0.06 0.0 -0.10" rpy="0.0 0.25 0.0"/>
      <geometry>
        <box size="0.045 0.05 0.14"/>
      </geometry>
    </collision>
  </link>

  <link name="right_finger">
    <inertial>
      <origin xyz="0.05 0.0 -0.09" rpy="0 0 0"/>
      <mass value="0.45"/>
      <inertia ixx="0.004" ixy="0.0" ixz="0.0" iyy="0.004" iyz="0.0" izz="0.002"/>
    </inertial>
    <collision name="right_finger_cyl">
      <origin xyz="0.06 0.0 -0.10" rpy="0.0 -0.25 0.0"/>
      <geometry>
        <cylinder radius="0.024" length="0.14"/>
      </geometry>
    </collision>
  </link>

  <joint name="left_finger_joint" type="revolute">
    <parent link="base_link"/>
    <child link="left_finger"/>
    <origin xyz="-0.09 0.0 -0.02" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.85" upper="0.85" effort="12.0" velocity="6.0"/>
    <dynamics damping="0.35"/>
  </joint>

  <joint name="right_finger_joint" type="revolute">
    <parent link="base_link"/>
    <child link="right_finger"/>
    <origin xyz="0.09 0.0 -0.02" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.85" upper="0.85" effort="12.0" velocity="6.0"/>
    <dynamics damping="0.35"/>
  </joint>
</robot>
"""


def _build_concave_cradle_mesh(
    half_span: float = 0.042,
    half_width: float = 0.038,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a watertight outward-oriented L-prism cradle mesh."""
    profile_xz = (
        (-half_span, -half_span),
        (half_span, -half_span),
        (half_span, 0.0),
        (0.0, 0.0),
        (0.0, half_span),
        (-half_span, half_span),
    )
    vertices = np.asarray(
        [(x, -half_width, z) for x, z in profile_xz]
        + [(x, half_width, z) for x, z in profile_xz],
        dtype=np.float64,
    )
    triangles: list[tuple[int, int, int]] = [
        (0, 1, 2),
        (0, 2, 3),
        (0, 3, 4),
        (0, 4, 5),
        (6, 8, 7),
        (6, 9, 8),
        (6, 10, 9),
        (6, 11, 10),
    ]
    n_profile = len(profile_xz)
    for i in range(n_profile):
        j = (i + 1) % n_profile
        triangles.append((i, i + n_profile, j + n_profile))
        triangles.append((i, j + n_profile, j))
    faces = np.asarray(triangles, dtype=np.int32)
    return vertices, faces


def _build_gripper_model() -> NativeRobotModel:
    """Parse the gripper URDF with convex/SDF collision and attach tendons + RL motors."""
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0], [0, 1], [1, 1]], dtype=np.int64),
        np.asarray([0.65, 0.55, 0.45], dtype=np.float64),
        np.asarray([0.50, 0.42, 0.35], dtype=np.float64),
        torsional_friction=np.asarray([0.08, 0.06, 0.04], dtype=np.float64),
        rolling_friction=np.asarray([0.01, 0.01, 0.005], dtype=np.float64),
    )
    mesh_policy: URDFMeshCollisionPolicy = "subgrid-sdf"
    collision_policy = URDFCollisionPolicy(
        materials,
        {"base_link": 1, "left_finger": 0, "right_finger": 0},
        planes=(URDFStaticPlane("table", (0.0, 0.0, 1.0), -0.35, 1),),
        exclude_jointed_links=False,
        mesh_collision=mesh_policy,
        mesh_sources={"cradle_l_prism.stl": _build_concave_cradle_mesh()},
        subgrid_sdf_plan=QuantizedSubgridSDFPlan(
            coarse_dims=(4, 4, 4),
            subgrid_size=2,
            quantization="uint16",
        ),
    )
    adapted = parse_urdf_text(
        _GRIPPER_URDF,
        root_policy="fixed_world",
        joint_stops="native-unilateral-stops",
        motors=(
            URDFJointMotor(
                "left_motor",
                "left_finger_joint",
                gear=1.0,
                command_lower=-8.0,
                command_upper=8.0,
            ),
            URDFJointMotor(
                "right_motor",
                "right_finger_joint",
                gear=1.0,
                command_lower=-8.0,
                command_upper=8.0,
            ),
        ),
        collision=collision_policy,
    )
    base_model = adapted.model
    if not adapted.report.valid or base_model.collision is None:
        raise RuntimeError("URDF gripper adaptation failed unexpectedly.")

    left_id = int(base_model.joint_names.id_for_name("left_finger_joint"))
    right_id = int(base_model.joint_names.id_for_name("right_finger_joint"))
    joint_ids = np.asarray([left_id, right_id], dtype=np.int64)

    fixed_tendons = FixedTendonPlan(
        (0, 2),
        joint_ids,
        np.asarray([1.0, 1.0], dtype=np.float64),
        tendon_names=("symmetric_grasp_tendon",),
        rest_length=0.0,
        lower_limit=-0.4,
        upper_limit=0.4,
        stiffness=12.0,
        damping=0.4,
    )
    envelope = JointDrivePerformanceEnvelope(
        max_effort=np.asarray([10.0, 10.0], dtype=np.float64),
        max_actuator_velocity=np.asarray([5.0, 5.0], dtype=np.float64),
        velocity_dependent_resistance=np.asarray([0.15, 0.15], dtype=np.float64),
    )
    drives = ImplicitJointDrivePlan(
        joint_ids,
        np.asarray([2.0, 2.0], dtype=np.float64),
        np.asarray([0.2, 0.2], dtype=np.float64),
        mode="implicit-diagonal",
        performance_envelope=envelope,
    )
    inductance = CoupledInductancePlan(
        np.diag(np.asarray([0.008, 0.008], dtype=np.float64)),
        np.diag(np.asarray([1.2, 1.2], dtype=np.float64)),
        ("left_winding", "right_winding"),
    )
    em_motors = ElectromechanicalJointMotorPlan(
        joint_ids,
        inductance,
        torque_constant_nm_per_a=np.asarray([0.35, 0.35], dtype=np.float64),
        gear_ratio=np.asarray([4.0, 4.0], dtype=np.float64),
        effort_limit=np.asarray([10.0, 10.0], dtype=np.float64),
        voltage_bounds=(
            np.asarray([-24.0, -24.0], dtype=np.float64),
            np.asarray([24.0, 24.0], dtype=np.float64),
        ),
    )
    return NativeRobotModel(
        base_model.particles,
        base_model.bodies,
        base_model.joints,
        base_model.articulation,
        base_model.reference,
        base_model.dimensions,
        base_model.body_names,
        base_model.joint_names,
        base_model.frames,
        actuator_names=base_model.actuator_names,
        motors=base_model.motors,
        damping=base_model.damping,
        stops=base_model.stops,
        collision=base_model.collision,
        drives=drives,
        fixed_tendons=fixed_tendons,
        electromechanical_motors=em_motors,
    )


def _prepare_tgs_plant(model: NativeRobotModel) -> PreparedArticulatedPlant:
    """Prepare the complete-state articulated plant under Temporal Gauss-Seidel."""
    tgs_policy = TemporalGaussSeidelPolicy(
        substeps=2,
        velocity_iterations=1,
        substep_pgs_iterations=1,
        pass_order="articulation-contact-last",
        enable_speculative_ccd=True,
        enable_bounce_lookahead=True,
        enable_torsional_friction=True,
        torsional_patch_radius=0.02,
    )
    plant_plan = NativeArticulatedPlantPlan(
        tgs_policy,
        gravity=jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64),
        actuation_mode=ArticulatedActuationMode.MAPPED_MOTORS,
        initial_lifted_configuration=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        initial_velocity=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        initial_motor_currents=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        search_backend="exhaustive",
        activation_distance=0.04,
        route_capacities=(4, 6, 4, 4, 4, 4),
    )
    return prepare_articulated_plant(model, plant_plan)


def _build_scene_query(plant: PreparedArticulatedPlant) -> PreparedSceneQuery:
    """Build a posed multi-shape SceneQueryPlan matching the gripper collision primitives."""
    collision = plant.model.collision
    if (
        collision is None
        or collision.convex_cores is None
        or collision.local_orientations is None
        or not collision.subgrid_sdfs
    ):
        raise RuntimeError(
            "Prepared model is missing convex cores, orientations, or quantized subgrid SDF."
        )

    base_body_id = int(plant.model.model.body_names.id_for_name("base_link"))
    entries: list[SceneShapeEntry] = []
    for prim_idx, kind in enumerate(collision.primitive_kinds):
        body_idx = int(collision.primitive_body_indices[prim_idx])
        local_pos = np.asarray(collision.local_first[prim_idx], dtype=np.float64)
        local_quat = np.asarray(collision.local_orientations[prim_idx], dtype=np.float64)
        is_static = int(collision.primitive_body_ids[prim_idx]) == base_body_id
        if kind == ArticulatedPrimitiveKind.SUBGRID_SDF:
            sdf_idx = int(collision.primitive_sdf_indices[prim_idx])
            entries.append(
                SceneShapeEntry(
                    "subgrid-sdf",
                    subgrid_sdf=collision.subgrid_sdfs[sdf_idx],
                    actor_index=body_idx,
                    shape_id=prim_idx,
                    is_static=is_static,
                    local_position=local_pos,
                    local_orientation=local_quat,
                )
            )
        elif kind == ArticulatedPrimitiveKind.BOX:
            core_idx = int(collision.primitive_core_indices[prim_idx])
            half_extents = np.asarray(
                collision.convex_cores.half_extents[core_idx], dtype=np.float64
            )
            margin = float(collision.convex_cores.margins[core_idx])
            entries.append(
                SceneShapeEntry(
                    "convex-core",
                    convex_core=ConvexCoreParameters.box(half_extents, margin=margin),
                    actor_index=body_idx,
                    shape_id=prim_idx,
                    is_static=is_static,
                    local_position=local_pos,
                    local_orientation=local_quat,
                )
            )
        elif kind == ArticulatedPrimitiveKind.CYLINDER:
            core_idx = int(collision.primitive_core_indices[prim_idx])
            half_extents = np.asarray(
                collision.convex_cores.half_extents[core_idx], dtype=np.float64
            )
            margin = float(collision.convex_cores.margins[core_idx])
            entries.append(
                SceneShapeEntry(
                    "convex-core",
                    convex_core=ConvexCoreParameters.cylinder(
                        float(half_extents[0]), float(half_extents[2]), margin=margin
                    ),
                    actor_index=body_idx,
                    shape_id=prim_idx,
                    is_static=is_static,
                    local_position=local_pos,
                    local_orientation=local_quat,
                )
            )
    plan = SceneQueryPlan(tuple(entries), max_touches=4)
    return prepare_scene_query(plan)


def _body_poses_7(plant: PreparedArticulatedPlant, state: ArticulatedPlantState) -> Array:
    """Return (B, 7) scalar-first world poses (px, py, pz, qw, qx, qy, qz)."""
    fk = plant.model.articulation.forward_kinematics(state.configuration, state.velocity)
    return jnp.concatenate((fk.bodies.position, fk.bodies.orientation), axis=-1)


def main() -> None:
    model = _build_gripper_model()
    plant = _prepare_tgs_plant(model)
    params = plant.bind_parameters()
    reset = plant.reset(jax.random.key(7), params)
    if not bool(reset.successful):
        raise RuntimeError(
            f"Articulated plant reset failed with status {int(reset.status)}."
        )

    state = reset.accepted_state
    dt = 0.005
    num_steps = 6
    close_cmd = ArticulatedPlantCommand(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        motor_voltage_commands=jnp.asarray([-6.0, 6.0], dtype=jnp.float64),
    )

    max_penetration = 0.0
    max_complementarity_work = 0.0
    peak_capacity_utilization = 0.0
    all_steps_accepted = True

    for step_idx in range(num_steps):
        context = PlantStepContext(
            jnp.asarray(step_idx * dt, dtype=jnp.float64),
            jnp.asarray((step_idx + 1) * dt, dtype=jnp.float64),
            jnp.asarray(step_idx, dtype=jnp.int64),
        )
        step_result = plant.step(context, state, close_cmd, params)
        all_steps_accepted = all_steps_accepted and bool(step_result.successful)
        if not bool(step_result.successful):
            raise RuntimeError(
                f"TGS step {step_idx} failed with status {int(step_result.status)}."
            )
        state = step_result.accepted_state
        evidence = step_result.evidence
        if isinstance(evidence, ArticulatedPlantStepEvidence) and isinstance(
            evidence.step, TGSArticulatedStepResult
        ):
            tgs_ev = evidence.step.evidence
            max_penetration = max(max_penetration, float(tgs_ev.maximum_penetration))
            max_complementarity_work = max(
                max_complementarity_work, float(tgs_ev.maximum_complementarity_work)
            )
            peak_capacity_utilization = max(
                peak_capacity_utilization,
                float(tgs_ev.peak_watermarks.maximum_utilization),
            )

    # Verify fail-closed atomic rollback on a non-finite motor voltage command.
    bad_cmd = ArticulatedPlantCommand(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        motor_voltage_commands=jnp.asarray([math.nan, 6.0], dtype=jnp.float64),
    )
    rollback_ctx = PlantStepContext(
        jnp.asarray(num_steps * dt, dtype=jnp.float64),
        jnp.asarray((num_steps + 1) * dt, dtype=jnp.float64),
        jnp.asarray(num_steps, dtype=jnp.int64),
    )
    rollback_res = plant.step(rollback_ctx, state, bad_cmd, params)
    rollback_preserved = (
        (not bool(rollback_res.successful))
        and bool(
            jnp.allclose(
                rollback_res.accepted_state.payload.configuration,
                state.payload.configuration,
            )
        )
        and rollback_res.accepted_state.payload.motor_currents is not None
        and state.payload.motor_currents is not None
        and bool(
            jnp.allclose(
                rollback_res.accepted_state.payload.motor_currents,
                state.payload.motor_currents,
            )
        )
    )
    if not rollback_preserved:
        raise RuntimeError("Non-finite motor command did not roll back atomically.")

    # Query the final posed scene (convex cores + quantized subgrid SDF).
    final_poses = _body_poses_7(plant, state.payload)
    scene = _build_scene_query(plant).refit(final_poses)
    ray_origins = jnp.asarray(
        [
            [-0.02, 0.0, -0.08],
            [0.02, 0.0, -0.08],
            [-0.35, 0.0, -0.14],
            [0.35, 0.0, -0.14],
        ],
        dtype=jnp.float64,
    )
    ray_dirs = jnp.asarray(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    ray_max_dist = jnp.asarray([0.5, 0.5, 0.5, 0.5], dtype=jnp.float64)
    ray_res = scene.raycast(ray_origins, ray_dirs, ray_max_dist, poses=final_poses)

    probe_core = ConvexCoreParameters.point(margin=0.015)
    sweep_start_poses = jnp.asarray(
        [[0.0, 0.0, -0.08, 1.0, 0.0, 0.0, 0.0]],
        dtype=jnp.float64,
    )
    sweep_dirs = jnp.asarray([[0.0, 0.0, -1.0]], dtype=jnp.float64)
    sweep_max_dist = jnp.asarray([0.4], dtype=jnp.float64)
    sweep_res = scene.sweep(
        probe_core,
        sweep_start_poses,
        sweep_dirs,
        sweep_max_dist,
        scene_poses=final_poses,
    )

    if not bool(jnp.all(ray_res.hit)) or not bool(jnp.all(sweep_res.hit)):
        raise RuntimeError(
            "Expected all scene rays and probe sweep to intersect the gripper/SDF."
        )

    motor_currents_list = (
        []
        if state.payload.motor_currents is None
        else [
            float(x) for x in np.asarray(state.payload.motor_currents, dtype=np.float64)
        ]
    )
    summary = {
        "model_id": model.model_id,
        "primitive_kinds": [kind.name for kind in model.collision.kinds]
        if model.collision is not None
        else [],
        "steps_completed": num_steps,
        "all_steps_accepted": all_steps_accepted,
        "final_configuration_rad": [
            float(x) for x in np.asarray(state.payload.configuration, dtype=np.float64)
        ],
        "final_velocity_rad_s": [
            float(x) for x in np.asarray(state.payload.velocity, dtype=np.float64)
        ],
        "final_motor_currents_a": motor_currents_list,
        "max_penetration_m": max_penetration,
        "max_complementarity_work_j": max_complementarity_work,
        "peak_capacity_utilization": peak_capacity_utilization,
        "atomic_rollback_verified": rollback_preserved,
        "raycast_hits": [bool(x) for x in np.asarray(ray_res.hit, dtype=np.bool_)],
        "raycast_distances_m": [
            float(x) for x in np.asarray(ray_res.distance, dtype=np.float64)
        ],
        "raycast_shape_ids": [
            int(x) for x in np.asarray(ray_res.shape_id, dtype=np.int32)
        ],
        "sweep_hit": bool(sweep_res.hit[0]),
        "sweep_distance_m": float(sweep_res.distance[0]),
        "sweep_shape_id": int(sweep_res.shape_id[0]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
