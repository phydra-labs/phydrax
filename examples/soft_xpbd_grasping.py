#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Articulated-gripper grasp-and-lift of a soft volumetric XPBD tetrahedral block.

Demonstrates the Wave C2 soft-robotics stack using strictly public Phydrax APIs:
- Volumetric Neo-Hookean XPBD tetrahedral solid (``XPBDTetrahedralPlan``) with
  barycentric ``TetrahedralSkinningPlan`` and ``DeformableElementFilterPlan``.
- Phase 1: Workspace support contact against a quantized subgrid SDF pedestal
  (``SubgridSDFContactGeometry``) with two-way Newton 3rd-law reaction wrench
  accounting and exact tetrahedral skinning virtual-work duality.
- Phase 2: Articulated 1-DOF prismatic gripper link (``PreparedArticulatedPlant``)
  coupled to ``XPBDSoftPlant`` via ``PreparedArticulatedLinkPlantPort``,
  ``DeformableAttachmentFrameBinding``, ``PreparedXPBDDeformablePlantPort``, and
  ``UnifiedDeformableAttachmentPlan`` inside ``HybridRigidSoftPlant`` for a
  synchronized upward grasp-and-lift rollout.
- Phase 3: Explicit atomic rollback verification on non-finite and over-limit
  nodal-force commands.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

from phydrax import DimensionalScaleContract
from phydrax.applications.contact import (
    ArticulatedActuationMode,
    ArticulatedContactCertificatePolicy,
    ArticulatedContactStepPolicy,
    ContactConeSolverPlan,
)
from phydrax.applications.robotics import (
    ArticulatedPlantCommand,
    ArticulatedPlantState,
    AttachmentWrenchCommand,
    DeformableAttachmentFrameBinding,
    HybridRigidSoftCommands,
    HybridRigidSoftPlant,
    HybridRigidSoftState,
    HybridStepEvidence,
    lower_native_robot_tree,
    NativeArticulatedPlantPlan,
    NativeRobotModel,
    NativeTreeJoint,
    prepare_articulated_plant,
    PreparedArticulatedLinkPlantPort,
    PreparedArticulatedPlant,
    PreparedXPBDDeformablePlantPort,
    RigidFrameAttachmentPlan,
    RigidSoftAttachmentPlan,
    RobotFramePlan,
    RobotNameIDMap,
    SoftEndpointAttachmentPlan,
    SynchronizedStepPolicy,
    XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID,
    XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID,
    XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID,
    XPBD_SOFT_SKINNING_CAPABILITY_ID,
    XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID,
    XPBDSoftCommand,
    XPBDSoftPlant,
    XPBDSoftState,
    XPBDSoftStatus,
    XPBDSoftStepEvidence,
)
from phydrax.applications.solid_mechanics import (
    PreparedXPBDTetrahedral,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
)
from phydrax.discretization.contact import (
    AdmissiblePathPlan,
    DeformableElementFilterPlan,
    ElementExclusionRule,
    PreparedDeformableElementFilter,
    SubgridSDFContactGeometry,
)
from phydrax.discretization.fem import (
    DeformableAttachmentAnchorSpec,
    PreparedTetrahedralSkinning,
    skinning_duality_evidence,
    TetrahedralSkinningPlan,
    UnifiedDeformableAttachmentPlan,
)
from phydrax.discretization.particle import (
    ReducedSemiImplicitVelocityEulerStepPolicy,
)
from phydrax.discretization.spatial import (
    build_quantized_subgrid_sdf,
    QuantizedSubgridSDFPlan,
)
from phydrax.dynamics import PlantStepContext
from phydrax.geometry import Sphere


GRAVITY_MPS2 = -9.81
BLOCK_EDGE_M = 0.20
BLOCK_BOTTOM_Z_M = 0.02
BLOCK_TOP_Z_M = BLOCK_BOTTOM_Z_M + BLOCK_EDGE_M
SOFT_BODY_ID = 10
PEDESTAL_BODY_ID = 20
GRIPPER_JAW_BODY_ID = 30
STEP_DT_S = 0.005


def _build_soft_cube_mesh(
    origin: tuple[float, float, float],
    edge: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a positive-volume 6-tetrahedron cube mesh with explicit dtypes."""
    ox, oy, oz = origin
    vertices = np.asarray(
        (
            (ox, oy, oz),
            (ox + edge, oy, oz),
            (ox, oy + edge, oz),
            (ox + edge, oy + edge, oz),
            (ox, oy, oz + edge),
            (ox + edge, oy, oz + edge),
            (ox, oy + edge, oz + edge),
            (ox + edge, oy + edge, oz + edge),
        ),
        dtype=np.float64,
    )
    tetrahedra = np.asarray(
        (
            (0, 1, 3, 7),
            (0, 3, 2, 7),
            (0, 2, 6, 7),
            (0, 6, 4, 7),
            (0, 4, 5, 7),
            (0, 5, 1, 7),
        ),
        dtype=np.int32,
    )
    return vertices, tetrahedra


def _build_pedestal_sdf() -> SubgridSDFContactGeometry:
    """Build a quantized subgrid SDF sphere pedestal supporting the block base."""
    sphere = Sphere((0.0, 0.0, 0.0), 0.60).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.15,
        linearity_tolerance=1.0e-5,
        lower_bound=(-0.9, -0.9, -0.9),
        upper_bound=(0.9, 0.9, 0.9),
    )
    subgrid_sdf = build_quantized_subgrid_sdf(sphere, plan)
    return SubgridSDFContactGeometry(
        subgrid_sdf,
        position=jnp.asarray((0.0, 0.0, -0.580), dtype=jnp.float64),
        orientation=jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
    )


def _build_articulated_step_policy() -> ArticulatedContactStepPolicy:
    """Build the certified articulated step policy for the gantry gripper link."""
    gap = 1.0e-9
    certificate = ArticulatedContactCertificatePolicy(
        contact_reference_velocity=1.0,
        hinge_reference_velocity=1.0,
        prismatic_reference_velocity=1.0,
        contact_impulse_tolerance=1.0e-9,
        hinge_impulse_tolerance=1.0e-9,
        prismatic_impulse_tolerance=1.0e-9,
        contact_gap_tolerance=gap,
        hinge_gap_tolerance=gap,
        prismatic_gap_tolerance=gap,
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
        AdmissiblePathPlan(gap),
        cone_solver=ContactConeSolverPlan(
            maximum_iterations=500,
            absolute_tolerance=1.0e-13,
            relative_tolerance=1.0e-12,
        ),
        smooth=ReducedSemiImplicitVelocityEulerStepPolicy(
            maximum_step_size=1.0,
            absolute_energy_tolerance=1.0,
        ),
        root_absolute_tolerance=1.0e-13,
        root_relative_tolerance=1.0e-12,
    )


def _build_gripper_plant() -> tuple[NativeRobotModel, PreparedArticulatedPlant, int]:
    """Prepare a 1-DOF vertical prismatic gripper link aligned with the block top."""
    bodies = RobotNameIDMap(("base", "gripper_link"))
    gripper_body_id = int(bodies.ids[bodies.names.index("gripper_link")])
    frames = RobotFramePlan(
        RobotNameIDMap(("jaw_center",)),
        np.asarray((gripper_body_id,), dtype=np.int64),
        np.asarray(((0.0, 0.0, 0.0),), dtype=np.float64),
        np.asarray(((1.0, 0.0, 0.0, 0.0),), dtype=np.float64),
    )
    model = lower_native_robot_tree(
        "vertical-gripper",
        bodies,
        np.asarray((10.0, 1.0), dtype=np.float64),
        np.tile(0.02 * np.eye(3, dtype=np.float64), (2, 1, 1)),
        np.asarray(((0.0, 0.0, -1.0), (0.0, 0.0, BLOCK_TOP_Z_M)), dtype=np.float64),
        np.tile(np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64), (2, 1)),
        "base",
        (
            NativeTreeJoint(
                "lift",
                "prismatic",
                "base",
                "gripper_link",
                anchor=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        frames,
        collision=None,
    )
    plan = NativeArticulatedPlantPlan(
        _build_articulated_step_policy(),
        gravity=jnp.asarray((0.0, 0.0, GRAVITY_MPS2), dtype=jnp.float64),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
    )
    return model, prepare_articulated_plant(model, plan), gripper_body_id


def _prepare_soft_block_assets() -> tuple[
    PreparedXPBDTetrahedral,
    PreparedTetrahedralSkinning,
    PreparedDeformableElementFilter,
    np.ndarray,
    np.ndarray,
]:
    """Prepare the Neo-Hookean XPBD solver, tetrahedral skinning, and element filter."""
    half = 0.5 * BLOCK_EDGE_M
    vertices, tetrahedra = _build_soft_cube_mesh(
        (-half, -half, BLOCK_BOTTOM_Z_M),
        BLOCK_EDGE_M,
    )
    material = XPBDTetrahedralMaterial(
        jnp.asarray(3.0e4, dtype=jnp.float64),
        jnp.asarray(0.35, dtype=jnp.float64),
        jnp.asarray(300.0, dtype=jnp.float64),
        constitutive="neo-hookean",
        rayleigh_damping=jnp.asarray(1.0e-3, dtype=jnp.float64),
        linear_damping=jnp.asarray(1.5, dtype=jnp.float64),
    )
    solver = XPBDTetrahedralPlan(
        vertices,
        tetrahedra,
        material,
        fixed_mask=np.zeros((vertices.shape[0],), dtype=np.bool_),
        substeps=3,
        solver_iterations=4,
    ).prepare()

    tactile_points = np.asarray(
        (
            (0.0, 0.0, BLOCK_BOTTOM_Z_M + 0.02),
            (0.07, 0.0, BLOCK_BOTTOM_Z_M + 0.10),
            (-0.07, 0.0, BLOCK_BOTTOM_Z_M + 0.10),
            (0.0, 0.0, BLOCK_TOP_Z_M - 0.02),
        ),
        dtype=np.float64,
    )
    skinning = TetrahedralSkinningPlan(vertices, tetrahedra, tactile_points).prepare()

    top_patch_vertices = np.asarray((4, 5, 6, 7), dtype=np.int32)
    element_filter = DeformableElementFilterPlan(
        (
            ElementExclusionRule(
                SOFT_BODY_ID,
                "vertex",
                GRIPPER_JAW_BODY_ID,
                "body",
                left_indices=top_patch_vertices,
            ),
        ),
        tetrahedral_meshes={SOFT_BODY_ID: tetrahedra},
    ).prepare()
    return solver, skinning, element_filter, vertices, top_patch_vertices


def _run_sdf_pedestal_contact_phase(
    solver: PreparedXPBDTetrahedral,
    skinning: PreparedTetrahedralSkinning,
    element_filter: PreparedDeformableElementFilter,
) -> dict[str, object]:
    """Settle the soft XPBD block onto a quantized subgrid SDF support pedestal."""
    pedestal_sdf = _build_pedestal_sdf()
    contact_plant = XPBDSoftPlant(
        solver,
        skinning=skinning,
        element_filter=element_filter,
        sdf_obstacles=(pedestal_sdf,),
        obstacle_body_ids=(PEDESTAL_BODY_ID,),
        body_id=SOFT_BODY_ID,
        contact_offset=0.015,
        contact_compliance=1.0e-7,
        contact_friction=0.25,
    )
    contact_plant.require_capabilities(
        (
            XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID,
            XPBD_SOFT_SKINNING_CAPABILITY_ID,
            XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID,
            XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID,
            XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID,
        )
    )
    params = contact_plant.bind_parameters()
    reset = contact_plant.reset(
        jax.random.key(3),
        params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    if not bool(np.asarray(reset.successful, dtype=np.bool_)):
        raise RuntimeError("SDF contact XPBDSoftPlant reset failed.")

    state = reset.accepted_state
    cmd = XPBDSoftCommand(
        jnp.zeros((contact_plant.vertex_count, 3), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, GRAVITY_MPS2), dtype=jnp.float64),
    )
    dt_arr = jnp.asarray(STEP_DT_S, dtype=jnp.float64)
    total_hits = 0
    max_pen = 0.0
    min_reaction_force_z = 0.0
    for step_idx in range(8):
        ctx = PlantStepContext(state.time, state.time + dt_arr, state.step_index)
        res = contact_plant.step(ctx, state, cmd, params)
        if not bool(np.asarray(res.successful, dtype=np.bool_)):
            raise RuntimeError(f"SDF settle step {step_idx} failed.")
        ev = res.evidence
        if not isinstance(ev, XPBDSoftStepEvidence):
            raise TypeError("Expected XPBDSoftStepEvidence.")
        total_hits += int(np.asarray(ev.active_sdf_contacts, dtype=np.int32))
        max_pen = max(
            max_pen, float(np.asarray(ev.max_sdf_penetration, dtype=np.float64))
        )
        rf_z = float(np.asarray(ev.obstacle_reaction_force[0, 2], dtype=np.float64))
        min_reaction_force_z = min(min_reaction_force_z, rf_z)
        state = res.accepted_state

    if total_hits <= 0 or min_reaction_force_z >= 0.0:
        raise RuntimeError(
            "Expected active SDF pedestal contact with downward reaction force."
        )
    return {
        "active_sdf_contact_hits": total_hits,
        "max_sdf_penetration_m": max_pen,
        "peak_downward_pedestal_reaction_force_z_n": min_reaction_force_z,
        "capabilities": list(contact_plant.capabilities.capability_ids),
    }


def _build_hybrid_grasping_plant(
    gripper_plant: PreparedArticulatedPlant,
    gripper_body_id: int,
    xpbd_plant: XPBDSoftPlant,
    rest_vertices: np.ndarray,
    top_patch_vertices: np.ndarray,
) -> tuple[HybridRigidSoftPlant, RigidSoftAttachmentPlan]:
    """Couple the articulated gripper link and XPBD soft block in HybridRigidSoftPlant."""
    sync_policy = SynchronizedStepPolicy()
    rigid_port = PreparedArticulatedLinkPlantPort(
        gripper_plant,
        sync_policy,
        {"gripper-jaw": gripper_body_id},
    )
    frame_binding = DeformableAttachmentFrameBinding.from_vertices(
        "soft-top-patch",
        top_patch_vertices,
        rest_vertices,
    )
    soft_port = PreparedXPBDDeformablePlantPort(
        xpbd_plant,
        sync_policy,
        (frame_binding,),
    )
    eye3 = jnp.eye(3, dtype=jnp.float64)
    zero3 = jnp.zeros((3,), dtype=jnp.float64)
    attachment_plan = RigidSoftAttachmentPlan(
        RigidFrameAttachmentPlan("gripper-jaw", zero3, eye3),
        SoftEndpointAttachmentPlan("soft-top-patch", zero3, eye3),
        position_tolerance=0.15,
        rotation_tolerance=0.25,
        velocity_tolerance=2.0,
        balance_tolerance=1.0e-10,
        power_tolerance=1.0e-10,
    )
    half = 0.5 * BLOCK_EDGE_M
    jaw_local_anchors = np.asarray(
        (
            (-half, -half, 0.0),
            (half, -half, 0.0),
            (-half, half, 0.0),
            (half, half, 0.0),
        ),
        dtype=np.float64,
    )
    unified_attachment = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.articulation_link(
            np.full((4,), gripper_body_id, dtype=np.int64),
            jaw_local_anchors,
        ),
        DeformableAttachmentAnchorSpec.vertex(
            top_patch_vertices,
            vertex_count=rest_vertices.shape[0],
        ),
        compliance=1.0e-3,
    ).prepare(left_articulation=gripper_plant.model.articulation)

    hybrid = HybridRigidSoftPlant(
        gripper_plant,
        gripper_plant.bind_parameters(),
        rigid_port,
        ArticulatedPlantCommand(
            jnp.zeros((gripper_plant.model.articulation.nv,), dtype=jnp.float64)
        ),
        xpbd_plant,
        xpbd_plant.bind_parameters(),
        soft_port,
        xpbd_plant.zero_command(),
        (attachment_plan,),
        sync_policy,
        unified_attachments=(unified_attachment,),
    )
    return hybrid, attachment_plan


def _verify_atomic_rollback(
    xpbd_plant: XPBDSoftPlant,
    dt_s: float,
) -> dict[str, object]:
    """Verify atomic rollback on non-finite and over-limit nodal-force commands."""
    params = xpbd_plant.bind_parameters()
    reset = xpbd_plant.reset(
        jax.random.key(99),
        params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    if not bool(np.asarray(reset.successful, dtype=np.bool_)):
        raise RuntimeError("XPBDSoftPlant reset failed during rollback check.")
    source = reset.accepted_state
    dt_arr = jnp.asarray(dt_s, dtype=jnp.float64)
    ctx = PlantStepContext(source.time, source.time + dt_arr, source.step_index)

    nan_forces = (
        jnp.zeros((xpbd_plant.vertex_count, 3), dtype=jnp.float64).at[0, 0].set(jnp.nan)
    )
    nan_cmd = XPBDSoftCommand(nan_forces, jnp.zeros((3,), dtype=jnp.float64))
    nan_step = xpbd_plant.step(ctx, source, nan_cmd, params)

    over_forces = (
        jnp.zeros((xpbd_plant.vertex_count, 3), dtype=jnp.float64).at[7, 2].set(500.0)
    )
    over_cmd = XPBDSoftCommand(over_forces, jnp.zeros((3,), dtype=jnp.float64))
    over_step = xpbd_plant.step(ctx, source, over_cmd, params)

    nan_payload = nan_step.accepted_state.payload
    over_payload = over_step.accepted_state.payload
    src_payload = source.payload
    if not (
        isinstance(nan_payload, XPBDSoftState)
        and isinstance(over_payload, XPBDSoftState)
        and isinstance(src_payload, XPBDSoftState)
    ):
        raise TypeError("Expected XPBDSoftState payloads during rollback verification.")

    nan_rolled_back = (
        not bool(np.asarray(nan_step.successful, dtype=np.bool_))
        and bool(np.array_equal(nan_payload.positions, src_payload.positions))
        and int(np.asarray(nan_step.accepted_state.step_index, dtype=np.int32))
        == int(np.asarray(source.step_index, dtype=np.int32))
    )
    over_rolled_back = (
        not bool(np.asarray(over_step.successful, dtype=np.bool_))
        and int(np.asarray(over_step.status, dtype=np.int32))
        == int(XPBDSoftStatus.INVALID_COMMAND)
        and bool(np.array_equal(over_payload.positions, src_payload.positions))
        and int(np.asarray(over_step.accepted_state.step_index, dtype=np.int32))
        == int(np.asarray(source.step_index, dtype=np.int32))
    )
    if not (nan_rolled_back and over_rolled_back):
        raise RuntimeError("Atomic rollback verification failed.")
    return {
        "atomic_rollback_verified": True,
        "nan_command_rejected": nan_rolled_back,
        "over_limit_command_rejected": over_rolled_back,
        "over_limit_status": XPBDSoftStatus(
            int(np.asarray(over_step.status, dtype=np.int32))
        ).name,
    }


def _evaluate_skinning_duality(
    skinning: PreparedTetrahedralSkinning,
    deformed_positions: jax.Array,
) -> dict[str, object]:
    """Compute exact virtual-work duality evidence for the tetrahedral skinning map."""
    variation = jnp.full_like(deformed_positions, 0.01)
    skinned_forces = jnp.asarray(
        (
            (0.0, 0.0, 5.0),
            (1.2, -0.4, 2.0),
            (-1.2, 0.4, 2.0),
            (0.0, 0.0, -3.0),
        ),
        dtype=jnp.float64,
    )
    duality = skinning_duality_evidence(
        skinning, deformed_positions, variation, skinned_forces
    )
    return {
        "power_residual": float(np.asarray(duality.residual, dtype=np.float64)),
        "relative_power_residual": float(
            np.asarray(duality.relative_residual, dtype=np.float64)
        ),
        "force_balance_defect": float(
            np.asarray(duality.force_balance_defect, dtype=np.float64)
        ),
        "moment_balance_defect": float(
            np.asarray(duality.moment_balance_defect, dtype=np.float64)
        ),
        "valid": bool(np.asarray(duality.valid, dtype=np.bool_)),
    }


def _run_grasp_and_lift_rollout(
    hybrid: HybridRigidSoftPlant,
    attachment_plan: RigidSoftAttachmentPlan,
    xpbd_plant: XPBDSoftPlant,
) -> tuple[HybridRigidSoftState, dict[str, object]]:
    """Run synchronized articulated grasp-and-lift rollout over HybridRigidSoftPlant."""
    reset = hybrid.reset(
        jax.random.key(7),
        hybrid.parameters,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    if not bool(np.asarray(reset.successful, dtype=np.bool_)):
        raise RuntimeError(f"Hybrid reset failed with status {int(reset.status)}.")
    state = reset.accepted_state
    initial_payload = state.payload
    if not isinstance(initial_payload, HybridRigidSoftState):
        raise TypeError("Expected HybridRigidSoftState payload.")
    initial_soft = initial_payload.soft
    if not isinstance(initial_soft, XPBDSoftState):
        raise TypeError("Expected XPBDSoftState child payload.")
    initial_com_z = float(
        np.mean(np.asarray(initial_soft.positions[:, 2], dtype=np.float64))
    )

    gravity_accel = jnp.asarray((0.0, 0.0, GRAVITY_MPS2), dtype=jnp.float64)
    zero_nodal = jnp.zeros((xpbd_plant.vertex_count, 3), dtype=jnp.float64)
    soft_gravity_cmd = XPBDSoftCommand(zero_nodal, gravity_accel)
    zero3 = jnp.zeros((3,), dtype=jnp.float64)
    dt_arr = jnp.asarray(STEP_DT_S, dtype=jnp.float64)

    lift_steps = 16
    min_tet_det = float("inf")
    max_constraint_res = 0.0
    max_wrench_power_res = 0.0
    max_attachment_force_bal = 0.0
    peak_attachment_impulse = 0.0
    last_xpbd_evidence: XPBDSoftStepEvidence | None = None

    # Combined mass = 1.0 kg (gripper) + 2.4 kg (soft block) = 3.4 kg.
    # Step 0 applies a balanced grasp-engagement preload wrench from rest;
    # subsequent steps actuate only the articulated gripper joint while
    # UnifiedDeformableAttachmentPlan transmits the bilateral lift forces.
    gripper_effort = 3.4 * (9.81 + 6.0)

    for step_idx in range(lift_steps):
        preload_force = 2.4 * 9.81 if step_idx == 0 else 0.0
        commands = HybridRigidSoftCommands(
            ArticulatedPlantCommand(jnp.asarray((gripper_effort,), dtype=jnp.float64)),
            soft_gravity_cmd,
            (
                AttachmentWrenchCommand(
                    jnp.asarray((0.0, 0.0, preload_force), dtype=jnp.float64),
                    zero3,
                    attachment_plan.attachment_id,
                ),
            ),
            hybrid.topology_id,
        )
        ctx = PlantStepContext(state.time, state.time + dt_arr, state.step_index)
        result = hybrid.step(ctx, state, commands, hybrid.parameters)
        if not bool(np.asarray(result.successful, dtype=np.bool_)):
            raise RuntimeError(
                f"Hybrid step {step_idx} failed with status {int(result.status)}."
            )
        ev = result.evidence
        if not isinstance(ev, HybridStepEvidence):
            raise TypeError("Expected HybridStepEvidence.")
        soft_ev = ev.soft.evidence
        if not isinstance(soft_ev, XPBDSoftStepEvidence):
            raise TypeError("Expected XPBDSoftStepEvidence.")
        last_xpbd_evidence = soft_ev

        min_tet_det = min(
            min_tet_det,
            float(np.asarray(soft_ev.xpbd.min_determinant, dtype=np.float64)),
        )
        max_constraint_res = max(
            max_constraint_res,
            float(np.asarray(soft_ev.xpbd.max_constraint_residual, dtype=np.float64)),
        )
        route = ev.wrench_routes[0]
        max_wrench_power_res = max(
            max_wrench_power_res,
            abs(float(np.asarray(route.power_residual, dtype=np.float64))),
        )
        proj = ev.unified_attachment_projections[0]
        max_attachment_force_bal = max(
            max_attachment_force_bal,
            float(np.linalg.norm(np.asarray(proj.force_balance, dtype=np.float64))),
        )
        peak_attachment_impulse = max(
            peak_attachment_impulse,
            float(np.linalg.norm(np.asarray(proj.impulse, dtype=np.float64))),
        )
        state = result.accepted_state

    final_payload = state.payload
    if not isinstance(final_payload, HybridRigidSoftState) or last_xpbd_evidence is None:
        raise RuntimeError("Rollout did not produce final HybridRigidSoftState.")
    final_rigid = final_payload.rigid
    final_soft = final_payload.soft
    if not (
        isinstance(final_rigid, ArticulatedPlantState)
        and isinstance(final_soft, XPBDSoftState)
    ):
        raise TypeError("Unexpected final hybrid child payload types.")
    final_com_z = float(np.mean(np.asarray(final_soft.positions[:, 2], dtype=np.float64)))
    if final_com_z <= initial_com_z or peak_attachment_impulse <= 0.0:
        raise RuntimeError(
            "Expected positive vertical lift displacement via unified attachment."
        )

    metrics: dict[str, object] = {
        "steps_executed": lift_steps,
        "gripper_lift_displacement_m": float(
            np.asarray(final_rigid.configuration[0], dtype=np.float64)
        ),
        "soft_com_displacement_z_m": final_com_z - initial_com_z,
        "peak_unified_attachment_impulse_ns": peak_attachment_impulse,
        "minimum_tet_determinant": min_tet_det,
        "inverted_element_count": int(
            np.asarray(last_xpbd_evidence.xpbd.inverted_element_count, dtype=np.int32)
        ),
        "max_constraint_residual": max_constraint_res,
        "final_kinetic_energy_j": float(
            np.asarray(last_xpbd_evidence.xpbd.kinetic_energy, dtype=np.float64)
        ),
        "final_elastic_potential_energy_j": float(
            np.asarray(last_xpbd_evidence.xpbd.elastic_potential_energy, dtype=np.float64)
        ),
        "max_wrench_power_residual": max_wrench_power_res,
        "max_unified_attachment_force_balance": max_attachment_force_bal,
        "validity_all_within_regime": bool(
            np.asarray(
                last_xpbd_evidence.validity_report.all_within_regime, dtype=np.bool_
            )
        ),
    }
    return final_payload, metrics


def main() -> None:
    """Run the soft XPBD SDF contact, articulated lift, and rollback example."""
    _, gripper_plant, gripper_body_id = _build_gripper_plant()
    solver, skinning, element_filter, rest_vertices, top_patch_vertices = (
        _prepare_soft_block_assets()
    )
    sdf_contact_metrics = _run_sdf_pedestal_contact_phase(
        solver, skinning, element_filter
    )

    xpbd_plant = XPBDSoftPlant(
        solver,
        skinning=skinning,
        element_filter=element_filter,
        body_id=SOFT_BODY_ID,
        max_nodal_force=250.0,
    )
    hybrid, attachment_plan = _build_hybrid_grasping_plant(
        gripper_plant,
        gripper_body_id,
        xpbd_plant,
        rest_vertices,
        top_patch_vertices,
    )
    final_payload, rollout_metrics = _run_grasp_and_lift_rollout(
        hybrid, attachment_plan, xpbd_plant
    )
    final_soft = final_payload.soft
    if not isinstance(final_soft, XPBDSoftState):
        raise TypeError("Expected XPBDSoftState payload.")

    skinned_positions = xpbd_plant.evaluate_skinned_positions(final_soft.positions)
    duality_metrics = _evaluate_skinning_duality(skinning, final_soft.positions)
    rollback_metrics = _verify_atomic_rollback(xpbd_plant, STEP_DT_S)

    summary = {
        "sdf_pedestal_contact": sdf_contact_metrics,
        "hybrid_grasp_lift": rollout_metrics,
        "skinned_bottom_sensor_z_m": float(
            np.asarray(skinned_positions[0, 2], dtype=np.float64)
        ),
        "skinning_duality": duality_metrics,
        "atomic_rollback": rollback_metrics,
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
