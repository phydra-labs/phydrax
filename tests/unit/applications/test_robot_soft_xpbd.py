#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for XPBDSoftPlant, hybrid rigid-soft ports, and opt-in hooks."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._physical import DimensionalScaleContract
from phydrax.applications.contact._articulated_step import ArticulatedActuationMode
from phydrax.applications.robotics._articulated_plant import (
    ArticulatedPlantCommand,
    NativeArticulatedPlantPlan,
    prepare_articulated_plant,
)
from phydrax.applications.robotics._backend import RoboticsOperationStatus
from phydrax.applications.robotics._hybrid_soft import (
    AttachmentWrenchCommand,
    DeformableAttachmentFrameBinding,
    FrameWrench,
    HybridRigidSoftCommands,
    HybridRigidSoftPlant,
    PreparedArticulatedLinkPlantPort,
    RigidFrameAttachmentPlan,
    RigidSoftAttachmentPlan,
    SoftEndpointAttachmentPlan,
    SynchronizedStepPolicy,
)
from phydrax.applications.robotics._native_model import (
    lower_native_robot_tree,
    NativeRobotModel,
    NativeTreeJoint,
    RobotFramePlan,
    RobotNameIDMap,
)
from phydrax.applications.robotics._soft_fem import (
    FEM_CONTACT_CAPABILITY_ID,
    FEM_LINEAR_ELASTICITY_CAPABILITY_ID,
    FEMSoftLoadLayout,
    FEMSoftParameters,
    FEMSoftPlant,
    FEMSoftSensorLayout,
)
from phydrax.applications.robotics._soft_mpm import MPMSoftPlant
from phydrax.applications.robotics._soft_xpbd import (
    PreparedXPBDDeformablePlantPort,
    XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID,
    XPBD_SOFT_DIFFERENTIABLE_CAPABILITY_ID,
    XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID,
    XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID,
    XPBD_SOFT_SHELL_CLOTH_CAPABILITY_ID,
    XPBD_SOFT_SKINNING_CAPABILITY_ID,
    XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID,
    XPBD_SOFT_UNIFIED_ATTACHMENT_CAPABILITY_ID,
    XPBDSoftCommand,
    XPBDSoftPlant,
    XPBDSoftStatus,
)
from phydrax.applications.solid_mechanics._fem_dynamics import (
    FiniteElementDynamicsState,
    prepare_finite_element_dynamics,
)
from phydrax.applications.solid_mechanics._xpbd_deformables import (
    PreparedXPBDShellCloth,
    PreparedXPBDTetrahedral,
    XPBDShellClothMaterial,
    XPBDShellClothPlan,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
)
from phydrax.backends._types import BackendUnavailableError
from phydrax.discretization.contact._element_filter import (
    DeformableElementFilterPlan,
    ElementExclusionRule,
)
from phydrax.discretization.contact._sdf_narrowphase import SubgridSDFContactGeometry
from phydrax.discretization.fem._deformable_skinning import (
    evaluate_skinned_positions,
    SurfaceSkinningPlan,
    TetrahedralSkinningPlan,
)
from phydrax.discretization.fem._rigid_coupling import (
    DeformableAttachmentAnchorSpec,
    UnifiedAttachmentSideState,
    UnifiedDeformableAttachmentPlan,
)
from phydrax.discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    QuantizedSubgridSDFPlan,
)
from phydrax.dynamics._plant import PlantRuntimeState, PlantStepContext
from phydrax.geometry import Sphere
from tests._support.assertions import assert_tree_equal
from tests._support.native_articulated import step_policy, zero_gravity


pytestmark = pytest.mark.strict_jax


def _free_pendulum_model(length: float = 1.0) -> NativeRobotModel:
    """Build a collision-free 3-D hinge pendulum with link COM at ``(length, 0, 0)``."""
    bodies = RobotNameIDMap(("base", "link"))
    link_id = int(bodies.ids[1])
    frames = RobotFramePlan(
        RobotNameIDMap(("tool",)),
        np.asarray([link_id], dtype=np.int64),
        np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    return lower_native_robot_tree(
        "free-pendulum",
        bodies,
        np.asarray([10.0, 1.0], dtype=np.float64),
        np.tile(0.01 * np.eye(3, dtype=np.float64), (2, 1, 1)),
        np.asarray([[0.0, 0.0, -1.0], [length, 0.0, 0.0]], dtype=np.float64),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (2, 1)),
        "base",
        (
            NativeTreeJoint(
                "swing",
                "hinge",
                "base",
                "link",
                anchor=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        frames,
        collision=None,
    )


def _six_tet_cube(
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    edge: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a positive-volume 6-tetrahedron cube with origin at vertex 0."""
    ox, oy, oz = origin
    verts = np.asarray(
        [
            [ox, oy, oz],
            [ox + edge, oy, oz],
            [ox, oy + edge, oz],
            [ox + edge, oy + edge, oz],
            [ox, oy, oz + edge],
            [ox + edge, oy, oz + edge],
            [ox, oy + edge, oz + edge],
            [ox + edge, oy + edge, oz + edge],
        ],
        dtype=np.float64,
    )
    tets = np.asarray(
        [
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ],
        dtype=np.int32,
    )
    return verts, tets


def _cloth_grid(
    nx: int = 2,
    ny: int = 2,
    lx: float = 0.6,
    ly: float = 0.6,
    z0: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a triangulated flat cloth patch in the z=z0 plane."""
    coords: list[tuple[float, float, float]] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            coords.append((lx * i / nx, ly * j / ny, z0))

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    tris: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            v00 = vid(i, j)
            v10 = vid(i + 1, j)
            v01 = vid(i, j + 1)
            v11 = vid(i + 1, j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return np.asarray(coords, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _sphere_obstacle(
    center: tuple[float, float, float],
    radius: float = 0.75,
) -> SubgridSDFContactGeometry:
    """Build a quantized subgrid SDF sphere obstacle at the requested world position."""
    sphere = Sphere((0.0, 0.0, 0.0), radius).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.15,
        linearity_tolerance=1.0e-5,
        lower_bound=(-1.2, -1.2, -1.2),
        upper_bound=(1.2, 1.2, 1.2),
    )
    sdf = build_quantized_subgrid_sdf(sphere, plan)
    return SubgridSDFContactGeometry(
        sdf,
        position=jnp.asarray(center, dtype=jnp.float64),
        orientation=jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
    )


def _step_ctx(state: PlantRuntimeState, dt: float) -> PlantStepContext:
    dt_arr = jnp.asarray(dt, dtype=state.time.dtype)
    return PlantStepContext(state.time, state.time + dt_arr, state.step_index)


def _prepare_tet_solver(
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    edge: float = 0.4,
    young_modulus: float = 1.5e4,
    pinned_vertices: tuple[int, ...] = (),
    substeps: int = 2,
    iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray, PreparedXPBDTetrahedral]:
    verts, tets = _six_tet_cube(origin=origin, edge=edge)
    mat = XPBDTetrahedralMaterial(
        jnp.asarray(young_modulus, dtype=jnp.float64),
        jnp.asarray(0.3, dtype=jnp.float64),
        jnp.asarray(500.0, dtype=jnp.float64),
        constitutive="neo-hookean",
        rayleigh_damping=jnp.asarray(1.0e-3, dtype=jnp.float64),
        linear_damping=jnp.asarray(0.5, dtype=jnp.float64),
    )
    fixed_mask = np.zeros((verts.shape[0],), dtype=np.bool_)
    if pinned_vertices:
        fixed_mask[np.asarray(pinned_vertices, dtype=np.int32)] = True
    solver = XPBDTetrahedralPlan(
        verts,
        tets,
        mat,
        fixed_mask=fixed_mask,
        substeps=substeps,
        solver_iterations=iterations,
    ).prepare()
    return verts, tets, solver


def _prepare_cloth_solver(
    *,
    young_modulus: float = 4.0e3,
    pinned_vertices: tuple[int, ...] = (),
    substeps: int = 2,
    iterations: int = 4,
    enable_self_collision: bool = False,
) -> tuple[np.ndarray, np.ndarray, PreparedXPBDShellCloth]:
    verts, tris = _cloth_grid()
    mat = XPBDShellClothMaterial.isotropic(
        jnp.asarray(young_modulus, dtype=jnp.float64),
        jnp.asarray(0.25, dtype=jnp.float64),
        thickness=jnp.asarray(0.005, dtype=jnp.float64),
        density=jnp.asarray(300.0, dtype=jnp.float64),
        bending_scale=jnp.asarray(1.0, dtype=jnp.float64),
        linear_damping=jnp.asarray(0.5, dtype=jnp.float64),
    )
    fixed_mask = np.zeros((verts.shape[0],), dtype=np.bool_)
    if pinned_vertices:
        fixed_mask[np.asarray(pinned_vertices, dtype=np.int32)] = True
    solver = XPBDShellClothPlan(
        verts,
        tris,
        mat,
        fixed_mask=fixed_mask,
        substeps=substeps,
        solver_iterations=iterations,
        enable_self_collision=enable_self_collision,
        contact_thickness=0.02 if enable_self_collision else 0.0,
    ).prepare()
    return verts, tris, solver


def test_xpbd_tet_plant_skinning_sdf_contact_and_element_filter() -> None:
    verts, tets, solver = _prepare_tet_solver(
        origin=(0.0, 0.0, 0.01),
        edge=0.4,
        young_modulus=2.0e4,
        substeps=3,
        iterations=4,
    )
    embedded_pts = np.asarray(
        [
            [0.2, 0.2, 0.06],
            [0.1, 0.1, 0.1],
            [0.3, 0.3, 0.25],
            [0.2, 0.2, 0.41],
        ],
        dtype=np.float64,
    )
    skinning = TetrahedralSkinningPlan(verts, tets, embedded_pts).prepare()
    # Sphere (radius 0.75, center z=-0.69) sits 0.005 m beneath the four bottom corners
    # (sqrt(0.2^2 + 0.2^2 + 0.70^2) - 0.75 ~= 0.005 m) and touches the skinned point at z=0.06.
    obstacle = _sphere_obstacle(center=(0.2, 0.2, -0.69), radius=0.75)

    plant = XPBDSoftPlant(
        solver,
        skinning=skinning,
        sdf_obstacles=(obstacle,),
        obstacle_body_ids=(20,),
        body_id=10,
        contact_offset=0.01,
        contact_compliance=1.0e-7,
        contact_friction=0.2,
    )
    assert plant.capabilities.profile_kind == "tetrahedral"
    plant.require_capabilities(
        (
            XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID,
            XPBD_SOFT_SKINNING_CAPABILITY_ID,
            XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID,
            XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID,
            XPBD_SOFT_DIFFERENTIABLE_CAPABILITY_ID,
        )
    )
    with pytest.raises(ValueError, match="unavailable"):
        plant.require_capabilities((XPBD_SOFT_SHELL_CLOTH_CAPABILITY_ID,))

    params = plant.bind_parameters()
    reset = plant.reset(
        jax.random.key(0),
        params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert bool(reset.successful)
    state = reset.accepted_state

    gravity_cmd = XPBDSoftCommand(
        jnp.zeros((8, 3), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
    )
    total_hits = 0
    last_res = None
    for _ in range(10):
        last_res = plant.step(_step_ctx(state, 0.01), state, gravity_cmd, params)
        assert bool(last_res.successful)
        assert bool(last_res.evidence.validity_report.all_within_regime)
        assert bool(last_res.evidence.xpbd.admissibility.eligible)
        total_hits += int(np.asarray(last_res.evidence.active_sdf_contacts))
        state = last_res.accepted_state

    assert last_res is not None
    assert total_hits > 0
    # Two-way Newton 3rd law: falling soft body exerts downward (-z) reaction on obstacle.
    reaction_force = np.asarray(
        state.payload.obstacle_reaction_force[0], dtype=np.float64
    )
    assert np.all(np.isfinite(reaction_force))
    assert reaction_force[2] < -1.0e-3
    assert np.all(np.isfinite(np.asarray(state.payload.obstacle_reaction_torque)))

    # Observation tracks deformed skinned coordinates identically.
    obs = plant.observe(state)
    assert bool(obs.finite)
    assert obs.skinned_positions is not None
    expected_skin = evaluate_skinned_positions(skinning, state.payload.positions)
    np.testing.assert_allclose(obs.skinned_positions, expected_skin, atol=1.0e-12)

    # Element filter excluding (body 10, body 20) suppresses SDF obstacle contact cleanly.
    excl_filter = DeformableElementFilterPlan(
        (ElementExclusionRule(10, "body", 20, "body"),)
    ).prepare()
    filtered_plant = XPBDSoftPlant(
        solver,
        skinning=skinning,
        element_filter=excl_filter,
        sdf_obstacles=(obstacle,),
        obstacle_body_ids=(20,),
        body_id=10,
        contact_offset=0.01,
    )
    filtered_plant.require_capabilities((XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID,))
    f_params = filtered_plant.bind_parameters()
    f_state = filtered_plant.reset(
        jax.random.key(1),
        f_params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    for _ in range(10):
        f_res = filtered_plant.step(
            _step_ctx(f_state, 0.01), f_state, gravity_cmd, f_params
        )
        assert bool(f_res.successful)
        assert int(np.asarray(f_res.evidence.active_sdf_contacts)) == 0
        f_state = f_res.accepted_state

    np.testing.assert_allclose(
        f_state.payload.obstacle_reaction_force,
        np.zeros((1, 3), dtype=np.float64),
        atol=1.0e-14,
    )
    # Filtered cube falls significantly deeper than SDF-blocked cube.
    blocked_min_z = float(np.min(np.asarray(state.payload.positions[:, 2])))
    free_min_z = float(np.min(np.asarray(f_state.payload.positions[:, 2])))
    assert blocked_min_z > free_min_z + 0.01

    # Also exercise collide_skinned_surface=True exact skinning-force pullback path.
    skinned_contact_plant = XPBDSoftPlant(
        solver,
        skinning=skinning,
        sdf_obstacles=(obstacle,),
        obstacle_body_ids=(20,),
        body_id=10,
        contact_offset=0.01,
        collide_skinned_surface=True,
    )
    sc_params = skinned_contact_plant.bind_parameters()
    sc_state = skinned_contact_plant.reset(
        jax.random.key(2),
        sc_params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    sc_hits = 0
    for _ in range(8):
        sc_res = skinned_contact_plant.step(
            _step_ctx(sc_state, 0.01), sc_state, gravity_cmd, sc_params
        )
        assert bool(sc_res.successful)
        sc_hits += int(np.asarray(sc_res.evidence.active_sdf_contacts))
        sc_state = sc_res.accepted_state
    assert sc_hits > 0


def test_xpbd_shell_cloth_plant_surface_skinning_filter_and_world_attachment() -> None:
    verts, tris, solver = _prepare_cloth_solver(
        young_modulus=5.0e3,
        substeps=3,
        iterations=5,
        enable_self_collision=True,
    )
    # Visual render vertices offset slightly along +z surface normal.
    render_pts = verts.copy()
    render_pts[:, 2] += 0.005
    skinning = SurfaceSkinningPlan(verts, tris, render_pts).prepare()
    elem_filter = DeformableElementFilterPlan(
        (
            ElementExclusionRule(
                1,
                "vertex",
                1,
                "triangle",
                left_indices=np.asarray([0], dtype=np.int32),
                right_indices=np.asarray([0], dtype=np.int32),
            ),
        ),
        triangle_meshes={1: tris},
    ).prepare()

    # Pin the two corners (0 and 2) to their initial world coordinates via unified attachment.
    pin_ids = np.asarray([0, 2], dtype=np.int32)
    att_plan = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.world(verts[pin_ids]),
        DeformableAttachmentAnchorSpec.vertex(pin_ids, vertex_count=verts.shape[0]),
        compliance=1.0e-9,
    )
    attachment = att_plan.prepare()

    plant = XPBDSoftPlant(
        solver,
        skinning=skinning,
        element_filter=elem_filter,
        attachment=attachment,
        attachment_counterpart_state=UnifiedAttachmentSideState(),
        body_id=1,
    )
    assert plant.capabilities.profile_kind == "shell-cloth"
    plant.require_capabilities(
        (
            XPBD_SOFT_SHELL_CLOTH_CAPABILITY_ID,
            XPBD_SOFT_SKINNING_CAPABILITY_ID,
            XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID,
            XPBD_SOFT_UNIFIED_ATTACHMENT_CAPABILITY_ID,
        )
    )

    params = plant.bind_parameters()
    state = plant.reset(
        jax.random.key(3),
        params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    cmd = XPBDSoftCommand(
        jnp.zeros((verts.shape[0], 3), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
    )
    for _ in range(8):
        res = plant.step(_step_ctx(state, 0.01), state, cmd, params)
        assert bool(res.successful)
        assert bool(res.evidence.validity_report.all_within_regime)
        assert bool(res.evidence.xpbd.admissibility.eligible)
        state = res.accepted_state

    final_pos = np.asarray(state.payload.positions, dtype=np.float64)
    # World-attached corners remain close to their targets; free edge drapes downward.
    np.testing.assert_allclose(final_pos[pin_ids], verts[pin_ids], atol=5.0e-3)
    assert float(np.mean(final_pos[6:, 2])) < float(verts[6, 2]) - 0.01

    obs = plant.observe(state)
    assert bool(obs.finite)
    assert obs.skinned_positions is not None
    expected_skin = evaluate_skinned_positions(skinning, state.payload.positions)
    np.testing.assert_allclose(obs.skinned_positions, expected_skin, atol=1.0e-12)


def test_hybrid_rigid_soft_articulated_link_and_xpbd_virtual_work_and_unified_attachment() -> (
    None
):
    # 1. Build 3-D articulated pendulum whose link COM is at (1.0, 0.0, 0.0).
    model = _free_pendulum_model(length=1.0)
    art_plan = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=zero_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
    )
    art_plant = prepare_articulated_plant(model, art_plan)
    link_body_id = int(model.body_names.ids[model.body_names.names.index("link")])

    # 2. Build 6-tet soft cube spanning [1.0, 1.4] x [-0.2, 0.2] x [-0.2, 0.2]
    #    so vertices [0, 2, 4, 6] on the x=1.0 face have exact centroid (1.0, 0.0, 0.0).
    verts, _, solver = _prepare_tet_solver(
        origin=(1.0, -0.2, -0.2),
        edge=0.4,
        young_modulus=2.0e4,
        substeps=2,
        iterations=3,
    )
    xpbd_plant = XPBDSoftPlant(solver)

    # 3. Verify exact 6-DOF virtual-work duality of DeformableAttachmentFrameBinding directly.
    binding = DeformableAttachmentFrameBinding.from_vertices(
        "soft-root", np.asarray([0, 2, 4, 6], dtype=np.int32), verts
    )
    assert binding.has_rotational_dof
    deformed_pos = jnp.asarray(verts, dtype=jnp.float64) + jnp.asarray(
        [
            [0.01, -0.02, 0.015],
            [0.02, 0.01, -0.01],
            [-0.01, 0.02, 0.01],
            [0.0, -0.01, 0.02],
            [0.015, 0.01, -0.02],
            [-0.01, -0.015, 0.01],
            [0.005, 0.015, 0.005],
            [-0.02, 0.01, -0.01],
        ],
        dtype=jnp.float64,
    )
    test_vel = jnp.asarray(
        [
            [0.2, -0.3, 0.1],
            [0.1, 0.4, -0.2],
            [-0.3, 0.2, 0.5],
            [0.4, -0.1, 0.2],
            [-0.2, 0.3, -0.4],
            [0.3, 0.1, 0.3],
            [0.1, -0.2, 0.4],
            [-0.1, 0.2, -0.3],
        ],
        dtype=jnp.float64,
    )
    frame = binding.frame_state(deformed_pos, test_vel)
    wrench_f = jnp.asarray((3.5, -2.25, 1.75), dtype=jnp.float64)
    wrench_m = jnp.asarray((-0.4, 0.8, -0.6), dtype=jnp.float64)
    f_nodal = binding.pullback_wrench(deformed_pos, wrench_f, wrench_m)
    np.testing.assert_allclose(jnp.sum(f_nodal, axis=0), wrench_f, atol=1.0e-12)
    total_moment = jnp.sum(
        jnp.cross(deformed_pos - frame.position[None, :], f_nodal), axis=0
    )
    np.testing.assert_allclose(total_moment, wrench_m, atol=1.0e-12)
    nodal_power = jnp.sum(f_nodal * test_vel)
    frame_power = jnp.dot(wrench_f, frame.linear_velocity) + jnp.dot(
        wrench_m, frame.angular_velocity
    )
    np.testing.assert_allclose(nodal_power, frame_power, atol=1.0e-12)

    # 4. Compose HybridRigidSoftPlant with both rigid-soft wrench route AND unified attachment.
    sync_policy = SynchronizedStepPolicy()
    rigid_port = PreparedArticulatedLinkPlantPort(
        art_plant, sync_policy, {"link-tip": link_body_id}
    )
    soft_port = PreparedXPBDDeformablePlantPort(xpbd_plant, sync_policy, (binding,))
    eye3 = jnp.eye(3, dtype=jnp.float64)
    zero3 = jnp.zeros((3,), dtype=jnp.float64)
    attachment_plan = RigidSoftAttachmentPlan(
        RigidFrameAttachmentPlan("link-tip", zero3, eye3),
        SoftEndpointAttachmentPlan("soft-root", zero3, eye3),
        position_tolerance=0.1,
        rotation_tolerance=0.1,
        velocity_tolerance=1.0,
        balance_tolerance=1.0e-10,
        power_tolerance=1.0e-10,
    )
    unified_att = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.articulation_link(
            np.asarray([link_body_id, link_body_id], dtype=np.int64),
            np.asarray([[0.0, -0.2, -0.2], [0.0, 0.2, -0.2]], dtype=np.float64),
        ),
        DeformableAttachmentAnchorSpec.vertex(
            np.asarray([0, 2], dtype=np.int32), vertex_count=verts.shape[0]
        ),
        compliance=1.0e-5,
    ).prepare(left_articulation=art_plant.model.articulation)

    hybrid = HybridRigidSoftPlant(
        art_plant,
        art_plant.bind_parameters(),
        rigid_port,
        ArticulatedPlantCommand(
            jnp.zeros((art_plant.model.articulation.nv,), dtype=jnp.float64)
        ),
        xpbd_plant,
        xpbd_plant.bind_parameters(),
        soft_port,
        xpbd_plant.zero_command(),
        (attachment_plan,),
        sync_policy,
        unified_attachments=(unified_att,),
    )
    reset = hybrid.reset(
        jax.random.key(7),
        hybrid.parameters,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert bool(reset.successful)
    state = reset.accepted_state

    # Step 1: apply non-zero wrench + articulation torque so rigid link & soft cube both move.
    cmd = HybridRigidSoftCommands(
        ArticulatedPlantCommand(jnp.asarray((0.5,), dtype=jnp.float64)),
        xpbd_plant.zero_command(),
        (
            AttachmentWrenchCommand(
                jnp.asarray((0.0, 2.0, 0.0), dtype=jnp.float64),
                jnp.asarray((0.0, 0.0, 0.1), dtype=jnp.float64),
                attachment_plan.attachment_id,
            ),
        ),
        hybrid.topology_id,
    )
    step1 = hybrid.step(_step_ctx(state, 0.005), state, cmd, hybrid.parameters)
    assert bool(step1.successful)
    route1 = step1.evidence.wrench_routes[0]
    assert bool(route1.balanced)
    assert bool(route1.power_conserving)
    assert float(jnp.linalg.norm(route1.force_balance_residual)) < 1.0e-12
    assert float(jnp.linalg.norm(route1.moment_balance_residual)) < 1.0e-12
    assert abs(float(route1.power_residual)) < 1.0e-12
    assert len(step1.evidence.unified_attachment_projections) == 1
    proj1 = step1.evidence.unified_attachment_projections[0]
    assert bool(proj1.valid)
    assert float(jnp.linalg.norm(proj1.force_balance)) < 1.0e-12
    assert float(jnp.linalg.norm(proj1.moment_balance)) < 1.0e-12

    # Step 2: from moved non-zero relative offset, unified attachment produces non-zero impulse & effort!
    cmd2 = HybridRigidSoftCommands(
        ArticulatedPlantCommand(jnp.asarray((0.5,), dtype=jnp.float64)),
        xpbd_plant.zero_command(),
        (
            AttachmentWrenchCommand(
                zero3,
                zero3,
                attachment_plan.attachment_id,
            ),
        ),
        hybrid.topology_id,
    )
    step2 = hybrid.step(
        _step_ctx(step1.accepted_state, 0.005),
        step1.accepted_state,
        cmd2,
        hybrid.parameters,
    )
    assert bool(step2.successful)
    proj2 = step2.evidence.unified_attachment_projections[0]
    assert bool(proj2.valid)
    assert proj2.left_pullback.generalized_effort is not None
    assert proj2.right_pullback.deformable_force is not None
    assert float(jnp.linalg.norm(proj2.force_balance)) < 1.0e-12
    assert float(jnp.linalg.norm(proj2.moment_balance)) < 1.0e-12
    assert float(jnp.linalg.norm(proj2.impulse)) > 0.0
    assert float(jnp.linalg.norm(proj2.left_pullback.generalized_effort)) > 0.0
    assert float(jnp.linalg.norm(proj2.right_pullback.deformable_force)) > 0.0
    assert float(jnp.linalg.norm(step2.accepted_state.payload.rigid.velocity)) > 0.0
    assert float(jnp.linalg.norm(step2.accepted_state.payload.soft.velocities)) > 0.0

    # Also verify PreparedXPBDDeformablePlantPort.apply_frame_wrenches preserves virtual work.
    applied = soft_port.apply_frame_wrenches(
        state.payload.soft,
        xpbd_plant.zero_command(),
        (FrameWrench(wrench_f, wrench_m, "soft-root"),),
    )
    np.testing.assert_allclose(
        jnp.sum(applied.nodal_forces, axis=0), wrench_f, atol=1.0e-12
    )


def test_xpbd_soft_plant_atomic_rollback_on_nan_and_invalid_commands_and_parameters() -> (
    None
):
    _, _, solver = _prepare_tet_solver(substeps=2, iterations=3)
    plant = XPBDSoftPlant(solver, max_nodal_force=15.0)
    params = plant.bind_parameters()
    reset = plant.reset(
        jax.random.key(11),
        params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    valid_cmd = XPBDSoftCommand(
        jnp.zeros((8, 3), dtype=jnp.float64).at[7, 2].set(5.0),
        jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
    )
    first = plant.step(
        _step_ctx(reset.accepted_state, 0.01), reset.accepted_state, valid_cmd, params
    )
    assert bool(first.successful)
    source = first.accepted_state

    # 1. NaN command triggers atomic rollback at AbstractDiscretePlant boundary.
    nan_cmd = XPBDSoftCommand(
        jnp.zeros((8, 3), dtype=jnp.float64).at[0, 0].set(jnp.nan),
        jnp.zeros((3,), dtype=jnp.float64),
    )
    nan_res = plant.step(_step_ctx(source, 0.01), source, nan_cmd, params)
    assert not bool(nan_res.successful)
    assert_tree_equal(nan_res.accepted_state, source)
    assert bool(jnp.all(jnp.isfinite(nan_res.candidate_state.payload.positions)))

    # 2. Finite command exceeding max_nodal_force triggers XPBDSoftStatus.INVALID_COMMAND rollback.
    over_cmd = XPBDSoftCommand(
        jnp.zeros((8, 3), dtype=jnp.float64).at[7, 2].set(50.0),
        jnp.zeros((3,), dtype=jnp.float64),
    )
    over_res = plant.step(_step_ctx(source, 0.01), source, over_cmd, params)
    assert not bool(over_res.successful)
    assert int(np.asarray(over_res.status)) == int(XPBDSoftStatus.INVALID_COMMAND)
    assert int(np.asarray(over_res.evidence.operation.status)) == int(
        RoboticsOperationStatus.INVALID_STATE
    )
    assert_tree_equal(over_res.accepted_state, source)

    # 3. Non-positive Young's modulus triggers XPBDSoftStatus.INVALID_PARAMETERS rollback.
    bad_params = plant.parameters_with(
        young_modulus=jnp.asarray(-100.0, dtype=jnp.float64)
    )
    bad_res = plant.step(_step_ctx(source, 0.01), source, valid_cmd, bad_params)
    assert not bool(bad_res.successful)
    assert int(np.asarray(bad_res.status)) == int(XPBDSoftStatus.INVALID_PARAMETERS)
    assert int(np.asarray(bad_res.evidence.operation.status)) == int(
        RoboticsOperationStatus.INVALID_STATE
    )
    assert_tree_equal(bad_res.accepted_state, source)


def test_xpbd_soft_plant_vmap_batching_and_selective_case_rollback() -> None:
    _, _, solver = _prepare_tet_solver(substeps=2, iterations=3)
    plant = XPBDSoftPlant(solver, case_ndim=1)
    params = plant.bind_parameters()
    batch_keys = jax.random.split(jax.random.key(21), 3)
    reset = plant.reset(
        batch_keys,
        params,
        case_shape=(3,),
        initial_time=jnp.zeros((3,), dtype=jnp.float64),
    )
    assert reset.successful.shape == (3,)
    assert bool(jnp.all(reset.successful))
    source = reset.accepted_state

    # Case 0: +12 N on vertex 7; Case 1: NaN command (must roll back); Case 2: -12 N on vertex 7.
    forces = jnp.zeros((3, 8, 3), dtype=jnp.float64)
    forces = forces.at[0, 7, 0].set(12.0)
    forces = forces.at[1, 0, 0].set(jnp.nan)
    forces = forces.at[2, 7, 0].set(-12.0)
    acc = jnp.zeros((3, 3), dtype=jnp.float64)
    cmd = XPBDSoftCommand(forces, acc)

    @jax.jit
    def jit_step(st: PlantRuntimeState, c: XPBDSoftCommand) -> Any:
        dt = jnp.full((3,), 0.01, dtype=jnp.float64)
        ctx = PlantStepContext(st.time, st.time + dt, st.step_index)
        return plant.step(ctx, st, c, params)

    res = jit_step(source, cmd)
    assert res.successful.shape == (3,)
    assert list(np.asarray(res.successful)) == [True, False, True]
    # Case 1 rolled back atomically; cases 0 and 2 advanced symmetrically in +x and -x.
    np.testing.assert_allclose(
        res.accepted_state.payload.positions[1],
        source.payload.positions[1],
        atol=0.0,
    )
    assert int(np.asarray(res.accepted_state.step_index[1])) == 0
    assert int(np.asarray(res.accepted_state.step_index[0])) == 1
    assert int(np.asarray(res.accepted_state.step_index[2])) == 1
    disp0 = float(
        res.accepted_state.payload.positions[0, 7, 0] - source.payload.positions[0, 7, 0]
    )
    disp2 = float(
        res.accepted_state.payload.positions[2, 7, 0] - source.payload.positions[2, 7, 0]
    )
    assert disp0 > 1.0e-5
    np.testing.assert_allclose(disp0, -disp2, rtol=1.0e-6, atol=1.0e-12)


@pytest.mark.parametrize("profile", ["tet", "cloth"], ids=["tetrahedral", "shell-cloth"])
def test_xpbd_soft_plant_differentiable_rollout_young_modulus_grad(profile: str) -> None:
    if profile == "tet":
        _, _, solver = _prepare_tet_solver(
            young_modulus=1.0e4,
            pinned_vertices=(0, 2, 4, 6),
            substeps=2,
            iterations=3,
        )
        plant = XPBDSoftPlant(solver)
        load = jnp.zeros((8, 3), dtype=jnp.float64).at[7, 0].set(25.0)
        e0 = jnp.asarray(1.0e4, dtype=jnp.float64)
        eps = 1.0
    else:
        _, _, solver = _prepare_cloth_solver(
            young_modulus=4.0e3,
            pinned_vertices=(0, 1, 2),
            substeps=2,
            iterations=4,
        )
        plant = XPBDSoftPlant(solver)
        load = jnp.zeros((9, 3), dtype=jnp.float64).at[8, 0].set(8.0)
        e0 = jnp.asarray(4.0e3, dtype=jnp.float64)
        eps = 0.5

    cmd = XPBDSoftCommand(load, jnp.asarray((0.0, 0.0, -2.0), dtype=jnp.float64))
    init_state = plant.reset(
        jax.random.key(33),
        plant.bind_parameters(),
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state

    def loss_fn(young_modulus: jax.Array) -> jax.Array:
        bound = plant.parameters_with(young_modulus=young_modulus)
        final_state, _ = plant.rollout_scan(
            init_state,
            jnp.asarray(0.01, dtype=jnp.float64),
            4,
            command=cmd,
            parameters=bound,
        )
        disp = final_state.payload.positions - init_state.payload.positions
        return jnp.sum(disp * disp)

    val, grad_ad = jax.value_and_grad(loss_fn)(e0)
    loss_plus = loss_fn(e0 + eps)
    loss_minus = loss_fn(e0 - eps)
    grad_fd = (loss_plus - loss_minus) / (2.0 * eps)

    assert np.isfinite(float(val))
    assert np.isfinite(float(grad_ad))
    # Stiffer material reduces displacement under fixed external load -> negative gradient.
    assert float(grad_ad) < -1.0e-12
    np.testing.assert_allclose(float(grad_ad), float(grad_fd), rtol=1.0e-4, atol=1.0e-10)


def test_fem_and_mpm_opt_in_unified_attachment_hooks_preserve_contact_free_manifests() -> (
    None
):
    # 1. FEMSoftPlant: contact-free manifest intact + opt-in attachment anchor & side state work.
    fem_pts = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=jnp.float64,
    )
    fem_mesh = phx.discretization.CellMesh.from_tetrahedra(
        fem_pts, jnp.asarray(((0, 1, 2, 3),), dtype=jnp.int32)
    )
    fem_disc = phx.discretization.FiniteElementPlan(
        fem_mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element("tetrahedron", 1),
            component_shape=(3,),
        ),
    ).prepare()
    fem_form = phx.equations.fem.linear_elasticity_form("u", 2.0, 1.0)
    fem_compiled = phx.equations.compile_finite_element_problem(fem_form, fem_disc)
    fem_init = FiniteElementDynamicsState(
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.zeros((4, 3), dtype=jnp.float64),
    )

    def fem_potential(time: Any, disp: Any, args: Any) -> Any:
        del time, args
        return 0.5 * jnp.sum(disp * fem_compiled.residual(disp))

    def fem_zero_work(prev: Any, cand: Any, args: Any) -> Any:
        del prev, cand, args
        return jnp.asarray(0.0, dtype=jnp.float64)

    fem_plan = prepare_finite_element_dynamics(
        fem_compiled,
        fem_init,
        jnp.asarray(0.1, dtype=jnp.float64),
        potential_energy=fem_potential,
        potential_energy_id="unit-xpbd-test-fem-potential",
        external_work=fem_zero_work,
        external_work_id="unit-xpbd-test-fem-zero-work",
    )
    fem_plant = FEMSoftPlant(
        fem_plan,
        fem_init,
        FEMSoftParameters({"scale": jnp.asarray(1.0, dtype=jnp.float64)}),
        FEMSoftLoadLayout(
            pressure_region_ids=("skin",),
            fiber_routes=(("fiber-a", "skin"),),
            body_force_region_ids=("bulk",),
            spatial_dimension=3,
        ),
        FEMSoftSensorLayout(
            displacement_regions=(("tip", (1, 2, 3)),),
            force_region_ids=(),
        ),
        constitutive_capability_id=FEM_LINEAR_ELASTICITY_CAPABILITY_ID,
    )
    # Contact-free manifest invariant remains strictly enforced.
    with pytest.raises(ValueError, match="unsupported"):
        fem_plant.require_capabilities((FEM_CONTACT_CAPABILITY_ID,))

    fem_desc = fem_plant.coupled_contact_profile_descriptor()
    assert fem_desc.base_contact_free is True
    assert fem_desc.coupled_attachment_supported is True
    assert fem_desc.coupled_sdf_contact_supported is True
    assert fem_desc.node_count == 4
    assert fem_desc.spatial_dimension == 3

    fem_state = fem_plant.reset(
        jax.random.key(41),
        fem_plant.parameters,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    fem_anchor = fem_plant.to_unified_attachment_anchor(displacement_region_id="tip")
    assert fem_anchor.kind == "vertex"
    assert fem_anchor.attachment_count == 3
    fem_side = fem_plant.unified_attachment_side_state(
        fem_state, inverse_masses=jnp.ones((4,), dtype=jnp.float64)
    )
    assert fem_side.positions is not None
    np.testing.assert_allclose(fem_side.positions, fem_pts, atol=1.0e-12)
    fem_att = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.world(fem_pts[jnp.asarray([1, 2, 3])] + 0.05),
        fem_anchor,
        compliance=1.0e-6,
    ).prepare()
    fem_proj = fem_att.project(
        UnifiedAttachmentSideState(),
        fem_side,
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    assert bool(fem_proj.valid)
    assert fem_proj.right_position_delta is not None
    assert float(jnp.linalg.norm(fem_proj.right_position_delta)) > 0.0

    # 2. MPMSoftPlant (3-D): contact-free manifest intact + opt-in attachment hook works.
    dim = 3
    n_particles = 4
    axes = tuple(
        phx.discretization.UniformAxisSpec(6, periodic=True, endpoint=False)
        for _ in range(dim)
    )
    grid = phx.discretization.TensorGridPlan(axes, axis_names=("x", "y", "z")).prepare(
        jnp.asarray(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), dtype=jnp.float64)
    )
    vol = jnp.full((n_particles,), 0.01, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(n_particles, dtype=jnp.int32), vol, ambient_dimension=dim
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid,
        assignment=phx.discretization.TensorBSplineSplatAssignment(2),
        boundary="reject",
    ).prepare(particles)
    domain = phx.discretization.MPMParticleDomainPlan(
        jnp.asarray(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), dtype=jnp.float64),
        periodic=(True, True, True),
        support_margin=0.0,
    )
    mat = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(dim)
    mat_params = phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        2.0, 8.0
    )

    def mpm_accel(time: Any, pos: Any, vel: Any, command: Any) -> Any:
        del time, vel
        return jnp.broadcast_to(jnp.asarray(command, dtype=pos.dtype), pos.shape)

    mpm_ir = phx.equations.MaterialPointProblemIR(
        "soft-robot-mpm-3d",
        mat,
        external_acceleration=mpm_accel,
        external_acceleration_id="soft-robot-3d-uniform-accel",
    )
    mpm_compiled = phx.equations.compile_material_point_problem(
        mpm_ir,
        particles,
        splat,
        phx.discretization.ExplicitMPMMethodPlan(),
        domain,
    )
    mpm_args = phx.equations.MaterialPointArguments(
        mat_params, jnp.zeros((dim,), dtype=jnp.float64)
    )
    p_pos = jnp.asarray(
        (
            (0.25, 0.25, 0.25),
            (0.45, 0.25, 0.25),
            (0.25, 0.45, 0.25),
            (0.25, 0.25, 0.45),
        ),
        dtype=jnp.float64,
    )
    p_vel = jnp.zeros_like(p_pos)
    mpm_runtime = mpm_compiled.initialize_state(p_pos, p_vel, vol, mpm_args)
    mpm_plant = MPMSoftPlant(mpm_compiled, mpm_runtime, mpm_args)

    # Contact-free manifest invariant remains strictly enforced.
    assert mpm_plant.profile.capability("contact").supported is False
    with pytest.raises(BackendUnavailableError):
        mpm_plant.require_features(("contact",))

    mpm_desc = mpm_plant.coupled_contact_profile_descriptor()
    assert mpm_desc.base_contact_free is True
    assert mpm_desc.coupled_attachment_supported is True
    assert mpm_desc.coupled_sdf_contact_supported is True
    assert mpm_desc.particle_capacity == n_particles
    assert mpm_desc.active_particle_count == n_particles
    assert mpm_desc.spatial_dimension == 3

    mpm_state = mpm_plant.reset(
        jax.random.key(42),
        mpm_plant.parameters,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    mpm_anchor = mpm_plant.to_unified_attachment_anchor(
        np.asarray([0, 1], dtype=np.int32)
    )
    mpm_side = mpm_plant.unified_attachment_side_state(mpm_state)
    mpm_att = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.world(p_pos[:2] + 0.02),
        mpm_anchor,
        compliance=1.0e-6,
    ).prepare()
    mpm_proj = mpm_att.project(
        UnifiedAttachmentSideState(),
        mpm_side,
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    assert bool(mpm_proj.valid)
    assert mpm_proj.right_position_delta is not None
    assert float(jnp.linalg.norm(mpm_proj.right_position_delta)) > 0.0


def test_xpbd_soft_plant_sdf_contact_compliance_iteration_independent() -> None:
    """Accumulated SDF contact multipliers keep reaction force stable across iterations."""
    obstacle = _sphere_obstacle(center=(0.2, 0.2, -0.71), radius=0.75)
    reaction_z: dict[int, float] = {}
    for n_iter in (4, 10, 20):
        _, _, solver = _prepare_tet_solver(
            origin=(0.0, 0.0, 0.0),
            edge=0.4,
            young_modulus=2.0e4,
            substeps=2,
            iterations=n_iter,
        )
        plant = XPBDSoftPlant(
            solver,
            sdf_obstacles=(obstacle,),
            obstacle_body_ids=(20,),
            body_id=10,
            contact_offset=0.02,
            contact_compliance=1.0e-3,
            contact_friction=0.0,
        )
        params = plant.bind_parameters()
        state = plant.reset(
            jax.random.key(101),
            params,
            initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        ).accepted_state
        cmd = XPBDSoftCommand(
            jnp.zeros((8, 3), dtype=jnp.float64),
            jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
        )
        res = plant.step(_step_ctx(state, 0.01), state, cmd, params)
        assert bool(res.successful)
        assert int(np.asarray(res.evidence.active_sdf_contacts)) > 0
        reaction_z[n_iter] = float(
            np.asarray(res.accepted_state.payload.obstacle_reaction_force[0, 2])
        )

    assert reaction_z[4] < -1.0
    assert reaction_z[10] < -1.0
    assert reaction_z[20] < -1.0
    # Converged compliant reaction must NOT scale linearly with solver_iterations!
    assert reaction_z[20] == pytest.approx(reaction_z[10], rel=0.05)
    assert reaction_z[10] == pytest.approx(reaction_z[4], rel=0.15)


def test_xpbd_soft_plant_skinned_sdf_friction_and_element_filter_space() -> None:
    """Skinned SDF contact applies Coulomb friction pullback and simulation-space filtering."""
    verts, tets, solver = _prepare_tet_solver(
        origin=(0.0, 0.0, 0.005),
        edge=0.4,
        young_modulus=2.5e4,
        substeps=2,
        iterations=6,
    )
    # Place 4 skinned query vertices near the bottom corners and 1 near the top center.
    skinned_pts = np.asarray(
        [
            [0.05, 0.05, 0.01],
            [0.35, 0.05, 0.01],
            [0.05, 0.35, 0.01],
            [0.35, 0.35, 0.01],
            [0.2, 0.2, 0.38],
        ],
        dtype=np.float64,
    )
    skinning = TetrahedralSkinningPlan(verts, tets, skinned_pts).prepare()
    # Sphere top sits at z = 0.04 -> bottom skinned points penetrate immediately.
    obstacle = _sphere_obstacle(center=(0.2, 0.2, -0.71), radius=0.75)

    # 1. Tangential Coulomb friction on collide_skinned_surface=True resists lateral sliding.
    slide_cmd = XPBDSoftCommand(
        jnp.zeros((8, 3), dtype=jnp.float64),
        jnp.asarray((12.0, 0.0, -20.0), dtype=jnp.float64),
    )
    com_x_by_mu: dict[float, float] = {}
    rx_sum_by_mu: dict[float, float] = {}
    for mu_f in (0.0, 0.8):
        plant = XPBDSoftPlant(
            solver,
            skinning=skinning,
            sdf_obstacles=(obstacle,),
            obstacle_body_ids=(20,),
            body_id=10,
            contact_offset=0.01,
            contact_compliance=1.0e-6,
            contact_friction=mu_f,
            collide_skinned_surface=True,
        )
        params = plant.bind_parameters()
        state = plant.reset(
            jax.random.key(201),
            params,
            initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        ).accepted_state
        rx_total = 0.0
        for _ in range(4):
            res = plant.step(_step_ctx(state, 0.01), state, slide_cmd, params)
            assert bool(res.successful)
            rx_total += float(
                np.asarray(res.accepted_state.payload.obstacle_reaction_force[0, 0])
            )
            state = res.accepted_state
        obs = plant.observe(state)
        com_x_by_mu[mu_f] = float(np.asarray(obs.center_of_mass[0]))
        rx_sum_by_mu[mu_f] = rx_total

    assert com_x_by_mu[0.8] < com_x_by_mu[0.0] - 1.0e-4
    # Sliding soft cube pushes obstacle along +x via Coulomb friction reaction.
    assert rx_sum_by_mu[0.8] > 1.0e-2
    assert abs(rx_sum_by_mu[0.0]) < abs(rx_sum_by_mu[0.8])

    # 2. Element filter excludes bound simulation tetrahedra (NOT skinned vertex indices!).
    bound_tets = np.asarray(skinning.tet_indices, dtype=np.int32)
    bottom_tets = sorted({int(t) for t in bound_tets[:4]})
    other_tets = [t for t in range(tets.shape[0]) if t not in bottom_tets]
    assert len(other_tets) >= 1

    # Excluding all tetrahedra owning the bottom skinned vertices suppresses all contacts.
    excl_bottom = DeformableElementFilterPlan(
        (
            ElementExclusionRule(
                10,
                "tetrahedron",
                20,
                "body",
                left_indices=np.asarray(bottom_tets, dtype=np.int32),
            ),
        ),
        tetrahedral_meshes={10: tets},
    ).prepare()
    plant_excl_bot = XPBDSoftPlant(
        solver,
        skinning=skinning,
        element_filter=excl_bottom,
        sdf_obstacles=(obstacle,),
        obstacle_body_ids=(20,),
        body_id=10,
        contact_offset=0.01,
        collide_skinned_surface=True,
    )
    st_eb = plant_excl_bot.reset(
        jax.random.key(202),
        plant_excl_bot.bind_parameters(),
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    res_eb = plant_excl_bot.step(
        _step_ctx(st_eb, 0.01), st_eb, slide_cmd, plant_excl_bot.bind_parameters()
    )
    assert bool(res_eb.successful)
    assert int(np.asarray(res_eb.evidence.active_sdf_contacts)) == 0

    # Excluding only an unrelated tet does NOT suppress bottom skinned contacts!
    excl_other = DeformableElementFilterPlan(
        (
            ElementExclusionRule(
                10,
                "tetrahedron",
                20,
                "body",
                left_indices=np.asarray([other_tets[0]], dtype=np.int32),
            ),
        ),
        tetrahedral_meshes={10: tets},
    ).prepare()
    plant_excl_oth = XPBDSoftPlant(
        solver,
        skinning=skinning,
        element_filter=excl_other,
        sdf_obstacles=(obstacle,),
        obstacle_body_ids=(20,),
        body_id=10,
        contact_offset=0.01,
        collide_skinned_surface=True,
    )
    st_eo = plant_excl_oth.reset(
        jax.random.key(203),
        plant_excl_oth.bind_parameters(),
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    res_eo = plant_excl_oth.step(
        _step_ctx(st_eo, 0.01), st_eo, slide_cmd, plant_excl_oth.bind_parameters()
    )
    assert bool(res_eo.successful)
    assert int(np.asarray(res_eo.evidence.active_sdf_contacts)) > 0


def test_xpbd_soft_plant_reset_density_override_attachment_evidence_and_linear_blend() -> (
    None
):
    """propose_reset honors density override, attachment evidence reports applied impulse, and linear-blend acts."""
    # 1. propose_reset respects parameters.density override identically to step.
    verts, tets, solver = _prepare_tet_solver(substeps=2, iterations=4)
    init_vel = jnp.broadcast_to(
        jnp.asarray((0.5, -0.25, 0.1), dtype=jnp.float64), verts.shape
    )
    plant = XPBDSoftPlant(solver, initial_velocities=init_vel)
    base_params = plant.bind_parameters()
    heavy_params = plant.parameters_with(
        density=jnp.asarray(1250.0, dtype=jnp.float64),
        linear_damping=jnp.asarray(0.0, dtype=jnp.float64),
    )
    reset_base = plant.reset(
        jax.random.key(301),
        base_params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    reset_heavy = plant.reset(
        jax.random.key(302),
        heavy_params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert bool(reset_base.successful) and bool(reset_heavy.successful)
    mom_base = np.asarray(reset_base.evidence.observation.linear_momentum)
    mom_heavy = np.asarray(reset_heavy.evidence.observation.linear_momentum)
    np.testing.assert_allclose(mom_heavy, 2.5 * mom_base, rtol=1.0e-12, atol=1.0e-12)
    step_heavy = plant.step(
        _step_ctx(reset_heavy.accepted_state, 0.01),
        reset_heavy.accepted_state,
        plant.zero_command(),
        heavy_params,
    )
    assert bool(step_heavy.successful)
    np.testing.assert_allclose(
        np.asarray(step_heavy.evidence.accepted_observation.linear_momentum),
        mom_heavy,
        rtol=1.0e-10,
        atol=1.0e-10,
    )

    # 2. Internal attachment evidence reports actual applied solver-loop impulse (not a phantom call).
    pin_ids = np.asarray([0, 2], dtype=np.int32)
    attachment = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.world(verts[pin_ids]),
        DeformableAttachmentAnchorSpec.vertex(pin_ids, vertex_count=verts.shape[0]),
        compliance=1.0e-6,
    ).prepare()
    att_plant = XPBDSoftPlant(
        solver,
        attachment=attachment,
        attachment_counterpart_state=UnifiedAttachmentSideState(),
    )
    att_params = att_plant.bind_parameters()
    att_state = att_plant.reset(
        jax.random.key(303),
        att_params,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
    ).accepted_state
    grav_cmd = XPBDSoftCommand(
        jnp.zeros((8, 3), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
    )
    att_res = att_plant.step(_step_ctx(att_state, 0.01), att_state, grav_cmd, att_params)
    assert bool(att_res.successful)
    proj = att_res.evidence.attachment_projection
    assert proj is not None
    assert bool(proj.valid)
    applied_mult = np.asarray(att_res.accepted_state.payload.attachment_multipliers)
    assert float(np.linalg.norm(applied_mult)) > 1.0e-5
    np.testing.assert_allclose(np.asarray(proj.impulse), applied_mult, atol=1.0e-12)
    np.testing.assert_allclose(
        np.asarray(proj.updated_multipliers), applied_mult, atol=1.0e-12
    )

    # 3. velocity_averaging="linear-blend" damps elastic snap-back inside XPBDSoftPlant.
    mat_nodamp = XPBDTetrahedralMaterial(
        2.5e4, 0.3, 500.0, constitutive="neo-hookean", linear_damping=0.0
    )
    fixed_face = np.asarray(
        [True, False, True, False, True, False, True, False], dtype=np.bool_
    )
    stretched = verts.copy()
    stretched[:, 0] *= 1.4
    speeds: dict[str, float] = {}
    for mode in ("none", "linear-blend"):
        s_mode = XPBDTetrahedralPlan(
            verts,
            tets,
            mat_nodamp,
            fixed_mask=fixed_face,
            substeps=2,
            solver_iterations=8,
            velocity_averaging=mode,
        ).prepare()
        p_mode = XPBDSoftPlant(s_mode, initial_positions=stretched)
        st0 = p_mode.reset(
            jax.random.key(304),
            p_mode.bind_parameters(),
            initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        ).accepted_state
        r_mode = p_mode.step(
            _step_ctx(st0, 0.01), st0, p_mode.zero_command(), p_mode.bind_parameters()
        )
        assert bool(r_mode.successful)
        speeds[mode] = float(jnp.linalg.norm(r_mode.accepted_state.payload.velocities))
    assert speeds["none"] > 0.5
    assert speeds["linear-blend"] < 0.85 * speeds["none"]
