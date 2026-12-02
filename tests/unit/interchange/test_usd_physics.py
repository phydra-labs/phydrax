#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the bounded bidirectional OpenUSD Physics interchange adapter."""

from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._publication import PublicationReceipt
from phydrax.applications.robotics._native_model import ArticulatedPrimitiveKind
from phydrax.discretization.contact._element_filter import pack_element_filter_key
from phydrax.discretization.particle._articulated_multidof_laws import (
    D6JointLimitPlan,
    MultiDOFJointDampingPlan,
    MultiDOFJointDrivePlan,
    MultiDOFJointFrictionPlan,
    MultiDOFVelocityLimitPlan,
    SwingConeLimitPlan,
    SwingPyramidLimitPlan,
)
from phydrax.interchange._report import (
    AdapterLoss,
    AdapterStatus,
    AdapterWaiver,
)
from phydrax.interchange._usd_physics import (
    _parse_pxr_binary_bytes,
    _scan_pxr_external_arcs,
    adapt_usd_physics_deformable,
    adapt_usd_physics_robot,
    read_usd_physics,
    usd_physics_document_from_deformable,
    usd_physics_document_from_robot,
    usd_pxr_availability,
    UsdPhysicsAdapterError,
    UsdPhysicsAttachmentSpec,
    UsdPhysicsBodySpec,
    UsdPhysicsColliderSpec,
    UsdPhysicsDeformableMaterialSpec,
    UsdPhysicsDeformableSpec,
    UsdPhysicsDriveEnvelopeSpec,
    UsdPhysicsElementFilterSpec,
    UsdPhysicsFixedTendonAxisSpec,
    UsdPhysicsFixedTendonSpec,
    UsdPhysicsJointDriveSpec,
    UsdPhysicsJointLimitSpec,
    UsdPhysicsJointSpec,
    UsdPhysicsMaterialSpec,
    UsdPhysicsMimicSpec,
    UsdPhysicsPolicy,
    UsdPhysicsSceneDocument,
    UsdPhysicsSceneSettings,
    UsdPhysicsSdfCollisionSpec,
    UsdPhysicsSpatialTendonAttachmentSpec,
    UsdPhysicsSpatialTendonSpec,
    write_usd_physics,
)


_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "usd_physics"
    / "pendulum_freefall.usda"
)


def _unit_box_mesh(
    hx: float = 0.25, hy: float = 0.25, hz: float = 0.25
) -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    points = (
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    )
    tris = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (2, 3, 7),
        (2, 7, 6),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    )
    counts = tuple(3 for _ in tris)
    indices = tuple(idx for tri in tris for idx in tri)
    return points, counts, indices


def _convex_tetra_mesh() -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    points = (
        (0.0, 0.0, 0.0),
        (0.3, 0.0, 0.0),
        (0.0, 0.3, 0.0),
        (0.0, 0.0, 0.3),
    )
    tris = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))
    counts = tuple(3 for _ in tris)
    indices = tuple(idx for tri in tris for idx in tri)
    return points, counts, indices


def _nonconvex_l_prism_mesh() -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    """Build a closed L-shaped prism with an interior reflex corner."""
    ring = (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.4),
        (0.4, 0.4),
        (0.4, 1.0),
        (0.0, 1.0),
    )
    bottom = tuple((x, y, 0.0) for x, y in ring)
    top = tuple((x, y, 0.5) for x, y in ring)
    points = bottom + top
    tris: list[tuple[int, int, int]] = [
        (0, 2, 1),
        (0, 3, 2),
        (0, 4, 3),
        (0, 5, 4),
        (6, 7, 8),
        (6, 8, 9),
        (6, 9, 10),
        (6, 10, 11),
    ]
    n = len(ring)
    for i in range(n):
        j = (i + 1) % n
        tris.append((i, j, n + j))
        tris.append((i, n + j, n + i))
    counts = tuple(3 for _ in tris)
    indices = tuple(idx for tri in tris for idx in tri)
    return points, counts, indices


def _build_full_robot_document() -> UsdPhysicsSceneDocument:
    mat = UsdPhysicsMaterialSpec(
        "/World/Materials/Rubber",
        static_friction=0.75,
        dynamic_friction=0.55,
        restitution=0.15,
        torsional_friction=0.08,
        rolling_friction=0.04,
    )
    bodies = (
        UsdPhysicsBodySpec(
            "/World/Bot/Base",
            "Base",
            position=(0.0, 0.0, 1.0),
            mass=5.0,
            diagonal_inertia=(0.2, 0.2, 0.2),
            kinematic=True,
            is_articulation_root=True,
        ),
        UsdPhysicsBodySpec(
            "/World/Bot/FixedLink",
            "FixedLink",
            position=(0.5, 0.0, 1.0),
            mass=1.2,
            diagonal_inertia=(0.05, 0.05, 0.05),
        ),
        UsdPhysicsBodySpec(
            "/World/Bot/Arm1",
            "Arm1",
            position=(1.0, 0.0, 1.0),
            mass=1.5,
            diagonal_inertia=(0.06, 0.06, 0.06),
        ),
        UsdPhysicsBodySpec(
            "/World/Bot/Arm2",
            "Arm2",
            position=(1.6, 0.0, 1.0),
            mass=1.0,
            diagonal_inertia=(0.04, 0.04, 0.04),
        ),
        UsdPhysicsBodySpec(
            "/World/Bot/Slider",
            "Slider",
            position=(0.5, 0.6, 1.0),
            mass=0.8,
            diagonal_inertia=(0.03, 0.03, 0.03),
        ),
        UsdPhysicsBodySpec(
            "/World/Bot/WristBall",
            "WristBall",
            position=(1.6, 0.5, 1.0),
            mass=0.7,
            diagonal_inertia=(0.02, 0.02, 0.02),
        ),
        UsdPhysicsBodySpec(
            "/World/Bot/D6End",
            "D6End",
            position=(1.6, 1.0, 1.0),
            mass=0.6,
            diagonal_inertia=(0.02, 0.02, 0.02),
        ),
    )
    tet_pts, tet_counts, tet_inds = _convex_tetra_mesh()
    box_pts, box_counts, box_inds = _unit_box_mesh(0.2, 0.2, 0.2)
    colliders = (
        UsdPhysicsColliderSpec(
            "/World/Bot/Base/ColSphere",
            "/World/Bot/Base",
            "sphere",
            radius=0.15,
            material_path=mat.path,
        ),
        UsdPhysicsColliderSpec(
            "/World/Bot/FixedLink/ColCapsule",
            "/World/Bot/FixedLink",
            "capsule",
            radius=0.08,
            height=0.3,
            axis="Z",
            material_path=mat.path,
        ),
        UsdPhysicsColliderSpec(
            "/World/Bot/Arm1/ColCube",
            "/World/Bot/Arm1",
            "cube",
            size=0.25,
            scale=(1.2, 0.8, 0.6),
            material_path=mat.path,
        ),
        UsdPhysicsColliderSpec(
            "/World/Bot/Arm2/ColCyl",
            "/World/Bot/Arm2",
            "cylinder",
            radius=0.07,
            height=0.24,
            axis="Z",
            material_path=mat.path,
        ),
        UsdPhysicsColliderSpec(
            "/World/Bot/Slider/ColCone",
            "/World/Bot/Slider",
            "cone",
            radius=0.09,
            height=0.22,
            axis="Z",
            material_path=mat.path,
        ),
        UsdPhysicsColliderSpec(
            "/World/Bot/WristBall/ColHull",
            "/World/Bot/WristBall",
            "mesh",
            points=tet_pts,
            face_vertex_counts=tet_counts,
            face_vertex_indices=tet_inds,
            approximation="convexHull",
            material_path=mat.path,
        ),
        UsdPhysicsColliderSpec(
            "/World/Bot/D6End/ColSdf",
            "/World/Bot/D6End",
            "mesh",
            points=box_pts,
            face_vertex_counts=box_counts,
            face_vertex_indices=box_inds,
            approximation="sdf",
            sdf_spec=UsdPhysicsSdfCollisionSpec(
                sdf_resolution=16,
                sdf_subgrid_resolution=4,
                sdf_bits_per_subgrid_pixel=16,
                sdf_narrow_band_thickness=0.05,
            ),
            material_path=mat.path,
        ),
    )
    rev1_env = UsdPhysicsDriveEnvelopeSpec(
        max_actuator_velocity=4.0,
        velocity_dependent_resistance=0.25,
        speed_effort_gradient=0.5,
    )
    pris_env = UsdPhysicsDriveEnvelopeSpec(
        max_actuator_velocity=2.0,
        velocity_dependent_resistance=0.1,
        speed_effort_gradient=0.3,
    )
    joints = (
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JFixed",
            "JFixed",
            "fixed",
            "/World/Bot/Base",
            "/World/Bot/FixedLink",
            local_pos0=(0.5, 0.0, 0.0),
            local_pos1=(0.0, 0.0, 0.0),
        ),
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JRev1",
            "JRev1",
            "revolute",
            "/World/Bot/FixedLink",
            "/World/Bot/Arm1",
            local_pos0=(0.25, 0.0, 0.0),
            local_pos1=(-0.25, 0.0, 0.0),
            axis="Y",
            lower_limit=-1.2,
            upper_limit=1.2,
            damping=0.15,
            friction=0.05,
            armature=0.02,
            max_joint_velocity=6.0,
            drives=(
                UsdPhysicsJointDriveSpec(
                    "angular",
                    stiffness=25.0,
                    damping=2.5,
                    max_force=40.0,
                    target_position=0.2,
                    target_velocity=0.0,
                    performance_envelope=rev1_env,
                ),
            ),
        ),
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JRev2",
            "JRev2",
            "revolute",
            "/World/Bot/Arm1",
            "/World/Bot/Arm2",
            local_pos0=(0.3, 0.0, 0.0),
            local_pos1=(-0.3, 0.0, 0.0),
            axis="Y",
            lower_limit=-1.0,
            upper_limit=1.0,
            damping=0.08,
            armature=0.01,
        ),
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JPris",
            "JPris",
            "prismatic",
            "/World/Bot/FixedLink",
            "/World/Bot/Slider",
            local_pos0=(0.0, 0.3, 0.0),
            local_pos1=(0.0, -0.3, 0.0),
            axis="Y",
            lower_limit=-0.4,
            upper_limit=0.4,
            damping=0.2,
            armature=0.015,
            drives=(
                UsdPhysicsJointDriveSpec(
                    "linear",
                    stiffness=30.0,
                    damping=3.0,
                    max_force=50.0,
                    target_position=0.1,
                    performance_envelope=pris_env,
                ),
            ),
        ),
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JBall",
            "JBall",
            "spherical",
            "/World/Bot/Arm2",
            "/World/Bot/WristBall",
            local_pos0=(0.0, 0.25, 0.0),
            local_pos1=(0.0, -0.25, 0.0),
            axis="X",
            cone_angle0_limit=0.7,
            cone_angle1_limit=0.6,
            drives=(
                UsdPhysicsJointDriveSpec(
                    "slerp",
                    stiffness=12.0,
                    damping=1.2,
                    max_force=15.0,
                ),
            ),
        ),
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JD6",
            "JD6",
            "d6",
            "/World/Bot/WristBall",
            "/World/Bot/D6End",
            local_pos0=(0.0, 0.25, 0.0),
            local_pos1=(0.0, -0.25, 0.0),
            limits=(
                UsdPhysicsJointLimitSpec("transX", low=-0.2, high=0.2),
                UsdPhysicsJointLimitSpec("transY", low=1.0, high=-1.0),
                UsdPhysicsJointLimitSpec("transZ", low=1.0, high=-1.0),
                UsdPhysicsJointLimitSpec("rotX", low=-0.5, high=0.5),
                UsdPhysicsJointLimitSpec("rotY", low=-0.4, high=0.4),
                UsdPhysicsJointLimitSpec("rotZ", low=-0.4, high=0.4),
            ),
            drives=(
                UsdPhysicsJointDriveSpec(
                    "transX", stiffness=10.0, damping=1.0, max_force=20.0
                ),
                UsdPhysicsJointDriveSpec(
                    "slerp", stiffness=8.0, damping=0.8, max_force=12.0
                ),
            ),
        ),
        UsdPhysicsJointSpec(
            "/World/Bot/Joints/JDistLoop",
            "JDistLoop",
            "distance",
            "/World/Bot/Slider",
            "/World/Bot/Arm2",
            local_pos0=(0.0, 0.0, 0.0),
            local_pos1=(0.0, 0.0, 0.0),
            min_distance=0.5,
            max_distance=1.5,
            exclude_from_articulation=True,
        ),
    )
    mimics = (
        UsdPhysicsMimicSpec(
            "/World/Bot/Joints/JRev2",
            "/World/Bot/Joints/JRev1",
            axis="rotY",
            gearing=-0.5,
            offset=0.1,
            natural_frequency=15.0,
            damping_ratio=0.8,
        ),
    )
    fixed_tendons = (
        UsdPhysicsFixedTendonSpec(
            "FingerCoupler",
            "/World/Bot/Joints/JRev1",
            (
                UsdPhysicsFixedTendonAxisSpec("/World/Bot/Joints/JRev1", gearing=1.0),
                UsdPhysicsFixedTendonAxisSpec("/World/Bot/Joints/JRev2", gearing=0.5),
            ),
            offset=0.05,
            rest_length=0.2,
            lower_limit=-0.8,
            upper_limit=0.8,
            stiffness=18.0,
            damping=1.5,
            limit_stiffness=50.0,
            limit_damping=2.0,
        ),
    )
    spatial_tendons = (
        UsdPhysicsSpatialTendonSpec(
            "ArmCable",
            (
                UsdPhysicsSpatialTendonAttachmentSpec(
                    "ArmCable",
                    "root",
                    "/World/Bot/FixedLink",
                    local_position=(0.1, 0.0, 0.05),
                ),
                UsdPhysicsSpatialTendonAttachmentSpec(
                    "ArmCable_mid",
                    "intermediate",
                    "/World/Bot/Arm1",
                    local_position=(0.0, 0.0, 0.05),
                    parent_body_path="/World/Bot/FixedLink",
                    parent_attachment_name="ArmCable",
                ),
                UsdPhysicsSpatialTendonAttachmentSpec(
                    "ArmCable_leaf",
                    "leaf",
                    "/World/Bot/Arm2",
                    local_position=(0.0, 0.0, 0.05),
                    parent_body_path="/World/Bot/Arm1",
                    parent_attachment_name="ArmCable_mid",
                ),
            ),
            offset=0.0,
            rest_length=1.0,
            lower_limit=0.5,
            upper_limit=1.6,
            stiffness=20.0,
            damping=1.0,
            limit_stiffness=60.0,
            limit_damping=2.5,
        ),
    )
    return UsdPhysicsSceneDocument(
        default_prim="World",
        meters_per_unit=1.0,
        up_axis="Z",
        scene=UsdPhysicsSceneSettings(
            gravity_direction=(0.0, 0.0, -1.0), gravity_magnitude=9.81
        ),
        materials=(mat,),
        bodies=bodies,
        colliders=colliders,
        joints=joints,
        mimics=mimics,
        fixed_tendons=fixed_tendons,
        spatial_tendons=spatial_tendons,
    )


def _build_deformable_document() -> UsdPhysicsSceneDocument:
    anchor = UsdPhysicsBodySpec(
        "/World/Anchor",
        "Anchor",
        position=(0.0, 0.0, 1.0),
        mass=2.0,
        diagonal_inertia=(0.1, 0.1, 0.1),
        kinematic=True,
    )
    vol_mat = UsdPhysicsDeformableMaterialSpec(
        "/World/Materials/SoftGel",
        youngs_modulus=5.0e4,
        poissons_ratio=0.35,
        density=1100.0,
        damping=0.02,
    )
    surf_mat = UsdPhysicsDeformableMaterialSpec(
        "/World/Materials/Fabric",
        youngs_modulus=1.0e5,
        poissons_ratio=0.25,
        density=400.0,
        damping=0.01,
        thickness=0.004,
        bending_scale=0.15,
        bending_damping=0.005,
    )
    tet_pts = (
        (0.0, 0.0, 1.0),
        (0.4, 0.0, 1.0),
        (0.0, 0.4, 1.0),
        (0.0, 0.0, 1.4),
    )
    tet_render = (
        (0.1, 0.1, 1.1),
        (0.15, 0.05, 1.05),
    )
    vol = UsdPhysicsDeformableSpec(
        "/World/SoftTet",
        "SoftTet",
        "volume-tet",
        points=tet_pts,
        tetrahedra=((0, 1, 2, 3),),
        skinned_points=tet_render,
        material_path=vol_mat.path,
    )
    cloth_pts = (
        (0.0, 0.0, 0.6),
        (0.5, 0.0, 0.6),
        (0.5, 0.5, 0.6),
        (0.0, 0.5, 0.6),
    )
    cloth_tris = ((0, 1, 2), (0, 2, 3))
    cloth_render = (
        (0.25, 0.25, 0.6),
        (0.4, 0.1, 0.6),
    )
    surf = UsdPhysicsDeformableSpec(
        "/World/ClothPatch",
        "ClothPatch",
        "surface-cloth",
        points=cloth_pts,
        triangles=cloth_tris,
        skinned_points=cloth_render,
        material_path=surf_mat.path,
    )
    attachments = (
        UsdPhysicsAttachmentSpec(
            "/World/Attachments/PinTetToAnchor",
            "PinTetToAnchor",
            "vtx-xform",
            vol.path,
            anchor.path,
            indices0=(0,),
            coords1=((0.0, 0.0, 0.0),),
            compliance=0.0,
        ),
        UsdPhysicsAttachmentSpec(
            "/World/Attachments/TetVtxToClothTri",
            "TetVtxToClothTri",
            "vtx-tri",
            vol.path,
            surf.path,
            indices0=(1,),
            indices1=(0,),
            coords1=((0.5, 0.25, 0.25),),
            compliance=1.0e-4,
        ),
        UsdPhysicsAttachmentSpec(
            "/World/Attachments/ClothVtxToTet",
            "ClothVtxToTet",
            "vtx-tet",
            surf.path,
            vol.path,
            indices0=(0,),
            indices1=(0,),
            coords1=((0.25, 0.25, 0.25, 0.25),),
            compliance=1.0e-5,
        ),
        UsdPhysicsAttachmentSpec(
            "/World/Attachments/TetBaryToWorld",
            "TetBaryToWorld",
            "tet-xform",
            vol.path,
            None,
            indices0=(0,),
            coords0=((0.25, 0.25, 0.25, 0.25),),
            coords1=((0.1, 0.1, 1.1),),
            compliance=0.0,
        ),
    )
    filters = (
        UsdPhysicsElementFilterSpec(
            "/World/Filters/TetClothMask",
            vol.path,
            "tetrahedron",
            surf.path,
            "triangle",
            indices0=(0,),
            indices1=(0,),
        ),
    )
    return UsdPhysicsSceneDocument(
        default_prim="World",
        meters_per_unit=1.0,
        up_axis="Z",
        scene=UsdPhysicsSceneSettings(
            gravity_direction=(0.0, 0.0, -1.0), gravity_magnitude=9.81
        ),
        bodies=(anchor,),
        deformable_materials=(vol_mat, surf_mat),
        deformables=(vol, surf),
        attachments=attachments,
        element_filters=filters,
    )


def test_import_does_not_load_pxr() -> None:
    assert "pxr" not in sys.modules


def test_pendulum_freefall_fixture_read_adapt_and_roundtrip() -> None:
    policy = UsdPhysicsPolicy(trusted_root=_FIXTURE_PATH.parent)
    read_res = read_usd_physics(_FIXTURE_PATH, policy=policy)
    assert read_res.report.status is AdapterStatus.LOSSLESS
    assert read_res.report.losses == ()
    assert read_res.document.up_axis == "Z"
    assert read_res.document.meters_per_unit == pytest.approx(1.0)
    assert read_res.document.scene.gravity_vector == pytest.approx((0.0, 0.0, -9.81))
    assert len(read_res.document.bodies) == 2
    assert len(read_res.document.joints) == 1

    adaptation = adapt_usd_physics_robot(_FIXTURE_PATH, policy=policy)
    assert adaptation.report.status is AdapterStatus.LOSSLESS
    assert adaptation.evidence.gravity_vector == pytest.approx((0.0, 0.0, -9.81))
    assert adaptation.model.body_names.names == (
        "FreefallBall",
        "PendulumAnchor",
        "PendulumBob",
    )
    masses = np.asarray(adaptation.model.particles.masses, dtype=np.float64)
    np.testing.assert_allclose(masses, np.asarray([1.0, 1.0, 1.0], dtype=np.float64))
    assert adaptation.model.joints.hinge is not None
    np.testing.assert_allclose(
        np.asarray(adaptation.model.joints.hinge.reference_anchors, dtype=np.float64),
        np.asarray([[1.0, 0.0, 2.0]], dtype=np.float64),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(adaptation.model.joints.hinge.reference_axes, dtype=np.float64),
        np.asarray([[0.0, 1.0, 0.0]], dtype=np.float64),
        atol=1.0e-12,
    )

    prepared = adaptation.model.prepare()
    q0 = prepared.articulation.zero_configuration()
    fk = prepared.articulation.forward_kinematics(q0)
    assert bool(fk.finite)
    assert bool(fk.successful)
    # Fixed root PendulumAnchor and hinge child PendulumBob sit at exact USD poses;
    # free root FreefallBall sits at zero configuration origin.
    np.testing.assert_allclose(
        np.asarray(fk.bodies.position[1:], dtype=np.float64),
        np.asarray(adaptation.model.reference.position[1:], dtype=np.float64),
        atol=1.0e-11,
    )

    # Bidirectional model -> USD -> model round-trip.
    exported_doc = usd_physics_document_from_robot(
        adaptation.model, gravity=(0.0, 0.0, -9.81)
    )
    written = write_usd_physics(exported_doc)
    roundtrip = adapt_usd_physics_robot(written.data)
    assert roundtrip.report.status is AdapterStatus.LOSSLESS
    prepared_rt = roundtrip.model.prepare()
    assert len(prepared_rt.articulation.dof_body_indices) == len(
        prepared.articulation.dof_body_indices
    )
    assert prepared_rt.articulation.state_size == prepared.articulation.state_size


def test_full_robot_usda_roundtrip_and_lowering() -> None:
    doc = _build_full_robot_document()
    written1 = write_usd_physics(doc)
    assert written1.format_kind == "usda"
    assert written1.text is not None
    assert written1.text.startswith("#usda 1.0")
    assert written1.receipt is None

    read1 = read_usd_physics(written1.data)
    assert read1.report.status is AdapterStatus.LOSSLESS
    assert read1.document.document_id == doc.document_id

    written2 = write_usd_physics(read1.document)
    assert written2.data == written1.data
    assert written2.content_sha256 == written1.content_sha256

    adaptation = adapt_usd_physics_robot(written1.data)
    assert adaptation.report.status is AdapterStatus.LOSSLESS
    model = adaptation.model

    # Verify all joint sets and closed-loop distance joint.
    assert model.joints.fixed is not None
    assert model.joints.hinge is not None
    assert model.joints.prismatic is not None
    assert model.joints.ball is not None
    assert model.joints.d6 is not None
    assert model.loop_joints is not None
    assert model.loop_joints.distance is not None

    # Verify drives + PhysxDrivePerformanceEnvelopeAPI.
    assert model.drives is not None
    assert model.drives.performance_envelope is not None
    env = model.drives.performance_envelope
    vmax = np.asarray(env.max_actuator_velocity, dtype=np.float64)
    np.testing.assert_allclose(sorted(vmax.tolist()), [2.0, 4.0], atol=1.0e-6)
    assert model.stops is not None
    assert model.damping is not None
    assert model.joint_friction is not None
    assert model.armature is not None
    assert model.velocity_limits is not None
    assert model.multidof_limits is not None
    assert model.multidof_drives is not None

    # Verify compliant PhysxMimicJointAPI.
    assert model.mimics is not None
    assert model.mimics.has_compliance
    np.testing.assert_allclose(
        np.asarray(model.mimics.multiplier, dtype=np.float64),
        np.asarray([0.5], dtype=np.float64),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(model.mimics.offset, dtype=np.float64),
        np.asarray([-0.1], dtype=np.float64),
        atol=1.0e-6,
    )
    assert model.mimics.natural_frequency is not None
    np.testing.assert_allclose(
        np.asarray(model.mimics.natural_frequency, dtype=np.float64),
        np.asarray([2.0 * math.pi * 15.0], dtype=np.float64),
        rtol=1.0e-6,
    )

    # Verify fixed & spatial tendons.
    assert model.fixed_tendons is not None
    assert model.fixed_tendons.tendon_names == ("FingerCoupler",)
    assert model.spatial_tendons is not None
    assert model.spatial_tendons.route_plan.route_names == ("ArmCable",)
    assert model.spatial_tendon_local_positions is not None

    # Verify ConvexCore shapes, Subgrid SDF, and torsional/rolling friction.
    assert model.collision is not None
    expected_kinds = {
        ArticulatedPrimitiveKind.SPHERE,
        ArticulatedPrimitiveKind.CAPSULE,
        ArticulatedPrimitiveKind.BOX,
        ArticulatedPrimitiveKind.CYLINDER,
        ArticulatedPrimitiveKind.CONE,
        ArticulatedPrimitiveKind.CONVEX_POLYTOPE,
        ArticulatedPrimitiveKind.SUBGRID_SDF,
    }
    assert set(model.collision.kinds) == expected_kinds
    assert len(model.collision.subgrid_sdfs) == 1
    pair = model.collision.materials.pair_parameters(0, 0)
    assert float(np.asarray(pair.static_friction)) == pytest.approx(0.75)
    assert float(np.asarray(pair.dynamic_friction)) == pytest.approx(0.55)
    assert float(np.asarray(pair.torsional_friction)) == pytest.approx(0.08)
    assert float(np.asarray(pair.rolling_friction)) == pytest.approx(0.04)

    # Full native preparation must succeed across every subsystem.
    prepared = model.prepare()
    assert prepared.prepared_drives is not None
    assert prepared.prepared_multidof_limits is not None
    assert prepared.prepared_multidof_drives is not None
    assert prepared.prepared_fixed_tendons is not None
    assert prepared.prepared_spatial_tendons is not None
    assert prepared.prepared_loop_joints is not None
    assert prepared.collision is not None

    # Export NativeRobotModel back to USD document and re-read cleanly.
    reexported = usd_physics_document_from_robot(model)
    rewritten = write_usd_physics(reexported)
    reread = read_usd_physics(rewritten.data)
    assert reread.report.status is AdapterStatus.LOSSLESS
    assert len(reread.document.bodies) == len(doc.bodies)
    assert len(reread.document.joints) == len(doc.joints)
    assert len(reread.document.fixed_tendons) == 1
    assert len(reread.document.spatial_tendons) == 1
    assert len(reread.document.mimics) == 1


def test_meters_per_unit_and_up_axis_scaling() -> None:
    usda = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
    upAxis = "Y"
)

def Xform "World"
{
    def PhysicsScene "Scene"
    {
        vector3f physics:gravityDirection = (0, -1, 0)
        float physics:gravityMagnitude = 981.0
    }

    def Sphere "Ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 25.0
        float physics:mass = 2.0
        double3 xformOp:translate = (100.0, 200.0, 0.0)
    }
}
"""
    res = read_usd_physics(usda)
    assert res.report.status is AdapterStatus.LOSSLESS
    assert res.document.meters_per_unit == pytest.approx(0.01)
    assert res.document.up_axis == "Y"
    assert res.document.scene.gravity_vector == pytest.approx((0.0, -9.81, 0.0))
    assert res.document.bodies[0].position == pytest.approx((1.0, 2.0, 0.0))
    assert res.document.colliders[0].radius == pytest.approx(0.25)


def test_omni_physics_deformable_roundtrip_and_execution() -> None:
    doc = _build_deformable_document()
    written1 = write_usd_physics(doc)
    read1 = read_usd_physics(written1.data)
    assert read1.report.status is AdapterStatus.LOSSLESS
    assert read1.document.document_id == doc.document_id

    written2 = write_usd_physics(read1.document)
    assert written2.data == written1.data

    adapted = adapt_usd_physics_deformable(written1.data)
    assert adapted.report.status is AdapterStatus.LOSSLESS
    assert len(adapted.tetrahedral_plans) == 1
    assert len(adapted.tetrahedral_skinning) == 1
    assert len(adapted.cloth_plans) == 1
    assert len(adapted.cloth_skinning) == 1
    assert len(adapted.attachments) == 4
    assert adapted.element_filter is not None

    # Prepare and step volume tetrahedral XPBD + skinning.
    _, vol_plan = adapted.tetrahedral_plans[0]
    _, vol_skin_plan = adapted.tetrahedral_skinning[0]
    prep_vol = vol_plan.prepare()
    v_state0 = prep_vol.initial_state()
    v_state1, v_ev = prep_vol.step(
        v_state0,
        1.0e-3,
        external_acceleration=jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
    )
    assert bool(jnp.all(jnp.isfinite(v_state1.positions)))
    assert bool(v_ev.finite)
    assert int(v_ev.inverted_element_count) == 0
    prep_vol_skin = vol_skin_plan.prepare()
    skinned_vol = prep_vol_skin.evaluate(v_state1.positions)
    assert skinned_vol.shape == (2, 3)
    assert bool(jnp.all(jnp.isfinite(skinned_vol)))

    # Prepare and step surface cloth XPBD + skinning.
    _, surf_plan = adapted.cloth_plans[0]
    _, surf_skin_plan = adapted.cloth_skinning[0]
    prep_surf = surf_plan.prepare()
    s_state0 = prep_surf.initial_state()
    s_state1, s_ev = prep_surf.step(
        s_state0,
        1.0e-3,
        external_acceleration=jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
    )
    assert bool(jnp.all(jnp.isfinite(s_state1.positions)))
    assert bool(s_ev.finite)
    prep_surf_skin = surf_skin_plan.prepare()
    skinned_surf = prep_surf_skin.evaluate(s_state1.positions)
    assert skinned_surf.shape == (2, 3)
    assert bool(jnp.all(jnp.isfinite(skinned_surf)))

    # Prepare deformable-to-deformable and deformable-to-world attachments.
    for _, att_plan in adapted.attachments:
        if att_plan.left.kind != "rigid-body" and att_plan.right.kind != "rigid-body":
            prep_att = att_plan.prepare()
            assert prep_att.attachment_count == 1

    # Prepare element collision filter and verify exclusion queries.
    prep_filter = adapted.element_filter.prepare()
    body_ids = dict(adapted.body_id_map)
    vol_bid = body_ids["/World/SoftTet"]
    surf_bid = body_ids["/World/ClothPatch"]
    excl_l = jnp.asarray([pack_element_filter_key(vol_bid, "vertex", 0)], dtype=jnp.int64)
    excl_r = jnp.asarray(
        [pack_element_filter_key(surf_bid, "triangle", 0)], dtype=jnp.int64
    )
    unrel_r = jnp.asarray(
        [pack_element_filter_key(surf_bid, "triangle", 1)], dtype=jnp.int64
    )
    assert bool(prep_filter.is_excluded(excl_l, excl_r)[0])
    assert not bool(prep_filter.is_excluded(excl_l, unrel_r)[0])

    # Export back via usd_physics_document_from_deformable and re-adapt.
    doc_back = usd_physics_document_from_deformable(
        tetrahedral_plans=adapted.tetrahedral_plans,
        tetrahedral_skinning=adapted.tetrahedral_skinning,
        cloth_plans=adapted.cloth_plans,
        cloth_skinning=adapted.cloth_skinning,
    )
    rt_bytes = write_usd_physics(doc_back).data
    rt_adapted = adapt_usd_physics_deformable(rt_bytes)
    assert rt_adapted.report.status is AdapterStatus.LOSSLESS
    assert len(rt_adapted.tetrahedral_plans) == 1
    assert len(rt_adapted.cloth_plans) == 1


@pytest.mark.parametrize(
    ("case_id", "usda_body"),
    [
        (
            "sublayer-traversal",
            '#usda 1.0\n(\n    subLayers = [@../escape.usda@]\n)\ndef Xform "World" {}\n',
        ),
        (
            "reference-traversal",
            '#usda 1.0\ndef Xform "World" (\n    prepend references = @../escape.usda@\n) {}\n',
        ),
        (
            "payload-absolute-outside",
            '#usda 1.0\ndef Xform "World" (\n    prepend payload = @/etc/passwd@\n) {}\n',
        ),
        (
            "remote-uri",
            '#usda 1.0\n(\n    subLayers = [@https://example.invalid/evil.usda@]\n)\ndef Xform "World" {}\n',
        ),
    ],
    ids=["sublayer-traversal", "reference-traversal", "payload-absolute", "remote-uri"],
)
def test_external_layer_escape_refused(
    tmp_path: Path, case_id: str, usda_body: str
) -> None:
    del case_id
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    outside = tmp_path / "escape.usda"
    outside.write_text('#usda 1.0\ndef Xform "Secret" {}\n', encoding="utf-8")
    main_file = trusted / "scene.usda"
    main_file.write_text(usda_body, encoding="utf-8")

    policy = UsdPhysicsPolicy(trusted_root=trusted)
    with pytest.raises(UsdPhysicsAdapterError) as exc_info:
        read_usd_physics(main_file, policy=policy)
    assert exc_info.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_symlink_escape_refused_direct_and_sublayer(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    outside = tmp_path / "outside.usda"
    outside.write_text('#usda 1.0\ndef Xform "Outside" {}\n', encoding="utf-8")
    link = trusted / "link.usda"
    link.symlink_to(outside)

    policy = UsdPhysicsPolicy(trusted_root=trusted)
    with pytest.raises(UsdPhysicsAdapterError) as direct_err:
        read_usd_physics(link, policy=policy)
    assert direct_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    referrer = trusted / "main.usda"
    referrer.write_text(
        '#usda 1.0\n(\n    subLayers = [@./link.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    with pytest.raises(UsdPhysicsAdapterError) as sub_err:
        read_usd_physics(referrer, policy=policy)
    assert sub_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_valid_sublayer_inside_trusted_root_admitted(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    sub_dir = trusted / "parts"
    sub_dir.mkdir(parents=True)
    sub_file = sub_dir / "ball.usda"
    sub_file.write_text(
        """#usda 1.0
def Xform "World"
{
    def Sphere "SubBall" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 0.2
        float physics:mass = 3.0
    }
}
""",
        encoding="utf-8",
    )
    main_file = trusted / "main.usda"
    main_file.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
    subLayers = [@./parts/ball.usda@]
)
def Xform "World"
{
    def PhysicsScene "Scene"
    {
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }
}
""",
        encoding="utf-8",
    )
    res = read_usd_physics(main_file, policy=UsdPhysicsPolicy(trusted_root=trusted))
    assert res.report.status is AdapterStatus.LOSSLESS
    assert len(res.document.bodies) == 1
    assert res.document.bodies[0].path == "/World/SubBall"
    assert res.document.bodies[0].mass == pytest.approx(3.0)


def test_resource_limits_enforced() -> None:
    # 1. max_bytes limit
    with pytest.raises(UsdPhysicsAdapterError) as err_bytes:
        read_usd_physics(
            '#usda 1.0\ndef Xform "World" {}\n' + " " * 64,
            policy=UsdPhysicsPolicy(max_bytes=32),
        )
    assert err_bytes.value.status is AdapterStatus.MALFORMED_SOURCE

    # 2. max_depth limit
    deep_usda = '#usda 1.0\ndef Xform "A" { def Xform "B" { def Xform "C" {} } }\n'
    with pytest.raises(UsdPhysicsAdapterError) as err_depth:
        read_usd_physics(deep_usda, policy=UsdPhysicsPolicy(max_depth=2))
    assert err_depth.value.status is AdapterStatus.MALFORMED_SOURCE

    # 3. max_prims limit
    prims_usda = '#usda 1.0\ndef Xform "A" {}\ndef Xform "B" {}\ndef Xform "C" {}\n'
    with pytest.raises(UsdPhysicsAdapterError) as err_prims:
        read_usd_physics(prims_usda, policy=UsdPhysicsPolicy(max_prims=2))
    assert err_prims.value.status is AdapterStatus.MALFORMED_SOURCE

    # 4. max_attributes limit
    attrs_usda = (
        '#usda 1.0\ndef Sphere "S" {\n'
        "    double radius = 0.5\n"
        "    float a = 1.0\n"
        "    float b = 2.0\n"
        "}\n"
    )
    with pytest.raises(UsdPhysicsAdapterError) as err_attrs:
        read_usd_physics(attrs_usda, policy=UsdPhysicsPolicy(max_attributes=2))
    assert err_attrs.value.status is AdapterStatus.MALFORMED_SOURCE

    # 5. max_losses limit
    losses_usda = '#usda 1.0\ndef Xform "A" (prepend apiSchemas = ["CustomXAPI", "CustomYAPI"]) {}\n'
    with pytest.raises(UsdPhysicsAdapterError) as err_losses:
        read_usd_physics(losses_usda, policy=UsdPhysicsPolicy(max_losses=1))
    assert err_losses.value.status is AdapterStatus.MALFORMED_SOURCE


def test_publish_bytes_exclusive_and_atomic_replace(tmp_path: Path) -> None:
    doc = UsdPhysicsSceneDocument(
        bodies=(UsdPhysicsBodySpec("/World/Body", "Body", mass=1.0),),
    )
    dest = tmp_path / "published.usda"
    res1 = write_usd_physics(doc, dest, mode="exclusive")
    assert isinstance(res1.receipt, PublicationReceipt)
    assert not res1.receipt.replaced_existing
    assert dest.read_bytes() == res1.data
    assert res1.receipt.content_sha256 == hashlib.sha256(res1.data).hexdigest()

    # Exclusive mode MUST refuse overwriting an existing file.
    with pytest.raises(FileExistsError):
        write_usd_physics(doc, dest, mode="exclusive")

    # Atomic replace mode replaces cleanly and records replaced_existing=True.
    res2 = write_usd_physics(doc, dest, mode="atomic_replace")
    assert isinstance(res2.receipt, PublicationReceipt)
    assert res2.receipt.replaced_existing
    assert res2.data == res1.data


def test_nonconvex_mesh_loss_accounting_waivers_and_policies() -> None:
    pts, counts, inds = _nonconvex_l_prism_mesh()
    doc = UsdPhysicsSceneDocument(
        bodies=(UsdPhysicsBodySpec("/World/Body", "Body", mass=2.0),),
        colliders=(
            UsdPhysicsColliderSpec(
                "/World/Body/LShape",
                "/World/Body",
                "mesh",
                points=pts,
                face_vertex_counts=counts,
                face_vertex_indices=inds,
                approximation="convexHull",
            ),
        ),
    )
    payload = write_usd_physics(doc).data

    # 1. Fail closed on unwaived non-convex convex-hull approximation.
    with pytest.raises(UsdPhysicsAdapterError) as exc_info:
        adapt_usd_physics_robot(
            payload, policy=UsdPhysicsPolicy(mesh_collision_policy="convex-hull")
        )
    assert exc_info.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert exc_info.value.report is not None
    losses = exc_info.value.report.losses
    assert len(losses) == 1
    assert losses[0].category == "transformed"
    assert losses[0].changes_interpretation

    # 2. Succeed with DECLARED_LOSS when exact AdapterWaiver is provided.
    waiver = AdapterWaiver(losses[0], "Approved convex-hull envelope for L-prism.")
    adapted = adapt_usd_physics_robot(
        payload,
        policy=UsdPhysicsPolicy(mesh_collision_policy="convex-hull", waivers=(waiver,)),
    )
    assert adapted.report.status is AdapterStatus.DECLARED_LOSS
    assert adapted.report.waivers == (waiver,)
    assert adapted.model.collision is not None
    assert adapted.model.collision.kinds == (ArticulatedPrimitiveKind.CONVEX_POLYTOPE,)

    # 3. require_lossless=True refuses even waived losses.
    with pytest.raises(UsdPhysicsAdapterError) as strict_err:
        adapt_usd_physics_robot(
            payload,
            policy=UsdPhysicsPolicy(
                mesh_collision_policy="convex-hull",
                waivers=(waiver,),
                require_lossless=True,
            ),
        )
    assert strict_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert strict_err.value.report is not None
    assert strict_err.value.report.status is AdapterStatus.DECLARED_LOSS

    # 4. Stale / unused waiver fails closed on a convex mesh.
    c_pts, c_counts, c_inds = _convex_tetra_mesh()
    convex_doc = UsdPhysicsSceneDocument(
        bodies=(UsdPhysicsBodySpec("/World/Body", "Body", mass=2.0),),
        colliders=(
            UsdPhysicsColliderSpec(
                "/World/Body/Tet",
                "/World/Body",
                "mesh",
                points=c_pts,
                face_vertex_counts=c_counts,
                face_vertex_indices=c_inds,
                approximation="convexHull",
            ),
        ),
    )
    with pytest.raises(UsdPhysicsAdapterError) as stale_err:
        adapt_usd_physics_robot(
            write_usd_physics(convex_doc).data,
            policy=UsdPhysicsPolicy(
                mesh_collision_policy="convex-hull", waivers=(waiver,)
            ),
        )
    assert stale_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # 5. mesh_collision_policy="reject" refuses mesh collider; "subgrid-sdf" lowers losslessly.
    with pytest.raises(UsdPhysicsAdapterError) as reject_err:
        adapt_usd_physics_robot(
            payload, policy=UsdPhysicsPolicy(mesh_collision_policy="reject")
        )
    assert reject_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    sdf_adapted = adapt_usd_physics_robot(
        payload, policy=UsdPhysicsPolicy(mesh_collision_policy="subgrid-sdf")
    )
    assert sdf_adapted.report.status is AdapterStatus.LOSSLESS
    assert sdf_adapted.model.collision is not None
    assert sdf_adapted.model.collision.kinds == (ArticulatedPrimitiveKind.SUBGRID_SDF,)


def test_unsupported_api_schema_loss_and_waiver() -> None:
    usda = """#usda 1.0
def Xform "World"
{
    def Sphere "Ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "CustomUnsupportedPhysicsAPI"]
    )
    {
        double radius = 0.2
        float physics:mass = 1.0
    }
}
"""
    with pytest.raises(UsdPhysicsAdapterError) as err:
        read_usd_physics(usda)
    assert err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert err.value.report is not None
    loss = err.value.report.losses[0]
    assert loss.category == "unsupported"
    assert "CustomUnsupportedPhysicsAPI" in loss.path

    waiver = AdapterWaiver(loss, "Ignoring custom metadata API schema.")
    res = read_usd_physics(usda, policy=UsdPhysicsPolicy(waivers=(waiver,)))
    assert res.report.status is AdapterStatus.DECLARED_LOSS
    assert res.report.waivers == (waiver,)

    # Stale waiver against a clean scene must fail closed.
    stale = AdapterLoss(
        "/World/Nonexistent/apiSchema/StaleAPI",
        "import",
        "unsupported",
        "Stale loss.",
        changes_interpretation=True,
        affected_capability_ids=loss.affected_capability_ids,
    )
    with pytest.raises(UsdPhysicsAdapterError) as stale_err:
        read_usd_physics(
            '#usda 1.0\ndef Xform "World" {}\n',
            policy=UsdPhysicsPolicy(
                waivers=(AdapterWaiver(stale, "Stale waiver must be refused."),)
            ),
        )
    assert stale_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_binary_usdc_optional_pxr_boundary() -> None:
    availability = usd_pxr_availability()
    fake_usdc = b"PXR-USDC\x00\x08\x00\x00\x00\x00\x00\x00"
    if not availability.available:
        with pytest.raises(UsdPhysicsAdapterError) as read_err:
            read_usd_physics(fake_usdc)
        assert read_err.value.status is AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE

        doc = UsdPhysicsSceneDocument(
            bodies=(UsdPhysicsBodySpec("/World/Body", "Body", mass=1.0),),
        )
        with pytest.raises(UsdPhysicsAdapterError) as write_err:
            write_usd_physics(doc, format_kind="usdc")
        assert write_err.value.status is AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE
    else:
        doc = UsdPhysicsSceneDocument(
            bodies=(UsdPhysicsBodySpec("/World/Body", "Body", mass=1.0),),
        )
        written = write_usd_physics(doc, format_kind="usdc")
        assert written.format_kind == "usdc"
        read_back = read_usd_physics(written.data, format_kind="usdc")
        assert read_back.report.status is AdapterStatus.LOSSLESS
        assert len(read_back.document.bodies) == 1


@pytest.mark.parametrize("bad_root", ["", "   ", "\t\n"])
def test_policy_rejects_empty_or_whitespace_trusted_root(bad_root: str) -> None:
    with pytest.raises(ValueError, match="trusted_root"):
        UsdPhysicsPolicy(trusted_root=bad_root)


def test_external_layer_diamond_dag_prim_references_and_cycle_refusal(
    tmp_path: Path,
) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    (trusted / "materials.usda").write_text(
        """#usda 1.0
def Xform "World"
{
    def Material "Rubber" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:staticFriction = 0.8
        float physics:dynamicFriction = 0.6
    }
}
""",
        encoding="utf-8",
    )
    (trusted / "left.usda").write_text(
        """#usda 1.0
(
    subLayers = [@./materials.usda@]
)
def Xform "World"
{
    def Sphere "LeftBall" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 0.1
        float physics:mass = 1.5
    }
}
""",
        encoding="utf-8",
    )
    (trusted / "right.usda").write_text(
        """#usda 1.0
(
    subLayers = [@./materials.usda@]
)
def Xform "World"
{
    def Sphere "RightBall" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 0.1
        float physics:mass = 2.5
    }
}
""",
        encoding="utf-8",
    )
    (trusted / "wheel.usda").write_text(
        """#usda 1.0
(
    defaultPrim = "Wheel"
)
def Xform "Wheel"
{
    def Cylinder "Rim" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 0.3
        double height = 0.2
        float physics:mass = 4.0
    }
}
""",
        encoding="utf-8",
    )
    dag_root = trusted / "dag_root.usda"
    dag_root.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
    subLayers = [@./left.usda@, @./right.usda@]
)
def Xform "World"
{
    def Xform "WheelFL" (
        prepend references = @./wheel.usda@
    )
    {
        double3 xformOp:translate = (1.0, 0.5, 0.0)
    }
    def Xform "WheelFR" (
        prepend references = @./wheel.usda@
    )
    {
        double3 xformOp:translate = (1.0, -0.5, 0.0)
    }
}
""",
        encoding="utf-8",
    )
    res = read_usd_physics(dag_root, policy=UsdPhysicsPolicy(trusted_root=trusted))
    assert res.report.status is AdapterStatus.LOSSLESS
    assert len(res.document.materials) == 1
    body_by_path = {body.path: body for body in res.document.bodies}
    assert set(body_by_path) == {
        "/World/LeftBall",
        "/World/RightBall",
        "/World/WheelFL/Rim",
        "/World/WheelFR/Rim",
    }
    assert body_by_path["/World/WheelFL/Rim"].position == pytest.approx((1.0, 0.5, 0.0))
    assert body_by_path["/World/WheelFR/Rim"].position == pytest.approx((1.0, -0.5, 0.0))

    # True cycle MUST still refuse with INCONSISTENT_SOURCE.
    cyc_a = trusted / "cyc_a.usda"
    cyc_b = trusted / "cyc_b.usda"
    cyc_a.write_text(
        '#usda 1.0\n(\n    subLayers = [@./cyc_b.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    cyc_b.write_text(
        '#usda 1.0\n(\n    subLayers = [@./cyc_a.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    with pytest.raises(UsdPhysicsAdapterError) as cyc_err:
        read_usd_physics(cyc_a, policy=UsdPhysicsPolicy(trusted_root=trusted))
    assert cyc_err.value.status is AdapterStatus.INCONSISTENT_SOURCE


def test_external_layer_cumulative_byte_budget_and_depth_decrement(
    tmp_path: Path,
) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    sub1 = trusted / "sub1.usda"
    sub2 = trusted / "sub2.usda"
    root = trusted / "root.usda"
    sub1.write_text(
        '#usda 1.0\ndef Xform "World" { def Xform "A" {} }\n' + (" " * 80) + "\n",
        encoding="utf-8",
    )
    sub2.write_text(
        '#usda 1.0\ndef Xform "World" { def Xform "B" {} }\n' + (" " * 80) + "\n",
        encoding="utf-8",
    )
    root.write_text(
        '#usda 1.0\n(\n    subLayers = [@./sub1.usda@, @./sub2.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    root_n = len(root.read_bytes())
    sub1_n = len(sub1.read_bytes())
    sub2_n = len(sub2.read_bytes())
    # Fits root + one sibling, but NOT root + both siblings.
    tight_budget = root_n + max(sub1_n, sub2_n) + 10
    assert tight_budget < root_n + sub1_n + sub2_n
    with pytest.raises(UsdPhysicsAdapterError) as byte_err:
        read_usd_physics(
            root, policy=UsdPhysicsPolicy(trusted_root=trusted, max_bytes=tight_budget)
        )
    assert byte_err.value.status is AdapterStatus.MALFORMED_SOURCE

    # Recursive chain l0 -> l1 -> l2 -> l3 must enforce decremented max_depth.
    (trusted / "l3.usda").write_text(
        '#usda 1.0\ndef Xform "World" {}\n', encoding="utf-8"
    )
    (trusted / "l2.usda").write_text(
        '#usda 1.0\n(\n    subLayers = [@./l3.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    (trusted / "l1.usda").write_text(
        '#usda 1.0\n(\n    subLayers = [@./l2.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    l0 = trusted / "l0.usda"
    l0.write_text(
        '#usda 1.0\n(\n    subLayers = [@./l1.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    ok_res = read_usd_physics(
        l0, policy=UsdPhysicsPolicy(trusted_root=trusted, max_depth=3)
    )
    assert ok_res.report.status is AdapterStatus.LOSSLESS
    with pytest.raises(UsdPhysicsAdapterError) as depth_err:
        read_usd_physics(l0, policy=UsdPhysicsPolicy(trusted_root=trusted, max_depth=2))
    assert depth_err.value.status is AdapterStatus.MALFORMED_SOURCE


def test_meters_per_unit_si_defaults_up_axis_and_dimensional_scaling() -> None:
    usda = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
    upAxis = "Y"
)
def Xform "World"
{
    def PhysicsScene "Scene"
    {
    }
    def Material "SoftMat" (
        prepend apiSchemas = ["OmniPhysicsDeformableMaterialAPI"]
    )
    {
        float omniphysics:youngsModulus = 500.0
        float omniphysics:poissonsRatio = 0.3
    }
    def Sphere "Base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 10.0
        float physics:mass = 2.0
        bool physics:kinematicEnabled = 1
    }
    def Sphere "Link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 10.0
        float physics:mass = 1.0
        double3 xformOp:translate = (0.0, 50.0, 0.0)
    }
    def PhysicsRevoluteJoint "Hinge" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular", "PhysxDrivePerformanceEnvelopeAPI:angular", "PhysxJointAPI"]
    )
    {
        rel physics:body0 = </World/Base>
        rel physics:body1 = </World/Link>
        uniform token physics:axis = "Z"
        uniform token drive:angular:physics:type = "force"
        float drive:angular:physics:stiffness = 10000.0
        float drive:angular:physics:damping = 1000.0
        float drive:angular:physics:maxForce = 200000.0
        float physxDrivePerformanceEnvelope:angular:maxActuatorVelocity = 180.0
        float physxDrivePerformanceEnvelope:angular:velocityDependentResistance = 500.0
        float physxDrivePerformanceEnvelope:angular:speedEffortGradient = 0.0002
        float physxJoint:damping = 2000.0
        float physxJoint:jointFriction = 5000.0
        float physxJoint:armature = 100.0
    }
}
"""
    res = read_usd_physics(usda)
    assert res.report.status is AdapterStatus.LOSSLESS
    # Omitted gravity direction & magnitude keep SI default (0, -9.81, 0) for upAxis="Y".
    assert res.document.scene.gravity_vector == pytest.approx((0.0, -9.81, 0.0))
    # Omitted deformable density keeps SI default 1000.0; explicit youngsModulus scales by 1/scale_m.
    dmat = res.document.deformable_materials[0]
    assert dmat.density == pytest.approx(1000.0)
    assert dmat.youngs_modulus == pytest.approx(50_000.0)
    # Rotational drive & PhysxJointAPI scale consistently by scale_m^2 = 1e-4.
    joint = res.document.joints[0]
    rad_per_deg = math.pi / 180.0
    assert joint.damping == pytest.approx(0.2)
    assert joint.friction == pytest.approx(0.5)
    assert joint.armature == pytest.approx(0.01)
    drv = joint.drives[0]
    assert drv.stiffness == pytest.approx((10_000.0 / rad_per_deg) * 1.0e-4)
    assert drv.damping == pytest.approx((1_000.0 / rad_per_deg) * 1.0e-4)
    assert drv.max_force == pytest.approx(20.0)
    assert drv.performance_envelope is not None
    assert drv.performance_envelope.max_actuator_velocity == pytest.approx(math.pi)
    assert drv.performance_envelope.velocity_dependent_resistance == pytest.approx(
        (500.0 / rad_per_deg) * 1.0e-4
    )
    assert drv.performance_envelope.speed_effort_gradient == pytest.approx(
        (0.0002 * rad_per_deg) / 1.0e-4
    )

    # Write back at metersPerUnit=0.01 and re-read: SI quantities round-trip identically.
    written = write_usd_physics(res.document)
    reread = read_usd_physics(written.data)
    assert reread.report.status is AdapterStatus.LOSSLESS
    assert reread.document.deformable_materials[0].youngs_modulus == pytest.approx(
        50_000.0, rel=1.0e-12
    )
    rt_joint = reread.document.joints[0]
    assert rt_joint.damping == pytest.approx(joint.damping, rel=1.0e-12)
    assert rt_joint.friction == pytest.approx(joint.friction, rel=1.0e-12)
    assert rt_joint.armature == pytest.approx(joint.armature, rel=1.0e-12)
    assert rt_joint.drives[0].stiffness == pytest.approx(drv.stiffness, rel=1.0e-12)
    assert rt_joint.drives[0].max_force == pytest.approx(drv.max_force, rel=1.0e-12)
    assert rt_joint.drives[0].performance_envelope is not None
    assert rt_joint.drives[0].performance_envelope.speed_effort_gradient == pytest.approx(
        drv.performance_envelope.speed_effort_gradient, rel=1.0e-12
    )

    # Verify upAxis="X" default gravity without PhysicsScene prim.
    x_up = '#usda 1.0\n(\n    upAxis = "X"\n    metersPerUnit = 0.01\n)\ndef Xform "World" {}\n'
    x_res = read_usd_physics(x_up)
    assert x_res.document.scene.gravity_vector == pytest.approx((-9.81, 0.0, 0.0))


def test_mass_zero_sentinels_xform_child_collider_inertia_and_anisotropic_scale() -> None:
    # Direct constructor normalizes zero-sentinels to None while rejecting partial zero.
    spec = UsdPhysicsBodySpec(
        "/World/Auto",
        "Auto",
        mass=0.0,
        density=0.0,
        diagonal_inertia=(0.0, 0.0, 0.0),
    )
    assert spec.mass is None
    assert spec.density is None
    assert spec.diagonal_inertia is None
    with pytest.raises(ValueError, match="strictly positive"):
        UsdPhysicsBodySpec("/World/Bad", "Bad", diagonal_inertia=(0.0, 1.0, 1.0))

    usda = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)
def Xform "World"
{
    def Xform "Barbell" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 0.0
        float physics:density = 500.0
        float3 physics:diagonalInertia = (0.0, 0.0, 0.0)
        def Cube "LeftCube" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
            double3 xformOp:translate = (-0.5, 0.0, 0.0)
        }
        def Cube "RightCube" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
            double3 xformOp:translate = (0.5, 0.0, 0.0)
        }
    }
    def Xform "Pillar" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 2.0
        def Capsule "Cap" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
            double height = 0.4
            uniform token axis = "Z"
            float3 xformOp:scale = (2.0, 2.0, 5.0)
        }
    }
}
"""
    adapted = adapt_usd_physics_robot(usda)
    assert adapted.report.status is AdapterStatus.LOSSLESS
    model = adapted.model
    barbell_idx = model.body_names.id_for_name("Barbell")
    barbell_mass = float(np.asarray(model.particles.masses)[barbell_idx])
    barbell_I = np.asarray(model.bodies.inertia_com)[barbell_idx]
    m_cube = 500.0 * (0.2**3)  # 4.0 kg each
    i_cube = (m_cube / 12.0) * (0.2**2 + 0.2**2)
    expected_I = np.diag(
        [
            2.0 * i_cube,
            2.0 * (i_cube + m_cube * (0.5**2)),
            2.0 * (i_cube + m_cube * (0.5**2)),
        ]
    )
    assert barbell_mass == pytest.approx(2.0 * m_cube, rel=1.0e-12)
    np.testing.assert_allclose(barbell_I, expected_I, atol=1.0e-12)

    # Anisotropic capsule scale (2, 2, 5) along Z: radius=0.1*2=0.2, height=0.4*5=2.0.
    assert model.collision is not None
    cap_idx = model.collision.names.id_for_name("Cap")
    assert float(np.asarray(model.collision.radii)[cap_idx]) == pytest.approx(0.2)
    p0 = np.asarray(model.collision.local_first)[cap_idx]
    p1 = np.asarray(model.collision.local_second)[cap_idx]
    assert float(np.linalg.norm(p1 - p0)) == pytest.approx(2.0)


def test_usd_physics_document_from_robot_preserves_multidof_laws_roundtrip() -> None:
    doc = _build_full_robot_document()
    # Add multi-DOF damping, friction, and velocity limit on JBall & JD6.
    enriched_joints = []
    for j in doc.joints:
        if j.name in ("JBall", "JD6"):
            enriched_joints.append(
                UsdPhysicsJointSpec(
                    j.path,
                    j.name,
                    j.kind,
                    j.body0_path,
                    j.body1_path,
                    local_pos0=j.local_pos0,
                    local_rot0=j.local_rot0,
                    local_pos1=j.local_pos1,
                    local_rot1=j.local_rot1,
                    axis=j.axis,
                    cone_angle0_limit=j.cone_angle0_limit,
                    cone_angle1_limit=j.cone_angle1_limit,
                    limits=j.limits,
                    drives=j.drives,
                    damping=0.35,
                    friction=0.12,
                    max_joint_velocity=5.0,
                )
            )
        else:
            enriched_joints.append(j)
    enriched_doc = UsdPhysicsSceneDocument(
        default_prim=doc.default_prim,
        meters_per_unit=doc.meters_per_unit,
        up_axis=doc.up_axis,
        scene=doc.scene,
        materials=doc.materials,
        bodies=doc.bodies,
        colliders=doc.colliders,
        joints=enriched_joints,
        mimics=doc.mimics,
        fixed_tendons=doc.fixed_tendons,
        spatial_tendons=doc.spatial_tendons,
    )
    adapted = adapt_usd_physics_robot(write_usd_physics(enriched_doc).data)
    assert adapted.report.status is AdapterStatus.LOSSLESS
    model = adapted.model
    assert isinstance(model.multidof_limits, D6JointLimitPlan)
    assert isinstance(model.multidof_drives, MultiDOFJointDrivePlan)
    assert isinstance(model.multidof_damping, MultiDOFJointDampingPlan)
    assert isinstance(model.multidof_friction, MultiDOFJointFrictionPlan)
    assert isinstance(model.multidof_velocity_limits, MultiDOFVelocityLimitPlan)

    reexported = usd_physics_document_from_robot(model)
    rt = adapt_usd_physics_robot(write_usd_physics(reexported).data)
    assert rt.report.status is AdapterStatus.LOSSLESS
    rt_model = rt.model
    assert isinstance(rt_model.multidof_limits, D6JointLimitPlan)
    assert isinstance(rt_model.multidof_drives, MultiDOFJointDrivePlan)
    assert isinstance(rt_model.multidof_damping, MultiDOFJointDampingPlan)
    assert isinstance(rt_model.multidof_friction, MultiDOFJointFrictionPlan)
    assert isinstance(rt_model.multidof_velocity_limits, MultiDOFVelocityLimitPlan)

    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_limits.linear_lower),
        np.asarray(model.multidof_limits.linear_lower),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_limits.twist_upper),
        np.asarray(model.multidof_limits.twist_upper),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_limits.swing_y_limit),
        np.asarray(model.multidof_limits.swing_y_limit),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_drives.angular_stiffness),
        np.asarray(model.multidof_drives.angular_stiffness),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_drives.linear_stiffness),
        np.asarray(model.multidof_drives.linear_stiffness),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_damping.angular_damping),
        np.asarray(model.multidof_damping.angular_damping),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_friction.dry_friction),
        np.asarray(model.multidof_friction.dry_friction),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rt_model.multidof_velocity_limits.max_angular_speed),
        np.asarray(model.multidof_velocity_limits.max_angular_speed),
        atol=1.0e-6,
    )

    # Verify standalone SwingConeLimitPlan, SwingPyramidLimitPlan, and swing-twist drive export.
    jball_id = int(model.joint_names.id_for_name("JBall"))
    jball_ids = jnp.asarray([jball_id], dtype=jnp.int32)
    cone_model = eqx.tree_at(
        lambda m: (m.multidof_limits, m.multidof_drives),
        model,
        (
            SwingConeLimitPlan(
                jball_ids,
                jnp.asarray([0.55], dtype=jnp.float64),
                jnp.asarray([0.45], dtype=jnp.float64),
            ),
            MultiDOFJointDrivePlan(
                jball_ids,
                angular_stiffness=jnp.asarray([[6.0, 9.0, 9.0]], dtype=jnp.float64),
                angular_damping=jnp.asarray([[0.6, 0.9, 0.9]], dtype=jnp.float64),
                drive_kind="swing-twist",
            ),
        ),
    )
    cone_doc = usd_physics_document_from_robot(cone_model)
    cone_jball = next(j for j in cone_doc.joints if j.name == "JBall")
    assert cone_jball.cone_angle0_limit == pytest.approx(0.55)
    assert cone_jball.cone_angle1_limit == pytest.approx(0.45)
    assert {d.axis for d in cone_jball.drives} == {"swing", "twist"}

    pyr_model = eqx.tree_at(
        lambda m: m.multidof_limits,
        model,
        SwingPyramidLimitPlan(
            jball_ids,
            jnp.asarray([-0.3], dtype=jnp.float64),
            jnp.asarray([0.4], dtype=jnp.float64),
            jnp.asarray([-0.2], dtype=jnp.float64),
            jnp.asarray([0.5], dtype=jnp.float64),
        ),
    )
    pyr_doc = usd_physics_document_from_robot(pyr_model)
    pyr_jball = next(j for j in pyr_doc.joints if j.name == "JBall")
    pyr_map = {lim.axis: (lim.low, lim.high) for lim in pyr_jball.limits}
    assert pyr_map["rotY"] == pytest.approx((-0.3, 0.4))
    assert pyr_map["rotZ"] == pytest.approx((-0.2, 0.5))


def test_usda_parser_array_dict_triple_quote_escapes_and_bad_timesamples() -> None:
    valid_usda = r'''#usda 1.0
(
    defaultPrim = "World"
    doc = """Escaped quotes \"\"\" and backslash \\ inside doc"""
    customLayerData = {
        string[] tags = ["alpha", "beta"]
        int revision = 7
    }
)
def Xform "World"
{
    def Sphere "Ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        customData = {
            string[] labels = ["primary", "sim"]
        }
    )
    {
        double radius = 0.25
        float physics:mass = 1.0
    }
}
'''
    res = read_usd_physics(valid_usda)
    assert res.report.status is AdapterStatus.LOSSLESS
    assert len(res.document.bodies) == 1
    assert res.document.bodies[0].mass == pytest.approx(1.0)

    bad_timesamples = """#usda 1.0
def Xform "World"
{
    def Sphere "Ball"
    {
        double radius.timeSamples = {
            "not_a_number": 0.25
        }
    }
}
"""
    with pytest.raises(UsdPhysicsAdapterError) as ts_err:
        read_usd_physics(bad_timesamples)
    assert ts_err.value.status is AdapterStatus.MALFORMED_SOURCE


def test_tendon_force_coeff_gearing_and_static_world_collider_emit_waivable_losses() -> (
    None
):
    doc = _build_full_robot_document()
    # 1. Fixed tendon non-default force_coefficient != 1.0
    ft = doc.fixed_tendons[0]
    mod_ft = UsdPhysicsFixedTendonSpec(
        ft.name,
        ft.root_joint_path,
        (
            UsdPhysicsFixedTendonAxisSpec(
                ft.axes[0].joint_path, gearing=1.0, force_coefficient=0.5
            ),
            ft.axes[1],
        ),
        offset=ft.offset,
        rest_length=ft.rest_length,
        lower_limit=ft.lower_limit,
        upper_limit=ft.upper_limit,
        stiffness=ft.stiffness,
        damping=ft.damping,
        limit_stiffness=ft.limit_stiffness,
        limit_damping=ft.limit_damping,
    )
    # 2. Spatial tendon non-default attachment gearing != 1.0
    st = doc.spatial_tendons[0]
    mod_att0 = UsdPhysicsSpatialTendonAttachmentSpec(
        st.attachments[0].name,
        st.attachments[0].role,
        st.attachments[0].body_path,
        local_position=st.attachments[0].local_position,
        gearing=2.0,
    )
    mod_st = UsdPhysicsSpatialTendonSpec(
        st.name,
        (mod_att0, *st.attachments[1:]),
        offset=st.offset,
        rest_length=st.rest_length,
        lower_limit=st.lower_limit,
        upper_limit=st.upper_limit,
        stiffness=st.stiffness,
        damping=st.damping,
        limit_stiffness=st.limit_stiffness,
        limit_damping=st.limit_damping,
    )
    # 3. Static world collider (body_path == "")
    static_col = UsdPhysicsColliderSpec(
        "/World/StaticWall",
        "",
        "cube",
        size=1.0,
    )
    lossy_doc = UsdPhysicsSceneDocument(
        default_prim=doc.default_prim,
        meters_per_unit=doc.meters_per_unit,
        up_axis=doc.up_axis,
        scene=doc.scene,
        materials=doc.materials,
        bodies=doc.bodies,
        colliders=(*doc.colliders, static_col),
        joints=doc.joints,
        mimics=doc.mimics,
        fixed_tendons=(mod_ft,),
        spatial_tendons=(mod_st,),
    )
    payload = write_usd_physics(lossy_doc).data
    with pytest.raises(UsdPhysicsAdapterError) as err:
        adapt_usd_physics_robot(payload)
    assert err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert err.value.report is not None
    losses = err.value.report.losses
    assert len(losses) == 3
    loss_paths = {loss.path for loss in losses}
    assert any("forceCoefficient" in p for p in loss_paths)
    assert any("gearing" in p for p in loss_paths)
    assert any("staticCollider" in p for p in loss_paths)

    waivers = tuple(AdapterWaiver(loss, "Waived in test.") for loss in losses)
    waived = adapt_usd_physics_robot(payload, policy=UsdPhysicsPolicy(waivers=waivers))
    assert waived.report.status is AdapterStatus.DECLARED_LOSS


@dataclass
class _MockPxrArc:
    assetPath: str


@dataclass
class _MockPxrListOp:
    explicitItems: list[_MockPxrArc] = field(default_factory=list)
    prependedItems: list[_MockPxrArc] = field(default_factory=list)
    appendedItems: list[_MockPxrArc] = field(default_factory=list)
    addedItems: list[_MockPxrArc] = field(default_factory=list)

    def ClearEdits(self) -> None:
        self.explicitItems.clear()
        self.prependedItems.clear()
        self.appendedItems.clear()
        self.addedItems.clear()


@dataclass
class _MockPxrPrimSpec:
    path: str
    referenceList: _MockPxrListOp = field(default_factory=_MockPxrListOp)
    payloadList: _MockPxrListOp = field(default_factory=_MockPxrListOp)
    nameChildren: list[_MockPxrPrimSpec] = field(default_factory=list)
    variantSets: dict[str, Any] = field(default_factory=dict)

    def HasInfo(self, key: str) -> bool:
        return False


@dataclass
class _MockPxrLayer:
    subLayerPaths: list[str]
    rootPrims: list[_MockPxrPrimSpec]

    def HasMetadata(self, key: str) -> bool:
        return key in ("metersPerUnit", "upAxis")

    def GetMetadata(self, key: str) -> Any:
        return 1.0 if key == "metersPerUnit" else "Z"


class _MockPxrRelationship:
    def __init__(self, name: str, targets: list[str]) -> None:
        self._name = name
        self._targets = targets

    def GetName(self) -> str:
        return self._name

    def GetTargets(self) -> list[str]:
        return self._targets


class _MockPxrAttribute:
    def __init__(self, name: str, type_name: str, val: Any) -> None:
        self._name = name
        self._type_name = type_name
        self._val = val

    def GetName(self) -> str:
        return self._name

    def GetTypeName(self) -> str:
        return self._type_name

    def HasAuthoredValueOpinion(self) -> bool:
        return True

    def Get(self) -> Any:
        return self._val


class _MockPxrAssetPath:
    def __init__(self, path: str) -> None:
        self.path = path


class _MockPxrPrim:
    def __init__(
        self,
        name: str,
        path: str,
        children: list[_MockPxrPrim] | None = None,
        props: list[Any] | None = None,
    ) -> None:
        self._name = name
        self._path = path
        self._children = [] if children is None else children
        self._props = [] if props is None else props

    def GetName(self) -> str:
        return self._name

    def GetPath(self) -> str:
        return self._path

    def GetTypeName(self) -> str:
        return "Xform"

    def GetAppliedSchemas(self) -> list[str]:
        return []

    def GetProperties(self) -> list[Any]:
        return self._props

    def GetChildren(self) -> list[_MockPxrPrim]:
        return self._children


def _make_mock_pxr_modules(
    current_layer: list[_MockPxrLayer],
    stage_open_calls: list[dict[str, Any]],
) -> tuple[type, type]:
    class _MockStage:
        LoadNone = 0

        def __init__(self, layer: _MockPxrLayer) -> None:
            self._layer = layer

        @classmethod
        def Open(cls, layer: _MockPxrLayer, load_set: int) -> _MockStage:
            del load_set
            stage_open_calls.append({"residual_arcs": _scan_pxr_external_arcs(layer)})
            return cls(layer)

        def HasDefaultPrim(self) -> bool:
            return True

        def GetDefaultPrim(self) -> _MockPxrPrim:
            return _MockPxrPrim("World", "/World")

        def HasAuthoredMetadata(self, key: str) -> bool:
            return self._layer.HasMetadata(key)

        def GetMetadata(self, key: str) -> Any:
            return self._layer.GetMetadata(key)

        def GetPseudoRoot(self) -> _MockPxrPrim:
            child = _MockPxrPrim(
                "Child",
                "/World/Child",
                props=[
                    _MockPxrAttribute("custom:tag", "string", "ok"),
                    _MockPxrRelationship("custom:rel", ["/World"]),
                ],
            )
            return _MockPxrPrim(
                "", "/", children=[_MockPxrPrim("World", "/World", children=[child])]
            )

    class _MockLayerApi:
        @staticmethod
        def FindOrOpen(path: str) -> _MockPxrLayer:
            del path
            return current_layer[0]

    class _MockUsdMod:
        Stage = _MockStage
        Relationship = _MockPxrRelationship
        Attribute = _MockPxrAttribute

    class _MockSdfMod:
        Layer = _MockLayerApi
        AssetPath = _MockPxrAssetPath

    return _MockUsdMod, _MockSdfMod


def test_binary_pxr_external_arcs_scanned_refused_and_stripped(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Direct unit test of _scan_pxr_external_arcs across all list-op buckets & payloadList.
    child_spec = _MockPxrPrimSpec(
        "/World/Child",
        referenceList=_MockPxrListOp(
            prependedItems=[_MockPxrArc("./ref_pre.usda")],
            appendedItems=[_MockPxrArc("./ref_app.usda")],
            explicitItems=[_MockPxrArc("")],
            addedItems=[_MockPxrArc("./ref_add.usda")],
        ),
        payloadList=_MockPxrListOp(prependedItems=[_MockPxrArc("./pay.usda")]),
    )
    root_spec = _MockPxrPrimSpec("/World", nameChildren=[child_spec])
    layer_for_scan = _MockPxrLayer(subLayerPaths=["./sub.usda"], rootPrims=[root_spec])
    scanned = _scan_pxr_external_arcs(layer_for_scan)
    assert {(r.kind, r.asset_path, r.prim_path) for r in scanned} == {
        ("subLayers", "./sub.usda", "/"),
        ("references", "./ref_pre.usda", "/World/Child"),
        ("references", "./ref_app.usda", "/World/Child"),
        ("references", "./ref_add.usda", "/World/Child"),
        ("payload", "./pay.usda", "/World/Child"),
    }

    # 2. Mock pxr module: Stage.Open is NEVER called when allow_external_layers=False,
    #    and arcs are stripped from layer BEFORE Stage.Open when allow_external_layers=True.
    stage_open_calls: list[dict[str, Any]] = []
    current_layer: list[_MockPxrLayer] = []
    mock_mods = _make_mock_pxr_modules(current_layer, stage_open_calls)
    monkeypatch.setattr(
        "phydrax.interchange._usd_physics._require_pxr_modules",
        lambda cap: mock_mods,
    )

    # 2a. Prim-level reference & payload refused when allow_external_layers=False BEFORE Stage.Open.
    current_layer[:] = [
        _MockPxrLayer(
            subLayerPaths=[],
            rootPrims=[
                _MockPxrPrimSpec(
                    "/World",
                    nameChildren=[
                        _MockPxrPrimSpec(
                            "/World/Child",
                            referenceList=_MockPxrListOp(
                                prependedItems=[_MockPxrArc("./part.usda")]
                            ),
                            payloadList=_MockPxrListOp(
                                appendedItems=[_MockPxrArc("./payload.usda")]
                            ),
                        )
                    ],
                )
            ],
        )
    ]
    stage_open_calls.clear()
    policy_deny = UsdPhysicsPolicy(allow_external_layers=False)
    with pytest.raises(UsdPhysicsAdapterError) as deny_err:
        _parse_pxr_binary_bytes(
            b"PXR-USDCdummy", "usdc", policy_deny.resource_limits, policy_deny, None
        )
    assert deny_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert stage_open_calls == []

    # 2b. When allow_external_layers=True with valid trusted_root, external arcs are stripped
    #     from the Sdf layer BEFORE Stage.Open and preserved on the returned AST for bounded admission.
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    current_layer[:] = [
        _MockPxrLayer(
            subLayerPaths=["./sub.usda"],
            rootPrims=[
                _MockPxrPrimSpec(
                    "/World",
                    nameChildren=[
                        _MockPxrPrimSpec(
                            "/World/Child",
                            referenceList=_MockPxrListOp(
                                prependedItems=[_MockPxrArc("./part.usda")]
                            ),
                            payloadList=_MockPxrListOp(
                                explicitItems=[_MockPxrArc("./pay.usda")]
                            ),
                        )
                    ],
                )
            ],
        )
    ]
    stage_open_calls.clear()
    policy_allow = UsdPhysicsPolicy(trusted_root=trusted, allow_external_layers=True)
    ast_stage = _parse_pxr_binary_bytes(
        b"PXR-USDCdummy", "usdc", policy_allow.resource_limits, policy_allow, trusted
    )
    assert len(stage_open_calls) == 1
    assert stage_open_calls[0]["residual_arcs"] == []
    assert [(r.kind, r.asset_path) for r in ast_stage.asset_refs] == [
        ("subLayers", "./sub.usda")
    ]
    child_ast = ast_stage.root_prims[0].children[0]
    assert {(r.kind, r.asset_path, r.prim_path) for r in child_ast.asset_refs} == {
        ("references", "./part.usda", "/World/Child"),
        ("payload", "./pay.usda", "/World/Child"),
    }
