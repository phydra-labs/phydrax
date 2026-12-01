#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Public typing contracts for bounded-security OpenUSD Physics interchange."""

from __future__ import annotations

from pathlib import Path
from typing import assert_type

from phydrax.applications.robotics import NativeRobotModel, RobotAdaptation
from phydrax.applications.solid_mechanics import (
    XPBDShellClothPlan,
    XPBDTetrahedralPlan,
)
from phydrax.backends import BackendAvailability
from phydrax.interchange import (
    adapt_usd_physics_deformable,
    adapt_usd_physics_robot,
    AdapterReport,
    AdapterWaiver,
    PublicationReceipt,
    read_usd_physics,
    ResourceLimits,
    ResourceManifest,
    usd_physics_document_from_deformable,
    usd_physics_document_from_robot,
    usd_pxr_availability,
    UsdPhysicsDeformableAdaptation,
    UsdPhysicsFormatKind,
    UsdPhysicsMeshCollisionPolicy,
    UsdPhysicsPolicy,
    UsdPhysicsReadResult,
    UsdPhysicsSceneDocument,
    UsdPhysicsSourceEvidence,
    UsdPhysicsUpAxis,
    UsdPhysicsWriteResult,
    write_usd_physics,
)


def usd_physics_interchange_contracts(
    source_path: Path,
    source_bytes: bytes,
    trusted_root: Path,
    destination: Path,
    limits: ResourceLimits,
    waiver: AdapterWaiver,
    tet_plan: XPBDTetrahedralPlan,
    cloth_plan: XPBDShellClothPlan,
) -> None:
    availability = usd_pxr_availability()
    assert_type(availability, BackendAvailability)

    fmt: UsdPhysicsFormatKind = "usda"
    up_axis: UsdPhysicsUpAxis = "Z"
    mesh_policy: UsdPhysicsMeshCollisionPolicy = "subgrid-sdf"

    policy = UsdPhysicsPolicy(
        resource_limits=limits,
        trusted_root=trusted_root,
        mesh_collision_policy=mesh_policy,
        waivers=(waiver,),
        require_lossless=True,
        up_axis=up_axis,
        meters_per_unit=1.0,
    )
    assert_type(policy, UsdPhysicsPolicy)
    assert_type(policy.mesh_collision_policy, UsdPhysicsMeshCollisionPolicy)
    assert_type(policy.up_axis, UsdPhysicsUpAxis | None)

    read_res = read_usd_physics(source_path, policy=policy, format_kind=fmt)
    assert_type(read_res, UsdPhysicsReadResult)
    assert_type(read_res.document, UsdPhysicsSceneDocument)
    assert_type(read_res.report, AdapterReport)
    assert_type(read_res.evidence, UsdPhysicsSourceEvidence)
    assert_type(read_res.resource_manifest, ResourceManifest)
    assert_type(read_res.evidence.format_kind, UsdPhysicsFormatKind)
    assert_type(read_res.evidence.up_axis, UsdPhysicsUpAxis)

    write_res = write_usd_physics(
        read_res.document,
        destination,
        policy=policy,
        format_kind=fmt,
        mode="atomic_replace",
    )
    assert_type(write_res, UsdPhysicsWriteResult)
    assert_type(write_res.format_kind, UsdPhysicsFormatKind)
    assert_type(write_res.data, bytes)
    assert_type(write_res.text, str | None)
    assert_type(write_res.receipt, PublicationReceipt | None)
    assert_type(write_res.report, AdapterReport)

    robot_adapt = adapt_usd_physics_robot(source_path, policy=policy, format_kind=fmt)
    assert_type(robot_adapt, RobotAdaptation[UsdPhysicsSourceEvidence])
    assert_type(robot_adapt.model, NativeRobotModel)
    assert_type(robot_adapt.report, AdapterReport)
    assert_type(robot_adapt.evidence, UsdPhysicsSourceEvidence)

    robot_doc = usd_physics_document_from_robot(
        robot_adapt.model,
        gravity=(0.0, 0.0, -9.81),
        up_axis=up_axis,
        meters_per_unit=1.0,
    )
    assert_type(robot_doc, UsdPhysicsSceneDocument)

    deform_adapt = adapt_usd_physics_deformable(
        source_bytes, policy=policy, format_kind="usda"
    )
    assert_type(deform_adapt, UsdPhysicsDeformableAdaptation)
    assert_type(deform_adapt.report, AdapterReport)
    assert_type(deform_adapt.evidence, UsdPhysicsSourceEvidence)
    assert_type(deform_adapt.tetrahedral_plan("SoftTet"), XPBDTetrahedralPlan)
    assert_type(deform_adapt.cloth_plan("Cloth"), XPBDShellClothPlan)

    deform_doc = usd_physics_document_from_deformable(
        tetrahedral_plans=(("SoftTet", tet_plan),),
        cloth_plans=(("Cloth", cloth_plan),),
        up_axis="Y",
        meters_per_unit=1.0,
    )
    assert_type(deform_doc, UsdPhysicsSceneDocument)

    # Deliberate static contract rejections.
    UsdPhysicsPolicy(up_axis="W")  # ty: ignore[invalid-argument-type]
    UsdPhysicsPolicy(mesh_collision_policy="triangle-mesh")  # ty: ignore[invalid-argument-type]
    read_usd_physics(source_path, format_kind="usdz")  # ty: ignore[invalid-argument-type]
    read_usd_physics(source_path, policy=read_res)  # ty: ignore[invalid-argument-type]
    write_usd_physics(read_res, format_kind="usda")  # ty: ignore[invalid-argument-type]
    write_usd_physics(robot_doc, format_kind="usdz")  # ty: ignore[invalid-argument-type]
    adapt_usd_physics_robot(source_path, policy=robot_doc)  # ty: ignore[invalid-argument-type]
    adapt_usd_physics_deformable(source_bytes, format_kind="obj")  # ty: ignore[invalid-argument-type]
    usd_physics_document_from_robot(robot_doc)  # ty: ignore[invalid-argument-type]
    usd_physics_document_from_deformable(up_axis="W")  # ty: ignore[invalid-argument-type]
