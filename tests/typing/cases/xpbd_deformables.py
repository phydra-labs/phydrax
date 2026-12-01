# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for signed polar rotations, skinning, filters, and XPBD."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.applications.solid_mechanics import (
    PreparedXPBDShellCloth,
    PreparedXPBDTetrahedral,
    XPBDDeformableEvidence,
    XPBDShellClothMaterial,
    XPBDShellClothPlan,
    XPBDShellClothState,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
    XPBDTetrahedralState,
)
from phydrax.discretization.contact import (
    DeformableElementFilterPlan,
    ElementExclusionRule,
    PreparedDeformableElementFilter,
)
from phydrax.discretization.fem import (
    DeformableAttachmentAnchorSpec,
    evaluate_skinned_positions,
    PreparedSurfaceSkinning,
    PreparedTetrahedralSkinning,
    PreparedUnifiedDeformableAttachment,
    pullback_skinned_forces,
    SurfaceSkinningPlan,
    TetrahedralSkinningPlan,
    UnifiedAttachmentProjectionResult,
    UnifiedAttachmentSideState,
    UnifiedDeformableAttachmentPlan,
)
from phydrax.linalg import (
    cofactor3x3,
    signed_polar_rotation2,
    signed_polar_rotation3,
    SignedPolarRotation2Result,
    SignedPolarRotation3Result,
    SmallLinearSolvePlan,
)


def xpbd_deformables_contracts(
    frame2: Array,
    frame3: Array,
    positions: Array,
    tetrahedra: Array,
    triangles: Array,
    skinned_positions: Array,
    skinned_forces: Array,
    keys: Array,
    left_side: UnifiedAttachmentSideState,
    right_side: UnifiedAttachmentSideState,
) -> None:
    solve_plan = SmallLinearSolvePlan(3)
    assert_type(cofactor3x3(frame3), Array)
    assert_type(signed_polar_rotation2(frame2), SignedPolarRotation2Result)
    assert_type(
        signed_polar_rotation3(frame3, plan=solve_plan),
        SignedPolarRotation3Result,
    )

    tet_skin_plan = TetrahedralSkinningPlan(positions, tetrahedra, skinned_positions)
    assert_type(tet_skin_plan, TetrahedralSkinningPlan)
    tet_skin = tet_skin_plan.prepare()
    assert_type(tet_skin, PreparedTetrahedralSkinning)
    assert_type(tet_skin.evaluate(positions), Array)
    assert_type(tet_skin.pullback(skinned_forces), Array)
    assert_type(evaluate_skinned_positions(tet_skin, positions), Array)
    assert_type(pullback_skinned_forces(tet_skin, skinned_forces), Array)

    surf_skin_plan = SurfaceSkinningPlan(positions, triangles, skinned_positions)
    assert_type(surf_skin_plan, SurfaceSkinningPlan)
    surf_skin = surf_skin_plan.prepare()
    assert_type(surf_skin, PreparedSurfaceSkinning)

    world_anchor = DeformableAttachmentAnchorSpec.world(skinned_positions)
    vertex_anchor = DeformableAttachmentAnchorSpec.vertex(keys, vertex_count=4)
    attach_plan = UnifiedDeformableAttachmentPlan(
        world_anchor, vertex_anchor, compliance=1.0e-6
    )
    assert_type(attach_plan, UnifiedDeformableAttachmentPlan)
    prepared_attach = attach_plan.prepare()
    assert_type(prepared_attach, PreparedUnifiedDeformableAttachment)
    assert_type(
        prepared_attach.project(left_side, right_side, 1.0e-2),
        UnifiedAttachmentProjectionResult,
    )

    rule = ElementExclusionRule(0, "vertex", 1, "body", left_indices=[0])
    filter_plan = DeformableElementFilterPlan((rule,), triangle_meshes={0: triangles})
    assert_type(filter_plan, DeformableElementFilterPlan)
    prepared_filter = filter_plan.prepare()
    assert_type(prepared_filter, PreparedDeformableElementFilter)
    assert_type(prepared_filter.is_excluded(keys, keys), Array)

    tet_material = XPBDTetrahedralMaterial(
        1.0e5, 0.35, 1000.0, constitutive="co-rotational-arap"
    )
    assert_type(tet_material, XPBDTetrahedralMaterial)
    tet_plan = XPBDTetrahedralPlan(
        positions, tetrahedra, tet_material, topology="conforming-tet"
    )
    assert_type(tet_plan, XPBDTetrahedralPlan)
    prepared_tet = tet_plan.prepare()
    assert_type(prepared_tet, PreparedXPBDTetrahedral)
    tet_state = prepared_tet.initial_state()
    assert_type(tet_state, XPBDTetrahedralState)
    assert_type(
        prepared_tet.step(tet_state, 1.0e-2),
        tuple[XPBDTetrahedralState, XPBDDeformableEvidence],
    )

    cloth_material = XPBDShellClothMaterial.isotropic(
        1.0e5, 0.3, thickness=1.0e-3, density=500.0
    )
    assert_type(cloth_material, XPBDShellClothMaterial)
    cloth_plan = XPBDShellClothPlan(
        positions, triangles, cloth_material, non_manifold_edge_policy="skip-hinge"
    )
    assert_type(cloth_plan, XPBDShellClothPlan)
    prepared_cloth = cloth_plan.prepare()
    assert_type(prepared_cloth, PreparedXPBDShellCloth)
    cloth_state = prepared_cloth.initial_state()
    assert_type(cloth_state, XPBDShellClothState)
    assert_type(
        prepared_cloth.step(cloth_state, 1.0e-2, element_filter=prepared_filter),
        tuple[XPBDShellClothState, XPBDDeformableEvidence],
    )

    # Deliberate static contract rejections.
    XPBDTetrahedralMaterial(1.0e5, 0.35, 1000.0, constitutive="mooney-rivlin")  # ty: ignore[invalid-argument-type]
    XPBDTetrahedralPlan(positions, tetrahedra, cloth_material)  # ty: ignore[invalid-argument-type]
    XPBDShellClothPlan(positions, triangles, tet_material)  # ty: ignore[invalid-argument-type]
    PreparedTetrahedralSkinning(surf_skin_plan)  # ty: ignore[invalid-argument-type]
    ElementExclusionRule(0, "edge", 1, "body")  # ty: ignore[invalid-argument-type]
    prepared_tet.step(cloth_state, 1.0e-2)  # ty: ignore[invalid-argument-type]
