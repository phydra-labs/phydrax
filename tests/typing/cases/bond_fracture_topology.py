# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for bond-stress graphs, island splitting, and authoring."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.applications.fracture import (
    author_noisy_plane_fracture,
    author_voronoi_fracture,
    BondStressGraphPlan,
    BondStressMaterialPlan,
    BondStressResult,
    BondStressSolverPolicy,
    compute_graph_impact_damage,
    FractureAuthoringResult,
    GraphImpactDamageResult,
    IslandSplitResult,
    NoisyPlaneSliceAuthoringPlan,
    PreparedBondStressGraph,
    PreparedSupportGraph,
    solve_bond_stress,
    split_support_graph_islands,
    SupportGraphHierarchyPlan,
    SupportGraphState,
    VoronoiFractureAuthoringPlan,
)
from phydrax.discretization.particle import (
    box_convex_shape,
    ConvexShapePlan,
    FixedBondGraphPlan,
    PreparedFixedBondGraph,
    PreparedRigidBodySet,
    RigidBodyKinematics,
)


def bond_fracture_topology_contracts(
    chunk_ids: Array,
    parent_indices: Array,
    support_mask: Array,
    bond_left: Array,
    bond_right: Array,
    bond_ids: Array,
    bond_intact: Array,
    gravity: Array,
    bonds_plan: FixedBondGraphPlan,
    rigid_bodies: PreparedRigidBodySet,
) -> None:
    shell = box_convex_shape([0.0, 0.0, 0.0], [1.0, 1.0, 2.0])
    assert_type(shell, ConvexShapePlan)

    voronoi_plan = VoronoiFractureAuthoringPlan(
        shell, 8, pattern="uniform", seed=42, ground_plane_z=0.0
    )
    assert_type(voronoi_plan, VoronoiFractureAuthoringPlan)
    authored = author_voronoi_fracture(voronoi_plan)
    assert_type(authored, FractureAuthoringResult)

    slice_plan = NoisyPlaneSliceAuthoringPlan(shell, (1, 1, 2), seed=7)
    assert_type(slice_plan, NoisyPlaneSliceAuthoringPlan)
    assert_type(author_noisy_plane_fracture(slice_plan), FractureAuthoringResult)

    _, bodies, kinematics, prepared_bonds, prepared_support = (
        authored.prepare_rigid_body_system()
    )
    assert_type(bodies, PreparedRigidBodySet)
    assert_type(kinematics, RigidBodyKinematics)
    assert_type(prepared_bonds, PreparedFixedBondGraph)
    assert_type(prepared_support, PreparedSupportGraph)

    material = BondStressMaterialPlan(1.0e5, 2.0e5)
    policy = BondStressSolverPolicy(
        tolerance=1.0e-6, max_iterations=64, linear_solver="lsmr"
    )
    assert_type(material, BondStressMaterialPlan)
    assert_type(policy, BondStressSolverPolicy)

    stress_plan = BondStressGraphPlan(bonds_plan, material, policy=policy)
    assert_type(stress_plan, BondStressGraphPlan)
    prepared_stress = stress_plan.prepare(rigid_bodies)
    assert_type(prepared_stress, PreparedBondStressGraph)

    stress_result = solve_bond_stress(prepared_stress, kinematics, gravity=gravity)
    assert_type(stress_result, BondStressResult)

    hierarchy_plan = SupportGraphHierarchyPlan(
        chunk_ids, parent_indices, support_mask, bond_left, bond_right, bond_ids
    )
    assert_type(hierarchy_plan, SupportGraphHierarchyPlan)
    prepared_hierarchy = hierarchy_plan.prepare()
    assert_type(prepared_hierarchy, PreparedSupportGraph)

    support_state = prepared_hierarchy.initialize_state()
    assert_type(support_state, SupportGraphState)
    split_result = split_support_graph_islands(
        prepared_hierarchy, support_state, bond_intact
    )
    assert_type(split_result, IslandSplitResult)

    impact = compute_graph_impact_damage(
        prepared_hierarchy, bond_intact, 0, 1.0, 0.2, 1.0
    )
    assert_type(impact, GraphImpactDamageResult)

    # Deliberate static contract rejections.
    VoronoiFractureAuthoringPlan(shell, 8, pattern="grid")  # ty: ignore[invalid-argument-type]
    BondStressSolverPolicy(linear_solver="gmres")  # ty: ignore[invalid-argument-type]
    author_voronoi_fracture(slice_plan)  # ty: ignore[invalid-argument-type]
    solve_bond_stress(stress_plan, kinematics)  # ty: ignore[invalid-argument-type]
    split_support_graph_islands(hierarchy_plan, support_state, bond_intact)  # ty: ignore[invalid-argument-type]
