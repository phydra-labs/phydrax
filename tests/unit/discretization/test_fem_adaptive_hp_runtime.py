#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization import CellBlock, CellMesh
from phydrax.discretization._hexahedral import _FACES
from phydrax.discretization.fem import (
    balanced_hp_refinement_ids,
    certify_finite_element_hp_geometry,
    close_finite_element_hp_decision,
    coarsen_tensor_hp_cells,
    finite_element_hp_constraint,
    finite_element_hp_decision,
    finite_element_hp_domains,
    finite_element_hp_interface_plan,
    finite_element_hp_trace_constraint_plan,
    finite_element_hp_transfer_plan,
    FiniteElementHPEpoch,
    FiniteElementHPErrorEstimate,
    FiniteElementHPResidualJumpLedger,
    FiniteElementHPStateTransferPolicy,
    FiniteElementHPTransaction,
    hp_active_cell_mesh,
    initial_finite_element_hp_topology,
    prepare_finite_element_hp_epoch,
    refine_tensor_hp_cells,
    tensor_modal_decay_estimate,
    tensor_trace_interpolation,
)
from phydrax.discretization.fem._hp_runtime import _facet_vertices


def _quad_mesh() -> Any:
    coordinates = jnp.asarray(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (2.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 1.0),
        )
    )
    return CellMesh(
        coordinates,
        (
            CellBlock(
                "quads",
                "quadrilateral",
                jnp.asarray(((0, 1, 4, 3), (1, 2, 5, 4)), dtype=jnp.int32),
                global_ids=jnp.asarray((10, 20), dtype=jnp.int64),
            ),
        ),
    )


def _hex_mesh(*, global_id: Any = 30) -> Any:
    coordinates = jnp.asarray(
        tuple(
            (float(x), float(y), float(z))
            for z in range(2)
            for y in range(2)
            for x in range(2)
        )
    )
    return CellMesh(
        coordinates,
        (
            CellBlock(
                "hexes",
                "hexahedron",
                jnp.asarray(((0, 1, 3, 2, 4, 5, 7, 6),), dtype=jnp.int32),
                global_ids=jnp.asarray((global_id,), dtype=jnp.int64),
            ),
        ),
    )


def test_quad_refinement_builds_stable_forest_mortars_and_coarsens() -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), (2, 3), 16)
    initial_interfaces = finite_element_hp_interface_plan(topology, geometry)
    balanced_ids, closure = balanced_hp_refinement_ids(
        topology,
        initial_interfaces,
        jnp.asarray((10,), dtype=jnp.int64),
    )
    assert tuple(np.asarray(balanced_ids)) == (10,)
    assert np.asarray(closure).size == 0

    refined = refine_tensor_hp_cells(topology, geometry, balanced_ids)
    assert refined.topology.active_count == 5
    assert refined.topology.allocated_count == 6
    np.testing.assert_array_equal(
        np.asarray(refined.topology.path_codes)[2:6],
        np.asarray((5, 6, 7, 8)),
    )
    interfaces = finite_element_hp_interface_plan(refined.topology, refined.geometry)
    assert np.count_nonzero(np.asarray(interfaces.relation_mask("mortar"))) == 2
    evidence = certify_finite_element_hp_geometry(
        refined.topology,
        refined.geometry,
        interfaces,
    )
    assert evidence.passed

    active_mesh, degrees, routes = hp_active_cell_mesh(
        refined.topology,
        refined.geometry,
    )
    assert sum(block.cell_count for block in active_mesh.blocks) == 5
    assert degrees == ((2, 3),)
    assert routes.shape == (5,)
    assert active_mesh.coordinates.shape[0] == 11

    coarsened = coarsen_tensor_hp_cells(
        refined.topology,
        refined.geometry,
        jnp.asarray((10,), dtype=jnp.int64),
    )
    assert coarsened.topology.active_count == 2
    np.testing.assert_array_equal(
        np.asarray(coarsened.topology.cell_degrees)[:2],
        np.asarray(((2, 3), (2, 3))),
    )


def test_hex_hp_domains_use_the_canonical_mesh_face_order() -> None:
    topology, geometry = initial_finite_element_hp_topology(_hex_mesh(), 2, 12)
    epoch = prepare_finite_element_hp_epoch(topology, geometry, "u")
    _, exterior = finite_element_hp_domains(epoch)
    block = epoch.mesh.blocks[0]

    for row, interface_row in enumerate(np.asarray(exterior.entity_indices)):
        slot = int(np.asarray(epoch.interfaces.owner_slots)[interface_row])
        local_facet = int(np.asarray(exterior.owner_local_entities)[row])
        hp_points = _facet_vertices(topology, geometry, slot, local_facet)
        owner_cell = int(np.asarray(exterior.owner_cells)[row])
        mesh_points = np.asarray(epoch.mesh.coordinates)[
            np.asarray(block.vertices)[owner_cell, np.asarray(_FACES[local_facet])]
        ]

        assert {tuple(point) for point in hp_points} == {
            tuple(point) for point in mesh_points
        }


def test_hex_roots_with_opposed_face_frames_pair_and_balance_exactly() -> None:
    topology, geometry = initial_finite_element_hp_topology(
        _rotated_hex_pair_mesh(), 1, 40
    )
    refined = refine_tensor_hp_cells(
        topology, geometry, jnp.asarray((30, 40), dtype=jnp.int64)
    )
    interfaces = finite_element_hp_interface_plan(refined.topology, refined.geometry)
    active_mesh, _, _ = hp_active_cell_mesh(refined.topology, refined.geometry)

    assert np.count_nonzero(np.asarray(interfaces.relation_mask("conforming"))) == 28
    assert active_mesh.coordinates.shape[0] == 45
    assert certify_finite_element_hp_geometry(
        refined.topology, refined.geometry, interfaces
    ).passed

    deeper = refine_tensor_hp_cells(
        refined.topology, refined.geometry, jnp.asarray((42,), dtype=jnp.int64)
    )
    deeper_interfaces = finite_element_hp_interface_plan(deeper.topology, deeper.geometry)

    assert np.count_nonzero(np.asarray(deeper_interfaces.relation_mask("mortar"))) == 16
    assert certify_finite_element_hp_geometry(
        deeper.topology, deeper.geometry, deeper_interfaces
    ).passed
    with pytest.raises(ValueError, match="2:1 balance"):
        refine_tensor_hp_cells(
            deeper.topology, deeper.geometry, jnp.asarray((58,), dtype=jnp.int64)
        )


def test_hp_coarsening_rejects_geometry_from_another_topology() -> None:
    topology, geometry = initial_finite_element_hp_topology(_hex_mesh(), 2, 12)
    refined = refine_tensor_hp_cells(
        topology,
        geometry,
        jnp.asarray((30,), dtype=jnp.int64),
    )
    _, foreign_geometry = initial_finite_element_hp_topology(
        _hex_mesh(global_id=31),
        2,
        12,
    )

    with pytest.raises(ValueError, match="identities disagree"):
        coarsen_tensor_hp_cells(
            refined.topology,
            foreign_geometry,
            jnp.asarray((30,), dtype=jnp.int64),
        )


def test_hp_coarsening_l2_projection_is_mass_orthogonal_on_curved_geometry() -> None:
    mesh = CellMesh(
        jnp.asarray(((0.0, 0.0), (2.0, 0.0), (1.5, 1.0), (0.0, 1.0))),
        (
            CellBlock(
                "quad",
                "quadrilateral",
                jnp.asarray(((0, 1, 2, 3),), dtype=jnp.int32),
                global_ids=jnp.asarray((10,), dtype=jnp.int64),
            ),
        ),
    )
    topology, geometry = initial_finite_element_hp_topology(mesh, 2, 8)
    fine = refine_tensor_hp_cells(topology, geometry, jnp.asarray((10,), dtype=jnp.int64))
    coarse = coarsen_tensor_hp_cells(
        fine.topology, fine.geometry, jnp.asarray((10,), dtype=jnp.int64)
    )
    fine_epoch = prepare_finite_element_hp_epoch(
        fine.topology, fine.geometry, "u", conformity="L2"
    )
    coarse_epoch = prepare_finite_element_hp_epoch(
        coarse.topology, coarse.geometry, "u", conformity="L2"
    )
    transfer = finite_element_hp_transfer_plan(
        fine_epoch, coarse_epoch, coarse.lineage, "u", "h-coarsening"
    )
    rng = np.random.default_rng(7)
    fine_values = np.zeros((topology.capacity, transfer.primal.shape[2]))
    for slot, count in zip(
        np.asarray(transfer.source_slots),
        np.asarray(transfer.source_dof_count),
        strict=True,
    ):
        fine_values[slot, :count] = rng.normal(size=count)
    projected = np.asarray(transfer.apply_l2_projection(jnp.asarray(fine_values)))
    nodal = np.asarray(transfer.apply_primal(jnp.asarray(fine_values)))

    parent = int(np.asarray(transfer.target_slots)[0])
    parent_count = int(np.asarray(transfer.target_dof_count)[0])
    # ty: ignore[missing-union-attribute]
    parent_nodes = np.asarray(coarse_epoch.discretization.elements[0][0].reference_nodes)
    # ty: ignore[missing-union-attribute]
    child_nodes = np.asarray(fine_epoch.discretization.elements[0][0].reference_nodes)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    points = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape((-1, 2))
    point_weights = np.outer(weights, weights).reshape((-1,))
    residual = np.zeros((parent_count,))
    for child in np.asarray(transfer.source_slots):
        lower = np.asarray(fine.geometry.reference_lower)[child]
        upper = np.asarray(fine.geometry.reference_upper)[child]
        measure = point_weights * _bilinear_measure(
            np.asarray(fine.geometry.cell_vertices)[child], points
        )
        parent_basis = np.asarray(
            tensor_trace_interpolation(parent_nodes, lower + points * (upper - lower))
        )
        child_basis = np.asarray(tensor_trace_interpolation(child_nodes, points))
        difference = (
            parent_basis @ projected[parent, :parent_count]
            - child_basis @ fine_values[child, : child_nodes.shape[0]]
        )
        residual += parent_basis.T @ (measure * difference)

    # ty: ignore[missing-union-attribute]
    assert transfer.l2_evidence.successful
    np.testing.assert_array_equal(
        # ty: ignore[missing-union-attribute]
        np.asarray(transfer.l2_evidence.numerical_rank),
        # ty: ignore[missing-union-attribute]
        np.asarray(transfer.l2_evidence.dof_counts),
    )
    np.testing.assert_allclose(residual, 0.0, atol=1.0e-12)
    assert not np.allclose(nodal[parent, :parent_count], projected[parent, :parent_count])


def test_hp_epoch_requires_matching_prepared_components() -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 8)
    interfaces = finite_element_hp_interface_plan(topology, geometry)
    epoch = FiniteElementHPEpoch(_quad_mesh(), topology, geometry, interfaces)

    assert epoch.topology.topology_id == topology.topology_id
    assert epoch.worksets.topology_id == topology.topology_id


def test_hex_refinement_allocates_eight_curved_children() -> None:
    topology, geometry = initial_finite_element_hp_topology(_hex_mesh(), 2, 12)

    def curved(_slot: Any, points: Any) -> Any:
        mapped = points.copy()
        mapped[:, 2] += 0.1 * points[:, 0] * (1.0 - points[:, 0]) * points[:, 1]
        return mapped

    refined = refine_tensor_hp_cells(
        topology,
        geometry,
        jnp.asarray((30,), dtype=jnp.int64),
        coordinate_evaluator=curved,
    )
    assert refined.topology.active_count == 8
    assert refined.topology.child_capacity == 8
    assert np.all(np.asarray(refined.topology.levels)[1:9] == 1)
    assert np.all(np.isfinite(np.asarray(refined.geometry.cell_vertices)[1:9]))


def test_modal_decay_and_hp_decision_separate_p_from_h() -> None:
    nodes = np.linspace(-1.0, 1.0, 4)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    decay = tensor_modal_decay_estimate(
        x**2 + y**2,
        (3, 3),
        nodes_by_axis=(nodes, nodes),
    )
    np.testing.assert_array_less(np.asarray(decay), 1.0e-20)

    topology, _ = initial_finite_element_hp_topology(_quad_mesh(), 2, 8)
    estimate = FiniteElementHPErrorEstimate(
        topology,
        jnp.asarray((4.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        smoothness=jnp.asarray(
            (
                (1.0e-8, 1.0e-3),
                (1.0, 1.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
            )
        ),
    )
    decision = finite_element_hp_decision(topology, estimate, maximum_degree=5)
    assert tuple(np.asarray(decision.target_degrees)[0]) == (3, 2)
    assert not bool(np.asarray(decision.refine)[0])


def test_prepared_hp_epoch_uses_bucket_elements_and_overlay_domains() -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 16)
    refined = refine_tensor_hp_cells(
        topology,
        geometry,
        jnp.asarray((10,), dtype=jnp.int64),
        target_degrees=jnp.asarray(((3, 2),), dtype=jnp.int32),
    )
    epoch = prepare_finite_element_hp_epoch(
        refined.topology,
        refined.geometry,
        "u",
        conformity="L2",
    )
    interior, exterior = finite_element_hp_domains(epoch)

    assert len(epoch.mesh.blocks) == 2
    assert epoch.discretization is not None
    assert interior.kind == "interior_facet"
    assert exterior.kind == "exterior_facet"
    assert np.count_nonzero(np.asarray(epoch.interfaces.relation_mask("mortar"))) == 2


def test_prepared_h1_epoch_builds_master_trace_constraint_and_uniform_limit() -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 16)
    refined = refine_tensor_hp_cells(
        topology,
        geometry,
        jnp.asarray((10,), dtype=jnp.int64),
        target_degrees=jnp.asarray(((3, 4),), dtype=jnp.int32),
    )
    epoch = prepare_finite_element_hp_epoch(refined.topology, refined.geometry, "u")
    trace_plan = dict(epoch.constraints)["u"]
    # ty: ignore[missing-attribute]
    assert trace_plan.reduced_dof_count < trace_plan.full_dof_count
    np.testing.assert_allclose(
        # ty: ignore[missing-attribute]
        np.asarray(trace_plan.expand(jnp.ones((trace_plan.reduced_dof_count,)))),
        1.0,
        atol=2.0e-13,
    )
    # ty: ignore[invalid-argument-type]
    constraint = finite_element_hp_constraint(epoch.discretization, "u", trace_plan)
    # ty: ignore[missing-attribute]
    assert constraint.full_space.size == trace_plan.full_dof_count
    # ty: ignore[missing-attribute]
    assert constraint.reduced_space.size == trace_plan.reduced_dof_count

    uniform_epoch = prepare_finite_element_hp_epoch(topology, geometry, "u")
    uniform_plan = dict(uniform_epoch.constraints)["u"]
    # ty: ignore[missing-attribute]
    assert uniform_plan.full_dof_count == uniform_plan.reduced_dof_count
    np.testing.assert_allclose(
        # ty: ignore[missing-attribute]
        np.asarray(uniform_plan.prolongation.as_dense()),
        np.eye(15),
    )


def test_p_and_h_trace_constraints_preserve_polynomials_and_raw_duals() -> None:
    master_nodes = jnp.asarray(((0.0,), (0.5,), (1.0,)))
    p_slave_nodes = jnp.linspace(0.0, 1.0, 5)[:, None]
    interpolation = tensor_trace_interpolation(master_nodes, p_slave_nodes)
    plan = finite_element_hp_trace_constraint_plan(
        8,
        jnp.arange(3, 8, dtype=jnp.int32),
        jnp.broadcast_to(jnp.arange(3, dtype=jnp.int32), (5, 3)),
        interpolation,
    )
    master_values = master_nodes[:, 0] ** 2
    full_values = plan.expand(master_values)

    np.testing.assert_allclose(np.asarray(full_values[:3]), np.asarray(master_values))
    np.testing.assert_allclose(
        np.asarray(full_values[3:]),
        np.asarray(p_slave_nodes[:, 0] ** 2),
        atol=2.0e-14,
    )
    full_dual = jnp.linspace(0.2, 1.6, 8)
    reduced = jnp.linspace(-0.5, 0.75, 3)
    np.testing.assert_allclose(
        jnp.vdot(plan.expand(reduced), full_dual),
        jnp.vdot(reduced, plan.pullback_raw(full_dual)),
        atol=2.0e-14,
    )

    child_points = jnp.asarray(((0.0,), (0.25,), (0.5,)))
    child_interpolation = tensor_trace_interpolation(master_nodes, child_points)
    np.testing.assert_allclose(
        np.asarray(child_interpolation @ master_values),
        np.asarray(child_points[:, 0] ** 2),
        atol=2.0e-14,
    )


def test_h_transfer_roles_and_epoch_transaction_are_distinct_and_conservative(
    tmp_path: Any,
) -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 16)
    source = prepare_finite_element_hp_epoch(
        topology,
        geometry,
        "u",
        conformity="L2",
    )
    refined = refine_tensor_hp_cells(
        topology,
        geometry,
        jnp.asarray((10,), dtype=jnp.int64),
        target_degrees=jnp.asarray(((3, 2),), dtype=jnp.int32),
    )
    target = prepare_finite_element_hp_epoch(
        refined.topology,
        refined.geometry,
        "u",
        conformity="L2",
    )
    transfer = finite_element_hp_transfer_plan(
        source,
        target,
        refined.lineage,
        "u",
        "h-refinement",
    )
    source_values = jnp.zeros((topology.capacity, transfer.primal.shape[2]))
    source_values = source_values.at[0, :9].set(1.0)
    target_values = transfer.apply_primal(source_values)
    for slot, count in zip(
        np.asarray(transfer.target_slots),
        np.asarray(transfer.target_dof_count),
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(target_values[slot, :count]),
            1.0,
            atol=2.0e-13,
        )
    target_dual = jnp.arange(target_values.size, dtype="float64").reshape(
        target_values.shape
    )
    np.testing.assert_allclose(
        jnp.vdot(target_values, target_dual),
        jnp.vdot(source_values, transfer.pullback_raw(target_dual)),
        atol=2.0e-12,
    )

    transaction = FiniteElementHPTransaction(
        source,
        target,
        refined.lineage,
        h_transfers=(transfer,),
        diagnostics=("geometry-certified",),
    )
    assert transaction.rollback().epoch_id == source.epoch_id
    assert transaction.promote(True).epoch_id == target.epoch_id
    assert transaction.promote(False).epoch_id == source.epoch_id
    primal_policy = FiniteElementHPStateTransferPolicy("u", "primal")
    np.testing.assert_allclose(
        np.asarray(primal_policy.apply(transfer, source_values)),
        np.asarray(target_values),
    )
    layout = phx.solver.FiniteElementAcceptedFieldLayout.hp_cell_slots(
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.discontinuous_element("quadrilateral", 0)
        ),
        transfer_semantics=phx.solver.FiniteElementFieldTransferSemantics.NESTED_FE,
    )
    accepted_state = phx.solver.FiniteElementAcceptedState(
        (source_values,),
        0.0,
        0,
        source.topology.topology_id,
        source.epoch_id,
        "compiled-source",
        field_layouts=(layout,),
    )
    executor = phx.solver.FiniteElementTopologyTransaction(
        lambda epoch, fields, materials, candidate, args: (
            epoch.epoch_id == candidate.candidate.epoch_id
            and len(fields) == 1
            and materials is None
        )
    )
    result = executor.execute_hp(accepted_state, transaction)
    assert bool(result.committed)
    assert result.state.topology_id == target.topology.topology_id
    np.testing.assert_allclose(np.asarray(result.state.fields[0]), target_values)

    coarsened = coarsen_tensor_hp_cells(
        refined.topology,
        refined.geometry,
        jnp.asarray((10,), dtype=jnp.int64),
    )
    coarsened_epoch = prepare_finite_element_hp_epoch(
        coarsened.topology,
        coarsened.geometry,
        "u",
        conformity="L2",
    )
    coarsening_transfer = finite_element_hp_transfer_plan(
        target,
        coarsened_epoch,
        coarsened.lineage,
        "u",
        "h-coarsening",
    )
    reconstructed = coarsening_transfer.apply_l2_projection(target_values)
    parent_count = int(np.asarray(coarsening_transfer.target_dof_count)[0])
    parent_slot = int(np.asarray(coarsening_transfer.target_slots)[0])
    np.testing.assert_allclose(
        np.asarray(reconstructed[parent_slot, :parent_count]),
        1.0,
        atol=2.0e-12,
    )

    archive = tmp_path / "hp-epoch.npz"
    phx.solver.write_finite_element_hp_epoch(archive, target)
    restored = phx.solver.read_finite_element_hp_epoch(archive)
    assert restored.topology.plan_id == target.topology.plan_id
    assert restored.geometry.geometry_id == target.geometry.geometry_id


def test_residual_jump_ledger_budgets_hysteresis_and_balance_are_deterministic() -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 16)
    interfaces = finite_element_hp_interface_plan(topology, geometry)
    ledger = FiniteElementHPResidualJumpLedger(
        topology,
        interfaces,
        jnp.asarray((2.0, 0.25) + (0.0,) * 14),
        jnp.asarray((1.0, 1.0) + (0.0,) * 14),
        jnp.ones((interfaces.capacity,)),
        jnp.ones((interfaces.capacity,)),
    )
    # ty: ignore[missing-union-attribute]
    assert ledger.estimate.global_estimate > 0.0
    rough = FiniteElementHPErrorEstimate(
        topology,
        # ty: ignore[missing-union-attribute]
        ledger.estimate.cell_indicators,
        smoothness=jnp.ones((topology.capacity, topology.dimension)),
    )
    limited = finite_element_hp_decision(
        topology,
        rough,
        maximum_active_cells=2,
    )
    assert not np.any(np.asarray(limited.refine))

    unlimited = finite_element_hp_decision(
        topology,
        rough,
        maximum_active_cells=8,
    )
    closed = close_finite_element_hp_decision(topology, interfaces, unlimited)
    np.testing.assert_array_equal(
        np.asarray(closed.requested_refine),
        np.asarray(unlimited.refine),
    )

    low = FiniteElementHPErrorEstimate(
        topology,
        jnp.asarray((1.0, 0.001) + (0.0,) * 14),
        smoothness=jnp.zeros((topology.capacity, topology.dimension)),
    )
    first = finite_element_hp_decision(
        topology,
        low,
        coarsen_epochs=2,
    )
    second = finite_element_hp_decision(
        topology,
        low,
        coarsen_history=first.coarsen_history,
        coarsen_epochs=2,
    )
    assert int(np.asarray(first.coarsen_history)[1]) == 1
    assert int(np.asarray(second.coarsen_history)[1]) == 2


def _rotated_hex_pair_mesh() -> Any:
    coordinates = jnp.asarray(
        tuple(
            (float(x), float(y), float(z))
            for z in range(2)
            for y in range(2)
            for x in range(3)
        )
    )
    return CellMesh(
        coordinates,
        (
            CellBlock(
                "hexes",
                "hexahedron",
                jnp.asarray(
                    ((0, 1, 4, 3, 6, 7, 10, 9), (4, 1, 2, 5, 10, 7, 8, 11)),
                    dtype=jnp.int32,
                ),
                global_ids=jnp.asarray((30, 40), dtype=jnp.int64),
            ),
        ),
    )


def _bilinear_measure(vertices: Any, points: Any) -> Any:
    x, y = points[:, 0], points[:, 1]
    d_first = np.stack((-(1.0 - y), 1.0 - y, y, -y), axis=1)
    d_second = np.stack((-(1.0 - x), -x, x, 1.0 - x), axis=1)
    jacobian = np.stack(
        (d_first @ vertices, d_second @ vertices), axis=-1
    )  # (points, space, reference)
    return np.abs(np.linalg.det(jacobian))


def test_hp_epoch_archive_rebuilds_preparation_and_refuses_geometry_changes() -> None:
    from phydrax._model._structure import model_archive_projection
    from phydrax.discretization.fem._hp_runtime import (
        FiniteElementHPGeometry,
        FiniteElementHPTraceConstraintPlan,
    )
    from phydrax.meshing._model_codec import restore_model_archive_value

    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 16)
    refined = refine_tensor_hp_cells(
        topology, geometry, jnp.asarray((10,), dtype=jnp.int64)
    )
    epoch = prepare_finite_element_hp_epoch(refined.topology, refined.geometry, "u")
    recipe = model_archive_projection(epoch)
    restored = restore_model_archive_value(recipe)
    assert restored.epoch_id == epoch.epoch_id
    assert restored.worksets.plan_id == epoch.worksets.plan_id
    restored_trace = restored.constraints[0][1]
    original_trace = epoch.constraints[0][1]
    assert isinstance(restored_trace, FiniteElementHPTraceConstraintPlan)
    assert isinstance(original_trace, FiniteElementHPTraceConstraintPlan)
    assert restored_trace.plan_id == original_trace.plan_id
    np.testing.assert_array_equal(
        restored.topology.cell_global_ids, epoch.topology.cell_global_ids
    )
    continued = refine_tensor_hp_cells(
        restored.topology, restored.geometry, jnp.asarray((20,), dtype=jnp.int64)
    )
    assert continued.topology.active_count > restored.topology.active_count

    vertices = np.array(refined.geometry.cell_vertices)
    vertices[0, 0, 0] += 0.125
    altered = FiniteElementHPGeometry(
        refined.topology,
        vertices,
        refined.geometry.reference_lower,
        refined.geometry.reference_upper,
    )
    with pytest.raises(ValueError):
        restore_model_archive_value(recipe._replace(geometry=altered))


def test_hp_epoch_archive_cold_process(tmp_path: Any) -> None:
    import subprocess
    import sys

    from phydrax.lifecycle._composition_rebind import Composition, CompositionEntry
    from phydrax.meshing._model_codec import MODEL_ARCHIVE_LIMITS, write_model_artifact

    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), 2, 16)
    refined = refine_tensor_hp_cells(
        topology, geometry, jnp.asarray((10,), dtype=jnp.int64)
    )
    epoch = prepare_finite_element_hp_epoch(refined.topology, refined.geometry, "u")
    entry = CompositionEntry(
        epoch,
        entry_id="epoch",
        role="discretization",
        owner_id="hp",
        structure_id=epoch.topology.plan_id,
        revision_id=epoch.epoch_id,
        semantics_id="tensor-h1",
    )
    path = tmp_path / "hp.zip"
    write_model_artifact(
        path, Composition((entry,), boundary_id="accepted"), limits=MODEL_ARCHIVE_LIMITS
    )
    script = """
import sys
import numpy as np
from phydrax.discretization.fem import refine_tensor_hp_cells
from phydrax.lifecycle._composition_rebind import Composition
from phydrax.meshing._model_codec import MODEL_ARCHIVE_LIMITS, read_model_artifact, restore_model_archive_value
composition = read_model_artifact(sys.argv[1], expected_type=Composition, restore=restore_model_archive_value, limits=MODEL_ARCHIVE_LIMITS)
epoch = composition.value("epoch")
assert epoch.epoch_id == sys.argv[2]
assert tuple(np.asarray(epoch.topology.cell_global_ids)[np.asarray(epoch.topology.active)]) == (20, 21, 22, 23, 24)
next_epoch = refine_tensor_hp_cells(epoch.topology, epoch.geometry, np.asarray([20], dtype=np.int64))
assert next_epoch.topology.active_count == 8
"""
    subprocess.run([sys.executable, "-c", script, str(path), epoch.epoch_id], check=True)


def _grid_quad_mesh_2x2() -> CellMesh:
    coordinates = jnp.asarray(
        tuple((float(x), float(y)) for y in range(3) for x in range(3)),
        dtype=jnp.float64,
    )

    def idx(x: int, y: int) -> int:
        return y * 3 + x

    cells = tuple(
        (idx(ix, iy), idx(ix + 1, iy), idx(ix + 1, iy + 1), idx(ix, iy + 1))
        for iy in range(2)
        for ix in range(2)
    )
    return CellMesh(
        coordinates,
        (
            CellBlock(
                "quads",
                "quadrilateral",
                jnp.asarray(cells, dtype=jnp.int32),
                global_ids=jnp.asarray((10, 20, 30, 40), dtype=jnp.int64),
            ),
        ),
    )


def _grid_hex_mesh_2x2x1() -> CellMesh:
    coordinates = jnp.asarray(
        tuple(
            (float(x), float(y), float(z))
            for z in range(2)
            for y in range(3)
            for x in range(3)
        ),
        dtype=jnp.float64,
    )

    def idx(x: int, y: int, z: int) -> int:
        return z * 9 + y * 3 + x

    cells = tuple(
        (
            idx(ix, iy, 0),
            idx(ix + 1, iy, 0),
            idx(ix + 1, iy + 1, 0),
            idx(ix, iy + 1, 0),
            idx(ix, iy, 1),
            idx(ix + 1, iy, 1),
            idx(ix + 1, iy + 1, 1),
            idx(ix, iy + 1, 1),
        )
        for iy in range(2)
        for ix in range(2)
    )
    return CellMesh(
        coordinates,
        (
            CellBlock(
                "hexes",
                "hexahedron",
                jnp.asarray(cells, dtype=jnp.int32),
                global_ids=jnp.asarray((10, 20, 30, 40), dtype=jnp.int64),
            ),
        ),
    )


def _assert_constraint_map_spd_solve_consistent(
    constraint: phx.linalg.ConstraintMap,
    seed: int,
) -> None:
    full_size = constraint.full_space.size
    reduced_size = constraint.reduced_space.size
    basis_cols = np.asarray(
        [
            np.asarray(
                constraint.prolongation.mv(jnp.eye(reduced_size, dtype=jnp.float64)[col])
            ).reshape((-1,))
            for col in range(reduced_size)
        ],
        dtype=np.float64,
    ).T
    rng = np.random.default_rng(seed)
    factor = rng.normal(scale=0.1, size=(full_size, min(full_size, 12)))
    stiffness_full = np.eye(full_size, dtype=np.float64) + factor @ factor.T
    reduced_true = rng.normal(size=(reduced_size,))
    full_true = np.asarray(
        constraint.prolongation.mv(jnp.asarray(reduced_true, dtype=jnp.float64))
    ).reshape((-1,))
    rhs_full = stiffness_full @ full_true
    stiffness_reduced = basis_cols.T @ stiffness_full @ basis_cols
    rhs_reduced = np.asarray(
        constraint.pullback_dual(jnp.asarray(rhs_full, dtype=jnp.float64))
    ).reshape((-1,))
    reduced_sol = np.linalg.solve(stiffness_reduced, rhs_reduced)
    full_sol = np.asarray(
        constraint.prolongation.mv(jnp.asarray(reduced_sol, dtype=jnp.float64))
    ).reshape((-1,))
    residual_reduced = np.asarray(
        constraint.pullback_dual(
            jnp.asarray(stiffness_full @ full_sol - rhs_full, dtype=jnp.float64)
        )
    ).reshape((-1,))
    np.testing.assert_allclose(reduced_sol, reduced_true, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(full_sol, full_true, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(residual_reduced, 0.0, atol=1.0e-12)


def test_transitive_trace_chains_two_and_three_hop_duplicate_summation_and_ordering() -> (
    None
):
    # 2-hop chain with duplicate-master accumulation:
    # u_2 = 0.5 u_0 + 0.5 u_1, u_3 = 0.5 u_0 + 0.5 u_2 = 0.75 u_0 + 0.25 u_1
    two_hop = finite_element_hp_trace_constraint_plan(
        4,
        jnp.asarray((2, 3), dtype=jnp.int32),
        jnp.asarray(((1, 0), (0, 2)), dtype=jnp.int32),
        jnp.asarray(((0.5, 0.5), (0.5, 0.5)), dtype=jnp.float64),
    )
    assert two_hop.full_dof_count == 4
    assert two_hop.reduced_dof_count == 2
    np.testing.assert_array_equal(
        np.asarray(two_hop.row_columns)[3], np.asarray((0, 1), dtype=np.int32)
    )
    np.testing.assert_allclose(
        np.asarray(two_hop.row_weights)[3], np.asarray((0.75, 0.25)), atol=1.0e-15
    )
    reduced_2 = jnp.asarray((2.0, 6.0), dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(two_hop.expand(reduced_2)),
        np.asarray((2.0, 6.0, 4.0, 3.0)),
        atol=1.0e-14,
    )
    dual_2 = jnp.asarray((0.3, -1.2, 0.7, 2.4), dtype=jnp.float64)
    np.testing.assert_allclose(
        jnp.vdot(two_hop.expand(reduced_2), dual_2),
        jnp.vdot(reduced_2, two_hop.pullback_raw(dual_2)),
        atol=1.0e-14,
    )

    # 3-hop chain with out-of-order slaves, duplicate accumulation, exact
    # cancellation, variable row widths, and canonical ascending column order:
    # u_3 = 0.25 u_2 + 0.75 u_0
    # u_4 = 0.5 u_3 + 0.5 u_1 = 0.375 u_0 + 0.5 u_1 + 0.125 u_2
    # u_5 = 0.5 u_4 - 0.1875 u_0 + 0.6875 u_2 = 0.25 u_1 + 0.75 u_2 (u_0 cancels!)
    three_hop = finite_element_hp_trace_constraint_plan(
        6,
        jnp.asarray((5, 3, 4), dtype=jnp.int32),
        jnp.asarray(((4, 0, 2), (2, 0, 1), (3, 1, 0)), dtype=jnp.int32),
        jnp.asarray(
            ((0.5, -0.1875, 0.6875), (0.25, 0.75, 0.0), (0.5, 0.5, 0.0)),
            dtype=jnp.float64,
        ),
    )
    three_hop_reordered = finite_element_hp_trace_constraint_plan(
        6,
        jnp.asarray((3, 4, 5), dtype=jnp.int32),
        jnp.asarray(((2, 0, 1), (3, 1, 0), (4, 0, 2)), dtype=jnp.int32),
        jnp.asarray(
            ((0.25, 0.75, 0.0), (0.5, 0.5, 0.0), (0.5, -0.1875, 0.6875)),
            dtype=jnp.float64,
        ),
    )
    assert three_hop.plan_id == three_hop_reordered.plan_id
    assert three_hop.reduced_dof_count == 3
    cols = np.asarray(three_hop.row_columns)
    weights = np.asarray(three_hop.row_weights)
    valid = np.asarray(three_hop.row_valid)
    assert cols.shape == (6, 3)
    np.testing.assert_array_equal(cols[3, valid[3]], np.asarray((0, 2), dtype=np.int32))
    np.testing.assert_allclose(weights[3, valid[3]], np.asarray((0.75, 0.25)), atol=1e-15)
    assert not bool(valid[3, 2])
    np.testing.assert_array_equal(
        cols[4, valid[4]], np.asarray((0, 1, 2), dtype=np.int32)
    )
    np.testing.assert_allclose(
        weights[4, valid[4]], np.asarray((0.375, 0.5, 0.125)), atol=1e-15
    )
    np.testing.assert_array_equal(cols[5, valid[5]], np.asarray((1, 2), dtype=np.int32))
    np.testing.assert_allclose(weights[5, valid[5]], np.asarray((0.25, 0.75)), atol=1e-15)
    assert not bool(valid[5, 2])

    reduced_3 = jnp.asarray((4.0, -2.0, 8.0), dtype=jnp.float64)
    expected_full = np.asarray((4.0, -2.0, 8.0, 5.0, 1.5, 5.5), dtype=np.float64)
    np.testing.assert_allclose(
        np.asarray(three_hop.expand(reduced_3)), expected_full, atol=1.0e-14
    )
    dual_3 = jnp.asarray((1.1, -0.4, 2.2, 0.5, -1.7, 0.9), dtype=jnp.float64)
    np.testing.assert_allclose(
        jnp.vdot(three_hop.expand(reduced_3), dual_3),
        jnp.vdot(reduced_3, three_hop.pullback_raw(dual_3)),
        atol=1.0e-14,
    )


def test_trace_constraint_zero_weight_padded_slaves_and_flat_plan_id_invariance() -> None:
    from phydrax.discretization.fem._hp_runtime import FiniteElementHPTraceConstraintPlan

    # Flat-input plan_id invariance: non-ascending master order and zero-weight
    # padding preserve exact column layout and plan_id bit-identically.
    flat = finite_element_hp_trace_constraint_plan(
        5,
        jnp.asarray((3, 4), dtype=jnp.int32),
        jnp.asarray(((2, 0, 1), (1, 2, 0)), dtype=jnp.int32),
        jnp.asarray(((0.25, 0.75, 0.0), (0.5, 0.0, 0.5)), dtype=jnp.float64),
    )
    expected_cols = np.asarray(
        ((0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 0, 0), (1, 0, 0)), dtype=np.int32
    )
    expected_weights = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.25, 0.75, 0.0),
            (0.5, 0.0, 0.5),
        ),
        dtype=jnp.float64,
    )
    expected_valid = np.asarray(
        (
            (True, False, False),
            (True, False, False),
            (True, False, False),
            (True, True, False),
            (True, False, True),
        ),
        dtype=np.bool_,
    )
    reference = FiniteElementHPTraceConstraintPlan(
        expected_cols, expected_weights, expected_valid, reduced_dof_count=3
    )
    assert flat.plan_id == reference.plan_id

    # Zero-weight padded slave columns (including self-slot) must NOT trigger
    # false overlap/cycle refusal and must match the clean flat plan_id.
    padded_with_slaves = finite_element_hp_trace_constraint_plan(
        5,
        jnp.asarray((3, 4), dtype=jnp.int32),
        jnp.asarray(((2, 0, 4), (1, 3, 0)), dtype=jnp.int32),
        jnp.asarray(((0.25, 0.75, 0.0), (0.5, 0.0, 0.5)), dtype=jnp.float64),
    )
    padded_with_self = finite_element_hp_trace_constraint_plan(
        5,
        jnp.asarray((3, 4), dtype=jnp.int32),
        jnp.asarray(((2, 0, 3), (1, 4, 0)), dtype=jnp.int32),
        jnp.asarray(((0.25, 0.75, 0.0), (0.5, 0.0, 0.5)), dtype=jnp.float64),
    )
    assert padded_with_slaves.plan_id == flat.plan_id
    assert padded_with_self.plan_id == flat.plan_id


def test_trace_constraint_refuses_self_dependency_cycles_and_conflicts() -> None:
    from phydrax.discretization.fem._hp_runtime import _record_slave_constraint_row

    # Self-dependency with nonzero weight
    with pytest.raises(ValueError, match="cyclic or self-referential"):
        finite_element_hp_trace_constraint_plan(
            3,
            jnp.asarray((2,), dtype=jnp.int32),
            jnp.asarray(((0, 2),), dtype=jnp.int32),
            jnp.asarray(((0.5, 0.5),), dtype=jnp.float64),
        )
    # 2-node cycle
    with pytest.raises(ValueError, match="cyclic or self-referential"):
        finite_element_hp_trace_constraint_plan(
            4,
            jnp.asarray((2, 3), dtype=jnp.int32),
            jnp.asarray(((0, 3), (1, 2)), dtype=jnp.int32),
            jnp.asarray(((0.5, 0.5), (0.5, 0.5)), dtype=jnp.float64),
        )
    # 3-node cycle
    with pytest.raises(ValueError, match="cyclic or self-referential"):
        finite_element_hp_trace_constraint_plan(
            4,
            jnp.asarray((1, 2, 3), dtype=jnp.int32),
            jnp.asarray(((2, 0), (3, 0), (1, 0)), dtype=jnp.int32),
            jnp.asarray(((0.5, 0.5), (0.5, 0.5), (0.5, 0.5)), dtype=jnp.float64),
        )
    # Zero nonzero-weight row
    with pytest.raises(ValueError, match="nonzero weight"):
        finite_element_hp_trace_constraint_plan(
            3,
            jnp.asarray((2,), dtype=jnp.int32),
            jnp.asarray(((0, 1),), dtype=jnp.int32),
            jnp.asarray(((0.0, 0.0),), dtype=jnp.float64),
        )
    # Exact cancellation to empty row during substitution
    with pytest.raises(ValueError, match="nonzero weight"):
        finite_element_hp_trace_constraint_plan(
            4,
            jnp.asarray((2, 3), dtype=jnp.int32),
            jnp.asarray(((0, 1), (2, 0)), dtype=jnp.int32),
            jnp.asarray(((1.0, 0.0), (1.0, -1.0)), dtype=jnp.float64),
        )
    # Exact cancellation of duplicate masters on the flat path
    with pytest.raises(ValueError, match="nonzero weight"):
        finite_element_hp_trace_constraint_plan(
            3,
            jnp.asarray((2,), dtype=jnp.int32),
            jnp.asarray(((0, 0),), dtype=jnp.int32),
            jnp.asarray(((1.0, -1.0),), dtype=jnp.float64),
        )
    # Duplicate non-cancelling masters on the flat path coalesce cleanly
    flat_dup = finite_element_hp_trace_constraint_plan(
        3,
        jnp.asarray((2,), dtype=jnp.int32),
        jnp.asarray(((0, 0),), dtype=jnp.int32),
        jnp.asarray(((0.25, 0.75),), dtype=jnp.float64),
    )
    np.testing.assert_allclose(
        np.asarray(flat_dup.expand(jnp.asarray((4.0, -2.0), dtype=jnp.float64))),
        np.asarray((4.0, -2.0, 4.0)),
        atol=1e-14,
    )
    # Non-inexact integer weights rejected, while complex inexact weights succeed
    with pytest.raises(ValueError):
        finite_element_hp_trace_constraint_plan(
            3,
            jnp.asarray((2,), dtype=jnp.int32),
            jnp.asarray(((0, 1),), dtype=jnp.int32),
            np.asarray(((1, 1),), dtype=np.int32),
        )
    complex_flat = finite_element_hp_trace_constraint_plan(
        3,
        jnp.asarray((2,), dtype=jnp.int32),
        jnp.asarray(((0, 1),), dtype=jnp.int32),
        np.asarray(((0.5 + 0.25j, 0.5 - 0.25j),), dtype=np.complex128),
    )
    complex_red = jnp.asarray((2.0 + 1.0j, -1.0 + 3.0j), dtype=jnp.complex128)
    np.testing.assert_allclose(
        np.asarray(complex_flat.expand(complex_red)),
        np.asarray(
            (
                2.0 + 1.0j,
                -1.0 + 3.0j,
                (0.5 + 0.25j) * (2.0 + 1.0j) + (0.5 - 0.25j) * (-1.0 + 3.0j),
            ),
            dtype=np.complex128,
        ),
        atol=1e-14,
    )
    complex_chain = finite_element_hp_trace_constraint_plan(
        4,
        jnp.asarray((2, 3), dtype=jnp.int32),
        jnp.asarray(((0, 1), (0, 2)), dtype=jnp.int32),
        np.asarray(((0.5j, 0.5), (0.5, 1.0j)), dtype=np.complex128),
    )
    # u_2 = 0.5j u_0 + 0.5 u_1; u_3 = 0.5 u_0 + 1j u_2 = 0.5 u_0 - 0.5 u_0 + 0.5j u_1 = 0.5j u_1
    np.testing.assert_allclose(
        np.asarray(complex_chain.expand(complex_red)),
        np.asarray(
            (
                2.0 + 1.0j,
                -1.0 + 3.0j,
                0.5j * (2.0 + 1.0j) + 0.5 * (-1.0 + 3.0j),
                0.5j * (-1.0 + 3.0j),
            ),
            dtype=np.complex128,
        ),
        atol=1e-14,
    )
    # Multi-interface recording checks algebraic consistency and prefers coarser DAG
    rows: dict[int, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = {}
    _record_slave_constraint_row(
        rows,
        5,
        np.asarray((1, 2, 9), dtype=np.int32),
        np.asarray((0.5, 0.5, 0.0), dtype=np.float64),
        1,
        True,
    )
    # Identical master set with conflicting weights (> 1e-12) must fail
    with pytest.raises(ValueError, match="Inconsistent hp trace constraints"):
        _record_slave_constraint_row(
            rows,
            5,
            np.asarray((2, 1), dtype=np.int32),
            np.asarray((0.5 + 1.0e-8, 0.5 - 1.0e-8), dtype=np.float64),
            1,
            True,
        )
    # Coarser owner level (0 < 1) replaces finer DAG relation cleanly
    _record_slave_constraint_row(
        rows,
        5,
        np.asarray((0, 1), dtype=np.int32),
        np.asarray((0.25, 0.75), dtype=np.float64),
        0,
        True,
    )
    recorded_masters, recorded_weights, recorded_rank = rows[5]
    np.testing.assert_array_equal(recorded_masters, np.asarray((0, 1), dtype=np.int32))
    np.testing.assert_allclose(recorded_weights, np.asarray((0.25, 0.75)))
    assert recorded_rank[0] == 0


def test_hp_trace_constraint_2d_and_3d_multilevel_constraint_map_solve_consistency() -> (
    None
):
    # 2D 2-level nonconforming quad mesh (Q2)
    q_top, q_geom = initial_finite_element_hp_topology(_grid_quad_mesh_2x2(), 2, 32)
    q_r1 = refine_tensor_hp_cells(
        q_top, q_geom, jnp.asarray((20, 30, 40), dtype=jnp.int64)
    )
    q_active = np.flatnonzero(np.asarray(q_r1.topology.active))
    q_roots = np.asarray(q_r1.topology.root_cell_ids)
    q_lower = np.asarray(q_r1.geometry.reference_lower)
    q_gids = np.asarray(q_r1.topology.cell_global_ids)
    q_target = [
        int(q_gids[slot])
        for slot in q_active
        if int(q_roots[slot]) == 40 and np.allclose(q_lower[slot], (0.0, 0.0))
    ]
    q_r2 = refine_tensor_hp_cells(
        q_r1.topology, q_r1.geometry, jnp.asarray(q_target, dtype=jnp.int64)
    )
    q_epoch = prepare_finite_element_hp_epoch(q_r2.topology, q_r2.geometry, "u")
    q_disc = q_epoch.discretization
    assert q_disc is not None
    q_trace = dict(q_epoch.constraints)["u"]
    from phydrax.discretization.fem._hp_runtime import FiniteElementHPTraceConstraintPlan

    assert isinstance(q_trace, FiniteElementHPTraceConstraintPlan)
    assert q_trace.reduced_dof_count < q_trace.full_dof_count
    q_coords = np.asarray(q_disc.dof_maps[0].dof_coordinates)
    q_exact = (
        1.0
        + 2.0 * q_coords[:, 0]
        - 3.0 * q_coords[:, 1]
        + 0.5 * q_coords[:, 0] ** 2
        - 0.75 * q_coords[:, 0] * q_coords[:, 1]
        + 0.25 * q_coords[:, 1] ** 2
    )
    q_valid = np.asarray(q_trace.row_valid)
    q_weights = np.asarray(q_trace.row_weights)
    q_cols = np.asarray(q_trace.row_columns)
    q_reduced = np.zeros((q_trace.reduced_dof_count,), dtype=np.float64)
    for row in range(q_trace.full_dof_count):
        nz = np.flatnonzero(q_valid[row])
        if nz.size == 1 and np.isclose(q_weights[row, nz[0]], 1.0):
            q_reduced[q_cols[row, nz[0]]] = q_exact[row]
    np.testing.assert_allclose(
        np.asarray(q_trace.expand(jnp.asarray(q_reduced))), q_exact, atol=1.0e-13
    )
    q_constraint = finite_element_hp_constraint(q_disc, "u", q_trace)
    _assert_constraint_map_spd_solve_consistent(q_constraint, seed=17)

    # 3D 2-level nonconforming hex mesh (both Q1 and Q2) with genuine 2-hop
    # transitive hanging-node chains along the shared vertical edge (1, 1, z).
    for degree in (1, 2):
        h_top, h_geom = initial_finite_element_hp_topology(
            _grid_hex_mesh_2x2x1(), degree, 64
        )
        h_r1 = refine_tensor_hp_cells(
            h_top, h_geom, jnp.asarray((20, 30, 40), dtype=jnp.int64)
        )
        h_active = np.flatnonzero(np.asarray(h_r1.topology.active))
        h_roots = np.asarray(h_r1.topology.root_cell_ids)
        h_lower = np.asarray(h_r1.geometry.reference_lower)
        h_gids = np.asarray(h_r1.topology.cell_global_ids)
        h_target = [
            int(h_gids[slot])
            for slot in h_active
            if int(h_roots[slot]) == 40 and np.allclose(h_lower[slot], (0.0, 0.0, 0.0))
        ]
        h_r2 = refine_tensor_hp_cells(
            h_r1.topology, h_r1.geometry, jnp.asarray(h_target, dtype=jnp.int64)
        )
        h_epoch = prepare_finite_element_hp_epoch(h_r2.topology, h_r2.geometry, "u")
        h_disc = h_epoch.discretization
        assert h_disc is not None
        h_trace = dict(h_epoch.constraints)["u"]
        assert isinstance(h_trace, FiniteElementHPTraceConstraintPlan)
        assert h_trace.reduced_dof_count < h_trace.full_dof_count
        h_coords = (
            np.asarray(h_disc.mesh.coordinates)
            if degree == 1
            else np.asarray(h_disc.dof_maps[0].dof_coordinates)
        )
        h_exact = (
            1.5
            + 2.0 * h_coords[:, 0]
            - 3.0 * h_coords[:, 1]
            + 4.0 * h_coords[:, 2]
            + (
                0.5 * h_coords[:, 0] ** 2 - 0.25 * h_coords[:, 1] * h_coords[:, 2]
                if degree == 2
                else 0.0
            )
        )
        h_valid = np.asarray(h_trace.row_valid)
        h_weights = np.asarray(h_trace.row_weights)
        h_cols = np.asarray(h_trace.row_columns)
        h_reduced = np.zeros((h_trace.reduced_dof_count,), dtype=np.float64)
        for row in range(h_trace.full_dof_count):
            nz = np.flatnonzero(h_valid[row])
            if nz.size == 1 and np.isclose(h_weights[row, nz[0]], 1.0):
                h_reduced[h_cols[row, nz[0]]] = h_exact[row]
        np.testing.assert_allclose(
            np.asarray(h_trace.expand(jnp.asarray(h_reduced))),
            h_exact,
            atol=1.0e-13,
        )
        h_constraint = finite_element_hp_constraint(h_disc, "u", h_trace)
        _assert_constraint_map_spd_solve_consistent(h_constraint, seed=31 + degree)


def test_traced_assemble_cell_operator_retains_concrete_relation_indices() -> None:
    from phydrax.sparse._linear import _SparseStoragePlan

    mesh = _grid_quad_mesh_2x2()
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("quadrilateral", 1)
        ),
    ).prepare()
    cell_count = space.dof_maps[0].cell_dofs[0].shape[0]
    width = space.dof_maps[0].cell_dofs[0].shape[1]
    local_eye = jnp.broadcast_to(
        jnp.eye(width, dtype=jnp.float64), (cell_count, width, width)
    )

    @jax.jit
    def traced_assemble(scale: jax.Array) -> jax.Array:
        op = space.assemble_cell_operator(
            "u", (scale * local_eye,), operator_id="traced-cell-op"
        )
        storage = _SparseStoragePlan(op.relation).apply(
            op.coefficients, relation=op.relation
        )
        return storage.values

    values = traced_assemble(jnp.asarray(2.5, dtype=jnp.float64))
    eager_op = space.assemble_cell_operator(
        "u", (2.5 * local_eye,), operator_id="traced-cell-op"
    )
    np.testing.assert_allclose(
        np.asarray(values),
        np.asarray(eager_op.sparse_storage().values),
        atol=1e-14,
    )
