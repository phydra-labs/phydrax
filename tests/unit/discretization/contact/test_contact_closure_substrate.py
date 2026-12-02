#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization.contact._surface import (
    CollisionFeatureKind,
    CollisionFeaturePolicy,
)


def _two_segment_scene(*, envelope: Any = 0.0) -> Any:
    source = phx.linalg.ArraySpace((2, 2), dtype=np.float64)
    moving_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0, 1), dtype=jnp.int64),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
        physical_radius=jnp.asarray((0.005, 0.01)),
    )
    moving = phx.discretization.PreparedCollisionSurface(
        moving_plan,
        jnp.asarray(((-0.5, 0.5), (0.5, 0.5))),
        phx.discretization.selection_collision_operator(source, jnp.asarray((0, 1))),
    )
    static_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((10, 11), dtype=jnp.int64),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
        body_ids=1,
        material_ids=1,
        static_mask=True,
    )
    static = phx.discretization.PreparedCollisionSurface(
        static_plan,
        jnp.asarray(((-1.0, 0.0), (1.0, 0.0))),
        phx.discretization.static_collision_operator(source, 2, 2),
    )
    scene = phx.discretization.PreparedCollisionScene((moving, static))
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
        envelope_radius=envelope,
    )
    return source, scene, search


def _candidate_rows(batch: Any) -> Any:
    indices = np.asarray(batch.vertex_indices)
    return {tuple(row) for row in indices[np.asarray(batch.valid, dtype="bool")].tolist()}


def test_per_vertex_separation_and_certified_ccd_guarantee() -> None:
    source, scene, search = _two_segment_scene()
    np.testing.assert_allclose(scene.feature_physical_radius[:2], (0.005, 0.01))
    start = scene.positions(source.zeros())
    end_state = jnp.broadcast_to(jnp.asarray((0.0, -1.0)), source.shape)
    end = scene.positions(end_state)
    epoch = search.build(scene, start, end_positions=end)
    safety = phx.discretization.collision_free_step_limit(
        phx.discretization.CertifiedAABBCCDPlan(time_tolerance=1.0e-6),
        scene,
        epoch,
        start,
        end,
    )

    assert bool(safety.successful)
    assert int(safety.guarantee.level) == int(
        phx.discretization.ContactGuaranteeLevel.ROUNDING_CERTIFIED
    )
    assert 0.0 < safety.step_size < 0.5


def test_cached_contact_search_reuses_then_rebuilds_inside_skin() -> None:
    source, scene, search = _two_segment_scene(envelope=0.2)
    cache = phx.discretization.CachedContactSearchPlan(search, skin=0.2)
    initial_positions = scene.positions(source.zeros())
    state = cache.initialize(scene, initial_positions)
    small = scene.positions(jnp.broadcast_to(jnp.asarray((0.0, -0.04)), source.shape))
    reused = cache.update(scene, state, small)
    large = scene.positions(jnp.broadcast_to(jnp.asarray((0.0, -0.15)), source.shape))
    rebuilt = cache.update(scene, reused.candidate, large)

    assert bool(reused.reused)
    assert int(reused.candidate.reuse_count) == 1
    assert not bool(rebuilt.reused)
    assert int(rebuilt.candidate.rebuild_count) == 2
    permissive = phx.discretization.CachedContactSearchPlan(
        search,
        skin=0.2,
        rebuild_fraction=0.9,
    )

    def lowered(offset: float) -> Any:
        return scene.positions(
            jnp.broadcast_to(jnp.asarray((0.0, -offset)), source.shape)
        )

    permissive_state = permissive.initialize(scene, lowered(0.3))
    # The search activated pairs within 2 * envelope, so a per-vertex motion of
    # 0.11 <= 0.9 * 0.2 keeps the cached epoch complete: every route active at
    # the moved configuration (zero-envelope search) is already a candidate.
    # A motion of 0.19 exceeds the 0.18 reuse threshold and forces a rebuild.
    covered_update = permissive.update(scene, permissive_state, lowered(0.41))
    assert bool(covered_update.reused)
    exact = _two_segment_scene()[2].build(scene, lowered(0.41))
    assert _candidate_rows(exact.edge_vertex)
    assert _candidate_rows(exact.edge_vertex) <= _candidate_rows(
        covered_update.candidate.epoch.edge_vertex
    )
    assert not bool(permissive.update(scene, permissive_state, lowered(0.49)).reused)

    foreign_scene = phx.discretization.PreparedCollisionScene(
        tuple(reversed(scene.surfaces))
    )
    with pytest.raises(ValueError, match="scene"):
        cache.update(foreign_scene, state, initial_positions)


def test_contact_guarantee_rejects_unknown_level() -> None:
    with pytest.raises(ValueError):
        phx.discretization.ContactGuaranteeEvidence(999, backend_id="invalid")


def test_contact_kinematics_reports_nonfinite_input() -> None:
    source, scene, search = _two_segment_scene()
    positions = scene.positions(jnp.broadcast_to(jnp.asarray((0.0, -0.45)), source.shape))
    epoch = search.build(scene, positions)
    kinematics = phx.discretization.evaluate_contact_kinematics(
        scene,
        epoch,
        positions,
        jnp.zeros_like(positions),
        jnp.nan,
    )
    assert not bool(kinematics.evidence.successful)


def test_compiled_contact_search_refuses_wrong_position_shape() -> None:
    source, scene, _ = _two_segment_scene()
    positions = scene.positions(jnp.broadcast_to(jnp.asarray((0.0, -0.45)), source.shape))
    compiled = phx.discretization.CompiledContactSearchPlan(
        scene,
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    with pytest.raises(ValueError, match="must have shape"):
        compiled.evaluate(scene, positions[:-1])


def test_independent_participants_search_and_force_duality() -> None:
    source_a = phx.linalg.ArraySpace((2, 2), dtype=np.float64)
    source_b = phx.linalg.ArraySpace((2, 2), dtype=np.float64)
    plan_a = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0, 1)),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),)),
        material_ids=0,
    )
    plan_b = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((2, 3)),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),)),
        body_ids=1,
        material_ids=1,
    )
    surface_a = phx.discretization.PreparedCollisionSurface(
        plan_a,
        jnp.asarray(((-0.5, 0.05), (0.5, 0.05))),
        phx.discretization.selection_collision_operator(source_a, jnp.asarray((0, 1))),
    )
    surface_b = phx.discretization.PreparedCollisionSurface(
        plan_b,
        jnp.asarray(((-1.0, 0.0), (1.0, 0.0))),
        phx.discretization.selection_collision_operator(source_b, jnp.asarray((0, 1))),
    )
    participant_a = phx.discretization.LinearContactParticipant(surface_a)
    participant_b = phx.discretization.LinearContactParticipant(surface_b)
    scene = phx.discretization.ContactParticipantScene((participant_a, participant_b))
    states = (source_a.zeros(), source_b.zeros())
    positions = scene.positions(states)
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    epoch = search.build(scene, positions)
    force = jnp.arange(4.0).reshape((2, 2)) / 3.0
    evidence = participant_a.duality_evidence(states[0], jnp.ones_like(states[0]), force)

    assert bool(epoch.successful)
    assert epoch.candidate_count > 0
    assert bool(evidence.valid)


def test_certified_contact_proxy_includes_approximation_radius() -> None:
    source = phx.linalg.ArraySpace((3, 3), dtype=np.float64)
    topology = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0, 1, 2)),
        ambient_dimension=3,
        faces=jnp.asarray(((0, 1, 2),)),
        physical_radius=0.005,
    )
    proxy = phx.discretization.ContactProxyPlan(
        topology, jnp.asarray((0.001, 0.002, 0.003)), certified=True
    ).prepare(
        jnp.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
        phx.discretization.selection_collision_operator(source, jnp.arange(3)),
    )
    np.testing.assert_allclose(
        proxy.surface.plan.feature_policy.contact_extent[:3],
        (0.006, 0.007, 0.008),
    )
    assert bool(proxy.evidence.successful)


def test_analytic_sphere_contact_returns_signed_distance() -> None:
    analytic = CollisionFeaturePolicy(
        jnp.asarray((100,), dtype=jnp.int64),
        jnp.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=jnp.int32),
        participant_ids=1,
        body_ids=1,
        material_ids=1,
        patch_ids=1,
        provenance_id="closure-substrate-sphere",
    )
    sphere = phx.discretization.SphereContactGeometry(
        # ty: ignore[invalid-argument-type]
        (0.0, 0.0, 0.0),
        1.0,
        feature_policy=analytic,
    )
    sphere_evaluation = sphere.evaluate(jnp.asarray(((2.0, 0.0, 0.0),)))
    np.testing.assert_allclose(sphere_evaluation.signed_distance, 1.0)


def test_cubic_contact_trajectory_bounds_cover_interior_samples() -> None:
    cubic = phx.discretization.CubicHermiteContactTrajectory(
        jnp.zeros((1, 3)),
        jnp.asarray(((1.0, 0.0, 0.0),)),
        jnp.asarray(((1.0, 1.0, 0.0),)),
        jnp.asarray(((0.0, 1.0, 0.0),)),
    )
    lower, upper = cubic.bounds(0.0, 1.0)
    samples = jnp.stack(tuple(cubic.evaluate(t) for t in jnp.linspace(0.0, 1.0, 21)))

    assert bool(jnp.all(samples >= lower) & jnp.all(samples <= upper))


def test_contact_interface_traction_balances_action_and_reaction() -> None:
    interface = phx.discretization.ContactInterfacePlan(
        jnp.asarray(((0, 1),)),
        jnp.asarray(((0.5, 0.5),)),
        jnp.asarray(((0, 1),)),
        jnp.asarray(((0.5, 0.5),)),
        jnp.asarray(((0.0, 1.0),)),
        jnp.asarray((2.0,)),
        plus_node_count=2,
        minus_node_count=2,
    )
    residual = phx.discretization.assemble_contact_interface_traction(
        interface, jnp.asarray(((0.0, 3.0),))
    )
    np.testing.assert_allclose(residual.action_reaction_residual, 0.0)
    assert bool(residual.successful)


def test_contact_partition_preserves_required_epoch_routes() -> None:
    source, scene, search = _two_segment_scene()
    epoch = search.build(scene, scene.positions(source.zeros()))
    partition = phx.discretization.DistributedContactPartitionPlan(
        jnp.asarray((0, 0, 1, 1)), rank_count=2, halo_capacity=16
    )
    distributed = phx.discretization.partition_contact_epoch(partition, epoch)

    assert bool(distributed.complete)


def test_compiled_search_matches_host_candidates_for_small_scene() -> None:
    source, scene, search = _two_segment_scene()
    displacement = jnp.broadcast_to(jnp.asarray((0.0, -0.45)), source.shape)
    positions = scene.positions(displacement)
    host = search.build(scene, positions)
    compiled = phx.discretization.CompiledContactSearchPlan(
        scene,
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    ).evaluate(scene, positions)
    lbvh = phx.discretization.LBVHContactSearchPlan(
        scene,
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
        morton_bits=10,
        maximum_tree_depth=16,
        maximum_traversal_visits=64,
    ).evaluate(scene, positions)

    assert bool(compiled.evidence.complete)
    assert int(compiled.evidence.candidate_count) == int(host.candidate_count)
    assert bool(lbvh.evidence.complete)
    assert int(lbvh.evidence.candidate_count) == int(host.candidate_count)

    assert _candidate_rows(lbvh.epoch.edge_vertex) == _candidate_rows(
        compiled.epoch.edge_vertex
    )
    assert _candidate_rows(host.edge_vertex) == _candidate_rows(
        compiled.epoch.edge_vertex
    )
    np.testing.assert_array_equal(
        np.asarray(lbvh.epoch.edge_vertex.route_keys),
        np.asarray(host.edge_vertex.route_keys),
    )
    assert lbvh.epoch.catalogue_id == host.catalogue_id == compiled.epoch.catalogue_id
    primitive_count = scene.vertex_count + scene.edges.shape[0] + scene.faces.shape[0]
    assert int(lbvh.evidence.node_count) == 2 * primitive_count - 1
    assert int(lbvh.evidence.tree_depth) == 4
    assert 0 < int(lbvh.evidence.traversal_visits) <= 64


def test_lbvh_matches_compiled_three_dimensional_candidates() -> None:
    positions = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 0.05),
            (1.0, 0.0, 0.05),
            (0.0, 1.0, 0.05),
        )
    )
    source = phx.linalg.ArraySpace((6, 3), dtype=np.float64)
    topology = phx.discretization.CollisionSurfacePlan(
        jnp.arange(6, dtype=jnp.int64),
        ambient_dimension=3,
        faces=jnp.asarray(((0, 1, 2), (3, 4, 5)), dtype=jnp.int32),
    )
    surface = phx.discretization.PreparedCollisionSurface(
        topology,
        positions,
        phx.discretization.selection_collision_operator(
            source, jnp.arange(6, dtype=jnp.int32)
        ),
    )
    scene = phx.discretization.PreparedCollisionScene((surface,))
    compiled = phx.discretization.CompiledContactSearchPlan(
        scene,
        edge_vertex_capacity=0,
        edge_edge_capacity=64,
        face_vertex_capacity=32,
        activation_distance=0.1,
    ).evaluate(scene, positions)
    lbvh = phx.discretization.LBVHContactSearchPlan(
        scene,
        edge_vertex_capacity=0,
        edge_edge_capacity=64,
        face_vertex_capacity=32,
        activation_distance=0.1,
        maximum_tree_depth=16,
        maximum_traversal_visits=196,
    ).evaluate(scene, positions)

    assert bool(compiled.evidence.complete)
    assert bool(lbvh.evidence.complete)
    assert int(lbvh.evidence.candidate_count) > 0
    assert int(lbvh.evidence.candidate_count) == int(compiled.evidence.candidate_count)
    assert _candidate_rows(lbvh.epoch.edge_edge) == _candidate_rows(
        compiled.epoch.edge_edge
    )
    assert _candidate_rows(lbvh.epoch.face_vertex) == _candidate_rows(
        compiled.epoch.face_vertex
    )
    assert int(lbvh.evidence.node_count) == 27
    assert int(lbvh.evidence.tree_depth) == 5
    assert int(lbvh.evidence.traversal_visits) == 196


def test_lbvh_tiny_visit_budget_bounds_work_and_fails_closed() -> None:
    vertex_count = 256
    source = phx.linalg.ArraySpace((vertex_count, 2), dtype=np.float64)
    edge_start = jnp.arange(vertex_count - 1, dtype=jnp.int32)
    edges = jnp.stack((edge_start, edge_start + 1), axis=1)
    topology = phx.discretization.CollisionSurfacePlan(
        jnp.arange(vertex_count, dtype=jnp.int64),
        ambient_dimension=2,
        edges=edges,
    )
    positions = jnp.stack(
        (
            jnp.arange(vertex_count, dtype=jnp.float64),
            jnp.zeros((vertex_count,), dtype=jnp.float64),
        ),
        axis=1,
    )
    surface = phx.discretization.PreparedCollisionSurface(
        topology,
        positions,
        phx.discretization.selection_collision_operator(
            source, jnp.arange(vertex_count, dtype=jnp.int32)
        ),
    )
    scene = phx.discretization.PreparedCollisionScene((surface,))
    plan = phx.discretization.LBVHContactSearchPlan(
        scene,
        edge_vertex_capacity=1,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
        maximum_tree_depth=16,
        maximum_traversal_visits=1,
    )
    result = plan.evaluate(scene, positions)

    primitive_count = vertex_count + edges.shape[0]
    assert plan.tree_left.shape == (primitive_count - 1,)
    assert plan.tree_right.shape == (primitive_count - 1,)
    assert plan.node_leaf_count.shape == (2 * primitive_count - 1,)
    assert int(result.evidence.node_count) == 2 * primitive_count - 1
    assert int(result.evidence.tree_depth) == 10
    assert int(result.evidence.traversal_visits) == 1
    assert bool(result.evidence.visit_overflow)
    assert not bool(result.evidence.stack_overflow)
    assert int(result.evidence.candidate_count) == 0
    assert int(result.evidence.output_overflow) == 0
    assert bool(result.evidence.finite_bounds)
    assert not bool(result.evidence.complete)


def test_triangle_mortar_reports_overlap_and_separation_measures() -> None:
    triangle = jnp.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    faces = jnp.asarray(((0, 1, 2),), dtype=jnp.int32)
    patch = phx.discretization.build_triangle_mortar_interface(
        triangle,
        faces,
        triangle,
        faces,
        capacity=4,
    )
    assert bool(patch.evidence.successful)
    np.testing.assert_allclose(patch.evidence.total_measure, 0.5)
    separated = phx.discretization.build_triangle_mortar_interface(
        triangle,
        faces,
        triangle + jnp.asarray((0.0, 0.0, 1.0)),
        faces,
        capacity=4,
    )
    assert int(separated.evidence.quadrature_count) == 0
    assert separated.evidence.total_measure == 0.0


def test_hydroelastic_patch_extracts_positive_equal_pressure_interface() -> None:
    vertices = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    mesh = phx.discretization.CellMesh(
        vertices,
        (
            phx.discretization.CellBlock(
                "tetrahedra",
                "tetrahedron",
                jnp.asarray(((0, 1, 2, 3),), dtype=jnp.int32),
            ),
        ),
    )
    plus = phx.discretization.HydroelasticPressureFieldPlan(mesh)
    minus = phx.discretization.HydroelasticPressureFieldPlan(mesh)
    prepared_patch = phx.discretization.HydroelasticPatchExtractionPlan(
        maximum_overlap_pairs=1,
        maximum_polytope_edges=12,
        patch_capacity=4,
    ).prepare(plus, minus)
    pressure_patch = prepared_patch.evaluate(
        phx.discretization.HydroelasticPressureFieldState(
            jnp.asarray((0.0, 1.0, 1.0, 1.0))
        ),
        phx.discretization.HydroelasticPressureFieldState(0.5 * jnp.ones((4,))),
    )

    assert bool(pressure_patch.evidence.successful)
    assert pressure_patch.evidence.triangle_count == 1
    assert pressure_patch.patch.pressure[0] > 0.0


def test_closed_surface_certificate_and_halo_exchange_are_explicit() -> None:
    vertices = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    faces = jnp.asarray(
        ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
        dtype=jnp.int32,
    )
    topology = phx.discretization.CollisionSurfacePlan(
        jnp.arange(4), ambient_dimension=3, faces=faces
    )
    certificate = phx.discretization.certify_closed_oriented_surface(topology, vertices)
    source, scene, search = _two_segment_scene()
    epoch = search.build(scene, scene.positions(source.zeros()))
    distributed = phx.discretization.partition_contact_epoch(
        phx.discretization.DistributedContactPartitionPlan(
            jnp.asarray((0, 0, 1, 1)),
            rank_count=2,
            halo_capacity=16,
        ),
        epoch,
    )
    halo_plan = phx.discretization.ContactHaloExchangePlan.from_distributed_epoch(
        distributed, rank_count=2, halo_capacity=16
    )
    values = jnp.ones((halo_plan.route_count, 2))
    payload = phx.discretization.pack_contact_halo(halo_plan, values)
    received_values = payload.values[payload.valid]
    received_indices = payload.route_indices[payload.valid]
    received_valid = jnp.ones(received_indices.shape, dtype="bool")
    reduction = phx.discretization.reduce_contact_halo(
        halo_plan,
        jnp.zeros_like(values),
        received_values,
        received_indices,
        received_valid,
    )

    assert bool(certificate.successful)
    assert bool(payload.successful)
    assert bool(reduction.evidence.successful)
    overflowing_plan = phx.discretization.ContactHaloExchangePlan.from_distributed_epoch(
        distributed,
        rank_count=2,
        halo_capacity=0,
    )
    overflowing_payload = phx.discretization.pack_contact_halo(
        overflowing_plan,
        values,
    )
    assert bool(jnp.any(overflowing_plan.overflow))
    assert not bool(overflowing_payload.successful)

    invalid_route = phx.discretization.reduce_contact_halo(
        halo_plan,
        jnp.zeros_like(values),
        jnp.ones((1, 2)),
        jnp.asarray((halo_plan.route_count,), dtype=jnp.int32),
        jnp.asarray((True,)),
    )
    assert not bool(invalid_route.evidence.successful)
    np.testing.assert_array_equal(invalid_route.value, jnp.zeros_like(values))


_UNIT_CELL = np.asarray(
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    dtype=np.float64,
)
# A positively oriented cell and its translate by about 1.4e-13: their nearly
# coincident faces lie within the coordinate tolerance of the tetrahedron
# intersection, whose tolerance-merged faces do not close a polytope.
_NEAR_CELL = np.asarray(
    [
        [float.fromhex(value) for value in row]
        for row in (
            ("0x1.4d229bf6080bcp-2", "0x1.36748fcfbec3cp-2", "0x1.4303c57b50e00p-3"),
            ("0x1.4cbaa592af305p-1", "0x1.c9ad67af5c4e7p-1", "0x1.e314d72de33e5p-1"),
            ("0x1.4ba05bd6f5be0p-1", "0x1.78ff4d3667354p-2", "0x1.f5533a00d3dc0p-2"),
            ("0x1.6d03e152a38f8p-4", "0x1.90b3a12e1d71ap-2", "0x1.c51e2cd47ef60p-6"),
        )
    ],
    dtype=np.float64,
)
_NEAR_SHIFT = np.asarray(
    [
        float.fromhex(value)
        for value in (
            "-0x1.4fb6a814f7407p-44",
            "-0x1.02ce6841179f6p-43",
            "-0x1.9196472694421p-45",
        )
    ],
    dtype=np.float64,
)


def _single_cell_field(vertices: np.ndarray) -> Any:
    mesh = phx.discretization.CellMesh(
        jnp.asarray(vertices),
        (
            phx.discretization.CellBlock(
                "tetrahedra",
                "tetrahedron",
                jnp.asarray(((0, 1, 2, 3),), dtype=jnp.int32),
            ),
        ),
    )
    return phx.discretization.HydroelasticPressureFieldPlan(mesh)


@pytest.mark.parametrize(
    ("cell", "shift"),
    (
        (_UNIT_CELL, np.zeros(3, dtype=np.float64)),
        (_UNIT_CELL, np.asarray((1.0e-13, 0.0, 0.0), dtype=np.float64)),
        (_NEAR_CELL, _NEAR_SHIFT),
    ),
    ids=("identical", "unit-1e-13", "near-coincident"),
)
def test_initial_contact_pressure_patch_preparation_is_complete(
    cell: np.ndarray, shift: np.ndarray
) -> None:
    prepared = phx.discretization.HydroelasticPatchExtractionPlan(
        maximum_overlap_pairs=1,
        maximum_polytope_edges=12,
        patch_capacity=4,
    ).prepare(_single_cell_field(cell), _single_cell_field(cell + shift))

    assert bool(prepared.preparation_complete)
    assert bool(prepared.pair_valid[0])
    # The overlap is a tetrahedron: six polytope edges.
    assert int(jnp.sum(prepared.edge_valid[0])) == 6


def test_pressure_patch_accepts_vertices_that_round_together() -> None:
    # Two distinct exact vertices of this overlap round to one binary64, so one
    # polytope edge has coincident endpoints (see test_tetra_intersections).
    offset = 2.0**30
    ulp = float(np.spacing(offset))
    source = np.asarray(
        (
            (offset, offset, offset),
            (offset + 4, offset, offset),
            (offset, offset + 4, offset),
            (offset, offset, offset + 4),
        ),
        dtype=np.float64,
    )
    target = np.asarray(
        (
            (offset + 1, offset - 3, offset + 3 + ulp),
            (offset + 1, offset + 1, offset - 1),
            (offset - 2, offset + 3, offset + 3),
            (offset + 4, offset + 3, offset + 3),
        ),
        dtype=np.float64,
    )
    prepared = phx.discretization.HydroelasticPatchExtractionPlan(
        maximum_overlap_pairs=1,
        maximum_polytope_edges=32,
        patch_capacity=64,
    ).prepare(_single_cell_field(source), _single_cell_field(target))

    assert bool(prepared.preparation_complete)
    edges = np.asarray(prepared.edge_points[0])[np.asarray(prepared.edge_valid[0])]
    assert int(np.sum(np.all(edges[:, 0] == edges[:, 1], axis=-1))) == 1
    extraction = prepared.evaluate(
        phx.discretization.HydroelasticPressureFieldState(
            jnp.asarray((0.0, 1.0, 1.0, 1.0))
        ),
        phx.discretization.HydroelasticPressureFieldState(0.5 * jnp.ones((4,))),
    )
    assert bool(extraction.evidence.successful)
    assert int(extraction.evidence.triangle_count) > 0
    assert bool(jnp.all(jnp.isfinite(extraction.patch.pressure)))
