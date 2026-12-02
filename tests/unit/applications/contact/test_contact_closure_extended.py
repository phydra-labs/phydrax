#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.applications.contact._closure_sensitivity import (
    ContactConeCotangent,
    ContactConeTangent,
)
from phydrax.applications.contact._cone import (
    contact_cone_numeric_revision_matches,
    contact_cone_result_is_certified,
    contact_cone_space,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeProgram,
    ContactConeSolverPlan,
    dense_contact_response,
    local_block_contact_response,
    solve_contact_cone,
)
from phydrax.applications.contact._cone_advanced import (
    PrimalDualContactSolverPlan,
    SAPContactSolverPlan,
    SemismoothContactSolverPlan,
)
from phydrax.applications.contact._cone_pgs import MatrixFreePGSContactSolverPlan
from phydrax.linalg.svd import DenseSVD, SVDSolvePolicy


def _certificate(tolerance: float = 1.0e-8) -> ContactCertificatePolicy:
    return ContactCertificatePolicy(
        ("contact",),
        reference_velocity=1.0,
        impulse_tolerance=tolerance,
        law_velocity_tolerance=tolerance,
        slip_speed_tolerance=tolerance,
        complementarity_work_tolerance=tolerance,
        friction_work_tolerance=tolerance,
    )


def _single_program(
    free: Any,
    program_id: str,
    *,
    key: int = 1,
    tolerance: float = 1.0e-8,
    mechanical_available: bool = True,
) -> ContactConeProgram:
    return ContactConeProgram(
        dense_contact_response(
            jnp.eye(2, dtype=jnp.float64), contact_cone_space(1, 2, jnp.float64)
        ),
        jnp.asarray(free, dtype=jnp.float64),
        0.0,
        0.5,
        jnp.asarray((key,), dtype=jnp.int64),
        jnp.asarray((True,)),
        ContactBlockLayout.coulomb(1, 2),
        _certificate(tolerance),
        program_id,
        mechanical_available=mechanical_available,
    )


def _closure_case() -> Any:
    source = phx.linalg.ArraySpace((2, 2), dtype=np.float64)
    moving_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0, 1)),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),)),
    )
    moving = phx.discretization.PreparedCollisionSurface(
        moving_plan,
        jnp.asarray(((-0.5, 0.05), (0.5, 0.05))),
        phx.discretization.selection_collision_operator(source, jnp.asarray((0, 1))),
    )
    static_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((10, 11)),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),)),
        body_ids=1,
        material_ids=0,
        static_mask=True,
    )
    static = phx.discretization.PreparedCollisionSurface(
        static_plan,
        jnp.asarray(((-1.0, 0.0), (1.0, 0.0))),
        phx.discretization.static_collision_operator(source, 2, 2),
    )
    scene = phx.discretization.PreparedCollisionScene((moving, static))
    positions = scene.positions(source.zeros())
    velocities = scene.map_values(
        jnp.broadcast_to(jnp.asarray((0.2, -0.05)), source.shape)
    )
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    epoch = search.build(scene, positions)
    kinematics = phx.discretization.evaluate_contact_kinematics(
        scene,
        epoch,
        positions,
        velocities,
        0.01,
        activation_distance=0.1,
    )
    materials = phx.applications.contact.ContactMaterialPairTable.uniform(
        normal_stiffness=50.0,
        static_friction=0.5,
        dynamic_friction=0.4,
        restitution=0.2,
        adhesion_energy=0.01,
        thermal_conductance=2.0,
        electrical_conductance=3.0,
        wear_coefficient=1.0e-4,
        hardness=10.0,
        roughness=1.0e-3,
    )
    closure = phx.applications.contact.ContactClosurePlan(
        phx.applications.contact.AdhesiveBarrierNormalLaw(0.1, 0.08),
        materials,
        tangential=phx.applications.contact.RegularizedCoulombContactLaw(1.0e-3),
        evolution=phx.applications.contact.FrictionWearEvolutionLaw(
            critical_slip_distance=0.1,
            damage_onset=0.06,
            damage_completion=0.2,
        ),
        transport=phx.applications.contact.CoupledContactTransportLaw(gap_decay=0.1),
    )
    state = phx.applications.contact.ContactRouteState.empty(0, 1, closure.closure_id)
    transition = phx.applications.contact.remap_contact_route_state(state, kinematics)
    return scene, positions, kinematics, closure, transition.candidate


def test_composed_closure_assembles_balanced_stateful_multiphysics_response() -> None:
    scene, positions, kinematics, closure, state = _closure_case()
    capacity = state.capacity
    evaluation = phx.applications.contact.evaluate_contact_closure(
        closure,
        kinematics,
        state,
        driving_jump=jnp.broadcast_to(jnp.asarray((10.0, 2.0, 0.5)), (capacity, 3)),
    )
    assembly = phx.applications.contact.assemble_smooth_contact(
        kinematics, evaluation, positions
    )
    transport = evaluation.batches[0].transport
    flux = phx.applications.contact.assemble_contact_fluxes(
        transport, kinematics.batches[0].quadrature_weight
    )

    assert bool(evaluation.evidence.successful)
    assert bool(assembly.successful)
    assert bool(flux.successful)
    np.testing.assert_allclose(assembly.action_reaction_residual, 0.0, atol=1.0e-10)
    assert jnp.all(evaluation.candidate_state.wear_depth >= state.wear_depth)
    assert jnp.all(evaluation.candidate_state.adhesion_damage >= state.adhesion_damage)


def test_cross_discretization_participants_share_one_closure_without_state_aliasing() -> (
    None
):
    scene, _, _, closure, _ = _closure_case()
    participants = phx.discretization.ContactParticipantScene(
        tuple(
            phx.discretization.LinearContactParticipant(surface)
            for surface in scene.surfaces
        )
    )
    states = tuple(
        participant.source_space.zeros() for participant in participants.participants
    )
    rates = (
        jnp.broadcast_to(jnp.asarray((0.2, -0.05)), states[0].shape),
        jnp.zeros_like(states[1]),
    )
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    route_state = phx.applications.contact.ContactRouteState.empty(
        0, 1, closure.closure_id
    )
    rest = jnp.concatenate(
        tuple(surface.rest_positions for surface in scene.surfaces),
        axis=0,
    )
    result = phx.applications.contact.evaluate_cross_discretization_contact(
        participants,
        states,
        rates,
        search,
        closure,
        route_state,
        0.01,
        rest,
        activation_distance=0.1,
    )

    assert bool(result.successful)
    assert len(result.generalized_efforts) == 2
    np.testing.assert_allclose(
        result.assembly.action_reaction_residual, 0.0, atol=1.0e-10
    )


def test_contact_cone_impact_and_rolling_resistance_are_dissipative() -> None:
    _, _, kinematics, _, _ = _closure_case()
    local_dimension = 2
    route_count = sum(batch.capacity for batch in kinematics.batches)
    blocks = jnp.broadcast_to(jnp.eye(local_dimension), (route_count, 2, 2))
    materials = phx.applications.contact.ContactMaterialPairTable.uniform(
        normal_stiffness=1.0,
        static_friction=0.5,
        dynamic_friction=0.5,
        restitution=0.2,
    )
    certificate = _certificate()
    program = phx.applications.contact.build_contact_cone_program(
        kinematics,
        materials,
        local_block_contact_response(blocks),
        certificate=certificate,
        compliance=1.0e-8,
    )
    result = phx.applications.contact.solve_contact_cone(program)
    rolling = phx.applications.contact.evaluate_rolling_spinning_resistance(
        phx.applications.contact.RollingSpinningResistancePlan(
            rolling_coefficient=0.05,
            spinning_coefficient=0.02,
        ),
        result.impulse[:, 0],
        jnp.broadcast_to(jnp.asarray((0.2, 0.1, 0.3)), (route_count, 3)),
        jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0)), (route_count, 3)),
        jnp.ones((route_count,)),
    )
    differentiable_program = _single_program(
        jnp.asarray(((-1.0, 0.0),)), "interior-cone-derivative"
    )
    differentiable_result = phx.applications.contact.solve_contact_cone(
        differentiable_program
    )
    cone_derivative = phx.applications.contact.contact_cone_solution_jvp(
        differentiable_program,
        differentiable_result,
        ContactConeTangent(differentiable_program, free_velocity=((0.1, 0.0),)),
        regularity=SVDSolvePolicy(DenseSVD(algorithm="qr")),
    )

    assert bool(result.evidence.successful)
    assert bool(rolling.successful)
    assert bool(result.evidence.certificate.cone_valid)
    assert jnp.all(rolling.dissipated_work >= 0.0)
    assert bool(cone_derivative.evidence.successful)
    np.testing.assert_allclose(
        cone_derivative.impulse_tangent, ((-0.1, 0.0),), atol=1.0e-10
    )
    assert (
        # ty: ignore[missing-union-attribute]
        cone_derivative.evidence.numeric_revision.solver_id
        == differentiable_result.evidence.numeric_revision.solver_id
    )
    np.testing.assert_array_equal(
        cone_derivative.evidence.route_keys,
        differentiable_program.route_keys,
    )
    np.testing.assert_array_equal(
        cone_derivative.evidence.route_mask,
        differentiable_program.valid,
    )
    assert jnp.all(
        # ty: ignore[not-subscriptable]
        cone_derivative.evidence.branch_margins[differentiable_program.valid] > 0.0
    )


def _interface_case(gap: Any = -0.05) -> Any:
    interface = phx.discretization.ContactInterfacePlan(
        jnp.asarray(((0, 1),)),
        jnp.asarray(((0.5, 0.5),)),
        jnp.asarray(((0, 1),)),
        jnp.asarray(((0.5, 0.5),)),
        jnp.asarray(((0.0, 1.0),)),
        jnp.asarray((1.0,)),
        plus_node_count=2,
        minus_node_count=2,
    )
    plus = jnp.asarray(((-0.5, gap), (0.5, gap)))
    minus = jnp.asarray(((-1.0, 0.0), (1.0, 0.0)))
    kinematics = phx.discretization.evaluate_contact_interface(interface, plus, minus)
    return interface, kinematics


def test_mortar_nitsche_and_mesh_tie_share_balanced_interface_assembly() -> None:
    interface, kinematics = _interface_case()
    mortar_plan = phx.applications.contact.MortarContactPlan(penalty=100.0, friction=0.3)
    state = phx.applications.contact.MortarContactState.initialize(interface, mortar_plan)
    mortar = phx.applications.contact.evaluate_mortar_contact(
        mortar_plan, interface, kinematics, state
    )
    nitsche = phx.applications.contact.evaluate_nitsche_contact(
        phx.applications.contact.UnbiasedNitscheContactPlan(100.0),
        interface,
        kinematics,
        jnp.asarray((0.0,)),
        minus_normal_stress=jnp.asarray((0.0,)),
    )
    tie = phx.applications.contact.evaluate_mesh_tie(
        phx.applications.contact.MeshTiePlan(100.0),
        interface,
        kinematics,
    )
    mortar_derivative = phx.applications.contact.mortar_gap_jvp(
        mortar_plan,
        interface,
        kinematics,
        state,
        jnp.ones_like(kinematics.gap),
    )

    assert bool(mortar.evidence.successful)
    assert bool(nitsche.successful)
    assert bool(tie.successful)
    assert mortar.candidate_state.normal_multiplier[0] > 0.0
    np.testing.assert_allclose(mortar.residual.action_reaction_residual, 0.0)
    np.testing.assert_allclose(nitsche.residual.action_reaction_residual, 0.0)
    assert bool(mortar_derivative.evidence.successful)


def test_hydroelastic_rough_and_lubricated_patch_closures_are_physical() -> None:
    interface, kinematics = _interface_case()
    velocity = jnp.asarray(((0.2, -0.1),))
    hydro = phx.applications.contact.evaluate_hydroelastic_contact(
        interface,
        kinematics,
        phx.applications.contact.HydroelasticMaterialPlan(
            modulus=1.0e5,
            slab_thickness=0.1,
            dissipation=0.2,
            friction=0.3,
        ),
        None,
        velocity,
    )
    hertz = phx.applications.contact.hertz_sphere_half_space(1.0, 1000.0, 10.0)
    homogenized = phx.applications.contact.evaluate_homogenized_rough_contact(
        phx.applications.contact.HomogenizedRoughContactPlan(
            pressure_scale=10.0,
            separation_scale=0.1,
            rms_roughness=0.02,
        ),
        jnp.asarray((0.05,)),
    )
    rough_plan = phx.applications.contact.PeriodicRoughContactPlan(
        jnp.ones((4, 4)), maximum_iterations=100, tolerance=1.0e-8
    )
    rough = phx.applications.contact.solve_periodic_rough_contact(
        rough_plan, -0.1 * jnp.ones((4, 4))
    )
    lubrication = phx.applications.contact.evaluate_lubrication_contact(
        phx.applications.contact.LubricationContactPlan(
            viscosity=0.1,
            minimum_film_thickness=1.0e-4,
            asperity_transition=0.01,
        ),
        jnp.asarray((0.005,)),
        jnp.asarray((-0.1,)),
        jnp.asarray(((0.2,),)),
        jnp.asarray((1.0,)),
        asperity_pressure=jnp.asarray((100.0,)),
    )

    assert bool(hydro.evidence.successful)
    assert hydro.pressure[0] > 0.0
    assert hertz.contact_radius > 0.0 and hertz.maximum_pressure > 0.0
    assert bool(homogenized.successful)
    assert bool(rough.evidence.successful)
    assert bool(lubrication.successful)
    assert lubrication.dissipated_power[0] >= 0.0


def test_state_transfer_preconditioner_and_fixed_branch_derivatives_are_qualified() -> (
    None
):
    _, _, kinematics, closure, state = _closure_case()
    capacity = state.capacity
    evaluation = phx.applications.contact.evaluate_contact_closure(
        closure, kinematics, state
    )
    derivative = phx.applications.contact.contact_closure_gap_jvp(
        closure,
        kinematics,
        state,
        tuple(jnp.ones_like(batch.gap) for batch in kinematics.batches),
    )
    graph = phx.applications.contact.ContactGraphPlan.from_kinematics(kinematics)
    blocks = jnp.broadcast_to(jnp.eye(2), (capacity, 2, 2))
    preconditioned = phx.applications.contact.apply_contact_block_preconditioner(
        phx.applications.contact.ContactBlockPreconditionerPlan(2),
        blocks,
        jnp.ones((capacity, 2)),
        graph=graph,
    )
    parent_slots = jnp.arange(capacity, dtype=jnp.int32)[:, None]
    transfer = phx.applications.contact.transfer_contact_route_state(
        phx.applications.contact.ContactStateTransferPlan(
            state.route_keys + 1000,
            parent_slots,
            jnp.ones_like(parent_slots, dtype=jnp.float64),
        ),
        evaluation.candidate_state,
    )

    assert bool(derivative.evidence.successful)
    assert bool(preconditioned.successful)
    assert bool(transfer.evidence.successful)
    assert jnp.all(transfer.state.wear_depth >= evaluation.candidate_state.wear_depth)


def test_advanced_contact_solvers_certify_the_same_interior_solution() -> None:
    program = _single_program(
        jnp.asarray(((-1.0, 0.0),)), "advanced-cone-program", tolerance=1.0e-6
    )
    sap = phx.applications.contact.solve_contact_sap(
        program,
        solver=phx.applications.contact.SAPContactSolverPlan(
            maximum_iterations=100, tolerance=1.0e-8
        ),
    )
    semismooth = phx.applications.contact.solve_contact_semismooth(
        program,
        solver=phx.applications.contact.SemismoothContactSolverPlan(tolerance=1.0e-8),
    )
    primal_dual = phx.applications.contact.solve_contact_primal_dual(
        program,
        solver=phx.applications.contact.PrimalDualContactSolverPlan(tolerance=1.0e-6),
    )

    assert bool(sap.evidence.successful)
    assert bool(semismooth.evidence.successful)
    assert bool(primal_dual.evidence.successful)
    for result in (sap, semismooth, primal_dual):
        assert bool(contact_cone_numeric_revision_matches(program, result))
        assert bool(contact_cone_result_is_certified(program, result))
        np.testing.assert_allclose(result.candidate_impulse, result.impulse)
        np.testing.assert_allclose(
            result.candidate_post_relative_velocity,
            result.post_relative_velocity,
        )
        np.testing.assert_allclose(
            result.candidate_contact_law_velocity,
            result.contact_law_velocity,
        )
    np.testing.assert_allclose(sap.impulse, ((1.0, 0.0),), atol=1.0e-6)
    np.testing.assert_allclose(semismooth.impulse, ((1.0, 0.0),), atol=1.0e-6)
    np.testing.assert_allclose(primal_dual.impulse, ((1.0, 0.0),), atol=1.0e-4)


def test_contact_cone_rejects_stale_certificate_and_unsupported_material_tangent() -> (
    None
):
    program = _single_program(jnp.asarray(((-1.0, 0.0),)), "cone-fail-closed", key=7)
    result = phx.applications.contact.solve_contact_sap(
        program,
        solver=phx.applications.contact.SAPContactSolverPlan(
            maximum_iterations=100,
            tolerance=1.0e-8,
        ),
    )
    stale = eqx.tree_at(
        lambda value: value.free_velocity, program, jnp.asarray(((-2.0, 0.0),))
    )
    stale_derivative = phx.applications.contact.contact_cone_solution_jvp(
        stale, result, ContactConeTangent(stale)
    )
    unavailable = _single_program(
        program.free_velocity,
        "cone-unavailable-material",
        key=7,
        mechanical_available=False,
    )
    failed = phx.applications.contact.solve_contact_sap(
        unavailable,
        solver=phx.applications.contact.SAPContactSolverPlan(
            maximum_iterations=100,
            tolerance=1.0e-8,
        ),
    )
    failed_derivative = phx.applications.contact.contact_cone_solution_jvp(
        unavailable, failed, ContactConeTangent(unavailable)
    )

    assert not bool(contact_cone_numeric_revision_matches(stale, result))
    assert not bool(contact_cone_result_is_certified(stale, result))
    assert not bool(stale_derivative.evidence.successful)
    np.testing.assert_array_equal(stale_derivative.impulse_tangent, 0.0)
    assert not bool(failed.evidence.successful)
    assert not bool(failed.evidence.certificate.material_law_complete)
    assert not bool(contact_cone_result_is_certified(unavailable, failed))
    np.testing.assert_array_equal(failed.impulse, 0.0)
    assert jnp.linalg.norm(failed.candidate_impulse) > 0.0
    assert not bool(failed_derivative.evidence.successful)
    np.testing.assert_array_equal(failed_derivative.impulse_tangent, 0.0)


def test_rigid_and_point_contact_participants_preserve_kinematics_and_duality() -> None:
    surface_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0, 1)),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),)),
    )
    rigid = phx.applications.contact.RigidContactParticipant(
        surface_plan,
        jnp.asarray(((-0.5, 0.0), (0.5, 0.0))),
        jnp.asarray((0, 0)),
        body_count=1,
    )
    state = (jnp.zeros((1, 2)), jnp.zeros((1, 1)))
    direction = (
        jnp.asarray(((0.2, -0.1),)),
        jnp.asarray(((0.3,),)),
    )
    force = jnp.asarray(((1.0, 2.0), (-0.5, 0.25)))
    duality = rigid.duality_evidence(state, direction, force)
    scene, positions, kinematics, _, _ = _closure_case()
    filtered = phx.discretization.filter_geometric_contacts(
        phx.discretization.GeometricContactFilterPlan(
            require_closed_surface=False,
            normal_alignment=-1.0,
        ),
        scene,
        kinematics,
        positions,
    )
    point_space = phx.linalg.ArraySpace((2, 2), dtype=np.float64)
    point_participant = phx.applications.contact.prepare_point_contact_participant(
        point_space,
        jnp.asarray(((0.0, 0.0), (1.0, 0.0))),
    )

    assert bool(duality.valid)
    assert bool(filtered.evidence.successful)
    assert point_participant.surface_plan.intrinsic_dimension == 0
    np.testing.assert_allclose(
        point_participant.positions(point_space.zeros()),
        ((0.0, 0.0), (1.0, 0.0)),
    )
    assert filtered.evidence.output_contacts > 0


def test_global_reynolds_film_reports_residual_and_balanced_traction() -> None:
    mesh = phx.discretization.CellMesh(
        jnp.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
        (
            phx.discretization.CellBlock(
                "film",
                "triangle",
                jnp.asarray(((0, 1, 2),), dtype=jnp.int32),
            ),
        ),
    )
    interface = phx.discretization.ContactInterfacePlan(
        jnp.asarray(((0, 1, 2),)),
        jnp.asarray(((1.0 / 3.0,) * 3,)),
        jnp.asarray(((0, 1, 2),)),
        jnp.asarray(((1.0 / 3.0,) * 3,)),
        jnp.asarray(((0.0, 0.0, 1.0),)),
        jnp.asarray((0.5,)),
        plus_node_count=3,
        minus_node_count=3,
    )
    prepared = phx.applications.contact.ReynoldsFilmPlan(
        mesh,
        interface,
        viscosity=1.0,
        boundary_conditions=phx.applications.contact.ReynoldsPressureBoundaryConditions(
            jnp.asarray((0, 1, 2)), jnp.zeros((3,))
        ),
    ).prepare()
    result = prepared.evaluate(
        prepared.initialize(jnp.float64),
        jnp.ones((3,)),
        jnp.zeros((3,)),
        jnp.zeros((3, 3)),
    )

    assert bool(result.successful)
    assert result.evidence.pde_residual == 0.0
    assert jnp.allclose(result.interface_residual.action_reaction_residual, 0.0)


@pytest.mark.parametrize("empty_new", (False, True))
def test_route_remap_multimap_first_source_and_duplicate_flags(empty_new: bool) -> None:
    _, _, epoch, _, previous = _closure_case()
    count = previous.capacity
    old_keys = np.arange(count, dtype=np.int64)
    old_keys[:5] = (8, 8, -4, np.iinfo(np.int64).max, np.iinfo(np.int64).max)
    old_valid = np.ones(count, dtype=np.bool_)
    old_valid[3] = False
    new_keys = np.arange(count, dtype=np.int64) + 100
    new_keys[:5] = (8, -4, -4, np.iinfo(np.int64).max, 8)
    new_valid = np.ones(count, dtype=np.bool_)
    new_valid[4] = False
    previous = eqx.tree_at(
        lambda s: (s.route_keys, s.valid, s.wear_depth),
        previous,
        (
            jnp.asarray(old_keys),
            jnp.asarray(old_valid),
            jnp.arange(count, dtype=jnp.float64),
        ),
    )
    batch = eqx.tree_at(
        lambda b: (b.route_keys, b.valid),
        epoch.batches[0],
        (jnp.asarray(new_keys), jnp.asarray(new_valid)),
    )
    epoch = eqx.tree_at(lambda e: e.batches, epoch, () if empty_new else (batch,))
    result = phx.applications.contact.remap_contact_route_state(previous, epoch)
    if empty_new:
        assert result.candidate.capacity == 0
        assert int(result.disappeared) == int(np.sum(old_valid))
        assert int(result.duplicate_keys) == 0
        return
    sources = {
        int(key): [i for i in range(count) if old_valid[i] and old_keys[i] == key]
        for key in new_keys
    }
    expected = [
        float(sources[int(key)][0]) if new_valid[i] and sources[int(key)] else 0.0
        for i, key in enumerate(new_keys)
    ]
    duplicate = [
        new_valid[i]
        and (len(sources[int(key)]) > 1 or np.sum(new_valid & (new_keys == key)) > 1)
        for i, key in enumerate(new_keys)
    ]
    np.testing.assert_array_equal(result.candidate.wear_depth, expected)
    np.testing.assert_array_equal(result.candidate.route_keys, new_keys)
    assert int(result.duplicate_keys) == sum(duplicate)
    assert int(result.continued) == sum(
        bool(new_valid[i] and sources[int(key)]) for i, key in enumerate(new_keys)
    )
    assert int(result.created) == sum(
        bool(new_valid[i] and not sources[int(key)]) for i, key in enumerate(new_keys)
    )
    assert int(result.disappeared) == sum(
        bool(old_valid[i] and not np.any(new_valid & (new_keys == key)))
        for i, key in enumerate(old_keys)
    )
    assert not bool(result.successful)
    assert result.commit() is result.candidate
    assert result.rollback() is previous


@pytest.mark.strict_jax
def test_unified_cone_dispatch_all_solvers_and_cotangent_contract() -> None:
    program = _single_program(
        jnp.asarray(((-1.0, 0.2),)), "unified-dispatch-closure", tolerance=1.0e-5
    )
    solvers = (
        ContactConeSolverPlan(maximum_iterations=2000, absolute_tolerance=1.0e-10),
        SAPContactSolverPlan(
            maximum_iterations=1000, tolerance=1.0e-10, restart="gradient-adaptive"
        ),
        SemismoothContactSolverPlan(tolerance=1.0e-10),
        PrimalDualContactSolverPlan(outer_iterations=8, tolerance=1.0e-6),
        MatrixFreePGSContactSolverPlan(maximum_iterations=200, tolerance=1.0e-10),
    )
    results = [solve_contact_cone(program, solver=plan) for plan in solvers]
    for res in results:
        assert bool(res.evidence.successful)
        assert bool(contact_cone_numeric_revision_matches(program, res))
        assert bool(contact_cone_result_is_certified(program, res))
        np.testing.assert_allclose(res.impulse, ((1.0, -0.2),), atol=1.0e-4)

    with pytest.raises(ValueError, match="Uncomputed friction cotangents must be None"):
        ContactConeCotangent(
            program,
            torsional_friction=jnp.zeros((1,), dtype=jnp.float64),
            friction_computed=False,
        )
    with pytest.raises(ValueError, match="Uncomputed friction cotangents must be None"):
        ContactConeCotangent(
            program,
            rolling_friction=jnp.zeros((1,), dtype=jnp.float64),
            friction_computed=False,
        )
