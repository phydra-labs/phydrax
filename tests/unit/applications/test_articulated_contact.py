#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.applications.contact._articulated import (
    apply_articulated_contact_impulse,
    build_contact_velocity_operator,
    build_delassus_operator,
    prepare_articulated_contact,
    solve_articulated_contact,
)
from phydrax.applications.contact._cone import (
    contact_cone_space,
    ContactBlockLayout,
    ContactCertificatePolicy,
    dense_contact_response,
)


_CERTIFICATE = ContactCertificatePolicy(
    ("contact",),
    reference_velocity=1.0,
    impulse_tolerance=1.0e-8,
    law_velocity_tolerance=1.0e-8,
    slip_speed_tolerance=1.0e-8,
    complementarity_work_tolerance=1.0e-8,
    friction_work_tolerance=1.0e-8,
)


def _robot_plan() -> Any:
    return phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0,), dtype=jnp.int64),
        ambient_dimension=2,
        allow_isolated_vertices=True,
        participant_ids=0,
        body_ids=0,
        material_ids=0,
        pair_policy=phx.discretization.ContactPairPolicy(
            1, allowed_participant_pairs=jnp.asarray(((0, 1),), dtype=jnp.int64)
        ),
    )


def _ground_plan() -> Any:
    return phx.discretization.CollisionSurfacePlan(
        jnp.asarray((1, 2), dtype=jnp.int64),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
        participant_ids=1,
        body_ids=1,
        material_ids=0,
        static_mask=True,
        pair_policy=phx.discretization.ContactPairPolicy(
            2, allowed_participant_pairs=jnp.asarray(((0, 1),), dtype=jnp.int64)
        ),
    )


def _articulated_case() -> Any:
    configuration_space = phx.linalg.ArraySpace((1,), dtype=np.float64)
    tangent_space = phx.linalg.ArraySpace((2,), dtype=np.float64)
    plan = _robot_plan()

    def positions(configuration: Any) -> Any:
        return jnp.stack((jnp.asarray(0.0, dtype=configuration.dtype), configuration[0]))[
            None, :
        ]

    def velocities(configuration: Any, velocity: Any) -> Any:
        del configuration
        return jnp.stack((jnp.asarray(0.0, dtype=velocity.dtype), velocity[0]))[None, :]

    def effort_pullback(configuration: Any, surface_effort: Any) -> Any:
        del configuration
        return jnp.asarray((surface_effort[0, 1], 0.0), dtype=surface_effort.dtype)

    participant = phx.applications.contact.make_articulated_contact_participant(
        plan,
        configuration_space,
        positions,
        tangent_space=tangent_space,
        velocity_action=velocities,
        effort_pullback_action=effort_pullback,
        participant_id="articulated-test-robot",
    )
    ground_space = phx.linalg.ArraySpace((0,), dtype=np.float64)
    ground = phx.discretization.FunctionContactParticipant(
        _ground_plan(),
        ground_space,
        lambda state: jnp.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=state.dtype),
        tangent_space=ground_space,
        participant_id="articulated-test-ground",
    )
    configuration = jnp.asarray((0.05,), dtype=jnp.float64)
    free_velocity = jnp.asarray((-1.0, 0.37), dtype=jnp.float64)
    scene = phx.discretization.ContactParticipantScene((participant, ground))
    ground_state = ground_space.zeros()
    world_positions = scene.positions((configuration, ground_state))
    world_velocities = scene.velocities(
        (configuration, ground_state), (free_velocity, ground_state)
    )
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=1,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    candidates = search.build(scene, world_positions)
    kinematics = phx.discretization.evaluate_contact_kinematics(
        scene,
        candidates,
        world_positions,
        world_velocities,
        0.01,
        rest_positions=world_positions,
        activation_distance=0.1,
    )
    materials = phx.applications.contact.ContactMaterialPairTable.uniform(
        normal_stiffness=1.0,
        static_friction=0.0,
        dynamic_friction=0.0,
        restitution=0.0,
    )
    inverse_mass = phx.linalg.DenseLinearOperator(
        jnp.asarray(((0.5, 0.0), (0.0, 0.0)), dtype=jnp.float64),
        source=phx.linalg.DualSpace(tangent_space),
        target=tangent_space,
    )
    return (
        participant,
        configuration,
        free_velocity,
        kinematics,
        materials,
        inverse_mass,
    )


def test_function_participant_uses_explicit_equal_spaces_and_true_efforts() -> None:
    plan = _robot_plan()
    space = phx.linalg.ArraySpace((1, 2), dtype=np.float64)

    def identity_positions(configuration: Any) -> Any:
        return configuration

    participant = phx.discretization.FunctionContactParticipant(
        plan,
        space,
        identity_positions,
        tangent_space=space,
        participant_id="equal-space-participant-test",
    )
    state = jnp.asarray(((1.0, 2.0),), dtype=jnp.float64)
    rate = jnp.asarray(((0.25, -0.5),), dtype=jnp.float64)
    effort = jnp.asarray(((3.0, -2.0),), dtype=jnp.float64)

    assert participant.tangent_space.compatible(participant.source_space)
    np.testing.assert_allclose(participant.velocities(state, rate), rate)
    np.testing.assert_allclose(participant.effort_pullback(state, effort), effort)
    assert participant.effort_space.compatible(phx.linalg.DualSpace(space))
    assert bool(participant.duality_evidence(state, rate, effort).valid)

    distinct = phx.linalg.ArraySpace((3,), dtype=np.float64)
    with pytest.raises(ValueError, match="Distinct configuration and tangent spaces"):
        phx.discretization.FunctionContactParticipant(
            plan,
            space,
            identity_positions,
            tangent_space=distinct,
        )


def test_distinct_configuration_and_tangent_spaces_validate_velocity_and_effort() -> None:
    participant, configuration, velocity, _, _, _ = _articulated_case()
    world_velocity = participant.velocities(configuration, velocity)
    surface_effort = jnp.asarray(((0.0, 2.0),), dtype=jnp.float64)
    evidence = participant.duality_evidence(configuration, velocity, surface_effort)

    assert participant.source_space.size == 1
    assert participant.tangent_space.size == 2
    assert world_velocity.shape == (1, 2)
    assert participant.effort_pullback(configuration, surface_effort).shape == (2,)
    assert bool(evidence.valid)
    with pytest.raises(ValueError, match="Vector must have shape"):
        participant.velocities(configuration, jnp.zeros((1,), dtype=jnp.float64))


def test_delassus_composition_matches_dense_g_minv_g_dual_transpose() -> None:
    participant, configuration, _, kinematics, _, inverse_mass = _articulated_case()
    velocity_operator = build_contact_velocity_operator(
        participant, configuration, kinematics
    )
    delassus = build_delassus_operator(velocity_operator, inverse_mass)
    policy = phx.linalg.MaterializationPolicy(max_entries=64, max_bytes=4096)
    velocity_matrix = phx.linalg.materialize(velocity_operator, policy)
    inverse_mass_matrix = phx.linalg.materialize(inverse_mass, policy)
    delassus_matrix = phx.linalg.materialize(delassus, policy)

    np.testing.assert_allclose(
        delassus_matrix,
        velocity_matrix @ inverse_mass_matrix @ velocity_matrix.T,
        atol=1.0e-12,
    )

    wrong_space = phx.linalg.ArraySpace((3,), dtype=np.float64)
    wrong_inverse_mass = phx.linalg.DenseLinearOperator(
        jnp.eye(3, dtype=jnp.float64), source=wrong_space, target=wrong_space
    )
    with pytest.raises(ValueError, match="contact tangent dual to its tangent"):
        build_delassus_operator(velocity_operator, wrong_inverse_mass)


def test_frictionless_articulated_impact_applies_constrained_generalized_impulse() -> (
    None
):
    participant, configuration, free, kinematics, materials, inverse_mass = (
        _articulated_case()
    )
    prepared = prepare_articulated_contact(
        participant,
        configuration,
        free,
        kinematics,
        materials,
        inverse_mass,
        certificate=_CERTIFICATE,
    )
    result = solve_articulated_contact(prepared)

    assert bool(result.evidence.successful)
    assert bool(result.evidence.preparation.successful)
    assert bool(result.evidence.cone.successful)
    assert bool(result.evidence.duality.valid)
    assert bool(result.evidence.contact_certificate_valid)
    assert bool(result.evidence.cone.certificate.complementarity_valid)
    assert bool(result.evidence.cone.certificate.cone_valid)
    assert result.evidence.minimum_law_normal_velocity >= -1.0e-10
    assert result.evidence.minimum_physical_normal_velocity >= -1.0e-10
    assert result.post_contact_velocity[0, 0] >= -1.0e-10
    np.testing.assert_allclose(result.post_velocity[1], free[1], atol=1.0e-12)
    np.testing.assert_allclose(
        result.evidence.duality.contact_power,
        result.evidence.duality.generalized_power,
        atol=1.0e-12,
    )


def test_matrix_free_inverse_mass_requires_explicit_bounded_certification() -> None:
    participant, configuration, free, kinematics, materials, dense_inverse = (
        _articulated_case()
    )
    tangent = participant.tangent_space
    diagonal = jnp.asarray((0.5, 0.0), dtype=jnp.float64)

    def action(effort: Any) -> Any:
        return diagonal * effort

    matrix_free = phx.linalg.FunctionLinearOperator(
        action,
        source=phx.linalg.DualSpace(tangent),
        target=tangent,
        transpose_action=action,
        operator_id="matrix-free-inverse-mass-test",
    )
    arguments = (participant, configuration, free, kinematics, materials)

    with pytest.raises(ValueError, match="explicit bounded"):
        prepare_articulated_contact(*arguments, matrix_free, certificate=_CERTIFICATE)
    with pytest.raises(phx.linalg.LinearCapabilityError):
        prepare_articulated_contact(
            *arguments,
            matrix_free,
            certificate=_CERTIFICATE,
            inverse_mass_materialization=phx.linalg.MaterializationPolicy(max_entries=1),
        )
    bounded = prepare_articulated_contact(
        *arguments,
        matrix_free,
        certificate=_CERTIFICATE,
        inverse_mass_materialization=phx.linalg.MaterializationPolicy(max_entries=4),
    )
    explicit = prepare_articulated_contact(
        *arguments, dense_inverse, certificate=_CERTIFICATE
    )

    for prepared, route in (
        (bounded, "bounded-materialization"),
        (explicit, "explicit-dense-matrix"),
    ):
        certificate = prepared.evidence.inverse_mass_certificate
        assert certificate is not None
        assert certificate.route == route
        assert bool(certificate.successful)
        assert bool(prepared.evidence.successful)
        evidence = certificate.property_evidence
        assert evidence is not None
        assert bool(evidence.hermitian) and bool(evidence.positive_semidefinite)
        np.testing.assert_allclose(
            jnp.sort(evidence.eigenvalues), (0.0, 0.5), atol=1.0e-12
        )


def test_articulated_contact_preparation_marks_incomplete_material_and_keeps_free_velocity() -> (
    None
):
    for material_id in (-1, 1):
        participant, configuration, free, kinematics, materials, inverse_mass = (
            _articulated_case()
        )
        changed = eqx.tree_at(
            lambda epoch: epoch.batches[0].left_material_ids,
            kinematics,
            jnp.full_like(kinematics.batches[0].left_material_ids, material_id),
        )
        prepared = prepare_articulated_contact(
            participant,
            configuration,
            free,
            changed,
            materials,
            inverse_mass,
            certificate=_CERTIFICATE,
        )
        result = solve_articulated_contact(prepared)

        assert not bool(prepared.evidence.material_law_complete)
        assert not bool(result.evidence.successful)
        assert bool(result.evidence.fail_closed)
        np.testing.assert_array_equal(result.impulse, jnp.zeros_like(result.impulse))
        np.testing.assert_array_equal(result.post_velocity, free)


def test_articulated_contact_cone_refuses_incomplete_material_certificate_without_impulse() -> (
    None
):
    participant, configuration, free, kinematics, materials, inverse_mass = (
        _articulated_case()
    )
    unavailable = eqx.tree_at(
        lambda table: table.mechanical_available,
        materials,
        jnp.zeros_like(materials.mechanical_available),
    )
    prepared = prepare_articulated_contact(
        participant,
        configuration,
        free,
        kinematics,
        unavailable,
        inverse_mass,
        certificate=_CERTIFICATE,
    )
    result = solve_articulated_contact(prepared)

    assert not bool(result.evidence.preparation.material_law_complete)
    assert not bool(result.evidence.cone.certificate.material_law_complete)
    assert not bool(result.evidence.successful)
    np.testing.assert_array_equal(result.impulse, jnp.zeros_like(result.impulse))
    np.testing.assert_array_equal(result.post_velocity, free)


def test_articulated_contact_complete_material_certifies_zero_impulse() -> None:
    participant, configuration, free, kinematics, materials, inverse_mass = (
        _articulated_case()
    )
    padded = eqx.tree_at(
        lambda epoch: (
            epoch.batches[0].valid,
            epoch.batches[0].left_material_ids,
        ),
        kinematics,
        (
            jnp.zeros_like(kinematics.batches[0].valid),
            jnp.full_like(kinematics.batches[0].left_material_ids, -1),
        ),
    )
    prepared = prepare_articulated_contact(
        participant,
        configuration,
        free,
        padded,
        materials,
        inverse_mass,
        certificate=_CERTIFICATE,
    )
    result = solve_articulated_contact(prepared)

    assert bool(prepared.evidence.material_law_complete)
    assert bool(result.evidence.successful)
    np.testing.assert_array_equal(result.impulse, jnp.zeros_like(result.impulse))
    np.testing.assert_array_equal(result.post_velocity, free)


def test_articulated_contact_rejects_indefinite_delassus_and_rolls_back() -> None:
    participant, configuration, free, kinematics, materials, _ = _articulated_case()
    inverse_mass = phx.linalg.DenseLinearOperator(
        jnp.asarray(((-0.5, 0.0), (0.0, 0.0)), dtype=jnp.float64),
        source=phx.linalg.DualSpace(participant.tangent_space),
        target=participant.tangent_space,
    )
    prepared = prepare_articulated_contact(
        participant,
        configuration,
        free,
        kinematics,
        materials,
        inverse_mass,
        certificate=_CERTIFICATE,
    )
    result = solve_articulated_contact(prepared)

    operator_certificate = prepared.evidence.inverse_mass_certificate
    assert operator_certificate is not None
    evidence = operator_certificate.property_evidence
    assert evidence is not None
    assert bool(evidence.hermitian)
    assert not bool(evidence.positive_semidefinite)
    assert float(jnp.min(evidence.eigenvalues)) < 0.0
    assert not bool(operator_certificate.successful)
    assert not bool(prepared.evidence.mass_successful)
    assert not bool(prepared.evidence.response_probe_nonnegative)
    assert not bool(prepared.evidence.successful)
    assert not bool(result.evidence.successful)
    assert bool(result.evidence.fail_closed)
    np.testing.assert_array_equal(result.impulse, jnp.zeros_like(result.impulse))
    np.testing.assert_array_equal(result.post_velocity, free)


def test_articulated_contact_rejects_stale_cone_numeric_revision() -> None:
    participant, configuration, free, kinematics, materials, inverse_mass = (
        _articulated_case()
    )
    prepared = prepare_articulated_contact(
        participant,
        configuration,
        free,
        kinematics,
        materials,
        inverse_mass,
        certificate=_CERTIFICATE,
    )
    cone_result = phx.applications.contact.solve_contact_cone(prepared.program)
    changed_program = eqx.tree_at(
        lambda program: program.response,
        prepared.program,
        2.0 * prepared.program.response,
    )
    changed_prepared = eqx.tree_at(lambda value: value.program, prepared, changed_program)
    result = apply_articulated_contact_impulse(changed_prepared, cone_result)

    assert not bool(result.evidence.numeric_revision_matches)
    assert not bool(result.evidence.successful)
    assert bool(result.evidence.fail_closed)
    np.testing.assert_array_equal(result.impulse, jnp.zeros_like(result.impulse))
    np.testing.assert_array_equal(result.post_velocity, free)


def test_signorini_and_coulomb_share_static_and_sliding_contact_law() -> None:
    sticking = phx.applications.contact.solve_contact_cone(
        _single_contact_program(0.2, static_friction=0.5, dynamic_friction=0.3)
    )
    sliding = phx.applications.contact.solve_contact_cone(
        _single_contact_program(1.0, static_friction=0.5, dynamic_friction=0.3)
    )

    assert bool(sticking.evidence.successful)
    assert bool(sliding.evidence.successful)
    np.testing.assert_allclose(sticking.impulse, ((1.0, -0.2),), atol=1.0e-8)
    np.testing.assert_allclose(sticking.contact_law_velocity, 0.0, atol=1.0e-8)
    np.testing.assert_allclose(sliding.impulse, ((1.0, -0.3),), atol=1.0e-8)
    np.testing.assert_allclose(sliding.contact_law_velocity, ((0.0, 0.7),), atol=1.0e-8)
    for solved in (sticking, sliding):
        certificate = solved.evidence.certificate
        assert bool(certificate.complementarity_valid)
        assert bool(certificate.friction_law_valid)
        assert bool(certificate.friction_work_valid)
        assert float(certificate.physical_tangential_work) <= 0.0


def _cone_program(
    free: Any,
    matrix: Any,
    *,
    dynamic_friction: Any,
    static_friction: Any | None = None,
    normal_bias: Any = 0.0,
    restitution: Any = 0.0,
    program_id: str = "single-contact-law-test",
) -> Any:
    free_ = jnp.asarray(free, dtype=jnp.float64)
    space = contact_cone_space(free_.shape[0], free_.shape[1], jnp.float64)
    return phx.applications.contact.ContactConeProgram(
        dense_contact_response(matrix, space),
        free_,
        0.0,
        dynamic_friction,
        jnp.asarray((1,), dtype=jnp.int64),
        jnp.asarray((True,)),
        ContactBlockLayout.coulomb(free_.shape[0], free_.shape[1]),
        _CERTIFICATE,
        program_id,
        static_friction=static_friction,
        normal_bias=normal_bias,
        restitution=restitution,
    )


def _single_contact_program(
    tangential_velocity: Any,
    *,
    static_friction: Any,
    dynamic_friction: Any,
    effective_normal: Any = 1.0,
) -> Any:
    return _cone_program(
        jnp.asarray(((-1.0, tangential_velocity),), dtype=jnp.float64),
        jnp.asarray(((effective_normal, 0.0), (0.0, 1.0)), dtype=jnp.float64),
        dynamic_friction=jnp.asarray((dynamic_friction,), dtype=jnp.float64),
        static_friction=jnp.asarray((static_friction,), dtype=jnp.float64),
    )


def test_unequal_mass_frictionless_impact_and_singular_psd_route_are_supported() -> None:
    inverse_effective_mass = 1.0 / 2.0 + 1.0 / 3.0
    restitution = 0.25
    closing_velocity = -1.2
    program = _cone_program(
        jnp.asarray(((closing_velocity, 0.0),), dtype=jnp.float64),
        jnp.asarray(((inverse_effective_mass, 0.0), (0.0, 0.0)), dtype=jnp.float64),
        dynamic_friction=0.0,
        normal_bias=restitution * closing_velocity,
        restitution=restitution,
        program_id="unequal-mass-frictionless-impact",
    )
    result = phx.applications.contact.solve_contact_cone(program)

    expected_impulse = -(1.0 + restitution) * closing_velocity
    expected_impulse /= inverse_effective_mass
    assert bool(result.evidence.successful)
    np.testing.assert_allclose(
        result.impulse[0, 0], expected_impulse, rtol=1.0e-8, atol=1.0e-8
    )
    np.testing.assert_allclose(result.impulse[0, 1], 0.0, atol=0.0)
    np.testing.assert_allclose(result.contact_law_velocity, 0.0, atol=1.0e-8)
    np.testing.assert_allclose(
        result.post_relative_velocity[0, 0],
        -restitution * closing_velocity,
        rtol=1.0e-8,
    )


def test_fixed_route_cone_jit_and_vmap_match_eager() -> None:
    program = _single_contact_program(0.2, static_friction=0.5, dynamic_friction=0.3)
    eager = phx.applications.contact.solve_contact_cone(program)
    compiled = jax.jit(phx.applications.contact.solve_contact_cone)(program)
    free_batch = jnp.asarray((((-1.0, 0.2),), ((-1.0, 1.0),)), dtype=jnp.float64)

    def solve_free(free_velocity: Any) -> Any:
        changed = eqx.tree_at(lambda value: value.free_velocity, program, free_velocity)
        return phx.applications.contact.solve_contact_cone(changed).impulse

    mapped = jax.vmap(solve_free)(free_batch)
    eager_mapped = jnp.stack(tuple(solve_free(value) for value in free_batch))

    np.testing.assert_allclose(compiled.impulse, eager.impulse, atol=1.0e-10)
    np.testing.assert_array_equal(compiled.evidence.successful, eager.evidence.successful)
    np.testing.assert_allclose(mapped, eager_mapped, atol=1.0e-10)
