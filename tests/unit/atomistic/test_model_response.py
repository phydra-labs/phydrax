"""Native higher-order response on explicitly admitted source-model pieces."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._differentiation import RegularityPolicy
from phydrax._trainable import combine_parameters, partition_parameters
from phydrax.atomistic import (
    AbstractAtomisticPotential,
    atomistic_energy_derivatives,
    AtomisticBatch,
    AtomisticConditioning,
    AtomisticGraphExecutionPlan,
    AtomisticGraphLayout,
    AtomisticGraphPayload,
    AtomisticObservable,
    AtomisticObservableRequest,
    AtomisticStressConvention,
    energy_and_forces,
)
from phydrax.atomistic._distillation import ATOMISTIC_HVP_TRAINING_REQUEST
from phydrax.atomistic._hessian import (
    ATOMISTIC_HESSIAN_REQUEST,
    bind_atomistic_hessian,
    prepare_atomistic_hessian,
)
from phydrax.discretization import ParticleImageCapacity
from phydrax.nn.atomistic import PaiNNPotential, PreparedUMAMergedModel, UMAPotential
from tests._support.atomistic_model_families import (
    family_scenario,
    finite_execution,
    uma_binding,
    uma_model,
    water_batch,
)


type ResponseFixture = tuple[
    str,
    AbstractAtomisticPotential,
    AtomisticBatch,
    AtomisticGraphExecutionPlan,
    AtomisticGraphPayload,
    AtomisticConditioning,
]

AE = RegularityPolicy(allow_almost_everywhere=True)
MIXED = AtomisticObservableRequest(
    (AtomisticObservable.HESSIAN_ACTION,),
    derivatives=(ATOMISTIC_HESSIAN_REQUEST, ATOMISTIC_HVP_TRAINING_REQUEST),
)
DIRECTION = jnp.asarray(
    [[[0.2, -0.3, 0.1], [-0.1, 0.4, -0.2], [0.05, 0.15, -0.25]]], dtype=jnp.float64
)


def _fixture(family: str) -> ResponseFixture:
    coordinates = np.asarray(
        [[[0.0, 0.0, 0.0], [0.91, 0.17, 0.23], [-0.24, 0.82, 0.57]]],
        dtype=np.float64,
    )
    batch = water_batch(coordinates)
    override = None
    if family == "uma":
        override = uma_model(
            3,
            lmax=1,
            mmax=1,
            experts=2,
            ff_type="spectral",
            sphere_channels=2,
            hidden_channels=2,
            edge_channels=2,
            num_distance_basis=3,
            num_layers=1,
        )
    scenario = family_scenario(family, periodic=False, atom_capacity=3, model=override)
    model = scenario.model
    assert isinstance(model, AbstractAtomisticPotential)
    conditioning = scenario.conditioning(batch, ((1, 2),))
    assert conditioning is not None
    execution = finite_execution(3)
    payload = AtomisticGraphLayout.for_batch(
        batch, execution, cutoff=model.configuration.cutoff
    ).prepare(batch)
    return family, model, batch, execution, payload, conditioning


@pytest.fixture(scope="module", params=("aimnet2-nse", "uma"))
def response(request: pytest.FixtureRequest) -> ResponseFixture:
    return _fixture(request.param)


def test_explicit_piecewise_hessian_matches_force_directional_difference(
    response: ResponseFixture,
) -> None:
    family, model, batch, execution, payload, conditioning = response
    with pytest.raises(ValueError, match="almost-everywhere-not-allowed"):
        prepare_atomistic_hessian(
            model, batch, execution, payload=payload, conditioning=conditioning
        )
    operator = prepare_atomistic_hessian(
        model, batch, execution, payload=payload, conditioning=conditioning, policy=AE
    ).operator
    actual = operator.mv(DIRECTION)

    @eqx.filter_jit
    def forces(position: Array) -> Array:
        result = atomistic_energy_derivatives(
            model, payload, position, conditioning=conditioning
        )
        assert result.forces is not None
        return result.forces

    step = 1.0e-5
    reference = -(
        forces(batch.positions + step * DIRECTION)
        - forces(batch.positions - step * DIRECTION)
    ) / (2.0 * step)
    assert bool(jnp.all(operator.action_valid))
    # This reference rejects a plausible zero-action implementation.
    assert float(jnp.linalg.norm(reference)) > 1.0e-6
    np.testing.assert_allclose(actual, reference, rtol=2.0e-5, atol=2.0e-8)
    if family == "uma":
        assert (
            "atomistic-nonsmooth-locus:uma-neighbor-selection-membership"
            in operator.unresolved_conditions
        )
        assert "singular-part-ignored" in operator.unresolved_conditions
    else:
        assert operator.unresolved_conditions == ()


def test_mixed_parameter_hvp_loss_gradient_matches_parameter_difference(
    response: ResponseFixture,
) -> None:
    _, model, batch, _, payload, conditioning = response
    parameters, state, fixed = partition_parameters(model)
    target = 0.03 * DIRECTION

    def loss(values: Any) -> Array:
        operator = bind_atomistic_hessian(
            combine_parameters(values, state, fixed),
            payload,
            batch.positions,
            conditioning=conditioning,
            request=MIXED,
            policy=AE,
        )
        return jnp.sum((operator.mv(DIRECTION) - target) ** 2)

    gradient = jax.jit(jax.grad(loss))(parameters)
    leaves, structure = jax.tree.flatten(parameters)
    rng = np.random.default_rng(41)
    tangent = jax.tree.unflatten(
        structure,
        [
            jnp.asarray(0.01 * rng.normal(size=leaf.shape), dtype=leaf.dtype)
            for leaf in leaves
        ],
    )
    derivative = sum(
        jnp.vdot(left, right)
        for left, right in zip(
            jax.tree.leaves(gradient), jax.tree.leaves(tangent), strict=True
        )
    )
    step = 1.0e-5
    objective = jax.jit(loss)
    upper = jax.tree.map(lambda value, delta: value + step * delta, parameters, tangent)
    lower = jax.tree.map(lambda value, delta: value - step * delta, parameters, tangent)
    reference = (objective(upper) - objective(lower)) / (2.0 * step)
    assert abs(float(reference)) > 1.0e-6
    np.testing.assert_allclose(derivative, reference, rtol=2.0e-5, atol=1.0e-8)


def test_known_cutoff_join_invalidates_hessian_point(response: ResponseFixture) -> None:
    _, model, batch, execution, payload, conditioning = response
    position = batch.positions.at[0, 1].set(
        jnp.asarray([model.configuration.cutoff, 0.0, 0.0], dtype=jnp.float64)
    )
    operator = prepare_atomistic_hessian(
        model,
        batch,
        execution,
        positions=position,
        payload=payload,
        conditioning=conditioning,
        policy=AE,
    ).operator
    assert not bool(operator.action_valid[0])


def test_frozen_merged_hessian_is_traceable_and_has_no_trainable_surface() -> None:
    _, raw, batch, execution, payload, conditioning = _fixture("uma")
    assert isinstance(raw, UMAPotential)
    merged = raw.merged(uma_binding(raw, batch, periodic=False, charge=1, multiplicity=2))

    @eqx.filter_jit
    def action(model: PreparedUMAMergedModel, position: Array) -> Array:
        return bind_atomistic_hessian(
            model, payload, position, conditioning=conditioning, policy=AE
        ).mv(DIRECTION)

    reference = prepare_atomistic_hessian(
        raw, batch, execution, payload=payload, conditioning=conditioning, policy=AE
    ).operator.mv(DIRECTION)
    np.testing.assert_allclose(
        action(merged, batch.positions), reference, rtol=1.0e-10, atol=1.0e-12
    )
    with pytest.raises(ValueError, match="derivative-unsupported"):
        prepare_atomistic_hessian(
            merged,
            batch,
            execution,
            payload=payload,
            conditioning=conditioning,
            request=MIXED,
            policy=AE,
        )


def test_stress_is_available_only_for_requested_nonsingular_periodic_cases() -> None:
    coordinates = np.asarray([[0.2, 0.24, 0.3], [0.9, 0.3, 0.4], [0.12, 1.03, 0.44]])
    finite = water_batch(coordinates[None])
    cell = np.asarray([[2.3, 0.3, 0.1], [0.4, 5.7, -0.15], [0.71, -0.23, 2.4]])
    collapsed = cell.copy()
    collapsed[1] = 0
    positions = np.stack(
        (coordinates, coordinates, coordinates, coordinates + [6.0, -3.2, 2.1])
    )
    batch = AtomisticBatch(
        np.broadcast_to(np.asarray(finite.atomic_numbers), positions.shape[:2]),
        positions,
        np.broadcast_to(np.asarray(finite.masses), positions.shape[:2]),
        finite.scale,
        cells=np.stack((cell, np.zeros_like(cell), collapsed, cell)),
        periodic_axes=np.asarray(
            [
                [True, False, True],
                [False, False, False],
                [True, False, True],
                [False, False, False],
            ]
        ),
    )
    model = PaiNNPotential(
        batch.scale,
        cutoff=2.6,
        feature_count=4,
        interaction_count=1,
        radial_basis_count=3,
    )
    execution = AtomisticGraphExecutionPlan(
        32,
        maximum_dense_atoms=3,
        image_capacity=ParticleImageCapacity(
            maximum_particles_per_cell=8,
            maximum_edges=128,
            maximum_degree=32,
            maximum_images=125,
        ),
    )
    payload = AtomisticGraphLayout.for_batch(
        batch, execution, cutoff=model.configuration.cutoff
    ).prepare(batch)
    prediction = energy_and_forces(
        model,
        batch,
        execution,
        payload=payload,
        compute_stress=True,
        stress_case_mask=np.asarray([True, False, False, False]),
    )
    np.testing.assert_array_equal(prediction.successful, [True, True, True, True])
    np.testing.assert_array_equal(
        prediction.stress_available, [True, False, False, False]
    )
    assert prediction.stress is not None
    stress = np.asarray(prediction.stress)
    assert np.all(np.isfinite(stress[0])) and np.all(np.isnan(stress[1:]))
    assert prediction.provenance.stress_conventions == (
        AtomisticStressConvention.CAUCHY_TENSION_POSITIVE_EMBEDDING_VOLUME,
        None,
        None,
        None,
    )
    # A collapsed nonperiodic row does not change the slab interactions;
    # likewise a finite molecule neither sees the embedding nor its origin.
    np.testing.assert_allclose(prediction.energy[0], prediction.energy[2], atol=1e-12)
    np.testing.assert_allclose(prediction.forces[0], prediction.forces[2], atol=1e-12)
    np.testing.assert_allclose(prediction.energy[1], prediction.energy[3], atol=1e-12)
    np.testing.assert_allclose(prediction.forces[1], prediction.forces[3], atol=1e-12)

    refused = atomistic_energy_derivatives(
        model,
        payload,
        batch.positions,
        compute_stress=True,
        stress_case_mask=np.asarray([True, True, True, True]),
    )
    np.testing.assert_array_equal(refused.successful, [True, False, False, False])
    np.testing.assert_array_equal(refused.stress_available, [True, False, False, False])
    assert refused.stress is not None
    assert np.all(np.isnan(np.asarray(refused.stress)[1:]))
    np.testing.assert_allclose(refused.stress[0], stress[0], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="requires explicit periodic cell data"):
        energy_and_forces(model, finite, finite_execution(3), compute_stress=True)
