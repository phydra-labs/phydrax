from fractions import Fraction
from typing import Any

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from phydrax.applications import quantum_hall as qh
from phydrax.operators.quantum import (
    PeriodicPrincipalLayerLeadPlan,
    prepare_periodic_lead_embedding,
)
from phydrax.sampling import SingleElectronSphereProposal
from phydrax.units import ANGSTROM, ELECTRONVOLT


_ELECTRONVOLT_JOULE = 1.602_176_634e-19


def _energy_scale() -> Any:
    return qh.QuantumHallEnergyScale(
        ELECTRONVOLT,
        _ELECTRONVOLT_JOULE,
        "electronvolt",
    )


def test_haldane_model_is_hermitian_and_has_two_bands() -> None:
    prepared = qh.HaldaneModelPlan(
        1.0,
        0.1,
        0.2,
        np.pi / 2.0,
        1.0,
        ELECTRONVOLT,
        ANGSTROM,
    ).prepare()
    evaluation = prepared.evaluate(np.asarray(((0.0, 0.0), (1.0 / 3.0, 1.0 / 3.0))))

    np.testing.assert_allclose(
        evaluation.hamiltonians,
        np.conj(np.swapaxes(evaluation.hamiltonians, -1, -2)),
        atol=1.0e-12,
    )
    assert evaluation.hamiltonians.shape == (2, 2, 2)
    assert bool(evaluation.successful)


def test_kane_mele_rashba_phase_has_nontrivial_time_reversal_invariant() -> None:
    result = qh.evaluate_kane_mele_topology(
        qh.KaneMeleModelPlan(
            1.0,
            0.0,
            0.2,
            0.05,
            1.0,
            ELECTRONVOLT,
            ANGSTROM,
        ),
        mesh_shape=(8, 8),
    )

    # ty: ignore[missing-union-attribute]
    assert int(result.z2.invariant) == 1
    # ty: ignore[missing-union-attribute]
    assert float(result.z2.endpoint_kramers_residual) < 1.0e-10
    assert bool(result.successful)


def test_projected_sphere_uses_direct_lz_sector_and_matrix_free_operator() -> None:
    sphere = qh.HaldaneSpherePlan(
        2,
        qh.MonopoleLandauLevel(3, 0, qh.SPIN_POLARIZED_ELECTRON),
        "fermion",
        _energy_scale(),
        filling=Fraction(1, 3),
        shift=3,
    )
    pseudopotentials = qh.HaldanePseudopotentialPlan(
        sphere,
        {1: 1.0, 3: 0.0},
        "v1-parent",
    )
    prepared = qh.prepare_haldane_sphere_hamiltonian(
        pseudopotentials,
        twice_projection=0,
    )

    assert prepared.many_body.dimension == 2
    assert not prepared.many_body.operator.capabilities.materialize
    np.testing.assert_array_equal(prepared.many_body.twice_projections, 0)
    vector = jnp.asarray((1.0, -1.0j))
    assert prepared.many_body.operator.mv(vector).shape == vector.shape


def _sphere_spectrum(twice_monopole_strength: Any, ground_energy: Any) -> Any:
    sphere = qh.HaldaneSpherePlan(
        2,
        qh.MonopoleLandauLevel(twice_monopole_strength, 0, qh.SPIN_POLARIZED_ELECTRON),
        "fermion",
        _energy_scale(),
    )
    prepared = qh.prepare_haldane_sphere_hamiltonian(
        qh.coulomb_haldane_pseudopotentials(sphere)
    )
    return qh.HaldaneSphereSpectrumResult(
        jnp.asarray((ground_energy,)),
        jnp.zeros((prepared.many_body.dimension, 1)),
        jnp.zeros((1,)),
        jnp.zeros((1,)),
        jnp.asarray(True),
        prepared,
        f"sphere-spectrum-{twice_monopole_strength}",
    )


def test_charge_gap_combines_adjacent_flux_sector_ground_energies() -> None:
    result = qh.charge_gap(
        _sphere_spectrum(2, 1.0),
        _sphere_spectrum(3, 0.5),
        _sphere_spectrum(4, 1.5),
    )

    assert result.kind == "charge"
    np.testing.assert_allclose(result.gap, 1.5)
    np.testing.assert_allclose(result.component_energies, (1.0, 0.5, 1.5))
    assert bool(result.successful)

    with pytest.raises(ValueError, match="adjacent flux sectors"):
        qh.charge_gap(
            _sphere_spectrum(2, 1.0),
            _sphere_spectrum(4, 0.5),
            _sphere_spectrum(3, 1.5),
        )


def test_laughlin_amplitude_is_antisymmetric_for_odd_exponent() -> None:
    amplitude = qh.LaughlinSphereAmplitude(3, 3)
    configuration = jnp.asarray(((0.8, -0.2), (1.4, 0.7), (2.0, -1.1)))
    exchanged = configuration[jnp.asarray((1, 0, 2))]
    first = amplitude(configuration)
    second = amplitude(exchanged)
    ratio = jnp.exp(second.log_abs - first.log_abs) * second.phase * jnp.conj(first.phase)

    np.testing.assert_allclose(ratio, -1.0, atol=1.0e-10)
    assert bool(first.valid & first.nonzero)


def test_monopole_attention_is_antisymmetric_and_vmc_prepares() -> None:
    sphere = qh.HaldaneSpherePlan(
        2,
        qh.MonopoleLandauLevel(3, 0, qh.SPIN_POLARIZED_ELECTRON),
        "fermion",
        _energy_scale(),
    )
    prepared = qh.prepare_landau_level_mixing_vmc(
        qh.LandauLevelMixingVMCPlan(
            sphere,
            0.5,
            chain_count=4,
            hidden_dimension=4,
            layer_count=1,
            determinant_count=1,
        ),
        jr.key(3),
    )
    configuration = prepared.problem.initial_configurations[0]
    exchanged = configuration[jnp.asarray((1, 0))]
    first = prepared.model(configuration)
    second = prepared.model(exchanged)
    ratio = jnp.exp(second.log_abs - first.log_abs) * second.phase * jnp.conj(first.phase)

    np.testing.assert_allclose(ratio, -1.0, atol=1.0e-8)
    assert prepared.problem.initial_configurations.shape == (4, 2, 2)


def test_sphere_proposal_is_supported_and_hastings_symmetric() -> None:
    configuration = jnp.asarray(((0.8, -0.2), (1.4, 0.7)))
    move = SingleElectronSphereProposal(2, 0.3).propose(jr.key(11), configuration)

    assert bool(move.valid)
    np.testing.assert_allclose(move.log_forward, move.log_reverse, atol=1.0e-12)
    assert float(move.payload.angular_displacement) <= 0.3


def test_subband_form_factor_has_exact_zero_momentum_limit() -> None:
    positions = np.linspace(-5.0e-9, 5.0e-9, 101)
    density = np.full_like(positions, 1.0 / (positions[-1] - positions[0]))
    plan = qh.SubbandCoulombFormFactorPlan(
        positions,
        density,
        normalization_tolerance=1.0e-12,
    )
    result = qh.evaluate_subband_coulomb_form_factor(
        plan,
        np.asarray((0.0, 1.0e8, 2.0e8)),
    )

    np.testing.assert_allclose(result.form_factors[0], 1.0, atol=1.0e-12)
    assert np.all(np.diff(np.asarray(result.form_factors)) <= 0.0)
    assert bool(result.successful)


def test_periodic_chain_lead_is_causal_and_has_psd_broadening() -> None:
    plan = PeriodicPrincipalLayerLeadPlan(
        np.asarray(((0.0,),)),
        np.asarray(((-1.0,),)),
        tolerance=1.0e-10,
        maximum_iterations=80,
    )
    result = prepare_periodic_lead_embedding(plan, 0.0, broadening=1.0e-5)

    assert bool(result.causal)
    assert bool(result.broadening_positive_semidefinite)
    assert bool(result.successful)


@pytest.mark.parametrize("node_count", [5, 101], ids=["five-nodes", "101-nodes"])
@pytest.mark.parametrize(
    "wave_numbers",
    [(0.0,), (2.0e8,), (0.0, 1.0e8, 4.0e8)],
    ids=["zero-only", "positive-only", "three-momenta"],
)
def test_subband_form_factor_matches_dense_quadrature(
    node_count: int, wave_numbers: tuple[float, ...]
) -> None:
    positions = 1.0e-8 * (
        np.linspace(0.0, 1.0, node_count, dtype=np.float64) ** 1.4 - 0.4
    )
    density = 1.0 + 0.5 * np.cos(positions / 1.0e-8 * np.pi)
    density /= np.trapezoid(density, positions)
    plan = qh.SubbandCoulombFormFactorPlan(
        positions, density, normalization_tolerance=1.0e-12
    )
    q = np.asarray(wave_numbers, dtype=np.float64)
    weights = np.empty_like(positions)
    weights[0] = (positions[1] - positions[0]) / 2.0
    weights[-1] = (positions[-1] - positions[-2]) / 2.0
    weights[1:-1] = (positions[2:] - positions[:-2]) / 2.0
    probability = weights * density
    separation = np.abs(positions[:, None] - positions[None, :])
    expected = np.asarray(
        [probability @ np.exp(-momentum * separation) @ probability for momentum in q],
        dtype=np.float64,
    )

    result = qh.evaluate_subband_coulomb_form_factor(plan, q)

    np.testing.assert_allclose(result.form_factors, expected, rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_array_equal(result.wave_numbers_per_meter, q)
    np.testing.assert_allclose(
        qh.apply_subband_form_factor(np.full_like(q, 2.0), result),
        2.0 * expected,
        rtol=1.0e-12,
        atol=1.0e-14,
    )
    assert bool(result.bounded)
    assert bool(result.successful)
    assert result.plan_id == plan.plan_id
    assert float(result.normalization_residual) <= 1.0e-12
    if 0.0 in wave_numbers:
        assert float(result.zero_momentum_residual) <= 1.0e-12
    else:
        assert np.isnan(float(result.zero_momentum_residual))
