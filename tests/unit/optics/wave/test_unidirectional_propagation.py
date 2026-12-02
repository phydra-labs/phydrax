#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from phydrax import config as pxconfig
from phydrax.artifacts import ArtifactManifest
from phydrax.discretization import FourierAxisSpec, TensorGridPlan
from phydrax.geometry import RigidFrame
from phydrax.optics.materials import (
    AngularFrequencyValidity,
    CauchyRefractiveIndex,
    ConstantRefractiveIndex,
    medium_wavenumber,
    RefractiveIndexProvenance,
)
from phydrax.optics.wave._fields import PlaneFieldSpace
from phydrax.optics.wave._nonlinear_response import (
    AnalyticPulseField,
    InstantaneousScalarSusceptibility,
)
from phydrax.optics.wave._pulse_time import PulseTimeSpace
from phydrax.optics.wave._unidirectional import (
    prepare_unidirectional_propagation,
    propagate_unidirectional,
    UnidirectionalPropagationPlan,
    UnidirectionalPropagationStatus,
)


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))


def _provenance() -> RefractiveIndexProvenance:
    manifest = ArtifactManifest(
        artifact_id="nonlinear-optics-test-law",
        producer="phydrax-tests",
        version="1",
        sha256="0" * 64,
        byte_size=0,
        source_uri="generated://analytic-test-law",
        license_id="LicenseRef-PHYDRA",
        model="analytic refractive-index test law",
        coverage="unit-test frequencies",
    )
    return RefractiveIndexProvenance(manifest, record_id="analytic-test-law")


def _grids(spatial_count: int = 4, temporal_count: int = 64) -> Any:
    plane_grid = TensorGridPlan(
        (FourierAxisSpec(spatial_count), FourierAxisSpec(spatial_count)),
        axis_names=("u", "v"),
    ).prepare(jnp.asarray([[-50.0, -50.0], [50.0, 50.0]]))
    temporal_grid = TensorGridPlan(
        (FourierAxisSpec(temporal_count),), axis_names=("time",)
    ).prepare(jnp.asarray([[0.0], [2.0 * jnp.pi]]))
    space = PlaneFieldSpace(plane_grid, RigidFrame.identity(3), "periodic-cell")
    time_space = PulseTimeSpace(temporal_grid, topology="periodic-cell")
    return space, time_space


def _constant_law(index: Any = 1.5) -> Any:
    return ConstantRefractiveIndex(
        index,
        validity=AngularFrequencyValidity(0.5, 40.0),
        reference_wave_speed=1.0,
        provenance=_provenance(),
        law_id="constant-test-index",
    )


def _cauchy_law() -> Any:
    return CauchyRefractiveIndex(
        jnp.asarray([1.4, 0.012]),
        1.0,
        validity=AngularFrequencyValidity(0.5, 40.0),
        reference_wave_speed=1.0,
        provenance=_provenance(),
        law_id="dispersive-test-index",
    )


def _mode_field(space: Any, time_space: Any, mode: int, amplitude: Any = 1.0) -> Any:
    time = time_space.coordinates
    omega = float(mode)
    values = amplitude * jnp.exp(-1j * omega * time)
    values = jnp.broadcast_to(values, space.shape + time_space.shape)
    return AnalyticPulseField(
        space, time_space, values, omega, 0.0, polarization="scalar"
    )


def _plan(space: Any, time_space: Any, omega: Any, steps: Any, **overrides: Any) -> Any:
    options = {
        "dealias_fraction": 1.0,
        "edge_guard_fraction": 0.05,
        "maximum_spectral_edge_fraction": 1.0,
        "maximum_analytic_signal_defect": 1.0,
        "maximum_nonlinear_rejected_fraction": 1.0,
        "maximum_refinement_error": 1.0,
        "maximum_backward_wave_estimate": 1.0,
    }
    options.update(overrides)
    return UnidirectionalPropagationPlan(
        space,
        time_space,
        omega,
        polarization="scalar",
        step_count=steps,
        # ty: ignore[invalid-argument-type]
        **options,
    )


def test_zero_susceptibility_has_linear_parity_and_dispersive_phase() -> None:
    space, time_space = _grids()
    mode = 9
    field = _mode_field(space, time_space, mode)
    law = _cauchy_law()
    plan = _plan(space, time_space, float(mode), 8)
    prepared = prepare_unidirectional_propagation(plan, law)
    distance = jnp.asarray(0.37)

    result = propagate_unidirectional(
        prepared,
        field,
        InstantaneousScalarSusceptibility(0.0, 0.0),
        distance,
    )
    expected_phase = jnp.exp(1j * medium_wavenumber(law, mode) * distance)

    assert jnp.allclose(
        result.field.values, field.values * expected_phase, rtol=1.0e-10, atol=1.0e-11
    )
    assert result.evidence.fixed_step_refinement_error < 1.0e-11
    assert result.response_evaluation.successful
    assert jnp.all(result.response_evaluation.analytic_nonlinear_polarization == 0.0)
    assert jnp.all(result.response_evaluation.analytic_free_current == 0.0)
    assert jnp.all(result.response_evaluation.ledger.optical_work_density == 0.0)


def test_scalar_kerr_matches_b_integral_and_has_fourth_order_refinement() -> None:
    space, time_space = _grids()
    mode = 12
    amplitude = 0.8
    chi3 = 0.1
    distance = 4.0
    field = _mode_field(space, time_space, mode, amplitude)
    law = _constant_law()
    susceptibility = InstantaneousScalarSusceptibility(0.0, chi3)
    index = 1.5
    wave_number = index * mode
    nonlinear_wave_number = 3.0 * chi3 * mode**2 * amplitude**2 / (8.0 * wave_number)
    expected = field.values * jnp.exp(
        1j * (wave_number + nonlinear_wave_number) * distance
    )

    errors = []
    for steps in (4, 8, 16):
        prepared = prepare_unidirectional_propagation(
            _plan(
                space,
                time_space,
                float(mode),
                steps,
                dealias_fraction=0.5,
            ),
            law,
        )
        result = propagate_unidirectional(prepared, field, susceptibility, distance)
        errors.append(
            jnp.linalg.norm(result.field.values - expected) / jnp.linalg.norm(expected)
        )

    assert errors[-1] < 1.0e-5
    assert errors[0] / errors[1] >= 8.0
    assert errors[1] / errors[2] >= 8.0


def test_phase_matched_chi2_preserves_manley_rowe_energy() -> None:
    space, time_space = _grids()
    time = time_space.coordinates
    fundamental_mode = 5
    values = 0.9 * jnp.exp(-1j * fundamental_mode * time) + 0.15j * jnp.exp(
        -2j * fundamental_mode * time
    )
    values = jnp.broadcast_to(values, space.shape + time_space.shape)
    field = AnalyticPulseField(
        space,
        time_space,
        values,
        float(fundamental_mode),
        0.0,
        polarization="scalar",
    )
    prepared = prepare_unidirectional_propagation(
        _plan(space, time_space, float(fundamental_mode), 32),
        _constant_law(),
    )
    result = propagate_unidirectional(
        prepared,
        field,
        InstantaneousScalarSusceptibility(0.03, 0.0),
        0.5,
    )
    initial_spectrum = jnp.fft.ifft(field.values, axis=2, norm="ortho")
    final_spectrum = jnp.fft.ifft(result.field.values, axis=2, norm="ortho")
    initial_energy = jnp.sum(jnp.abs(initial_spectrum) ** 2)
    final_energy = jnp.sum(jnp.abs(final_spectrum) ** 2)

    # Constant n gives k(2 omega)=2 k(omega), and the conserved spectral
    # electric energy is the two-photon Manley--Rowe invariant in this scaling.
    assert jnp.abs(final_energy / initial_energy - 1.0) < 1.0e-4


def test_spectral_edge_violation_has_explicit_status() -> None:
    space, time_space = _grids()
    field = _mode_field(space, time_space, 31)
    plan = _plan(
        space,
        time_space,
        31.0,
        4,
        edge_guard_fraction=0.1,
        maximum_spectral_edge_fraction=1.0e-4,
    )
    result = propagate_unidirectional(
        prepare_unidirectional_propagation(plan, _constant_law()),
        field,
        InstantaneousScalarSusceptibility(),
        0.1,
    )

    assert result.status == int(UnidirectionalPropagationStatus.SPECTRAL_EDGE_LIMIT)
    assert not result.successful
    assert result.evidence.spectral_edge_fraction > 0.99


def test_workspace_is_rejected_before_cartesian_propagation_preparation() -> None:
    space, time_space = _grids()
    plan = _plan(
        space,
        time_space,
        8.0,
        4,
        maximum_workspace_bytes=1,
    )

    with pytest.raises(ValueError, match="maximum_workspace_bytes"):
        prepare_unidirectional_propagation(plan, _constant_law())


def test_execution_is_deterministic_and_has_smooth_runtime_gradients() -> None:
    space, time_space = _grids(4, 32)
    mode = 6
    law = _cauchy_law()
    plan = _plan(space, time_space, float(mode), 4)
    prepared = prepare_unidirectional_propagation(plan, law)
    susceptibility = InstantaneousScalarSusceptibility(0.0, 0.02)
    field = _mode_field(space, time_space, mode, 0.4)

    first = propagate_unidirectional(prepared, field, susceptibility, 0.2)
    second = propagate_unidirectional(prepared, field, susceptibility, 0.2)
    assert jnp.array_equal(first.field.values, second.field.values)
    assert jnp.array_equal(first.status, second.status)

    carrier = field.values / 0.4

    def objective(amplitude: Any, chi3: Any, distance: Any) -> Any:
        varied_field = AnalyticPulseField(
            space,
            time_space,
            amplitude * carrier,
            float(mode),
            0.0,
            polarization="scalar",
        )
        varied_response = InstantaneousScalarSusceptibility(0.0, chi3)
        propagated = propagate_unidirectional(
            prepared, varied_field, varied_response, distance
        )
        return jnp.real(propagated.field.values[0, 0, 0])

    gradients = jax.grad(objective, argnums=(0, 1, 2))(0.4, 0.02, 0.2)
    assert all(jnp.isfinite(value) for value in gradients)
    assert all(value != 0.0 for value in gradients)

    def dispersion_objective(coefficients: Any) -> Any:
        varied_law = eqx.tree_at(
            lambda selected: selected.coefficients, law, coefficients
        )
        varied_prepared = prepare_unidirectional_propagation(plan, varied_law)
        propagated = propagate_unidirectional(varied_prepared, field, susceptibility, 0.2)
        return jnp.real(propagated.field.values[0, 0, 0])

    dispersion_gradient = jax.grad(dispersion_objective)(law.coefficients)
    assert jnp.all(jnp.isfinite(dispersion_gradient))
    assert jnp.any(dispersion_gradient != 0.0)
