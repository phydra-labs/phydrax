from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.applications.solid_mechanics as solid_mechanics
from phydrax.applications.solid_mechanics._rod_advanced_actuation import (
    combine_rod_constitutive_controls,
    IntrinsicStrainActuationPlan,
    IntrinsicStrainCommand,
    MagneticCurrentCommand,
    MagneticCurrentState,
    MagneticRodActuationPlan,
    ReducedTubeChamberPlan,
    RegulatedReducedTubePressurePlan,
    RegulatedTubePressureCommand,
    RodTubeStation,
    SealedReducedTubePressurePlan,
    VariableStiffnessActuationPlan,
    VariableStiffnessCommand,
)
from phydrax.applications.solid_mechanics._rod_dynamics import prepare_rod, RodPlan
from phydrax.applications.solid_mechanics._rod_floating import (
    floating_reduced_rod_forward_dynamics,
    FloatingReducedRodDirectLoad,
    FloatingReducedRodPlan,
    FloatingReducedRodState,
    prepare_floating_reduced_rod,
)
from phydrax.applications.solid_mechanics._rod_reduced_basis import RodStrainBasisPlan
from phydrax.applications.solid_mechanics._rod_reduced_dynamics import (
    prepare_reduced_rod_dynamics,
    reduced_rod_forward_dynamics,
    ReducedRodDirectLoad,
)
from phydrax.applications.solid_mechanics._rod_reduction import (
    prepare_reduced_rod,
    ReducedRodPlan,
    ReducedRodState,
)
from phydrax.electromagnetics import (
    AffineCoilFieldProvider,
    DipoleDipoleInteractionPlan,
    EMNSFieldProvider,
    MovingMagnetState,
    PointDipoleMagneticFieldProvider,
    SuperparamagneticResponsePlan,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
)


def _spatial_reduced_rod() -> Any:
    dtype = jnp.float32
    rod = prepare_rod(
        RodPlan(
            jnp.asarray(((0, 1), (1, 2)), dtype=jnp.int32),
            jnp.asarray(
                ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
                dtype=dtype,
            ),
            jnp.broadcast_to(jnp.eye(3, dtype=dtype), (2, 3, 3)),
            jnp.asarray((1.0, 1.0, 1.0), dtype=dtype),
            jnp.broadcast_to(jnp.eye(3, dtype=dtype), (2, 3, 3)),
            jnp.broadcast_to(
                jnp.diag(jnp.asarray((80.0, 50.0, 40.0), dtype=dtype)),
                (2, 3, 3),
            ),
            jnp.broadcast_to(
                jnp.diag(jnp.asarray((7.0, 8.0, 9.0), dtype=dtype)),
                (1, 3, 3),
            ),
        )
    )
    basis = RodStrainBasisPlan.shifted_legendre(
        0,
        dimension=3,
        component_scales=jnp.ones((6,), dtype=dtype),
    )
    return prepare_reduced_rod(rod, ReducedRodPlan(basis))


def _tube_plan() -> Any:
    dtype = jnp.float32
    return ReducedTubeChamberPlan(
        (
            RodTubeStation(0, 0.0, jnp.asarray((0.0, 0.1, 0.0), dtype=dtype)),
            RodTubeStation(1, 1.0, jnp.asarray((0.0, 0.1, 0.0), dtype=dtype)),
        ),
        jnp.asarray((0.01,), dtype=dtype),
        0.2,
        volume_bounds=(0.21, 0.25),
        ambient_pressure=100.0,
        source_manifest_id="tube-geometry-measurements",
        calibration_id="tube-area-volume-fit",
    )


def _moving_state(reduction: Any) -> Any:
    velocity = jnp.zeros_like(reduction.reference_coefficients).at[0].set(0.2)
    return ReducedRodState(reduction.reference_coefficients, velocity)


def test_regulated_tube_pressure_has_exact_pa_and_eccentric_dual_moment() -> None:
    reduction = _spatial_reduced_rod()
    plan = RegulatedReducedTubePressurePlan(
        _tube_plan(),
        pressure_bounds=(0.0, 1.0e4),
        maximum_rise_rate=1.0e6,
        maximum_fall_rate=1.0e6,
    )
    prepared = plan.prepare(reduction)
    dtype = reduction.reference_coefficients.dtype
    state = prepared.initialize_state(jnp.asarray(0.0, dtype=dtype))
    command = RegulatedTubePressureCommand(jnp.asarray(2000.0, dtype=dtype))
    evaluation = prepared.evaluate(
        _moving_state(reduction), state, command, jnp.asarray(1.0, dtype=dtype)
    )

    expected_force = 2000.0 * 0.01
    expected_moment = expected_force * 0.1
    assert evaluation.native_forces[0, 0] == pytest.approx(-expected_force)
    assert evaluation.native_forces[2, 0] == pytest.approx(expected_force)
    assert evaluation.native_moments[0, 2] == pytest.approx(expected_moment)
    assert evaluation.native_moments[1, 2] == pytest.approx(-expected_moment)
    assert evaluation.mechanical_power == pytest.approx(
        evaluation.applied_gauge_pressure * evaluation.volume_rate
    )
    assert evaluation.native_virtual_work_residual == pytest.approx(0.0, abs=2.0e-5)
    assert evaluation.reduced_virtual_work_residual == pytest.approx(0.0, abs=2.0e-5)
    assert evaluation.power_residual == pytest.approx(0.0, abs=2.0e-5)
    assert evaluation.valid
    assert not evaluation.electrical_power_available


def test_tube_volume_vjp_is_the_exact_reduced_pressure_effort() -> None:
    reduction = _spatial_reduced_rod()
    chamber = _tube_plan().prepare(reduction)
    state = _moving_state(reduction)
    unit_effort = chamber.reduced_volume_rate_operator(state).transpose_mv(
        jnp.asarray(1.0, dtype=state.coefficients.dtype)
    )
    energy_gradient = jax.grad(
        lambda coefficients: chamber.volume(
            ReducedRodState(coefficients, state.coefficient_velocities)
        )
    )(state.coefficients)

    assert jnp.allclose(unit_effort, energy_gradient, rtol=2.0e-5, atol=2.0e-5)
    assert chamber.volume(state) == pytest.approx(0.22)


def test_regulator_saturation_is_explicit_and_source_state_is_not_committed() -> None:
    reduction = _spatial_reduced_rod()
    prepared = RegulatedReducedTubePressurePlan(
        _tube_plan(),
        pressure_bounds=(0.0, 100.0),
        maximum_rise_rate=10.0,
        maximum_fall_rate=20.0,
    ).prepare(reduction)
    dtype = reduction.reference_coefficients.dtype
    source = prepared.initialize_state(jnp.asarray(5.0, dtype=dtype))
    evaluation = prepared.evaluate(
        reduction.initialize_state(),
        source,
        RegulatedTubePressureCommand(jnp.asarray(1000.0, dtype=dtype)),
        jnp.asarray(0.5, dtype=dtype),
    )

    assert source.gauge_pressure == pytest.approx(5.0)
    assert evaluation.candidate_state.gauge_pressure == pytest.approx(10.0)
    assert evaluation.applied_pressure_rate == pytest.approx(10.0)
    assert evaluation.saturated
    assert evaluation.valid


def test_sealed_tube_gas_has_conservative_polytropic_power_and_no_source_power() -> None:
    reduction = _spatial_reduced_rod()
    prepared = SealedReducedTubePressurePlan(
        _tube_plan(),
        220.0,
        0.22,
        exponent=1.4,
    ).prepare(reduction)
    dtype = reduction.reference_coefficients.dtype
    state = prepared.initialize_state(jnp.asarray(1.0, dtype=dtype))
    rod_state = _moving_state(reduction)
    evaluation = prepared.evaluate(rod_state, state)
    energy_gradient = jax.grad(
        lambda coefficients: (
            prepared.evaluate(
                ReducedRodState(coefficients, jnp.zeros_like(coefficients)), state
            ).stored_energy
        )
    )(rod_state.coefficients)

    assert evaluation.candidate_state is state
    assert evaluation.gauge_pressure == pytest.approx(120.0)
    assert evaluation.source_power == pytest.approx(0.0)
    assert evaluation.stored_power == pytest.approx(-evaluation.mechanical_power)
    assert jnp.allclose(
        energy_gradient,
        -evaluation.reduced_effort,
        rtol=2.0e-5,
        atol=2.0e-5,
    )
    assert evaluation.valid


def test_intrinsic_strain_is_subtracted_inside_the_material_trial() -> None:
    reduction = _spatial_reduced_rod()
    material = reduction.rod.stretch_shear_material
    dtype = reduction.reference_coefficients.dtype
    modes = jnp.zeros((2, 3, 1), dtype=dtype).at[:, 0, 0].set(0.1)
    prepared = IntrinsicStrainActuationPlan(
        modes,
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
        source_manifest_id="intrinsic-mode-shapes",
        calibration_id="curvature-command-fit",
    ).prepare(material)
    source_state = prepared.initialize_state(jnp.asarray((0.0,), dtype=dtype))
    command = IntrinsicStrainCommand(jnp.asarray((1.0,), dtype=dtype))
    source_strain = material.workset.reference_strains
    candidate_strain = source_strain + modes[..., 0]
    evaluation = prepared.evaluate(
        source_strain,
        candidate_strain,
        modes[..., 0],
        material.initialize_history(),
        source_state,
        command,
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )

    assert jnp.allclose(
        evaluation.material_result.elastic_strain,
        0.0,
        atol=8.0 * jnp.finfo(dtype).eps,
    )
    assert jnp.allclose(
        evaluation.material_result.resultants,
        0.0,
        atol=8.0 * jnp.finfo(dtype).eps * jnp.max(jnp.abs(material.plan.stiffness)),
    )
    assert evaluation.stored_energy == pytest.approx(0.0)
    assert evaluation.power_residual == pytest.approx(0.0)
    assert jnp.array_equal(source_state.activation, jnp.asarray((0.0,), dtype=dtype))
    assert jnp.array_equal(
        evaluation.candidate.candidate_state.activation,
        jnp.asarray((1.0,), dtype=dtype),
    )
    assert evaluation.valid


def test_zero_intrinsic_command_exactly_reproduces_passive_material() -> None:
    reduction = _spatial_reduced_rod()
    material = reduction.rod.stretch_shear_material
    dtype = reduction.reference_coefficients.dtype
    modes = jnp.ones((2, 3, 1), dtype=dtype)
    prepared = IntrinsicStrainActuationPlan(
        modes,
        maximum_rise_rate=1.0,
        maximum_fall_rate=1.0,
        source_manifest_id="intrinsic-modes",
        calibration_id="intrinsic-zero",
    ).prepare(material)
    state = prepared.initialize_state(jnp.asarray((0.0,), dtype=dtype))
    command = IntrinsicStrainCommand(jnp.asarray((0.0,), dtype=dtype))
    source = material.workset.reference_strains
    rate = jnp.asarray(((0.2, -0.1, 0.0), (0.1, 0.0, -0.2)), dtype=dtype)
    step = jnp.asarray(0.5, dtype=dtype)
    candidate = source + step * rate
    controlled = prepared.evaluate(
        source,
        candidate,
        rate,
        material.initialize_history(),
        state,
        command,
        jnp.asarray(0.0, dtype=dtype),
        step,
    ).material_result
    passive = material(
        source,
        candidate,
        rate,
        material.initialize_history(),
        None,
        jnp.asarray(0.0, dtype=dtype),
        step,
    )

    assert jnp.array_equal(controlled.resultants, passive.resultants)
    assert jnp.array_equal(
        controlled.stored_energy_density, passive.stored_energy_density
    )
    assert controlled.control_source_power == pytest.approx(0.0)


def test_variable_stiffness_interpolates_psd_endpoints_and_nonnegative_energy() -> None:
    reduction = _spatial_reduced_rod()
    material = reduction.rod.stretch_shear_material
    dtype = reduction.reference_coefficients.dtype
    low = jnp.broadcast_to(jnp.diag(jnp.asarray((2.0, 3.0, 4.0), dtype=dtype)), (2, 3, 3))
    high = jnp.broadcast_to(
        jnp.diag(jnp.asarray((8.0, 9.0, 10.0), dtype=dtype)), (2, 3, 3)
    )
    prepared = VariableStiffnessActuationPlan(
        low,
        high,
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
        source_manifest_id="stiffness-measurements",
        calibration_id="stiffness-endpoints",
    ).prepare(material)
    source = material.workset.reference_strains
    rate = jnp.full_like(source, 0.1)
    step = jnp.asarray(1.0, dtype=dtype)
    candidate = source + step * rate
    result = prepared.evaluate(
        source,
        candidate,
        rate,
        material.initialize_history(),
        prepared.initialize_state(jnp.asarray(0.0, dtype=dtype)),
        VariableStiffnessCommand(jnp.asarray(1.0, dtype=dtype)),
        jnp.asarray(0.0, dtype=dtype),
        step,
    )

    assert jnp.array_equal(result.candidate.effective_stiffness, high)
    assert result.candidate.minimum_eigenvalue >= 0.0
    assert result.material_result.stored_energy >= 0.0
    assert result.material_result.evidence.stiffness_psd
    assert result.power_residual == pytest.approx(0.0, abs=2.0e-6)
    assert result.valid


def test_intrinsic_and_stiffness_controls_compose_into_one_material_evaluation() -> None:
    reduction = _spatial_reduced_rod()
    material = reduction.rod.stretch_shear_material
    dtype = reduction.reference_coefficients.dtype
    modes = jnp.zeros((2, 3, 1), dtype=dtype).at[:, 1, 0].set(0.05)
    intrinsic = IntrinsicStrainActuationPlan(
        modes,
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
        source_manifest_id="intrinsic",
        calibration_id="intrinsic-fit",
    ).prepare(material)
    low = jnp.broadcast_to(jnp.eye(3, dtype=dtype), (2, 3, 3))
    high = 3.0 * low
    stiffness = VariableStiffnessActuationPlan(
        low,
        high,
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
        source_manifest_id="stiffness",
        calibration_id="stiffness-fit",
    ).prepare(material)
    intrinsic_candidate = intrinsic.candidate_control(
        intrinsic.initialize_state(jnp.asarray((0.0,), dtype=dtype)),
        IntrinsicStrainCommand(jnp.asarray((1.0,), dtype=dtype)),
        jnp.asarray(1.0, dtype=dtype),
    )
    stiffness_candidate = stiffness.candidate_control(
        stiffness.initialize_state(jnp.asarray(0.0, dtype=dtype)),
        VariableStiffnessCommand(jnp.asarray(1.0, dtype=dtype)),
        jnp.asarray(1.0, dtype=dtype),
    )
    control = combine_rod_constitutive_controls(
        intrinsic_candidate.control, stiffness_candidate.control
    )
    source = material.workset.reference_strains
    physical_rate = jnp.full_like(source, 0.2)
    result = material(
        source,
        source + physical_rate,
        physical_rate,
        material.initialize_history(),
        control,
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )
    expected = jnp.einsum("sij,sj->si", high, physical_rate - modes[..., 0])

    assert jnp.allclose(result.elastic_resultants, expected)
    assert result.evidence.valid
    with pytest.raises(ValueError, match="Overlapping intrinsic-strain owners"):
        combine_rod_constitutive_controls(
            intrinsic_candidate.control, intrinsic_candidate.control
        )


def test_variable_stiffness_rejects_unordered_psd_endpoints() -> None:
    dtype = jnp.float32
    minimum = jnp.asarray((((2.0, 0.0), (0.0, 2.0)),), dtype=dtype)
    maximum = jnp.asarray((((1.0, 0.0), (0.0, 3.0)),), dtype=dtype)
    with pytest.raises(ValueError, match="positive semidefinite"):
        VariableStiffnessActuationPlan(
            minimum,
            maximum,
            maximum_rise_rate=1.0,
            maximum_fall_rate=1.0,
            source_manifest_id="stiffness",
            calibration_id="unordered",
        )


def _magnetic_plan(*, affine: bool) -> Any:
    dtype = jnp.float32
    gradient = jnp.zeros((1, 3, 3), dtype=dtype)
    uniform = jnp.asarray(((0.0, 2.0, 0.0),), dtype=dtype)
    if affine:
        gradient = jnp.asarray(
            (((3.0, 0.0, 0.0), (0.0, -3.0, 0.0), (0.0, 0.0, 0.0)),), dtype=dtype
        )
        uniform = jnp.zeros((1, 3), dtype=dtype)
    provider = AffineCoilFieldProvider(
        uniform,
        gradient,
        jnp.zeros((3,), dtype=dtype),
        position_bounds=(
            jnp.full((3,), -10.0, dtype=dtype),
            jnp.full((3,), 10.0, dtype=dtype),
        ),
        calibration_id="affine-field-fit",
        source_manifest_id="field-map-and-dipoles",
    )
    return MagneticRodActuationPlan(
        provider,
        jnp.asarray(((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)), dtype=dtype),
        current_bounds=(-2.0, 2.0),
        maximum_rise_rate=10.0,
        maximum_fall_rate=10.0,
    )


def test_uniform_affine_magnetic_field_has_torque_and_zero_force() -> None:
    reduction = _spatial_reduced_rod()
    prepared = _magnetic_plan(affine=False).prepare(reduction)
    dtype = reduction.reference_coefficients.dtype
    evaluation = prepared.evaluate(
        reduction.initialize_state(),
        prepared.initialize_state(jnp.asarray((0.0,), dtype=dtype)),
        MagneticCurrentCommand(jnp.asarray((1.0,), dtype=dtype)),
        jnp.asarray(1.0, dtype=dtype),
    )

    assert jnp.allclose(evaluation.segment_forces_world, 0.0)
    assert jnp.allclose(
        evaluation.segment_torques_world,
        jnp.asarray(((0.0, 0.0, 2.0), (0.0, 0.0, 2.0)), dtype=dtype),
    )
    assert jnp.allclose(
        evaluation.native_moments,
        jnp.asarray(((0.0, 0.0, 2.0), (0.0, 0.0, 2.0)), dtype=dtype),
    )
    assert evaluation.valid
    assert not evaluation.electrical_power_available


def test_affine_magnetic_gradient_gives_analytic_force_and_exact_reduced_power() -> None:
    reduction = _spatial_reduced_rod()
    prepared = _magnetic_plan(affine=True).prepare(reduction)
    dtype = reduction.reference_coefficients.dtype
    evaluation = prepared.evaluate(
        _moving_state(reduction),
        prepared.initialize_state(jnp.asarray((0.0,), dtype=dtype)),
        MagneticCurrentCommand(jnp.asarray((1.0,), dtype=dtype)),
        jnp.asarray(1.0, dtype=dtype),
    )

    assert jnp.allclose(
        evaluation.segment_forces_world,
        jnp.asarray(((3.0, 0.0, 0.0), (3.0, 0.0, 0.0)), dtype=dtype),
    )
    assert evaluation.native_virtual_work_residual == pytest.approx(0.0, abs=2.0e-5)
    assert evaluation.reduced_virtual_work_residual == pytest.approx(0.0, abs=2.0e-5)
    assert evaluation.power_residual == pytest.approx(0.0, abs=2.0e-5)
    assert evaluation.valid


def _spatial_rod_float64() -> Any:
    dtype = jnp.float64
    return prepare_rod(
        RodPlan(
            jnp.asarray(((0, 1), (1, 2)), dtype=jnp.int32),
            jnp.asarray(
                ((0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.10, 0.0, 0.0)),
                dtype=dtype,
            ),
            jnp.broadcast_to(jnp.eye(3, dtype=dtype), (2, 3, 3)),
            jnp.asarray((0.01, 0.01, 0.01), dtype=dtype),
            jnp.broadcast_to(1.0e-4 * jnp.eye(3, dtype=dtype), (2, 3, 3)),
            jnp.broadcast_to(
                jnp.diag(jnp.asarray((80.0, 50.0, 40.0), dtype=dtype)),
                (2, 3, 3),
            ),
            jnp.broadcast_to(
                jnp.diag(jnp.asarray((7.0, 8.0, 9.0), dtype=dtype)),
                (1, 3, 3),
            ),
        )
    )


@pytest.mark.strict_jax
def test_magnetic_rod_actuation_native_rod_strict_jax() -> None:
    rod = _spatial_rod_float64()
    dtype = jnp.float64
    provider = PointDipoleMagneticFieldProvider(
        jnp.asarray((0.0, 2.5, 0.4), dtype=dtype),
        minimum_radius_m=0.02,
    )
    magnet_state = MovingMagnetState(
        jnp.asarray((0.04, 0.12, 0.03), dtype=dtype),
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
    )
    dipoles = jnp.asarray(((0.02, -0.005, 0.0), (0.015, 0.01, 0.004)), dtype=dtype)
    dd_plan = DipoleDipoleInteractionPlan(minimum_separation_m=0.01)
    prep_native = MagneticRodActuationPlan(
        provider, dipoles, dipole_dipole=dd_plan
    ).prepare(rod)
    native_state = rod.initialize_state()
    native_vel = (
        jnp.asarray(
            ((0.0, 0.0, 0.0), (0.02, -0.01, 0.03), (0.05, 0.02, -0.01)), dtype=dtype
        ),
        jnp.asarray(((0.1, -0.2, 0.3), (-0.15, 0.25, 0.05)), dtype=dtype),
    )
    eval_native = prep_native.evaluate(
        rod.state_with_velocity(native_state, native_vel), magnet_state
    )
    assert eval_native.reduced_effort is None
    assert eval_native.valid
    assert eval_native.native_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    assert eval_native.power_residual == pytest.approx(0.0, abs=1.0e-12)


def test_magnetic_rod_actuation_nonlinear_dipole_on_native_reduced_and_floating_rods() -> (
    None
):
    rod = _spatial_rod_float64()
    dtype = jnp.float64
    basis = RodStrainBasisPlan.shifted_legendre(
        0,
        dimension=3,
        component_scales=jnp.ones((6,), dtype=dtype),
    )
    reduction_plan = ReducedRodPlan(basis)
    reduced = prepare_reduced_rod(rod, reduction_plan)
    floating = prepare_floating_reduced_rod(rod, FloatingReducedRodPlan(reduction_plan))

    provider = PointDipoleMagneticFieldProvider(
        jnp.asarray((0.0, 2.5, 0.4), dtype=dtype),
        minimum_radius_m=0.02,
    )
    magnet_state = MovingMagnetState(
        jnp.asarray((0.04, 0.12, 0.03), dtype=dtype),
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
    )
    dipoles = jnp.asarray(((0.02, -0.005, 0.0), (0.015, 0.01, 0.004)), dtype=dtype)
    plan = MagneticRodActuationPlan(provider, dipoles)

    # 1. Native PreparedRod target
    prep_native = plan.prepare(rod)
    native_state = rod.initialize_state()
    native_vel = (
        jnp.asarray(
            ((0.0, 0.0, 0.0), (0.02, -0.01, 0.03), (0.05, 0.02, -0.01)), dtype=dtype
        ),
        jnp.asarray(((0.1, -0.2, 0.3), (-0.15, 0.25, 0.05)), dtype=dtype),
    )
    native_moving = rod.state_with_velocity(native_state, native_vel)
    eval_native = prep_native.evaluate(native_moving, magnet_state)
    assert eval_native.reduced_effort is None
    assert eval_native.reduced_mechanical_power is None
    assert eval_native.valid
    assert eval_native.native_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    assert eval_native.power_residual == pytest.approx(0.0, abs=1.0e-12)
    with pytest.raises(ValueError, match="direct_load"):
        prep_native.direct_load(eval_native)

    # 2. Fixed-base PreparedReducedRod target + exact energy-gradient virtual work
    prep_reduced = plan.prepare(reduced)
    q = reduced.reference_coefficients + jnp.asarray(
        (0.05, -0.02, 0.01, 0.15, -0.1, 0.2), dtype=dtype
    )
    q_dot = jnp.asarray((0.1, 0.2, -0.1, 0.3, -0.2, 0.15), dtype=dtype)
    red_state = ReducedRodState(q, q_dot)
    eval_reduced = prep_reduced.evaluate(red_state, magnet_state)
    assert eval_reduced.valid
    assert eval_reduced.reduced_effort is not None
    energy_grad_q = jax.grad(
        lambda coeff: (
            prep_reduced.evaluate(
                ReducedRodState(coeff, jnp.zeros_like(coeff)), magnet_state
            ).stored_energy
        )
    )(q)
    np.testing.assert_allclose(
        eval_reduced.reduced_effort, -energy_grad_q, rtol=1.0e-11, atol=1.0e-12
    )
    assert eval_reduced.reduced_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    direct_red = prep_reduced.direct_load(eval_reduced)
    assert isinstance(direct_red, ReducedRodDirectLoad)
    red_dyn = prepare_reduced_rod_dynamics(reduced)
    fwd_red = reduced_rod_forward_dynamics(
        red_dyn, red_state, direct_reduced_loads=(direct_red,)
    )
    assert fwd_red.valid

    # 3. Free-root PreparedFloatingReducedRod target + SE(3) pullback virtual work
    prep_floating = plan.prepare(floating)
    base_quat = jnp.asarray(
        (0.9238795325112867, 0.0, 0.3826834323650898, 0.0), dtype=dtype
    )
    base_pos = jnp.asarray((0.01, -0.02, 0.015), dtype=dtype)
    base_twist = jnp.asarray((0.05, -0.03, 0.02, 0.2, -0.1, 0.15), dtype=dtype)
    flt_state = FloatingReducedRodState(
        jnp.concatenate((base_quat, base_pos)), q, base_twist, q_dot
    )
    eval_flt = prep_floating.evaluate(flt_state, magnet_state)
    assert eval_flt.valid
    assert eval_flt.reduced_effort is not None
    assert eval_flt.reduced_effort.shape == (6 + q.shape[0],)
    assert eval_flt.native_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    assert eval_flt.reduced_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    direct_flt = prep_floating.direct_load(eval_flt)
    assert isinstance(direct_flt, FloatingReducedRodDirectLoad)
    fwd_flt = floating_reduced_rod_forward_dynamics(
        floating, flt_state, direct_loads=(direct_flt,)
    )
    assert fwd_flt.valid

    # 4. Near-field singularity triggers domain refusal
    singular_state = MovingMagnetState(
        jnp.asarray((0.025, 0.0, 0.0), dtype=dtype),
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
    )
    eval_sing = prep_native.evaluate(native_state, singular_state)
    assert not bool(eval_sing.within_domain)
    assert not bool(eval_sing.valid)
    assert float(eval_sing.position_margin) < 0.0


def test_magnetic_rod_actuation_emns_and_dipole_dipole_self_interaction() -> None:
    rod = _spatial_rod_float64()
    dtype = jnp.float64
    basis = RodStrainBasisPlan.shifted_legendre(
        0,
        dimension=3,
        component_scales=jnp.ones((6,), dtype=dtype),
    )
    reduced = prepare_reduced_rod(rod, ReducedRodPlan(basis))
    # Regular solid harmonics degree 2: 8 modes for 2 independent channels
    coeffs = jnp.zeros((2, 8), dtype=dtype)
    coeffs = coeffs.at[0, 1].set(0.05)  # uniform B_z
    coeffs = coeffs.at[0, 3].set(0.15)  # quadrupole gradient
    coeffs = coeffs.at[1, 0].set(0.04)  # uniform B_y
    coeffs = coeffs.at[1, 4].set(0.12)
    provider = EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=(
            jnp.full((3,), -0.5, dtype=dtype),
            jnp.full((3,), 0.5, dtype=dtype),
        ),
        harmonic_coeffs=coeffs,
        maximum_degree=2,
        reference_radius_m=1.0,
        calibration_id="emns-rod-test",
    )
    dipoles = jnp.asarray(((0.03, 0.0, 0.0), (0.02, 0.01, 0.0)), dtype=dtype)
    dd_plan = DipoleDipoleInteractionPlan(minimum_separation_m=0.01)
    plan = MagneticRodActuationPlan(
        provider,
        dipoles,
        dipole_dipole=dd_plan,
        current_bounds=(-5.0, 5.0),
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
    )
    prepared = plan.prepare(reduced)
    q = reduced.reference_coefficients + jnp.asarray(
        (0.02, 0.0, 0.0, 0.1, 0.2, -0.15), dtype=dtype
    )
    q_dot = jnp.asarray((0.05, -0.02, 0.03, 0.1, -0.05, 0.08), dtype=dtype)
    rod_state = ReducedRodState(q, q_dot)
    cur_state = prepared.initialize_state(jnp.asarray((0.5, -0.2), dtype=dtype))
    cmd = MagneticCurrentCommand(jnp.asarray((3.0, 1.0), dtype=dtype))
    evaluation = prepared.evaluate(
        rod_state, cur_state, cmd, jnp.asarray(0.5, dtype=dtype)
    )

    assert evaluation.valid
    assert bool(evaluation.saturated)
    assert evaluation.dipole_dipole_evaluation is not None
    assert evaluation.reduced_effort is not None
    # Verify exact conservative gradient including mutual dipole-dipole self-interaction
    assert isinstance(evaluation.candidate_state, MagneticCurrentState)
    fixed_cur = evaluation.candidate_state
    energy_grad = jax.grad(
        lambda coeff: (
            prepared.evaluate(
                ReducedRodState(coeff, jnp.zeros_like(coeff)), fixed_cur
            ).stored_energy
        )
    )(q)
    np.testing.assert_allclose(
        evaluation.reduced_effort, -energy_grad, rtol=1.0e-11, atol=1.0e-12
    )
    assert evaluation.native_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    assert evaluation.reduced_virtual_work_residual == pytest.approx(0.0, abs=1.0e-12)
    assert evaluation.power_residual == pytest.approx(0.0, abs=1.0e-12)

    # Confirm mutual dipole-dipole separation guard flags violation
    tight_dd = DipoleDipoleInteractionPlan(minimum_separation_m=0.2)
    tight_prep = MagneticRodActuationPlan(
        provider,
        dipoles,
        dipole_dipole=tight_dd,
        current_bounds=(-5.0, 5.0),
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
    ).prepare(reduced)
    tight_eval = tight_prep.evaluate(rod_state, fixed_cur)
    assert not bool(tight_eval.within_domain)
    assert not bool(tight_eval.valid)


def test_magnetic_rod_actuation_superparamagnetic_segments_and_rotating_waveform() -> (
    None
):
    rod = _spatial_rod_float64()
    dtype = jnp.float64
    basis = RodStrainBasisPlan.shifted_legendre(
        0,
        dimension=3,
        component_scales=jnp.ones((6,), dtype=dtype),
    )
    reduced = prepare_reduced_rod(rod, ReducedRodPlan(basis))
    # Prolate superparamagnetic segments (easy axis along x -> N_x < N_y = N_z)
    spm = SuperparamagneticResponsePlan(
        volume_m3=jnp.asarray(1.0e-7, dtype=dtype),
        law="langevin",
        saturation_magnetization_a_per_m=jnp.asarray(4.0e5, dtype=dtype),
        initial_susceptibility=jnp.asarray(2.0, dtype=dtype),
        demagnetization_factors=jnp.asarray((0.1, 0.45, 0.45), dtype=dtype),
    )
    waveform_provider = UniformWaveformMagneticFieldProvider(
        "rotating", axis=(0.0, 0.0, 1.0)
    )
    wf_state = UniformWaveformState(
        amplitude_t=jnp.asarray(0.04, dtype=dtype),
        phase_rad=jnp.asarray(0.4, dtype=dtype),
        frequency_hz=jnp.asarray(5.0, dtype=dtype),
    )
    plan = MagneticRodActuationPlan(waveform_provider, segment_response=spm)
    prepared = plan.prepare(reduced)
    rod_state = ReducedRodState(
        reduced.reference_coefficients,
        jnp.zeros_like(reduced.reference_coefficients),
    )
    evaluation = prepared.evaluate(
        rod_state, wf_state, time_s=jnp.asarray(0.01, dtype=dtype)
    )

    assert evaluation.valid
    # Uniform field -> zero net force, nonzero shape-anisotropy torque along z!
    np.testing.assert_allclose(evaluation.segment_forces_world, 0.0, atol=1.0e-15)
    assert jnp.all(jnp.abs(evaluation.segment_torques_world[:, 2]) > 0.0)
    # Time-varying rotating waveform produces exact nonzero source_power = d(-U*)/dt
    d_energy_dt = jax.grad(
        lambda t: prepared.evaluate(rod_state, wf_state, time_s=t).stored_energy
    )(jnp.asarray(0.01, dtype=dtype))
    np.testing.assert_allclose(
        evaluation.source_power, d_energy_dt, rtol=1.0e-10, atol=1.0e-13
    )
    assert evaluation.power_residual == pytest.approx(0.0, abs=1.0e-12)


def test_unsupported_pressure_constitutive_and_magnetic_capabilities_fail_closed() -> (
    None
):
    assert not hasattr(solid_mechanics, "AffineMagneticActuationPlan")
    assert not hasattr(solid_mechanics, "PreparedAffineMagneticActuation")
    with pytest.raises(ValueError, match="deformable_cross_sections"):
        ReducedTubeChamberPlan(
            _tube_plan().stations,
            jnp.asarray((0.01,), dtype=jnp.float32),
            0.2,
            volume_bounds=(0.21, 0.25),
            ambient_pressure=100.0,
            source_manifest_id="tube",
            calibration_id="tube",
            deformable_cross_sections=True,
        )
    with pytest.raises(ValueError, match="hysteresis"):
        IntrinsicStrainActuationPlan(
            jnp.zeros((1, 1, 1), dtype=jnp.float32),
            maximum_rise_rate=1.0,
            maximum_fall_rate=1.0,
            source_manifest_id="intrinsic",
            calibration_id="intrinsic",
            hysteresis=True,
        )
    with pytest.raises(ValueError, match="jamming"):
        VariableStiffnessActuationPlan(
            jnp.ones((1, 1, 1), dtype=jnp.float32),
            2.0 * jnp.ones((1, 1, 1), dtype=jnp.float32),
            maximum_rise_rate=1.0,
            maximum_fall_rate=1.0,
            source_manifest_id="stiffness",
            calibration_id="stiffness",
            jamming=True,
        )
    affine_provider = AffineCoilFieldProvider(
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.zeros((1, 3, 3), dtype=jnp.float32),
        jnp.zeros((3,), dtype=jnp.float32),
        position_bounds=(
            -jnp.ones((3,), dtype=jnp.float32),
            jnp.ones((3,), dtype=jnp.float32),
        ),
        calibration_id="magnetic",
        source_manifest_id="magnetic",
    )
    with pytest.raises(ValueError, match="maxwell_solves"):
        MagneticRodActuationPlan(
            affine_provider,
            jnp.zeros((1, 3), dtype=jnp.float32),
            current_bounds=(-1.0, 1.0),
            maximum_rise_rate=1.0,
            maximum_fall_rate=1.0,
            maxwell_solves=True,
        )
    with pytest.raises(ValueError, match="Specify exactly one"):
        MagneticRodActuationPlan(affine_provider)
    with pytest.raises(ValueError, match="must either all be supplied"):
        MagneticRodActuationPlan(
            affine_provider,
            jnp.zeros((1, 3), dtype=jnp.float32),
            current_bounds=(-1.0, 1.0),
        )
    spm = SuperparamagneticResponsePlan(
        volume_m3=jnp.asarray(1.0e-7, dtype=jnp.float64),
        law="langevin",
        saturation_magnetization_a_per_m=jnp.asarray(4.0e5, dtype=jnp.float64),
        initial_susceptibility=jnp.asarray(2.0, dtype=jnp.float64),
    )
    dd_plan = DipoleDipoleInteractionPlan(minimum_separation_m=0.01)
    with pytest.raises(ValueError, match="mutual-field"):
        MagneticRodActuationPlan(
            affine_provider,
            segment_response=spm,
            dipole_dipole=dd_plan,
        )


def test_magnetic_rod_genuine_jvp_stored_power_matches_finite_difference() -> None:
    """C5 regression: stored_power = dU/dt via jax.jvp matches kinematic FD across all models."""
    rod = _spatial_rod_float64()
    dtype = jnp.float64
    basis = RodStrainBasisPlan.shifted_legendre(
        0,
        dimension=3,
        component_scales=jnp.ones((6,), dtype=dtype),
    )
    reduced = prepare_reduced_rod(rod, ReducedRodPlan(basis))
    q = reduced.reference_coefficients + jnp.asarray(
        (0.03, -0.02, 0.01, 0.12, -0.15, 0.18), dtype=dtype
    )
    q_dot = jnp.asarray((0.08, -0.04, 0.05, 0.15, -0.12, 0.10), dtype=dtype)
    rod_state = ReducedRodState(q, q_dot)
    eps = 1.0e-6

    # 1. Moving permanent-magnet + dipole-dipole rod with ramping EMNS currents.
    coeffs = jnp.zeros((2, 8), dtype=dtype)
    coeffs = coeffs.at[0, 1].set(0.05).at[0, 3].set(0.15)
    coeffs = coeffs.at[1, 0].set(0.04).at[1, 4].set(0.12)
    emns = EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=(
            jnp.full((3,), -0.5, dtype=dtype),
            jnp.full((3,), 0.5, dtype=dtype),
        ),
        harmonic_coeffs=coeffs,
        maximum_degree=2,
        reference_radius_m=1.0,
        calibration_id="jvp-power-emns",
    )
    dipoles = jnp.asarray(((0.03, -0.01, 0.005), (0.02, 0.015, -0.008)), dtype=dtype)
    prep_pm = MagneticRodActuationPlan(
        emns,
        dipoles,
        dipole_dipole=DipoleDipoleInteractionPlan(minimum_separation_m=0.01),
        current_bounds=(-5.0, 5.0),
        maximum_rise_rate=2.0,
        maximum_fall_rate=2.0,
    ).prepare(reduced)
    cur_state = prep_pm.initialize_state(jnp.asarray((0.5, -0.2), dtype=dtype))
    cmd = MagneticCurrentCommand(jnp.asarray((1.1, 0.3), dtype=dtype))
    ev_pm = prep_pm.evaluate(rod_state, cur_state, cmd, jnp.asarray(0.5, dtype=dtype))
    assert ev_pm.valid
    assert isinstance(ev_pm.candidate_state, MagneticCurrentState)
    assert ev_pm.applied_current_rate is not None
    cur_applied = ev_pm.candidate_state.currents
    cur_rate = ev_pm.applied_current_rate
    u_plus = prep_pm.evaluate(
        ReducedRodState(q + eps * q_dot, jnp.zeros_like(q)),
        MagneticCurrentState(cur_applied + eps * cur_rate),
    ).stored_energy
    u_minus = prep_pm.evaluate(
        ReducedRodState(q - eps * q_dot, jnp.zeros_like(q)),
        MagneticCurrentState(cur_applied - eps * cur_rate),
    ).stored_energy
    fd_stored_power_pm = (u_plus - u_minus) / (2.0 * eps)
    np.testing.assert_allclose(
        ev_pm.stored_power, fd_stored_power_pm, rtol=1.0e-7, atol=1.0e-11
    )
    assert abs(float(ev_pm.power_residual)) < 1.0e-11

    # 2. Moving anisotropic superparamagnetic rod under time-varying rotating waveform.
    spm = SuperparamagneticResponsePlan(
        volume_m3=jnp.asarray(1.0e-7, dtype=dtype),
        law="langevin",
        saturation_magnetization_a_per_m=jnp.asarray(4.0e5, dtype=dtype),
        initial_susceptibility=jnp.asarray(2.5, dtype=dtype),
        demagnetization_factors=jnp.asarray((0.15, 0.425, 0.425), dtype=dtype),
    )
    wf_provider = UniformWaveformMagneticFieldProvider("rotating", axis=(0.0, 0.0, 1.0))
    wf_state = UniformWaveformState(
        amplitude_t=jnp.asarray(0.05, dtype=dtype),
        phase_rad=jnp.asarray(0.3, dtype=dtype),
        frequency_hz=jnp.asarray(4.0, dtype=dtype),
    )
    prep_spm = MagneticRodActuationPlan(wf_provider, segment_response=spm).prepare(
        reduced
    )
    t0 = jnp.asarray(0.02, dtype=dtype)
    ev_spm = prep_spm.evaluate(rod_state, wf_state, time_s=t0)
    assert ev_spm.valid
    u_spm_p = prep_spm.evaluate(
        ReducedRodState(q + eps * q_dot, jnp.zeros_like(q)),
        wf_state,
        time_s=t0 + eps,
    ).stored_energy
    u_spm_m = prep_spm.evaluate(
        ReducedRodState(q - eps * q_dot, jnp.zeros_like(q)),
        wf_state,
        time_s=t0 - eps,
    ).stored_energy
    fd_stored_power_spm = (u_spm_p - u_spm_m) / (2.0 * eps)
    np.testing.assert_allclose(
        ev_spm.stored_power, fd_stored_power_spm, rtol=1.0e-6, atol=1.0e-10
    )
    assert abs(float(ev_spm.power_residual)) < 1.0e-10
