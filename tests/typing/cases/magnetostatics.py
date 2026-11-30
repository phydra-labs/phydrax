# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Magnetostatics, magnetic rod actuation, HMSE, and magnetophoresis contracts."""

from typing import assert_type

from jax import Array

from phydrax.applications.solid_mechanics import (
    AbstractImplicitMPMConstitutivePlan,
    hmse_form,
    hmse_functional,
    hmse_mpm_gradient_acceleration,
    HMSEHyperelasticLaw,
    HMSEMPMConstitutivePlan,
    HMSEMPMGradientAcceleration,
    HMSEMPMParameters,
    HMSEParameters,
    HyperelasticResponse,
    MagneticActuationEvaluation,
    MagneticCurrentCommand,
    MagneticCurrentState,
    MagneticRodActuationPlan,
    NeoHookeanParameters,
    PreparedMagneticRodActuation,
    PreparedRod,
    RodState,
)
from phydrax.circuit import PreparedCoupledInductance
from phydrax.electromagnetics import (
    AbstractMagneticFieldProvider,
    advance_phase,
    AffineCoilFieldProvider,
    allocate_emns_currents,
    BiotSavartCoilFieldProvider,
    DipoleDipoleEvaluation,
    DipoleDipoleInteractionPlan,
    ellipsoid_demagnetization_factors,
    emns_field_actuation_matrix,
    emns_wrench_actuation_matrix,
    EMNSCircuitDynamicsPlan,
    EMNSCircuitStepResult,
    EMNSCurrentAllocationPlan,
    EMNSCurrentAllocationResult,
    EMNSFieldProvider,
    FinitePermanentMagnetFieldProvider,
    MagneticFieldSample,
    MagneticWrenchEvaluation,
    MovingMagnetState,
    PermanentMagnetResponsePlan,
    PointDipoleMagneticFieldProvider,
    SuperparamagneticResponsePlan,
    SuperposedMagneticFieldProvider,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
)
from phydrax.equations import FiniteElementForm, MPMConstitutiveResponse
from phydrax.phoresis import magnetophoretic_force_from_provider
from phydrax.variational import Functional


def field_providers(
    positions: Array,
    currents: Array,
    uniform_field_per_current: Array,
    field_gradient_per_current: Array,
    field_origin: Array,
    bounds: tuple[Array, Array],
    segment_starts: Array,
    segment_ends: Array,
    segment_weights: Array,
) -> MagneticFieldSample:
    uniform = UniformWaveformMagneticFieldProvider("rotating", axis=(0.0, 0.0, 1.0))
    UniformWaveformMagneticFieldProvider(
        "square-wave"  # ty: ignore[invalid-argument-type]
    )
    wave_state = UniformWaveformState(0.01, phase_rad=0.0, frequency_hz=5.0)
    next_wave = advance_phase(wave_state, 5.0, 1.0e-3)
    assert_type(next_wave, UniformWaveformState)
    advance_phase(positions, 5.0, 1.0e-3)  # ty: ignore[invalid-argument-type]

    sample_uniform = uniform.evaluate(positions, wave_state, 0.0, include_hessian=True)
    assert_type(sample_uniform, MagneticFieldSample)

    magnet_state = MovingMagnetState((0.0, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0))
    dipole = PointDipoleMagneticFieldProvider((0.0, 0.0, 1.0), 1.0e-3)
    assert_type(dipole.evaluate(positions, magnet_state), MagneticFieldSample)

    finite = FinitePermanentMagnetFieldProvider("cylinder", 1.2, (5.0e-3, 1.0e-2))
    FinitePermanentMagnetFieldProvider(
        "torus",  # ty: ignore[invalid-argument-type]
        1.2,
        (5.0e-3, 1.0e-2),
    )
    assert_type(finite.evaluate(positions, magnet_state), MagneticFieldSample)

    coil = BiotSavartCoilFieldProvider(
        "polygonal-segments",
        segment_starts_m=segment_starts,
        segment_ends_m=segment_ends,
        segment_weights=segment_weights,
    )
    BiotSavartCoilFieldProvider(
        "helical-wire",  # ty: ignore[invalid-argument-type]
    )
    assert_type(coil.evaluate(positions, currents), MagneticFieldSample)

    affine = AffineCoilFieldProvider(
        uniform_field_per_current,
        field_gradient_per_current,
        field_origin,
        position_bounds=bounds,
        calibration_id="affine-cal",
    )
    assert_type(affine.evaluate(positions, currents), MagneticFieldSample)

    superposed = SuperposedMagneticFieldProvider((uniform, dipole, finite, coil, affine))
    SuperposedMagneticFieldProvider((positions,))  # ty: ignore[invalid-argument-type]
    return superposed.evaluate(
        positions, (wave_state, magnet_state, magnet_state, currents, currents)
    )


def emns_and_circuits(
    position: Array,
    positions: Array,
    dipole_world: Array,
    target: Array,
    currents: Array,
    voltage: Array,
    bounds: tuple[Array, Array],
    source_positions: Array,
    source_directions: Array,
    b_coeffs: Array,
    circuit: PreparedCoupledInductance,
) -> tuple[EMNSCurrentAllocationResult, EMNSCircuitStepResult]:
    emns = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=bounds,
        source_positions_m=source_positions,
        source_directions=source_directions,
        b_coeffs=b_coeffs,
        coil_count=8,
    )
    EMNSFieldProvider(
        "polynomial-grid",  # ty: ignore[invalid-argument-type]
        declared_roi_bounds=bounds,
    )
    assert_type(emns.evaluate(positions, currents), MagneticFieldSample)
    assert_type(emns_field_actuation_matrix(emns, position), Array)
    assert_type(emns_wrench_actuation_matrix(emns, position, dipole_world), Array)
    emns_field_actuation_matrix(positions, position)  # ty: ignore[invalid-argument-type]

    alloc_plan = EMNSCurrentAllocationPlan(damping=1.0e-5, solver_method="dense-svd")
    EMNSCurrentAllocationPlan(
        solver_method="dense-lu"  # ty: ignore[invalid-argument-type]
    )
    alloc_result = allocate_emns_currents(
        alloc_plan,
        emns,
        position,
        target,
        dipole_world_a_m2=dipole_world,
        previous_currents_a=currents,
        dt_s=1.0e-3,
    )
    assert_type(alloc_result, EMNSCurrentAllocationResult)
    allocate_emns_currents(
        positions,  # ty: ignore[invalid-argument-type]
        emns,
        position,
        target,
    )

    circuit_plan = EMNSCircuitDynamicsPlan(emns, circuit, bounds, bounds)
    EMNSCircuitDynamicsPlan(
        positions,  # ty: ignore[invalid-argument-type]
        circuit,
        bounds,
        bounds,
    )
    step_result = circuit_plan.step(
        currents, voltage, 1.0e-3, positions_m=positions, include_hessian=True
    )
    assert_type(step_result, EMNSCircuitStepResult)
    return alloc_result, step_result


def magnetic_responses(
    orientation: Array,
    positions: Array,
    moments: Array,
    sample: MagneticFieldSample,
) -> tuple[MagneticWrenchEvaluation, DipoleDipoleEvaluation]:
    demag = ellipsoid_demagnetization_factors((2.0e-3, 1.0e-3, 1.0e-3))
    assert_type(demag, Array)

    permanent = PermanentMagnetResponsePlan((0.0, 0.0, 1.0e-4))
    perm_eval = permanent.evaluate(orientation, sample)
    assert_type(perm_eval, MagneticWrenchEvaluation)
    permanent.evaluate(orientation, positions)  # ty: ignore[invalid-argument-type]

    superparam = SuperparamagneticResponsePlan(
        1.0e-12,
        "langevin",
        saturation_magnetization_a_per_m=4.0e5,
        reference_field_t=0.02,
        demagnetization_factors=demag,
    )
    SuperparamagneticResponsePlan(
        1.0e-12,
        "brillouin",  # ty: ignore[invalid-argument-type]
        saturation_magnetization_a_per_m=4.0e5,
    )
    sp_eval = superparam.evaluate(orientation, sample)
    assert_type(sp_eval, MagneticWrenchEvaluation)

    dd_plan = DipoleDipoleInteractionPlan(1.0e-4, max_dense_bodies=32)
    dd_eval = dd_plan.evaluate(positions, moments)
    assert_type(dd_eval, DipoleDipoleEvaluation)
    return sp_eval, dd_eval


def magnetic_rods_hmse_and_phoresis(
    provider: AbstractMagneticFieldProvider,
    rod: PreparedRod,
    rod_state: RodState,
    currents: Array,
    target_currents: Array,
    dipoles: Array,
    positions: Array,
    deformation_gradient: Array,
    committed_state: Array,
    reference_density: Array,
    elastic: NeoHookeanParameters,
    mpm_base: AbstractImplicitMPMConstitutivePlan,
    mpm_base_params: NeoHookeanParameters,
) -> tuple[MagneticActuationEvaluation, tuple[Array, MagneticFieldSample]]:
    rod_plan = MagneticRodActuationPlan(
        provider,
        dipoles,
        dipole_dipole=DipoleDipoleInteractionPlan(1.0e-4),
    )
    MagneticRodActuationPlan(
        positions,  # ty: ignore[invalid-argument-type]
        dipoles,
    )
    prepared_rod = rod_plan.prepare(rod)
    assert_type(prepared_rod, PreparedMagneticRodActuation)
    state = MagneticCurrentState(currents)
    command = MagneticCurrentCommand(target_currents)
    rod_eval = prepared_rod.evaluate(rod_state, state, command, 1.0e-3, time_s=0.0)
    assert_type(rod_eval, MagneticActuationEvaluation)

    hmse_params = HMSEParameters(elastic, (0.0, 0.0, 1.0e5), (0.0, 0.0, 0.05))
    hmse_law = HMSEHyperelasticLaw(hmse_params)
    HMSEHyperelasticLaw(positions)  # ty: ignore[invalid-argument-type]
    assert_type(hmse_law.evaluate(deformation_gradient), HyperelasticResponse)

    hmse_mpm_params = HMSEMPMParameters(
        mpm_base_params, (0.0, 0.0, 1.0e5), (0.0, 0.0, 0.05)
    )
    hmse_mpm_plan = HMSEMPMConstitutivePlan(mpm_base)
    HMSEMPMConstitutivePlan(positions)  # ty: ignore[invalid-argument-type]
    assert_type(
        hmse_mpm_plan.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            hmse_mpm_params,
            0.0,
            1.0e-3,
        ),
        MPMConstitutiveResponse,
    )

    grad_accel = hmse_mpm_gradient_acceleration(
        provider, (0.0, 0.0, 1.0e5), 1200.0, currents
    )
    assert_type(grad_accel, HMSEMPMGradientAcceleration)
    hmse_mpm_gradient_acceleration(
        positions,  # ty: ignore[invalid-argument-type]
        (0.0, 0.0, 1.0e5),
        1200.0,
    )

    assert_type(
        hmse_functional("u", elastic, provider, (0.0, 0.0, 1.0e5), currents),
        Functional,
    )
    assert_type(
        hmse_form("u", elastic, provider, (0.0, 0.0, 1.0e5), currents),
        FiniteElementForm,
    )
    hmse_functional(
        "u",
        elastic,
        positions,  # ty: ignore[invalid-argument-type]
        (0.0, 0.0, 1.0e5),
    )

    phoresis_out = magnetophoretic_force_from_provider(
        provider, positions, currents, 1.0e-15, 0.25
    )
    assert_type(phoresis_out, tuple[Array, MagneticFieldSample])
    magnetophoretic_force_from_provider(
        positions,  # ty: ignore[invalid-argument-type]
        positions,
        currents,
        1.0e-15,
        0.25,
    )
    return rod_eval, phoresis_out
