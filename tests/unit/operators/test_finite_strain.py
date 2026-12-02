#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.operators.mechanics import (
    cauchy_to_first_piola,
    decoupled_neo_hookean_cauchy,
    decoupled_neo_hookean_cauchy_from_moduli,
    decoupled_neo_hookean_first_piola,
    decoupled_neo_hookean_first_piola_from_moduli,
    decoupled_neo_hookean_reference_energy,
    decoupled_neo_hookean_reference_energy_from_moduli,
    decoupled_neo_hookean_response,
    decoupled_neo_hookean_response_from_moduli,
    decoupled_neo_hookean_tangent,
    decoupled_neo_hookean_tangent_from_moduli,
    DecoupledNeoHookeanLaw,
    diagnose_small_strain_precision,
    finite_strain_kinematics,
    first_piola_to_cauchy,
    green_lagrange_strain_from_displacement_gradient,
    inverse_nanson_transform,
    nanson_response,
    nanson_transform,
    neo_hookean_first_piola,
    neo_hookean_response,
    neo_hookean_response_from_moduli,
    neo_hookean_tangent,
    NeoHookeanFormulation,
    NeoHookeanLaw,
    NeoHookeanParameters,
    SmallStrainPrecisionEvidence,
    VolumetricConstraint,
)
from phydrax.typing import parse


def _deformation(dimension: Any) -> Any:
    if dimension == 2:
        return jnp.asarray([[1.08, 0.07], [0.02, 0.94]])
    return jnp.asarray([[1.08, 0.07, 0.01], [0.02, 0.94, 0.03], [0.0, 0.01, 1.04]])


def _parameters() -> Any:
    return NeoHookeanParameters.from_shear_bulk(3.0, 11.0)


def test_finite_strain_kinematics_energy_stress_and_tangent_are_ad_consistent() -> None:
    for dimension in [2, 3]:
        deformation = _deformation(dimension)
        parameters = _parameters()
        kinematics = finite_strain_kinematics(deformation)
        response = NeoHookeanLaw(parameters).evaluate(deformation)

        assert isinstance(response, type(neo_hookean_response(deformation, parameters)))
        assert bool(response.admissible)
        assert kinematics.dimension == dimension
        assert kinematics.kinematics == (
            "plane_strain" if dimension == 2 else "three_dimensional"
        )
        assert kinematics.deformation_gradient.shape == (3, 3)
        if dimension == 2:
            np.testing.assert_allclose(
                kinematics.deformation_gradient,
                jnp.eye(3).at[:2, :2].set(deformation),
                rtol=0.0,
                atol=0.0,
            )

        energy_gradient = jax.grad(
            lambda value: (
                NeoHookeanLaw(parameters).evaluate(value).reference_energy_density
            )
        )(deformation)
        np.testing.assert_allclose(
            energy_gradient,
            response.first_piola[:dimension, :dimension],
            rtol=2e-11,
            atol=2e-11,
        )

        ad_tangent = jax.jacfwd(lambda value: neo_hookean_first_piola(value, parameters))(
            deformation
        )
        np.testing.assert_allclose(
            ad_tangent,
            response.tangent[..., :dimension, :dimension],
            rtol=3e-11,
            atol=3e-11,
        )


def test_finite_strain_and_material_admissibility_are_explicit() -> None:
    inverted = jnp.diag(jnp.asarray((-1.0, 1.0)))
    inverted_response = neo_hookean_response(inverted, _parameters())
    assert not bool(inverted_response.kinematic_admissible)
    assert bool(inverted_response.material_admissible)
    assert not bool(inverted_response.admissible)
    assert not bool(jnp.isfinite(inverted_response.reference_energy_density))
    assert not bool(jnp.all(jnp.isfinite(inverted_response.first_piola)))
    assert not bool(jnp.all(jnp.isfinite(inverted_response.tangent)))

    invalid_material = neo_hookean_response_from_moduli(jnp.eye(3), -1.0, 3.0)
    assert bool(invalid_material.kinematic_admissible)
    assert not bool(invalid_material.material_admissible)
    assert not bool(invalid_material.admissible)

    with pytest.raises(ValueError, match="implied bulk modulus"):
        NeoHookeanParameters(2.0, -2.0)
    with pytest.raises(ValueError, match="2x2 or 3x3"):
        finite_strain_kinematics(jnp.ones((2, 3)))


def test_nanson_area_and_stress_transforms_are_exact_inverses() -> None:
    for dimension in [2, 3]:
        deformation = _deformation(dimension)
        parameters = _parameters()
        reference_area = (
            jnp.asarray((0.6, -0.8)) if dimension == 2 else jnp.asarray((0.3, -0.4, 0.5))
        )
        response = neo_hookean_response(deformation, parameters)

        current_area = nanson_transform(deformation, reference_area)
        restored_area = inverse_nanson_transform(deformation, current_area)
        evidence = nanson_response(deformation, reference_area)
        np.testing.assert_allclose(restored_area, reference_area, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(evidence.current_area_vector, current_area)
        assert bool(evidence.admissible)
        assert evidence.area_ratio > 0.0

        cauchy = first_piola_to_cauchy(response.kinematics, response.first_piola)
        restored_piola = cauchy_to_first_piola(response.kinematics, cauchy)
        np.testing.assert_allclose(cauchy, response.cauchy_stress, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(
            restored_piola, response.first_piola, rtol=2e-12, atol=2e-12
        )


def test_volumetric_potential_derivatives_match_declared_stress() -> None:
    for kind in ["jacobian", "logarithmic"]:
        for dimension in [2, 3]:
            deformation = _deformation(dimension)
            constraint = VolumetricConstraint(kind)
            value, derivative = constraint.evaluate(deformation)
            ad_derivative = jax.jacfwd(constraint.value)(deformation)

            assert jnp.isfinite(value)
            np.testing.assert_allclose(
                derivative[..., :dimension, :dimension],
                ad_derivative,
                rtol=2e-12,
                atol=2e-12,
            )


def test_canonical_moduli_kernels_support_batched_scalar_material_fields() -> None:
    deformations = jnp.stack((_deformation(2), 1.03 * _deformation(2)))
    shear = jnp.asarray((2.0, 4.0))
    lambda_ = jnp.asarray((3.0, 5.0))
    batched = neo_hookean_response_from_moduli(deformations, shear, lambda_)
    individual = tuple(
        neo_hookean_response_from_moduli(
            deformations[index],
            shear[index],
            lambda_[index],
        )
        for index in range(2)
    )

    np.testing.assert_allclose(
        batched.reference_energy_density,
        jnp.stack(tuple(response.reference_energy_density for response in individual)),
    )
    np.testing.assert_allclose(
        batched.first_piola,
        jnp.stack(tuple(response.first_piola for response in individual)),
    )
    np.testing.assert_allclose(
        batched.tangent,
        jnp.stack(tuple(response.tangent for response in individual)),
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["plane-strain-2d", "3d"])
def test_decoupled_neo_hookean_energy_stress_tangent_and_major_symmetry(
    dimension: int,
) -> None:
    assert parse("coupled_log", NeoHookeanFormulation, "formulation") == "coupled_log"
    assert (
        parse("decoupled_isochoric", NeoHookeanFormulation, "formulation")
        == "decoupled_isochoric"
    )
    with pytest.raises(ValueError, match="formulation"):
        parse("invalid_formulation", NeoHookeanFormulation, "formulation")

    deformation = _deformation(dimension)
    parameters = _parameters()
    law = DecoupledNeoHookeanLaw(parameters)
    response = law.evaluate(deformation)
    direct_response = decoupled_neo_hookean_response(deformation, parameters)

    assert isinstance(response, type(direct_response))
    assert bool(response.admissible)
    assert bool(response.kinematic_admissible)
    assert bool(response.material_admissible)

    np.testing.assert_allclose(
        response.reference_energy_density,
        decoupled_neo_hookean_reference_energy(deformation, parameters),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        response.first_piola,
        decoupled_neo_hookean_first_piola(deformation, parameters),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        response.cauchy_stress,
        decoupled_neo_hookean_cauchy(deformation, parameters),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        response.tangent,
        decoupled_neo_hookean_tangent(deformation, parameters),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        response.first_piola,
        decoupled_neo_hookean_first_piola_from_moduli(
            deformation, parameters.shear_modulus, parameters.bulk_modulus
        ),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        response.cauchy_stress,
        decoupled_neo_hookean_cauchy_from_moduli(
            deformation, parameters.shear_modulus, parameters.bulk_modulus
        ),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        response.tangent,
        decoupled_neo_hookean_tangent_from_moduli(
            deformation, parameters.shear_modulus, parameters.bulk_modulus
        ),
        rtol=0.0,
        atol=0.0,
    )

    energy_gradient = jax.grad(
        lambda value: decoupled_neo_hookean_reference_energy(value, parameters)
    )(deformation)
    np.testing.assert_allclose(
        energy_gradient,
        response.first_piola[:dimension, :dimension],
        rtol=2e-11,
        atol=2e-11,
    )

    ad_tangent = jax.jacfwd(
        lambda value: decoupled_neo_hookean_first_piola(value, parameters)
    )(deformation)
    np.testing.assert_allclose(
        ad_tangent,
        response.tangent[..., :dimension, :dimension],
        rtol=3e-11,
        atol=3e-11,
    )

    # Major symmetry A_{iJkL} == A_{kLiJ} on the full 3x3x3x3 tangent.
    np.testing.assert_allclose(
        response.tangent,
        jnp.transpose(response.tangent, (2, 3, 0, 1)),
        rtol=1e-13,
        atol=1e-13,
    )

    # Cauchy stress symmetry and Nanson push/pull consistency.
    np.testing.assert_allclose(
        response.cauchy_stress,
        jnp.swapaxes(response.cauchy_stress, -1, -2),
        rtol=1e-13,
        atol=1e-13,
    )
    pushed_cauchy = first_piola_to_cauchy(response.kinematics, response.first_piola)
    pulled_pk1 = cauchy_to_first_piola(response.kinematics, response.cauchy_stress)
    np.testing.assert_allclose(
        pushed_cauchy, response.cauchy_stress, rtol=2e-12, atol=2e-12
    )
    np.testing.assert_allclose(pulled_pk1, response.first_piola, rtol=2e-12, atol=2e-12)

    # Stress-free reference state and linear elasticity tangent match at F = I.
    identity = jnp.eye(dimension, dtype=jnp.float64)
    ref_response = law.evaluate(identity)
    np.testing.assert_allclose(ref_response.reference_energy_density, 0.0, atol=1e-14)
    np.testing.assert_allclose(
        ref_response.first_piola, jnp.zeros((3, 3), dtype=jnp.float64), atol=1e-14
    )
    np.testing.assert_allclose(
        ref_response.cauchy_stress, jnp.zeros((3, 3), dtype=jnp.float64), atol=1e-14
    )
    np.testing.assert_allclose(
        ref_response.tangent,
        neo_hookean_tangent(identity, parameters),
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.strict_jax
def test_decoupled_neo_hookean_isochoric_and_volumetric_decoupling() -> None:
    # Pure volumetric scaling F = alpha * I: isochoric energy and deviatoric stress vanish.
    alpha = jnp.asarray(1.25, dtype=jnp.float64)
    volumetric_f = alpha * jnp.eye(3, dtype=jnp.float64)
    bulk = jnp.asarray(14.0, dtype=jnp.float64)
    low_mu = decoupled_neo_hookean_response_from_moduli(
        volumetric_f, jnp.asarray(1.5, dtype=jnp.float64), bulk
    )
    high_mu = decoupled_neo_hookean_response_from_moduli(
        volumetric_f, jnp.asarray(150.0, dtype=jnp.float64), bulk
    )
    expected_j = alpha**3
    expected_energy = 0.5 * bulk * (jnp.log(expected_j) ** 2)
    expected_pressure = bulk * jnp.log(expected_j) / expected_j
    expected_cauchy = expected_pressure * jnp.eye(3, dtype=jnp.float64)

    np.testing.assert_allclose(
        low_mu.reference_energy_density, expected_energy, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        high_mu.reference_energy_density, expected_energy, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        low_mu.cauchy_stress, expected_cauchy, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        high_mu.cauchy_stress, expected_cauchy, rtol=1e-13, atol=1e-13
    )

    # Pure isochoric deformation (J = 1): volumetric energy vanishes and tr(sigma) == 0.
    stretch = jnp.asarray(1.3, dtype=jnp.float64)
    isochoric_f = jnp.diag(jnp.asarray([stretch, 1.0 / stretch, 1.0], dtype=jnp.float64))
    shear = jnp.asarray(4.2, dtype=jnp.float64)
    low_k = decoupled_neo_hookean_response_from_moduli(
        isochoric_f, shear, jnp.asarray(5.0, dtype=jnp.float64)
    )
    high_k = decoupled_neo_hookean_response_from_moduli(
        isochoric_f, shear, jnp.asarray(5000.0, dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        low_k.reference_energy_density,
        high_k.reference_energy_density,
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        low_k.cauchy_stress, high_k.cauchy_stress, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(jnp.trace(low_k.cauchy_stress), 0.0, atol=1e-14)
    np.testing.assert_allclose(jnp.trace(high_k.cauchy_stress), 0.0, atol=1e-14)


@pytest.mark.strict_jax
def test_decoupled_neo_hookean_inadmissibility_batched_and_exports() -> None:
    parameters = _parameters()
    for bad_f in (
        jnp.diag(jnp.asarray((-1.0, 1.0), dtype=jnp.float64)),
        jnp.diag(jnp.asarray((0.0, 1.0, 1.0), dtype=jnp.float64)),
    ):
        response = decoupled_neo_hookean_response(bad_f, parameters)
        assert not bool(response.kinematic_admissible)
        assert bool(response.material_admissible)
        assert not bool(response.admissible)
        assert not bool(jnp.isfinite(response.reference_energy_density))
        assert not bool(jnp.all(jnp.isfinite(response.first_piola)))
        assert not bool(jnp.all(jnp.isfinite(response.cauchy_stress)))
        assert not bool(jnp.all(jnp.isfinite(response.tangent)))

    for bad_mu, bad_k in ((-1.0, 10.0), (2.0, 0.0), (2.0, -5.0)):
        response = decoupled_neo_hookean_response_from_moduli(
            jnp.eye(3, dtype=jnp.float64),
            jnp.asarray(bad_mu, dtype=jnp.float64),
            jnp.asarray(bad_k, dtype=jnp.float64),
        )
        assert bool(response.kinematic_admissible)
        assert not bool(response.material_admissible)
        assert not bool(response.admissible)
        assert not bool(jnp.isfinite(response.reference_energy_density))

    with pytest.raises(TypeError, match="real"):
        decoupled_neo_hookean_reference_energy_from_moduli(
            jnp.eye(3, dtype=jnp.float64), 2.0 + 1.0j, 5.0
        )
    with pytest.raises(TypeError, match="real"):
        decoupled_neo_hookean_reference_energy_from_moduli(
            jnp.eye(3, dtype=jnp.complex128), 2.0, 5.0
        )
    with pytest.raises(TypeError, match="real"):
        decoupled_neo_hookean_reference_energy_from_moduli(
            jnp.eye(3, dtype=jnp.float64), True, 5.0
        )
    with pytest.raises(TypeError, match="real"):
        decoupled_neo_hookean_first_piola_from_moduli(
            jnp.eye(3, dtype=jnp.float64), 2.0, False
        )
    with pytest.raises(TypeError, match="real"):
        decoupled_neo_hookean_response_from_moduli(
            jnp.eye(3, dtype=jnp.float64),
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(5.0, dtype=jnp.float64),
        )
    with pytest.raises(TypeError, match="real"):
        decoupled_neo_hookean_tangent_from_moduli(
            jnp.eye(3, dtype=jnp.float64),
            jnp.asarray(2.0, dtype=jnp.float64),
            jnp.asarray(True, dtype=jnp.bool_),
        )
    with pytest.raises(ValueError, match="scalar fields"):
        decoupled_neo_hookean_reference_energy_from_moduli(
            jnp.eye(3, dtype=jnp.float64),
            jnp.asarray((2.0, 3.0), dtype=jnp.float64),
            jnp.asarray(5.0, dtype=jnp.float64),
        )
    with pytest.raises(TypeError, match="NeoHookeanParameters"):
        decoupled_neo_hookean_first_piola(jnp.eye(3, dtype=jnp.float64), "bad")  # ty: ignore[invalid-argument-type]

    deformations = jnp.stack((_deformation(2), 1.04 * _deformation(2)))
    shear = jnp.asarray((2.0, 4.0), dtype=jnp.float64)
    bulk = jnp.asarray((9.0, 15.0), dtype=jnp.float64)
    batched = decoupled_neo_hookean_response_from_moduli(deformations, shear, bulk)
    individual = tuple(
        decoupled_neo_hookean_response_from_moduli(
            deformations[index], shear[index], bulk[index]
        )
        for index in range(2)
    )
    np.testing.assert_allclose(
        batched.reference_energy_density,
        jnp.stack(tuple(item.reference_energy_density for item in individual)),
    )
    np.testing.assert_allclose(
        batched.first_piola,
        jnp.stack(tuple(item.first_piola for item in individual)),
    )
    np.testing.assert_allclose(
        batched.cauchy_stress,
        jnp.stack(tuple(item.cauchy_stress for item in individual)),
    )
    np.testing.assert_allclose(
        batched.tangent,
        jnp.stack(tuple(item.tangent for item in individual)),
    )
    assert phx.operators.DecoupledNeoHookeanLaw is DecoupledNeoHookeanLaw
    assert (
        phx.operators.decoupled_neo_hookean_response_from_moduli
        is decoupled_neo_hookean_response_from_moduli
    )
    assert (
        phx.operators.diagnose_small_strain_precision is diagnose_small_strain_precision
    )
    assert (
        phx.operators.green_lagrange_strain_from_displacement_gradient
        is green_lagrange_strain_from_displacement_gradient
    )


@pytest.mark.strict_jax
def test_small_strain_precision_diagnostics_fp32_vs_fp64() -> None:
    small_h_f32 = jnp.asarray(
        [[1.0e-5, 0.0], [0.0, 0.0]],
        dtype=jnp.float32,
    )
    small_h_f64 = small_h_f32.astype(jnp.float64)

    jitted_diagnose = eqx.filter_jit(diagnose_small_strain_precision)
    ev32 = jitted_diagnose(small_h_f32)
    ev64 = jitted_diagnose(small_h_f64)

    assert isinstance(ev32, SmallStrainPrecisionEvidence)
    assert ev32.dtype_name == "float32"
    assert ev64.dtype_name == "float64"
    assert ev32.machine_epsilon == pytest.approx(float(jnp.finfo(jnp.float32).eps))
    assert ev64.machine_epsilon == pytest.approx(float(jnp.finfo(jnp.float64).eps))
    assert ev32.evidence_id != ev64.evidence_id
    assert ev32.evidence_id == diagnose_small_strain_precision(small_h_f32).evidence_id

    assert float(ev32.max_displacement_gradient_norm) == pytest.approx(1.0e-5, rel=1e-5)
    assert float(ev32.min_nonzero_gradient_norm) == pytest.approx(1.0e-5, rel=1e-5)
    assert float(ev32.estimated_cancellation_digits) > 4.9
    assert float(ev32.estimated_relative_strain_error) > 1.0e-2
    assert bool(ev32.cancellation_risk)

    assert float(ev64.estimated_relative_strain_error) < 1.0e-10
    assert not bool(ev64.cancellation_risk)

    # Condition-number amplification triggers risk even at 1% strain in float32.
    moderate_h_f32 = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[1.0e-4, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[1.0e-2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    clean_cond = diagnose_small_strain_precision(moderate_h_f32, condition_estimate=1.0)
    ill_cond = diagnose_small_strain_precision(moderate_h_f32, condition_estimate=1.0e4)
    assert float(clean_cond.min_nonzero_gradient_norm) == pytest.approx(1.0e-4, rel=1e-5)
    assert float(clean_cond.max_displacement_gradient_norm) == pytest.approx(
        1.0e-2, rel=1e-5
    )
    assert not bool(clean_cond.cancellation_risk)
    assert bool(ill_cond.cancellation_risk)
    assert float(ill_cond.condition_amplified_floor) > 1.0e-3

    with pytest.raises(ValueError, match="2x2 or 3x3"):
        diagnose_small_strain_precision(jnp.zeros((2, 3), dtype=jnp.float32))
    with pytest.raises(ValueError, match="non-empty"):
        diagnose_small_strain_precision(jnp.zeros((0, 2, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="finite and positive"):
        diagnose_small_strain_precision(small_h_f32, tolerance=0.0)
    with pytest.raises(TypeError, match="real number"):
        diagnose_small_strain_precision(small_h_f32, tolerance=True)
    with pytest.raises(ValueError, match="scalar"):
        diagnose_small_strain_precision(
            small_h_f32, condition_estimate=jnp.ones((2,), dtype=jnp.float32)
        )
    with pytest.raises(TypeError, match="real scalar"):
        diagnose_small_strain_precision(small_h_f32, condition_estimate=True)
    with pytest.raises(TypeError, match="real scalar"):
        diagnose_small_strain_precision(
            small_h_f32, condition_estimate=jnp.asarray(True, dtype=jnp.bool_)
        )
    for bad_cond in (0.0, 0.5, -10.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(eqx.EquinoxRuntimeError, match="at least 1.0"):
            jax.block_until_ready(
                diagnose_small_strain_precision(
                    small_h_f32,
                    condition_estimate=jnp.asarray(bad_cond, dtype=jnp.float32),
                ).cancellation_risk
            )
        with pytest.raises(eqx.EquinoxRuntimeError, match="at least 1.0"):
            jax.block_until_ready(
                jitted_diagnose(
                    small_h_f32,
                    condition_estimate=jnp.asarray(bad_cond, dtype=jnp.float32),
                ).cancellation_risk
            )


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_green_lagrange_strain_from_displacement_gradient_avoids_fp32_cancellation(
    dimension: int,
) -> None:
    base = (
        jnp.asarray([[0.7, -0.3], [0.4, 0.2]], dtype=jnp.float64)
        if dimension == 2
        else jnp.asarray(
            [[0.7, -0.3, 0.1], [0.4, 0.2, -0.5], [-0.2, 0.6, 0.3]], dtype=jnp.float64
        )
    )
    eye64 = jnp.eye(dimension, dtype=jnp.float64)
    eye32 = jnp.eye(dimension, dtype=jnp.float32)

    for scale in (1.0e-5, 1.0e-8):
        h64 = scale * base
        h32 = h64.astype(jnp.float32)
        f64 = eye64 + h64
        e_ref = 0.5 * (jnp.swapaxes(f64, -1, -2) @ f64 - eye64)

        f32_naive = eye32 + h32
        e_naive_f32 = 0.5 * (jnp.swapaxes(f32_naive, -1, -2) @ f32_naive - eye32)
        e_direct_f32 = green_lagrange_strain_from_displacement_gradient(h32)

        assert e_direct_f32.dtype == jnp.float32
        ref_norm = float(jnp.linalg.norm(e_ref))
        naive_rel_err = (
            float(jnp.linalg.norm(e_naive_f32.astype(jnp.float64) - e_ref)) / ref_norm
        )
        direct_rel_err = (
            float(jnp.linalg.norm(e_direct_f32.astype(jnp.float64) - e_ref)) / ref_norm
        )

        assert direct_rel_err < 1.0e-6
        assert naive_rel_err > 1.0e-3
        if scale == 1.0e-8:
            # Diagonal stretches (1 + H_ii) completely cancel out in float32.
            np.testing.assert_array_equal(
                jnp.diag(e_naive_f32), jnp.zeros((dimension,), dtype=jnp.float32)
            )
            assert naive_rel_err > 0.5

    # Finite-strain exactness in float64.
    finite_h = 0.25 * base
    f64 = eye64 + finite_h
    e_ref_finite = 0.5 * (jnp.swapaxes(f64, -1, -2) @ f64 - eye64)
    e_direct_finite = green_lagrange_strain_from_displacement_gradient(finite_h)
    np.testing.assert_allclose(e_direct_finite, e_ref_finite, rtol=1e-14, atol=1e-14)
