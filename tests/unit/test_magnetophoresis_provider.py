#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for provider-backed magnetophoresis and hydrodynamic phoresis coupling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.electromagnetics import (
    AffineCoilFieldProvider,
    MagnetostaticStatus,
    MovingMagnetState,
    PointDipoleMagneticFieldProvider,
    VACUUM_PERMEABILITY_SI,
)
from phydrax.phoresis import (
    HydrodynamicPhoreticSolver,
    magnetophoretic_force_from_provider,
)


@pytest.mark.strict_jax
def test_magnetophoretic_force_from_affine_coil_provider() -> None:
    dtype = jnp.float64
    b0 = jnp.asarray(((0.05, -0.02, 0.03),), dtype=dtype)
    g0 = jnp.asarray(
        (((1.2, 0.4, -0.3), (0.4, -0.5, 0.2), (-0.3, 0.2, -0.7)),), dtype=dtype
    )
    provider = AffineCoilFieldProvider(
        b0,
        g0,
        jnp.asarray((0.01, -0.01, 0.0), dtype=dtype),
        position_bounds=(
            jnp.full((3,), -0.5, dtype=dtype),
            jnp.full((3,), 0.5, dtype=dtype),
        ),
        calibration_id="phoresis-affine",
    )
    currents = jnp.asarray((2.5,), dtype=dtype)
    volume_m3 = 4.0e-15
    chi_contrast = 0.8

    # Batch of particles (N, 3)
    positions = jnp.asarray(
        ((0.02, 0.01, -0.03), (-0.04, 0.03, 0.02), (0.0, 0.0, 0.05)), dtype=dtype
    )
    forces, sample = magnetophoretic_force_from_provider(
        provider, positions, currents, volume_m3, chi_contrast
    )

    def energy_density_sum(pts: Array) -> Array:
        b_vals = provider.evaluate(pts, currents).field_t
        return jnp.sum(b_vals * b_vals) / (2.0 * VACUUM_PERMEABILITY_SI)

    expected = volume_m3 * chi_contrast * jax.grad(energy_density_sum)(positions)
    assert forces.shape == (3, 3)
    assert bool(jnp.all(sample.status_bits == jnp.asarray(0, dtype=jnp.uint32)))
    np.testing.assert_allclose(forces, expected, rtol=1.0e-13, atol=1.0e-22)

    # Single particle (3,) preserves rank-1 shape (3,)
    single_force, single_sample = magnetophoretic_force_from_provider(
        provider, positions[0], currents, volume_m3, chi_contrast
    )
    assert single_force.shape == (3,)
    assert single_sample.field_t.shape == (1, 3)
    np.testing.assert_allclose(single_force, forces[0], rtol=1.0e-14, atol=1.0e-24)

    # Diamagnetic contrast (delta_chi < 0) reverses direction
    diamag_forces, _ = magnetophoretic_force_from_provider(
        provider, positions, currents, volume_m3, -chi_contrast
    )
    np.testing.assert_allclose(diamag_forces, -forces, rtol=1.0e-14, atol=1.0e-24)


@pytest.mark.strict_jax
def test_magnetophoretic_force_from_point_dipole_provider_and_singularity() -> None:
    dtype = jnp.float64
    moment = jnp.asarray((0.0, 0.0, 1.5), dtype=dtype)
    provider = PointDipoleMagneticFieldProvider(moment, minimum_radius_m=0.005)
    source = MovingMagnetState(
        jnp.asarray((0.0, 0.0, 0.0), dtype=dtype),
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
    )
    volume_m3 = 1.0e-15
    chi_contrast = 1.2

    # Analytic on-axis dipole force:
    # B_z(z) = (mu0 / (2 pi)) m / z^3 -> |B|^2 / (2 mu0) = mu0 m^2 / (8 pi^2 z^6)
    # d/dz (|B|^2 / (2 mu0)) = -3 mu0 m^2 / (4 pi^2 z^7) (attracts toward origin!)
    z_dist = 0.04
    pos_axis = jnp.asarray(((0.0, 0.0, z_dist), (0.03, 0.02, 0.04)), dtype=dtype)
    forces, sample = magnetophoretic_force_from_provider(
        provider, pos_axis, source, volume_m3, chi_contrast
    )

    analytic_fz = (
        volume_m3
        * chi_contrast
        * (-3.0 * VACUUM_PERMEABILITY_SI * (1.5**2))
        / (4.0 * (np.pi**2) * (z_dist**7))
    )
    np.testing.assert_allclose(
        forces[0],
        jnp.asarray((0.0, 0.0, analytic_fz), dtype=dtype),
        rtol=1.0e-12,
        atol=1.0e-22,
    )

    def dipole_energy_sum(pts: Array) -> Array:
        b_vals = provider.evaluate(pts, source).field_t
        return jnp.sum(b_vals * b_vals) / (2.0 * VACUUM_PERMEABILITY_SI)

    expected = volume_m3 * chi_contrast * jax.grad(dipole_energy_sum)(pos_axis)
    np.testing.assert_allclose(forces, expected, rtol=1.0e-12, atol=1.0e-22)
    assert bool(jnp.all(sample.status_bits == jnp.asarray(0, dtype=jnp.uint32)))

    # Inside exclusion radius reports SINGULAR_NEAR_FIELD status bit
    near_pos = jnp.asarray(((0.0, 0.0, 0.002),), dtype=dtype)
    _, near_sample = magnetophoretic_force_from_provider(
        provider, near_pos, source, volume_m3, chi_contrast
    )
    assert bool(
        (
            near_sample.status_bits[0]
            & jnp.asarray(int(MagnetostaticStatus.SINGULAR_NEAR_FIELD), dtype=jnp.uint32)
        )
        != jnp.asarray(0, dtype=jnp.uint32)
    )


@pytest.mark.strict_jax
def test_magnetophoretic_force_composes_with_hydrodynamic_phoretic_solver() -> None:
    dtype = jnp.float64
    provider = PointDipoleMagneticFieldProvider(
        jnp.asarray((0.0, 0.0, 2.0), dtype=dtype),
        minimum_radius_m=0.005,
    )
    source_pos = jnp.asarray((0.0, 0.0, 0.0), dtype=dtype)
    source_quat = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)

    radii = jnp.asarray((5.0e-6, 5.0e-6), dtype=dtype)
    volume_m3 = float((4.0 / 3.0) * np.pi * (5.0e-6) ** 3)
    chi_contrast = 0.5
    solver = HydrodynamicPhoreticSolver.create(1.0e-3, radii, 3)

    positions = jnp.asarray(((0.0, 0.0, 0.03), (0.002, 0.0, 0.032)), dtype=dtype)
    fluid = jnp.zeros_like(positions)
    slip = jnp.zeros_like(positions)

    def advance_from_source(src_p: Array) -> Array:
        state = MovingMagnetState(src_p, source_quat)
        forces, _ = magnetophoretic_force_from_provider(
            provider, positions, state, volume_m3, chi_contrast
        )
        step = solver.advance(positions, fluid, slip, forces, 1.0e-2)
        return jnp.sum(step.position_m[:, 2])

    state = MovingMagnetState(source_pos, source_quat)
    forces, sample = magnetophoretic_force_from_provider(
        provider, positions, state, volume_m3, chi_contrast
    )
    step = solver.advance(positions, fluid, slip, forces, 1.0e-2)

    assert bool(jnp.all(sample.status_bits == jnp.asarray(0, dtype=jnp.uint32)))
    assert bool(step.successful)
    assert float(step.force_power_w) > 0.0
    # Paramagnetic particles drift toward the magnet at z = 0
    assert bool(jnp.all(step.position_m[:, 2] < positions[:, 2]))

    # Differentiable end-to-end wrt magnet source position: moving magnet closer (+z)
    # increases attractive -z pull, lowering next particle z => d(sum z_next)/d(z_src) < 0.
    grad_src = jax.grad(advance_from_source)(source_pos)
    assert bool(jnp.all(jnp.isfinite(grad_src)))
    assert float(grad_src[2]) < 0.0
    eps = 1.0e-6
    ez = jnp.asarray((0.0, 0.0, eps), dtype=dtype)
    fd_z = (
        advance_from_source(source_pos + ez) - advance_from_source(source_pos - ez)
    ) / (2.0 * eps)
    np.testing.assert_allclose(grad_src[2], fd_z, rtol=1.0e-6, atol=1.0e-12)


def test_magnetophoretic_force_from_provider_contracts() -> None:
    provider = PointDipoleMagneticFieldProvider((0.0, 0.0, 1.0), minimum_radius_m=0.01)
    state = MovingMagnetState((0.0, 0.0, 0.0))
    pts = jnp.asarray(((0.0, 0.0, 0.05),), dtype=jnp.float64)

    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        magnetophoretic_force_from_provider("not-a-provider", pts, state, 1.0e-15, 0.5)
    with pytest.raises(ValueError, match="particle_volume_m3"):
        magnetophoretic_force_from_provider(provider, pts, state, 0.0, 0.5)
    with pytest.raises(ValueError, match="susceptibility_contrast"):
        magnetophoretic_force_from_provider(provider, pts, state, 1.0e-15, float("nan"))
