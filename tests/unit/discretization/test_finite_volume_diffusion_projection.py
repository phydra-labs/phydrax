#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _grid(count: Any = 24, *, periodic: Any = True) -> Any:
    return phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(count, periodic=periodic),),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]]))


def test_harmonic_face_interpolation_resolves_discontinuous_material_interface() -> None:
    grid = _grid(4, periodic=False)
    values = jnp.asarray([1.0, 1.0, 9.0, 9.0])
    interpolation = phx.discretization.FaceCoefficientPlan(grid, kind="harmonic")
    faces = interpolation.interpolate(values, "x")

    np.testing.assert_allclose(faces[2], 1.8, rtol=1e-12)
    np.testing.assert_allclose(faces[jnp.asarray([0, -1])], [1.0, 9.0])


def test_compressible_viscous_flux_vanishes_for_constant_primitive_state() -> None:
    grid = _grid(12, periodic=True)
    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, 0.2)
    )
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    primitive = jnp.tile(jnp.asarray([1.0, 0.3, 1.2]), (12, 1))
    state = system.primitive_to_conserved(primitive)
    viscous = phx.discretization.ViscousFluxPlan()
    halo = phx.discretization.FiniteVolumeHaloPlan(
        discretization,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
    ).prepare()

    # ty: ignore[invalid-argument-type]
    fluxes = viscous.face_fluxes(system, 0.0, state, discretization, halo)
    # ty: ignore[invalid-argument-type]
    residual = viscous.residual(system, 0.0, state, discretization, halo)

    np.testing.assert_allclose(fluxes[0], 0.0, atol=1e-13)
    np.testing.assert_allclose(residual, 0.0, atol=1e-13)


def test_compiled_finite_volume_linearization_matches_direct_jvp() -> None:
    grid = _grid(20, periodic=True)
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="linearization-transport",
    )
    problem = phx.equations.ConservationProblemIR(
        "linearization",
        "state",
        system,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.RusanovFluxPlan(),
    )
    compiled = phx.equations.compile_conservation_problem(problem, discretization, method)
    x = grid.structured_axes[0].interval_centers
    state = jnp.sin(2.0 * jnp.pi * x)[..., None]
    tangent = jnp.cos(4.0 * jnp.pi * x)[..., None]
    # ty: ignore[invalid-argument-type, invalid-assignment]
    _, linearized, _ = compiled.linearize(0.0, state)
    # ty: ignore[invalid-argument-type]
    _, expected = jax.jvp(lambda value: compiled(0.0, value), (state,), (tangent,))

    np.testing.assert_allclose(linearized(tangent), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
def test_uniform_harmonic_preserves_previous_formula() -> None:
    for periodic in (False, True):
        grid = _grid(4, periodic=periodic)
        values = jnp.asarray([1.0, 3.0, 7.0, 0.0], dtype=jnp.float64)
        faces = phx.discretization.FaceCoefficientPlan(grid).interpolate(values, "x")
        left = jnp.roll(values, 1) if periodic else values[:-1]
        right = values if periodic else values[1:]
        expected = 2 * left * right / (left + right)
        np.testing.assert_allclose(
            faces if periodic else faces[1:-1], expected, rtol=1e-12
        )
        assert np.all(np.isfinite(faces))


def test_viscous_gradient_scheme_selection_and_plan_id() -> None:
    default = phx.discretization.ViscousFluxPlan()
    cell_avg = phx.discretization.ViscousFluxPlan("cell-averaged")
    diamond = phx.discretization.ViscousFluxPlan("diamond")
    thin_layer = phx.discretization.ViscousFluxPlan("thin-layer")

    assert default.gradient_scheme == "cell-averaged"
    assert default.plan_id == cell_avg.plan_id
    assert len({cell_avg.plan_id, diamond.plan_id, thin_layer.plan_id}) == 3

    with pytest.raises(ValueError, match="gradient_scheme"):
        # ty: ignore[invalid-argument-type]
        phx.discretization.ViscousFluxPlan("invalid-scheme")


def test_diamond_viscous_recovers_exact_linear_flux_on_skewed_2d_and_3d_grids() -> None:
    mu = 0.08
    kappa = 0.15
    # 2D skewed + stretched non-orthogonal quad grid
    grid_2d = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(5, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    system_2d = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(mu, kappa), 2
    )
    ref_2d = phx.discretization.FiniteVolumePlan(
        grid_2d, component_names=system_2d.component_names
    ).prepare()

    def skewed_2d(point: jax.Array) -> jax.Array:
        xi, eta = point[0], point[1]
        return jnp.stack(
            (
                xi + 0.25 * eta + 0.1 * xi * xi + 0.06 * xi * eta,
                eta + 0.2 * xi + 0.08 * eta * eta,
            ),
            axis=-1,
        )

    mapped_2d = phx.discretization.MappedFiniteVolumePlan(
        ref_2d, skewed_2d, mapping_id="skewed-2d"
    ).prepare()
    grad_p_2d = jnp.asarray((0.3, -0.2))

    def linear_conduction_2d(coords: jax.Array) -> jax.Array:
        pressure = 2.0 + jnp.sum(coords * grad_p_2d, axis=-1)
        zeros = jnp.zeros_like(pressure)
        primitive = jnp.stack((jnp.ones_like(pressure), zeros, zeros, pressure), axis=-1)
        return system_2d.primitive_to_conserved(primitive)

    bc_2d = phx.discretization.PrescribedStateBoundary(
        lambda time, interior, coordinates, normal, args: (
            2.0 * linear_conduction_2d(coordinates) - interior
        ),
        boundary_id="exact-linear-2d",
    )
    pair_2d = phx.discretization.FiniteVolumeBoundaryPair(bc_2d, bc_2d)
    boundaries_2d = phx.discretization.FiniteVolumeBoundarySet(
        ("x", "y"), (pair_2d, pair_2d)
    )
    halo_2d = phx.discretization.FiniteVolumeHaloPlan(
        mapped_2d,
        phx.discretization.PiecewiseConstantReconstruction(),
        boundaries_2d,
    ).prepare()
    viscous = phx.discretization.ViscousFluxPlan("diamond")
    state_2d = linear_conduction_2d(mapped_2d.cell_centers)
    fluxes_2d = viscous.face_fluxes(
        system_2d, jnp.asarray(0.0), state_2d, mapped_2d, halo_2d
    )
    residual_2d = viscous.residual(
        system_2d, jnp.asarray(0.0), state_2d, mapped_2d, halo_2d
    )
    expected_heat_vec_2d = (kappa / system_2d.material.gas_constant) * grad_p_2d
    for axis in range(2):
        normals_2d = (
            mapped_2d.face_area_vectors[axis] / mapped_2d.face_measures[axis][..., None]
        )
        expected_normal_energy = jnp.sum(normals_2d * expected_heat_vec_2d, axis=-1)
        np.testing.assert_allclose(
            fluxes_2d[axis][..., -1], expected_normal_energy, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(fluxes_2d[axis][..., :-1], 0.0, atol=1e-12)
    np.testing.assert_allclose(residual_2d, 0.0, atol=1e-11)

    # 2D linear shear momentum flux check (exact momentum gradient on skewed mesh)
    shear_rate = 0.4

    def linear_shear_2d(coords: jax.Array) -> jax.Array:
        u = shear_rate * coords[..., 1]
        v = jnp.zeros_like(u)
        ones = jnp.ones_like(u)
        return system_2d.primitive_to_conserved(
            jnp.stack((ones, u, v, 2.0 * ones), axis=-1)
        )

    bc_shear = phx.discretization.PrescribedStateBoundary(
        lambda time, interior, coordinates, normal, args: (
            2.0 * linear_shear_2d(coordinates) - interior
        ),
        boundary_id="exact-shear-2d",
    )
    pair_shear = phx.discretization.FiniteVolumeBoundaryPair(bc_shear, bc_shear)
    halo_shear = phx.discretization.FiniteVolumeHaloPlan(
        mapped_2d,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet(("x", "y"), (pair_shear, pair_shear)),
    ).prepare()
    fluxes_shear = viscous.face_fluxes(
        system_2d,
        jnp.asarray(0.0),
        linear_shear_2d(mapped_2d.cell_centers),
        mapped_2d,
        halo_shear,
    )
    # Stress tensor has tau_xy = tau_yx = mu * shear_rate, diagonal = 0.
    for axis in range(2):
        normals = (
            mapped_2d.face_area_vectors[axis] / mapped_2d.face_measures[axis][..., None]
        )
        np.testing.assert_allclose(
            fluxes_shear[axis][..., 1],
            mu * shear_rate * normals[..., 1],
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            fluxes_shear[axis][..., 2],
            mu * shear_rate * normals[..., 0],
            rtol=1e-11,
            atol=1e-11,
        )

    # 3D skewed + stretched hex grid exact linear conduction
    grid_3d = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
        ),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    system_3d = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(mu, kappa), 3
    )
    ref_3d = phx.discretization.FiniteVolumePlan(
        grid_3d, component_names=system_3d.component_names
    ).prepare()

    def skewed_3d(point: jax.Array) -> jax.Array:
        xi, eta, zeta = point[0], point[1], point[2]
        return jnp.stack(
            (
                xi + 0.15 * eta + 0.1 * zeta + 0.05 * xi * xi,
                eta + 0.12 * zeta + 0.06 * eta * eta,
                zeta + 0.1 * xi + 0.04 * xi * eta,
            ),
            axis=-1,
        )

    mapped_3d = phx.discretization.MappedFiniteVolumePlan(
        ref_3d, skewed_3d, mapping_id="skewed-3d"
    ).prepare()
    grad_p_3d = jnp.asarray((0.25, -0.15, 0.2))

    def linear_conduction_3d(coords: jax.Array) -> jax.Array:
        pressure = 2.5 + jnp.sum(coords * grad_p_3d, axis=-1)
        zeros = jnp.zeros_like(pressure)
        primitive = jnp.stack(
            (jnp.ones_like(pressure), zeros, zeros, zeros, pressure), axis=-1
        )
        return system_3d.primitive_to_conserved(primitive)

    bc_3d = phx.discretization.PrescribedStateBoundary(
        lambda time, interior, coordinates, normal, args: (
            2.0 * linear_conduction_3d(coordinates) - interior
        ),
        boundary_id="exact-linear-3d",
    )
    pair_3d = phx.discretization.FiniteVolumeBoundaryPair(bc_3d, bc_3d)
    halo_3d = phx.discretization.FiniteVolumeHaloPlan(
        mapped_3d,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet(
            ("x", "y", "z"), (pair_3d, pair_3d, pair_3d)
        ),
    ).prepare()
    state_3d = linear_conduction_3d(mapped_3d.cell_centers)
    fluxes_3d = viscous.face_fluxes(
        system_3d, jnp.asarray(0.0), state_3d, mapped_3d, halo_3d
    )
    residual_3d = viscous.residual(
        system_3d, jnp.asarray(0.0), state_3d, mapped_3d, halo_3d
    )
    expected_heat_vec_3d = (kappa / system_3d.material.gas_constant) * grad_p_3d
    for axis in range(3):
        normals_3d = (
            mapped_3d.face_area_vectors[axis] / mapped_3d.face_measures[axis][..., None]
        )
        expected_normal_energy = jnp.sum(normals_3d * expected_heat_vec_3d, axis=-1)
        np.testing.assert_allclose(
            fluxes_3d[axis][..., -1], expected_normal_energy, rtol=1e-11, atol=1e-11
        )
    np.testing.assert_allclose(residual_3d, 0.0, atol=1e-11)


def test_diamond_viscous_damps_2d_odd_even_checkerboard() -> None:
    nx, ny = 8, 6
    kappa = 0.2
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(nx, periodic=True),
            phx.discretization.UniformCellAxisSpec(ny, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, kappa), 2
    )
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    halo = phx.discretization.FiniteVolumeHaloPlan(
        discretization,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y")),
    ).prepare()

    ii, jj = jnp.meshgrid(jnp.arange(nx), jnp.arange(ny), indexing="ij")
    checkerboard = jnp.where((ii + jj) % 2 == 0, 1.0, -1.0)
    amplitude = 0.05
    pressure = 1.5 + amplitude * checkerboard
    zeros = jnp.zeros_like(pressure)
    state = system.primitive_to_conserved(
        jnp.stack((jnp.ones_like(pressure), zeros, zeros, pressure), axis=-1)
    )

    cell_avg_res = phx.discretization.ViscousFluxPlan("cell-averaged").residual(
        system, jnp.asarray(0.0), state, discretization, halo
    )
    diamond_res = phx.discretization.ViscousFluxPlan("diamond").residual(
        system, jnp.asarray(0.0), state, discretization, halo
    )

    # Cell-averaged central gradient is blind to odd-even checkerboard modes.
    np.testing.assert_allclose(cell_avg_res, 0.0, atol=1e-13)
    # Diamond scheme yields exact 2D discrete Laplacian damping on energy.
    dx = 1.0 / nx
    dy = 1.0 / ny
    expected_energy_res = (
        -(4.0 * kappa / system.material.gas_constant)
        * (1.0 / (dx * dx) + 1.0 / (dy * dy))
        * amplitude
        * checkerboard
    )
    np.testing.assert_allclose(
        diamond_res[..., -1], expected_energy_res, rtol=1e-11, atol=1e-11
    )
    assert jnp.all(diamond_res[..., -1] * checkerboard < 0.0)


def test_thin_layer_viscous_has_exact_5pt_2d_and_7pt_3d_stencil() -> None:
    viscous = phx.discretization.ViscousFluxPlan("thin-layer")

    # 2D 5-point stencil check via Jacobian of center cell (2, 2)
    grid_2d = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(5, periodic=True),
            phx.discretization.UniformCellAxisSpec(5, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    system_2d = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, 0.2), 2
    )
    disc_2d = phx.discretization.FiniteVolumePlan(
        grid_2d, component_names=system_2d.component_names
    ).prepare()
    halo_2d = phx.discretization.FiniteVolumeHaloPlan(
        disc_2d,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y")),
    ).prepare()
    x2 = disc_2d.cell_centers[..., 0]
    y2 = disc_2d.cell_centers[..., 1]
    state_2d = system_2d.primitive_to_conserved(
        jnp.stack(
            (
                1.0 + 0.1 * jnp.sin(2.0 * jnp.pi * x2),
                0.3 + 0.1 * jnp.cos(2.0 * jnp.pi * y2),
                -0.2 + 0.1 * jnp.sin(2.0 * jnp.pi * x2 * y2),
                1.2 + 0.1 * jnp.cos(2.0 * jnp.pi * (x2 + y2)),
            ),
            axis=-1,
        )
    )
    jac_2d = jax.jacrev(
        lambda u: viscous.residual(system_2d, jnp.asarray(0.0), u, disc_2d, halo_2d)[2, 2]
    )(state_2d)
    # Non-zero only on (2,2), (1,2), (3,2), (2,1), (2,3)
    stencil_2d = {(2, 2), (1, 2), (3, 2), (2, 1), (2, 3)}
    for i in range(5):
        for j in range(5):
            block = jac_2d[:, i, j, :]
            if (i, j) in stencil_2d:
                assert float(jnp.max(jnp.abs(block))) > 1e-6
            else:
                np.testing.assert_allclose(block, 0.0, atol=0.0)

    # 3D 7-point stencil check via Jacobian of center cell (2, 2, 2)
    grid_3d = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(5, periodic=True),
            phx.discretization.UniformCellAxisSpec(5, periodic=True),
            phx.discretization.UniformCellAxisSpec(5, periodic=True),
        ),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    system_3d = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, 0.2), 3
    )
    disc_3d = phx.discretization.FiniteVolumePlan(
        grid_3d, component_names=system_3d.component_names
    ).prepare()
    halo_3d = phx.discretization.FiniteVolumeHaloPlan(
        disc_3d,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y", "z")),
    ).prepare()
    c3 = disc_3d.cell_centers
    state_3d = system_3d.primitive_to_conserved(
        jnp.stack(
            (
                1.0 + 0.05 * jnp.sin(2.0 * jnp.pi * c3[..., 0]),
                0.2 + 0.05 * jnp.cos(2.0 * jnp.pi * c3[..., 1]),
                -0.1 + 0.05 * jnp.sin(2.0 * jnp.pi * c3[..., 2]),
                0.15 + 0.05 * jnp.cos(2.0 * jnp.pi * c3[..., 0]),
                1.3 + 0.05 * jnp.sin(2.0 * jnp.pi * (c3[..., 1] + c3[..., 2])),
            ),
            axis=-1,
        )
    )
    jac_3d = jax.jacrev(
        lambda u: viscous.residual(system_3d, jnp.asarray(0.0), u, disc_3d, halo_3d)[
            2, 2, 2
        ]
    )(state_3d)
    stencil_3d = {
        (2, 2, 2),
        (1, 2, 2),
        (3, 2, 2),
        (2, 1, 2),
        (2, 3, 2),
        (2, 2, 1),
        (2, 2, 3),
    }
    for i in range(5):
        for j in range(5):
            for k in range(5):
                block = jac_3d[:, i, j, k, :]
                if (i, j, k) in stencil_3d:
                    assert float(jnp.max(jnp.abs(block))) > 1e-6
                else:
                    np.testing.assert_allclose(block, 0.0, atol=0.0)


def test_spalart_allmaras_diamond_and_thin_layer_with_wall_boundary() -> None:
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("N2",),
        (phx.equations.ChemicalPhaseKind.GAS,),
        jnp.asarray((0.0289647,)),
        ("N",),
        jnp.asarray(((2,),), dtype=jnp.int32),
        jnp.asarray((0,), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray(((2.5 * r_gas,),)),
        jnp.asarray((0.0,)),
        reference_temperature=300.0,
        minimum_temperature=100.0,
        maximum_temperature=3000.0,
    )
    model = phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(schema, calorics),
        phx.equations.ZeroResidualHelmholtzTerm(schema),
    )
    base_ns = phx.equations.HomogeneousMixtureCompressibleNavierStokesSystem(
        model, phx.equations.ConstantTransport(1.8e-5, 0.026), 2
    )
    sa_system = phx.equations.SpalartAllmarasCompressibleSystem(base_ns)

    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
            phx.discretization.UniformCellAxisSpec(5, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 0.5]]))
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=sa_system.component_names
    ).prepare()
    wall_bc = phx.applications.compressible_flow.SpalartAllmarasWallBoundary(
        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.zeros((2,)))
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(
        ("x", "y"),
        (
            None,
            phx.discretization.FiniteVolumeBoundaryPair(
                wall_bc, phx.discretization.ExtrapolationBoundary()
            ),
        ),
    )
    y = discretization.cell_centers[..., 1]
    x = discretization.cell_centers[..., 0]
    rho = jnp.full_like(y, 1.2)
    u = 50.0 * (y / 0.5) * (1.0 + 0.05 * jnp.sin(2.0 * jnp.pi * x))
    v = jnp.zeros_like(y)
    temperature = jnp.full_like(y, 300.0)
    nu_tilde = 3.0 * (1.8e-5 / 1.2) * (y / 0.5)
    state = sa_system.primitive_to_conserved(
        jnp.stack((rho, u, v, temperature, nu_tilde), axis=-1)
    )
    sa_args = phx.equations.SpalartAllmarasArguments(y)

    schemes: tuple[phx.discretization.ViscousGradientScheme, ...] = (
        "diamond",
        "thin-layer",
    )
    for scheme in schemes:
        viscous_plan = phx.discretization.ViscousFluxPlan(scheme)
        method = phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.HLLCFluxPlan(),
            viscous=viscous_plan,
        )
        problem = phx.equations.ConservationProblemIR(
            "sa-wall-test", "state", sa_system, boundaries
        )
        compiled = phx.equations.compile_conservation_problem(
            problem, discretization, method
        )
        dynamics = compiled.dynamics
        assert isinstance(dynamics, phx.discretization.PreparedFiniteVolumeDynamics)

        @jax.jit
        def _eval(
            s: jax.Array, a: phx.equations.SpalartAllmarasArguments
        ) -> tuple[jax.Array, tuple[jax.Array, ...], jax.Array]:
            visc = viscous_plan.evaluate(
                sa_system, jnp.asarray(0.0), s, discretization, dynamics.halo, a
            )
            res = dynamics(jnp.asarray(0.0), s, a)
            return res, visc.face_fluxes, visc.successful

        residual, visc_fluxes, successful = _eval(state, sa_args)
        assert bool(successful)
        assert jnp.all(jnp.isfinite(residual))
        assert float(jnp.max(jnp.abs(residual[..., -1]))) > 0.0
        # Adiabatic wall has zero heat flux and zero momentum normal transport at wall face y=0;
        # tangential shear stress on the wall is purely molecular (mu_t == 0 since nu_tilde_face == 0).
        wall_flux = visc_fluxes[1][:, 0, :]
        # Wall energy flux for adiabatic no-slip wall (u=0, q_n=0) is zero.
        np.testing.assert_allclose(wall_flux[:, 3], 0.0, atol=1e-10)
        # Wall x-momentum flux equals molecular shear mu * (u_0 - (-u_0)) / (2 * y_0) = mu * u_0 / y_0.
        expected_tau_wall = 1.8e-5 * u[:, 0] / y[:, 0]
        np.testing.assert_allclose(
            wall_flux[:, 1], expected_tau_wall, rtol=1e-10, atol=1e-10
        )


def test_diamond_and_thin_layer_support_3d_favre_les_with_cell_filter_scale() -> None:
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("N2",),
        (phx.equations.ChemicalPhaseKind.GAS,),
        jnp.asarray((0.0289647,)),
        ("N",),
        jnp.asarray(((2,),), dtype=jnp.int32),
        jnp.asarray((0,), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray(((2.5 * r_gas,),)),
        jnp.asarray((0.0,)),
        reference_temperature=300.0,
        minimum_temperature=100.0,
        maximum_temperature=3000.0,
    )
    model = phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(schema, calorics),
        phx.equations.ZeroResidualHelmholtzTerm(schema),
    )
    resolved_filter = phx.equations.ResolvedLESFilter(
        "fv-cell-volume",
        family="implicit-grid-volume",
        axis_names=("x", "y", "z"),
        topology="tensor-product",
        boundary_class="periodic",
        scale_rule="volume-equivalent",
        commutation_status="unmodeled",
        repeated_filter_semantics="unmodeled",
    )
    provenance = phx.equations.LESParameterProvenance(
        resolved_filter,
        "fv-3d-favre-les",
        "variable-density-smooth-region",
        source_kind="user",
        evidence_ids=(),
    )
    algebraic = phx.equations.SmagorinskyLESPlan(0.16).prepare(provenance)
    cell_widths = jnp.broadcast_to(jnp.asarray((0.25, 0.25, 0.25)), (3, 3, 3, 3))
    favre = phx.equations.PreparedFavreLESModel(
        algebraic,
        phx.equations.LESFilterScale(cell_widths),
        phx.equations.FavreLESFieldContract(schema.schema_id, schema.species_names),
        0.85,
        (("N2", 0.7),),
        0.5,
    )
    system = phx.equations.HomogeneousMixtureCompressibleNavierStokesSystem(
        model, phx.equations.ConstantTransport(1.8e-5, 0.026), 3, favre_les=favre
    )
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(3, periodic=True),
            phx.discretization.UniformCellAxisSpec(3, periodic=True),
            phx.discretization.UniformCellAxisSpec(3, periodic=True),
        ),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray([[0.0, 0.0, 0.0], [0.75, 0.75, 0.75]]))
    disc = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    halo = phx.discretization.FiniteVolumeHaloPlan(
        disc,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y", "z")),
    ).prepare()
    c = disc.cell_centers
    state = system.primitive_to_conserved(
        jnp.stack(
            (
                jnp.full((3, 3, 3), 1.2),
                10.0 * jnp.sin(2.0 * jnp.pi * c[..., 1] / 0.75),
                5.0 * jnp.cos(2.0 * jnp.pi * c[..., 2] / 0.75),
                3.0 * jnp.sin(2.0 * jnp.pi * c[..., 0] / 0.75),
                300.0 + 10.0 * jnp.sin(2.0 * jnp.pi * c[..., 0] / 0.75),
            ),
            axis=-1,
        )
    )
    schemes: tuple[phx.discretization.ViscousGradientScheme, ...] = (
        "diamond",
        "thin-layer",
    )
    for scheme in schemes:
        viscous = phx.discretization.ViscousFluxPlan(scheme)
        eval_fn = jax.jit(
            lambda s, _v=viscous: _v.evaluate(system, jnp.asarray(0.0), s, disc, halo)
        )
        result = eval_fn(state)
        assert bool(result.successful)
        assert bool(result.finite)
        assert all(jnp.all(jnp.isfinite(flux)) for flux in result.face_fluxes)


def test_spalart_allmaras_slip_and_reflective_symmetry_preserve_wall_distance() -> None:
    from phydrax.discretization.finite_volume._viscous import _interpolate_face_args

    wall_distance = jnp.broadcast_to(jnp.asarray((0.3, 0.4, 0.5, 0.6)), (3, 4))
    sa_args = phx.equations.SpalartAllmarasArguments(wall_distance)
    symmetry_pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.SlipWallBoundary(),
        phx.discretization.ReflectiveBoundary(),
    )
    sym_faces = _interpolate_face_args(sa_args, 1, False, symmetry_pair)
    np.testing.assert_allclose(sym_faces.wall_distance[:, 0], 0.3, rtol=1e-14)
    np.testing.assert_allclose(sym_faces.wall_distance[:, -1], 0.6, rtol=1e-14)

    noslip_pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.applications.compressible_flow.SpalartAllmarasWallBoundary(
            phx.discretization.NoSlipAdiabaticWallBoundary(jnp.zeros((2,)))
        ),
        phx.discretization.NoSlipIsothermalWallBoundary(jnp.zeros((2,)), 300.0),
    )
    noslip_faces = _interpolate_face_args(sa_args, 1, False, noslip_pair)
    np.testing.assert_allclose(noslip_faces.wall_distance[:, 0], 1e-12, rtol=1e-14)
    np.testing.assert_allclose(noslip_faces.wall_distance[:, -1], 1e-12, rtol=1e-14)


def test_mapped_periodic_viscous_face_distances_use_physical_geometry() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, 0.1), 2
    )
    ref = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    seams = (
        phx.discretization.MappedPeriodicSeamPlan(0, jnp.eye(2), jnp.asarray((3.0, 0.0))),
        phx.discretization.MappedPeriodicSeamPlan(1, jnp.eye(2), jnp.asarray((0.0, 2.0))),
    )
    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref,
        lambda point: jnp.stack((3.0 * point[0], 2.0 * point[1]), axis=-1),
        mapping_id="scaled-periodic-viscous",
        periodic_seams=seams,
    ).prepare()
    viscous = phx.discretization.ViscousFluxPlan("cell-averaged")
    dist_x = viscous._face_distances(mapped, 0)
    dist_y = viscous._face_distances(mapped, 1)
    np.testing.assert_allclose(dist_x, 3.0 / 4.0, rtol=1e-12)
    np.testing.assert_allclose(dist_y, 2.0 / 4.0, rtol=1e-12)


def test_unstructured_viscous_refuses_non_cell_averaged_schemes() -> None:
    vertices = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, 0.1), 2
    )
    disc = phx.discretization.UnstructuredFiniteVolumePlan(
        vertices,
        quadrilaterals=np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        component_names=system.component_names,
    ).prepare()
    state = system.primitive_to_conserved(jnp.asarray(((1.0, 0.0, 0.0, 1.0),)))
    schemes: tuple[phx.discretization.ViscousGradientScheme, ...] = (
        "diamond",
        "thin-layer",
    )
    for scheme in schemes:
        viscous = phx.discretization.ViscousFluxPlan(scheme)
        with pytest.raises(ValueError, match="cell-averaged"):
            viscous.unstructured_conserved_gradient(system, state, disc)
        with pytest.raises(ValueError, match="cell-averaged"):
            viscous.evaluate_unstructured(system, jnp.asarray(0.0), state, disc)
        with pytest.raises(ValueError, match="cell-averaged"):
            viscous.unstructured_stability_report(system, state, disc)
