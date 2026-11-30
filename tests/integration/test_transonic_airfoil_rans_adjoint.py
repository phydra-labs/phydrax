"""End-to-end acceptance gate: stretched 2D transonic SA-RANS primal + discrete adjoint."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import phydrax as phx
from phydrax.applications.compressible_flow import (
    AirfoilOGridPlan,
    AirfoilSectionPlan,
    CompressibleAerodynamicReference,
    CompressibleSurfaceObservationPlan,
    CompressibleSurfacePatchPlan,
    CompressibleUpdateRelaxationPlan,
    EquationScalingPlan,
    kulfan_cst_coordinates,
    SpalartAllmarasFreestreamPlan,
    SpalartAllmarasWallBoundary,
    SteadyCompressibleFVPlan,
)
from phydrax.discretization.finite_volume import (
    FarFieldBoundary,
    FiniteVolumeBoundaryPair,
    FiniteVolumeBoundarySet,
    FiniteVolumeMethodPlan,
    HLLCFluxPlan,
    MUSCLReconstruction,
    NoSlipAdiabaticWallBoundary,
    PreparedFiniteVolumeDynamics,
    SmoothVanAlbadaLimiter,
    ViscousFluxPlan,
)
from phydrax.equations import (
    ChemicalPhaseKind,
    ChemicalSpeciesSchema,
    ConstantTransport,
    HomogeneousHelmholtzPlan,
    HomogeneousMixtureCompressibleNavierStokesSystem,
    IdealGasReferenceHelmholtzTerm,
    PolynomialSpeciesThermodynamicsPlan,
    SpalartAllmarasArguments,
    SpalartAllmarasCompressibleSystem,
    SpalartAllmarasNegativePlan,
    UNIVERSAL_GAS_CONSTANT,
    ZeroResidualHelmholtzTerm,
)
from phydrax.meshing import GeometricStretchingPlan
from phydrax.nonlinear import NonlinearTermination


def _air_sa_system(*, dynamic_viscosity: float) -> SpalartAllmarasCompressibleSystem:
    schema = ChemicalSpeciesSchema.from_unique_species(
        ("air",),
        (ChemicalPhaseKind.GAS,),
        jnp.asarray((0.02897,), dtype=jnp.float64),
        ("air",),
        jnp.asarray(((1,),), dtype=jnp.int32),
        jnp.asarray((0,), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    calorics = PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray((2.5 * UNIVERSAL_GAS_CONSTANT,), dtype=jnp.float64),
        jnp.asarray((2.5 * UNIVERSAL_GAS_CONSTANT * 300.0,), dtype=jnp.float64),
        reference_temperature=300.0,
        minimum_temperature=50.0,
        maximum_temperature=3000.0,
    )
    thermodynamics = HomogeneousHelmholtzPlan(
        IdealGasReferenceHelmholtzTerm(schema, calorics),
        ZeroResidualHelmholtzTerm(schema),
    )
    gamma = 1.4
    r_specific = UNIVERSAL_GAS_CONSTANT / 0.02897
    cp = gamma * r_specific / (gamma - 1.0)
    prandtl = 0.72
    conductivity = dynamic_viscosity * cp / prandtl
    base = HomogeneousMixtureCompressibleNavierStokesSystem(
        thermodynamics,
        ConstantTransport(dynamic_viscosity, conductivity),
        2,
    )
    return SpalartAllmarasCompressibleSystem(
        base, SpalartAllmarasNegativePlan(variant="sa-negative-noft2")
    )


def _freestream_primitive(
    system: SpalartAllmarasCompressibleSystem,
    mach: float,
    angle_rad: jax.Array,
    *,
    density: float = 1.0,
    temperature: float = 300.0,
    sa_ratio: float = 3.0,
) -> jax.Array:
    r_specific = UNIVERSAL_GAS_CONSTANT / 0.02897
    sound_speed = float(np.sqrt(1.4 * r_specific * temperature))
    speed = mach * sound_speed
    u = speed * jnp.cos(angle_rad)
    v = speed * jnp.sin(angle_rad)
    gas_prim = jnp.stack(
        (
            jnp.asarray(density, dtype=jnp.float64),
            u,
            v,
            jnp.asarray(temperature, dtype=jnp.float64),
        )
    )
    return SpalartAllmarasFreestreamPlan(sa_ratio).primitive(system, gas_prim)


def _aerodynamic_basis(angle_rad: jax.Array) -> jax.Array:
    c = jnp.cos(angle_rad)
    s = jnp.sin(angle_rad)
    # Row 0 = drag direction (freestream), Row 1 = lift direction (normal to freestream).
    return jnp.stack((jnp.stack((c, s)), jnp.stack((-s, c))), axis=0)


def _build_airfoil_case(
    upper_weights: jax.Array,
    lower_weights: jax.Array,
    *,
    mach: float = 0.72,
    reynolds: float = 2.0e3,
    circumferential_cells: int = 24,
    radial_cells: int = 10,
    farfield_radius: float = 10.0,
    first_wall_spacing: float = 1.5e-2,
) -> dict[str, Any]:
    r_specific = UNIVERSAL_GAS_CONSTANT / 0.02897
    temperature = 300.0
    density = 1.0
    sound_speed = float(np.sqrt(1.4 * r_specific * temperature))
    speed = mach * sound_speed
    mu = density * speed * 1.0 / reynolds
    system = _air_sa_system(dynamic_viscosity=mu)

    coords = kulfan_cst_coordinates(
        upper_weights, lower_weights, count=circumferential_cells
    )
    section = AirfoilSectionPlan(coords)
    stretching = GeometricStretchingPlan(radial_cells, first_wall_spacing, length=1.0)
    grid_plan = AirfoilOGridPlan(
        section,
        circumferential_cells,
        radial_cells,
        farfield_radius,
        radial_distribution=stretching,
        blending="orthogonal-blend",
    )
    prepared_grid = grid_plan.prepare(system.component_names)

    def farfield_target(
        time: jax.Array,
        interior_primitive: jax.Array,
        coordinates: jax.Array,
        outward_normal: jax.Array,
        args: Any,
    ) -> jax.Array:
        del time, interior_primitive, coordinates, outward_normal
        angle = args.transport_args
        return _freestream_primitive(system, mach, angle)

    wall_bc = SpalartAllmarasWallBoundary(
        NoSlipAdiabaticWallBoundary(jnp.zeros((2,), dtype=jnp.float64))
    )
    farfield_bc = FarFieldBoundary(farfield_target, boundary_id="transonic-farfield")
    boundaries = FiniteVolumeBoundarySet(
        ("surface", "normal"),
        (None, FiniteVolumeBoundaryPair(wall_bc, farfield_bc)),
    )
    method = FiniteVolumeMethodPlan(
        MUSCLReconstruction(
            SmoothVanAlbadaLimiter(epsilon=1.0e-5),
            spacing_mode="index",
            variable_space="primitive",
        ),
        HLLCFluxPlan(),
        viscous=ViscousFluxPlan(gradient_scheme="diamond"),
        differentiability=phx.BranchDifferentiationPolicy.SMOOTH,
    )
    dynamics = PreparedFiniteVolumeDynamics(
        system, prepared_grid.discretization, method, boundaries
    )
    alpha0 = jnp.asarray(np.deg2rad(2.0), dtype=jnp.float64)
    u_inf_prim = _freestream_primitive(system, mach, alpha0)
    u_inf = system.primitive_to_conserved(u_inf_prim)
    scaling = EquationScalingPlan.for_compressible_reference(system, u_inf)
    steady_plan = SteadyCompressibleFVPlan(
        dynamics,
        line_axis=1,
        scaling=scaling,
        relaxation=CompressibleUpdateRelaxationPlan(
            max_density_fraction=0.2,
            max_pressure_fraction=0.2,
            max_turbulence_fraction=0.5,
            per_cell_turbulence=True,
        ),
        initial_cfl=2.0,
        minimum_cfl=1.0e-3,
        maximum_cfl=1.0e8,
        growth_limit=2.5,
        rejection_shrink=0.5,
        gmres_restart=40,
        gmres_max_steps=40,
        gmres_relative_tolerance=1.0e-2,
        probing_stencil="star-1",
        adjoint_probing_stencil="diamond-2",
        line_method="cyclic-reduction",
    )
    p_inf = float(np.asarray(system.pressure(u_inf)))
    reference = CompressibleAerodynamicReference(
        p_inf,
        density,
        speed,
        1.0,
        1.0,
        jnp.asarray((0.25, 0.0), dtype=jnp.float64),
        _aerodynamic_basis(alpha0),
    )
    surface_plan = CompressibleSurfaceObservationPlan(
        dynamics,
        (CompressibleSurfacePatchPlan(1, "lower", name="airfoil"),),
        reference,
    )
    initial_state = jnp.broadcast_to(u_inf, prepared_grid.discretization.state_shape)
    return {
        "system": system,
        "mach": mach,
        "prepared_grid": prepared_grid,
        "dynamics": dynamics,
        "steady_plan": steady_plan,
        "surface_plan": surface_plan,
        "initial_state": initial_state,
        "alpha0": alpha0,
        "lower_weights": lower_weights,
        "count": circumferential_cells,
    }


def test_transonic_airfoil_sa_rans_steady_and_exact_discrete_adjoint() -> None:
    upper_w0 = jnp.asarray((0.18, 0.22, 0.16), dtype=jnp.float64)
    lower_w0 = jnp.asarray((-0.18, -0.22, -0.16), dtype=jnp.float64)
    case = _build_airfoil_case(upper_w0, lower_w0)
    prepared_grid = case["prepared_grid"]
    steady_plan: SteadyCompressibleFVPlan = case["steady_plan"]
    dynamics: PreparedFiniteVolumeDynamics = case["dynamics"]
    surface_plan: CompressibleSurfaceObservationPlan = case["surface_plan"]
    alpha0: jax.Array = case["alpha0"]
    args0 = SpalartAllmarasArguments(prepared_grid.wall_distance, alpha0)

    termination = NonlinearTermination(
        absolute_residual=1.0e-12,
        relative_residual=1.0e-11,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=60,
    )
    result = steady_plan.solve(case["initial_state"], args0, termination=termination)
    assert bool(result.successful), (
        f"Steady transonic SA-RANS solve failed: status={int(result.nonlinear.status)}, "
        f"norm={float(result.nonlinear.diagnostics.final_residual_norm):.3e}"
    )
    assert bool(jnp.all(case["system"].admissible(result.state)))

    obs0 = surface_plan.evaluate(0.0, result.state, args0)
    assert bool(obs0.successful)
    assert bool(jnp.all(jnp.isfinite(obs0.force_balance_defect)))
    cd0, cl0 = float(obs0.force_coefficients[0]), float(obs0.force_coefficients[1])
    assert np.isfinite(cd0) and cd0 > 0.0
    assert np.isfinite(cl0) and cl0 > 0.0

    # Exact discrete adjoint wrt (angle_of_attack, CST upper_weights) via implicit_root_output.
    def residual_and_loads(
        physical_state: jax.Array,
        params: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        angle, upper_weights = params
        coords = kulfan_cst_coordinates(upper_weights, lower_w0, count=case["count"])
        disc, wall_dist = prepared_grid.with_coordinates(coords)
        dyn = dynamics.with_discretization(disc)
        runtime_args = SpalartAllmarasArguments(wall_dist, angle)
        rate = dyn(
            jnp.asarray(0.0, dtype=physical_state.dtype), physical_state, runtime_args
        )
        ref = eqx.tree_at(
            lambda r: r.aerodynamic_basis,
            surface_plan.reference,
            _aerodynamic_basis(angle),
        )
        obs_plan = eqx.tree_at(
            lambda p: (p.dynamics, p.reference),
            surface_plan,
            (dyn, ref),
        )
        loads = obs_plan.evaluate(0.0, physical_state, runtime_args).force_coefficients
        return rate, loads

    def attached_loads(params: tuple[jax.Array, jax.Array]) -> jax.Array:
        _, loads = steady_plan.attach_implicit_observables(
            result,
            params,
            obs0.force_coefficients,
            residual_and_output=residual_and_loads,
            args=args0,
            adjoint_restart=80,
            adjoint_max_steps=400,
            adjoint_tolerance=1.0e-10,
        )
        return loads

    # Reverse-mode adjoint Jacobian d(C_D, C_L) / d(alpha, upper_weights) via single VJP setup.
    _, pullback = jax.vjp(attached_loads, (alpha0, upper_w0))
    ((d_cd_d_alpha, d_cd_d_w),) = pullback(jnp.asarray((1.0, 0.0), dtype=jnp.float64))
    ((d_cl_d_alpha, d_cl_d_w),) = pullback(jnp.asarray((0.0, 1.0), dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(d_cd_d_alpha)))
    assert np.all(np.isfinite(np.asarray(d_cl_d_alpha)))
    assert np.all(np.isfinite(np.asarray(d_cd_d_w)))
    assert np.all(np.isfinite(np.asarray(d_cl_d_w)))

    # Independent central finite differences by re-converging steady states from result.state.
    plan_pert_base = SteadyCompressibleFVPlan(
        dynamics,
        line_axis=1,
        scaling=steady_plan.scaling,
        relaxation=steady_plan.relaxation,
        initial_cfl=20.0,
        minimum_cfl=1.0e-3,
        maximum_cfl=1.0e9,
        growth_limit=4.0,
        rejection_shrink=0.5,
        gmres_restart=60,
        gmres_max_steps=60,
        gmres_relative_tolerance=1.0e-3,
        probing_stencil="star-1",
        adjoint_probing_stencil="diamond-2",
        line_method="cyclic-reduction",
    )

    @eqx.filter_jit
    def _solve_perturbed(
        angle_arr: jax.Array, upper_w_val: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        coords = kulfan_cst_coordinates(upper_w_val, lower_w0, count=case["count"])
        disc, wall_dist = prepared_grid.with_coordinates(coords)
        plan_pert = plan_pert_base.with_discretization(disc)
        r_args = SpalartAllmarasArguments(wall_dist, angle_arr)
        solved = plan_pert.solve(
            result.state,
            r_args,
            termination=NonlinearTermination(
                absolute_residual=1.0e-9,
                relative_residual=1.0e-8,
                absolute_step=0.0,
                relative_step=0.0,
                maximum_steps=25,
            ),
        )
        _, loads = residual_and_loads(solved.state, (angle_arr, upper_w_val))
        return (
            solved.successful,
            solved.nonlinear.status,
            solved.nonlinear.diagnostics.final_residual_norm,
            loads,
        )

    def converged_loads_at(angle_val: float, upper_w_val: jax.Array) -> np.ndarray:
        ok, status, norm, loads = _solve_perturbed(
            jnp.asarray(angle_val, dtype=jnp.float64), upper_w_val
        )
        assert bool(ok), (
            f"Perturbed solve failed: status={int(status)}, norm={float(norm):.3e}"
        )
        return np.asarray(loads)

    eps_alpha = 1.0e-5
    loads_ap = converged_loads_at(float(alpha0) + eps_alpha, upper_w0)
    loads_am = converged_loads_at(float(alpha0) - eps_alpha, upper_w0)
    fd_alpha = (loads_ap - loads_am) / (2.0 * eps_alpha)
    np.testing.assert_allclose(float(d_cd_d_alpha), fd_alpha[0], rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(float(d_cl_d_alpha), fd_alpha[1], rtol=1.0e-5, atol=1.0e-6)

    eps_w = 1.0e-5
    step_w = jnp.asarray((0.0, eps_w, 0.0), dtype=jnp.float64)
    loads_wp = converged_loads_at(float(alpha0), upper_w0 + step_w)
    loads_wm = converged_loads_at(float(alpha0), upper_w0 - step_w)
    fd_w1 = (loads_wp - loads_wm) / (2.0 * eps_w)
    np.testing.assert_allclose(float(d_cd_d_w[1]), fd_w1[0], rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(float(d_cl_d_w[1]), fd_w1[1], rtol=1.0e-5, atol=1.0e-6)
