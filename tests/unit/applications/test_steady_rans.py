from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.compressible_flow import (
    CompressibleUpdateRelaxationPlan,
    EquationScalingPlan,
    FiniteVolumeLocalCFLMassFactory,
    SteadyCompressibleFVPlan,
)
from phydrax.discretization import (
    FiniteVolumeBoundaryPair,
    FiniteVolumeBoundarySet,
    FiniteVolumeMethodPlan,
    FiniteVolumePlan,
    HLLCFluxPlan,
    PiecewiseConstantReconstruction,
    PreparedFiniteVolumeDynamics,
    TensorGridPlan,
    UniformCellAxisSpec,
    ViscousFluxPlan,
)
from phydrax.equations import (
    ChemicalPhaseKind,
    ChemicalSpeciesSchema,
    CompressibleNavierStokesSystem,
    ConstantTransport,
    EulerSystem,
    HomogeneousHelmholtzPlan,
    HomogeneousMixtureCompressibleNavierStokesSystem,
    IdealGasReferenceHelmholtzTerm,
    PolynomialSpeciesThermodynamicsPlan,
    ScalarConservationSystem,
    SpalartAllmarasCompressibleSystem,
    SpalartAllmarasNegativePlan,
    UNIVERSAL_GAS_CONSTANT,
    ZeroResidualHelmholtzTerm,
)
from phydrax.linalg import ArraySpace
from phydrax.nonlinear import NonlinearTermination, ObservableSettledPolicy


def _make_sa_system(
    dynamic_viscosity: float = 1.5e-5,
) -> SpalartAllmarasCompressibleSystem:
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
    thermo = HomogeneousHelmholtzPlan(
        IdealGasReferenceHelmholtzTerm(schema, calorics),
        ZeroResidualHelmholtzTerm(schema),
    )
    r_spec = UNIVERSAL_GAS_CONSTANT / 0.02897
    cp = 1.4 * r_spec / 0.4
    base = HomogeneousMixtureCompressibleNavierStokesSystem(
        thermo,
        ConstantTransport(dynamic_viscosity, dynamic_viscosity * cp / 0.72),
        2,
    )
    return SpalartAllmarasCompressibleSystem(
        base, SpalartAllmarasNegativePlan(variant="sa-negative-noft2")
    )


def _make_periodic_euler_dynamics(
    *,
    nx: int = 4,
    ny: int = 4,
    capacity: Array | None = None,
    viscous: bool = False,
) -> tuple[PreparedFiniteVolumeDynamics, Array]:
    grid = TensorGridPlan(
        (
            UniformCellAxisSpec(nx, periodic=True),
            UniformCellAxisSpec(ny, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
    system: EulerSystem | CompressibleNavierStokesSystem
    if viscous:
        system = CompressibleNavierStokesSystem(ConstantTransport(0.05, 0.1), 2)
    else:
        system = EulerSystem(2)
    disc = FiniteVolumePlan(grid, component_names=system.component_names).prepare()
    method = FiniteVolumeMethodPlan(
        PiecewiseConstantReconstruction(),
        HLLCFluxPlan(),
        viscous=ViscousFluxPlan(gradient_scheme="thin-layer") if viscous else None,
        differentiability=phx.BranchDifferentiationPolicy.SMOOTH,
    )
    boundaries = FiniteVolumeBoundarySet.periodic(("x", "y"))
    dynamics = PreparedFiniteVolumeDynamics(
        system, disc, method, boundaries, capacity=capacity
    )
    u_ref = system.primitive_to_conserved(
        jnp.asarray((1.2, 2.5, -0.5, 1.0e5), dtype=jnp.float64)
    )
    return dynamics, u_ref


def test_equation_scaling_supports_euler_ns_and_sa_and_rejects_invalid() -> None:
    euler = EulerSystem(2)
    u_euler = euler.primitive_to_conserved(
        jnp.asarray((2.0, 30.0, 40.0, 1.0e5), dtype=jnp.float64)
    )
    euler_scale = EquationScalingPlan.for_compressible_reference(euler, u_euler)
    expected_speed = float(np.hypot(50.0, np.sqrt(1.0e5 / 2.0)))
    np.testing.assert_allclose(
        np.asarray(euler_scale.scales),
        (
            1.0 / 2.0,
            1.0 / (2.0 * expected_speed),
            1.0 / (2.0 * expected_speed),
            1.0 / (2.0 * expected_speed**2),
        ),
        rtol=1.0e-12,
    )

    # Unit-scale covariance: sub-unit speed (no spurious 1.0 m/s floor).
    u_tiny = euler.primitive_to_conserved(
        jnp.asarray((1.0, 0.02, 0.0, 1.0e-4), dtype=jnp.float64)
    )
    tiny_scale = EquationScalingPlan.for_compressible_reference(euler, u_tiny)
    tiny_speed = float(np.hypot(0.02, np.sqrt(1.0e-4)))
    np.testing.assert_allclose(
        float(tiny_scale.scales[1]), 1.0 / tiny_speed, rtol=1.0e-12
    )

    cns = CompressibleNavierStokesSystem(ConstantTransport(1.0e-3, 1.0e-3), 2)
    cns_scale = EquationScalingPlan.for_compressible_reference(cns, u_euler)
    np.testing.assert_allclose(
        np.asarray(cns_scale.scales), np.asarray(euler_scale.scales), rtol=1.0e-12
    )

    sa = _make_sa_system(dynamic_viscosity=1.8e-5)
    u_sa = sa.primitive_to_conserved(
        jnp.asarray((1.2, 200.0, 10.0, 300.0, 5.4e-5), dtype=jnp.float64)
    )
    sa_scale = EquationScalingPlan.for_compressible_reference(sa, u_sa)
    np.testing.assert_allclose(
        float(sa_scale.scales[sa.turbulence_index]), 1.0 / 1.8e-5, rtol=1.0e-12
    )

    # Negative density or unsupported system fails closed.
    with pytest.raises(ValueError):
        EquationScalingPlan.for_compressible_reference(
            euler, jnp.asarray((-1.0, 0.0, 0.0, 1.0e5), dtype=jnp.float64)
        )
    scalar = ScalarConservationSystem(
        1,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="scalar-test",
    )
    with pytest.raises(TypeError):
        EquationScalingPlan.for_compressible_reference(
            scalar, jnp.asarray((1.0,), dtype=jnp.float64)
        )


@pytest.mark.strict_jax
def test_relaxation_plan_damps_sa_at_flight_reynolds_and_supports_euler() -> None:
    # Flight Re ~ 6.5e6: nu_ref ~ 3.8e-5; previously a 1/nu_ref bug disabled damping.
    sa = _make_sa_system(dynamic_viscosity=3.8e-5)
    u_ref = sa.primitive_to_conserved(
        jnp.asarray((1.0, 250.0, 0.0, 300.0, 0.0), dtype=jnp.float64)
    )
    scaling = EquationScalingPlan.for_compressible_reference(sa, u_ref)
    relax = CompressibleUpdateRelaxationPlan(
        max_density_fraction=0.25,
        max_pressure_fraction=0.25,
        max_turbulence_fraction=0.5,
        per_cell_turbulence=True,
    )
    scaled_state = scaling.scale_state(jnp.stack((u_ref, u_ref), axis=0))
    # Request a 10x scaled turbulence jump at cell 0, zero at cell 1.
    scaled_dir = jnp.zeros_like(scaled_state).at[0, sa.turbulence_index].set(10.0)
    damped = relax.apply(sa, scaling, scaled_state, scaled_dir)
    # At wall (scaled_turb == 0), floor is rho/rho_ref == 1.0 -> rel == 10 -> omega == 0.05 -> delta == 0.5.
    np.testing.assert_allclose(float(damped[0, sa.turbulence_index]), 0.5, rtol=1.0e-12)
    np.testing.assert_allclose(float(damped[1, sa.turbulence_index]), 0.0, atol=1.0e-15)

    # EulerSystem mean-flow damping also works (no .density() AttributeError).
    euler = EulerSystem(2)
    u_e = euler.primitive_to_conserved(
        jnp.asarray((1.0, 10.0, 0.0, 1.0e5), dtype=jnp.float64)
    )
    e_scale = EquationScalingPlan.for_compressible_reference(euler, u_e)
    s_state = e_scale.scale_state(u_e[None, :])
    s_dir = jnp.zeros_like(s_state).at[0, 0].set(1.0)  # +100% density jump
    damped_e = relax.apply(euler, e_scale, s_state, s_dir)
    assert float(damped_e[0, 0]) <= 0.25 + 1.0e-12


def test_steady_plan_controls_validation_and_fingerprint_sensitivity() -> None:
    dynamics, _ = _make_periodic_euler_dynamics()
    base = SteadyCompressibleFVPlan(dynamics)
    changed_cfl = SteadyCompressibleFVPlan(dynamics, initial_cfl=5.0)
    changed_gmres = SteadyCompressibleFVPlan(dynamics, gmres_restart=20)
    changed_groups = SteadyCompressibleFVPlan(
        dynamics, group_slices=(slice(0, 3), slice(3, 4))
    )
    assert base.plan_id != changed_cfl.plan_id
    assert base.plan_id != changed_gmres.plan_id
    assert base.plan_id != changed_groups.plan_id

    with pytest.raises(ValueError):
        SteadyCompressibleFVPlan(dynamics, initial_cfl=1.0e-4, minimum_cfl=1.0e-2)
    with pytest.raises(ValueError):
        SteadyCompressibleFVPlan(dynamics, growth_limit=0.5)
    with pytest.raises(ValueError):
        SteadyCompressibleFVPlan(dynamics, rejection_shrink=1.0)
    with pytest.raises(ValueError):
        SteadyCompressibleFVPlan(dynamics, group_slices=(slice(0, 2),))
    with pytest.raises(TypeError):
        SteadyCompressibleFVPlan(dynamics, line_axis=True)
    with pytest.raises(TypeError):
        SteadyCompressibleFVPlan(dynamics, gmres_restart=False)

    other_dyn, _ = _make_periodic_euler_dynamics(nx=6, ny=4)
    with pytest.raises(ValueError):
        SteadyCompressibleFVPlan(dynamics, lhs_dynamics=other_dyn)


def test_local_cfl_mass_factory_honors_capacity_and_viscous_rate() -> None:
    dyn_unit, u_ref = _make_periodic_euler_dynamics(viscous=True)
    dyn_cap, _ = _make_periodic_euler_dynamics(
        capacity=jnp.full((4, 4), 2.0, dtype=jnp.float64), viscous=True
    )
    scaling = EquationScalingPlan.for_compressible_reference(dyn_unit.system, u_ref)
    space = ArraySpace(dyn_unit.discretization.state_shape, dtype=jnp.float64)
    f_unit = FiniteVolumeLocalCFLMassFactory(dyn_unit, scaling, 0.0, space)
    f_cap = FiniteVolumeLocalCFLMassFactory(dyn_cap, scaling, 0.0, space)
    state = jnp.broadcast_to(u_ref, dyn_unit.discretization.state_shape)
    scaled = scaling.scale_state(state)
    op_unit = f_unit(scaled, jnp.zeros_like(scaled), None)
    op_cap = f_cap(scaled, jnp.zeros_like(scaled), None)
    ones = jnp.ones(dyn_unit.discretization.state_shape, dtype=jnp.float64)
    rate_unit = float(op_unit.mv(ones)[0, 0, 0])
    rate_cap = float(op_cap.mv(ones)[0, 0, 0])
    # Effective volume doubles -> inviscid term halves, viscous term quarters -> strictly smaller.
    assert 0.0 < rate_cap < 0.5 * rate_unit

    with pytest.raises(ValueError):
        FiniteVolumeLocalCFLMassFactory(dyn_unit, scaling, 0.0, space, minimum_rate=0.0)


def test_observable_settled_unscales_state_and_adjoint_is_linear_for_tiny_cotangents() -> (
    None
):
    # Build a small damped linear-relaxation steady problem around a parameterized target u_target(p).
    grid = TensorGridPlan(
        (
            UniformCellAxisSpec(4, periodic=True),
            UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
    system = EulerSystem(2)
    disc = FiniteVolumePlan(grid, component_names=system.component_names).prepare()
    u_base = system.primitive_to_conserved(
        jnp.asarray((1.5, 20.0, 0.0, 1.0e5), dtype=jnp.float64)
    )
    method = FiniteVolumeMethodPlan(
        PiecewiseConstantReconstruction(),
        HLLCFluxPlan(),
        differentiability=phx.BranchDifferentiationPolicy.SMOOTH,
    )
    boundaries = FiniteVolumeBoundarySet(
        ("x", "y"),
        (
            None,
            FiniteVolumeBoundaryPair(
                phx.discretization.FarFieldBoundary(
                    lambda t, interior, x, n, args: system.conserved_to_primitive(u_base),
                    boundary_id="lo-ff",
                ),
                phx.discretization.FarFieldBoundary(
                    lambda t, interior, x, n, args: system.conserved_to_primitive(u_base),
                    boundary_id="hi-ff",
                ),
            ),
        ),
    )

    def relaxation_source(t: Array, state: Array, coordinates: Array, args: Any) -> Array:
        del t, coordinates
        target = u_base.at[0].add(args)
        return -500.0 * (state - target)

    dynamics = PreparedFiniteVolumeDynamics(
        system,
        disc,
        method,
        boundaries,
        source=relaxation_source,
        source_id="linear-relax-target",
    )
    scaling = EquationScalingPlan.for_compressible_reference(system, u_base)
    plan = SteadyCompressibleFVPlan(
        dynamics,
        line_axis=1,
        scaling=scaling,
        initial_cfl=10.0,
        growth_limit=4.0,
    )

    # Fault-adequate check: termination tolerances are unreachable in 6 steps, so
    # convergence can succeed ONLY via observable_settled. Because scaled density is ~1.0
    # while physical density is ~1.5, returning NaN when density <= 1.25 proves the
    # callback receives unscaled physical state.
    def physical_density_gate(physical_state: Array, runtime_args: Any) -> Array:
        del runtime_args
        mean_rho = jnp.mean(physical_state[..., 0])
        return jnp.where(
            mean_rho > 1.25,
            jnp.asarray(1.0, dtype=physical_state.dtype),
            jnp.asarray(jnp.nan, dtype=physical_state.dtype),
        )

    state0 = jnp.broadcast_to(u_base.at[0].multiply(1.02), disc.state_shape)
    param0 = jnp.asarray(0.0, dtype=jnp.float64)
    settled = plan.solve(
        state0,
        param0,
        termination=NonlinearTermination(
            absolute_residual=1.0e-30,
            relative_residual=1.0e-30,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=20,
        ),
        observable_settled=ObservableSettledPolicy(
            physical_density_gate,
            window=2,
            tolerance=1.0e-6,
            relative_residual_gate=0.9,
            policy_id="physical-density",
        ),
    )
    assert bool(settled.successful)
    assert float(settled.nonlinear.diagnostics.final_residual_norm) > 1.0e-30

    # Full steady solve to tight residual for exact discrete adjoint check.
    solved = plan.solve(
        state0,
        param0,
        termination=NonlinearTermination(
            absolute_residual=1.0e-12,
            relative_residual=1.0e-11,
            maximum_steps=40,
        ),
    )
    assert bool(solved.successful)
    np.testing.assert_allclose(float(jnp.mean(solved.state[..., 0])), 1.5, rtol=1.0e-8)

    # Confirm VJP linearity for tiny cotangent 1e-13 (would have returned 0.0 when abs_tol=1e-10).
    def residual_and_output(physical_state: Array, param: Array) -> tuple[Array, Array]:
        rate = dynamics(
            jnp.asarray(0.0, dtype=physical_state.dtype), physical_state, param
        )
        return rate, jnp.mean(physical_state[..., 0])

    receipt = jnp.mean(solved.state[..., 0])

    def attached(param: Array) -> Array:
        _, out = plan.attach_implicit_observables(
            solved,
            param,
            receipt,
            residual_and_output=residual_and_output,
            args=param0,
            adjoint_tolerance=1.0e-10,
        )
        return out

    _, pullback = jax.vjp(attached, param0)
    (grad_unit,) = pullback(jnp.asarray(1.0, dtype=jnp.float64))
    (grad_tiny,) = pullback(jnp.asarray(1.0e-13, dtype=jnp.float64))
    assert float(grad_unit) > 0.1
    np.testing.assert_allclose(
        float(grad_tiny), 1.0e-13 * float(grad_unit), rtol=1.0e-7, atol=0.0
    )
