#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _periodic_problem(count: Any = 16, *, smooth_epsilon: Any = 0.0) -> Any:
    grid = phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(count, periodic=True),),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]]))
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, axis, args: args["speed"] * state,
        lambda left, right, axis, args: jnp.full(left.shape[:-1], jnp.abs(args["speed"])),
        system_id="differentiable-advection",
    )
    problem = phx.equations.ConservationProblemIR(
        "differentiable-advection",
        "state",
        system,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.RusanovFluxPlan(smooth_epsilon=smooth_epsilon),
        differentiability=(
            phx.BranchDifferentiationPolicy.SMOOTH_SURROGATE
            if smooth_epsilon
            else phx.BranchDifferentiationPolicy.BRANCHWISE
        ),
    )
    return phx.equations.compile_conservation_problem(
        problem, discretization, method
    ), grid


def test_state_jvp_matches_centered_directional_difference() -> None:
    compiled, grid = _periodic_problem()
    x = grid.structured_axes[0].interval_centers
    state = jnp.sin(2.0 * jnp.pi * x)[..., None]
    tangent = jnp.cos(4.0 * jnp.pi * x)[..., None]
    args = {"speed": jnp.asarray(0.7)}
    _, jvp = jax.jvp(lambda value: compiled(0.0, value, args), (state,), (tangent,))
    epsilon = 1e-5
    finite_difference = (
        compiled(0.0, state + epsilon * tangent, args)
        - compiled(0.0, state - epsilon * tangent, args)
    ) / (2.0 * epsilon)

    np.testing.assert_allclose(jvp, finite_difference, rtol=2e-9, atol=2e-9)


def test_smooth_wave_speed_has_finite_parameter_gradient() -> None:
    compiled, grid = _periodic_problem(smooth_epsilon=1e-3)
    state = jnp.sin(2.0 * jnp.pi * grid.structured_axes[0].interval_centers)[..., None]

    gradient = jax.grad(
        lambda speed: jnp.sum(compiled(0.0, state, {"speed": speed}) ** 2)
    )(jnp.asarray(0.0))

    assert jnp.isfinite(gradient)
    assert (
        compiled.method.differentiability
        is phx.BranchDifferentiationPolicy.SMOOTH_SURROGATE
    )


def test_boundary_control_gradient_flows_through_exterior_state() -> None:
    grid = phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(10),), axis_names=("x",)
    ).prepare(jnp.asarray([[0.0], [1.0]]))
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="boundary-control",
    )
    controlled = phx.discretization.PrescribedStateBoundary(
        lambda time, interior, coordinates, normal, args: args["inflow"],
        boundary_id="controlled-inflow",
    )
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        controlled, phx.discretization.ExtrapolationBoundary()
    )
    problem = phx.equations.ConservationProblemIR(
        "boundary-control",
        "state",
        system,
        phx.discretization.FiniteVolumeBoundarySet(("x",), (pair,)),
    )
    compiled = phx.equations.compile_conservation_problem(
        problem,
        discretization,
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.RusanovFluxPlan(),
        ),
    )
    state = jnp.zeros(discretization.state_shape)

    gradient = jax.grad(
        lambda inflow: jnp.sum(
            discretization.cell_volumes[..., None]
            # ty: ignore[invalid-argument-type]
            * compiled(0.0, state, {"inflow": inflow})
        )
    )(jnp.asarray(0.4))

    np.testing.assert_allclose(gradient, 1.0, rtol=1e-12)


def test_mapped_cell_volume_is_differentiable_at_fixed_topology() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4),
            phx.discretization.UniformCellAxisSpec(3),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    reference = phx.discretization.FiniteVolumePlan(grid).prepare()

    def total_volume(scale: Any) -> Any:
        geometry = phx.discretization.evaluate_mapped_finite_volume_geometry(
            reference,
            lambda point: jnp.stack((scale * point[0], point[1])),
        )
        return jnp.sum(geometry[2])

    value, tangent = jax.jvp(total_volume, (jnp.asarray(1.3),), (jnp.asarray(1.0),))

    np.testing.assert_allclose(value, 1.3, rtol=1e-12)
    np.testing.assert_allclose(tangent, 1.0, rtol=1e-12)


def test_hard_limiter_reports_frozen_decision_semantics() -> None:
    reconstruction = phx.discretization.MUSCLReconstruction(
        phx.discretization.SuperbeeLimiter()
    )
    assert (
        reconstruction.differentiability
        is phx.BranchDifferentiationPolicy.FROZEN_DECISION
    )


def test_branch_policy_owners_reject_members_outside_their_subset() -> None:
    policy = phx.BranchDifferentiationPolicy
    with pytest.raises(ValueError, match="FiniteVolumeMethodPlan supports"):
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.RusanovFluxPlan(),
            differentiability=policy.FROZEN_DECISION,
        )
    with pytest.raises(ValueError, match="ExplicitStabilizationPlan supports"):
        phx.discretization.ExplicitStabilizationPlan(
            0.1, differentiability=policy.BRANCHWISE
        )
    with pytest.raises(ValueError, match="EntropyFilterPlan supports"):
        phx.equations.fem.EntropyFilterPlan(differentiability=policy.SMOOTH)
    with pytest.raises(TypeError, match="BranchDifferentiationPolicy"):
        # ty: ignore[invalid-argument-type]
        phx.discretization.PseudospectralMethodPlan(differentiability="branchwise")


def test_explicit_stabilization_policy_selects_sensor_derivative() -> None:
    values = jnp.asarray((0.0, 1.0, 0.0, 1.0))
    measure = jnp.ones((4,))

    def sensor_gradient(differentiability: Any) -> Any:
        plan = phx.discretization.ExplicitStabilizationPlan(
            0.25, differentiability=differentiability, periodic=True
        )
        return jax.grad(
            lambda sensor: jnp.sum(plan.apply(values, sensor, measure=measure) ** 2)
        )(jnp.full((4,), 0.5))

    frozen = sensor_gradient(phx.BranchDifferentiationPolicy.FROZEN_DECISION)
    smooth = sensor_gradient(phx.BranchDifferentiationPolicy.SMOOTH)
    np.testing.assert_allclose(frozen, 0.0)
    assert jnp.all(jnp.abs(smooth) > 0.0)


def test_smooth_van_albada_differentiates_across_sign_change() -> None:
    smooth = phx.discretization.SmoothVanAlbadaLimiter(epsilon=1.0e-4)
    clipped = phx.discretization.VanAlbadaLimiter()

    assert smooth.differentiability is phx.BranchDifferentiationPolicy.SMOOTH
    assert clipped.differentiability is phx.BranchDifferentiationPolicy.FROZEN_DECISION
    assert (
        phx.discretization.MUSCLReconstruction(smooth).differentiability
        is phx.BranchDifferentiationPolicy.SMOOTH
    )
    assert (
        phx.discretization.MUSCLReconstruction(clipped).differentiability
        is phx.BranchDifferentiationPolicy.FROZEN_DECISION
    )

    backward = jnp.asarray((1.0, 0.0, -0.8, 0.5))
    forward = jnp.asarray((-0.5, 0.4, 0.3, 0.7))
    tangent_b = jnp.asarray((0.3, -0.2, 0.4, -0.1))
    tangent_f = jnp.asarray((-0.2, 0.5, -0.3, 0.2))

    _, jvp_val = jax.jvp(
        lambda b, f: smooth.limit(b, f),
        (backward, forward),
        (tangent_b, tangent_f),
    )
    eps = 1.0e-6
    fd_val = (
        smooth.limit(backward + eps * tangent_b, forward + eps * tangent_f)
        - smooth.limit(backward - eps * tangent_b, forward - eps * tangent_f)
    ) / (2.0 * eps)
    np.testing.assert_allclose(jvp_val, fd_val, rtol=1e-7, atol=1e-7)

    grad_b, grad_f = jax.grad(
        lambda b, f: 0.5 * jnp.sum(smooth.limit(b, f) ** 2), argnums=(0, 1)
    )(backward, forward)
    assert jnp.all(jnp.isfinite(grad_b))
    assert jnp.all(jnp.isfinite(grad_f))


def _polar_pole_vertices(nr: int, nt: int) -> jax.Array:
    r = jnp.linspace(0.0, 1.0, nr + 1)
    theta = jnp.linspace(0.0, 0.5 * jnp.pi, nt + 1)
    rr, tt = jnp.meshgrid(r, theta, indexing="ij")
    return jnp.stack((rr * jnp.cos(tt), rr * jnp.sin(tt)), axis=-1)


def test_degenerate_pole_face_preserves_freestream_and_differentiates() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("r", "theta"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 0.5 * jnp.pi]]))
    reference = phx.discretization.FiniteVolumePlan(grid).prepare()

    def polar_map(point: jax.Array) -> jax.Array:
        return jnp.stack(
            (point[0] * jnp.cos(point[1]), point[0] * jnp.sin(point[1])), axis=-1
        )

    with pytest.raises(RuntimeError, match="finite positive measure"):
        phx.discretization.MappedFiniteVolumePlan(
            reference, polar_map, mapping_id="polar-pole-reject"
        ).prepare()

    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.05, 0.08), 2
    )
    ref_ns = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref_ns, polar_map, mapping_id="polar-pole", allow_degenerate_faces=True
    ).prepare()
    np.testing.assert_allclose(mapped.face_measures[0][0, :], 0.0, atol=1e-15)
    assert jnp.all(mapped.cell_volumes > 0.0)

    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(("r", "theta"), (pair, pair))
    uniform = system.primitive_to_conserved(
        jnp.broadcast_to(jnp.asarray((1.1, 0.3, -0.2, 1.4)), mapped.state_shape)
    )
    perturbation = jnp.sin(
        2.0 * mapped.cell_centers[..., 0] + 1.5 * mapped.cell_centers[..., 1]
    )
    nonuniform = system.primitive_to_conserved(
        jnp.stack(
            (
                1.1 + 0.05 * perturbation,
                0.3 + 0.04 * perturbation,
                -0.2 - 0.03 * perturbation,
                1.4 + 0.06 * perturbation,
            ),
            axis=-1,
        )
    )
    vertices = _polar_pole_vertices(4, 4)

    schemes: tuple[phx.discretization.ViscousGradientScheme, ...] = (
        "cell-averaged",
        "diamond",
        "thin-layer",
    )
    for solver in (
        phx.discretization.HLLCFluxPlan(),
        phx.discretization.RoeFluxPlan(),
    ):
        for scheme in schemes:
            method = phx.discretization.FiniteVolumeMethodPlan(
                phx.discretization.PiecewiseConstantReconstruction(),
                solver,
                viscous=phx.discretization.ViscousFluxPlan(scheme),
            )
            problem = phx.equations.ConservationProblemIR(
                "polar-pole-ns", "state", system, boundaries
            )
            compiled = phx.equations.compile_conservation_problem(problem, mapped, method)
            dynamics = compiled.dynamics
            assert isinstance(dynamics, phx.discretization.PreparedFiniteVolumeDynamics)
            residual_uniform = compiled(jnp.asarray(0.0), uniform)
            np.testing.assert_allclose(residual_uniform, 0.0, atol=1e-12)

            state_grad = jax.grad(
                lambda u: 0.5 * jnp.sum(dynamics(jnp.asarray(0.0), u) ** 2)
            )(nonuniform)
            assert jnp.all(jnp.isfinite(state_grad))

            vertex_grad = jax.grad(
                lambda v: (
                    0.5
                    * jnp.sum(
                        dynamics.with_discretization(mapped.with_vertices(v))(
                            jnp.asarray(0.0), nonuniform
                        )
                        ** 2
                    )
                )
            )(vertices)
            assert jnp.all(jnp.isfinite(vertex_grad))


def test_mapped_vertex_shape_sensitivity_matches_finite_differences() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(5, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.04, 0.06), 2
    )
    reference = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()

    def warp(point: jax.Array) -> jax.Array:
        return jnp.stack(
            (
                point[0] + 0.08 * jnp.sin(jnp.pi * point[1]),
                point[1] + 0.06 * jnp.sin(jnp.pi * point[0]),
            ),
            axis=-1,
        )

    mapped = phx.discretization.MappedFiniteVolumePlan(
        reference, warp, mapping_id="shape-ad-warp"
    ).prepare()
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(("x", "y"), (pair, pair))
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.MUSCLReconstruction(
            phx.discretization.SmoothVanAlbadaLimiter(epsilon=1.0e-4)
        ),
        phx.discretization.HLLCFluxPlan(),
        viscous=phx.discretization.ViscousFluxPlan("diamond"),
    )
    problem = phx.equations.ConservationProblemIR(
        "shape-ad-ns", "state", system, boundaries
    )
    compiled = phx.equations.compile_conservation_problem(problem, mapped, method)
    dynamics = compiled.dynamics
    assert isinstance(dynamics, phx.discretization.PreparedFiniteVolumeDynamics)

    cx = mapped.cell_centers[..., 0]
    cy = mapped.cell_centers[..., 1]
    state = system.primitive_to_conserved(
        jnp.stack(
            (
                1.0 + 0.08 * jnp.sin(jnp.pi * cx) * jnp.cos(jnp.pi * cy),
                0.4 + 0.05 * cy,
                -0.2 + 0.04 * cx,
                1.2 + 0.07 * jnp.cos(jnp.pi * cx),
            ),
            axis=-1,
        )
    )
    vertices = mapped.mapped_vertices
    vx_norm = jnp.linspace(0.0, 1.0, vertices.shape[0])[:, None]
    vy_norm = jnp.linspace(0.0, 1.0, vertices.shape[1])[None, :]
    tangent = jnp.stack(
        (
            0.2 * jnp.sin(jnp.pi * vx_norm) * jnp.sin(jnp.pi * vy_norm),
            -0.15 * jnp.sin(jnp.pi * vx_norm) * jnp.sin(2.0 * jnp.pi * vy_norm),
        ),
        axis=-1,
    )

    @jax.jit
    def objective(verts: jax.Array) -> jax.Array:
        updated = dynamics.with_discretization(mapped.with_vertices(verts))
        residual = updated(jnp.asarray(0.0), state)
        return 0.5 * jnp.sum(residual * residual)

    _, jvp_tangent = jax.jvp(objective, (vertices,), (tangent,))
    grad_vertices = jax.grad(objective)(vertices)
    eps = 1.0e-6
    fd_tangent = (
        objective(vertices + eps * tangent) - objective(vertices - eps * tangent)
    ) / (2.0 * eps)

    np.testing.assert_allclose(jvp_tangent, fd_tangent, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        jnp.sum(grad_vertices * tangent), fd_tangent, rtol=1e-6, atol=1e-7
    )

    # Incompatible discretization shape is refused by with_discretization.
    other_grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    other_disc = phx.discretization.FiniteVolumePlan(
        other_grid, component_names=system.component_names
    ).prepare()
    with pytest.raises(ValueError, match="preserve cell_shape"):
        dynamics.with_discretization(other_disc)


@pytest.mark.strict_jax
def test_mapped_with_vertices_updates_measures_spaces_and_differentiates_strict_jax() -> (
    None
):
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
    ref = phx.discretization.FiniteVolumePlan(grid).prepare()
    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref,
        lambda point: jnp.stack((point[0] + 0.1 * point[1], point[1]), axis=-1),
        mapping_id="scale-spaces-and-measures",
    ).prepare()

    scaled = mapped.with_vertices(mapped.mapped_vertices * 2.0)
    np.testing.assert_allclose(scaled.cell_volumes, 4.0 * mapped.cell_volumes, rtol=1e-12)
    np.testing.assert_allclose(
        scaled.measures[0].weights, 4.0 * mapped.measures[0].weights, rtol=1e-12
    )
    np.testing.assert_allclose(
        scaled.measures[0].total_mass, 4.0 * mapped.measures[0].total_mass, rtol=1e-12
    )
    np.testing.assert_allclose(
        scaled.measures[1].weights, 2.0 * mapped.measures[1].weights, rtol=1e-12
    )
    np.testing.assert_allclose(
        scaled.measures[1].total_mass, 2.0 * mapped.measures[1].total_mass, rtol=1e-12
    )
    cell_vec = jnp.ones(mapped.state_shape, dtype=jnp.float64)
    face_vec = jnp.ones(mapped.face_layouts[0].shape + (1,), dtype=jnp.float64)
    np.testing.assert_allclose(
        scaled.cell_space.vector_space.inner(cell_vec, cell_vec),
        4.0 * mapped.cell_space.vector_space.inner(cell_vec, cell_vec),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        scaled.face_spaces[0].vector_space.inner(face_vec, face_vec),
        2.0 * mapped.face_spaces[0].vector_space.inner(face_vec, face_vec),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        scaled.field_spaces[0].vector_space.inner(cell_vec, cell_vec),
        scaled.cell_space.vector_space.inner(cell_vec, cell_vec),
        rtol=1e-12,
    )

    # Differentiate cell_space inner product and measure total_mass wrt scale factor.
    def scaled_inner(factor: jax.Array) -> jax.Array:
        updated = mapped.with_vertices(mapped.mapped_vertices * factor)
        return updated.cell_space.vector_space.inner(cell_vec, cell_vec)

    val, deriv = jax.jvp(
        scaled_inner,
        (jnp.asarray(2.0, dtype=jnp.float64),),
        (jnp.asarray(1.0, dtype=jnp.float64),),
    )
    np.testing.assert_allclose(val, 4.0, rtol=1e-12)
    np.testing.assert_allclose(deriv, 4.0, rtol=1e-12)

    # float32 vertices preserve strict_jax compliance cleanly.
    f32_verts = (mapped.mapped_vertices * 1.5).astype(jnp.float32)
    f32_mapped = mapped.with_vertices(f32_verts)
    assert f32_mapped.cell_volumes.dtype == jnp.float32
    assert f32_mapped.measures[0].weights.dtype == jnp.float32
    np.testing.assert_allclose(
        f32_mapped.measures[0].total_mass, 2.25, rtol=1e-6, atol=1e-6
    )
