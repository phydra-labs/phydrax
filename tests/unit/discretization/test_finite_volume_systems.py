#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.ein as ein


def _cell_grid(shape: Any, *, periodic: Any = None) -> Any:
    periodic = (False,) * len(shape) if periodic is None else periodic
    return phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformCellAxisSpec(count, periodic=periodic[axis])
            for axis, count in enumerate(shape)
        ),
        axis_names=tuple("xyz"[: len(shape)]),
    ).prepare(jnp.stack((jnp.zeros(len(shape)), jnp.ones(len(shape)))))


def _sine_cell_averages(edges: Any) -> Any:
    widths = edges[1:] - edges[:-1]
    return (jnp.cos(2.0 * jnp.pi * edges[:-1]) - jnp.cos(2.0 * jnp.pi * edges[1:])) / (
        2.0 * jnp.pi * widths
    )


_ALE_SOLVER_TYPES = (
    phx.discretization.RusanovFluxPlan,
    phx.discretization.HLLFluxPlan,
    phx.discretization.HLLCFluxPlan,
    phx.discretization.EinfeldtHLLFluxPlan,
)


def _compile_two_dimensional_system(
    geometry_kind: Any,
    system: Any,
    interface_solver: Any,
    *,
    entropy_pair: Any = None,
) -> Any:
    vertices = np.asarray(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
        )
    )
    if geometry_kind in ("structured", "mapped"):
        grid = _cell_grid((2, 2))
        discretization = phx.discretization.FiniteVolumePlan(
            grid,
            component_names=system.component_names,
        ).prepare()
        if geometry_kind == "mapped":
            discretization = phx.discretization.MappedFiniteVolumePlan(
                discretization,
                lambda point: point,
                mapping_id=f"{geometry_kind}-compile-identity",
            ).prepare()
        pair = phx.discretization.FiniteVolumeBoundaryPair(
            phx.discretization.ExtrapolationBoundary(),
            phx.discretization.ExtrapolationBoundary(),
        )
        boundaries = phx.discretization.FiniteVolumeBoundarySet(
            ("x", "y"),
            (pair, pair),
        )
        method = phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            interface_solver,
        )
    elif geometry_kind == "triangle":
        discretization = phx.discretization.TriangleFiniteVolumePlan(
            vertices,
            np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32),
            component_names=system.component_names,
        ).prepare()
        boundaries = phx.discretization.TriangleFiniteVolumeBoundarySet(
            discretization.boundary_patch_names,
            {
                name: phx.discretization.ExtrapolationBoundary()
                for name in discretization.boundary_patch_names
            },
        )
        method = phx.discretization.TriangleFiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            interface_solver,
        )
    elif geometry_kind == "unstructured":
        discretization = phx.discretization.UnstructuredFiniteVolumePlan(
            vertices,
            quadrilaterals=np.asarray(((0, 1, 2, 3),), dtype=np.int32),
            component_names=system.component_names,
        ).prepare()
        boundaries = phx.discretization.UnstructuredFiniteVolumeBoundarySet(
            discretization.boundary_patch_names,
            {
                name: phx.discretization.ExtrapolationBoundary()
                for name in discretization.boundary_patch_names
            },
        )
        method = phx.discretization.UnstructuredFiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            interface_solver,
        )
    else:
        raise AssertionError(f"Unknown finite-volume geometry kind: {geometry_kind}")
    problem = phx.equations.ConservationProblemIR(
        f"{geometry_kind}-{type(interface_solver).__name__}-compile",
        "state",
        system,
        boundaries,
    )
    return phx.equations.compile_conservation_problem(
        problem,
        discretization,
        method,
        entropy_pair=entropy_pair,
    )


@pytest.mark.parametrize("geometry_kind", ("structured", "mapped"))
def test_entropy_pair_compiles_for_structured_geometry(geometry_kind: Any) -> None:
    system = phx.equations.EulerSystem(2)
    pair = phx.equations.ideal_gas_euler_entropy_pair(system)
    without_pair = _compile_two_dimensional_system(
        geometry_kind,
        system,
        phx.discretization.RusanovFluxPlan(),
    )
    with_pair = _compile_two_dimensional_system(
        geometry_kind,
        system,
        phx.discretization.RusanovFluxPlan(),
        entropy_pair=pair,
    )

    assert with_pair.dynamics.entropy_pair is pair
    assert with_pair.dynamics.dynamics_id != without_pair.dynamics.dynamics_id
    assert with_pair.compilation_id != without_pair.compilation_id


@pytest.mark.parametrize("geometry_kind", ("triangle", "unstructured"))
def test_entropy_pair_rejects_unsupported_finite_volume_geometry(
    geometry_kind: Any,
) -> None:
    system = phx.equations.EulerSystem(2)
    pair = phx.equations.ideal_gas_euler_entropy_pair(system)
    with pytest.raises(ValueError, match="structured and mapped"):
        _compile_two_dimensional_system(
            geometry_kind,
            system,
            phx.discretization.RusanovFluxPlan(),
            entropy_pair=pair,
        )


def _two_dimensional_euler_faces() -> Any:
    system = phx.equations.EulerSystem(2)
    left = system.primitive_to_conserved(
        jnp.asarray(
            (
                (1.0, 0.7, -0.25, 1.1),
                (0.8, -0.35, 0.45, 0.75),
                (1.2, 0.1, 0.6, 1.35),
            )
        )
    )
    right = system.primitive_to_conserved(
        jnp.asarray(
            (
                (0.9, -0.2, 0.3, 0.85),
                (1.05, 0.4, -0.15, 1.2),
                (0.7, -0.5, 0.2, 0.65),
            )
        )
    )
    inverse_sqrt_two = 1.0 / jnp.sqrt(2.0)
    normals = jnp.asarray(
        (
            (1.0, 0.0),
            (0.0, -1.0),
            (inverse_sqrt_two, inverse_sqrt_two),
        )
    )
    return system, left, right, normals


def _galilean_transform(values: Any, velocity_shift: Any) -> Any:
    density = values[..., 0]
    momentum = values[..., 1:-1]
    energy = values[..., -1]
    shifted_momentum = momentum - density[..., None] * velocity_shift
    shifted_energy = (
        energy
        - jnp.sum(momentum * velocity_shift, axis=-1)
        + 0.5 * density * jnp.sum(velocity_shift**2)
    )
    return jnp.concatenate(
        (
            density[..., None],
            shifted_momentum,
            shifted_energy[..., None],
        ),
        axis=-1,
    )


def _rotate_two_dimensional_euler_values_to_global(values: Any, normal: Any) -> Any:
    normal_ = jnp.asarray(normal)
    tangent = jnp.stack((-normal_[1], normal_[0]))
    vector = values[..., 1:2] * normal_ + values[..., 2:3] * tangent
    return jnp.concatenate((values[..., :1], vector, values[..., -1:]), axis=-1)


def _rotated_strong_rarefaction(normal: Any, direction: Any = 1) -> Any:
    system = phx.equations.EulerSystem(2)
    if direction == 1:
        left_primitive = jnp.asarray((1.0, -2.0, 0.7, 0.01))
        right_primitive = jnp.asarray((0.1, 10.0, -0.4, 10.0))
    else:
        left_primitive = jnp.asarray((0.1, -10.0, -0.4, 10.0))
        right_primitive = jnp.asarray((1.0, 2.0, 0.7, 0.01))
    local_left = system.primitive_to_conserved(left_primitive)
    local_right = system.primitive_to_conserved(right_primitive)
    normal_ = jnp.asarray(normal)
    return (
        system,
        local_left,
        local_right,
        _rotate_two_dimensional_euler_values_to_global(local_left, normal_),
        _rotate_two_dimensional_euler_values_to_global(local_right, normal_),
        normal_,
    )


@pytest.mark.parametrize(
    ("normal", "direction"),
    (
        ((0.6, 0.8), 1),
        ((-0.8, 0.6), -1),
    ),
)
def test_einfeldt_normal_bounds_include_rotated_roe_rarefaction_extrema_and_jit(
    normal: Any,
    direction: Any,
) -> None:
    system, local_left, local_right, left, right, normal_ = _rotated_strong_rarefaction(
        normal, direction
    )
    endpoint_lower, endpoint_upper = system.signal_bounds(local_left, local_right, 0)
    _, _, roe_speeds = system.eigensystem(local_left, local_right, 0)
    if direction == 1:
        assert jnp.min(roe_speeds) < endpoint_lower
    else:
        assert jnp.max(roe_speeds) > endpoint_upper

    solver = phx.discretization.EinfeldtHLLFluxPlan()
    axis_result = solver.face_flux(system, local_left, local_right, 0)
    normal_result = solver.normal_face_flux(system, left, right, normal_)
    expected_normal_flux = _rotate_two_dimensional_euler_values_to_global(
        axis_result.normal_flux, normal_
    )
    np.testing.assert_allclose(
        normal_result.normal_flux, expected_normal_flux, rtol=2e-12, atol=2e-12
    )
    np.testing.assert_allclose(normal_result.max_speed, axis_result.max_speed, rtol=2e-12)

    def compiled_normal_flux(left_state: Any, right_state: Any) -> Any:
        result = solver.normal_face_flux(system, left_state, right_state, normal_)
        return result.normal_flux, result.max_speed

    compiled_flux, compiled_speed = jax.jit(compiled_normal_flux)(left, right)
    np.testing.assert_allclose(compiled_flux, normal_result.normal_flux, rtol=2e-12)
    np.testing.assert_allclose(compiled_speed, normal_result.max_speed, rtol=2e-12)


@pytest.mark.parametrize(
    ("normal", "direction", "grid_velocity"),
    (
        ((0.6, 0.8), 1, 15.0),
        ((-0.8, 0.6), -1, -15.0),
    ),
)
def test_einfeldt_ale_normal_bounds_shift_union_of_endpoint_and_roe_extrema(
    normal: Any,
    direction: Any,
    grid_velocity: Any,
) -> None:
    system, local_left, local_right, left, right, normal_ = _rotated_strong_rarefaction(
        normal, direction
    )
    endpoint_lower, endpoint_upper = system.signal_bounds(local_left, local_right, 0)
    _, _, roe_speeds = system.eigensystem(local_left, local_right, 0)
    lower = jnp.minimum(endpoint_lower, jnp.min(roe_speeds)) - grid_velocity
    upper = jnp.maximum(endpoint_upper, jnp.max(roe_speeds)) - grid_velocity
    lower = jnp.minimum(lower, 0.0)
    upper = jnp.maximum(upper, 0.0)
    left_flux = system.physical_flux(local_left, 0) - grid_velocity * local_left
    right_flux = system.physical_flux(local_right, 0) - grid_velocity * local_right
    expected_local_flux = (
        upper * left_flux
        - lower * right_flux
        + lower * upper * (local_right - local_left)
    ) / (upper - lower)
    expected_flux = _rotate_two_dimensional_euler_values_to_global(
        expected_local_flux, normal_
    )

    solver = phx.discretization.EinfeldtHLLFluxPlan()
    result = solver.normal_ale_face_flux(
        system,
        left[None, :],
        right[None, :],
        normal_[None, :],
        jnp.asarray((grid_velocity,)),
    )
    np.testing.assert_allclose(
        result.normal_flux[0], expected_flux, rtol=2e-12, atol=2e-12
    )
    np.testing.assert_allclose(
        result.max_speed[0],
        jnp.maximum(jnp.abs(lower), jnp.abs(upper)),
        rtol=2e-12,
    )

    stationary = solver.normal_face_flux(
        system, left[None, :], right[None, :], normal_[None, :]
    )
    zero_grid = solver.normal_ale_face_flux(
        system,
        left[None, :],
        right[None, :],
        normal_[None, :],
        jnp.zeros((1,)),
    )
    np.testing.assert_array_equal(zero_grid.normal_flux, stationary.normal_flux)
    np.testing.assert_array_equal(zero_grid.max_speed, stationary.max_speed)


def test_einfeldt_normal_fallback_update_is_admissible_for_strong_rarefaction() -> None:
    system, _, _, left, right, normal = _rotated_strong_rarefaction((0.6, 0.8))
    fallback = phx.discretization.FluxPositivityPlan().fallback_flux
    # ty: ignore[missing-attribute]
    result = fallback.normal_face_flux(system, left, right, normal)
    timestep = 0.9 / result.max_speed
    left_physical_flux = system.physical_normal_flux(left, normal)
    right_physical_flux = system.physical_normal_flux(right, normal)
    updated = jnp.stack(
        (
            left - timestep * (result.normal_flux - left_physical_flux),
            right - timestep * (right_physical_flux - result.normal_flux),
        )
    )

    assert jnp.all(system.admissible(updated))


def test_einfeldt_normal_flux_rejects_scalar_systems() -> None:
    system = phx.equations.ScalarConservationSystem(
        2,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="scalar-einfeldt-normal-rejection",
    )
    left = jnp.ones((1, 1))
    right = 2.0 * left
    normal = jnp.asarray(((1.0, 0.0),))
    solver = phx.discretization.EinfeldtHLLFluxPlan()

    with pytest.raises(TypeError, match="Euler-compatible"):
        solver.normal_face_flux(system, left, right, normal)
    with pytest.raises(TypeError, match="Euler-compatible"):
        solver.normal_ale_face_flux(system, left, right, normal, jnp.zeros((1,)))


@pytest.mark.parametrize(
    "geometry_kind",
    ("structured", "mapped", "triangle", "unstructured"),
)
def test_einfeldt_compile_rejects_scalar_and_accepts_euler(geometry_kind: Any) -> None:
    velocity = jnp.asarray((0.4, -0.15))
    scalar = phx.equations.ScalarConservationSystem(
        2,
        lambda state, axis, args: velocity[axis] * state,
        lambda left, right, axis, args: jnp.full(
            left.shape[:-1],
            jnp.abs(velocity[axis]),
            dtype=left.dtype,
        ),
        system_id=f"{geometry_kind}-scalar-einfeldt-compile-rejection",
    )

    with pytest.raises(ValueError, match="Euler-compatible"):
        _compile_two_dimensional_system(
            geometry_kind,
            scalar,
            phx.discretization.EinfeldtHLLFluxPlan(),
        )

    euler = phx.equations.EulerSystem(2)
    compiled = _compile_two_dimensional_system(
        geometry_kind,
        euler,
        phx.discretization.EinfeldtHLLFluxPlan(),
    )
    assert compiled.problem.system is euler
    assert isinstance(
        compiled.method.interface_solver,
        phx.discretization.EinfeldtHLLFluxPlan,
    )


@pytest.mark.parametrize("geometry_kind", ("structured", "mapped", "triangle"))
def test_two_material_vof_rejects_non_unstructured_discretizations(
    geometry_kind: Any,
) -> None:
    eos = phx.equations.TwoMaterialEOSClosure(
        phx.equations.IdealGasMaterial(1.4),
        phx.equations.StiffenedGasMaterial(4.4, 2.0, 1.0),
    )
    system = phx.equations.TwoMaterialVOFSystem(2, eos=eos)

    with pytest.raises(ValueError, match="requires prepared unstructured VOF coupling"):
        _compile_two_dimensional_system(
            geometry_kind,
            system,
            phx.discretization.RusanovFluxPlan(),
        )


@pytest.mark.parametrize("solver_type", _ALE_SOLVER_TYPES)
def test_normal_ale_flux_has_exact_zero_grid_velocity_parity(solver_type: Any) -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    solver = solver_type()

    stationary = solver.normal_face_flux(system, left, right, normals)
    ale = solver.normal_ale_face_flux(
        system, left, right, normals, jnp.zeros(left.shape[:-1])
    )

    np.testing.assert_array_equal(ale.normal_flux, stationary.normal_flux)
    np.testing.assert_array_equal(ale.max_speed, stationary.max_speed)


def test_smoothed_rusanov_ale_flux_has_exact_zero_grid_velocity_parity() -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    solver = phx.discretization.RusanovFluxPlan(smooth_epsilon=0.15)

    stationary = solver.normal_face_flux(system, left, right, normals)
    ale = solver.normal_ale_face_flux(
        system, left, right, normals, jnp.zeros(left.shape[:-1])
    )

    np.testing.assert_array_equal(ale.normal_flux, stationary.normal_flux)
    np.testing.assert_array_equal(ale.max_speed, stationary.max_speed)


@pytest.mark.parametrize("solver_type", _ALE_SOLVER_TYPES)
def test_normal_ale_constant_state_flux_and_relative_signal_bound(
    solver_type: Any,
) -> None:
    system, state, _, normals = _two_dimensional_euler_faces()
    grid_velocity = jnp.asarray((0.25, -0.4, 0.1))
    solver = solver_type()

    result = solver.normal_ale_face_flux(system, state, state, normals, grid_velocity)
    expected_flux = (
        system.physical_normal_flux(state, normals) - grid_velocity[..., None] * state
    )
    lower, upper = system.normal_signal_bounds(state, state, normals)
    expected_speed = jnp.maximum(
        jnp.abs(lower - grid_velocity), jnp.abs(upper - grid_velocity)
    )

    np.testing.assert_allclose(result.normal_flux, expected_flux, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(result.max_speed, expected_speed, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("solver_type", _ALE_SOLVER_TYPES)
def test_normal_ale_flux_is_galilean_covariant_with_moving_grid(solver_type: Any) -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    solver = solver_type()
    grid_velocity = jnp.asarray((0.3, -0.15, 0.5))
    frame_velocity = jnp.asarray((0.45, -0.2))
    shifted_grid_velocity = grid_velocity - jnp.sum(normals * frame_velocity, axis=-1)

    original = solver.normal_ale_face_flux(system, left, right, normals, grid_velocity)
    shifted = solver.normal_ale_face_flux(
        system,
        _galilean_transform(left, frame_velocity),
        _galilean_transform(right, frame_velocity),
        normals,
        shifted_grid_velocity,
    )

    np.testing.assert_allclose(
        shifted.normal_flux,
        _galilean_transform(original.normal_flux, frame_velocity),
        rtol=3e-11,
        atol=3e-11,
    )
    np.testing.assert_allclose(shifted.max_speed, original.max_speed, rtol=2e-12)


def test_hll_hllc_and_einfeldt_ale_fluxes_share_consistent_wave_regions() -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    grid_velocity = jnp.asarray((0.3, -0.15, 0.5))
    hll = phx.discretization.HLLFluxPlan().normal_ale_face_flux(
        system, left, right, normals, grid_velocity
    )
    einfeldt = phx.discretization.EinfeldtHLLFluxPlan().normal_ale_face_flux(
        system, left, right, normals, grid_velocity
    )
    np.testing.assert_array_equal(einfeldt.normal_flux, hll.normal_flux)
    np.testing.assert_array_equal(einfeldt.max_speed, hll.max_speed)

    fully_right_running_grid_velocity = jnp.full(left.shape[:-1], -10.0)
    expected = (
        system.physical_normal_flux(left, normals)
        - fully_right_running_grid_velocity[..., None] * left
    )
    for solver in (
        phx.discretization.HLLFluxPlan(),
        phx.discretization.HLLCFluxPlan(),
        phx.discretization.EinfeldtHLLFluxPlan(),
    ):
        result = solver.normal_ale_face_flux(
            system,
            left,
            right,
            normals,
            fully_right_running_grid_velocity,
        )
        np.testing.assert_allclose(result.normal_flux, expected, rtol=1e-12, atol=1e-12)


def test_hllc_ale_flux_exactly_resolves_a_contact_moving_with_the_grid() -> None:
    system = phx.equations.EulerSystem(2)
    contact_velocity = 0.6
    pressure = 1.25
    left = system.primitive_to_conserved(
        jnp.asarray(((1.0, contact_velocity, 0.2, pressure),))
    )
    right = system.primitive_to_conserved(
        jnp.asarray(((0.25, contact_velocity, 0.2, pressure),))
    )
    result = phx.discretization.HLLCFluxPlan().normal_ale_face_flux(
        system,
        left,
        right,
        jnp.asarray(((1.0, 0.0),)),
        jnp.asarray((contact_velocity,)),
    )

    np.testing.assert_allclose(
        result.normal_flux,
        jnp.asarray(((0.0, pressure, 0.0, pressure * contact_velocity),)),
        rtol=2e-12,
        atol=2e-12,
    )


@pytest.mark.parametrize("solver_type", _ALE_SOLVER_TYPES)
def test_normal_ale_flux_is_jittable_and_differentiable_in_grid_velocity(
    solver_type: Any,
) -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    solver = solver_type()

    def total_flux(grid_velocity: Any) -> Any:
        return jnp.sum(
            solver.normal_ale_face_flux(
                system, left, right, normals, grid_velocity
            ).normal_flux
        )

    grid_velocity = jnp.asarray((0.2, -0.1, 0.35))
    compiled_value = jax.jit(total_flux)(grid_velocity)
    gradient = jax.grad(total_flux)(grid_velocity)

    assert jnp.isfinite(compiled_value)
    assert jnp.all(jnp.isfinite(gradient))
    assert jnp.any(gradient != 0.0)


@pytest.mark.parametrize("solver_type", _ALE_SOLVER_TYPES)
def test_normal_ale_flux_rejects_invalid_grid_velocity_inputs(solver_type: Any) -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    solver = solver_type()

    with pytest.raises(ValueError, match="face batch shape"):
        solver.normal_ale_face_flux(system, left, right, normals, jnp.zeros((3, 1)))
    with pytest.raises(ValueError, match="scalar broadcasting"):
        solver.normal_ale_face_flux(system, left, right, normals, 0.0)
    with pytest.raises(TypeError, match="floating dtype"):
        solver.normal_ale_face_flux(
            system, left, right, normals, jnp.zeros((3,), dtype=jnp.int32)
        )
    with pytest.raises(TypeError, match="floating dtype"):
        solver.normal_ale_face_flux(
            system, left, right, normals, jnp.zeros((3,), dtype=jnp.complex64)
        )
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="must be finite"):
        solver.normal_ale_face_flux(
            system, left, right, normals, jnp.asarray((0.0, jnp.nan, 0.0))
        )


@pytest.mark.parametrize("solver_type", _ALE_SOLVER_TYPES)
def test_normal_ale_flux_accepts_scalar_velocity_only_for_unbatched_face(
    solver_type: Any,
) -> None:
    system, left, right, normals = _two_dimensional_euler_faces()
    result = solver_type().normal_ale_face_flux(
        system, left[0], right[0], normals[0], jnp.asarray(0.2)
    )

    assert result.normal_flux.shape == left.shape[-1:]
    assert result.max_speed.shape == ()


@pytest.mark.parametrize("method", ["weno_z", "teno", "mp5"])
def test_high_resolution_reconstruction_retains_fifth_order_smooth_accuracy(
    method: Any,
) -> None:
    errors = []
    for cells in (32, 64, 128):
        edges = jnp.linspace(0.0, 1.0, cells + 1)
        values = _sine_cell_averages(edges)
        reconstruction = phx.discretization.HighResolutionReconstructionPlan(method)
        depth = reconstruction.radius
        ghosted = jnp.concatenate((values[-depth:], values, values[:depth]))
        left_ghosted, _ = reconstruction.reconstruct(ghosted)
        left = left_ghosted[depth : depth + cells]
        exact = jnp.sin(2.0 * jnp.pi * edges[1:])
        errors.append(float(jnp.sqrt(jnp.mean((left - exact) ** 2))))
    rate = np.log2(errors[-2] / errors[-1])
    assert rate > 4.5


def test_multidimensional_euler_roundtrip_and_directional_flux_shapes() -> None:
    system = phx.equations.EulerSystem(2)
    primitive = jnp.asarray([[1.0, 0.3, -0.1, 1.2], [0.7, -0.2, 0.4, 0.8]])
    state = system.primitive_to_conserved(primitive)

    np.testing.assert_allclose(
        system.conserved_to_primitive(state), primitive, rtol=1e-12
    )
    assert system.physical_flux(state, 0).shape == state.shape
    assert system.physical_flux(state, 1).shape == state.shape
    reflected = system.reflect_state(state, 1)
    np.testing.assert_allclose(reflected[..., 2], -state[..., 2])
    normal = jnp.asarray((1.0, 1.0)) / jnp.sqrt(2.0)
    reflected_normal = system.reflect_normal_state(state, normal)
    momentum = state[..., 1:3]
    reflected_momentum = reflected_normal[..., 1:3]
    np.testing.assert_allclose(
        jnp.sum(reflected_momentum * normal, axis=-1),
        -jnp.sum(momentum * normal, axis=-1),
        rtol=1e-12,
        atol=1e-12,
    )
    tangent = jnp.asarray((-normal[1], normal[0]))
    np.testing.assert_allclose(
        jnp.sum(reflected_momentum * tangent, axis=-1),
        jnp.sum(momentum * tangent, axis=-1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_euler_roe_eigensystem_roundtrips_state_jump_in_two_dimensions() -> None:
    system = phx.equations.EulerSystem(2)
    left = system.primitive_to_conserved(jnp.asarray([[1.0, 0.3, 0.1, 1.0]]))
    right = system.primitive_to_conserved(jnp.asarray([[0.8, -0.1, 0.2, 0.7]]))
    left_matrix, right_matrix, eigenvalues = system.eigensystem(left, right, 0)
    jump = right - left
    recovered = ein.contract(
        "...ij,...j->...i",
        right_matrix,
        ein.contract("...ij,...j->...i", left_matrix, jump),
    )

    np.testing.assert_allclose(recovered, jump, rtol=2e-11, atol=2e-11)
    assert eigenvalues.shape == jump.shape


def test_euler_normal_eigensystem_roundtrips_oblique_state_jump() -> None:
    system = phx.equations.EulerSystem(2)
    left = system.primitive_to_conserved(jnp.asarray([[1.0, 0.3, 0.1, 1.0]]))
    right = system.primitive_to_conserved(jnp.asarray([[0.8, -0.1, 0.2, 0.7]]))
    normal = jnp.asarray(((0.6, 0.8),))
    left_matrix, right_matrix, eigenvalues = system.normal_eigensystem(
        left, right, normal
    )
    jump = right - left
    recovered = ein.contract(
        "...ij,...j->...i",
        right_matrix,
        ein.contract("...ij,...j->...i", left_matrix, jump),
    )
    np.testing.assert_allclose(recovered, jump, rtol=3e-11, atol=3e-11)
    assert eigenvalues.shape == jump.shape


def test_entropy_flux_is_consistent_and_dissipative_variant_has_nonpositive_pairing() -> (
    None
):
    system = phx.equations.EulerSystem()
    left = system.primitive_to_conserved(jnp.asarray([[1.0, 0.4, 1.0], [0.7, -0.2, 0.8]]))
    right = system.primitive_to_conserved(jnp.asarray([[0.9, 0.1, 0.9], [1.1, 0.3, 1.2]]))
    central = phx.discretization.EntropyConservativeEulerFluxPlan()
    stable = phx.discretization.EntropyStableEulerFluxPlan()
    entropy_pair = phx.equations.ideal_gas_euler_entropy_pair(system)

    equal = central.face_flux(system, left, left, 0)
    np.testing.assert_allclose(
        equal.normal_flux, system.physical_flux(left, 0), rtol=1e-12
    )
    assert jnp.all(stable.entropy_dissipation(system, left, right) <= 2e-13)
    central_flux = central.face_flux(system, left, right, 0).normal_flux
    stable_flux = stable.face_flux(system, left, right, 0).normal_flux
    np.testing.assert_allclose(
        entropy_pair.interface_entropy_residual(
            left,
            right,
            central_flux,
            0,
        ),
        0.0,
        atol=1e-10,
    )
    assert jnp.all(
        entropy_pair.interface_entropy_residual(
            left,
            right,
            stable_flux,
            0,
        )
        <= 2e-13
    )


def test_characteristic_weno_euler_step_preserves_positive_sod_state_and_mass() -> None:
    cells = 120
    grid = _cell_grid((cells,))
    system = phx.equations.EulerSystem()
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    reconstruction = phx.discretization.HighResolutionReconstructionPlan("weno_z")
    characteristic = phx.discretization.CharacteristicReconstructionPlan(
        reconstruction,
        phx.discretization.CharacteristicSystem(
            lambda left, right, args: system.eigensystem(left, right, 0, args),
            system_id=system.system_id,
        ),
    )
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(("x",), (pair,))
    method = phx.discretization.FiniteVolumeMethodPlan(
        characteristic,
        phx.discretization.HLLCFluxPlan(),
        positivity=phx.discretization.ConvexStateLimiterPlan(),
    )
    problem = phx.equations.ConservationProblemIR("sod", "state", system, boundaries)
    compiled = phx.equations.compile_conservation_problem(problem, discretization, method)
    x = grid.structured_axes[0].interval_centers
    primitive = jnp.stack(
        (
            jnp.where(x < 0.5, 1.0, 0.125),
            jnp.zeros_like(x),
            jnp.where(x < 0.5, 1.0, 0.1),
        ),
        axis=-1,
    )
    state = system.primitive_to_conserved(primitive)
    initial_mass = jnp.sum(discretization.cell_volumes * state[:, 0])
    # ty: ignore[invalid-argument-type]
    stepper = phx.solver.UnsplitFiniteVolumeSSPRK3Plan(compiled.dynamics)
    time = jnp.asarray(0.0)
    for _ in range(10):
        dt = compiled.stable_step(state, cfl=0.25)
        result = stepper.advance(time, state, dt)
        state, time = result.state, result.time

    assert jnp.all(system.admissible(state))
    np.testing.assert_allclose(
        jnp.sum(discretization.cell_volumes * state[:, 0]),
        initial_mass,
        atol=2e-10,
    )


def test_mhd_flux_preserves_declared_components() -> None:
    mhd = phx.equations.IdealMHDSystem()
    mhd_primitive = jnp.asarray([[1.0, 0.1, 0.0, 0.0, 1.0, 0.75, 0.1, 0.0]])
    mhd_state = mhd.primitive_to_conserved(mhd_primitive)
    flux = mhd.physical_flux(mhd_state, 0)
    np.testing.assert_allclose(flux[..., 5], 0.0, atol=0.0)
    assert jnp.all(mhd.admissible(mhd_state))


def test_wave_propagation_method_refuses_face_closure() -> None:
    closure = phx.discretization.ArbitraryNormalFaceClosurePlan(
        lambda system, left, right, baseline, context, args: 0.1 * (right - left),
        closure_id="wave-jump-correction",
    )

    with pytest.raises(ValueError, match="numerical-flux interface solver"):
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.RoeWavePropagationPlan(),
            closure=closure,
        )


def test_unsplit_two_dimensional_scalar_residual_preserves_periodic_mass() -> None:
    grid = _cell_grid((18, 14), periodic=(True, True))
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    velocity = (0.7, -0.2)
    system = phx.equations.ScalarConservationSystem(
        2,
        lambda state, axis, args: velocity[axis] * state,
        lambda left, right, axis, args: jnp.full(left.shape[:-1], abs(velocity[axis])),
        system_id="two-dimensional-transport",
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y"))
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.MUSCLReconstruction(),
        phx.discretization.RusanovFluxPlan(),
    )
    problem = phx.equations.ConservationProblemIR(
        "two-dimensional-transport", "state", system, boundaries
    )
    compiled = phx.equations.compile_conservation_problem(problem, discretization, method)
    x = grid.structured_axes[0].interval_centers
    y = grid.structured_axes[1].interval_centers
    state = (
        jnp.sin(2.0 * jnp.pi * x)[:, None] + 0.3 * jnp.cos(2.0 * jnp.pi * y)[None, :]
    )[..., None]

    residual = compiled(jnp.asarray(0.0), state)
    np.testing.assert_allclose(
        jnp.sum(discretization.cell_volumes[..., None] * residual), 0.0, atol=2e-11
    )


def test_nonuniform_weno_prepares_ghost_geometry_for_bounded_faces() -> None:
    edges = jnp.asarray([0.0, 0.08, 0.2, 0.38, 0.62, 0.82, 1.0])
    widths = edges[1:] - edges[:-1]
    centers = 0.5 * (edges[:-1] + edges[1:])
    axis = phx.discretization.AxisDiscretization(
        nodes=centers,
        quad_weights=widths,
        basis="uniform",
        domain=phx.discretization.AxisDomain.interval(0.0, 1.0),
        primary_entity="interval",
        lower_endpoint_included=False,
        upper_endpoint_included=False,
    )
    grid = phx.discretization.PreparedTensorGrid((axis,), axis_names=("x",))
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="bounded-nonuniform-advection",
    )
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    problem = phx.equations.ConservationProblemIR(
        "bounded-nonuniform-advection",
        "state",
        system,
        phx.discretization.FiniteVolumeBoundarySet(("x",), (pair,)),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.NonuniformWENOReconstructionPlan(edges),
        phx.discretization.RusanovFluxPlan(),
    )
    compiled = phx.equations.compile_conservation_problem(problem, discretization, method)
    state = jnp.ones(discretization.state_shape)
    # ty: ignore[not-iterable]
    fluxes, _ = compiled.face_fluxes(jnp.asarray(0.0), state)

    assert fluxes[0].shape == (7, 1)
    np.testing.assert_allclose(compiled(jnp.asarray(0.0), state), 0.0, atol=1e-12)


@pytest.mark.parametrize("geometry_kind", ("triangle", "unstructured"))
def test_stationary_polygonal_fv_executes_arbitrary_normal_non_ale_flux(
    geometry_kind: Any,
) -> None:
    system = phx.equations.EulerSystem(2)
    solver = phx.discretization.EntropyStableEulerFluxPlan()
    assert not isinstance(
        solver, phx.discretization.AbstractArbitraryNormalALENumericalFluxPlan
    )
    compiled = _compile_two_dimensional_system(geometry_kind, system, solver)
    assert compiled.method.interface_solver is solver
    discretization = compiled.dynamics.discretization
    uniform = system.primitive_to_conserved(
        jnp.broadcast_to(jnp.asarray((1.0, 0.2, -0.1, 1.0)), discretization.state_shape)
    )
    np.testing.assert_allclose(
        compiled.dynamics(jnp.asarray(0.0), uniform), 0.0, atol=1e-12
    )

    runtime = phx.solver.PreparedFiniteVolumeRuntime(
        compiled.dynamics, phx.discretization.FluxPositivityPlan(), None
    )
    result = runtime.advance(runtime.initialize_state(uniform, 0.0, 1.0e-3))

    assert bool(result.accepted)
    np.testing.assert_allclose(
        result.runtime_state.cell_average(), uniform, rtol=1e-12, atol=1e-12
    )


def _ideal_mixture_model() -> phx.equations.HomogeneousHelmholtzPlan:
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("N2", "O2"),
        (
            phx.equations.ChemicalPhaseKind.GAS,
            phx.equations.ChemicalPhaseKind.GAS,
        ),
        jnp.asarray((0.0280134, 0.0319988)),
        ("N", "O"),
        jnp.asarray(((2, 0), (0, 2)), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray(((2.5 * r_gas,), (2.5 * r_gas,))),
        jnp.asarray((0.0, 0.0)),
        reference_temperature=300.0,
        minimum_temperature=100.0,
        maximum_temperature=3000.0,
    )
    return phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(schema, calorics),
        phx.equations.ZeroResidualHelmholtzTerm(schema),
    )


def test_hllc_preserves_contact_and_upwinds_multispecies_and_sa_scalars() -> None:
    model = _ideal_mixture_model()
    mixture = phx.equations.HomogeneousMixtureEulerSystem(model, 2)
    hllc = phx.discretization.HLLCFluxPlan()
    u_contact = 12.0
    t_left, t_right = 300.0, 450.0
    p_target = 1.0e5
    m_n2, m_o2 = 0.0280134, 0.0319988
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    # Left: 80% N2 / 20% O2 by mole; Right: 20% N2 / 80% O2 by mole at equal pressure.
    c_left = p_target / (r_gas * t_left)
    c_right = p_target / (r_gas * t_right)
    left_prim = jnp.asarray(
        ((0.8 * c_left * m_n2, 0.2 * c_left * m_o2, u_contact, 5.0, t_left),)
    )
    right_prim = jnp.asarray(
        ((0.2 * c_right * m_n2, 0.8 * c_right * m_o2, u_contact, -3.0, t_right),)
    )
    left = mixture.primitive_to_conserved(left_prim)
    right = mixture.primitive_to_conserved(right_prim)

    axis_res = hllc.face_flux(mixture, left, right, 0)
    expected_mass_flux = mixture.density(left) * u_contact
    expected_species_flux = left[..., :2] * u_contact
    np.testing.assert_allclose(
        axis_res.normal_flux[..., :2], expected_species_flux, rtol=1e-11
    )
    np.testing.assert_allclose(
        jnp.sum(axis_res.normal_flux[..., :2], axis=-1),
        expected_mass_flux,
        rtol=1e-11,
    )
    normal = jnp.asarray(((0.6, 0.8),))
    normal_res = hllc.normal_face_flux(mixture, left, right, normal)
    ale_zero = hllc.normal_ale_face_flux(
        mixture, left, right, normal, jnp.zeros((1,), dtype=left.dtype)
    )
    np.testing.assert_array_equal(ale_zero.normal_flux, normal_res.normal_flux)
    np.testing.assert_array_equal(ale_zero.max_speed, normal_res.max_speed)

    # Spalart-Allmaras compressible system: exact passive scalar upwinding across contact.
    ns_base = phx.equations.HomogeneousMixtureCompressibleNavierStokesSystem(
        model, phx.equations.ConstantTransport(1.8e-5, 0.026), 2
    )
    sa_system = phx.equations.SpalartAllmarasCompressibleSystem(ns_base)
    sa_left = sa_system.primitive_to_conserved(
        jnp.concatenate((left_prim, jnp.asarray(((2.0e-4,),))), axis=-1)
    )
    sa_right = sa_system.primitive_to_conserved(
        jnp.concatenate((right_prim, jnp.asarray(((8.0e-4,),))), axis=-1)
    )
    sa_res = hllc.face_flux(sa_system, sa_left, sa_right, 0)
    mass_flux = jnp.sum(sa_res.normal_flux[..., :2], axis=-1)
    np.testing.assert_allclose(
        sa_res.normal_flux[..., -1],
        2.0e-4 * mass_flux,
        rtol=1e-11,
    )
    # Reverse contact direction: right scalar must be upwinded.
    sa_left_neg = sa_system.primitive_to_conserved(
        jnp.concatenate(
            (left_prim.at[..., 2].set(-u_contact), jnp.asarray(((2.0e-4,),))), axis=-1
        )
    )
    sa_right_neg = sa_system.primitive_to_conserved(
        jnp.concatenate(
            (right_prim.at[..., 2].set(-u_contact), jnp.asarray(((8.0e-4,),))), axis=-1
        )
    )
    sa_res_neg = hllc.face_flux(sa_system, sa_left_neg, sa_right_neg, 0)
    mass_flux_neg = jnp.sum(sa_res_neg.normal_flux[..., :2], axis=-1)
    np.testing.assert_allclose(
        sa_res_neg.normal_flux[..., -1],
        8.0e-4 * mass_flux_neg,
        rtol=1e-11,
    )


def test_hllc_ad_is_finite_at_zero_contact_identical_states_and_zero_normal() -> None:
    system = phx.equations.EulerSystem(2)
    hllc = phx.discretization.HLLCFluxPlan()
    state = system.primitive_to_conserved(jnp.asarray(((1.0, 0.0, 0.2, 1.0),)))
    other = system.primitive_to_conserved(jnp.asarray(((0.4, 0.0, -0.3, 1.0),)))
    normal = jnp.asarray(((1.0, 0.0),))

    for left, right, n_vec in (
        (state, state, normal),
        (state, other, normal),
        (state, other, jnp.zeros((1, 2))),
    ):
        grad_left = jax.grad(
            lambda l_val: jnp.sum(
                hllc.normal_face_flux(system, l_val, right, n_vec).normal_flux
            )
        )(left)
        assert jnp.all(jnp.isfinite(grad_left))
        _, jvp_val = jax.jvp(
            lambda l_val: hllc.normal_face_flux(system, l_val, right, n_vec).normal_flux,
            (left,),
            (jnp.ones_like(left),),
        )
        assert jnp.all(jnp.isfinite(jvp_val))


def test_roe_normal_face_flux_matches_rotated_axis_and_preserves_3d_mapped_freestream() -> (
    None
):
    system, left, right, normals = _two_dimensional_euler_faces()
    roe = phx.discretization.RoeFluxPlan()
    assert isinstance(roe, phx.discretization.AbstractArbitraryNormalNumericalFluxPlan)

    # Exact parity on Cartesian normals.
    axis0 = roe.face_flux(system, left, right, 0)
    normal0 = roe.normal_face_flux(
        system, left, right, jnp.broadcast_to(jnp.asarray((1.0, 0.0)), normals.shape)
    )
    np.testing.assert_allclose(
        normal0.normal_flux, axis0.normal_flux, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(normal0.max_speed, axis0.max_speed, rtol=1e-11)

    # Rotational invariance on oblique normal.
    theta = 0.65
    n_vec = jnp.asarray((jnp.cos(theta), jnp.sin(theta)))
    local_l = system.primitive_to_conserved(jnp.asarray((1.1, 0.4, -0.2, 1.2)))
    local_r = system.primitive_to_conserved(jnp.asarray((0.8, -0.1, 0.3, 0.9)))
    rot_l = _rotate_two_dimensional_euler_values_to_global(local_l, n_vec)
    rot_r = _rotate_two_dimensional_euler_values_to_global(local_r, n_vec)
    expected = _rotate_two_dimensional_euler_values_to_global(
        roe.face_flux(system, local_l, local_r, 0).normal_flux, n_vec
    )
    got = roe.normal_face_flux(system, rot_l, rot_r, n_vec)
    np.testing.assert_allclose(got.normal_flux, expected, rtol=1e-11, atol=1e-11)

    # Free-stream preservation on a warped 3D mapped hexahedral mesh with RoeFluxPlan.
    euler3 = phx.equations.EulerSystem(3)
    ref3 = phx.discretization.FiniteVolumePlan(
        _cell_grid((4, 4, 4)), component_names=euler3.component_names
    ).prepare()

    def warp3(point: jax.Array) -> jax.Array:
        x, y, z = point[0], point[1], point[2]
        return jnp.stack(
            (
                x + 0.08 * jnp.sin(jnp.pi * y) * jnp.sin(jnp.pi * z),
                y + 0.06 * x * z,
                z + 0.05 * x * y,
            )
        )

    mapped3 = phx.discretization.MappedFiniteVolumePlan(
        ref3, warp3, mapping_id="warped-3d-roe"
    ).prepare()
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(
        ("x", "y", "z"), (pair, pair, pair)
    )
    problem = phx.equations.ConservationProblemIR("roe-3d", "state", euler3, boundaries)
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(), roe
    )
    compiled = phx.equations.compile_conservation_problem(problem, mapped3, method)
    uniform = euler3.primitive_to_conserved(
        jnp.broadcast_to(jnp.asarray((1.2, 0.3, -0.2, 0.15, 1.1)), mapped3.state_shape)
    )
    residual = compiled(jnp.asarray(0.0), uniform)
    np.testing.assert_allclose(residual, 0.0, atol=1e-11)


def test_van_albada_kappa_third_order_and_primitive_index_muscl() -> None:
    va = phx.discretization.VanAlbadaLimiter()
    sva = phx.discretization.SmoothVanAlbadaLimiter()
    assert va.differentiability is phx.BranchDifferentiationPolicy.FROZEN_DECISION
    assert sva.differentiability is phx.BranchDifferentiationPolicy.SMOOTH
    # Exact on linear slope; clipped at extremum for VanAlbadaLimiter.
    np.testing.assert_allclose(
        va.limit(jnp.asarray(2.5), jnp.asarray(2.5)), 2.5, rtol=1e-12
    )
    np.testing.assert_allclose(
        va.limit(jnp.asarray(2.0), jnp.asarray(-2.0)), 0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        sva.limit(jnp.asarray(2.5), jnp.asarray(2.5)), 2.5, rtol=1e-12
    )

    # KappaReconstruction(1/3) achieves third-order accuracy on smooth cell averages.
    kappa_plan = phx.discretization.KappaReconstruction(1.0 / 3.0)
    assert kappa_plan.formal_order == 3
    assert kappa_plan.differentiability is phx.BranchDifferentiationPolicy.SMOOTH
    errors: list[float] = []
    for cells in (32, 64, 128):
        edges = jnp.linspace(0.0, 1.0, cells + 1)
        averages = _sine_cell_averages(edges)[:, None]
        left, _ = kappa_plan.reconstruct_axis(averages, 0, periodic=True)
        exact = jnp.sin(2.0 * jnp.pi * edges[:-1])[:, None]
        errors.append(float(jnp.sqrt(jnp.mean((left - exact) ** 2))))
    rate = np.log2(errors[-2] / errors[-1])
    assert rate > 2.9

    # Index-space primitive MUSCL preserves uniform pressure & velocity across density jump.
    euler = phx.equations.EulerSystem(1)
    grid = _cell_grid((16,), periodic=(True,))
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=euler.component_names
    ).prepare()
    muscl_prim = phx.discretization.MUSCLReconstruction(
        phx.discretization.VanAlbadaLimiter(),
        spacing_mode="index",
        variable_space="primitive",
    )
    muscl_cons = phx.discretization.MUSCLReconstruction(
        phx.discretization.VanAlbadaLimiter(),
        spacing_mode="physical",
        variable_space="conserved",
    )
    assert muscl_prim.plan_id != muscl_cons.plan_id
    method = phx.discretization.FiniteVolumeMethodPlan(
        muscl_prim, phx.discretization.HLLCFluxPlan()
    )
    dynamics = phx.discretization.PreparedFiniteVolumeDynamics(
        euler,
        discretization,
        method,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
    )
    x = grid.structured_axes[0].interval_centers
    rho = 1.0 + 0.5 * jnp.sin(2.0 * jnp.pi * x)
    u_const = 0.8
    p_const = 1.5
    primitive = jnp.stack(
        (rho, jnp.full_like(x, u_const), jnp.full_like(x, p_const)), axis=-1
    )
    state = euler.primitive_to_conserved(primitive)
    fluxes, _ = dynamics.face_fluxes(jnp.asarray(0.0), state)
    # Uniform (u, p) with varying density: primitive reconstruction keeps exact p=p_const, u=u_const
    # at every face, so momentum flux satisfies F_mom - u_const * F_mass == p_const exactly.
    np.testing.assert_allclose(
        fluxes[0][:, 1] - u_const * fluxes[0][:, 0], p_const, rtol=1e-12
    )


def test_3d_trilinear_hex_volume_exact_gcl_and_multispecies_periodic_seam() -> None:
    # Single twisted non-planar 3D hex cell: compare against 3x3x3 Gauss quadrature of det(J).
    ref = phx.discretization.FiniteVolumePlan(_cell_grid((3, 3, 3))).prepare()

    def twisted_cube(point: jax.Array) -> jax.Array:
        u, v, w = point[0], point[1], point[2]
        # Maps [0,1]^3 onto itself on the boundary while twisting interior vertices.
        bubble = u * (1.0 - u) * v * (1.0 - v) * w * (1.0 - w)
        return jnp.stack(
            (
                u + 0.35 * bubble + 0.08 * v * (1.0 - v) * w,
                v + 0.25 * bubble + 0.07 * u * (1.0 - u) * w,
                w + 0.20 * bubble,
            )
        )

    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref, twisted_cube, mapping_id="twisted-3d-gcl"
    ).prepare()
    # Exact Gauss-Legendre integration over each trilinear hex cell.
    xi, wi = np.polynomial.legendre.leggauss(3)
    xi = 0.5 * (xi + 1.0)
    wi = 0.5 * wi
    verts = np.asarray(mapped.mapped_vertices)
    quad_volumes = np.zeros((3, 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                c = verts[i : i + 2, j : j + 2, k : k + 2]
                vol = 0.0
                for a_i, wa in zip(xi, wi, strict=True):
                    for b_i, wb in zip(xi, wi, strict=True):
                        for g_i, wg in zip(xi, wi, strict=True):
                            d_u = (
                                (1 - b_i) * (1 - g_i) * (c[1, 0, 0] - c[0, 0, 0])
                                + b_i * (1 - g_i) * (c[1, 1, 0] - c[0, 1, 0])
                                + (1 - b_i) * g_i * (c[1, 0, 1] - c[0, 0, 1])
                                + b_i * g_i * (c[1, 1, 1] - c[0, 1, 1])
                            )
                            d_v = (
                                (1 - a_i) * (1 - g_i) * (c[0, 1, 0] - c[0, 0, 0])
                                + a_i * (1 - g_i) * (c[1, 1, 0] - c[1, 0, 0])
                                + (1 - a_i) * g_i * (c[0, 1, 1] - c[0, 0, 1])
                                + a_i * g_i * (c[1, 1, 1] - c[1, 0, 1])
                            )
                            d_w = (
                                (1 - a_i) * (1 - b_i) * (c[0, 0, 1] - c[0, 0, 0])
                                + a_i * (1 - b_i) * (c[1, 0, 1] - c[1, 0, 0])
                                + (1 - a_i) * b_i * (c[0, 1, 1] - c[0, 1, 0])
                                + a_i * b_i * (c[1, 1, 1] - c[1, 1, 0])
                            )
                            vol += wa * wb * wg * float(np.dot(d_u, np.cross(d_v, d_w)))
                quad_volumes[i, j, k] = vol
    np.testing.assert_allclose(mapped.cell_volumes, quad_volumes, rtol=1e-12, atol=1e-12)

    # Multi-species MappedPeriodicSeam rotates momentum_slice without touching species.
    model = _ideal_mixture_model()
    mixture = phx.equations.HomogeneousMixtureEulerSystem(model, 2)
    ref2 = phx.discretization.FiniteVolumePlan(
        _cell_grid((4, 4), periodic=(False, True)),
        component_names=mixture.component_names,
    ).prepare()
    angle = 0.5 * jnp.pi
    rot = jnp.asarray(((0.0, -1.0), (1.0, 0.0)))

    # Quarter annulus r in [1, 2] (axis 0), theta in [0, pi/2] (periodic axis 1).
    def quarter_annulus(point: jax.Array) -> jax.Array:
        radius = 1.0 + point[0]
        theta = angle * point[1]
        return jnp.stack((radius * jnp.cos(theta), radius * jnp.sin(theta)))

    seam_plan = phx.discretization.MappedPeriodicSeamPlan(
        1, rot, jnp.zeros((2,)), tolerance=1e-10
    )
    annulus = phx.discretization.MappedFiniteVolumePlan(
        ref2,
        quarter_annulus,
        mapping_id="quarter-annulus-mixture",
        periodic_seams=(seam_plan,),
    ).prepare()
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    halo = phx.discretization.FiniteVolumeHaloPlan(
        annulus,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet(("x", "y"), (pair, None)),
    ).prepare()
    prim = jnp.broadcast_to(jnp.asarray((0.9, 0.3, 1.5, 0.5, 300.0)), annulus.state_shape)
    state = mixture.primitive_to_conserved(prim)
    ghosted = halo.materialize_axis(mixture, jnp.asarray(0.0), state, 1)
    # Upper ghost rotated by +90 deg: (px, py) -> (-py, px), species unchanged.
    np.testing.assert_allclose(ghosted.values[:, -1, :2], state[:, 0, :2], rtol=1e-12)
    np.testing.assert_allclose(
        ghosted.values[:, -1, mixture.momentum_slice],
        state[:, 0, mixture.momentum_slice] @ rot.T,
        rtol=1e-12,
    )
    np.testing.assert_allclose(ghosted.values[:, -1, -1], state[:, 0, -1], rtol=1e-12)


def test_roe_preserves_stationary_contact_and_smooths_transonic_rarefaction() -> None:
    euler = phx.equations.EulerSystem(2)
    roe = phx.discretization.RoeFluxPlan(entropy_fix=0.1)
    # Stationary contact & shear discontinuity (u = 0, p_L = p_R, rho & v jump).
    left = euler.primitive_to_conserved(jnp.asarray(((1.0, 0.0, 0.6, 1.5),)))
    right = euler.primitive_to_conserved(jnp.asarray(((0.25, 0.0, -0.4, 1.5),)))
    res = roe.face_flux(euler, left, right, 0)
    expected = jnp.asarray(((0.0, 1.5, 0.0, 0.0),))
    np.testing.assert_allclose(res.normal_flux, expected, atol=1e-13)

    # Transonic sonic expansion straddling u - c = 0 activates acoustic entropy fix.
    sonic_left = euler.primitive_to_conserved(jnp.asarray(((1.0, 0.8, 0.0, 1.0),)))
    sonic_right = euler.primitive_to_conserved(jnp.asarray(((0.5, 1.5, 0.0, 0.35),)))
    res_fix = roe.face_flux(euler, sonic_left, sonic_right, 0)
    res_tiny = phx.discretization.RoeFluxPlan(entropy_fix=1e-12).face_flux(
        euler, sonic_left, sonic_right, 0
    )
    assert jnp.all(jnp.isfinite(res_fix.normal_flux))
    assert float(jnp.max(jnp.abs(res_fix.normal_flux - res_tiny.normal_flux))) > 1e-3


def test_shallow_water_reconstruction_refuses_primitive_variable_space() -> None:
    system = phx.equations.ShallowWaterSystem(1)
    grid = _cell_grid((6,), periodic=(True,))
    disc = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    bathymetry = phx.discretization.ShallowWaterBathymetryPlan(
        evaluator=lambda coords: jnp.zeros(coords.shape[:-1]), field_id="sw-flat"
    ).prepare(disc)
    state = jnp.ones(disc.state_shape)
    for recon in (
        phx.discretization.MUSCLReconstruction(variable_space="primitive"),
        phx.discretization.KappaReconstruction(1.0 / 3.0, variable_space="primitive"),
    ):
        method = phx.discretization.FiniteVolumeMethodPlan(
            recon, phx.discretization.ShallowWaterHydrostaticHLLPlan()
        )
        dynamics = phx.discretization.PreparedFiniteVolumeDynamics(
            system,
            disc,
            method,
            phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
            bathymetry=bathymetry,
        )
        with pytest.raises(ValueError, match="variable_space='primitive'"):
            dynamics.balanced_face_contributions(jnp.asarray(0.0), state)


def test_primitive_reconstruction_positivity_guards_before_conserved_conversion() -> None:
    # Steep jump where unlimited primitive reconstruction overshoots to negative rho/p/T.
    grid = _cell_grid((8,), periodic=(False,))
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(("x",), (pair,))
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.MUSCLReconstruction(
            phx.discretization.UnlimitedLimiter(), variable_space="primitive"
        ),
        phx.discretization.HLLCFluxPlan(),
        positivity=phx.discretization.ConvexStateLimiterPlan(),
    )

    euler = phx.equations.EulerSystem(1)
    euler_disc = phx.discretization.FiniteVolumePlan(
        grid, component_names=euler.component_names
    ).prepare()
    euler_dyn = phx.discretization.PreparedFiniteVolumeDynamics(
        euler, euler_disc, method, boundaries
    )
    prim = jnp.asarray(
        (
            (1.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1e-3, 0.0, 1e-3),
            (1e-3, 0.0, 1e-3),
            (1e-3, 0.0, 1e-3),
            (1e-3, 0.0, 1e-3),
        )
    )
    conserved = euler.primitive_to_conserved(prim)
    fluxes, _ = euler_dyn.face_fluxes(jnp.asarray(0.0), conserved)
    residual = euler_dyn(jnp.asarray(0.0), conserved)
    assert jnp.all(jnp.isfinite(fluxes[0]))
    assert jnp.all(jnp.isfinite(residual))

    # Same check on 2-species HomogeneousMixtureEulerSystem (guards negative rho_s / T).
    mixture = phx.equations.HomogeneousMixtureEulerSystem(_ideal_mixture_model(), 1)
    mix_disc = phx.discretization.FiniteVolumePlan(
        grid, component_names=mixture.component_names
    ).prepare()
    mix_dyn = phx.discretization.PreparedFiniteVolumeDynamics(
        mixture, mix_disc, method, boundaries
    )
    mix_prim = jnp.asarray(
        (
            (1.0, 0.5, 0.0, 800.0),
            (1.0, 0.5, 0.0, 800.0),
            (1.0, 0.5, 0.0, 800.0),
            (1.0, 0.5, 0.0, 800.0),
            (1e-3, 1e-3, 0.0, 120.0),
            (1e-3, 1e-3, 0.0, 120.0),
            (1e-3, 1e-3, 0.0, 120.0),
            (1e-3, 1e-3, 0.0, 120.0),
        )
    )
    mix_cons = mixture.primitive_to_conserved(mix_prim)
    mix_fluxes, _ = mix_dyn.face_fluxes(jnp.asarray(0.0), mix_cons)
    mix_res = mix_dyn(jnp.asarray(0.0), mix_cons)
    assert jnp.all(jnp.isfinite(mix_fluxes[0]))
    assert jnp.all(jnp.isfinite(mix_res))


def test_mapped_periodic_seam_prepares_with_degenerate_pinched_faces() -> None:
    # 3D wedge r in [0, 1], theta in [0, pi/2] (periodic axis 1), z in [0, 1].
    # At r = 0, the periodic seam has zero-area pinched faces along the axis.
    grid = _cell_grid((3, 4, 2), periodic=(False, True, False))
    ref = phx.discretization.FiniteVolumePlan(grid).prepare()
    rot = jnp.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))

    def wedge(point: jax.Array) -> jax.Array:
        r = point[0]
        theta = 0.5 * jnp.pi * point[1]
        z = point[2]
        return jnp.stack((r * jnp.cos(theta), r * jnp.sin(theta), z))

    seam_plan = phx.discretization.MappedPeriodicSeamPlan(
        1, rot, jnp.zeros((3,)), tolerance=1e-10
    )
    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref,
        wedge,
        mapping_id="pinched-3d-wedge",
        periodic_seams=(seam_plan,),
        allow_degenerate_faces=True,
    ).prepare()
    assert len(mapped.periodic_seams) == 1
    assert jnp.all(mapped.cell_volumes > 0.0)
    np.testing.assert_allclose(mapped.face_measures[0][0, :, :], 0.0, atol=1e-15)


def test_with_discretization_refuses_nonuniform_weno_and_shallow_water_bathymetry() -> (
    None
):
    edges = jnp.asarray((0.0, 0.1, 0.25, 0.45, 0.65, 0.85, 1.0))
    widths = edges[1:] - edges[:-1]
    centers = 0.5 * (edges[:-1] + edges[1:])
    axis = phx.discretization.AxisDiscretization(
        nodes=centers,
        quad_weights=widths,
        basis="uniform",
        domain=phx.discretization.AxisDomain.interval(0.0, 1.0),
        primary_entity="interval",
        lower_endpoint_included=False,
        upper_endpoint_included=False,
    )
    grid = phx.discretization.PreparedTensorGrid((axis,), axis_names=("x",))
    disc = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, ax, args: state,
        lambda left, right, ax, args: jnp.ones(left.shape[:-1]),
        system_id="nonuniform-weno-rebind",
    )
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.NonuniformWENOReconstructionPlan(edges),
        phx.discretization.RusanovFluxPlan(),
    )
    dynamics = phx.discretization.PreparedFiniteVolumeDynamics(
        system,
        disc,
        method,
        phx.discretization.FiniteVolumeBoundarySet(("x",), (pair,)),
    )
    with pytest.raises(ValueError, match="NonuniformWENOReconstructionPlan"):
        dynamics.with_discretization(disc)

    sw = phx.equations.ShallowWaterSystem(1)
    sw_grid = _cell_grid((6,), periodic=(True,))
    sw_disc = phx.discretization.FiniteVolumePlan(
        sw_grid, component_names=sw.component_names
    ).prepare()
    sw_method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.ShallowWaterHydrostaticHLLPlan(),
    )
    bathymetry = phx.discretization.ShallowWaterBathymetryPlan(
        evaluator=lambda coords: jnp.zeros(coords.shape[:-1]), field_id="flat-bed"
    ).prepare(sw_disc)
    sw_dynamics = phx.discretization.PreparedFiniteVolumeDynamics(
        sw,
        sw_disc,
        sw_method,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
        bathymetry=bathymetry,
    )
    with pytest.raises(ValueError, match="bathymetry"):
        sw_dynamics.with_discretization(sw_disc)
