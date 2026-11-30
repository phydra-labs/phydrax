from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.compressible_flow import (
    AerodynamicCADSurfaceFunctional,
    AerodynamicSurfaceLoads,
    CompressibleAerodynamicReference,
    CompressibleSurfaceObservationPlan,
    CompressibleSurfacePatchPlan,
    integrate_aerodynamic_surface_loads,
    SurfaceNormalOrientation,
)
from phydrax.geometry.brep import (
    brep_box,
    prepare_nurbs_quadrature,
    untrim_brep_model,
)
from phydrax.geometry.design import DesignState, ParameterSchema
from phydrax.nn.operator.data import (
    FunctionSamples,
    OperatorFieldBatch,
    OperatorOutputSpec,
    OperatorPrediction,
)


def _rotation_3d(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _closed_sphere_surface(
    center: tuple[float, float, float],
    radius: float,
    *,
    n_mu: int = 8,
    n_phi: int = 12,
    dtype: np.dtype = np.dtype(np.float64),
) -> tuple[Array, Array, Array]:
    """Exact Gauss-Legendre x uniform-azimuth quadrature on a closed sphere."""
    mu, w_mu = np.polynomial.legendre.leggauss(n_mu)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = np.full((n_phi,), 2.0 * np.pi / n_phi, dtype=np.float64)
    mu_grid, phi_grid = np.meshgrid(mu, phi, indexing="ij")
    sin_theta = np.sqrt(1.0 - mu_grid**2)
    normals = np.stack(
        (
            sin_theta * np.cos(phi_grid),
            sin_theta * np.sin(phi_grid),
            mu_grid,
        ),
        axis=-1,
    )
    center_arr = np.asarray(center, dtype=np.float64).reshape((1, 1, 3))
    coordinates = center_arr + radius * normals
    weights = (radius**2) * (w_mu[:, None] * w_phi[None, :])
    return (
        jnp.asarray(coordinates, dtype=dtype),
        jnp.asarray(normals, dtype=dtype),
        jnp.asarray(weights, dtype=dtype),
    )


def _closed_box_surface(
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    *,
    n_u: int = 4,
    n_v: int = 5,
    dtype: np.dtype = np.dtype(np.float64),
) -> tuple[Array, Array, Array]:
    """Exact tensor Gauss-Legendre quadrature on all 6 faces of an axis-aligned box."""
    u_ref, wu_ref = np.polynomial.legendre.leggauss(n_u)
    v_ref, wv_ref = np.polynomial.legendre.leggauss(n_v)
    x0, y0, z0 = lower
    x1, y1, z1 = upper
    bounds = ((x0, x1), (y0, y1), (z0, z1))

    coords_faces: list[np.ndarray] = []
    normals_faces: list[np.ndarray] = []
    weights_faces: list[np.ndarray] = []

    for fixed_axis in range(3):
        t_axes = [axis for axis in range(3) if axis != fixed_axis]
        a0, a1 = bounds[t_axes[0]]
        b0, b1 = bounds[t_axes[1]]
        u_vals = 0.5 * (a1 - a0) * u_ref + 0.5 * (a1 + a0)
        v_vals = 0.5 * (b1 - b0) * v_ref + 0.5 * (b1 + b0)
        wu = 0.5 * (a1 - a0) * wu_ref
        wv = 0.5 * (b1 - b0) * wv_ref
        u_grid, v_grid = np.meshgrid(u_vals, v_vals, indexing="ij")
        w_grid = wu[:, None] * wv[None, :]
        for side_idx, sign in ((0, -1.0), (1, 1.0)):
            coord = np.empty((n_u, n_v, 3), dtype=np.float64)
            coord[..., fixed_axis] = bounds[fixed_axis][side_idx]
            coord[..., t_axes[0]] = u_grid
            coord[..., t_axes[1]] = v_grid
            normal = np.zeros((n_u, n_v, 3), dtype=np.float64)
            normal[..., fixed_axis] = sign
            coords_faces.append(coord)
            normals_faces.append(normal)
            weights_faces.append(w_grid)

    return (
        jnp.asarray(np.stack(coords_faces, axis=0), dtype=dtype),
        jnp.asarray(np.stack(normals_faces, axis=0), dtype=dtype),
        jnp.asarray(np.stack(weights_faces, axis=0), dtype=dtype),
    )


def _reference_3d(
    *,
    moment_origin: tuple[float, float, float] = (-0.2, 0.5, 0.1),
    basis: np.ndarray | None = None,
    reference_pressure: float = 101325.0,
    reference_density: float = 1.225,
    reference_velocity: float = 40.0,
    reference_area: float = 2.5,
    reference_length: float = 1.5,
    dtype: np.dtype = np.dtype(np.float64),
) -> CompressibleAerodynamicReference:
    basis_arr = np.eye(3, dtype=dtype) if basis is None else basis.astype(dtype)
    return CompressibleAerodynamicReference(
        reference_pressure,
        reference_density,
        reference_velocity,
        reference_area,
        reference_length,
        jnp.asarray(moment_origin, dtype=dtype),
        jnp.asarray(basis_arr, dtype=dtype),
    )


def _reference_2d(
    *,
    moment_origin: tuple[float, float] = (0.37, -1.2),
    basis: np.ndarray | None = None,
    reference_pressure: float = 1.0,
    reference_density: float = 1.0,
    reference_velocity: float = 2.0,
    reference_area: float = 1.0,
    reference_length: float = 1.0,
    dtype: np.dtype = np.dtype(np.float64),
) -> CompressibleAerodynamicReference:
    basis_arr = np.eye(2, dtype=dtype) if basis is None else basis.astype(dtype)
    return CompressibleAerodynamicReference(
        reference_pressure,
        reference_density,
        reference_velocity,
        reference_area,
        reference_length,
        jnp.asarray(moment_origin, dtype=dtype),
        jnp.asarray(basis_arr, dtype=dtype),
    )


def _central_difference_jacobian(
    fn: Callable[..., Array],
    inputs: tuple[Array, ...],
    argnum: int,
    *,
    eps: float = 1.0e-6,
) -> np.ndarray:
    base = np.asarray(inputs[argnum], dtype=np.float64)
    out0 = np.asarray(fn(*inputs), dtype=np.float64)
    jac = np.zeros((*out0.shape, *base.shape), dtype=np.float64)
    for index in np.ndindex(base.shape):
        plus = base.copy()
        minus = base.copy()
        plus[index] += eps
        minus[index] -= eps
        args_plus = (*inputs[:argnum], jnp.asarray(plus), *inputs[argnum + 1 :])
        args_minus = (*inputs[:argnum], jnp.asarray(minus), *inputs[argnum + 1 :])
        deriv = (
            np.asarray(fn(*args_plus), dtype=np.float64)
            - np.asarray(fn(*args_minus), dtype=np.float64)
        ) / (2.0 * eps)
        jac[(..., *index)] = deriv
    return jac


@pytest.mark.parametrize(
    "subtract_reference_pressure",
    [True, False],
    ids=["subtract-pref", "absolute-p"],
)
def test_constant_pressure_closed_sphere_and_box_zero_loads(
    subtract_reference_pressure: bool,
) -> None:
    reference = _reference_3d(
        moment_origin=(-0.2, 0.5, 0.1),
        basis=_rotation_3d(0.4, -0.3, 0.25),
        reference_pressure=101325.0,
    )
    uniform_pressure = 105432.5

    radius = 1.3
    s_coords, s_normals, s_weights = _closed_sphere_surface((0.3, -0.4, 0.7), radius)
    s_pressure = jnp.full(s_weights.shape, uniform_pressure, dtype=jnp.float64)
    s_traction = jnp.zeros_like(s_coords)
    s_loads = integrate_aerodynamic_surface_loads(
        s_coords,
        s_normals,
        s_weights,
        s_pressure,
        s_traction,
        reference,
        normal_orientation="body_outward",
        subtract_reference_pressure=subtract_reference_pressure,
    )

    assert isinstance(s_loads, AerodynamicSurfaceLoads)
    assert bool(s_loads.finite)
    sphere_area = 4.0 * np.pi * radius**2
    sphere_tol = 1.0e-13 * uniform_pressure * sphere_area
    np.testing.assert_allclose(
        s_loads.surface_area, sphere_area, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(s_loads.pressure_force, 0.0, atol=sphere_tol)
    np.testing.assert_allclose(s_loads.viscous_force, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(s_loads.total_force, 0.0, atol=sphere_tol)
    np.testing.assert_allclose(s_loads.moment, 0.0, atol=sphere_tol)
    np.testing.assert_allclose(s_loads.force_coefficients, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(s_loads.moment_coefficients, 0.0, atol=1.0e-12)

    lower = (-0.5, 0.2, -0.3)
    upper = (1.5, 1.4, 0.9)
    b_coords, b_normals, b_weights = _closed_box_surface(lower, upper)
    b_pressure = jnp.full(b_weights.shape, uniform_pressure, dtype=jnp.float64)
    b_traction = jnp.zeros_like(b_coords)
    b_loads = integrate_aerodynamic_surface_loads(
        b_coords,
        b_normals,
        b_weights,
        b_pressure,
        b_traction,
        reference,
        normal_orientation="body_outward",
        subtract_reference_pressure=subtract_reference_pressure,
    )

    lx, ly, lz = (upper[i] - lower[i] for i in range(3))
    expected_area = 2.0 * (lx * ly + ly * lz + lz * lx)
    box_tol = 1.0e-13 * uniform_pressure * expected_area
    assert bool(b_loads.finite)
    np.testing.assert_allclose(
        b_loads.surface_area, expected_area, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(b_loads.pressure_force, 0.0, atol=box_tol)
    np.testing.assert_allclose(b_loads.total_force, 0.0, atol=box_tol)
    np.testing.assert_allclose(b_loads.moment, 0.0, atol=box_tol)


@pytest.mark.parametrize(
    "subtract_reference_pressure",
    [True, False],
    ids=["subtract-pref", "absolute-p"],
)
def test_hydrostatic_linear_pressure_sphere_archimedes_buoyancy(
    subtract_reference_pressure: bool,
) -> None:
    center = (0.35, -0.45, 0.65)
    origin = (-0.25, 0.55, 0.15)
    radius = 1.25
    rho = 1.4
    gravity = 9.81
    p_offset = 101325.0
    reference = _reference_3d(moment_origin=origin, reference_pressure=p_offset)

    coords, normals, weights = _closed_sphere_surface(center, radius)
    pressure = p_offset + rho * gravity * coords[..., 0]
    traction = jnp.zeros_like(coords)

    loads = integrate_aerodynamic_surface_loads(
        coords,
        normals,
        weights,
        pressure,
        traction,
        reference,
        normal_orientation="body_outward",
        subtract_reference_pressure=subtract_reference_pressure,
    )

    volume = (4.0 / 3.0) * np.pi * radius**3
    expected_force = np.array([-rho * gravity * volume, 0.0, 0.0], dtype=np.float64)
    expected_moment = np.cross(
        np.asarray(center, dtype=np.float64) - np.asarray(origin, dtype=np.float64),
        expected_force,
    )

    assert bool(loads.finite)
    np.testing.assert_allclose(
        loads.pressure_force, expected_force, rtol=1.0e-12, atol=1.0e-10
    )
    np.testing.assert_allclose(
        loads.total_force, expected_force, rtol=1.0e-12, atol=1.0e-10
    )
    np.testing.assert_allclose(loads.viscous_force, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(loads.moment, expected_moment, rtol=1.0e-12, atol=1.0e-10)
    denom = reference.dynamic_pressure * reference.reference_area
    np.testing.assert_allclose(
        loads.force_coefficients, expected_force / denom, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        loads.moment_coefficients,
        expected_moment / (denom * reference.reference_length),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_uniform_wall_shear_flat_plate_and_2d_couette_channel() -> None:
    # 3D flat plate in the z = z_plate plane with uniform tangential wall shear.
    x0, x1 = 0.2, 2.2
    y0, y1 = -0.5, 1.0
    z_plate = 0.4
    u_ref, wu_ref = np.polynomial.legendre.leggauss(6)
    v_ref, wv_ref = np.polynomial.legendre.leggauss(5)
    xs = 0.5 * (x1 - x0) * u_ref + 0.5 * (x1 + x0)
    ys = 0.5 * (y1 - y0) * v_ref + 0.5 * (y1 + y0)
    wx = 0.5 * (x1 - x0) * wu_ref
    wy = 0.5 * (y1 - y0) * wv_ref
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    plate_coords = jnp.asarray(
        np.stack((xg, yg, np.full_like(xg, z_plate)), axis=-1), dtype=jnp.float64
    )
    plate_normals = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64), plate_coords.shape
    )
    plate_weights = jnp.asarray(wx[:, None] * wy[None, :], dtype=jnp.float64)
    tau = np.array([3.5, -1.25, 0.0], dtype=np.float64)
    plate_traction = jnp.broadcast_to(
        jnp.asarray(tau, dtype=jnp.float64), plate_coords.shape
    )
    origin_3d = np.array([0.1, -0.3, -0.2], dtype=np.float64)
    ref_3d = _reference_3d(moment_origin=(0.1, -0.3, -0.2), reference_pressure=101325.0)
    plate_pressure = jnp.full(
        plate_weights.shape, ref_3d.reference_pressure, dtype=jnp.float64
    )

    plate_loads = integrate_aerodynamic_surface_loads(
        plate_coords,
        plate_normals,
        plate_weights,
        plate_pressure,
        plate_traction,
        ref_3d,
        normal_orientation="body_outward",
        subtract_reference_pressure=True,
    )

    plate_area = (x1 - x0) * (y1 - y0)
    plate_center = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), z_plate])
    expected_force_3d = tau * plate_area
    expected_moment_3d = np.cross(plate_center - origin_3d, expected_force_3d)

    assert bool(plate_loads.finite)
    np.testing.assert_allclose(plate_loads.surface_area, plate_area, rtol=1.0e-14)
    np.testing.assert_allclose(plate_loads.pressure_force, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(
        plate_loads.viscous_force, expected_force_3d, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        plate_loads.total_force, expected_force_3d, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        plate_loads.moment, expected_moment_3d, rtol=1.0e-14, atol=1.0e-14
    )

    # 2D Couette channel: bottom wall y = 0, top wall y = H, length L, shear tau_w = mu * U / H.
    length = 3.0
    height = 1.5
    viscosity = 0.25
    top_speed = 2.4
    tau_w = viscosity * top_speed / height
    s_ref, ws_ref = np.polynomial.legendre.leggauss(8)
    x_wall = 0.5 * length * (s_ref + 1.0)
    w_wall = 0.5 * length * ws_ref

    bottom_coords = np.stack((x_wall, np.zeros_like(x_wall)), axis=-1)
    top_coords = np.stack((x_wall, np.full_like(x_wall, height)), axis=-1)
    channel_coords = jnp.asarray(
        np.stack((bottom_coords, top_coords), axis=0), dtype=jnp.float64
    )
    channel_normals = jnp.asarray(
        np.stack(
            (
                np.broadcast_to(np.array([0.0, 1.0]), bottom_coords.shape),
                np.broadcast_to(np.array([0.0, -1.0]), top_coords.shape),
            ),
            axis=0,
        ),
        dtype=jnp.float64,
    )
    channel_weights = jnp.asarray(np.stack((w_wall, w_wall), axis=0), dtype=jnp.float64)
    channel_pressure = jnp.full(channel_weights.shape, 2.5, dtype=jnp.float64)
    channel_traction = jnp.asarray(
        np.stack(
            (
                np.broadcast_to(np.array([tau_w, 0.0]), bottom_coords.shape),
                np.broadcast_to(np.array([-tau_w, 0.0]), top_coords.shape),
            ),
            axis=0,
        ),
        dtype=jnp.float64,
    )
    ref_2d = _reference_2d(
        moment_origin=(0.37, -1.2),
        reference_pressure=1.0,
        reference_density=1.2,
        reference_velocity=3.0,
        reference_area=length,
        reference_length=height,
    )

    channel_loads = integrate_aerodynamic_surface_loads(
        channel_coords,
        channel_normals,
        channel_weights,
        channel_pressure,
        channel_traction,
        ref_2d,
        normal_orientation="body_outward",
        subtract_reference_pressure=True,
    )

    expected_couple = height * tau_w * length
    denom_2d = ref_2d.dynamic_pressure * ref_2d.reference_area
    assert bool(channel_loads.finite)
    assert channel_loads.moment.shape == ()
    assert channel_loads.moment_coefficients.shape == ()
    np.testing.assert_allclose(channel_loads.surface_area, 2.0 * length, rtol=1.0e-14)
    np.testing.assert_allclose(channel_loads.pressure_force, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(channel_loads.viscous_force, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(channel_loads.total_force, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(
        channel_loads.moment, expected_couple, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        channel_loads.moment_coefficients,
        expected_couple / (denom_2d * ref_2d.reference_length),
        rtol=1.0e-14,
        atol=1.0e-14,
    )


def test_normal_orientation_parity_with_compressible_surface_observation_plan() -> None:
    viscosity = 0.2
    system = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(viscosity, 0.0), 2
    )
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(8),
            phx.discretization.UniformCellAxisSpec(6),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0))))
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    extrapolation = phx.discretization.ExtrapolationBoundary()
    x_pair = phx.discretization.FiniteVolumeBoundaryPair(extrapolation, extrapolation)
    y_pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.asarray((0.0, 0.0))),
        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.asarray((1.0, 0.0))),
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(("x", "y"), (x_pair, y_pair))
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.RusanovFluxPlan(),
        viscous=phx.discretization.ViscousFluxPlan(),
    )
    dynamics = phx.discretization.PreparedFiniteVolumeDynamics(
        system, discretization, method, boundaries
    )
    reference = CompressibleAerodynamicReference(
        1.0,
        1.0,
        2.0,
        1.0,
        1.0,
        jnp.asarray((0.3, 0.4)),
        jnp.eye(2),
    )
    patches = (
        CompressibleSurfacePatchPlan(1, "lower", name="bottom"),
        CompressibleSurfacePatchPlan(1, "upper", name="top"),
    )
    plan = CompressibleSurfaceObservationPlan(dynamics, patches, reference)
    centers = dynamics.discretization.cell_centers
    primitive = jnp.stack(
        (
            jnp.ones(dynamics.discretization.cell_shape),
            centers[..., 1],
            jnp.zeros(dynamics.discretization.cell_shape),
            jnp.full(dynamics.discretization.cell_shape, 1.5),
        ),
        axis=-1,
    )
    state = system.primitive_to_conserved(primitive)
    fv_obs = plan.evaluate(0.0, state)
    assert bool(fv_obs.successful)

    # Check per-patch parity for both fluid_outward and body_outward orientations.
    for patch_obs in fv_obs.patches:
        fluid_normals = jnp.broadcast_to(
            patch_obs.trace.outward_normal, patch_obs.trace.face_coordinates.shape
        )
        loads_fluid = integrate_aerodynamic_surface_loads(
            patch_obs.trace.face_coordinates,
            fluid_normals,
            patch_obs.trace.face_measure,
            patch_obs.pressure,
            patch_obs.viscous_force_density,
            reference,
            normal_orientation="fluid_outward",
            subtract_reference_pressure=False,
        )
        loads_body = integrate_aerodynamic_surface_loads(
            patch_obs.trace.face_coordinates,
            -fluid_normals,
            patch_obs.trace.face_measure,
            patch_obs.pressure,
            patch_obs.viscous_force_density,
            reference,
            normal_orientation="body_outward",
            subtract_reference_pressure=False,
        )
        loads_flipped = integrate_aerodynamic_surface_loads(
            patch_obs.trace.face_coordinates,
            fluid_normals,
            patch_obs.trace.face_measure,
            patch_obs.pressure,
            patch_obs.viscous_force_density,
            reference,
            normal_orientation="body_outward",
            subtract_reference_pressure=False,
        )
        np.testing.assert_allclose(
            loads_fluid.pressure_force,
            patch_obs.integrated_pressure_force,
            rtol=1.0e-14,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            loads_fluid.viscous_force,
            patch_obs.integrated_viscous_force,
            rtol=1.0e-14,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            loads_fluid.total_force + patch_obs.force_balance_defect,
            patch_obs.integrated_total_force,
            rtol=1.0e-14,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            loads_body.pressure_force, loads_fluid.pressure_force, atol=1.0e-15
        )
        np.testing.assert_allclose(
            loads_body.viscous_force, loads_fluid.viscous_force, atol=1.0e-15
        )
        np.testing.assert_allclose(loads_body.moment, loads_fluid.moment, atol=1.0e-15)
        # Flipping orientation reverses pressure force but leaves viscous traction unchanged.
        np.testing.assert_allclose(
            loads_flipped.pressure_force, -loads_fluid.pressure_force, atol=1.0e-15
        )
        np.testing.assert_allclose(
            loads_flipped.viscous_force, loads_fluid.viscous_force, atol=1.0e-15
        )

    # Check combined surface parity with CompressibleSurfaceObservationPlan.evaluate.
    all_coords = jnp.concatenate(
        tuple(p.trace.face_coordinates for p in fv_obs.patches), axis=0
    )
    all_normals = jnp.concatenate(
        tuple(
            jnp.broadcast_to(p.trace.outward_normal, p.trace.face_coordinates.shape)
            for p in fv_obs.patches
        ),
        axis=0,
    )
    all_weights = jnp.concatenate(
        tuple(p.trace.face_measure for p in fv_obs.patches), axis=0
    )
    all_pressure = jnp.concatenate(tuple(p.pressure for p in fv_obs.patches), axis=0)
    all_viscous = jnp.concatenate(
        tuple(p.viscous_force_density for p in fv_obs.patches), axis=0
    )
    combined = integrate_aerodynamic_surface_loads(
        all_coords,
        all_normals,
        all_weights,
        all_pressure,
        all_viscous,
        reference,
        normal_orientation="fluid_outward",
        subtract_reference_pressure=False,
    )
    np.testing.assert_allclose(
        combined.pressure_force, fv_obs.integrated_pressure_force, atol=1.0e-14
    )
    np.testing.assert_allclose(
        combined.viscous_force, fv_obs.integrated_viscous_force, atol=1.0e-14
    )
    np.testing.assert_allclose(
        combined.total_force + fv_obs.force_balance_defect,
        fv_obs.integrated_total_force,
        atol=1.0e-14,
    )

    # Zero-defect Euler slip-wall check: total force, moment, and coefficients match identically.
    euler = phx.equations.EulerSystem(2)
    euler_disc = phx.discretization.FiniteVolumePlan(
        grid, component_names=euler.component_names
    ).prepare()
    slip = phx.discretization.SlipWallBoundary()
    slip_pair = phx.discretization.FiniteVolumeBoundaryPair(slip, slip)
    euler_dynamics = phx.discretization.PreparedFiniteVolumeDynamics(
        euler,
        euler_disc,
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.RusanovFluxPlan(),
        ),
        phx.discretization.FiniteVolumeBoundarySet(("x", "y"), (slip_pair, slip_pair)),
    )
    euler_plan = CompressibleSurfaceObservationPlan(
        euler_dynamics,
        (CompressibleSurfacePatchPlan(1, "lower", name="bottom"),),
        reference,
    )
    euler_centers = euler_dynamics.discretization.cell_centers
    euler_primitive = jnp.stack(
        (
            jnp.ones(euler_dynamics.discretization.cell_shape),
            jnp.zeros(euler_dynamics.discretization.cell_shape),
            jnp.zeros(euler_dynamics.discretization.cell_shape),
            1.2 + 0.5 * euler_centers[..., 0],
        ),
        axis=-1,
    )
    euler_obs = euler_plan.evaluate(0.0, euler.primitive_to_conserved(euler_primitive))
    assert bool(euler_obs.successful)
    np.testing.assert_allclose(euler_obs.force_balance_defect, 0.0, atol=1.0e-14)
    euler_patch = euler_obs.patches[0]
    euler_normals = jnp.broadcast_to(
        euler_patch.trace.outward_normal, euler_patch.trace.face_coordinates.shape
    )
    euler_loads = integrate_aerodynamic_surface_loads(
        euler_patch.trace.face_coordinates,
        euler_normals,
        euler_patch.trace.face_measure,
        euler_patch.pressure,
        euler_patch.viscous_force_density,
        reference,
        normal_orientation="fluid_outward",
        subtract_reference_pressure=False,
    )
    np.testing.assert_allclose(
        euler_loads.total_force, euler_obs.integrated_total_force, atol=1.0e-14
    )
    np.testing.assert_allclose(
        euler_loads.moment, euler_obs.integrated_moment, atol=1.0e-14
    )
    np.testing.assert_allclose(
        euler_loads.force_coefficients, euler_obs.force_coefficients, atol=1.0e-14
    )
    np.testing.assert_allclose(
        euler_loads.moment_coefficients, euler_obs.moment_coefficients, atol=1.0e-14
    )


def test_project_moment_to_aerodynamic_basis_3d_non_identity_rotation() -> None:
    basis = _rotation_3d(yaw=0.6, pitch=-0.45, roll=0.3)
    reference = _reference_3d(
        moment_origin=(0.2, -0.1, 0.3),
        basis=basis,
        reference_pressure=100.0,
        reference_density=1.2,
        reference_velocity=10.0,
        reference_area=2.0,
        reference_length=1.5,
    )
    coords = jnp.asarray(
        [[1.0, 0.5, -0.2], [0.4, -0.8, 0.7], [-0.3, 0.9, 1.1], [0.6, 0.2, -0.9]],
        dtype=jnp.float64,
    )
    normals = jnp.asarray(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0]],
        dtype=jnp.float64,
    )
    weights = jnp.asarray([0.5, 0.8, 1.2, 0.4], dtype=jnp.float64)
    pressure = jnp.asarray([104.0, 98.5, 112.0, 101.0], dtype=jnp.float64)
    traction = jnp.asarray(
        [[1.2, -0.5, 0.0], [0.0, 0.7, -0.3], [0.4, 0.0, 0.9], [-0.8, 0.6, 0.2]],
        dtype=jnp.float64,
    )

    world = integrate_aerodynamic_surface_loads(
        coords,
        normals,
        weights,
        pressure,
        traction,
        reference,
        project_moment_to_aerodynamic_basis=False,
    )
    projected = integrate_aerodynamic_surface_loads(
        coords,
        normals,
        weights,
        pressure,
        traction,
        reference,
        project_moment_to_aerodynamic_basis=True,
    )

    assert not np.allclose(world.moment, projected.moment)
    denom = reference.dynamic_pressure * reference.reference_area
    np.testing.assert_allclose(
        world.force_coefficients,
        (basis @ np.asarray(world.total_force)) / denom,
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(projected.total_force, world.total_force, atol=1.0e-14)
    np.testing.assert_allclose(
        projected.force_coefficients, world.force_coefficients, atol=1.0e-14
    )
    np.testing.assert_allclose(
        projected.moment, basis @ np.asarray(world.moment), rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        projected.moment_coefficients,
        basis @ np.asarray(world.moment_coefficients),
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        np.linalg.norm(projected.moment),
        np.linalg.norm(world.moment),
        rtol=1.0e-14,
    )


@pytest.mark.parametrize(
    ("dimension", "orientation", "project_moment"),
    [
        (2, "body_outward", False),
        (3, "body_outward", False),
        (3, "fluid_outward", True),
    ],
    ids=["2d-body", "3d-body-world", "3d-fluid-projected"],
)
def test_reverse_and_forward_ad_matches_central_finite_differences(
    dimension: Literal[2, 3],
    orientation: SurfaceNormalOrientation,
    project_moment: bool,
) -> None:
    if dimension == 2:
        reference = _reference_2d(
            moment_origin=(0.15, -0.25),
            basis=np.array(
                [[np.cos(0.35), np.sin(0.35)], [-np.sin(0.35), np.cos(0.35)]],
                dtype=np.float64,
            ),
            reference_pressure=10.0,
            reference_density=1.2,
            reference_velocity=4.0,
            reference_area=1.5,
            reference_length=0.8,
        )
        coords = jnp.asarray([[0.5, 0.2], [-0.4, 0.9], [0.7, -0.3]], dtype=jnp.float64)
        normals = jnp.asarray([[0.6, 0.8], [-0.8, 0.6], [0.0, -1.0]], dtype=jnp.float64)
        weights = jnp.asarray([0.4, 0.7, 0.5], dtype=jnp.float64)
        pressure = jnp.asarray([12.5, 9.2, 11.1], dtype=jnp.float64)
        traction = jnp.asarray([[0.3, -0.2], [0.4, 0.5], [-0.6, 0.1]], dtype=jnp.float64)
    else:
        reference = _reference_3d(
            moment_origin=(0.15, -0.25, 0.35),
            basis=_rotation_3d(0.5, -0.2, 0.3),
            reference_pressure=10.0,
            reference_density=1.2,
            reference_velocity=4.0,
            reference_area=1.5,
            reference_length=0.8,
        )
        coords = jnp.asarray(
            [
                [[0.5, 0.2, -0.1], [-0.4, 0.9, 0.3]],
                [[0.7, -0.3, 0.6], [-0.2, -0.5, -0.4]],
            ],
            dtype=jnp.float64,
        )
        normals = jnp.asarray(
            [
                [[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]],
                [[0.8, 0.0, -0.6], [0.0, -1.0, 0.0]],
            ],
            dtype=jnp.float64,
        )
        weights = jnp.asarray([[0.4, 0.7], [0.5, 0.3]], dtype=jnp.float64)
        pressure = jnp.asarray([[12.5, 9.2], [11.1, 8.7]], dtype=jnp.float64)
        traction = jnp.asarray(
            [
                [[0.3, -0.2, 0.4], [0.4, 0.5, -0.1]],
                [[-0.6, 0.1, 0.2], [0.2, -0.3, 0.7]],
            ],
            dtype=jnp.float64,
        )

    inputs = (coords, normals, weights, pressure, traction)

    def packed_loads(c: Array, n: Array, w: Array, p: Array, t: Array) -> Array:
        loads = integrate_aerodynamic_surface_loads(
            c,
            n,
            w,
            p,
            t,
            reference,
            normal_orientation=orientation,
            subtract_reference_pressure=True,
            project_moment_to_aerodynamic_basis=project_moment,
        )
        return jnp.concatenate(
            (
                loads.pressure_force,
                loads.viscous_force,
                loads.total_force,
                jnp.atleast_1d(loads.moment),
                loads.force_coefficients,
                jnp.atleast_1d(loads.moment_coefficients),
                jnp.atleast_1d(loads.surface_area),
            ),
            axis=0,
        )

    eager = packed_loads(*inputs)
    jitted = jax.jit(packed_loads)(*inputs)
    np.testing.assert_allclose(jitted, eager, rtol=1.0e-14, atol=1.0e-14)

    jac_rev = jax.jacrev(packed_loads, argnums=(0, 1, 2, 3, 4))(*inputs)
    jac_fwd = jax.jacfwd(packed_loads, argnums=(0, 1, 2, 3, 4))(*inputs)
    for argnum in range(5):
        fd = _central_difference_jacobian(packed_loads, inputs, argnum)
        np.testing.assert_allclose(
            jac_rev[argnum], jac_fwd[argnum], rtol=1.0e-12, atol=1.0e-12
        )
        np.testing.assert_allclose(jac_rev[argnum], fd, rtol=1.0e-7, atol=1.0e-7)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("dtype_name", "dimension", "sample_shape"),
    [
        ("float32", 2, ()),
        ("float32", 2, (4,)),
        ("float32", 3, (3, 4)),
        ("float32", 3, (2, 3, 4)),
        ("float64", 2, ()),
        ("float64", 2, (4,)),
        ("float64", 3, (3, 4)),
        ("float64", 3, (2, 3, 4)),
    ],
    ids=[
        "f32-2d-scalar",
        "f32-2d-1d",
        "f32-3d-2d",
        "f32-3d-3d",
        "f64-2d-scalar",
        "f64-2d-1d",
        "f64-3d-2d",
        "f64-3d-3d",
    ],
)
def test_strict_jax_dtypes_ranks_jit_and_ad(
    dtype_name: Literal["float32", "float64"],
    dimension: Literal[2, 3],
    sample_shape: tuple[int, ...],
) -> None:
    np_dtype = np.dtype(dtype_name)
    jnp_dtype = jnp.float32 if dtype_name == "float32" else jnp.float64
    rng = np.random.default_rng(17 + dimension + len(sample_shape))

    coords = jnp.asarray(rng.normal(size=(*sample_shape, dimension)), dtype=jnp_dtype)
    normals = jnp.asarray(rng.normal(size=(*sample_shape, dimension)), dtype=jnp_dtype)
    weights = jnp.asarray(rng.uniform(0.1, 1.5, size=sample_shape), dtype=jnp_dtype)
    pressure = jnp.asarray(rng.uniform(90.0, 110.0, size=sample_shape), dtype=jnp_dtype)
    traction = jnp.asarray(rng.normal(size=(*sample_shape, dimension)), dtype=jnp_dtype)

    reference = (
        _reference_2d(dtype=np_dtype)
        if dimension == 2
        else _reference_3d(basis=_rotation_3d(0.2, -0.3, 0.4))
    )

    eval_jit = jax.jit(
        lambda c, n, w, p, t: integrate_aerodynamic_surface_loads(
            c,
            n,
            w,
            p,
            t,
            reference,
            normal_orientation="body_outward",
            subtract_reference_pressure=True,
            project_moment_to_aerodynamic_basis=(dimension == 3),
        )
    )
    loads = eval_jit(coords, normals, weights, pressure, traction)

    assert loads.pressure_force.dtype == jnp_dtype
    assert loads.viscous_force.dtype == jnp_dtype
    assert loads.total_force.dtype == jnp_dtype
    assert loads.moment.dtype == jnp_dtype
    assert loads.force_coefficients.dtype == jnp_dtype
    assert loads.moment_coefficients.dtype == jnp_dtype
    assert loads.surface_area.dtype == jnp_dtype
    assert loads.finite.dtype == jnp.bool_
    assert bool(loads.finite)

    expected_moment_shape = () if dimension == 2 else (3,)
    assert loads.pressure_force.shape == (dimension,)
    assert loads.total_force.shape == (dimension,)
    assert loads.force_coefficients.shape == (dimension,)
    assert loads.moment.shape == expected_moment_shape
    assert loads.moment_coefficients.shape == expected_moment_shape
    assert loads.surface_area.shape == ()

    def objective(c: Array, n: Array, w: Array, p: Array, t: Array) -> Array:
        out = integrate_aerodynamic_surface_loads(
            c,
            n,
            w,
            p,
            t,
            reference,
            project_moment_to_aerodynamic_basis=(dimension == 3),
        )
        return jnp.sum(out.force_coefficients**2) + jnp.sum(out.moment_coefficients**2)

    grads = jax.grad(objective, argnums=(0, 1, 2, 3, 4))(
        coords, normals, weights, pressure, traction
    )
    for grad in grads:
        assert grad.dtype == jnp_dtype
        assert bool(jnp.all(jnp.isfinite(grad)))


@pytest.mark.strict_jax
def test_strict_jax_refuses_mixed_precision_and_reports_nonfinite() -> None:
    reference = _reference_3d()
    coords_f32 = jnp.zeros((3, 3), dtype=jnp.float32)
    normals_f32 = jnp.zeros((3, 3), dtype=jnp.float32)
    weights_f32 = jnp.ones((3,), dtype=jnp.float32)
    pressure_f64 = jnp.ones((3,), dtype=jnp.float64)
    traction_f32 = jnp.zeros((3, 3), dtype=jnp.float32)

    with pytest.raises(jax.dtypes.TypePromotionError):
        integrate_aerodynamic_surface_loads(
            coords_f32, normals_f32, weights_f32, pressure_f64, traction_f32, reference
        )

    pressure_nan = jnp.asarray([1.0, jnp.nan, 2.0], dtype=jnp.float32)
    loads_nan = integrate_aerodynamic_surface_loads(
        coords_f32, normals_f32, weights_f32, pressure_nan, traction_f32, reference
    )
    assert loads_nan.pressure_force.dtype == jnp.float32
    assert not bool(loads_nan.finite)


def test_invalid_selector_type_and_shape_refusals() -> None:
    ref_3d = _reference_3d()
    coords = jnp.zeros((4, 3), dtype=jnp.float64)
    normals = jnp.zeros((4, 3), dtype=jnp.float64)
    weights = jnp.ones((4,), dtype=jnp.float64)
    pressure = jnp.ones((4,), dtype=jnp.float64)
    traction = jnp.zeros((4, 3), dtype=jnp.float64)

    with pytest.raises(ValueError, match="normal_orientation"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            pressure,
            traction,
            ref_3d,
            # ty: ignore[invalid-argument-type]
            normal_orientation="inward",
        )

    with pytest.raises(TypeError):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            pressure,
            traction,
            # ty: ignore[invalid-argument-type]
            object(),
        )

    with pytest.raises(TypeError, match="subtract_reference_pressure"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            pressure,
            traction,
            ref_3d,
            # ty: ignore[invalid-argument-type]
            subtract_reference_pressure=1,
        )

    with pytest.raises(TypeError, match="project_moment_to_aerodynamic_basis"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            pressure,
            traction,
            ref_3d,
            # ty: ignore[invalid-argument-type]
            project_moment_to_aerodynamic_basis="yes",
        )

    with pytest.raises(ValueError, match="coordinates"):
        integrate_aerodynamic_surface_loads(
            jnp.asarray(1.0, dtype=jnp.float64),
            normals,
            weights,
            pressure,
            traction,
            ref_3d,
        )

    with pytest.raises(ValueError, match="coordinates"):
        integrate_aerodynamic_surface_loads(
            jnp.zeros((4, 2), dtype=jnp.float64),
            normals,
            weights,
            pressure,
            traction,
            ref_3d,
        )

    with pytest.raises(ValueError, match="normals"):
        integrate_aerodynamic_surface_loads(
            coords,
            jnp.zeros((3, 3), dtype=jnp.float64),
            weights,
            pressure,
            traction,
            ref_3d,
        )

    with pytest.raises(ValueError, match="area_weights"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            jnp.ones((4, 1), dtype=jnp.float64),
            pressure,
            traction,
            ref_3d,
        )

    with pytest.raises(ValueError, match="pressure"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            jnp.ones((5,), dtype=jnp.float64),
            traction,
            ref_3d,
        )

    with pytest.raises(ValueError, match="viscous_traction"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            pressure,
            jnp.zeros((4, 2), dtype=jnp.float64),
            ref_3d,
        )

    with pytest.raises(TypeError, match="real numeric array"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            weights,
            jnp.ones((4,), dtype=jnp.complex128),
            traction,
            ref_3d,
        )

    with pytest.raises(TypeError, match="real numeric array"):
        integrate_aerodynamic_surface_loads(
            coords,
            normals,
            jnp.ones((4,), dtype=jnp.bool_),
            pressure,
            traction,
            ref_3d,
        )


def test_rotated_aerodynamic_basis_force_coefficients_2d_and_3d() -> None:
    # 3D rotated basis with nonzero net force.
    basis_3d = _rotation_3d(yaw=0.7, pitch=-0.35, roll=0.4)
    ref_3d = _reference_3d(
        basis=basis_3d,
        reference_pressure=100.0,
        reference_density=1.2,
        reference_velocity=15.0,
        reference_area=2.4,
        reference_length=1.1,
    )
    coords_3d = jnp.asarray([[0.2, 0.3, 0.4], [-0.5, 0.7, 0.1]], dtype=jnp.float64)
    normals_3d = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]], dtype=jnp.float64)
    weights_3d = jnp.asarray([1.1, 0.9], dtype=jnp.float64)
    pressure_3d = jnp.asarray([118.0, 94.0], dtype=jnp.float64)
    traction_3d = jnp.asarray([[0.0, 2.5, -1.0], [1.8, -0.8, 0.6]], dtype=jnp.float64)
    loads_3d = integrate_aerodynamic_surface_loads(
        coords_3d, normals_3d, weights_3d, pressure_3d, traction_3d, ref_3d
    )
    denom_3d = ref_3d.dynamic_pressure * ref_3d.reference_area
    expected_cf_3d = (basis_3d @ np.asarray(loads_3d.total_force)) / denom_3d
    assert not np.allclose(
        loads_3d.force_coefficients, np.asarray(loads_3d.total_force) / denom_3d
    )
    np.testing.assert_allclose(
        loads_3d.force_coefficients, expected_cf_3d, rtol=1.0e-14, atol=1.0e-14
    )

    # 2D rotated basis with nonzero net force.
    theta = 0.55
    basis_2d = np.array(
        [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    ref_2d = _reference_2d(
        basis=basis_2d,
        reference_pressure=2.0,
        reference_density=1.5,
        reference_velocity=6.0,
        reference_area=1.8,
        reference_length=0.9,
    )
    coords_2d = jnp.asarray([[0.4, -0.2], [0.9, 0.6]], dtype=jnp.float64)
    normals_2d = jnp.asarray([[0.6, 0.8], [-1.0, 0.0]], dtype=jnp.float64)
    weights_2d = jnp.asarray([0.7, 1.3], dtype=jnp.float64)
    pressure_2d = jnp.asarray([5.5, 1.2], dtype=jnp.float64)
    traction_2d = jnp.asarray([[0.8, -0.6], [0.0, 1.4]], dtype=jnp.float64)
    loads_2d = integrate_aerodynamic_surface_loads(
        coords_2d, normals_2d, weights_2d, pressure_2d, traction_2d, ref_2d
    )
    denom_2d = ref_2d.dynamic_pressure * ref_2d.reference_area
    expected_cf_2d = (basis_2d @ np.asarray(loads_2d.total_force)) / denom_2d
    assert not np.allclose(
        loads_2d.force_coefficients, np.asarray(loads_2d.total_force) / denom_2d
    )
    np.testing.assert_allclose(
        loads_2d.force_coefficients, expected_cf_2d, rtol=1.0e-14, atol=1.0e-14
    )


def test_empty_zero_point_surface_returns_finite_zeros() -> None:
    ref_3d = _reference_3d()
    loads = integrate_aerodynamic_surface_loads(
        jnp.zeros((0, 3), dtype=jnp.float64),
        jnp.zeros((0, 3), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.float64),
        jnp.zeros((0, 3), dtype=jnp.float64),
        ref_3d,
    )
    assert bool(loads.finite) is True
    assert loads.pressure_force.shape == (3,)
    assert loads.viscous_force.shape == (3,)
    assert loads.total_force.shape == (3,)
    assert loads.moment.shape == (3,)
    assert loads.force_coefficients.shape == (3,)
    assert loads.moment_coefficients.shape == (3,)
    assert loads.surface_area.shape == ()
    np.testing.assert_array_equal(loads.pressure_force, np.zeros((3,)))
    np.testing.assert_array_equal(loads.viscous_force, np.zeros((3,)))
    np.testing.assert_array_equal(loads.total_force, np.zeros((3,)))
    np.testing.assert_array_equal(loads.moment, np.zeros((3,)))
    np.testing.assert_array_equal(loads.force_coefficients, np.zeros((3,)))
    np.testing.assert_array_equal(loads.moment_coefficients, np.zeros((3,)))
    assert float(loads.surface_area) == 0.0


def _sample_box_quadrature_state() -> phx.geometry.NURBSQuadratureState:
    si = phx.SpatialCoordinateContract.si()
    atlas = untrim_brep_model(
        brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 1.5), coordinate_contract=si)
    )
    plan = prepare_nurbs_quadrature(atlas, order=2)
    return plan.evaluate(atlas)


def _mock_prediction(
    q_state: phx.geometry.NURBSQuadratureState,
    fields: dict[str, tuple[Array, int | None]],
) -> OperatorPrediction:
    query = FunctionSamples(
        values=None,
        coordinates=q_state.coordinates,
        quadrature_weights=q_state.area_weights,
    )
    return OperatorPrediction(
        {
            name: OperatorFieldBatch(
                values,
                query_name="surface",
                spec=OperatorOutputSpec(
                    "scalar" if channels is None else channels,
                ),
            )
            for name, (values, channels) in fields.items()
        },
        {"surface": query},
        case_axes=(),
        case_shape=(),
    )


def test_aerodynamic_cad_surface_functional_inviscid_separate_and_packed() -> None:
    q_state = _sample_box_quadrature_state()
    n_pts = q_state.coordinates.shape[0]
    ref = _reference_3d(
        basis=_rotation_3d(0.3, -0.2, 0.1),
        reference_pressure=100.0,
        reference_density=1.2,
        reference_velocity=10.0,
        reference_area=2.0,
        reference_length=1.0,
    )
    pressure_1d = (
        100.0 + 5.0 * q_state.coordinates[:, 0] - 2.0 * q_state.coordinates[:, 2]
    )
    shear_3d = jnp.stack(
        (
            1.5 * jnp.ones((n_pts,), dtype=jnp.float64),
            -0.5 * q_state.coordinates[:, 1],
            0.25 * q_state.coordinates[:, 2],
        ),
        axis=-1,
    )
    dummy_state = DesignState(ParameterSchema(()), ())

    # 1. Inviscid mode (viscous_field_name=None) with both (N,) and (N, 1) pressure.
    inviscid_fn = AerodynamicCADSurfaceFunctional(
        ref,
        drag_axis=0,
        lift_axis=2,
        maximum_lift=0.4,
        pressure_field_name="p",
        viscous_field_name=None,
    )
    expected_inviscid = integrate_aerodynamic_surface_loads(
        q_state.coordinates,
        q_state.normals,
        q_state.area_weights,
        pressure_1d,
        jnp.zeros_like(q_state.coordinates),
        ref,
    )
    for pred in (
        _mock_prediction(q_state, {"p": (pressure_1d, None)}),
        _mock_prediction(q_state, {"p": (pressure_1d[:, None], 1)}),
    ):
        loads = inviscid_fn.loads(q_state, pred)
        np.testing.assert_allclose(loads.viscous_force, 0.0, atol=1.0e-15)
        np.testing.assert_allclose(
            loads.pressure_force, expected_inviscid.pressure_force, atol=1.0e-14
        )
        obj, eq, ineq = inviscid_fn(q_state, pred, dummy_state)
        assert eq.shape == (0,)
        assert ineq.shape == (1,)
        np.testing.assert_allclose(
            obj, expected_inviscid.force_coefficients[0], atol=1.0e-14
        )
        np.testing.assert_allclose(
            ineq[0], expected_inviscid.force_coefficients[2] - 0.4, atol=1.0e-14
        )

    # 2. Separate pressure & viscous field names with (N,) and (N, 1) pressure.
    sep_fn = AerodynamicCADSurfaceFunctional(
        ref,
        drag_axis=0,
        lift_axis=2,
        maximum_lift=None,
        pressure_field_name="surface_pressure",
        viscous_field_name="wall_shear",
    )
    expected_full = integrate_aerodynamic_surface_loads(
        q_state.coordinates,
        q_state.normals,
        q_state.area_weights,
        pressure_1d,
        shear_3d,
        ref,
    )
    for pred in (
        _mock_prediction(
            q_state,
            {"surface_pressure": (pressure_1d, None), "wall_shear": (shear_3d, 3)},
        ),
        _mock_prediction(
            q_state,
            {"surface_pressure": (pressure_1d[:, None], 1), "wall_shear": (shear_3d, 3)},
        ),
    ):
        loads = sep_fn.loads(q_state, pred)
        np.testing.assert_allclose(
            loads.total_force, expected_full.total_force, rtol=1.0e-14, atol=1.0e-14
        )
        obj, eq, ineq = sep_fn(q_state, pred, dummy_state)
        assert eq.shape == (0,) and ineq.shape == (0,)
        np.testing.assert_allclose(obj, expected_full.force_coefficients[0], atol=1.0e-14)

    # 3. Packed (N, 4) surface field (pressure_field_name == viscous_field_name).
    packed_fn = AerodynamicCADSurfaceFunctional(
        ref,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    packed_pred = _mock_prediction(
        q_state,
        {"surface": (jnp.concatenate((pressure_1d[:, None], shear_3d), axis=-1), 4)},
    )
    packed_loads = packed_fn.loads(q_state, packed_pred)
    np.testing.assert_allclose(
        packed_loads.total_force, expected_full.total_force, rtol=1.0e-14, atol=1.0e-14
    )


def test_aerodynamic_cad_surface_functional_refusals() -> None:
    ref = _reference_3d()
    q_state = _sample_box_quadrature_state()
    n_pts = q_state.coordinates.shape[0]

    # Constructor TypeError refusals.
    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        AerodynamicCADSurfaceFunctional(object())
    with pytest.raises(TypeError, match="drag_axis"):
        AerodynamicCADSurfaceFunctional(ref, drag_axis=True)
    with pytest.raises(TypeError, match="drag_axis"):
        # ty: ignore[invalid-argument-type]
        AerodynamicCADSurfaceFunctional(ref, drag_axis=0.5)
    with pytest.raises(TypeError, match="lift_axis"):
        AerodynamicCADSurfaceFunctional(ref, lift_axis=False)
    with pytest.raises(TypeError, match="maximum_lift"):
        AerodynamicCADSurfaceFunctional(ref, maximum_lift=True)
    with pytest.raises(TypeError, match="pressure_field_name"):
        # ty: ignore[invalid-argument-type]
        AerodynamicCADSurfaceFunctional(ref, pressure_field_name=123)
    with pytest.raises(TypeError, match="viscous_field_name"):
        # ty: ignore[invalid-argument-type]
        AerodynamicCADSurfaceFunctional(ref, viscous_field_name=123)
    with pytest.raises(TypeError, match="subtract_reference_pressure"):
        # ty: ignore[invalid-argument-type]
        AerodynamicCADSurfaceFunctional(ref, subtract_reference_pressure=1)

    # Constructor ValueError refusals.
    with pytest.raises(ValueError, match="drag_axis"):
        AerodynamicCADSurfaceFunctional(ref, drag_axis=-1)
    with pytest.raises(ValueError, match="drag_axis"):
        AerodynamicCADSurfaceFunctional(ref, drag_axis=3)
    with pytest.raises(ValueError, match="lift_axis"):
        AerodynamicCADSurfaceFunctional(ref, lift_axis=3)
    with pytest.raises(ValueError, match="distinct"):
        AerodynamicCADSurfaceFunctional(ref, drag_axis=1, lift_axis=1)
    with pytest.raises(ValueError, match="maximum_lift"):
        AerodynamicCADSurfaceFunctional(ref, maximum_lift=float("inf"))
    with pytest.raises(ValueError, match="maximum_lift"):
        AerodynamicCADSurfaceFunctional(ref, maximum_lift=float("nan"))
    with pytest.raises(ValueError, match="pressure_field_name"):
        AerodynamicCADSurfaceFunctional(ref, pressure_field_name="")
    with pytest.raises(ValueError, match="pressure_field_name"):
        AerodynamicCADSurfaceFunctional(ref, pressure_field_name="  ")
    with pytest.raises(ValueError, match="viscous_field_name"):
        AerodynamicCADSurfaceFunctional(ref, viscous_field_name="")
    with pytest.raises(ValueError, match="normal_orientation"):
        # ty: ignore[invalid-argument-type]
        AerodynamicCADSurfaceFunctional(ref, normal_orientation="inward")

    # Shape refusals at evaluation time.
    inviscid = AerodynamicCADSurfaceFunctional(
        ref, pressure_field_name="p", viscous_field_name=None
    )
    with pytest.raises(ValueError, match="Pressure field 'p'"):
        inviscid.loads(
            q_state, _mock_prediction(q_state, {"p": (jnp.ones((n_pts, 2)), 2)})
        )

    separate = AerodynamicCADSurfaceFunctional(
        ref, pressure_field_name="p", viscous_field_name="tau"
    )
    with pytest.raises(ValueError, match="Pressure field 'p'"):
        separate.loads(
            q_state,
            _mock_prediction(
                q_state,
                {"p": (jnp.ones((n_pts, 2)), 2), "tau": (jnp.zeros((n_pts, 3)), 3)},
            ),
        )

    packed = AerodynamicCADSurfaceFunctional(
        ref, pressure_field_name="s", viscous_field_name="s"
    )
    with pytest.raises(ValueError, match="Packed surface field 's'"):
        packed.loads(q_state, _mock_prediction(q_state, {"s": (jnp.ones((n_pts, 3)), 3)}))


@pytest.fixture(scope="module")
def sample_box_quadrature_state() -> phx.geometry.NURBSQuadratureState:
    return _sample_box_quadrature_state()


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_aerodynamic_cad_surface_functional_strict_jax(
    sample_box_quadrature_state: phx.geometry.NURBSQuadratureState,
    dtype_name: Literal["float32", "float64"],
) -> None:
    jnp_dtype = jnp.float32 if dtype_name == "float32" else jnp.float64
    q_state = jax.tree.map(
        lambda x: (
            x.astype(jnp_dtype)
            if isinstance(x, Array) and jnp.issubdtype(x.dtype, jnp.floating)
            else x
        ),
        sample_box_quadrature_state,
    )
    n_pts = q_state.coordinates.shape[0]
    ref = _reference_3d(basis=_rotation_3d(0.2, -0.1, 0.3))
    functional = AerodynamicCADSurfaceFunctional(
        ref,
        maximum_lift=0.2,
        pressure_field_name="p",
        viscous_field_name="tau",
    )
    dummy_state = DesignState(ParameterSchema(()), ())
    p0 = jnp.full((n_pts, 1), 101500.0, dtype=jnp_dtype)
    tau0 = jnp.ones((n_pts, 3), dtype=jnp_dtype)

    @jax.jit
    def eval_obj(p: Array, tau: Array) -> Array:
        pred = _mock_prediction(q_state, {"p": (p, 1), "tau": (tau, 3)})
        obj, _, ineq = functional(q_state, pred, dummy_state)
        return obj + jnp.sum(ineq**2)

    val = eval_obj(p0, tau0)
    gp, gtau = jax.grad(eval_obj, argnums=(0, 1))(p0, tau0)
    assert val.dtype == jnp_dtype
    assert gp.dtype == jnp_dtype and gtau.dtype == jnp_dtype
    assert bool(jnp.isfinite(val))
    assert bool(jnp.all(jnp.isfinite(gp))) and bool(jnp.all(jnp.isfinite(gtau)))
