#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import pi

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.equations import GLMIdealMHDSystem
from phydrax.geometry import MeshRegion
from phydrax.operators.integral import (
    LaplaceSingleLayerDP0Galerkin3D,
    LaplaceSingleLayerDP0GalerkinPolicy3D,
    partially_pivoted_aca,
    prepare_laplace_single_layer_dp0_3d,
    prepare_scalar_fmm_provider_3d,
    prepare_scalar_h2_matrix_provider_3d,
    prepare_scalar_h_matrix_provider_3d,
    ScalarFastPolicy3D,
)


def _rk4_step(
    state: Array,
    dt: float,
    rhs: Callable[[Array], Array],
) -> Array:
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _subdivided_octahedron_mesh(subdivisions: int = 2) -> MeshRegion:
    """Build a closed, watertight, outward-oriented unit-sphere triangle mesh."""
    vertices_list: list[tuple[float, float, float]] = [
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
    ]
    faces_list: list[tuple[int, int, int]] = [
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    ]
    for _ in range(subdivisions):
        edge_midpoints: dict[tuple[int, int], int] = {}
        next_faces: list[tuple[int, int, int]] = []

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in edge_midpoints:
                return edge_midpoints[key]
            va = np.asarray(vertices_list[a], dtype=np.float64)
            vb = np.asarray(vertices_list[b], dtype=np.float64)
            mid = 0.5 * (va + vb)
            mid = mid / float(np.linalg.norm(mid))
            index = len(vertices_list)
            vertices_list.append((float(mid[0]), float(mid[1]), float(mid[2])))
            edge_midpoints[key] = index
            return index

        for i0, i1, i2 in faces_list:
            m01 = midpoint(i0, i1)
            m12 = midpoint(i1, i2)
            m20 = midpoint(i2, i0)
            next_faces.extend(
                (
                    (i0, m01, m20),
                    (m01, i1, m12),
                    (m20, m12, i2),
                    (m01, m12, m20),
                )
            )
        faces_list = next_faces

    vertices = jnp.asarray(vertices_list, dtype=jnp.float64)
    faces = jnp.asarray(faces_list, dtype=jnp.int32)
    return MeshRegion(vertices, faces)


@pytest.fixture(scope="module")
def prepared_sphere_bem() -> LaplaceSingleLayerDP0Galerkin3D:
    region = _subdivided_octahedron_mesh(subdivisions=2)  # 128 faces
    galerkin_policy = LaplaceSingleLayerDP0GalerkinPolicy3D(
        regular_order=2,
        singular_order=2,
        near_order=2,
        near_ratio=1.0,
        absolute_tolerance=1.0e-1,
        relative_tolerance=1.0e-1,
        target_block_size=16,
        source_block_size=16,
    )
    return prepare_laplace_single_layer_dp0_3d(region, policy=galerkin_policy)


def _jump_initial_state(
    system: GLMIdealMHDSystem,
    cell_count: int = 128,
) -> tuple[Array, Array, float]:
    """Construct a 1-D 10x density jump with a wave crossing the discontinuity."""
    dx = 1.0 / cell_count
    x = (jnp.arange(cell_count, dtype=jnp.float64) + 0.5) * dx
    density = jnp.where(x < 0.5, 1.0, 10.0)
    pressure = jnp.ones_like(x)
    pulse = 0.35 * jnp.exp(-((x - 0.5) ** 2) / (2.0 * 0.06**2))
    bx = 0.5 + pulse
    by = 0.2 * jnp.ones_like(x)
    bz = jnp.zeros_like(x)

    primitive_base = jnp.stack(
        (
            density,
            jnp.zeros_like(x),
            jnp.zeros_like(x),
            jnp.zeros_like(x),
            pressure,
            bx,
            by,
            bz,
            jnp.zeros_like(x),
        ),
        axis=-1,
    )
    conserved_base = system.primitive_to_conserved(primitive_base)
    local_speed = system.local_cleaning_speed(conserved_base)
    psi_tilde_init = (
        0.25 * jnp.sin(4.0 * jnp.pi * x) * jnp.exp(-((x - 0.5) ** 2) / (2.0 * 0.08**2))
    )
    scalar_init = (
        psi_tilde_init
        if system.cleaning_formulation == "tricco-price"
        else local_speed * psi_tilde_init
    )
    state = conserved_base.at[..., 8].set(scalar_init)
    return state, local_speed, dx


@pytest.mark.strict_jax
def test_glm_mhd_tricco_price_energy_conservation_across_10x_density_jump() -> None:
    tricco = GLMIdealMHDSystem(
        1,
        cleaning_speed=1.0,
        damping_rate=0.0,
        cleaning_formulation="tricco-price",
    )
    dedner = GLMIdealMHDSystem(
        1,
        cleaning_speed=1.0,
        damping_rate=0.0,
        cleaning_formulation="dedner",
    )

    state_tp, speed, dx = _jump_initial_state(tricco)
    state_dd, speed_dd, _ = _jump_initial_state(dedner)
    np.testing.assert_allclose(np.asarray(speed), np.asarray(speed_dd), rtol=1e-14)
    speed_ratio = float(jnp.max(speed) / jnp.min(speed))
    assert speed_ratio > 3.0

    # Identical initial magnetic + cleaning energy in both formulations.
    energy0_tp = float(
        jnp.sum(tricco.magnetic_cleaning_energy(state_tp, cleaning_speed=speed)) * dx
    )
    energy0_dd = float(
        jnp.sum(dedner.magnetic_cleaning_energy(state_dd, cleaning_speed=speed)) * dx
    )
    np.testing.assert_allclose(energy0_tp, energy0_dd, rtol=1e-14, atol=1e-14)

    # 1. Exact semi-discrete energy conservation under non-dissipative central flux.
    rate_tp_central = tricco.cleaning_rate(
        state_tp, (dx,), cleaning_speed=speed, upwind=False, periodic=True
    )
    de_dt_tp = float(
        jnp.sum(
            state_tp[..., 5] * rate_tp_central[..., 5]
            + state_tp[..., 8] * rate_tp_central[..., 8]
        )
        * dx
    )
    assert abs(de_dt_tp) < 1e-13

    # Plain Dedner has a nonzero spurious energy rate across the 10x c_h^2 jump.
    rate_dd_central = dedner.cleaning_rate(
        state_dd, (dx,), cleaning_speed=speed, upwind=False, periodic=True
    )
    de_dt_dd = float(
        jnp.sum(
            state_dd[..., 5] * rate_dd_central[..., 5]
            + (state_dd[..., 8] / (speed**2)) * rate_dd_central[..., 8]
        )
        * dx
    )
    assert abs(de_dt_dd) > 1e-2

    # 2. Time-integrated central scheme: Tricco-Price conserves energy while Dedner grows.
    dt = 0.2 * dx / float(jnp.max(speed))
    u_tp = state_tp
    u_dd = state_dd
    max_energy_dd = energy0_dd
    for _ in range(40):
        u_tp = _rk4_step(
            u_tp,
            dt,
            lambda s: tricco.cleaning_rate(
                s, (dx,), cleaning_speed=speed, upwind=False, periodic=True
            ),
        )
        u_dd = _rk4_step(
            u_dd,
            dt,
            lambda s: dedner.cleaning_rate(
                s, (dx,), cleaning_speed=speed, upwind=False, periodic=True
            ),
        )
        e_dd = float(
            jnp.sum(dedner.magnetic_cleaning_energy(u_dd, cleaning_speed=speed)) * dx
        )
        max_energy_dd = max(max_energy_dd, e_dd)

    final_energy_tp = float(
        jnp.sum(tricco.magnetic_cleaning_energy(u_tp, cleaning_speed=speed)) * dx
    )
    assert abs(final_energy_tp - energy0_tp) / energy0_tp < 1e-7
    assert max_energy_dd > energy0_dd * 1.05

    # 3. Upwind Riemann flux across 10x jump: Tricco-Price is strictly energy non-increasing,
    #    whereas plain Dedner injects spurious energy even with upwind dissipation.
    u_tp_up = state_tp
    u_dd_up = state_dd
    prev_energy_tp = energy0_tp
    max_energy_dd_up = energy0_dd
    for _ in range(40):
        u_tp_up = _rk4_step(
            u_tp_up,
            dt,
            lambda s: tricco.cleaning_rate(
                s, (dx,), cleaning_speed=speed, upwind=True, periodic=True
            ),
        )
        u_dd_up = _rk4_step(
            u_dd_up,
            dt,
            lambda s: dedner.cleaning_rate(
                s, (dx,), cleaning_speed=speed, upwind=True, periodic=True
            ),
        )
        cur_energy_tp = float(
            jnp.sum(tricco.magnetic_cleaning_energy(u_tp_up, cleaning_speed=speed)) * dx
        )
        assert cur_energy_tp <= prev_energy_tp + 1e-12
        prev_energy_tp = cur_energy_tp
        cur_energy_dd = float(
            jnp.sum(dedner.magnetic_cleaning_energy(u_dd_up, cleaning_speed=speed)) * dx
        )
        max_energy_dd_up = max(max_energy_dd_up, cur_energy_dd)
    assert max_energy_dd_up > energy0_dd * 1.01

    # 4. Compressible dilation source term: d(psi_tilde)/dt = -v * d(psi_tilde)/dx - 0.5 * psi_tilde * div(v)
    n = 64
    hx = 1.0 / n
    grid_x = (jnp.arange(n, dtype=jnp.float64) + 0.5) * hx
    vel = 0.4 + 0.25 * jnp.sin(2.0 * jnp.pi * grid_x)
    div_v = (jnp.roll(vel, -1) - jnp.roll(vel, 1)) / (2.0 * hx)
    psi_t = jnp.cos(2.0 * jnp.pi * grid_x) + 0.3 * jnp.sin(4.0 * jnp.pi * grid_x)
    comp_state = jnp.zeros((n, 9), dtype=jnp.float64).at[:, 0].set(1.0).at[:, 4].set(1.0)
    comp_state = comp_state.at[:, 8].set(psi_t)
    adv_rate = -vel * (jnp.roll(psi_t, -1) - jnp.roll(psi_t, 1)) / (2.0 * hx)
    src_rate = tricco.damping_source(comp_state, velocity_divergence=div_v)[:, 8]
    total_rate = adv_rate + src_rate
    np.testing.assert_allclose(
        np.asarray(src_rate), np.asarray(-0.5 * psi_t * div_v), rtol=1e-14, atol=1e-14
    )
    assert abs(float(jnp.sum(psi_t * total_rate) * hx)) < 5e-3


@pytest.mark.strict_jax
def test_glm_mhd_tricco_price_eigenstructure_and_selector_validation() -> None:
    for formulation in ("tricco-price", "dedner"):
        system = GLMIdealMHDSystem(
            3,
            cleaning_speed=2.7,
            damping_rate=0.35,
            cleaning_formulation=formulation,
        )
        primitive = jnp.asarray(
            [1.2, 0.3, -0.2, 0.1, 1.5, 0.4, -0.3, 0.2, 0.5], dtype=jnp.float64
        )
        state = system.primitive_to_conserved(primitive)
        assert bool(system.admissible(state))

        for axis in range(3):
            left_eigs, right_eigs, eigenvalues = system.cleaning_eigensystem(axis)
            np.testing.assert_allclose(
                np.asarray(eigenvalues), np.asarray([-2.7, 2.7]), rtol=1e-14
            )
            np.testing.assert_allclose(
                np.asarray(left_eigs @ right_eigs), np.eye(2), atol=1e-14
            )
            if formulation == "tricco-price":
                np.testing.assert_allclose(
                    np.asarray(right_eigs.T @ right_eigs), np.eye(2), atol=1e-14
                )
            full_jacobian = jax.jacfwd(lambda u: system.physical_flux(u, axis))(state)
            idx = jnp.asarray([5 + axis, 8], dtype=jnp.int32)
            block_jacobian = full_jacobian[idx][:, idx]
            reconstructed = right_eigs @ jnp.diag(eigenvalues) @ left_eigs
            np.testing.assert_allclose(
                np.asarray(block_jacobian), np.asarray(reconstructed), atol=1e-14
            )
            lower, upper = system.signal_bounds(state, state, axis)
            assert float(upper) >= 2.7
            assert float(lower) <= -2.7

        normal = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
        n_lower, n_upper = system.normal_signal_bounds(state, state, normal)
        assert float(n_upper) >= 2.7
        assert float(n_lower) <= -2.7

    with pytest.raises(ValueError, match="cleaning_formulation"):
        # ty: ignore[invalid-argument-type]
        GLMIdealMHDSystem(2, cleaning_formulation="invalid")

    default_system = GLMIdealMHDSystem(2)
    assert default_system.cleaning_formulation == "tricco-price"
    with pytest.raises(ValueError, match="out of range"):
        default_system.cleaning_eigensystem(2)


@pytest.mark.strict_jax
def test_glm_mhd_zero_divergence_preservation_and_damping_decay() -> None:
    nx, ny = 16, 16
    dx, dy = 1.0 / nx, 1.0 / ny
    x = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * dx
    y = (jnp.arange(ny, dtype=jnp.float64) + 0.5) * dy
    xx, yy = jnp.meshgrid(x, y, indexing="ij")

    density = jnp.where(xx < 0.5, 1.0, 10.0)
    pressure = jnp.ones_like(xx)

    az = 0.2 * jnp.sin(2.0 * jnp.pi * xx) * jnp.sin(2.0 * jnp.pi * yy)
    bx_curl = (jnp.roll(az, -1, axis=1) - jnp.roll(az, 1, axis=1)) / (2.0 * dy)
    by_curl = -(jnp.roll(az, -1, axis=0) - jnp.roll(az, 1, axis=0)) / (2.0 * dx)

    def central_div(state_grid: Array) -> Array:
        dbx = (
            jnp.roll(state_grid[..., 5], -1, axis=0)
            - jnp.roll(state_grid[..., 5], 1, axis=0)
        ) / (2.0 * dx)
        dby = (
            jnp.roll(state_grid[..., 6], -1, axis=1)
            - jnp.roll(state_grid[..., 6], 1, axis=1)
        ) / (2.0 * dy)
        return dbx + dby

    system = GLMIdealMHDSystem(
        2, cleaning_speed=1.0, damping_rate=2.0, cleaning_formulation="tricco-price"
    )
    prim_curl = jnp.zeros((nx, ny, 9), dtype=jnp.float64)
    prim_curl = (
        prim_curl.at[..., 0]
        .set(density)
        .at[..., 4]
        .set(pressure)
        .at[..., 5]
        .set(bx_curl)
        .at[..., 6]
        .set(by_curl)
    )
    state_curl = system.primitive_to_conserved(prim_curl)
    speed = system.local_cleaning_speed(state_curl)
    assert float(jnp.max(jnp.abs(central_div(state_curl)))) < 1e-14

    rate_curl = system.cleaning_rate(
        state_curl, (dx, dy), cleaning_speed=speed, upwind=False, periodic=True
    )
    assert float(jnp.max(jnp.abs(rate_curl))) < 1e-14

    prim_shear = (
        prim_curl.at[..., 5]
        .set(0.3 * jnp.sin(2.0 * jnp.pi * yy))
        .at[..., 6]
        .set(0.25 * jnp.cos(2.0 * jnp.pi * xx))
    )
    state_shear = system.primitive_to_conserved(prim_shear)
    rate_shear = system.cleaning_rate(
        state_shear, (dx, dy), cleaning_speed=speed, upwind=True, periodic=True
    )
    assert float(jnp.max(jnp.abs(rate_shear))) < 1e-14

    monopole = 0.4 * jnp.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / (2.0 * 0.1**2))
    state_div = state_shear.at[..., 5].add(monopole)
    div0 = float(jnp.linalg.norm(central_div(state_div)))
    energy0 = float(
        jnp.sum(system.magnetic_cleaning_energy(state_div, cleaning_speed=speed))
        * dx
        * dy
    )
    dt = 0.25 * min(dx, dy) / float(jnp.max(speed))
    u = state_div
    prev_energy = energy0
    for _ in range(30):
        u = _rk4_step(
            u,
            dt,
            lambda s: system.cleaning_rate(
                s, (dx, dy), cleaning_speed=speed, upwind=True, periodic=True
            ),
        )
        cur_energy = float(
            jnp.sum(system.magnetic_cleaning_energy(u, cleaning_speed=speed)) * dx * dy
        )
        assert cur_energy <= prev_energy + 1e-12
        prev_energy = cur_energy
    div_final = float(jnp.linalg.norm(central_div(u)))
    assert div_final < 0.5 * div0


@pytest.mark.strict_jax
def test_glm_mhd_cleaning_rate_jit_and_grad_with_jax_spacing() -> None:
    system = GLMIdealMHDSystem(
        1,
        cleaning_speed=1.4,
        damping_rate=0.25,
        cleaning_formulation="tricco-price",
    )
    state, speed, dx = _jump_initial_state(system, cell_count=32)
    spacing_arr = jnp.asarray([dx], dtype=jnp.float64)

    ref_rate = system.cleaning_rate(state, (dx,), cleaning_speed=speed)
    jit_rate = jax.jit(lambda s, h, c: system.cleaning_rate(s, h, cleaning_speed=c))(
        state, spacing_arr, speed
    )
    np.testing.assert_allclose(np.asarray(jit_rate), np.asarray(ref_rate), atol=1e-14)

    @jax.jit
    def loss(h: Array) -> Array:
        rate = system.cleaning_rate(state, h, cleaning_speed=speed)
        return jnp.sum(rate * rate)

    grad_ad = jax.grad(loss)(spacing_arr)
    eps = jnp.asarray([1e-6], dtype=jnp.float64)
    grad_fd = (loss(spacing_arr + eps) - loss(spacing_arr - eps)) / (2.0 * eps[0])
    np.testing.assert_allclose(
        np.asarray(grad_ad), np.asarray([grad_fd]), rtol=1e-6, atol=1e-8
    )

    with pytest.raises(ValueError, match="positive"):
        system.cleaning_rate(state, jnp.asarray([-dx], dtype=jnp.float64))

    bad_jit = jax.jit(lambda s, h: system.cleaning_rate(s, h))(
        state, jnp.asarray([0.0], dtype=jnp.float64)
    )
    assert bool(jnp.all(jnp.isnan(bad_jit[..., 5])))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("kernel_kind", "tolerance"),
    [
        ("laplace", 1.0e-6),
        ("laplace", 1.0e-10),
        ("yukawa", 1.0e-8),
        ("helmholtz", 1.0e-8),
    ],
    ids=["laplace-1e-6", "laplace-1e-10", "yukawa-1e-8", "helmholtz-1e-8"],
)
def test_partially_pivoted_aca_rank_recovery_3d_kernels(
    kernel_kind: str,
    tolerance: float,
) -> None:
    rng = np.random.default_rng(20261128)
    targets = rng.uniform(0.0, 1.0, size=(48, 3))
    sources = rng.uniform(0.0, 1.0, size=(52, 3)) + np.asarray([3.8, 0.2, -0.1])

    def eval_pair(x_pts: np.ndarray, y_pts: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(x_pts - y_pts, axis=-1)
        if kernel_kind == "laplace":
            return 1.0 / (4.0 * pi * r)
        if kernel_kind == "yukawa":
            return np.exp(-1.5 * r) / (4.0 * pi * r)
        if kernel_kind == "helmholtz":
            return np.exp(1j * 2.0 * r) / (4.0 * pi * r)
        raise ValueError(f"Unexpected kernel_kind {kernel_kind!r}.")

    exact_block = eval_pair(targets[:, None, :], sources[None, :, :])
    exact_sv = np.linalg.svd(exact_block, compute_uv=False)
    total_energy = float(np.sum(exact_sv**2))
    tail_energy = np.cumsum(exact_sv[::-1] ** 2)[::-1]
    optimal_rank = 1
    for k in range(1, exact_sv.size + 1):
        rem = float(tail_energy[k]) if k < exact_sv.size else 0.0
        if np.sqrt(rem / total_energy) <= tolerance:
            optimal_rank = k
            break

    aca = partially_pivoted_aca(
        targets.shape[0],
        sources.shape[0],
        lambda row: eval_pair(targets[row : row + 1], sources),
        lambda col: eval_pair(targets, sources[col : col + 1]),
        tolerance=tolerance,
        maximum_rank=42,
        recompress=True,
    )

    assert aca.converged
    assert aca.row_evaluations < targets.shape[0]
    assert aca.column_evaluations < sources.shape[0]
    assert aca.rank <= aca.aca_rank
    assert aca.rank <= optimal_rank + 4

    approx = np.asarray(aca.left_factor) @ np.asarray(aca.right_factor).T
    rel_error = float(np.linalg.norm(exact_block - approx) / np.linalg.norm(exact_block))
    assert rel_error <= tolerance


@pytest.mark.strict_jax
def test_partially_pivoted_aca_exact_low_rank_and_zero_blocks() -> None:
    rng = np.random.default_rng(7)
    u_true = rng.normal(size=(30, 3))
    v_true = rng.normal(size=(35, 3))
    exact = u_true @ v_true.T

    aca = partially_pivoted_aca(
        30,
        35,
        lambda row: exact[row],
        lambda col: exact[:, col],
        tolerance=1e-12,
        maximum_rank=16,
        recompress=True,
    )
    assert aca.converged
    assert aca.rank == 3
    approx = np.asarray(aca.left_factor) @ np.asarray(aca.right_factor).T
    assert float(np.linalg.norm(exact - approx) / np.linalg.norm(exact)) < 1e-12

    zero_aca = partially_pivoted_aca(
        20,
        24,
        lambda _row: np.zeros((24,), dtype=np.float64),
        lambda _col: np.zeros((20,), dtype=np.float64),
        tolerance=1e-10,
        maximum_rank=10,
        recompress=True,
    )
    assert zero_aca.converged
    assert zero_aca.rank == 0
    assert zero_aca.left_factor.shape == (20, 0)
    assert zero_aca.right_factor.shape == (24, 0)


@pytest.mark.parametrize("formulation", ["strong", "weak"])
def test_nested_h2_fmm_and_h_matrix_duality_and_direct_bem_accuracy(
    prepared_sphere_bem: LaplaceSingleLayerDP0Galerkin3D,
    formulation: str,
) -> None:
    prepared = prepared_sphere_bem
    direct_op = (
        prepared.strong_operator if formulation == "strong" else prepared.weak_operator
    )

    rng = np.random.default_rng(42)
    x_real = jnp.asarray(rng.normal(size=(prepared.face_count,)), dtype=jnp.float64)
    y_real = jnp.asarray(rng.normal(size=(prepared.face_count,)), dtype=jnp.float64)
    x_multi = jnp.asarray(rng.normal(size=(prepared.face_count, 3)), dtype=jnp.float64)
    x_complex = jnp.asarray(
        rng.normal(size=(prepared.face_count,))
        + 1j * rng.normal(size=(prepared.face_count,)),
        dtype=jnp.complex128,
    )
    y_complex = jnp.asarray(
        rng.normal(size=(prepared.face_count,))
        + 1j * rng.normal(size=(prepared.face_count,)),
        dtype=jnp.complex128,
    )
    direct_ref = direct_op.mv(x_real)

    configs = (
        (
            "h-matrix",
            prepare_scalar_h_matrix_provider_3d,
            ScalarFastPolicy3D(
                tolerance=1.0e-6,
                leaf_size=8,
                admissibility=1.8,
                maximum_rank=28,
                formulation=formulation,
            ),
        ),
        (
            "h2-matrix",
            prepare_scalar_h2_matrix_provider_3d,
            ScalarFastPolicy3D(
                tolerance=1.0e-3,
                leaf_size=8,
                admissibility=1.8,
                interpolation_order=4,
                maximum_rank=35,
                formulation=formulation,
            ),
        ),
        (
            "fmm",
            prepare_scalar_fmm_provider_3d,
            ScalarFastPolicy3D(
                tolerance=1.0e-3,
                leaf_size=8,
                admissibility=1.8,
                interpolation_order=4,
                maximum_rank=35,
                formulation=formulation,
            ),
        ),
    )

    for expected_algo, builder, policy in configs:
        provider = builder(prepared, policy)
        assert provider.algorithm == expected_algo
        assert provider.evidence.maximum_depth >= 3
        assert provider.evidence.far_block_count >= 20
        assert provider.evidence.exact_near_block_count > 0
        assert not provider.evidence.global_dense_materialized
        if expected_algo in ("h2-matrix", "fmm"):
            assert provider.h2_plan is not None
            assert len(provider.h2_plan.transfer_levels) >= 3
            assert provider.evidence.maximum_nested_transfer_defect < 1e-13

        # Accuracy vs direct prepared BEM action.
        fast_mv = provider.mv(x_real)
        rel_err = float(
            jnp.linalg.norm(fast_mv - direct_ref) / jnp.linalg.norm(direct_ref)
        )
        assert rel_err <= policy.tolerance

        # Multi-RHS parity and JIT execution.
        jitted_mv = eqx.filter_jit(provider.mv)
        fast_multi = jitted_mv(x_multi)
        for col in range(3):
            np.testing.assert_allclose(
                np.asarray(fast_multi[:, col]),
                np.asarray(provider.mv(x_multi[:, col])),
                rtol=1e-13,
                atol=1e-13,
            )

        # Real algebraic transpose duality <A x, y> == <x, A^T y> to 1e-12.
        lhs_real = float(y_real @ provider.mv(x_real))
        rhs_real = float(x_real @ provider.transpose_mv(y_real))
        assert abs(lhs_real - rhs_real) <= 1e-12 * max(abs(lhs_real), 1.0)

        # Complex Hermitian adjoint duality <A x, y> == <x, A^H y> to 1e-12.
        lhs_complex = complex(jnp.vdot(y_complex, provider.mv(x_complex)))
        rhs_complex = complex(jnp.vdot(provider.adjoint_mv(y_complex), x_complex))
        assert abs(lhs_complex - rhs_complex) <= 1e-12 * max(abs(lhs_complex), 1.0)

        # LinearOperator wrapper parity.
        linop = provider.as_linear_operator()
        np.testing.assert_allclose(
            np.asarray(linop.mv(x_real)), np.asarray(fast_mv), rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            np.asarray(linop.transpose_mv(y_real)),
            np.asarray(provider.transpose_mv(y_real)),
            rtol=1e-14,
            atol=1e-14,
        )


@pytest.mark.strict_jax
def test_nested_h2_xla_jaxpr_scales_with_depth_not_block_count(
    prepared_sphere_bem: LaplaceSingleLayerDP0Galerkin3D,
) -> None:
    prepared = prepared_sphere_bem
    x = jnp.ones((prepared.face_count,), dtype=jnp.float64)

    h2_provider = prepare_scalar_h2_matrix_provider_3d(
        prepared,
        ScalarFastPolicy3D(
            tolerance=2.0e-3,
            leaf_size=8,
            admissibility=1.8,
            interpolation_order=3,
            maximum_rank=24,
            formulation="strong",
        ),
    )
    h_provider = prepare_scalar_h_matrix_provider_3d(
        prepared,
        ScalarFastPolicy3D(
            tolerance=1.0e-5,
            leaf_size=8,
            admissibility=1.8,
            maximum_rank=24,
            formulation="strong",
        ),
    )

    total_blocks = (
        h2_provider.evidence.far_block_count + h2_provider.evidence.exact_near_block_count
    )
    assert total_blocks > 80

    h2_jaxpr = jax.make_jaxpr(h2_provider.mv)(x)
    h_jaxpr = jax.make_jaxpr(h_provider.mv)(x)
    h2_primitives = {eqn.primitive.name for eqn in h2_jaxpr.jaxpr.eqns}
    h_primitives = {eqn.primitive.name for eqn in h_jaxpr.jaxpr.eqns}
    assert "scan" in h2_primitives
    assert "scan" in h_primitives
    assert len(h2_jaxpr.jaxpr.eqns) < total_blocks
    assert len(h_jaxpr.jaxpr.eqns) < total_blocks
