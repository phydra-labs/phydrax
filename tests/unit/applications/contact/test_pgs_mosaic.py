#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""World-batched whitened Matrix-Free Block-PGS primitive & Mosaic GPU lowering."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from phydrax.applications.contact._pgs_mosaic import (
    _admitted_mosaic,
    _pgs_whitened_reference,
    _solve_2d_disk_scalar,
    pgs_whitened_sweep,
)
from phydrax.ein import contract


def _sample_whitened_problem(
    dtype: DTypeLike = jnp.float64,
) -> tuple[jax.Array, ...]:
    z_values = jnp.asarray(
        [
            [
                [1.0, 0.25, 0.0],
                [0.0, 0.8, 0.2],
                [0.0, 0.1, 0.9],
            ],
            [
                [0.5, 0.7, 0.1],
                [0.2, 0.0, 0.6],
                [0.0, 0.4, 0.5],
            ],
        ],
        dtype=dtype,
    )
    z_dofs = jnp.asarray([[0, 1, 2], [0, 1, 2]], dtype=jnp.int32)
    z_mask = jnp.asarray([[True, True, True], [True, True, True]], dtype=jnp.bool_)
    diag = contract("cik,cjk->cij", z_values, z_values)
    free = jnp.asarray([[-1.5, 0.8, -0.4], [-0.9, -0.3, 0.5]], dtype=dtype)
    compliance = jnp.zeros((2, 3), dtype=dtype)
    friction = jnp.asarray([0.4, 0.6], dtype=dtype)
    adhesion = jnp.asarray([0.0, 0.2], dtype=dtype)
    valid = jnp.asarray([True, True], dtype=jnp.bool_)
    initial = jnp.zeros((2, 3), dtype=dtype)
    return (
        z_values,
        z_dofs,
        z_mask,
        diag,
        free,
        compliance,
        friction,
        adhesion,
        valid,
        initial,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pgs_whitened_sweep_matches_kkt_and_supports_vmap_and_ad(
    dtype: DTypeLike,
) -> None:
    operands = _sample_whitened_problem(dtype)
    z_val, z_dofs, z_mask, diag, free, comp, fric, adh, valid, init = operands

    imp, mom = jax.jit(
        lambda *args: pgs_whitened_sweep(
            *args, dof_count=3, iterations=80, symmetric=True
        )
    )(*operands)

    # Check whitened momentum identity y == Z^T p.
    expected_y = contract("cik,ci->k", z_val, imp)
    tol = 1.0e-5 if dtype == jnp.float32 else 1.0e-11
    np.testing.assert_allclose(np.asarray(mom), np.asarray(expected_y), atol=tol)

    # Check physical complementarity and Coulomb cone with adhesion shift.
    vel = free + contract("cik,k->ci", z_val, mom)
    shifted_n = imp[:, 0] + adh
    assert bool(jnp.all(shifted_n >= -tol))
    assert bool(jnp.all(vel[:, 0] >= -1.0e-3))
    assert bool(jnp.all(jnp.abs(shifted_n * vel[:, 0]) <= 1.0e-3))
    t_norm = jnp.sqrt(jnp.sum(imp[:, 1:] ** 2, axis=-1))
    assert bool(jnp.all(t_norm <= fric * shifted_n + 1.0e-4))

    # World batching via vmap with shared topology/factors and per-world free velocity.
    worlds = 8
    scales = jnp.linspace(0.5, 1.5, worlds, dtype=dtype)
    batched_free = scales[:, None, None] * free[None, :, :]
    batched_imp, batched_mom = jax.jit(
        jax.vmap(
            lambda f_w: pgs_whitened_sweep(
                z_val,
                z_dofs,
                z_mask,
                diag,
                f_w,
                comp,
                fric,
                adh,
                valid,
                init,
                dof_count=3,
                iterations=24,
            )
        )
    )(batched_free)
    ref_imp, ref_mom = _pgs_whitened_reference(
        z_val[None],
        z_dofs[None],
        z_mask[None],
        diag[None],
        batched_free,
        comp[None],
        fric[None],
        adh[None],
        valid[None],
        init[None],
        dof_count=3,
        iterations=24,
        relaxation=1.0,
        regularization=1.0e-12,
        symmetric=False,
    )
    np.testing.assert_allclose(np.asarray(batched_imp), np.asarray(ref_imp), atol=tol)
    np.testing.assert_allclose(np.asarray(batched_mom), np.asarray(ref_mom), atol=tol)

    # Differentiability via JVP/grad through the canonical reference.
    if dtype == jnp.float64:

        def loss(f_in: jax.Array) -> jax.Array:
            p_out, _ = pgs_whitened_sweep(
                z_val,
                z_dofs,
                z_mask,
                diag,
                f_in,
                comp,
                fric,
                adh,
                valid,
                init,
                dof_count=3,
                iterations=12,
            )
            return jnp.sum(p_out * p_out)

        grad_f = jax.grad(loss)(free)
        assert bool(jnp.all(jnp.isfinite(grad_f)))
        eps = 1.0e-6
        direction = jnp.ones_like(free) * 0.1
        fd = (loss(free + eps * direction) - loss(free - eps * direction)) / (2.0 * eps)
        ad_dir = jnp.sum(grad_f * direction)
        assert float(ad_dir) == pytest.approx(float(fd), rel=1.0e-4, abs=1.0e-5)


def test_pgs_mosaic_static_admission_and_invalid_controls() -> None:
    operands = tuple(arr[None] for arr in _sample_whitened_problem(jnp.float64))
    assert _admitted_mosaic(operands, dof_count=3, iterations=16)
    assert not _admitted_mosaic(operands, dof_count=3, iterations=999)
    assert not _admitted_mosaic(operands, dof_count=999, iterations=16)

    with pytest.raises(ValueError, match="relaxation"):
        pgs_whitened_sweep(*_sample_whitened_problem(), dof_count=3, relaxation=2.5)
    with pytest.raises(ValueError, match="dof_count"):
        pgs_whitened_sweep(*_sample_whitened_problem(), dof_count=-1)


@pytest.mark.strict_jax
def test_pgs_whitened_sweep_compliance_on_diagonal_blocks() -> None:
    z_val, z_dofs, z_mask, diag, free, _, fric, adh, valid, init = (
        _sample_whitened_problem(jnp.float64)
    )
    comp = jnp.asarray([[0.25, 0.4, 0.6], [0.15, 0.3, 0.5]], dtype=jnp.float64)
    # Increase friction so contact 0 sticks tangentially, exposing tangential compliance.
    fric_stick = jnp.asarray([2.0, 0.6], dtype=jnp.float64)
    imp, mom = jax.jit(
        lambda: pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            free,
            comp,
            fric_stick,
            adh,
            valid,
            init,
            dof_count=3,
            iterations=120,
            symmetric=True,
        )
    )()
    law_vel = free + comp * imp + contract("cik,k->ci", z_val, mom)
    shifted_n = imp[:, 0] + adh
    assert bool(jnp.all(shifted_n >= -1.0e-10))
    assert bool(jnp.all(law_vel[:, 0] >= -1.0e-9))
    assert bool(jnp.all(jnp.abs(shifted_n * law_vel[:, 0]) <= 1.0e-9))
    # Contact 1 sticks: tangential law velocity including compliance vanishes to machine precision.
    np.testing.assert_allclose(np.asarray(law_vel[1, 1:]), 0.0, atol=1.0e-9)
    t_norm = jnp.sqrt(jnp.sum(imp[:, 1:] ** 2, axis=-1))
    assert bool(jnp.all(t_norm <= fric_stick * shifted_n + 1.0e-9))
    # Contact 0 slides: tangential impulse is on the cone boundary, anti-parallel to compliant law velocity.
    slip0 = float(jnp.linalg.norm(law_vel[0, 1:]))
    assert slip0 > 1.0e-2
    expected_t0 = -fric_stick[0] * shifted_n[0] * law_vel[0, 1:] / slip0
    np.testing.assert_allclose(
        np.asarray(imp[0, 1:]), np.asarray(expected_t0), atol=1.0e-9
    )


@pytest.mark.strict_jax
def test_solve_2d_disk_rank1_interior_zero_rhs_underflow_and_exact_ad() -> None:
    reg = jnp.asarray(1.0e-12, dtype=jnp.float64)

    # 1. Rank-1 interior: G_tt = 2.5 * v v^T with b parallel to v inside disk.
    theta = 0.6
    vx, vy = float(np.cos(theta)), float(np.sin(theta))
    g00 = jnp.asarray(2.5 * vx * vx, dtype=jnp.float64)
    g01 = jnp.asarray(2.5 * vx * vy, dtype=jnp.float64)
    g11 = jnp.asarray(2.5 * vy * vy, dtype=jnp.float64)
    b0 = jnp.asarray(0.5 * vx, dtype=jnp.float64)
    b1 = jnp.asarray(0.5 * vy, dtype=jnp.float64)
    rad = jnp.asarray(1.0, dtype=jnp.float64)
    t0, t1 = _solve_2d_disk_scalar(g00, g01, g11, b0, b1, rad, reg)
    np.testing.assert_allclose(
        (float(t0), float(t1)), (-0.2 * vx, -0.2 * vy), atol=1.0e-12
    )
    grads_r1 = jax.grad(
        lambda x: sum(_solve_2d_disk_scalar(x[0], x[1], x[2], x[3], x[4], x[5], reg))
    )(jnp.asarray([g00, g01, g11, b0, b1, rad], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(grads_r1)))

    # 2. Zero RHS b_t = 0 never produces NaN gradients across full-rank, rank-1, and zero G.
    for mat in (
        (2.0, 0.0, 2.0),
        (2.5 * vx * vx, 2.5 * vx * vy, 2.5 * vy * vy),
        (0.0, 0.0, 0.0),
    ):
        vec = jnp.asarray([mat[0], mat[1], mat[2], 0.0, 0.0, 1.0], dtype=jnp.float64)
        out0, out1 = _solve_2d_disk_scalar(
            vec[0], vec[1], vec[2], vec[3], vec[4], vec[5], reg
        )
        np.testing.assert_allclose((float(out0), float(out1)), (0.0, 0.0), atol=1.0e-14)
        g_zero = jax.grad(
            lambda x: sum(_solve_2d_disk_scalar(x[0], x[1], x[2], x[3], x[4], x[5], reg))
        )(vec)
        assert bool(jnp.all(jnp.isfinite(g_zero)))

    # 3. Kahan/Wilkinson eigenvector avoids underflow when g00 < g11 and |g01| is tiny.
    for dt_case, tiny_off in ((jnp.float64, 1.0e-160), (jnp.float32, 1.0e-25)):
        reg_dt = jnp.asarray(1.0e-12, dtype=dt_case)
        u0, u1 = _solve_2d_disk_scalar(
            jnp.asarray(1.0, dtype=dt_case),
            jnp.asarray(tiny_off, dtype=dt_case),
            jnp.asarray(2.0, dtype=dt_case),
            jnp.asarray(3.0, dtype=dt_case),
            jnp.asarray(-4.0, dtype=dt_case),
            jnp.asarray(0.5, dtype=dt_case),
            reg_dt,
        )
        assert bool(jnp.isfinite(u0)) and bool(jnp.isfinite(u1))
        np.testing.assert_allclose(
            float(jnp.hypot(u0, u1)), 0.5, rtol=1.0e-5, atol=1.0e-6
        )

    # 4. Exact AD vs central FD wrt (g00, g01, g11, b0, b1, r) at diagonal AND isotropic G_tt.
    weights = jnp.asarray([1.3, -0.7], dtype=jnp.float64)

    def disk_loss(params: jax.Array) -> jax.Array:
        s0, s1 = _solve_2d_disk_scalar(
            params[0], params[1], params[2], params[3], params[4], params[5], reg
        )
        return weights[0] * s0 + weights[1] * s1

    for params_tuple in (
        (2.0, 0.0, 2.0, 4.0, -3.0, 0.5),  # isotropic boundary
        (2.0, 0.0, 2.0, 0.3, -0.4, 1.5),  # isotropic interior
        (1.0, 0.0, 3.0, 3.0, -2.0, 0.6),  # diagonal (g00 < g11) boundary
        (3.0, 0.0, 1.0, 0.4, -0.2, 1.5),  # diagonal (g00 > g11) interior
    ):
        params = jnp.asarray(params_tuple, dtype=jnp.float64)
        grad_ad = jax.grad(disk_loss)(params)
        assert bool(jnp.all(jnp.isfinite(grad_ad)))
        eps = 1.0e-6
        grad_fd = np.zeros((6,), dtype=np.float64)
        for k in range(6):
            delta = jnp.zeros((6,), dtype=jnp.float64).at[k].set(eps)
            grad_fd[k] = float(disk_loss(params + delta) - disk_loss(params - delta)) / (
                2.0 * eps
            )
        np.testing.assert_allclose(np.asarray(grad_ad), grad_fd, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.strict_jax
def test_pgs_whitened_relaxation_projection_dof0_vmap_and_validation() -> None:
    operands = _sample_whitened_problem(jnp.float64)
    z_val, z_dofs, z_mask, diag, free, comp, fric, adh, valid, _ = operands

    # 1. Relaxation projection: over-relaxation (omega=1.6) & shrinking-cone warm-start stay inside disk.
    warm_large = jnp.asarray([[0.5, 5.0, -4.0], [0.5, -3.0, 4.0]], dtype=jnp.float64)
    for omega in (0.5, 1.6):
        imp_rel, _ = pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            free,
            comp,
            fric,
            adh,
            valid,
            warm_large,
            dof_count=3,
            iterations=1,
            relaxation=omega,
        )
        rad = fric * jnp.maximum(imp_rel[:, 0] + adh, 0.0)
        t_norm = jnp.sqrt(jnp.sum(imp_rel[:, 1:] ** 2, axis=-1))
        assert bool(jnp.all(t_norm <= rad + 1.0e-12))

    # 2. dof_count == 0 with contact_count > 0 runs cleanly under jax.jit without gather crash.
    z_empty_dof = jnp.zeros((2, 3, 1), dtype=jnp.float64)
    dofs_zero = jnp.zeros((2, 1), dtype=jnp.int32)
    mask_false = jnp.zeros((2, 1), dtype=jnp.bool_)
    diag_eye = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (2, 3, 3))
    imp0, mom0 = jax.jit(
        lambda: pgs_whitened_sweep(
            z_empty_dof,
            dofs_zero,
            mask_false,
            diag_eye,
            free,
            comp,
            fric,
            adh,
            valid,
            jnp.zeros((2, 3), dtype=jnp.float64),
            dof_count=0,
            iterations=8,
        )
    )()
    assert imp0.shape == (2, 3) and mom0.shape == (0,)
    assert bool(jnp.all(jnp.isfinite(imp0)))

    # 3. vmap with base_worlds == 1 and non-zero batch dim (in_axes=1).
    worlds = 5
    scales = jnp.linspace(0.6, 1.4, worlds, dtype=jnp.float64)
    free_axis0 = scales[:, None, None] * free[None, :, :]
    free_axis1 = jnp.moveaxis(free_axis0, 0, 1)  # shape (contacts, worlds, 3)
    imp_ax0, mom_ax0 = jax.vmap(
        lambda f_w: pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            f_w,
            comp,
            fric,
            adh,
            valid,
            operands[9],
            dof_count=3,
            iterations=12,
        ),
        in_axes=0,
    )(free_axis0)
    imp_ax1, mom_ax1 = jax.vmap(
        lambda f_w: pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            f_w,
            comp,
            fric,
            adh,
            valid,
            operands[9],
            dof_count=3,
            iterations=12,
        ),
        in_axes=1,
    )(free_axis1)
    np.testing.assert_allclose(np.asarray(imp_ax1), np.asarray(imp_ax0), atol=1.0e-13)
    np.testing.assert_allclose(np.asarray(mom_ax1), np.asarray(mom_ax0), atol=1.0e-13)

    # 4. Operand dtype and shape validation (rejects non-integer z_dofs instead of truncating).
    with pytest.raises(TypeError, match="z_dofs"):
        pgs_whitened_sweep(
            z_val,
            jnp.asarray([[0.5, 1.0, 2.0], [0.0, 1.0, 2.0]], dtype=jnp.float64),
            z_mask,
            diag,
            free,
            comp,
            fric,
            adh,
            valid,
            operands[9],
            dof_count=3,
        )
    with pytest.raises(TypeError, match="valid"):
        pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            free,
            comp,
            fric,
            adh,
            jnp.asarray([1, 1], dtype=jnp.int32),
            operands[9],
            dof_count=3,
        )
    with pytest.raises(ValueError, match="free_velocity"):
        pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            jnp.zeros((2, 2), dtype=jnp.float64),
            comp,
            fric,
            adh,
            valid,
            operands[9],
            dof_count=3,
        )
