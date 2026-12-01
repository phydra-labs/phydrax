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

from phydrax.applications.contact._cone import (
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeProgram,
)
from phydrax.applications.contact._cone_pgs import (
    compute_active_slab_scales,
    MassWhitenedContactResponse,
    MatrixFreePGSContactSolverPlan,
    solve_contact_pgs,
    TongeActiveSlabPolicy,
)
from phydrax.applications.contact._pgs_mosaic import (
    _admitted_mosaic,
    _pgs_whitened_reference,
    _solve_2d_disk_scalar,
    pgs_whitened_sweep,
)
from phydrax.discretization.particle._articulated_sparse_mass import MassWhitenedRows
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


@pytest.mark.strict_jax
def test_pgs_whitened_sweep_honors_coupled_3d_on_width3_without_law_kinds() -> None:
    # Strong normal-tangent coupling in G[0, 1] makes 1-iteration coupled-3d differ from split-2d-disk.
    z_val = jnp.asarray(
        [
            [
                [1.0, 0.7, 0.0],
                [0.85, 0.4, 0.0],
                [0.0, 0.0, 0.9],
            ]
        ],
        dtype=jnp.float64,
    )
    z_dofs = jnp.asarray([[0, 1, 2]], dtype=jnp.int32)
    z_mask = jnp.ones((1, 3), dtype=jnp.bool_)
    diag = contract("cik,cjk->cij", z_val, z_val)
    free = jnp.asarray([[-1.2, -1.8, 0.3]], dtype=jnp.float64)
    comp = jnp.zeros((1, 3), dtype=jnp.float64)
    fric = jnp.asarray([0.6], dtype=jnp.float64)
    adh = jnp.zeros((1,), dtype=jnp.float64)
    valid = jnp.asarray([True], dtype=jnp.bool_)
    init = jnp.zeros((1, 3), dtype=jnp.float64)

    imp_coupled, _ = pgs_whitened_sweep(
        z_val,
        z_dofs,
        z_mask,
        diag,
        free,
        comp,
        fric,
        adh,
        valid,
        init,
        dof_count=3,
        iterations=1,
        local_solver="coupled-3d",
    )
    imp_split, _ = pgs_whitened_sweep(
        z_val,
        z_dofs,
        z_mask,
        diag,
        free,
        comp,
        fric,
        adh,
        valid,
        init,
        dof_count=3,
        iterations=1,
        local_solver="split-2d-disk",
    )
    rows = MassWhitenedRows(z_val, z_dofs, z_mask, diag, valid, 3, jnp.asarray(True))
    layout = ContactBlockLayout(
        np.asarray([int(ContactBlockLaw.COULOMB)], dtype=np.int32),
        np.asarray([int(ContactBlockIdentity.CONTACT_ROUTE)], dtype=np.int32),
        np.asarray([[True, True, True]], dtype=np.bool_),
        np.asarray([0], dtype=np.int32),
        family_count=1,
    )
    cert = ContactCertificatePolicy(
        ("c3d",),
        reference_velocity=jnp.asarray([1.0], dtype=jnp.float64),
        impulse_tolerance=jnp.asarray([1.0e-12], dtype=jnp.float64),
        law_velocity_tolerance=jnp.asarray([1.0e-12], dtype=jnp.float64),
        slip_speed_tolerance=jnp.asarray([1.0e-12], dtype=jnp.float64),
        complementarity_work_tolerance=jnp.asarray(1.0e-12, dtype=jnp.float64),
        friction_work_tolerance=jnp.asarray(1.0e-12, dtype=jnp.float64),
    )
    prog = ContactConeProgram(
        MassWhitenedContactResponse(rows),
        free,
        comp,
        fric,
        jnp.asarray([0], dtype=jnp.int64),
        valid,
        layout,
        cert,
        "coupled-3d-width3",
    )
    ref = solve_contact_pgs(
        prog,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=1,
            tolerance=1.0e-15,
            local_solver="coupled-3d",
            sweep_order="gauss-seidel",
            regularization=1.0e-12,
        ),
        initial_impulse=init,
    )
    np.testing.assert_allclose(
        np.asarray(imp_coupled), np.asarray(ref.candidate_impulse), atol=1.0e-11
    )
    assert float(jnp.linalg.norm(imp_coupled - imp_split)) > 1.0e-3


@pytest.mark.strict_jax
def test_pgs_whitened_general_sor_relaxation_preserves_cone_and_box_feasibility() -> None:
    rng = np.random.default_rng(77)
    m, width, nv = 4, 4, 6
    z_np = rng.normal(scale=0.25, size=(m, width, nv))
    for i in range(m):
        for w in range(width):
            z_np[i, w, (i + w) % nv] += 1.3
    laws = jnp.asarray(
        [
            int(ContactBlockLaw.COULOMB_TORSIONAL),
            int(ContactBlockLaw.COULOMB),
            int(ContactBlockLaw.NORMAL_ONLY),
            int(ContactBlockLaw.BOX),
        ],
        dtype=jnp.int8,
    )
    comp_mask = jnp.asarray(
        [
            [True, True, True, True],
            [True, True, True, False],
            [True, False, False, False],
            [True, False, False, False],
        ],
        dtype=jnp.bool_,
    )
    z_val = jnp.where(comp_mask[:, :, None], jnp.asarray(z_np, dtype=jnp.float64), 0.0)
    z_dofs = jnp.broadcast_to(jnp.arange(nv, dtype=jnp.int32)[None, :], (m, nv))
    z_mask = jnp.ones((m, nv), dtype=jnp.bool_)
    diag = contract("mwk,mjk->mwj", z_val, z_val)
    free = jnp.asarray(
        [
            [-1.5, 2.5, -1.8, 3.0],
            [-1.2, -2.0, 1.5, 0.0],
            [0.4, 0.0, 0.0, 0.0],
            [-5.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    comp = jnp.zeros((m, width), dtype=jnp.float64)
    fric = jnp.asarray([0.4, 0.5, 0.0, 0.0], dtype=jnp.float64)
    tors = jnp.asarray([0.08, 0.0, 0.0, 0.0], dtype=jnp.float64)
    adh = jnp.asarray([0.1, 0.0, 0.05, 0.0], dtype=jnp.float64)
    valid = jnp.ones((m,), dtype=jnp.bool_)
    lo = jnp.full((m, width), -0.35, dtype=jnp.float64)
    hi = jnp.full((m, width), 0.45, dtype=jnp.float64)
    # Feasible warm-start near boundary so relaxation=1.5 extrapolates outside without projection.
    warm = jnp.asarray(
        [
            [0.8, 0.35, 0.0, 0.0],
            [0.6, 0.25, -0.1, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [-0.35, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )

    for iters in (1, 6):
        imp, _ = pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            free,
            comp,
            fric,
            adh,
            valid,
            warm,
            dof_count=nv,
            iterations=iters,
            relaxation=1.5,
            law_kinds=laws,
            component_mask=comp_mask,
            box_lower=lo,
            box_upper=hi,
            torsional_friction=tors,
            local_solver="split-2d-disk",
        )
        # Block 0: elliptic COULOMB_TORSIONAL cone.
        s0 = float(imp[0, 0] + adh[0])
        assert s0 >= -1.0e-12
        ell0 = (
            (float(imp[0, 1]) / 0.4) ** 2
            + (float(imp[0, 2]) / 0.4) ** 2
            + (float(imp[0, 3]) / 0.08) ** 2
        )
        assert np.sqrt(ell0) <= s0 + 1.0e-12
        # Block 1: 3D COULOMB cone + zero padding in col 3.
        s1 = float(imp[1, 0] + adh[1])
        assert s1 >= -1.0e-12
        assert float(jnp.hypot(imp[1, 1], imp[1, 2])) <= 0.5 * s1 + 1.0e-12
        assert abs(float(imp[1, 3])) <= 1.0e-15
        # Block 2: NORMAL_ONLY >= -adhesion.
        assert float(imp[2, 0] + adh[2]) >= -1.0e-12
        # Block 3: BOX in [lo, hi].
        assert -0.35 - 1.0e-12 <= float(imp[3, 0]) <= 0.45 + 1.0e-12


@pytest.mark.strict_jax
def test_pgs_whitened_two_stage_stick_slip_masked_and_unit_consistent() -> None:
    # Block 0 is COULOMB in a width-4 layout with huge garbage in masked-off col 3;
    # Block 1 is COULOMB_TORSIONAL with zero torsional friction and large spin rate.
    # Neither should falsely drop from static_friction=0.8 to dynamic_friction=0.2!
    m, width, nv, max_nnz = 2, 4, 7, 4
    z_val = jnp.zeros((m, width, max_nnz), dtype=jnp.float64)
    z_val = z_val.at[0, :3, :3].set(jnp.eye(3, dtype=jnp.float64))
    z_val = z_val.at[1, :4, :4].set(jnp.eye(4, dtype=jnp.float64))
    z_dofs = jnp.asarray([[0, 1, 2, 0], [3, 4, 5, 6]], dtype=jnp.int32)
    z_mask = jnp.asarray(
        [[True, True, True, False], [True, True, True, True]], dtype=jnp.bool_
    )
    diag = contract("mwk,mjk->mwj", z_val, z_val)
    laws = jnp.asarray(
        [int(ContactBlockLaw.COULOMB), int(ContactBlockLaw.COULOMB_TORSIONAL)],
        dtype=jnp.int8,
    )
    comp_mask = jnp.asarray(
        [[True, True, True, False], [True, True, True, True]], dtype=jnp.bool_
    )
    # Normal force = 1.0, tangential demand = 0.5 lies strictly between mu_d=0.2 and mu_s=0.8!
    free = jnp.asarray(
        [[-1.0, 0.5, 0.0, 1.0e6], [-1.0, 0.5, 0.0, 50.0]], dtype=jnp.float64
    )
    comp = jnp.zeros((m, width), dtype=jnp.float64)
    mu_d = jnp.asarray([0.2, 0.2], dtype=jnp.float64)
    mu_s = jnp.asarray([0.8, 0.8], dtype=jnp.float64)
    tors = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    adh = jnp.zeros((m,), dtype=jnp.float64)
    valid = jnp.ones((m,), dtype=jnp.bool_)
    init = jnp.zeros((m, width), dtype=jnp.float64)

    imp, _ = pgs_whitened_sweep(
        z_val,
        z_dofs,
        z_mask,
        diag,
        free,
        comp,
        mu_d,
        adh,
        valid,
        init,
        dof_count=nv,
        iterations=24,
        law_kinds=laws,
        component_mask=comp_mask,
        static_friction=mu_s,
        torsional_friction=tors,
    )
    # Both blocks stick at p_t1 = -0.5 (not clamped down to -0.2 by false slip!).
    assert float(imp[0, 1]) == pytest.approx(-0.5, abs=1.0e-9)
    assert float(imp[1, 1]) == pytest.approx(-0.5, abs=1.0e-9)


@pytest.mark.strict_jax
def test_jitted_solve_contact_pgs_active_slab_policy_and_body_count_contract() -> None:
    operands = _sample_whitened_problem(jnp.float64)
    z_val, z_dofs, z_mask, diag, free, comp, fric, adh, valid, init = operands
    rows = MassWhitenedRows(z_val, z_dofs, z_mask, diag, valid, 3, jnp.asarray(True))
    layout = ContactBlockLayout(
        np.asarray([int(ContactBlockLaw.COULOMB)] * 2, dtype=np.int32),
        np.asarray([int(ContactBlockIdentity.CONTACT_ROUTE)] * 2, dtype=np.int32),
        np.asarray([[True, True, True]] * 2, dtype=np.bool_),
        np.asarray([0, 0], dtype=np.int32),
        family_count=1,
    )
    cert = ContactCertificatePolicy(
        ("slab",),
        reference_velocity=jnp.asarray([1.0], dtype=jnp.float64),
        impulse_tolerance=jnp.asarray([1.0e-8], dtype=jnp.float64),
        law_velocity_tolerance=jnp.asarray([1.0e-8], dtype=jnp.float64),
        slip_speed_tolerance=jnp.asarray([1.0e-8], dtype=jnp.float64),
        complementarity_work_tolerance=jnp.asarray(1.0e-8, dtype=jnp.float64),
        friction_work_tolerance=jnp.asarray(1.0e-8, dtype=jnp.float64),
    )
    prog = ContactConeProgram(
        MassWhitenedContactResponse(rows),
        free,
        comp,
        fric,
        jnp.asarray([0, 1], dtype=jnp.int64),
        valid,
        layout,
        cert,
        "jit-slab-prog",
        adhesion=adh,
    )
    slab_plan = MatrixFreePGSContactSolverPlan(
        maximum_iterations=60,
        tolerance=1.0e-9,
        local_solver="coupled-3d",
        active_slab_policy=TongeActiveSlabPolicy(
            enable_dynamic_mass_splitting=True, max_slabs=8
        ),
    )
    left_b = jnp.asarray([0, 0], dtype=jnp.int32)
    right_b = jnp.asarray([-1, 1], dtype=jnp.int32)

    @jax.jit
    def run_jitted(l_b: jax.Array, r_b: jax.Array) -> jax.Array:
        res = solve_contact_pgs(
            prog,
            solver=slab_plan,
            initial_impulse=init,
            block_body_pairs=(l_b, r_b),
            body_count=4,
        )
        return res.candidate_impulse

    imp = run_jitted(left_b, right_b)
    assert bool(jnp.all(jnp.isfinite(imp)))
    assert bool(jnp.all(imp[:, 0] + adh >= -1.0e-10))

    # Omitting body_count on JAX arrays / tracers refuses cleanly instead of host-syncing.
    with pytest.raises(ValueError, match="body_count"):
        compute_active_slab_scales(left_b, right_b, valid, max_slabs=8)
    with pytest.raises(ValueError, match="body_count"):
        jax.jit(
            lambda l_b, r_b: solve_contact_pgs(
                prog, solver=slab_plan, block_body_pairs=(l_b, r_b)
            )
        )(left_b, right_b)
