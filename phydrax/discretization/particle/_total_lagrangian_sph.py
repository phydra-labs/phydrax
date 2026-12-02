#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Explicit & implicit Total-Lagrangian solid SPH, cardiac mechanics, and reaction-diffusion."""

from __future__ import annotations

import abc
import functools
from collections.abc import Callable
from math import isfinite
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import (
    AbstractLinearOperator,
    AbstractPreconditioner,
    ArraySpace,
    DenseCholesky,
    DenseLinearOperator,
    DifferentiationPolicy,
    FailurePolicy,
    FunctionLinearOperator,
    LinearSolvePolicy,
    LinearSystem,
    MaterializationPolicy,
    OperatorProperties,
    PCG,
    PreconditionerCostEstimate,
    PreconditionerProperties,
    PreconditioningPolicy,
    prepare_local_block_factorization,
    SmallLinearSolvePlan,
    solve as linalg_solve,
    solve_small_linear,
    svd as linalg_svd,
    TolerancePolicy,
)
from ...typing import parse
from ._core import ParticleDiscretization
from ._moment_regularization import invert_regularized_moment_matrix
from ._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleAccumulation, ParticleExecutionPolicy
from ._smoothing import AbstractSPHSmoothingKernel


HourglassMode: TypeAlias = Literal["none", "pullback", "ganzenmuller", "both"]
ImplicitElasticSolverKind: TypeAlias = Literal["newton-pcg", "newton-cholesky"]


# ---------------------------------------------------------------------------
# Small Tensor Algebra & Smith et al. (2018) Analytic Stable Neo-Hookean PSD Hessian
# ---------------------------------------------------------------------------


def _small_det(matrix: Array, dim: int, /) -> Array:
    if dim == 2:
        return (
            matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] * matrix[..., 1, 0]
        )
    if dim == 3:
        a00, a01, a02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
        a10, a11, a12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
        a20, a21, a22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
        return (
            a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20)
        )
    raise ValueError("Determinant supports dimensions 2 and 3.")


def _small_cofactor(matrix: Array, dim: int, /) -> Array:
    """Cofactor matrix cof(F) = d(det F)/dF, finite even for singular/inverted F."""
    if dim == 2:
        row0 = jnp.stack((matrix[..., 1, 1], -matrix[..., 1, 0]), axis=-1)
        row1 = jnp.stack((-matrix[..., 0, 1], matrix[..., 0, 0]), axis=-1)
        return jnp.stack((row0, row1), axis=-2)
    if dim == 3:
        r0 = matrix[..., 0, :]
        r1 = matrix[..., 1, :]
        r2 = matrix[..., 2, :]
        c0 = jnp.cross(r1, r2)
        c1 = jnp.cross(r2, r0)
        c2 = jnp.cross(r0, r1)
        return jnp.stack((c0, c1, c2), axis=-2)
    raise ValueError("Cofactor matrix supports dimensions 2 and 3.")


def _sym_eigh_2x2(matrix: Array, /) -> tuple[Array, Array]:
    """Closed-form batched eigendecomposition of 2x2 symmetric matrices."""
    dtype = matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    a = matrix[..., 0, 0]
    b = half * (matrix[..., 0, 1] + matrix[..., 1, 0])
    d = matrix[..., 1, 1]
    tr_half = half * (a + d)
    diff_half = half * (a - d)
    rad = jnp.sqrt(diff_half * diff_half + b * b)
    eig0 = tr_half + rad
    eig1 = tr_half - rad
    angle = half * jnp.arctan2(2.0 * b, a - d)
    c = jnp.cos(angle)
    s = jnp.sin(angle)
    is_diag = jnp.abs(b) <= jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    c = jnp.where(is_diag, jnp.where(a >= d, jnp.asarray(1.0, dtype=dtype), zero), c)
    s = jnp.where(is_diag, jnp.where(a >= d, zero, jnp.asarray(1.0, dtype=dtype)), s)
    q0 = jnp.stack((c, s), axis=-1)
    q1 = jnp.stack((-s, c), axis=-1)
    eigvals = jnp.stack((eig0, eig1), axis=-1)
    eigvecs = jnp.stack((q0, q1), axis=-1)
    return eigvals, eigvecs


def _jacobi_givens_3x3(
    a_mat: Array, q_mat: Array, p: int, q: int, /
) -> tuple[Array, Array]:
    """One branchless cyclic Jacobi Givens rotation on indices (p, q) of (..., 3, 3)."""
    dtype = a_mat.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    app = a_mat[..., p, p]
    aqq = a_mat[..., q, q]
    apq = a_mat[..., p, q]
    active = jnp.abs(apq) > eps * (jnp.abs(app) + jnp.abs(aqq) + eps)
    tau = (aqq - app) / jnp.where(active, 2.0 * apq, one)
    sign_tau = jnp.where(tau >= zero, one, -one)
    t = jnp.where(active, sign_tau / (jnp.abs(tau) + jnp.sqrt(one + tau * tau)), zero)
    c = one / jnp.sqrt(one + t * t)
    s = t * c
    batch = a_mat.shape[:-2]
    g = jnp.broadcast_to(jnp.eye(3, dtype=dtype), batch + (3, 3))
    g = g.at[..., p, p].set(c)
    g = g.at[..., q, q].set(c)
    g = g.at[..., p, q].set(s)
    g = g.at[..., q, p].set(-s)
    a_next = contract("...ji,...jk,...kl->...il", g, a_mat, g)
    a_next = 0.5 * (a_next + jnp.swapaxes(a_next, -1, -2))
    q_next = contract("...ij,...jk->...ik", q_mat, g)
    return a_next, q_next


def _sym_eigh_3x3(matrix: Array, /, *, sweeps: int = 8) -> tuple[Array, Array]:
    """Branchless cyclic Jacobi eigendecomposition of batched 3x3 symmetric matrices."""
    dtype = matrix.dtype
    sym = 0.5 * (matrix + jnp.swapaxes(matrix, -1, -2))
    batch = sym.shape[:-2]
    q_mat = jnp.broadcast_to(jnp.eye(3, dtype=dtype), batch + (3, 3))
    a_mat = sym
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            a_mat, q_mat = _jacobi_givens_3x3(a_mat, q_mat, p, q)
    eigvals = jnp.stack((a_mat[..., 0, 0], a_mat[..., 1, 1], a_mat[..., 2, 2]), axis=-1)
    return eigvals, q_mat


def _signed_svd_small(frame: Array, dim: int, /) -> tuple[Array, Array, Array]:
    """Rotation-variant signed SVD F = U diag(S) V^T with det(U) = det(V) = +1."""
    dtype = frame.dtype
    batch_shape = frame.shape[:-2]
    flat = frame.reshape((-1, dim, dim))
    space = ArraySpace((dim,), dtype=dtype)
    policy = linalg_svd.SVDSolvePolicy(
        linalg_svd.DenseSVD(),
        count=dim,
        differentiation="none",
        failure=FailurePolicy("status"),
    )

    def one_svd(mat: Array) -> tuple[Array, Array, Array]:
        op = DenseLinearOperator(mat, source=space, target=space)
        res = linalg_svd.svd(linalg_svd.SVDProblem(op), policy=policy)
        return (
            res.left_vectors.astype(dtype),
            res.singular_values.astype(dtype),
            res.right_vectors.astype(dtype),
        )

    u_raw, s_raw, v_raw = jax.vmap(one_svd)(flat)
    u = u_raw.reshape(batch_shape + (dim, dim))
    s = s_raw.reshape(batch_shape + (dim,))
    v = v_raw.reshape(batch_shape + (dim, dim))

    det_u = _small_det(u, dim)
    det_v = _small_det(v, dim)
    neg_u = det_u < 0.0
    neg_v = det_v < 0.0
    last = dim - 1
    u = u.at[..., :, last].set(
        jnp.where(neg_u[..., None], -u[..., :, last], u[..., :, last])
    )
    s = s.at[..., last].set(jnp.where(neg_u, -s[..., last], s[..., last]))
    v = v.at[..., :, last].set(
        jnp.where(neg_v[..., None], -v[..., :, last], v[..., :, last])
    )
    s = s.at[..., last].set(jnp.where(neg_v, -s[..., last], s[..., last]))
    return u, s, v


def _stable_neohookean_hessian_2d(
    u: Array, s: Array, v: Array, mu: Array, lam: Array, project_psd: bool, /
) -> Array:
    dtype = u.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inv_sqrt2 = jnp.asarray(1.0 / np.sqrt(2.0), dtype=dtype)
    s0, s1 = s[..., 0], s[..., 1]
    j_det = s0 * s1
    g_j = lam * (j_det - 1.0) - mu

    a00 = mu + lam * s1 * s1
    a11 = mu + lam * s0 * s0
    a01 = lam * s0 * s1 + g_j
    a_scale = jnp.stack(
        (jnp.stack((a00, a01), axis=-1), jnp.stack((a01, a11), axis=-1)), axis=-2
    )
    e_scale, q_scale = _sym_eigh_2x2(a_scale)

    e_twist = mu + g_j
    e_flip = mu - g_j
    eigs = jnp.concatenate((e_scale, e_twist[..., None], e_flip[..., None]), axis=-1)
    if project_psd:
        eigs = jnp.maximum(eigs, zero)

    u0, u1 = u[..., :, 0], u[..., :, 1]
    v0, v1 = v[..., :, 0], v[..., :, 1]
    m_scale0 = q_scale[..., 0, 0, None, None] * contract("...i,...j->...ij", u0, v0) + (
        q_scale[..., 1, 0, None, None] * contract("...i,...j->...ij", u1, v1)
    )
    m_scale1 = q_scale[..., 0, 1, None, None] * contract("...i,...j->...ij", u0, v0) + (
        q_scale[..., 1, 1, None, None] * contract("...i,...j->...ij", u1, v1)
    )
    m_twist = inv_sqrt2 * (
        contract("...i,...j->...ij", u1, v0) - contract("...i,...j->...ij", u0, v1)
    )
    m_flip = inv_sqrt2 * (
        contract("...i,...j->...ij", u1, v0) + contract("...i,...j->...ij", u0, v1)
    )
    modes = jnp.stack((m_scale0, m_scale1, m_twist, m_flip), axis=-3)
    return contract("...k,...kab,...kcd->...abcd", eigs, modes, modes)


def _stable_neohookean_hessian_3d(
    u: Array, s: Array, v: Array, mu: Array, lam: Array, project_psd: bool, /
) -> Array:
    dtype = u.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inv_sqrt2 = jnp.asarray(1.0 / np.sqrt(2.0), dtype=dtype)
    s0, s1, s2 = s[..., 0], s[..., 1], s[..., 2]
    j_det = s0 * s1 * s2
    g_j = lam * (j_det - 1.0) - mu

    g0, g1, g2 = s1 * s2, s0 * s2, s0 * s1
    a00 = mu + lam * g0 * g0
    a11 = mu + lam * g1 * g1
    a22 = mu + lam * g2 * g2
    a01 = lam * g0 * g1 + g_j * s2
    a02 = lam * g0 * g2 + g_j * s1
    a12 = lam * g1 * g2 + g_j * s0
    a_scale = jnp.stack(
        (
            jnp.stack((a00, a01, a02), axis=-1),
            jnp.stack((a01, a11, a12), axis=-1),
            jnp.stack((a02, a12, a22), axis=-1),
        ),
        axis=-2,
    )
    e_scale, q_scale = _sym_eigh_3x3(a_scale)

    e_t0 = mu + g_j * s0
    e_t1 = mu + g_j * s1
    e_t2 = mu + g_j * s2
    e_l0 = mu - g_j * s0
    e_l1 = mu - g_j * s1
    e_l2 = mu - g_j * s2
    eigs = jnp.concatenate(
        (
            e_scale,
            jnp.stack((e_t0, e_t1, e_t2, e_l0, e_l1, e_l2), axis=-1),
        ),
        axis=-1,
    )
    if project_psd:
        eigs = jnp.maximum(eigs, zero)

    u0, u1, u2 = u[..., :, 0], u[..., :, 1], u[..., :, 2]
    v0, v1, v2 = v[..., :, 0], v[..., :, 1], v[..., :, 2]
    d0 = contract("...i,...j->...ij", u0, v0)
    d1 = contract("...i,...j->...ij", u1, v1)
    d2 = contract("...i,...j->...ij", u2, v2)
    m_s0 = (
        q_scale[..., 0, 0, None, None] * d0
        + q_scale[..., 1, 0, None, None] * d1
        + q_scale[..., 2, 0, None, None] * d2
    )
    m_s1 = (
        q_scale[..., 0, 1, None, None] * d0
        + q_scale[..., 1, 1, None, None] * d1
        + q_scale[..., 2, 1, None, None] * d2
    )
    m_s2 = (
        q_scale[..., 0, 2, None, None] * d0
        + q_scale[..., 1, 2, None, None] * d1
        + q_scale[..., 2, 2, None, None] * d2
    )
    u2v1 = contract("...i,...j->...ij", u2, v1)
    u1v2 = contract("...i,...j->...ij", u1, v2)
    u0v2 = contract("...i,...j->...ij", u0, v2)
    u2v0 = contract("...i,...j->...ij", u2, v0)
    u1v0 = contract("...i,...j->...ij", u1, v0)
    u0v1 = contract("...i,...j->...ij", u0, v1)
    modes = jnp.stack(
        (
            m_s0,
            m_s1,
            m_s2,
            inv_sqrt2 * (u2v1 - u1v2),
            inv_sqrt2 * (u0v2 - u2v0),
            inv_sqrt2 * (u1v0 - u0v1),
            inv_sqrt2 * (u2v1 + u1v2),
            inv_sqrt2 * (u0v2 + u2v0),
            inv_sqrt2 * (u1v0 + u0v1),
        ),
        axis=-3,
    )
    return contract("...k,...kab,...kcd->...abcd", eigs, modes, modes)


def stable_neohookean_psd_hessian(
    deformation_gradient: ArrayLike,
    mu: ArrayLike,
    lam: ArrayLike,
    /,
    *,
    project_psd: bool = True,
) -> Array:
    """Analytic Smith et al. (2018) 4th-order Stable Neo-Hookean stress Hessian.

    Returns shape ``(..., d, d, d, d)`` for ``d in (2, 3)``. When
    ``project_psd=True``, all analytic eigenvalues are clamped to ``>= 0`` so
    the flattened ``d^2 x d^2`` Hessian is guaranteed positive semi-definite even
    for inverted states ``det(F) <= 0``.
    """
    f_arr = jnp.asarray(deformation_gradient)
    if f_arr.ndim < 2 or f_arr.shape[-1] != f_arr.shape[-2]:
        raise ValueError("deformation_gradient must have trailing shape (..., d, d).")
    dim = f_arr.shape[-1]
    if dim not in (2, 3):
        raise ValueError("stable_neohookean_psd_hessian supports dimensions 2 and 3.")
    dtype = f_arr.dtype
    mu_arr = jnp.asarray(mu, dtype=dtype)
    lam_arr = jnp.asarray(lam, dtype=dtype)
    u, s, v = _signed_svd_small(f_arr, dim)
    if dim == 2:
        return _stable_neohookean_hessian_2d(u, s, v, mu_arr, lam_arr, project_psd)
    return _stable_neohookean_hessian_3d(u, s, v, mu_arr, lam_arr, project_psd)


# ---------------------------------------------------------------------------
# Hyperelastic & Cardiac Constitutive Laws
# ---------------------------------------------------------------------------


class AbstractTotalLagrangianConstitutiveLaw(StrictModule, NonTrainableState):
    """Hyperelastic constitutive law mapping F -> (Psi, P) in Total-Lagrangian SPH."""

    law_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def energy_density(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def first_piola(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def reference_modulus(self) -> Array:
        raise NotImplementedError


@final
class StVenantKirchhoffLaw(AbstractTotalLagrangianConstitutiveLaw):
    """Saint Venant–Kirchhoff hyperelastic solid law."""

    mu: Array
    lam: Array
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        mu: ArrayLike,
        lam: ArrayLike,
        *,
        law_id: str | None = None,
    ) -> None:
        mu_host = float(np.asarray(mu).reshape(()))
        lam_host = float(np.asarray(lam).reshape(()))
        if (
            not isfinite(mu_host)
            or mu_host <= 0.0
            or not isfinite(lam_host)
            or lam_host < 0.0
        ):
            raise ValueError("StVenantKirchhoffLaw requires mu > 0 and lam >= 0.")
        generated = canonical_fingerprint(
            {"kind": "st-venant-kirchhoff-law", "mu": mu_host, "lam": lam_host}
        )
        identifier = generated if law_id is None else str(law_id)
        if not identifier:
            raise ValueError("law_id must be non-empty.")
        self.mu = jnp.asarray(mu_host, dtype=jnp.float64)
        self.lam = jnp.asarray(lam_host, dtype=jnp.float64)
        self.law_id = identifier

    def energy_density(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        del active_tension
        dim = deformation_gradient.shape[-1]
        dtype = deformation_gradient.dtype
        eye = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), deformation_gradient.shape)
        c_mat = contract("...ki,...kj->...ij", deformation_gradient, deformation_gradient)
        strain = 0.5 * (c_mat - eye)
        tr_e = jnp.trace(strain, axis1=-2, axis2=-1)
        tr_e2 = jnp.sum(strain * strain, axis=(-2, -1))
        return self.mu.astype(dtype) * tr_e2 + 0.5 * self.lam.astype(dtype) * (
            tr_e * tr_e
        )

    def first_piola(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        del active_tension
        dim = deformation_gradient.shape[-1]
        dtype = deformation_gradient.dtype
        eye = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), deformation_gradient.shape)
        c_mat = contract("...ki,...kj->...ij", deformation_gradient, deformation_gradient)
        strain = 0.5 * (c_mat - eye)
        tr_e = jnp.trace(strain, axis1=-2, axis2=-1)
        second_pk = (
            2.0 * self.mu.astype(dtype) * strain
            + self.lam.astype(dtype) * tr_e[..., None, None] * eye
        )
        return contract("...ik,...kj->...ij", deformation_gradient, second_pk)

    def reference_modulus(self) -> Array:
        return self.lam + 2.0 * self.mu


@final
class StableNeoHookeanLaw(AbstractTotalLagrangianConstitutiveLaw):
    """Smith et al. (2018) / Kee et al. (2023) inversion-safe Stable Neo-Hookean law."""

    mu: Array
    lam: Array
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        mu: ArrayLike,
        lam: ArrayLike,
        *,
        law_id: str | None = None,
    ) -> None:
        mu_host = float(np.asarray(mu).reshape(()))
        lam_host = float(np.asarray(lam).reshape(()))
        if (
            not isfinite(mu_host)
            or mu_host <= 0.0
            or not isfinite(lam_host)
            or lam_host <= 0.0
        ):
            raise ValueError("StableNeoHookeanLaw requires finite positive mu and lam.")
        generated = canonical_fingerprint(
            {"kind": "stable-neohookean-law", "mu": mu_host, "lam": lam_host}
        )
        identifier = generated if law_id is None else str(law_id)
        if not identifier:
            raise ValueError("law_id must be non-empty.")
        self.mu = jnp.asarray(mu_host, dtype=jnp.float64)
        self.lam = jnp.asarray(lam_host, dtype=jnp.float64)
        self.law_id = identifier

    def energy_density(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        del active_tension
        dim = deformation_gradient.shape[-1]
        dtype = deformation_gradient.dtype
        mu = self.mu.astype(dtype)
        lam = self.lam.astype(dtype)
        ic = jnp.sum(deformation_gradient * deformation_gradient, axis=(-2, -1))
        j_det = _small_det(deformation_gradient, dim)
        jm1 = j_det - 1.0
        dim_scalar = jnp.asarray(dim, dtype=dtype)
        return 0.5 * mu * (ic - dim_scalar) - mu * jm1 + 0.5 * lam * (jm1 * jm1)

    def first_piola(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        del active_tension
        dim = deformation_gradient.shape[-1]
        dtype = deformation_gradient.dtype
        mu = self.mu.astype(dtype)
        lam = self.lam.astype(dtype)
        j_det = _small_det(deformation_gradient, dim)
        cof = _small_cofactor(deformation_gradient, dim)
        return (
            mu * deformation_gradient + (lam * (j_det - 1.0) - mu)[..., None, None] * cof
        )

    def psd_hessian(
        self, deformation_gradient: Array, /, *, project_psd: bool = True
    ) -> Array:
        """Evaluate analytic 4th-order stress Hessian d^2 Psi / dF^2."""
        return stable_neohookean_psd_hessian(
            deformation_gradient, self.mu, self.lam, project_psd=project_psd
        )

    def reference_modulus(self) -> Array:
        return self.lam + 2.0 * self.mu


@final
class HolzapfelOgdenActiveCardiacLaw(AbstractTotalLagrangianConstitutiveLaw):
    """Orthotropic Holzapfel–Ogden passive myocardium + active fiber contraction stress."""

    a: Array
    b: Array
    a_f: Array
    b_f: Array
    a_s: Array
    b_s: Array
    a_fs: Array
    b_fs: Array
    kappa: Array
    active_tension: Array
    fiber_direction: Array
    sheet_direction: Array
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        a: float = 0.059,
        b: float = 8.023,
        a_f: float = 18.472,
        b_f: float = 16.026,
        a_s: float = 2.481,
        b_s: float = 11.120,
        a_fs: float = 0.216,
        b_fs: float = 11.436,
        kappa: float = 100.0,
        active_tension: float = 0.0,
        fiber_direction: ArrayLike | None = None,
        sheet_direction: ArrayLike | None = None,
        law_id: str | None = None,
    ) -> None:
        scalars = {
            "a": float(a),
            "b": float(b),
            "a_f": float(a_f),
            "b_f": float(b_f),
            "a_s": float(a_s),
            "b_s": float(b_s),
            "a_fs": float(a_fs),
            "b_fs": float(b_fs),
            "kappa": float(kappa),
            "active_tension": float(active_tension),
        }
        for name in ("a", "a_f", "a_s", "a_fs", "kappa", "active_tension"):
            if not isfinite(scalars[name]) or scalars[name] < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in ("b", "b_f", "b_s", "b_fs"):
            if not isfinite(scalars[name]) or scalars[name] <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        f0 = np.asarray(
            (1.0, 0.0, 0.0) if fiber_direction is None else fiber_direction,
            dtype=np.float64,
        )
        s0 = np.asarray(
            (0.0, 1.0, 0.0) if sheet_direction is None else sheet_direction,
            dtype=np.float64,
        )
        if f0.ndim != 1 or f0.shape[0] not in (2, 3) or s0.shape != f0.shape:
            raise ValueError(
                "fiber_direction and sheet_direction must be matching 2D/3D vectors."
            )
        f_norm = float(np.linalg.norm(f0))
        s_norm = float(np.linalg.norm(s0))
        if f_norm <= 1.0e-12 or s_norm <= 1.0e-12:
            raise ValueError("Fiber and sheet directions must be non-zero.")
        f0_unit = f0 / f_norm
        s0_unit = s0 / s_norm
        if abs(float(np.dot(f0_unit, s0_unit))) > 1.0e-6:
            raise ValueError(
                "fiber_direction and sheet_direction must be mutually orthogonal."
            )

        generated = canonical_fingerprint(
            {
                "kind": "holzapfel-ogden-active-cardiac-law",
                "scalars": scalars,
                "directions": array_tree_fingerprint(
                    {"fiber": f0_unit, "sheet": s0_unit}
                ),
            }
        )
        identifier = generated if law_id is None else str(law_id)
        if not identifier:
            raise ValueError("law_id must be non-empty.")

        self.a = jnp.asarray(scalars["a"], dtype=jnp.float64)
        self.b = jnp.asarray(scalars["b"], dtype=jnp.float64)
        self.a_f = jnp.asarray(scalars["a_f"], dtype=jnp.float64)
        self.b_f = jnp.asarray(scalars["b_f"], dtype=jnp.float64)
        self.a_s = jnp.asarray(scalars["a_s"], dtype=jnp.float64)
        self.b_s = jnp.asarray(scalars["b_s"], dtype=jnp.float64)
        self.a_fs = jnp.asarray(scalars["a_fs"], dtype=jnp.float64)
        self.b_fs = jnp.asarray(scalars["b_fs"], dtype=jnp.float64)
        self.kappa = jnp.asarray(scalars["kappa"], dtype=jnp.float64)
        self.active_tension = jnp.asarray(scalars["active_tension"], dtype=jnp.float64)
        self.fiber_direction = jnp.asarray(f0_unit, dtype=jnp.float64)
        self.sheet_direction = jnp.asarray(s0_unit, dtype=jnp.float64)
        self.law_id = identifier

    def energy_density(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        dim = deformation_gradient.shape[-1]
        dtype = deformation_gradient.dtype
        f0 = self.fiber_direction.astype(dtype)
        s0 = self.sheet_direction.astype(dtype)
        if f0.shape[0] != dim:
            raise ValueError(
                "Deformation gradient dimension does not match fiber direction."
            )
        i1 = jnp.sum(deformation_gradient * deformation_gradient, axis=(-2, -1))
        j_det = _small_det(deformation_gradient, dim)
        ff = contract("...ij,j->...i", deformation_gradient, f0)
        fs = contract("...ij,j->...i", deformation_gradient, s0)
        i4f = jnp.sum(ff * ff, axis=-1)
        i4s = jnp.sum(fs * fs, axis=-1)
        i8fs = jnp.sum(ff * fs, axis=-1)
        ef = jnp.maximum(i4f - 1.0, 0.0)
        es = jnp.maximum(i4s - 1.0, 0.0)

        a = self.a.astype(dtype)
        b = self.b.astype(dtype)
        a_f = self.a_f.astype(dtype)
        b_f = self.b_f.astype(dtype)
        a_s = self.a_s.astype(dtype)
        b_s = self.b_s.astype(dtype)
        a_fs = self.a_fs.astype(dtype)
        b_fs = self.b_fs.astype(dtype)
        kappa = self.kappa.astype(dtype)
        ta = (
            self.active_tension.astype(dtype)
            if active_tension is None
            else jnp.asarray(active_tension, dtype=dtype)
        )

        dim_scalar = jnp.asarray(dim, dtype=dtype)
        psi_iso = (
            (a / (2.0 * b)) * jnp.expm1(b * (i1 - dim_scalar))
            - a * (j_det - 1.0)
            + 0.5 * kappa * ((j_det - 1.0) ** 2)
        )
        psi_f = (a_f / (2.0 * b_f)) * jnp.expm1(b_f * ef * ef)
        psi_s = (a_s / (2.0 * b_s)) * jnp.expm1(b_s * es * es)
        psi_fs = (a_fs / (2.0 * b_fs)) * jnp.expm1(b_fs * i8fs * i8fs)
        psi_active = 0.5 * ta * (i4f - 1.0)
        return psi_iso + psi_f + psi_s + psi_fs + psi_active

    def first_piola(
        self, deformation_gradient: Array, /, *, active_tension: ArrayLike | None = None
    ) -> Array:
        dim = deformation_gradient.shape[-1]
        dtype = deformation_gradient.dtype
        f0 = self.fiber_direction.astype(dtype)
        s0 = self.sheet_direction.astype(dtype)
        if f0.shape[0] != dim:
            raise ValueError(
                "Deformation gradient dimension does not match fiber direction."
            )
        i1 = jnp.sum(deformation_gradient * deformation_gradient, axis=(-2, -1))
        j_det = _small_det(deformation_gradient, dim)
        cof = _small_cofactor(deformation_gradient, dim)
        ff = contract("...ij,j->...i", deformation_gradient, f0)
        fs = contract("...ij,j->...i", deformation_gradient, s0)
        i4f = jnp.sum(ff * ff, axis=-1)
        i4s = jnp.sum(fs * fs, axis=-1)
        i8fs = jnp.sum(ff * fs, axis=-1)
        ef = jnp.maximum(i4f - 1.0, 0.0)
        es = jnp.maximum(i4s - 1.0, 0.0)

        a = self.a.astype(dtype)
        b = self.b.astype(dtype)
        a_f = self.a_f.astype(dtype)
        b_f = self.b_f.astype(dtype)
        a_s = self.a_s.astype(dtype)
        b_s = self.b_s.astype(dtype)
        a_fs = self.a_fs.astype(dtype)
        b_fs = self.b_fs.astype(dtype)
        kappa = self.kappa.astype(dtype)
        ta = (
            self.active_tension.astype(dtype)
            if active_tension is None
            else jnp.asarray(active_tension, dtype=dtype)
        )

        dim_scalar = jnp.asarray(dim, dtype=dtype)
        p_iso = (a * jnp.exp(b * (i1 - dim_scalar)))[
            ..., None, None
        ] * deformation_gradient + (kappa * (j_det - 1.0) - a)[..., None, None] * cof
        p_f = (2.0 * a_f * ef * jnp.exp(b_f * ef * ef))[..., None, None] * contract(
            "...i,j->...ij", ff, f0
        )
        p_s = (2.0 * a_s * es * jnp.exp(b_s * es * es))[..., None, None] * contract(
            "...i,j->...ij", fs, s0
        )
        p_fs = (a_fs * i8fs * jnp.exp(b_fs * i8fs * i8fs))[..., None, None] * (
            contract("...i,j->...ij", ff, s0) + contract("...i,j->...ij", fs, f0)
        )
        p_active = ta[..., None, None] * contract("...i,j->...ij", ff, f0)
        return p_iso + p_f + p_s + p_fs + p_active

    def reference_modulus(self) -> Array:
        return self.kappa + 2.0 * (self.a + self.a_f + self.a_s)


# ---------------------------------------------------------------------------
# Explicit Total-Lagrangian Solid SPH (Pullback + Ganzenmüller Hourglass)
# ---------------------------------------------------------------------------


@final
class TotalLagrangianReferenceState(StrictModule, NonTrainableState):
    """Frozen t = 0 reference topology, kernel gradients, and cubic-ridge correction B_i."""

    reference_positions: Array
    reference_volumes: Array
    masses: Array
    active_mask: Array
    pairs: ParticlePairRelation
    reference_displacement: Array
    reference_distance: Array
    reference_kernel_value: Array
    reference_kernel_gradient: Array
    pair_valid: Array
    correction_matrix: Array
    moment_matrix: Array
    regularization_shift: Array
    smoothing_length: float = eqx.field(static=True)
    reference_id: str = eqx.field(static=True)


@final
class TotalLagrangianSPHResult(StrictModule):
    """Total-Lagrangian deformation gradients, stresses, forces, and conservation ledger."""

    deformation_gradient: Array
    first_piola: Array
    elastic_force: Array
    hourglass_force: Array
    internal_force: Array
    total_force: Array
    acceleration: Array
    strain_energy: Array
    net_internal_force: Array
    net_force_defect: Array
    successful: Array


def _compute_total_lagrangian_deformation_gradient(
    ref: TotalLagrangianReferenceState,
    current_positions: Array,
    /,
) -> Array:
    """Evaluate F_i = I + sum_j V_{j0} (u_j - u_i) otimes (B_i grad_0 W_ij)."""
    dtype = current_positions.dtype
    count, dim = current_positions.shape
    u = current_positions - ref.reference_positions.astype(dtype)
    left = ref.pairs.left_indices
    right = ref.pairs.right_indices
    valid = ref.pair_valid
    vol0 = ref.reference_volumes.astype(dtype)
    grad0 = ref.reference_kernel_gradient.astype(dtype)
    corr = ref.correction_matrix.astype(dtype)

    # For pair (i=left, j=right): grad_0 W_ij = grad_i W(X_i - X_j); grad_0 W_ji = -grad_0 W_ij.
    g_ij = contract("pab,pb->pa", corr[left], grad0)
    g_ji = contract("pab,pb->pa", corr[right], -grad0)
    du_ji = u[right] - u[left]
    du_ij = -du_ji

    left_term = jnp.where(
        valid[:, None, None],
        vol0[right, None, None] * contract("pa,pb->pab", du_ji, g_ij),
        0.0,
    )
    right_term = jnp.where(
        valid[:, None, None],
        vol0[left, None, None] * contract("pa,pb->pab", du_ij, g_ji),
        0.0,
    )
    grad_u = scatter_pair_sum(
        ref.pairs,
        left_term,
        right_term,
        size=count,
        accumulation="compensated",
        valid=valid,
    )
    eye = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), (count, dim, dim))
    return jnp.where(ref.active_mask[:, None, None], eye + grad_u, eye)


def _compute_total_lagrangian_elastic_force(
    ref: TotalLagrangianReferenceState,
    first_piola: Array,
    /,
    *,
    accumulation: ParticleAccumulation = "compensated",
) -> Array:
    """Evaluate conservative pairwise internal force f_ij = V_i0 V_j0 (P_i B_i + P_j B_j) grad_0 W_ij."""
    dtype = first_piola.dtype
    count = first_piola.shape[0]
    left = ref.pairs.left_indices
    right = ref.pairs.right_indices
    vol0 = ref.reference_volumes.astype(dtype)
    grad0 = ref.reference_kernel_gradient.astype(dtype)
    corr = ref.correction_matrix.astype(dtype)
    pb = contract("nab,nbc->nac", first_piola, corr)
    pair_force = jnp.where(
        ref.pair_valid[:, None],
        (vol0[left] * vol0[right])[:, None]
        * contract("pab,pb->pa", pb[left] + pb[right], grad0),
        0.0,
    )
    return scatter_pair_exchange(
        ref.pairs,
        pair_force,
        size=count,
        accumulation=accumulation,
        valid=ref.pair_valid,
    )


def _compute_hourglass_force(
    ref: TotalLagrangianReferenceState,
    current_positions: Array,
    deformation_gradient: Array,
    modulus: Array,
    mode: HourglassMode,
    pullback_coeff: float,
    ganzenmuller_coeff: float,
    /,
    *,
    accumulation: ParticleAccumulation = "compensated",
) -> Array:
    """Evaluate deformation-pullback (Zhang et al. 2021) and/or Ganzenmüller hourglass forces."""
    if mode == "none":
        return jnp.zeros_like(current_positions)
    dtype = current_positions.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    count = current_positions.shape[0]
    left = ref.pairs.left_indices
    right = ref.pairs.right_indices
    valid = ref.pair_valid
    x0_ij = ref.reference_displacement.astype(dtype)
    r0 = ref.reference_distance.astype(dtype)
    safe_r0 = jnp.where(valid & (r0 > zero), r0, one)
    u = current_positions - ref.reference_positions.astype(dtype)
    x_ij = x0_ij + (u[left] - u[right])
    f_avg = 0.5 * (deformation_gradient[left] + deformation_gradient[right])
    # Kinematic deviation from affine deformation: strictly zero for all linear fields.
    e_ij = contract("pab,pb->pa", f_avg, x0_ij) - x_ij

    vol0 = ref.reference_volumes.astype(dtype)
    grad0 = ref.reference_kernel_gradient.astype(dtype)
    grad0_sq = jnp.sum(grad0 * grad0, axis=-1)
    safe_grad0_sq = jnp.where(grad0_sq > zero, grad0_sq, one)
    grad0_norm = jnp.where(grad0_sq > zero, jnp.sqrt(safe_grad0_sq), zero)
    pair_weight = vol0[left] * vol0[right] * grad0_norm / safe_r0
    mod = modulus.astype(dtype)

    pair_hg = jnp.zeros_like(x_ij)
    match mode:
        case "pullback":
            pair_hg = (jnp.asarray(pullback_coeff, dtype=dtype) * mod * pair_weight)[
                :, None
            ] * e_ij
        case "ganzenmuller":
            x_sq = jnp.sum(x_ij * x_ij, axis=-1)
            safe_x_sq = jnp.where(x_sq > jnp.finfo(dtype).tiny, x_sq, one)
            proj = (jnp.sum(e_ij * x_ij, axis=-1) / safe_x_sq)[:, None] * x_ij
            pair_hg = (jnp.asarray(ganzenmuller_coeff, dtype=dtype) * mod * pair_weight)[
                :, None
            ] * proj
        case "both":
            x_sq = jnp.sum(x_ij * x_ij, axis=-1)
            safe_x_sq = jnp.where(x_sq > jnp.finfo(dtype).tiny, x_sq, one)
            proj = (jnp.sum(e_ij * x_ij, axis=-1) / safe_x_sq)[:, None] * x_ij
            pair_hg = (mod * pair_weight)[:, None] * (
                jnp.asarray(pullback_coeff, dtype=dtype) * e_ij
                + jnp.asarray(ganzenmuller_coeff, dtype=dtype) * proj
            )
        case "none":
            pass
        case _:
            assert_never(mode)

    pair_hg = jnp.where(valid[:, None], pair_hg, zero)
    return scatter_pair_exchange(
        ref.pairs,
        pair_hg,
        size=count,
        accumulation=accumulation,
        valid=valid,
    )


@final
class TotalLagrangianSPHPlan(StrictModule, NonTrainableState):
    """Total-Lagrangian solid SPH with cubic-ridge B_i correction and hourglass control."""

    constitutive_law: AbstractTotalLagrangianConstitutiveLaw
    kernel: AbstractSPHSmoothingKernel
    hourglass_mode: HourglassMode = eqx.field(static=True)
    pullback_hourglass_coeff: float = eqx.field(static=True)
    ganzenmuller_hourglass_coeff: float = eqx.field(static=True)
    moment_quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        constitutive_law: AbstractTotalLagrangianConstitutiveLaw,
        kernel: AbstractSPHSmoothingKernel,
        /,
        *,
        hourglass_mode: HourglassMode = "pullback",
        pullback_hourglass_coeff: float = 0.05,
        ganzenmuller_hourglass_coeff: float = 0.05,
        moment_quality_target: float = 0.1,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(constitutive_law, AbstractTotalLagrangianConstitutiveLaw):
            raise TypeError(
                "constitutive_law must be an AbstractTotalLagrangianConstitutiveLaw."
            )
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        mode = parse(hourglass_mode, HourglassMode, "hourglass_mode")
        c_pull = float(pullback_hourglass_coeff)
        c_ganz = float(ganzenmuller_hourglass_coeff)
        q_target = float(moment_quality_target)
        if not isfinite(c_pull) or c_pull < 0.0 or not isfinite(c_ganz) or c_ganz < 0.0:
            raise ValueError("Hourglass coefficients must be finite and non-negative.")
        if not isfinite(q_target) or not (0.0 < q_target < 1.0):
            raise ValueError("moment_quality_target must lie in (0, 1).")
        generated = canonical_fingerprint(
            {
                "kind": "total-lagrangian-sph-plan",
                "law": constitutive_law.law_id,
                "kernel": kernel.kernel_id,
                "hourglass_mode": mode,
                "pullback_hourglass_coeff": c_pull,
                "ganzenmuller_hourglass_coeff": c_ganz,
                "moment_quality_target": q_target,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.constitutive_law = constitutive_law
        self.kernel = kernel
        self.hourglass_mode = mode
        self.pullback_hourglass_coeff = c_pull
        self.ganzenmuller_hourglass_coeff = c_ganz
        self.moment_quality_target = q_target
        self.plan_id = identifier

    def prepare_reference(
        self,
        particles: ParticleDiscretization,
        reference_positions: ArrayLike,
        reference_volumes: ArrayLike,
        pairs: ParticlePairRelation,
        smoothing_length: float,
        /,
        *,
        box: ParticleBox | None = None,
    ) -> TotalLagrangianReferenceState:
        """Freeze reference neighbor gradients and cubic-ridge correction matrices B_i."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        if not isinstance(pairs, ParticlePairRelation):
            raise TypeError("pairs must be a ParticlePairRelation.")
        h = float(smoothing_length)
        if not isfinite(h) or h <= 0.0:
            raise ValueError("smoothing_length must be finite and positive.")
        x0 = jnp.asarray(reference_positions, dtype=jnp.float64)
        vol0 = jnp.asarray(reference_volumes, dtype=jnp.float64)
        count = particles.capacity
        dim = particles.ambient_dimension
        if x0.shape != (count, dim) or vol0.shape != (count,):
            raise ValueError(
                "Reference positions and volumes must match particle support."
            )
        if dim != self.kernel.dimension:
            raise ValueError("Particle dimension must match kernel dimension.")

        geometry = particle_pair_geometry(x0, pairs, box=box)
        left = pairs.left_indices
        right = pairs.right_indices
        active = particles.active_mask
        support = self.kernel.support_radius(jnp.asarray(h, dtype=x0.dtype))
        valid = (
            pairs.valid
            & geometry.valid
            & active[left]
            & active[right]
            & (geometry.distance > 0.0)
            & (geometry.distance < support)
        )
        w0 = jnp.where(valid, self.kernel.value(geometry.distance, h), 0.0)
        grad0 = jnp.where(
            valid[:, None],
            self.kernel.gradient(geometry.displacement, geometry.distance, h),
            0.0,
        )

        # M_i = sum_j V_{j0} (X_j - X_i) otimes grad_0 W(X_i - X_j).
        # Since X_ij = X_i - X_j, (X_j - X_i) = -X_ij.
        x_ij = geometry.displacement
        m_left = jnp.where(
            valid[:, None, None],
            vol0[right, None, None] * contract("pa,pb->pab", -x_ij, grad0),
            0.0,
        )
        m_right = jnp.where(
            valid[:, None, None],
            vol0[left, None, None] * contract("pa,pb->pab", x_ij, -grad0),
            0.0,
        )
        moment = scatter_pair_sum(
            pairs,
            m_left,
            m_right,
            size=count,
            accumulation="compensated",
            valid=valid,
        )
        inv_res = invert_regularized_moment_matrix(
            moment, quality_target=self.moment_quality_target
        )
        ref_id = canonical_fingerprint(
            {
                "kind": "total-lagrangian-reference-state",
                "plan": self.plan_id,
                "particles": particles.prepared_id,
                "pairs": pairs.relation_schema_id,
                "smoothing_length": h,
            }
        )
        return TotalLagrangianReferenceState(
            reference_positions=x0,
            reference_volumes=vol0,
            masses=particles.safe_masses.astype(x0.dtype),
            active_mask=active,
            pairs=pairs,
            reference_displacement=x_ij,
            reference_distance=geometry.distance,
            reference_kernel_value=w0,
            reference_kernel_gradient=grad0,
            pair_valid=valid,
            correction_matrix=inv_res.inverse,
            moment_matrix=moment,
            regularization_shift=inv_res.regularization.shift,
            smoothing_length=h,
            reference_id=ref_id,
        )

    def deformation_gradient(
        self,
        ref: TotalLagrangianReferenceState,
        current_positions: ArrayLike,
        /,
    ) -> Array:
        """Compute first-order-corrected Total-Lagrangian deformation gradient F_i."""
        return _compute_total_lagrangian_deformation_gradient(
            ref, jnp.asarray(current_positions)
        )

    def evaluate(
        self,
        ref: TotalLagrangianReferenceState,
        current_positions: ArrayLike,
        /,
        *,
        external_force: ArrayLike | None = None,
        active_tension: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
    ) -> TotalLagrangianSPHResult:
        """Evaluate F, P, conservative elastic + hourglass forces, and strain energy."""
        if not isinstance(ref, TotalLagrangianReferenceState):
            raise TypeError("ref must be a TotalLagrangianReferenceState.")
        pos = jnp.asarray(current_positions)
        if pos.shape != ref.reference_positions.shape:
            raise ValueError("current_positions must match reference_positions shape.")
        dtype = pos.dtype
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        acc = execution_.accumulation

        f_mat = _compute_total_lagrangian_deformation_gradient(ref, pos)
        psi = self.constitutive_law.energy_density(f_mat, active_tension=active_tension)
        first_pk = self.constitutive_law.first_piola(f_mat, active_tension=active_tension)
        elastic_force = _compute_total_lagrangian_elastic_force(
            ref, first_pk, accumulation=acc
        )
        hg_force = _compute_hourglass_force(
            ref,
            pos,
            f_mat,
            self.constitutive_law.reference_modulus(),
            self.hourglass_mode,
            self.pullback_hourglass_coeff,
            self.ganzenmuller_hourglass_coeff,
            accumulation=acc,
        )
        internal_force = jnp.where(
            ref.active_mask[:, None], elastic_force + hg_force, 0.0
        )
        total_force = internal_force
        if external_force is not None:
            ext = jnp.asarray(external_force, dtype=dtype)
            if ext.shape != pos.shape:
                raise ValueError("external_force must match particle position shape.")
            total_force = total_force + jnp.where(ref.active_mask[:, None], ext, 0.0)
        masses = ref.masses.astype(dtype)
        acceleration = jnp.where(
            ref.active_mask[:, None], total_force / masses[:, None], 0.0
        )
        strain_energy = compensated_sum(
            jnp.where(ref.active_mask, ref.reference_volumes.astype(dtype) * psi, 0.0)
        )
        net_internal = compensated_sum(internal_force, axis=0)
        net_defect = jnp.linalg.norm(net_internal)
        successful = (
            jnp.all(jnp.isfinite(f_mat))
            & jnp.all(jnp.isfinite(first_pk))
            & jnp.all(jnp.isfinite(total_force))
            & jnp.isfinite(strain_energy)
        )
        return TotalLagrangianSPHResult(
            deformation_gradient=f_mat,
            first_piola=first_pk,
            elastic_force=jnp.where(ref.active_mask[:, None], elastic_force, 0.0),
            hourglass_force=jnp.where(ref.active_mask[:, None], hg_force, 0.0),
            internal_force=internal_force,
            total_force=total_force,
            acceleration=acceleration,
            strain_energy=strain_energy,
            net_internal_force=net_internal,
            net_force_defect=net_defect,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Kee et al. (2023) Implicit Total-Lagrangian Stable Neo-Hookean Solid SPH
# ---------------------------------------------------------------------------


@final
class _ElasticBlockJacobiPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Per-particle d x d SPD block-Jacobi preconditioner via solve_small_linear."""

    diagonal_blocks: Array
    solve_plan: SmallLinearSolvePlan

    def __init__(self, diagonal_blocks: Array, /) -> None:
        count, dim, _ = diagonal_blocks.shape
        self.space = ArraySpace((count, dim), dtype=diagonal_blocks.dtype)
        self.diagonal_blocks = diagonal_blocks
        self.solve_plan = SmallLinearSolvePlan(dim)
        self.properties = PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=True,
            positive_definite=True,
            evidence={"positive_definite": "construction"},
        )
        self.preconditioner_id = canonical_fingerprint(
            {
                "kind": "kee2023-block-jacobi-preconditioner",
                "count": count,
                "dim": dim,
                "dtype": str(diagonal_blocks.dtype),
            }
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        vec = jnp.asarray(self.space.validate(residual))
        res = solve_small_linear(self.solve_plan, self.diagonal_blocks, vec)
        return jnp.where(res.successful[:, None], res.value, vec)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        itemsize = self.diagonal_blocks.dtype.itemsize
        return PreconditionerCostEstimate(
            component=self.preconditioner_id,
            storage_bytes=self.diagonal_blocks.size * itemsize,
            apply_workspace_bytes_per_rhs=2 * setup_operator.source.size * itemsize,
            reason="per-particle d x d elastic Hessian diagonal blocks",
        )


def _incremental_potential_and_grad(
    ref: TotalLagrangianReferenceState,
    positions: Array,
    predictive_positions: Array,
    inertia_coeff: Array,
    external_force: Array,
    free_mask: Array,
    mu: Array,
    lam: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Evaluate Kee2023 incremental potential Phi(x), free gradient, and F(x)."""
    dtype = positions.dtype
    dim = positions.shape[1]
    f_mat = _compute_total_lagrangian_deformation_gradient(ref, positions)
    ic = jnp.sum(f_mat * f_mat, axis=(-2, -1))
    j_det = _small_det(f_mat, dim)
    jm1 = j_det - 1.0
    dim_scalar = jnp.asarray(dim, dtype=dtype)
    psi = 0.5 * mu * (ic - dim_scalar) - mu * jm1 + 0.5 * lam * (jm1 * jm1)
    cof = _small_cofactor(f_mat, dim)
    first_pk = mu * f_mat + (lam * jm1 - mu)[..., None, None] * cof

    elastic_force = _compute_total_lagrangian_elastic_force(ref, first_pk)
    diff = positions - predictive_positions
    mass_weight = inertia_coeff * ref.masses.astype(dtype)
    energy = (
        0.5 * compensated_sum(mass_weight * jnp.sum(diff * diff, axis=-1))
        + compensated_sum(
            jnp.where(ref.active_mask, ref.reference_volumes.astype(dtype) * psi, 0.0)
        )
        - compensated_sum(jnp.sum(positions * external_force, axis=-1))
    )
    grad = mass_weight[:, None] * diff - elastic_force - external_force
    grad_free = jnp.where(free_mask[:, None], grad, 0.0)
    return energy, grad_free, f_mat


def _projected_hessian_matvec_and_blocks(
    ref: TotalLagrangianReferenceState,
    f_mat: Array,
    inertia_coeff: Array,
    free_mask: Array,
    mu: Array,
    lam: Array,
    regularization: float,
    /,
) -> tuple[Callable[[Array], Array], Array]:
    """Build SPD projected Hessian matvec and exact d x d per-particle diagonal blocks."""
    dtype = f_mat.dtype
    count, dim, _ = f_mat.shape
    h_psd = stable_neohookean_psd_hessian(f_mat, mu, lam, project_psd=True)
    vol0 = ref.reference_volumes.astype(dtype)
    left = ref.pairs.left_indices
    right = ref.pairs.right_indices
    valid = ref.pair_valid
    grad0 = ref.reference_kernel_gradient.astype(dtype)
    corr = ref.correction_matrix.astype(dtype)
    g_ij = contract("pab,pb->pa", corr[left], grad0)
    g_ji = contract("pab,pb->pa", corr[right], -grad0)
    mass_weight = inertia_coeff * ref.masses.astype(dtype)
    reg = jnp.asarray(regularization, dtype=dtype)
    eye = jnp.eye(dim, dtype=dtype)

    # Diagonal blocks D_i = (m_i / dt^2 + reg) I + V_i0 s_i^T H_i^+ s_i + sum_j V_j0 V_i0^2 g_ji^T H_j^+ g_ji.
    s_vec = scatter_pair_sum(
        ref.pairs,
        vol0[right, None] * g_ij,
        vol0[left, None] * g_ji,
        size=count,
        accumulation="compensated",
        valid=valid,
    )
    self_block = vol0[:, None, None] * contract("nabcd,nb,nd->nac", h_psd, s_vec, s_vec)
    neigh_left = jnp.where(
        valid[:, None, None],
        (vol0[right] * vol0[left] * vol0[left])[:, None, None]
        * contract("pabcd,pb,pd->pac", h_psd[right], g_ji, g_ji),
        0.0,
    )
    neigh_right = jnp.where(
        valid[:, None, None],
        (vol0[left] * vol0[right] * vol0[right])[:, None, None]
        * contract("pabcd,pb,pd->pac", h_psd[left], g_ij, g_ij),
        0.0,
    )
    neigh_block = scatter_pair_sum(
        ref.pairs,
        neigh_left,
        neigh_right,
        size=count,
        accumulation="compensated",
        valid=valid,
    )
    raw_blocks = (
        (mass_weight + reg)[:, None, None] * eye[None, :, :] + self_block + neigh_block
    )
    raw_blocks = 0.5 * (raw_blocks + jnp.swapaxes(raw_blocks, -1, -2))
    diag_blocks = jnp.where(free_mask[:, None, None], raw_blocks, eye[None, :, :])

    def matvec(p: Array) -> Array:
        p_free = jnp.where(free_mask[:, None], p, 0.0)
        dp_ji = p_free[right] - p_free[left]
        df_left = jnp.where(
            valid[:, None, None],
            vol0[right, None, None] * contract("pa,pb->pab", dp_ji, g_ij),
            0.0,
        )
        df_right = jnp.where(
            valid[:, None, None],
            vol0[left, None, None] * contract("pa,pb->pab", -dp_ji, g_ji),
            0.0,
        )
        df = scatter_pair_sum(
            ref.pairs,
            df_left,
            df_right,
            size=count,
            accumulation="compensated",
            valid=valid,
        )
        dp_stress = contract("nabcd,ncd->nab", h_psd, df)
        df_elastic = _compute_total_lagrangian_elastic_force(ref, dp_stress)
        res = (mass_weight + reg)[:, None] * p_free - df_elastic
        return jnp.where(free_mask[:, None], res, p)

    return matvec, diag_blocks


def _solve_spd_newton_step(
    matvec: Callable[[Array], Array],
    diag_blocks: Array,
    rhs: Array,
    solver_kind: ImplicitElasticSolverKind,
    max_pcg_iterations: int,
    pcg_tolerance: float,
    /,
) -> tuple[Array, Array]:
    """Solve H^+ delta = rhs via phydrax.linalg PCG+BlockJacobi or DenseCholesky."""
    count, dim = rhs.shape
    dtype = rhs.dtype
    space = ArraySpace((count, dim), dtype=dtype)
    props = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "construction", "positive_definite": "construction"},
    )
    match solver_kind:
        case "newton-pcg":
            op = FunctionLinearOperator(
                matvec,
                source=space,
                target=space,
                transpose_action=matvec,
                properties=props,
                operator_id="kee2023-projected-hessian",
            )
            precond = _ElasticBlockJacobiPreconditioner(diag_blocks)
            policy = LinearSolvePolicy(
                PCG(),
                preconditioning=PreconditioningPolicy(precond),
                tolerance=TolerancePolicy(
                    relative=pcg_tolerance,
                    absolute=pcg_tolerance,
                    max_steps=max_pcg_iterations,
                ),
                differentiation=DifferentiationPolicy("none"),
                failure=FailurePolicy("status"),
            )
            sol = linalg_solve(LinearSystem(op), rhs, policy=policy)
            return jnp.asarray(sol.value, dtype=dtype), jnp.asarray(
                sol.successful, dtype=jnp.bool_
            )
        case "newton-cholesky":
            n_dof = count * dim
            eye_flat = jnp.eye(n_dof, dtype=dtype).reshape((n_dof, count, dim))
            cols = jax.vmap(matvec)(eye_flat).reshape((n_dof, n_dof))
            dense_h = 0.5 * (cols + cols.T)
            flat_space = ArraySpace((n_dof,), dtype=dtype)
            op_dense = DenseLinearOperator(
                dense_h, source=flat_space, target=flat_space, properties=props
            )
            policy = LinearSolvePolicy(
                DenseCholesky(),
                differentiation=DifferentiationPolicy("none"),
                failure=FailurePolicy("status"),
            )
            sol = linalg_solve(
                LinearSystem(op_dense), rhs.reshape((n_dof,)), policy=policy
            )
            return jnp.asarray(sol.value, dtype=dtype).reshape((count, dim)), jnp.asarray(
                sol.successful, dtype=jnp.bool_
            )
        case _:
            assert_never(solver_kind)


def _run_projected_newton_primal(
    ref: TotalLagrangianReferenceState,
    solver_kind: ImplicitElasticSolverKind,
    max_newton_iterations: int,
    newton_tolerance: float,
    max_pcg_iterations: int,
    pcg_tolerance: float,
    line_search_steps: int,
    armijo_c1: float,
    line_search_shrink: float,
    hessian_regularization: float,
    initial_positions: Array,
    predictive_positions: Array,
    inertia_coeff: Array,
    external_force: Array,
    free_mask: Array,
    mu: Array,
    lam: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Projected Newton-PCG / Cholesky with Armijo backtracking line search."""
    dtype = initial_positions.dtype
    tol = jnp.asarray(newton_tolerance, dtype=dtype)
    c1 = jnp.asarray(armijo_c1, dtype=dtype)
    shrink = jnp.asarray(line_search_shrink, dtype=dtype)

    e0, g0, _ = _incremental_potential_and_grad(
        ref,
        initial_positions,
        predictive_positions,
        inertia_coeff,
        external_force,
        free_mask,
        mu,
        lam,
    )
    del e0
    init_norm = jnp.linalg.norm(g0)
    init_ok = jnp.isfinite(init_norm)
    init_carry = (
        initial_positions,
        init_norm,
        jnp.asarray(0, dtype=jnp.int32),
        init_ok & (init_norm <= tol),
        init_ok,
    )

    def newton_step(
        _: Array, carry: tuple[Array, Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array, Array]:
        x_curr, g_norm, iters, done, solver_ok = carry

        def do_step(_unused: None) -> tuple[Array, Array, Array, Array, Array]:
            energy, grad_free, f_mat = _incremental_potential_and_grad(
                ref,
                x_curr,
                predictive_positions,
                inertia_coeff,
                external_force,
                free_mask,
                mu,
                lam,
            )
            matvec, diag_blocks = _projected_hessian_matvec_and_blocks(
                ref, f_mat, inertia_coeff, free_mask, mu, lam, hessian_regularization
            )
            step_dir, lin_ok = _solve_spd_newton_step(
                matvec,
                diag_blocks,
                -grad_free,
                solver_kind,
                max_pcg_iterations,
                pcg_tolerance,
            )
            step_dir = jnp.where(free_mask[:, None], step_dir, 0.0)
            step_finite = jnp.all(jnp.isfinite(step_dir))
            slope = jnp.sum(grad_free * step_dir)
            use_newton = lin_ok & step_finite & (slope < 0.0)
            descent = jnp.where(use_newton, step_dir, -grad_free)
            desc_slope = jnp.sum(grad_free * descent)

            def ls_body(
                _: Array, ls_carry: tuple[Array, Array, Array]
            ) -> tuple[Array, Array, Array]:
                alpha, x_best, accepted = ls_carry
                x_try = x_curr + alpha * descent
                e_try, _, _ = _incremental_potential_and_grad(
                    ref,
                    x_try,
                    predictive_positions,
                    inertia_coeff,
                    external_force,
                    free_mask,
                    mu,
                    lam,
                )
                armijo_ok = jnp.isfinite(e_try) & (
                    e_try <= energy + c1 * alpha * desc_slope
                )
                take = (~accepted) & armijo_ok
                return (
                    jnp.where(accepted | take, alpha, alpha * shrink),
                    jnp.where(take, x_try, x_best),
                    accepted | take,
                )

            _, x_next, accepted = jax.lax.fori_loop(
                0,
                line_search_steps,
                ls_body,
                (
                    jnp.asarray(1.0, dtype=dtype),
                    x_curr,
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
            )
            step_ok = lin_ok & step_finite & accepted
            x_updated = jnp.where(step_ok, x_next, x_curr)
            _, g_next, _ = _incremental_potential_and_grad(
                ref,
                x_updated,
                predictive_positions,
                inertia_coeff,
                external_force,
                free_mask,
                mu,
                lam,
            )
            next_norm = jnp.linalg.norm(g_next)
            next_ok = solver_ok & step_ok & jnp.isfinite(next_norm)
            return x_updated, next_norm, iters + 1, next_ok & (next_norm <= tol), next_ok

        return jax.lax.cond(done | (~solver_ok), lambda _: carry, do_step, operand=None)

    return jax.lax.fori_loop(0, max_newton_iterations, newton_step, init_carry)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))
def _kee2023_solve_ift(
    ref: TotalLagrangianReferenceState,
    solver_kind: ImplicitElasticSolverKind,
    max_newton_iterations: int,
    newton_tolerance: float,
    max_pcg_iterations: int,
    pcg_tolerance: float,
    line_search_steps: int,
    armijo_c1: float,
    line_search_shrink: float,
    hessian_regularization: float,
    initial_positions: Array,
    predictive_positions: Array,
    inertia_coeff: Array,
    external_force: Array,
    free_mask: Array,
    mu: Array,
    lam: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    return _run_projected_newton_primal(
        ref,
        solver_kind,
        max_newton_iterations,
        newton_tolerance,
        max_pcg_iterations,
        pcg_tolerance,
        line_search_steps,
        armijo_c1,
        line_search_shrink,
        hessian_regularization,
        initial_positions,
        predictive_positions,
        inertia_coeff,
        external_force,
        free_mask,
        mu,
        lam,
    )


def _kee2023_solve_fwd(
    ref: TotalLagrangianReferenceState,
    solver_kind: ImplicitElasticSolverKind,
    max_newton_iterations: int,
    newton_tolerance: float,
    max_pcg_iterations: int,
    pcg_tolerance: float,
    line_search_steps: int,
    armijo_c1: float,
    line_search_shrink: float,
    hessian_regularization: float,
    initial_positions: Array,
    predictive_positions: Array,
    inertia_coeff: Array,
    external_force: Array,
    free_mask: Array,
    mu: Array,
    lam: Array,
) -> tuple[
    tuple[Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array, Array],
]:
    out = _run_projected_newton_primal(
        ref,
        solver_kind,
        max_newton_iterations,
        newton_tolerance,
        max_pcg_iterations,
        pcg_tolerance,
        line_search_steps,
        armijo_c1,
        line_search_shrink,
        hessian_regularization,
        initial_positions,
        predictive_positions,
        inertia_coeff,
        external_force,
        free_mask,
        mu,
        lam,
    )
    x_star = out[0]
    residuals = (
        x_star,
        predictive_positions,
        inertia_coeff,
        external_force,
        free_mask,
        mu,
        lam,
    )
    return out, residuals


def _kee2023_solve_bwd(
    ref: TotalLagrangianReferenceState,
    solver_kind: ImplicitElasticSolverKind,
    max_newton_iterations: int,
    newton_tolerance: float,
    max_pcg_iterations: int,
    pcg_tolerance: float,
    line_search_steps: int,
    armijo_c1: float,
    line_search_shrink: float,
    hessian_regularization: float,
    residuals: tuple[Array, Array, Array, Array, Array, Array, Array],
    cotangents: tuple[Array, Array, Array, Array, Array],
) -> tuple[Array, Array, Array, Array, None, Array, Array]:
    del (
        max_newton_iterations,
        newton_tolerance,
        line_search_steps,
        armijo_c1,
        line_search_shrink,
    )
    x_star, pred_pos, inertia_coeff, ext_force, free_mask, mu, lam = residuals
    x_bar = jnp.where(free_mask[:, None], cotangents[0], 0.0)

    def grad_residual(
        x: Array, p_pos: Array, in_c: Array, f_ext: Array, mu_v: Array, lam_v: Array
    ) -> Array:
        _, g_free, _ = _incremental_potential_and_grad(
            ref, x, p_pos, in_c, f_ext, free_mask, mu_v, lam_v
        )
        return g_free

    # Exact linear adjoint system: H_exact(x*) w = x_bar on free DOFs.
    def exact_hess_mv(p: Array) -> Array:
        p_free = jnp.where(free_mask[:, None], p, 0.0)
        _, jvp_out = jax.jvp(
            lambda x: grad_residual(x, pred_pos, inertia_coeff, ext_force, mu, lam),
            (x_star,),
            (p_free,),
        )
        return jnp.where(free_mask[:, None], jvp_out, p)

    f_star = _compute_total_lagrangian_deformation_gradient(ref, x_star)
    _, diag_blocks = _projected_hessian_matvec_and_blocks(
        ref, f_star, inertia_coeff, free_mask, mu, lam, hessian_regularization
    )
    adjoint_w, _ = _solve_spd_newton_step(
        exact_hess_mv,
        diag_blocks,
        x_bar,
        solver_kind,
        max_pcg_iterations,
        pcg_tolerance,
    )
    adjoint_w = jnp.where(free_mask[:, None], adjoint_w, 0.0)

    _, vjp_fn = jax.vjp(
        grad_residual,
        x_star,
        pred_pos,
        inertia_coeff,
        ext_force,
        mu,
        lam,
    )
    x_fixed_bar, pred_bar, in_bar, ext_bar, mu_bar, lam_bar = vjp_fn(-adjoint_w)
    init_bar = jnp.where(free_mask[:, None], 0.0, cotangents[0] + x_fixed_bar)
    return (
        init_bar,
        pred_bar,
        in_bar,
        ext_bar,
        None,
        mu_bar,
        lam_bar,
    )


_kee2023_solve_ift.defvjp(_kee2023_solve_fwd, _kee2023_solve_bwd)


@final
class Kee2023ImplicitElasticSPHResult(StrictModule):
    """Implicit Stable Neo-Hookean Solid SPH solution and solver convergence evidence."""

    positions: Array
    velocities: Array
    deformation_gradient: Array
    residual_norm: Array
    newton_iterations: Array
    converged: Array
    successful: Array


@final
class Kee2023ImplicitElasticSPHPlan(StrictModule, NonTrainableState):
    """Kee et al. (2023) Implicit Total-Lagrangian Stable Neo-Hookean Solid SPH."""

    solver_kind: ImplicitElasticSolverKind = eqx.field(static=True)
    max_newton_iterations: int = eqx.field(static=True)
    newton_tolerance: float = eqx.field(static=True)
    max_pcg_iterations: int = eqx.field(static=True)
    pcg_tolerance: float = eqx.field(static=True)
    line_search_steps: int = eqx.field(static=True)
    armijo_c1: float = eqx.field(static=True)
    line_search_shrink: float = eqx.field(static=True)
    hessian_regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        solver_kind: ImplicitElasticSolverKind = "newton-pcg",
        max_newton_iterations: int = 25,
        newton_tolerance: float = 1.0e-10,
        max_pcg_iterations: int = 200,
        pcg_tolerance: float = 1.0e-10,
        line_search_steps: int = 12,
        armijo_c1: float = 1.0e-4,
        line_search_shrink: float = 0.5,
        hessian_regularization: float = 1.0e-10,
        plan_id: str | None = None,
    ) -> None:
        kind = parse(solver_kind, ImplicitElasticSolverKind, "solver_kind")
        max_n = int(max_newton_iterations)
        max_p = int(max_pcg_iterations)
        ls_steps = int(line_search_steps)
        n_tol = float(newton_tolerance)
        p_tol = float(pcg_tolerance)
        c1 = float(armijo_c1)
        shrink = float(line_search_shrink)
        reg = float(hessian_regularization)
        if max_n <= 0 or max_p <= 0 or ls_steps <= 0:
            raise ValueError("Iteration counts must be positive.")
        if any(not isfinite(v) or v <= 0.0 for v in (n_tol, p_tol, c1, reg)):
            raise ValueError(
                "Tolerances, Armijo c1, and regularization must be positive."
            )
        if not isfinite(shrink) or not (0.0 < shrink < 1.0):
            raise ValueError("line_search_shrink must lie in (0, 1).")
        generated = canonical_fingerprint(
            {
                "kind": "kee2023-implicit-elastic-sph-plan",
                "solver_kind": kind,
                "max_newton_iterations": max_n,
                "newton_tolerance": n_tol,
                "max_pcg_iterations": max_p,
                "pcg_tolerance": p_tol,
                "line_search_steps": ls_steps,
                "armijo_c1": c1,
                "line_search_shrink": shrink,
                "hessian_regularization": reg,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.solver_kind = kind
        self.max_newton_iterations = max_n
        self.newton_tolerance = n_tol
        self.max_pcg_iterations = max_p
        self.pcg_tolerance = p_tol
        self.line_search_steps = ls_steps
        self.armijo_c1 = c1
        self.line_search_shrink = shrink
        self.hessian_regularization = reg
        self.plan_id = identifier

    def step(
        self,
        ref: TotalLagrangianReferenceState,
        current_positions: ArrayLike,
        current_velocities: ArrayLike,
        mu: ArrayLike,
        lam: ArrayLike,
        step_size: ArrayLike | None = None,
        /,
        *,
        external_force: ArrayLike | None = None,
        fixed_mask: ArrayLike | None = None,
        fixed_positions: ArrayLike | None = None,
    ) -> Kee2023ImplicitElasticSPHResult:
        """Solve one implicit dynamic (or quasi-static if ``step_size is None``) step."""
        if not isinstance(ref, TotalLagrangianReferenceState):
            raise TypeError("ref must be a TotalLagrangianReferenceState.")
        x_curr = jnp.asarray(current_positions)
        dtype = x_curr.dtype
        v_curr = jnp.asarray(current_velocities, dtype=dtype)
        if x_curr.shape != ref.reference_positions.shape or v_curr.shape != x_curr.shape:
            raise ValueError("Positions and velocities must match reference shape.")
        mu_arr = jnp.asarray(mu, dtype=dtype).reshape(())
        lam_arr = jnp.asarray(lam, dtype=dtype).reshape(())
        count = x_curr.shape[0]

        if fixed_mask is None:
            fixed = jnp.zeros((count,), dtype=jnp.bool_)
        else:
            fixed = jnp.asarray(fixed_mask, dtype=jnp.bool_)
            if fixed.shape != (count,):
                raise ValueError("fixed_mask must have particle-capacity shape.")
        free_mask = ref.active_mask & ~fixed

        if fixed_positions is None:
            x_init = x_curr
        else:
            x_fix = jnp.asarray(fixed_positions, dtype=dtype)
            if x_fix.shape != x_curr.shape:
                raise ValueError("fixed_positions must match particle position shape.")
            x_init = jnp.where(fixed[:, None], x_fix, x_curr)

        if step_size is None:
            inertia_coeff = jnp.asarray(0.0, dtype=dtype)
            pred_pos = x_init
            dt = jnp.asarray(1.0, dtype=dtype)
            is_dynamic = False
        else:
            dt = jnp.asarray(step_size, dtype=dtype).reshape(())
            inertia_coeff = jnp.asarray(1.0, dtype=dtype) / (dt * dt)
            pred_pos = jnp.where(fixed[:, None], x_init, x_curr + dt * v_curr)
            is_dynamic = True

        ext = (
            jnp.zeros_like(x_curr)
            if external_force is None
            else jnp.asarray(external_force, dtype=dtype)
        )
        if ext.shape != x_curr.shape:
            raise ValueError("external_force must match particle position shape.")

        x_next, res_norm, iters, converged, solver_ok = _kee2023_solve_ift(
            ref,
            self.solver_kind,
            self.max_newton_iterations,
            self.newton_tolerance,
            self.max_pcg_iterations,
            self.pcg_tolerance,
            self.line_search_steps,
            self.armijo_c1,
            self.line_search_shrink,
            self.hessian_regularization,
            x_init,
            pred_pos,
            inertia_coeff,
            ext,
            free_mask,
            mu_arr,
            lam_arr,
        )
        v_next = (
            jnp.where(free_mask[:, None], (x_next - x_curr) / dt, 0.0)
            if is_dynamic
            else jnp.zeros_like(v_curr)
        )
        f_next = _compute_total_lagrangian_deformation_gradient(ref, x_next)
        successful = (
            converged & solver_ok & jnp.all(jnp.isfinite(x_next)) & jnp.isfinite(res_norm)
        )
        return Kee2023ImplicitElasticSPHResult(
            positions=x_next,
            velocities=v_next,
            deformation_gradient=f_next,
            residual_norm=res_norm,
            newton_iterations=iters,
            converged=converged,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Inverse-Cholesky Strictly Positive Anisotropic Diffusion & Strang-QSS Reaction
# ---------------------------------------------------------------------------


@final
class AnisotropicDiffusionResult(StrictModule):
    """Strictly positive inverse-Cholesky anisotropic diffusion rate and diagnostics."""

    rate: Array
    pair_conductance: Array
    maximum_stable_dt: Array
    total_conservation_defect: Array
    successful: Array


def _pair_inverse_cholesky_factors(
    d_tensor: Array,
    left: Array,
    right: Array,
    active: Array,
    base_valid: Array,
    solve_plan: SmallLinearSolvePlan,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute symmetric pair harmonic-mean Cholesky factors for anisotropic diffusion."""
    dtype = d_tensor.dtype
    num_pairs = left.shape[0]
    dim = d_tensor.shape[-1]
    eye_d = jnp.eye(dim, dtype=dtype)
    if d_tensor.ndim == 2:
        chol = prepare_local_block_factorization(
            d_tensor[None, :, :], positive_definite=True
        )
        chol_ok = ~chol.failed_blocks[0]
        l_safe = jnp.where(chol_ok, chol.factors[0], eye_d)
        l_pair = jnp.broadcast_to(l_safe[None, :, :], (num_pairs, dim, dim))
        ones_bool = jnp.ones((num_pairs,), dtype=jnp.bool_)
        return l_pair, chol_ok, ones_bool, jnp.broadcast_to(chol_ok, (num_pairs,))

    chol_nodes = prepare_local_block_factorization(d_tensor, positive_definite=True)
    chol_ok = jnp.all(~active | ~chol_nodes.failed_blocks)
    eye_batch = eye_d[None, :, :]
    d_left = jnp.where(base_valid[:, None, None], d_tensor[left], eye_batch)
    d_right = jnp.where(base_valid[:, None, None], d_tensor[right], eye_batch)
    d_sum = d_left + d_right
    solved = jax.vmap(
        lambda col: solve_small_linear(solve_plan, d_sum, col),
        in_axes=-1,
        out_axes=-1,
    )(d_right)
    harm_ok = jnp.all(solved.successful, axis=-1)
    d_half = contract("pab,pbc->pac", d_left, solved.value)
    d_pair = d_half + jnp.swapaxes(d_half, -1, -2)
    d_pair_safe = jnp.where((base_valid & harm_ok)[:, None, None], d_pair, eye_batch)
    chol_pair = prepare_local_block_factorization(d_pair_safe, positive_definite=True)
    pair_chol_ok = ~chol_pair.failed_blocks
    l_pair = jnp.where(
        (base_valid & harm_ok & pair_chol_ok)[:, None, None],
        chol_pair.factors,
        eye_batch,
    )
    return l_pair, chol_ok, harm_ok, pair_chol_ok


@final
class InverseCholeskyAnisotropicDiffusionPlan(StrictModule, NonTrainableState):
    """Strictly positive anisotropic diffusion via inverse-Cholesky D = L L^T (Zhang et al. 2021)."""

    kernel: AbstractSPHSmoothingKernel
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        /,
        *,
        regularization: float = 1.0e-6,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        reg = float(regularization)
        if not isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "inverse-cholesky-anisotropic-diffusion-plan",
                "kernel": kernel.kernel_id,
                "regularization": reg,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.kernel = kernel
        self.regularization = reg
        self.plan_id = identifier

    def evaluate(
        self,
        field: ArrayLike,
        positions: ArrayLike,
        volumes: ArrayLike,
        diffusion_tensor: ArrayLike,
        pairs: ParticlePairRelation,
        smoothing_length: float,
        /,
        *,
        active_mask: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> AnisotropicDiffusionResult:
        """Evaluate du_i/dt = sum_j 2 V_j (det D_ij)^(1/d) (-r~_ij . gradW(r~_ij) / (||r~_ij||^2 + reg h^2)) (u_j - u_i)."""
        u = jnp.asarray(field)
        dtype = u.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        pos = jnp.asarray(positions, dtype=dtype)
        vol = jnp.asarray(volumes, dtype=dtype)
        d_tensor = jnp.asarray(diffusion_tensor, dtype=dtype)
        count, dim = pos.shape
        if u.shape[0] != count or vol.shape != (count,):
            raise ValueError("field and volumes must match particle count.")
        if dim != self.kernel.dimension:
            raise ValueError("Position dimension must match kernel dimension.")
        if d_tensor.shape not in ((dim, dim), (count, dim, dim)):
            raise ValueError(
                "diffusion_tensor must have shape (d, d) or (particles, d, d)."
            )
        active = (
            jnp.ones((count,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != (count,):
            raise ValueError("active_mask must have shape (particles,).")

        h = jnp.asarray(smoothing_length, dtype=dtype)
        geometry = particle_pair_geometry(pos, pairs, box=box)
        left = pairs.left_indices
        right = pairs.right_indices
        base_valid = (
            pairs.valid
            & geometry.valid
            & active[left]
            & active[right]
            & (geometry.distance > zero)
        )

        # Normalized unit-determinant Cholesky D~ = (det D_bar)^(-1/d) D_bar = L~ L~^T.
        solve_plan = SmallLinearSolvePlan(dim)
        l_pair, chol_ok, harm_ok, pair_chol_ok = _pair_inverse_cholesky_factors(
            d_tensor, left, right, active, base_valid, solve_plan
        )
        diag_l = jnp.diagonal(l_pair, axis1=-2, axis2=-1)
        safe_diag_l = jnp.where(diag_l > zero, diag_l, one)
        inv_dim = jnp.asarray(1.0 / dim, dtype=dtype)
        log_det_pair = 2.0 * jnp.sum(jnp.log(safe_diag_l), axis=-1)
        det_scale = jnp.exp(inv_dim * log_det_pair)
        sqrt_det_scale = jnp.exp(0.5 * inv_dim * log_det_pair)

        y_sol = solve_small_linear(solve_plan, l_pair, geometry.displacement)
        r_tilde = sqrt_det_scale[:, None] * y_sol.value
        r_tilde_sq = jnp.sum(r_tilde * r_tilde, axis=-1)
        safe_r_tilde_sq = jnp.where(r_tilde_sq > zero, r_tilde_sq, one)
        dist_tilde = jnp.where(r_tilde_sq > zero, jnp.sqrt(safe_r_tilde_sq), zero)

        valid = (
            base_valid
            & harm_ok
            & pair_chol_ok
            & y_sol.successful
            & (dist_tilde > zero)
            & (dist_tilde < self.kernel.support_radius(h))
        )
        grad_w_tilde = self.kernel.gradient(r_tilde, dist_tilde, h).astype(dtype)
        # For radial SPH kernels W'(r~) <= 0, so -(r~_ij . grad_r~ W_ij) >= 0 everywhere.
        neg_r_dot_grad = jnp.maximum(-jnp.sum(r_tilde * grad_w_tilde, axis=-1), zero)
        reg_scale = jnp.asarray(self.regularization, dtype=dtype) * (h * h)
        inv_denom = one / (r_tilde_sq + reg_scale)
        pair_conductance = jnp.where(
            valid, 2.0 * det_scale * neg_r_dot_grad * inv_denom, zero
        )

        u_2d = u[:, None] if u.ndim == 1 else u
        du = u_2d[right] - u_2d[left]
        left_flux = (vol[right] * pair_conductance)[:, None] * du
        right_flux = -(vol[left] * pair_conductance)[:, None] * du
        rate_2d = scatter_pair_sum(
            pairs,
            left_flux,
            right_flux,
            size=count,
            accumulation="compensated",
            valid=valid,
        )
        rate_2d = jnp.where(active[:, None], rate_2d, zero)
        rate = rate_2d[:, 0] if u.ndim == 1 else rate_2d

        # Exact discrete maximum-principle diagonal bound: dt <= 1 / max_i (sum_j V_j c_ij).
        diag_rate = scatter_pair_sum(
            pairs,
            vol[right] * pair_conductance,
            vol[left] * pair_conductance,
            size=count,
            accumulation="compensated",
            valid=valid,
        )
        max_diag = jnp.max(jnp.where(active, diag_rate, zero))
        max_dt = jnp.where(
            max_diag > zero, one / jnp.where(max_diag > zero, max_diag, one), jnp.inf
        )
        total_balance = compensated_sum(
            jnp.where(active[:, None], vol[:, None] * rate_2d, zero), axis=0
        )
        defect = jnp.linalg.norm(total_balance)
        successful = (
            chol_ok
            & jnp.all(~base_valid | (harm_ok & pair_chol_ok & y_sol.successful))
            & jnp.all(jnp.isfinite(rate))
            & jnp.all(pair_conductance >= zero)
        )
        return AnisotropicDiffusionResult(
            rate=rate,
            pair_conductance=pair_conductance,
            maximum_stable_dt=max_dt,
            total_conservation_defect=defect,
            successful=successful,
        )

    def step_explicit(
        self,
        field: ArrayLike,
        positions: ArrayLike,
        volumes: ArrayLike,
        diffusion_tensor: ArrayLike,
        pairs: ParticlePairRelation,
        smoothing_length: float,
        step_size: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> tuple[Array, AnisotropicDiffusionResult]:
        """Advance anisotropic diffusion one explicit Euler step preserving positivity."""
        u = jnp.asarray(field)
        dt = jnp.asarray(step_size, dtype=u.dtype).reshape(())
        res = self.evaluate(
            u,
            positions,
            volumes,
            diffusion_tensor,
            pairs,
            smoothing_length,
            active_mask=active_mask,
            box=box,
        )
        return u + dt * res.rate, res


def _phi1_neg(z: Array, /) -> Array:
    """Evaluate (1 - exp(-z)) / z accurately for all z >= 0."""
    dtype = z.dtype
    small = z < jnp.asarray(1.0e-5, dtype=dtype)
    safe_z = jnp.where(small, jnp.asarray(1.0, dtype=dtype), z)
    taylor = 1.0 - 0.5 * z + (z * z) / 6.0 - (z * z * z) / 24.0
    exact = -jnp.expm1(-safe_z) / safe_z
    return jnp.where(small, taylor, exact)


def _qss_exponential_update(
    u: Array, production: Array, destruction: Array, dt: Array, /
) -> Array:
    """Exact positivity-preserving QSS update u_next = u*exp(-dt*D) + dt*P*phi1(-dt*D)."""
    d_pos = jnp.maximum(destruction, 0.0)
    z = dt * d_pos
    return u * jnp.exp(-z) + dt * production * _phi1_neg(z)


@final
class StrangQSSReactionPlan(StrictModule, NonTrainableState):
    """Strang-split Quasi-Steady-State (QSS) stiff reaction integrator."""

    order: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, *, order: int = 2, plan_id: str | None = None) -> None:
        order_ = int(order)
        if order_ not in (1, 2):
            raise ValueError("StrangQSSReactionPlan supports QSS order 1 or 2.")
        generated = canonical_fingerprint(
            {"kind": "strang-qss-reaction-plan", "order": order_}
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.order = order_
        self.plan_id = identifier

    def step_reaction(
        self,
        state: ArrayLike,
        production: Callable[[Array], Array] | ArrayLike,
        destruction: Callable[[Array], Array] | ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> Array:
        """Advance stiff reaction du/dt = P(u) - D(u)*u with unconditional positivity."""
        u = jnp.asarray(state)
        dtype = u.dtype
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        p0 = (
            jnp.asarray(production(u), dtype=dtype)
            if callable(production)
            else jnp.broadcast_to(jnp.asarray(production, dtype=dtype), u.shape)
        )
        d0 = (
            jnp.asarray(destruction(u), dtype=dtype)
            if callable(destruction)
            else jnp.broadcast_to(jnp.asarray(destruction, dtype=dtype), u.shape)
        )
        u_pred = _qss_exponential_update(u, p0, d0, dt)
        if self.order == 1 or (not callable(production) and not callable(destruction)):
            return u_pred
        p1 = jnp.asarray(production(u_pred), dtype=dtype) if callable(production) else p0
        d1 = (
            jnp.asarray(destruction(u_pred), dtype=dtype) if callable(destruction) else d0
        )
        return _qss_exponential_update(u, 0.5 * (p0 + p1), 0.5 * (d0 + d1), dt)

    def step_strang(
        self,
        state: ArrayLike,
        diffusion_step: Callable[[Array, Array], Array],
        production: Callable[[Array], Array] | ArrayLike,
        destruction: Callable[[Array], Array] | ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> Array:
        """Symmetric 2nd-order Strang splitting: QSS(dt/2) -> Diffusion(dt) -> QSS(dt/2)."""
        u = jnp.asarray(state)
        dt = jnp.asarray(step_size, dtype=u.dtype).reshape(())
        half_dt = jnp.asarray(0.5, dtype=u.dtype) * dt
        u_half = self.step_reaction(u, production, destruction, half_dt)
        u_diff = jnp.asarray(diffusion_step(u_half, dt), dtype=u.dtype)
        return self.step_reaction(u_diff, production, destruction, half_dt)


__all__ = [
    "AbstractTotalLagrangianConstitutiveLaw",
    "AnisotropicDiffusionResult",
    "HolzapfelOgdenActiveCardiacLaw",
    "HourglassMode",
    "ImplicitElasticSolverKind",
    "InverseCholeskyAnisotropicDiffusionPlan",
    "Kee2023ImplicitElasticSPHPlan",
    "Kee2023ImplicitElasticSPHResult",
    "StVenantKirchhoffLaw",
    "StableNeoHookeanLaw",
    "StrangQSSReactionPlan",
    "TotalLagrangianReferenceState",
    "TotalLagrangianSPHPlan",
    "TotalLagrangianSPHResult",
    "stable_neohookean_psd_hessian",
]
