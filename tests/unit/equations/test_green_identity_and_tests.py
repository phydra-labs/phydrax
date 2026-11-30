#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._frozendict import frozendict
from phydrax.equations import (
    AbstractGreenIdentity,
    audit_evolution_green_identity,
    audit_green_identity,
    BiharmonicGreenIdentity,
    BoundaryPartition,
    DispersionExponentialTestBasis,
    EllipticGreenIdentity,
    evaluate_trefftz_traces,
    EvolutionGreenIdentity,
    HarmonicPolynomialBasis,
    HelmholtzPlaneWaveBasis,
    LinearTrefftzField,
    ModifiedHelmholtzRadialBasis,
    OrderR1DGreenIdentity,
    PolygonExponentialTestBasis,
    PolyharmonicAlmansiBasis,
    SeparatedHarmonicTestBasis,
    SpaceTimeDispersionBasis,
    SpaceTimeHeatRadialBasis,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    audit_trial_space,
    DispersionExponentialTestBasis as TrefftzDispersionBasis,
    evaluate_trefftz_traces as trefftz_evaluate_traces,
    ModifiedHelmholtzRadialBasis as TrefftzModifiedHelmholtzBasis,
    PolygonExponentialTestBasis as TrefftzPolygonBasis,
    SeparatedHarmonicTestBasis as TrefftzSeparatedBasis,
    SpaceTimeDispersionBasis as TrefftzSpaceTimeDispersionBasis,
    SpaceTimeHeatRadialBasis as TrefftzSpaceTimeHeatBasis,
)


def _gauss_legendre_1d(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return mid + half * nodes, half * weights


def _interval_quadrature(
    a: float,
    b: float,
    n_vol: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v_x, v_w = _gauss_legendre_1d(a, b, n_vol)
    v_coords = v_x[:, None]
    b_coords = np.asarray([[a], [b]], dtype=np.float64)
    b_normals = np.asarray([[-1.0], [1.0]], dtype=np.float64)
    b_weights = np.asarray([1.0, 1.0], dtype=np.float64)
    return v_coords, v_w, b_coords, b_normals, b_weights


def _box_2d_quadrature(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    n_1d: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    qx, wx = _gauss_legendre_1d(x0, x1, n_1d)
    qy, wy = _gauss_legendre_1d(y0, y1, n_1d)
    xx, yy = np.meshgrid(qx, qy, indexing="ij")
    ww = np.outer(wx, wy)
    v_coords = np.stack((xx.ravel(), yy.ravel()), axis=-1)
    v_weights = ww.ravel()

    # Four edges: bottom, right, top, left
    b_coords = np.concatenate(
        (
            np.stack((qx, np.full_like(qx, y0)), axis=-1),
            np.stack((np.full_like(qy, x1), qy), axis=-1),
            np.stack((qx, np.full_like(qx, y1)), axis=-1),
            np.stack((np.full_like(qy, x0), qy), axis=-1),
        ),
        axis=0,
    )
    b_normals = np.concatenate(
        (
            np.tile(np.asarray([[0.0, -1.0]]), (n_1d, 1)),
            np.tile(np.asarray([[1.0, 0.0]]), (n_1d, 1)),
            np.tile(np.asarray([[0.0, 1.0]]), (n_1d, 1)),
            np.tile(np.asarray([[-1.0, 0.0]]), (n_1d, 1)),
        ),
        axis=0,
    )
    b_weights = np.concatenate((wx, wy, wx, wy), axis=0)
    return v_coords, v_weights, b_coords, b_normals, b_weights


def _disk_2d_quadrature(
    center: tuple[float, float],
    radius: float,
    n_r: int = 16,
    n_theta: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cx, cy = center
    r_nodes, r_weights = _gauss_legendre_1d(0.0, radius, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)

    rr, tt = np.meshgrid(r_nodes, theta, indexing="ij")
    v_coords = np.stack((cx + rr * np.cos(tt), cy + rr * np.sin(tt)), axis=-1).reshape(
        -1, 2
    )
    v_weights = (np.outer(r_nodes * r_weights, w_theta)).ravel()

    b_coords = np.stack(
        (cx + radius * np.cos(theta), cy + radius * np.sin(theta)),
        axis=-1,
    )
    b_normals = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    b_weights = radius * w_theta
    return v_coords, v_weights, b_coords, b_normals, b_weights


def _ball_3d_quadrature(
    center: tuple[float, float, float],
    radius: float,
    n_r: int = 10,
    n_mu: int = 10,
    n_phi: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, cz = center
    r_nodes, r_weights = _gauss_legendre_1d(0.0, radius, n_r)
    mu_nodes, mu_weights = _gauss_legendre_1d(-1.0, 1.0, n_mu)
    phi_nodes = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    phi_weights = np.full((n_phi,), 2.0 * math.pi / n_phi, dtype=np.float64)

    rr, mm, pp = np.meshgrid(r_nodes, mu_nodes, phi_nodes, indexing="ij")
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mm * mm))
    vx = cx + rr * sin_theta * np.cos(pp)
    vy = cy + rr * sin_theta * np.sin(pp)
    vz = cz + rr * mm
    v_coords = np.stack((vx, vy, vz), axis=-1).reshape(-1, 3)
    v_weights = (
        (r_nodes * r_nodes * r_weights)[:, None, None]
        * mu_weights[None, :, None]
        * phi_weights[None, None, :]
    ).ravel()

    mm_b, pp_b = np.meshgrid(mu_nodes, phi_nodes, indexing="ij")
    st_b = np.sqrt(np.maximum(0.0, 1.0 - mm_b * mm_b))
    nx = st_b * np.cos(pp_b)
    ny = st_b * np.sin(pp_b)
    nz = mm_b
    b_normals = np.stack((nx, ny, nz), axis=-1).reshape(-1, 3)
    b_coords = np.asarray([cx, cy, cz], dtype=np.float64)[None, :] + radius * b_normals
    b_weights = ((radius * radius) * mu_weights[:, None] * phi_weights[None, :]).ravel()
    return v_coords, v_weights, b_coords, b_normals, b_weights


def _triangle_2d_quadrature(
    vertices: np.ndarray,
    n_1d: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Duffy map on triangle (v0, v1, v2)
    v0, v1, v2 = vertices[0], vertices[1], vertices[2]
    det = abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]))
    s_nodes, s_weights = _gauss_legendre_1d(0.0, 1.0, n_1d)
    t_nodes, t_weights = _gauss_legendre_1d(0.0, 1.0, n_1d)
    ss, tt = np.meshgrid(s_nodes, t_nodes, indexing="ij")
    u = ss
    v = (1.0 - ss) * tt
    w0 = 1.0 - u - v
    v_coords = (
        w0[..., None] * v0[None, None, :]
        + u[..., None] * v1[None, None, :]
        + v[..., None] * v2[None, None, :]
    ).reshape(-1, 2)
    v_weights = (det * (1.0 - ss) * np.outer(s_weights, t_weights)).ravel()

    centroid = np.mean(vertices, axis=0)
    b_c_list: list[np.ndarray] = []
    b_n_list: list[np.ndarray] = []
    b_w_list: list[np.ndarray] = []
    for i in range(3):
        a = vertices[i]
        b = vertices[(i + 1) % 3]
        edge = b - a
        edge_len = float(np.linalg.norm(edge))
        normal = np.asarray([edge[1], -edge[0]], dtype=np.float64) / edge_len
        if float(np.dot(normal, 0.5 * (a + b) - centroid)) < 0.0:
            normal = -normal
        pts = a[None, :] + s_nodes[:, None] * edge[None, :]
        b_c_list.append(pts)
        b_n_list.append(np.tile(normal[None, :], (n_1d, 1)))
        b_w_list.append(edge_len * s_weights)
    return (
        v_coords,
        v_weights,
        np.concatenate(b_c_list, axis=0),
        np.concatenate(b_n_list, axis=0),
        np.concatenate(b_w_list, axis=0),
    )


def _ad_reference_traces(
    eval_fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    trace_kinds: tuple[str, ...],
    *,
    spatial_dim: int,
) -> dict[str, Array]:
    is_spacetime = coords.shape[-1] == spatial_dim + 1
    flat_c = coords.reshape((-1, coords.shape[-1]))
    flat_n = normals.reshape((-1, spatial_dim))
    batch_shape = coords.shape[:-1]

    def _spatial_fn(pt: Array) -> Callable[[Array], Array]:
        if is_spacetime:
            t = pt[spatial_dim]
            return lambda x: eval_fn(jnp.concatenate((x, t[None]), axis=0))
        return eval_fn

    def _grad_pt(pt: Array) -> Array:
        x = pt[:spatial_dim]
        return jnp.moveaxis(jax.jacfwd(_spatial_fn(pt))(x), -1, 0)

    def _lap_pt(pt: Array) -> Array:
        x = pt[:spatial_dim]
        hess = jax.jacfwd(jax.jacfwd(_spatial_fn(pt)))(x)
        return jnp.trace(hess, axis1=-2, axis2=-1)

    def _dn_lap_pt(pt: Array, n: Array) -> Array:
        x = pt[:spatial_dim]
        fn = _spatial_fn(pt)
        jac = jax.jacfwd(
            lambda y: jnp.trace(jax.jacfwd(jax.jacfwd(fn))(y), axis1=-2, axis2=-1)
        )(x)
        return phx.ein.contract("md,d->m", jac, n.astype(jac.dtype))

    out: dict[str, Array] = {}
    vals = jax.vmap(eval_fn)(flat_c)
    rank = vals.shape[-1]
    grad = jax.vmap(_grad_pt)(flat_c)
    for kind in trace_kinds:
        if kind in ("u", "d0_u"):
            out[kind] = vals.reshape(batch_shape + (rank,))
        elif kind == "grad_u":
            out[kind] = grad.reshape(batch_shape + (spatial_dim, rank))
        elif kind == "dn_u":
            dn = phx.ein.contract("qd,qdm->qm", flat_n.astype(grad.dtype), grad)
            out[kind] = dn.reshape(batch_shape + (rank,))
        elif kind == "lap_u":
            out[kind] = jax.vmap(_lap_pt)(flat_c).reshape(batch_shape + (rank,))
        elif kind == "dn_lap_u":
            out[kind] = jax.vmap(_dn_lap_pt)(flat_c, flat_n).reshape(
                batch_shape + (rank,)
            )
        elif kind == "dt_u":

            def _dt_pt(pt: Array) -> Array:
                x = pt[:spatial_dim]
                t = pt[spatial_dim]
                return jax.jacfwd(
                    lambda ts: eval_fn(jnp.concatenate((x, ts[None]), axis=0))
                )(t)

            out[kind] = jax.vmap(_dt_pt)(flat_c).reshape(batch_shape + (rank,))
        elif kind.startswith("d") and kind.endswith("_u"):
            order = int(kind[1:-2])

            def _dk_pt(pt: Array, _order: int = order) -> Array:
                fn = _spatial_fn(pt)
                curr = fn
                for _ in range(_order):
                    prev = curr

                    def _next(y: Array, _prev: Callable[[Array], Array] = prev) -> Array:
                        return jax.jacfwd(_prev)(y)[..., 0]

                    curr = _next
                return curr(pt[:1])

            out[kind] = jax.vmap(_dk_pt)(flat_c).reshape(batch_shape + (rank,))
        else:
            raise AssertionError(f"Unexpected test trace kind {kind!r}")
    return out


# ---------------------------------------------------------------------------
# 1. Green identity exactness tests
# ---------------------------------------------------------------------------


def test_elliptic_green_identity_isotropic_and_anisotropic_exactness() -> None:
    v_coords, v_weights, b_coords, b_normals, b_weights = _box_2d_quadrature(
        (-0.3, 1.1), (-0.5, 0.8), n_1d=16
    )

    def u_fn(x: Array) -> Array:
        return jnp.sin(1.4 * x[0] + 0.3 * x[1]) * jnp.exp(0.4 * x[1]) + 0.2 * x[0] ** 2

    def phi_fn(x: Array) -> Array:
        return jnp.cos(0.9 * x[0] - 0.7 * x[1]) * jnp.exp(-0.25 * x[0])

    # Isotropic Poisson (shift = 0)
    poisson = EllipticGreenIdentity(2)
    cert_poisson = audit_green_identity(
        poisson,
        u_fn,
        phi_fn,
        volume_coords=v_coords,
        volume_weights=v_weights,
        boundary_coords=b_coords,
        boundary_normals=b_normals,
        boundary_weights=b_weights,
    )
    assert bool(cert_poisson.certified)
    assert float(cert_poisson.defect) < 1e-11
    assert float(cert_poisson.relative_defect) < 1e-11
    assert float(cert_poisson.adjoint_residual_norm) > 1e-1

    # Anisotropic constant SPD diffusion + modified Helmholtz shift
    diff_tensor = np.asarray([[2.3, 0.55], [0.55, 1.4]], dtype=np.float64)
    aniso = EllipticGreenIdentity(2, diffusion=diff_tensor, shift=3.2)
    cert_aniso = audit_green_identity(
        aniso,
        u_fn,
        phi_fn,
        volume_coords=v_coords,
        volume_weights=v_weights,
        boundary_coords=b_coords,
        boundary_normals=b_normals,
        boundary_weights=b_weights,
    )
    assert bool(cert_aniso.certified)
    assert float(cert_aniso.defect) < 1e-11

    # Complex shift (implicit / damped Helmholtz)
    complex_id = EllipticGreenIdentity(2, shift=1.25 - 2.1j)

    def phi_complex(x: Array) -> Array:
        return jnp.exp((0.4 + 0.6j) * x[0] - (0.3 - 0.5j) * x[1])

    cert_complex = audit_green_identity(
        complex_id,
        u_fn,
        phi_complex,
        volume_coords=v_coords,
        volume_weights=v_weights,
        boundary_coords=b_coords,
        boundary_normals=b_normals,
        boundary_weights=b_weights,
    )
    assert bool(cert_complex.certified)
    assert float(cert_complex.defect) < 1e-11

    # Reject non-SPD and asymmetric diffusion tensors
    with pytest.raises(ValueError, match="symmetric positive definite"):
        EllipticGreenIdentity(2, diffusion=np.asarray([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="symmetric positive definite"):
        EllipticGreenIdentity(2, diffusion=np.asarray([[2.0, 0.5], [0.1, 2.0]]))


@pytest.mark.parametrize(
    "case",
    [
        "helmholtz-2d-box",
        "modified-helmholtz-2d-disk",
        "modified-helmholtz-3d-ball",
        "polygon-exponential-2d-triangle",
    ],
)
def test_helmholtz_and_modified_helmholtz_green_identities_with_adjoint_bases(
    case: str,
) -> None:
    def u_2d(x: Array) -> Array:
        return jnp.exp(0.3 * x[0] - 0.2 * x[1]) * jnp.cos(1.1 * x[0] + 0.8 * x[1])

    def u_3d(x: Array) -> Array:
        return jnp.sin(0.8 * x[0] + 0.5 * x[1] - 0.6 * x[2]) + 0.3 * x[0] * x[2]

    if case == "helmholtz-2d-box":
        v_c, v_w, b_c, b_n, b_w = _box_2d_quadrature((-0.4, 0.9), (-0.2, 0.7), n_1d=18)
        wavenumber = 2.7
        identity = EllipticGreenIdentity(2, shift=-(wavenumber**2))
        angles = np.linspace(0.0, math.pi, 5, endpoint=False)
        dirs = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        phi_fn = HelmholtzPlaneWaveBasis(2, wavenumber, dirs).evaluate
        u_fn = u_2d
    elif case == "modified-helmholtz-2d-disk":
        center_2d = (0.2, -0.1)
        radius_2d = 0.85
        kappa = 3.4
        v_c, v_w, b_c, b_n, b_w = _disk_2d_quadrature(
            center_2d, radius_2d, n_r=16, n_theta=40
        )
        identity = EllipticGreenIdentity(2, shift=kappa**2)
        phi_fn = ModifiedHelmholtzRadialBasis(center_2d, radius_2d, kappa, 4).evaluate
        u_fn = u_2d
    elif case == "modified-helmholtz-3d-ball":
        center_3d = (0.1, -0.2, 0.15)
        radius_3d = 0.75
        v_c, v_w, b_c, b_n, b_w = _ball_3d_quadrature(
            center_3d, radius_3d, n_r=12, n_mu=12, n_phi=20
        )
        identity = EllipticGreenIdentity(3, shift=2.2**2)
        phi_fn = ModifiedHelmholtzRadialBasis(center_3d, radius_3d, 2.2, 3).evaluate
        u_fn = u_3d
    else:
        tri = np.asarray([[0.0, 0.0], [1.1, 0.2], [0.3, 0.9]], dtype=np.float64)
        v_c, v_w, b_c, b_n, b_w = _triangle_2d_quadrature(tri, n_1d=16)
        identity = EllipticGreenIdentity(2, shift=2.5)
        phi_fn = PolygonExponentialTestBasis.from_polygon(
            tri, shift=2.5, num_frequencies=3
        ).evaluate
        u_fn = u_2d

    cert = audit_green_identity(
        identity,
        u_fn,
        phi_fn,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
    )
    assert bool(cert.certified)
    assert float(cert.defect) < 1e-11
    assert float(cert.adjoint_residual_norm) < 1e-11


def test_biharmonic_green_identity_exactness() -> None:
    v_coords, v_weights, b_coords, b_normals, b_weights = _box_2d_quadrature(
        (-0.4, 0.8), (-0.3, 0.9), n_1d=16
    )
    biharmonic = BiharmonicGreenIdentity(2)
    almansi = PolyharmonicAlmansiBasis(2, 2, 3)

    def u_fn(x: Array) -> Array:
        return (
            0.15 * x[0] ** 4
            - 0.25 * x[0] ** 2 * x[1] ** 2
            + 0.1 * x[1] ** 4
            + jnp.sin(1.2 * x[0] - 0.7 * x[1])
        )

    cert_almansi = audit_green_identity(
        biharmonic,
        u_fn,
        almansi.evaluate,
        volume_coords=v_coords,
        volume_weights=v_weights,
        boundary_coords=b_coords,
        boundary_normals=b_normals,
        boundary_weights=b_weights,
    )
    assert bool(cert_almansi.certified)
    assert float(cert_almansi.defect) < 1e-11
    assert float(cert_almansi.adjoint_residual_norm) < 1e-11

    # Also verify non-biharmonic test function so both volume terms phi Delta^2 u and u Delta^2 phi are active
    def phi_non_biharmonic(x: Array) -> Array:
        return jnp.exp(0.6 * x[0] + 0.5 * x[1]) * jnp.cos(0.9 * x[0] - 0.4 * x[1])

    cert_general = audit_green_identity(
        biharmonic,
        u_fn,
        phi_non_biharmonic,
        volume_coords=v_coords,
        volume_weights=v_weights,
        boundary_coords=b_coords,
        boundary_normals=b_normals,
        boundary_weights=b_weights,
    )
    assert bool(cert_general.certified)
    assert float(cert_general.defect) < 1e-11
    assert float(cert_general.adjoint_residual_norm) > 1e-1


@pytest.mark.parametrize(
    ("coeffs", "shift"),
    [
        ((0.4, -0.8, 1.3), 2.1),
        ((0.1, -0.5, 0.3, 1.0), 1.7),
        ((0.2, 0.4, -0.6, 0.25, 1.0), 3.0),
        ((0.0, 0.0, -1.0), 0.0),
        ((0.0, 0.0, 0.0, 1.0), 0.0),
    ],
    ids=[
        "order2-shifted",
        "order3-shifted",
        "order4-shifted",
        "order2-repeated",
        "order3-repeated",
    ],
)
def test_order_r_1d_green_identity_and_dispersion_basis(
    coeffs: tuple[float, ...],
    shift: float,
) -> None:
    bounds = (-0.6, 1.1)
    v_c, v_w, b_c, b_n, b_w = _interval_quadrature(bounds[0], bounds[1], n_vol=28)
    identity = OrderR1DGreenIdentity(coeffs, shift=shift)
    basis = DispersionExponentialTestBasis(bounds, coeffs, shift=shift)
    assert basis.rank == len(coeffs) - 1

    def u_fn(x: Array) -> Array:
        return jnp.sin(1.9 * x[0]) * jnp.exp(0.35 * x[0]) + 0.2 * x[0] ** 3

    cert = audit_green_identity(
        identity,
        u_fn,
        basis.evaluate,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
    )
    assert bool(cert.certified)
    assert float(cert.defect) < 1e-11
    assert float(cert.adjoint_residual_norm) < 1e-11


def test_kdv_conservative_flux_ibp_exactness() -> None:
    bounds = (-0.5, 1.2)
    v_c, v_w, b_c, b_n, b_w = _interval_quadrature(bounds[0], bounds[1], n_vol=32)

    def kdv_flux(u: Array) -> Array:
        return 0.5 * u * u

    kdv_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        conservative_flux=kdv_flux,
        flux_id="kdv-half-u-squared",
    )

    def u_fn(x: Array) -> Array:
        return jnp.sin(2.1 * x[0] + 0.4) + 0.3 * jnp.exp(0.5 * x[0])

    def phi_fn(x: Array) -> Array:
        return jnp.cos(1.3 * x[0] - 0.2) * jnp.exp(-0.4 * x[0])

    cert = audit_green_identity(
        kdv_id,
        u_fn,
        phi_fn,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
    )
    assert bool(cert.certified)
    assert float(cert.defect) < 1e-11


# ---------------------------------------------------------------------------
# 2. Evolution Green identity exactness tests (heat & KdV)
# ---------------------------------------------------------------------------


def test_evolution_green_identity_2d_disk_and_3d_ball_heat() -> None:
    # 2D disk heat over nested horizons
    center = (0.15, -0.2)
    radius = 0.8
    t_start = 0.1
    window_ends = (0.45, 0.9)
    spatial_id = EllipticGreenIdentity(2, shift=0.0)
    evo = EvolutionGreenIdentity(spatial_id, window_ends, t_start=t_start)
    heat_basis = SpaceTimeHeatRadialBasis(
        center,
        radius,
        kappas=(0.0, 1.3, 2.8),
        max_order=3,
        t_start=t_start,
        t_end=window_ends[-1],
    )

    v_c, v_w, b_c, b_n, b_w = _disk_2d_quadrature(center, radius, n_r=14, n_theta=32)

    def u_heat(xt: Array) -> Array:
        x, y, t = xt[0], xt[1], xt[2]
        return jnp.exp(-0.5 * t) * jnp.sin(1.2 * x + 0.7 * y) + 0.25 * (x * x + y * y) * t

    for win_idx, tau in enumerate(window_ends):
        t_nodes, t_weights = _gauss_legendre_1d(t_start, tau, 14)
        cert = audit_evolution_green_identity(
            evo,
            u_heat,
            heat_basis.evaluate,
            volume_coords=v_c,
            volume_weights=v_w,
            boundary_coords=b_c,
            boundary_normals=b_n,
            boundary_weights=b_w,
            time_nodes=t_nodes,
            time_weights=t_weights,
            window_index=win_idx,
        )
        assert bool(cert.certified)
        assert float(cert.defect) < 1e-11
        assert float(cert.adjoint_residual_norm) < 1e-11

    # 3D ball heat
    center_3d = (0.0, 0.0, 0.0)
    radius_3d = 0.7
    evo_3d = EvolutionGreenIdentity(EllipticGreenIdentity(3), (0.5,), t_start=0.0)
    heat_basis_3d = SpaceTimeHeatRadialBasis(
        center_3d,
        radius_3d,
        kappas=(1.5, 2.4),
        max_order=2,
        t_start=0.0,
        t_end=0.5,
    )
    bv_c, bv_w, bb_c, bb_n, bb_w = _ball_3d_quadrature(
        center_3d, radius_3d, n_r=10, n_mu=10, n_phi=16
    )
    t_nodes_3d, t_weights_3d = _gauss_legendre_1d(0.0, 0.5, 12)

    def u_3d(xt: Array) -> Array:
        return jnp.exp(-0.4 * xt[3]) * jnp.cos(0.9 * xt[0] - 0.6 * xt[1] + 0.5 * xt[2])

    cert_3d = audit_evolution_green_identity(
        evo_3d,
        u_3d,
        heat_basis_3d.evaluate,
        volume_coords=bv_c,
        volume_weights=bv_w,
        boundary_coords=bb_c,
        boundary_normals=bb_n,
        boundary_weights=bb_w,
        time_nodes=t_nodes_3d,
        time_weights=t_weights_3d,
    )
    assert bool(cert_3d.certified)
    assert float(cert_3d.defect) < 1e-11
    assert float(cert_3d.adjoint_residual_norm) < 1e-11


def test_evolution_green_identity_1d_kdv_with_dispersion_basis() -> None:
    bounds = (-0.6, 0.9)
    t_start = 0.0
    t_end = 0.4

    def kdv_flux(u: Array) -> Array:
        return 0.5 * u * u

    kdv_spatial = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        conservative_flux=kdv_flux,
        flux_id="kdv-flux",
    )
    evo_kdv = EvolutionGreenIdentity(kdv_spatial, (0.2, t_end), t_start=t_start)
    disp_basis = SpaceTimeDispersionBasis(
        bounds,
        (0.0, 0.0, 0.0, 1.0),
        wavenumbers=(0.0, 1.1, 2.3),
        t_start=t_start,
        t_end=t_end,
    )

    v_c, v_w, b_c, b_n, b_w = _interval_quadrature(bounds[0], bounds[1], n_vol=24)
    t_nodes, t_weights = _gauss_legendre_1d(t_start, t_end, 16)

    def u_kdv(xt: Array) -> Array:
        x, t = xt[0], xt[1]
        return jnp.sin(1.7 * x - 0.9 * t) + 0.4 * jnp.exp(-0.3 * t) * jnp.cos(0.8 * x)

    cert = audit_evolution_green_identity(
        evo_kdv,
        u_kdv,
        disp_basis.evaluate,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
        time_nodes=t_nodes,
        time_weights=t_weights,
    )
    assert bool(cert.certified)
    assert float(cert.defect) < 1e-11
    assert float(cert.adjoint_residual_norm) < 1e-11


# ---------------------------------------------------------------------------
# 3. Overflow safety & boundedness tests
# ---------------------------------------------------------------------------


def test_overflow_safety_large_frequency_and_large_kappa() -> None:
    # SeparatedHarmonicTestBasis at nu = 64 and 128
    for nu in (64, 128):
        basis = SeparatedHarmonicTestBasis((-1.0, 2.0), (0.0, 1.5), nu)
        xs = np.linspace(-1.0, 2.0, 25)
        ys = np.linspace(0.0, 1.5, 25)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        pts = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1), dtype=jnp.float64)
        vals = basis.evaluate(pts)
        assert bool(jnp.all(jnp.isfinite(vals)))
        assert float(jnp.max(jnp.abs(vals))) <= 1.001

    # Verify separable_factors() exact agreement with evaluate()
    sep_basis = SeparatedHarmonicTestBasis((-0.5, 1.2), (0.1, 0.9), 6, max_frequency_y=4)
    factors = sep_basis.separable_factors()
    assert len(factors) == sep_basis.rank
    probe_x = jnp.asarray([-0.3, 0.2, 0.95], dtype=jnp.float64)
    probe_y = jnp.asarray([0.15, 0.55, 0.85], dtype=jnp.float64)
    probe_pts = jnp.stack((probe_x, probe_y), axis=-1)
    direct = sep_basis.evaluate(probe_pts)
    factored = jnp.stack([fx(probe_x) * fy(probe_y) for fx, fy in factors], axis=-1)
    assert float(jnp.max(jnp.abs(direct - factored))) < 1e-13

    # ModifiedHelmholtzRadialBasis at kappa = 50 in 2D and 3D (including origin & boundary)
    radial_2d = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 50.0, 12)
    radii = np.asarray([0.0, 1e-6, 0.25, 0.75, 1.0], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * math.pi, 17)
    rr, aa = np.meshgrid(radii, angles, indexing="ij")
    pts_2d = jnp.asarray(
        np.stack((rr * np.cos(aa), rr * np.sin(aa)), axis=-1).reshape(-1, 2),
        dtype=jnp.float64,
    )
    vals_2d = radial_2d.evaluate(pts_2d)
    assert bool(jnp.all(jnp.isfinite(vals_2d)))
    assert float(jnp.max(jnp.abs(vals_2d))) <= 1.001
    # Origin Hessian (second derivative) must stay completely finite and satisfy (-Delta + kappa^2) phi = 0
    origin_2d = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    hess_origin = jax.jacfwd(jax.jacfwd(radial_2d.evaluate))(origin_2d)
    assert bool(jnp.all(jnp.isfinite(hess_origin)))
    lap_origin = jnp.trace(hess_origin, axis1=-2, axis2=-1)
    pde_res_origin = jnp.max(
        jnp.abs(-lap_origin + (50.0**2) * radial_2d.evaluate(origin_2d))
    )
    assert float(pde_res_origin) < 1e-11

    radial_3d = ModifiedHelmholtzRadialBasis((0.0, 0.0, 0.0), 1.0, 50.0, 6)
    pts_3d = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.3, -0.4, 0.2],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 / math.sqrt(3.0), -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
        ],
        dtype=jnp.float64,
    )
    vals_3d = radial_3d.evaluate(pts_3d)
    assert bool(jnp.all(jnp.isfinite(vals_3d)))
    assert float(jnp.max(jnp.abs(vals_3d))) <= 1.001

    # PolygonExponentialTestBasis with large wavevectors on convex pentagon
    pent_angles = np.linspace(0.0, 2.0 * math.pi, 5, endpoint=False)
    pent_verts = np.stack((np.cos(pent_angles), np.sin(pent_angles)), axis=-1)
    poly_large = PolygonExponentialTestBasis.from_polygon(
        pent_verts, shift=0.0, frequencies=(50.0, 100.0)
    )
    poly_vals = poly_large.evaluate(jnp.asarray(pent_verts, dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(poly_vals)))
    assert float(jnp.max(jnp.abs(poly_vals))) <= 1.001

    # SpaceTimeHeatRadialBasis at kappa = 50
    st_heat = SpaceTimeHeatRadialBasis(
        (0.0, 0.0), 1.0, (50.0,), 8, t_start=0.0, t_end=1.0
    )
    st_pts = jnp.concatenate(
        (pts_2d, jnp.full((pts_2d.shape[0], 1), 0.1, dtype=jnp.float64)),
        axis=-1,
    )
    st_vals = st_heat.evaluate(st_pts)
    assert bool(jnp.all(jnp.isfinite(st_vals)))
    assert float(jnp.max(jnp.abs(st_vals))) <= 1.001


# ---------------------------------------------------------------------------
# 4. Closed-form evaluate_traces vs jax.jacfwd agreement tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "family",
    [
        "separated-harmonic",
        "modified-helmholtz-2d",
        "modified-helmholtz-3d",
        "polygon-exponential",
        "dispersion-1d",
        "spacetime-heat-2d",
        "spacetime-dispersion-1d",
        "generic-ad-fallback",
    ],
)
def test_closed_form_traces_match_jax_jacfwd_for_all_bases(family: str) -> None:
    pts_2d = jnp.asarray([[-0.1, 0.1], [0.5, 0.7], [1.1, 0.3]], dtype=jnp.float64)
    nrm_2d = jnp.asarray([[0.6, 0.8], [-1.0, 0.0], [0.0, -1.0]], dtype=jnp.float64)
    kinds_2d = ("u", "grad_u", "dn_u", "lap_u", "dn_lap_u")

    if family == "separated-harmonic":
        sep = SeparatedHarmonicTestBasis((-0.4, 1.3), (-0.2, 0.8), 4, max_frequency_y=3)
        got = evaluate_trefftz_traces(sep, pts_2d, nrm_2d, kinds_2d)
        ref = _ad_reference_traces(sep.evaluate, pts_2d, nrm_2d, kinds_2d, spatial_dim=2)
        for k in kinds_2d:
            assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    elif family == "modified-helmholtz-2d":
        pts = jnp.asarray([[0.1, -0.2], [0.5, 0.3], [-0.4, 0.4]], dtype=jnp.float64)
        for kappa in (0.0, 2.5, 12.0):
            rad2 = ModifiedHelmholtzRadialBasis((0.1, -0.2), 1.2, kappa, 4)
            got = evaluate_trefftz_traces(rad2, pts, nrm_2d, kinds_2d)
            ref = _ad_reference_traces(
                rad2.evaluate, pts, nrm_2d, kinds_2d, spatial_dim=2
            )
            for k in kinds_2d:
                assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    elif family == "modified-helmholtz-3d":
        pts_3d = jnp.asarray(
            [[0.0, 0.0, 0.0], [0.25, -0.35, 0.4], [-0.2, 0.5, -0.3]], dtype=jnp.float64
        )
        nrm_3d = jnp.asarray(
            [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [-0.6, 0.0, 0.8]], dtype=jnp.float64
        )
        for kappa in (0.0, 3.1):
            rad3 = ModifiedHelmholtzRadialBasis((0.0, 0.0, 0.0), 1.0, kappa, 3)
            got = evaluate_trefftz_traces(rad3, pts_3d, nrm_3d, kinds_2d)
            ref = _ad_reference_traces(
                rad3.evaluate, pts_3d, nrm_3d, kinds_2d, spatial_dim=3
            )
            for k in kinds_2d:
                assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    elif family == "polygon-exponential":
        verts = np.asarray(
            [[-1.0, -1.0], [1.5, -0.5], [1.2, 1.3], [-0.8, 1.0]], dtype=np.float64
        )
        for shift in (0.0, 2.2, -3.5, 1.0 + 1.5j):
            poly = PolygonExponentialTestBasis.from_polygon(
                verts, shift=shift, num_frequencies=2
            )
            got = evaluate_trefftz_traces(poly, pts_2d, nrm_2d, kinds_2d)
            ref = _ad_reference_traces(
                poly.evaluate, pts_2d, nrm_2d, kinds_2d, spatial_dim=2
            )
            for k in kinds_2d:
                assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    elif family == "dispersion-1d":
        pts_1d = jnp.asarray([[-0.3], [0.25], [0.8]], dtype=jnp.float64)
        nrm_1d = jnp.asarray([[-1.0], [1.0], [1.0]], dtype=jnp.float64)
        kinds_1d = (
            "u",
            "d0_u",
            "d1_u",
            "d2_u",
            "d3_u",
            "dn_u",
            "grad_u",
            "lap_u",
            "dn_lap_u",
        )
        for coeffs, shift in (((0.2, -0.5, 0.3, 1.0), 2.0), ((0.0, 0.0, 0.0, 1.0), 0.0)):
            disp = DispersionExponentialTestBasis((-0.5, 1.0), coeffs, shift=shift)
            got = evaluate_trefftz_traces(disp, pts_1d, nrm_1d, kinds_1d)
            ref = _ad_reference_traces(
                disp.evaluate, pts_1d, nrm_1d, kinds_1d, spatial_dim=1
            )
            for k in kinds_1d:
                assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    elif family == "spacetime-heat-2d":
        st_heat = SpaceTimeHeatRadialBasis(
            (0.1, -0.2), 1.2, (0.0, 2.2), 3, t_start=0.0, t_end=1.0
        )
        st_pts_2d = jnp.concatenate(
            (pts_2d, jnp.asarray([[0.1], [0.4], [0.85]], dtype=jnp.float64)), axis=-1
        )
        kinds_st_2d = ("u", "grad_u", "dn_u", "lap_u", "dn_lap_u", "dt_u")
        got = evaluate_trefftz_traces(st_heat, st_pts_2d, nrm_2d, kinds_st_2d)
        ref = _ad_reference_traces(
            st_heat.evaluate, st_pts_2d, nrm_2d, kinds_st_2d, spatial_dim=2
        )
        for k in kinds_st_2d:
            assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    elif family == "spacetime-dispersion-1d":
        pts_1d = jnp.asarray([[-0.3], [0.25], [0.8]], dtype=jnp.float64)
        nrm_1d = jnp.asarray([[-1.0], [1.0], [1.0]], dtype=jnp.float64)
        st_disp = SpaceTimeDispersionBasis(
            (-0.5, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 1.2, 2.4), t_start=0.0, t_end=0.8
        )
        st_pts_1d = jnp.concatenate(
            (pts_1d, jnp.asarray([[0.1], [0.4], [0.7]], dtype=jnp.float64)), axis=-1
        )
        kinds_st_1d = ("u", "d1_u", "d2_u", "d3_u", "dn_u", "grad_u", "dt_u")
        got = evaluate_trefftz_traces(st_disp, st_pts_1d, nrm_1d, kinds_st_1d)
        ref = _ad_reference_traces(
            st_disp.evaluate, st_pts_1d, nrm_1d, kinds_st_1d, spatial_dim=1
        )
        for k in kinds_st_1d:
            assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
    else:
        harmonic = HarmonicPolynomialBasis(2, 3)
        almansi = PolyharmonicAlmansiBasis(2, 2, 2)
        helmholtz = HelmholtzPlaneWaveBasis(
            2, 1.9, np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float64)
        )
        for existing in (harmonic, almansi, helmholtz):
            got = evaluate_trefftz_traces(existing, pts_2d, nrm_2d, kinds_2d)
            ref = _ad_reference_traces(
                existing.evaluate, pts_2d, nrm_2d, kinds_2d, spatial_dim=2
            )
            for k in kinds_2d:
                assert float(jnp.max(jnp.abs(got[k] - ref[k]))) < 1e-11
            # Also verify directional dn_u path when grad_u is NOT requested.
            dn_only = evaluate_trefftz_traces(existing, pts_2d, nrm_2d, ("dn_u",))
            assert float(jnp.max(jnp.abs(dn_only["dn_u"] - ref["dn_u"]))) < 1e-11


# ---------------------------------------------------------------------------
# 5. Fault-adequacy and audit_trial_space integration tests
# ---------------------------------------------------------------------------


@final
class _SignFlippedEllipticIdentity(AbstractGreenIdentity):
    """Deliberately faulty Green identity with flipped Neumann concomitant sign."""

    base: EllipticGreenIdentity
    identity_id: str = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    cauchy_traces: tuple[TraceComponent, ...] = eqx.field(static=True)
    required_test_traces: tuple[str, ...] = eqx.field(static=True)

    def __init__(self, base: EllipticGreenIdentity) -> None:
        self.base = base
        self.identity_id = f"faulty-{base.identity_id}"
        self.spatial_dim = base.spatial_dim
        self.order = base.order
        self.cauchy_traces = base.cauchy_traces
        self.required_test_traces = base.required_test_traces

    def concomitant_weights(
        self,
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> frozendict[str, Array]:
        true_weights = self.base.concomitant_weights(phi_traces, normals, coords)
        return frozendict({"u": true_weights["u"], "dn_u": -true_weights["dn_u"]})

    def apply_linear_operator(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self.base.apply_linear_operator(u_fn, coords)

    def apply_adjoint_operator(
        self,
        phi_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self.base.apply_adjoint_operator(phi_fn, coords)


def test_fault_adequacy_and_trial_space_audit_integration() -> None:
    v_c, v_w, b_c, b_n, b_w = _box_2d_quadrature((0.0, 1.0), (0.0, 1.0), n_1d=12)

    def u_fn(x: Array) -> Array:
        return jnp.sin(1.3 * x[0]) * jnp.exp(0.6 * x[1])

    def phi_fn(x: Array) -> Array:
        return jnp.cos(0.8 * x[0] + 0.5 * x[1])

    # Sign-flipped concomitant MUST fail audit_green_identity
    faulty = _SignFlippedEllipticIdentity(EllipticGreenIdentity(2))
    cert_faulty = audit_green_identity(
        faulty,
        u_fn,
        phi_fn,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
    )
    assert not bool(cert_faulty.certified)
    assert float(cert_faulty.defect) > 1e-2

    # Sign-flipped spatial identity inside EvolutionGreenIdentity MUST fail audit_evolution_green_identity
    faulty_evo = EvolutionGreenIdentity(faulty, (0.5,), t_start=0.0)
    t_nodes, t_weights = _gauss_legendre_1d(0.0, 0.5, 10)

    def u_st(xt: Array) -> Array:
        return jnp.exp(-0.4 * xt[2]) * jnp.sin(1.3 * xt[0]) * jnp.exp(0.6 * xt[1])

    def phi_st(xt: Array) -> Array:
        return jnp.exp(0.2 * xt[2]) * jnp.cos(0.8 * xt[0] + 0.5 * xt[1])

    cert_faulty_evo = audit_evolution_green_identity(
        faulty_evo,
        u_st,
        phi_st,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
        time_nodes=t_nodes,
        time_weights=t_weights,
    )
    assert not bool(cert_faulty_evo.certified)
    assert float(cert_faulty_evo.defect) > 1e-2

    # Non-adjoint KdV test function (wrong dispersion sign) MUST have large adjoint residual
    kdv_evo = EvolutionGreenIdentity(
        OrderR1DGreenIdentity((0.0, 0.0, 0.0, 1.0)),
        (0.4,),
        t_start=0.0,
    )
    iv_c, iv_w, ib_c, ib_n, ib_w = _interval_quadrature(-0.5, 0.5, n_vol=16)
    kt_nodes, kt_weights = _gauss_legendre_1d(0.0, 0.4, 12)

    def wrong_sign_kdv_phi(xt: Array) -> Array:
        k = 2.0
        # Wrong sign in dispersion exponent (-i k^3 instead of +i k^3)
        return jnp.cos(-k * xt[0] - (k**3) * (0.4 - xt[1]))

    cert_wrong_adjoint = audit_evolution_green_identity(
        kdv_evo,
        lambda xt: jnp.sin(xt[0] - xt[1]),
        wrong_sign_kdv_phi,
        volume_coords=iv_c,
        volume_weights=iv_w,
        boundary_coords=ib_c,
        boundary_normals=ib_n,
        boundary_weights=ib_w,
        time_nodes=kt_nodes,
        time_weights=kt_weights,
    )
    # Green identity itself still holds for any smooth phi, but adjoint residual is huge!
    assert bool(cert_wrong_adjoint.certified)
    assert float(cert_wrong_adjoint.adjoint_residual_norm) > 1.0

    # Integration with LinearTrefftzField and audit_trial_space
    domain = phx.domain.HyperRectangle(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
    )
    batch = domain.component().sample(phx.domain.PointSampling(16), key=jr.key(11))
    assert isinstance(batch, phx.domain.PointBatch)

    sep_basis = SeparatedHarmonicTestBasis((0.0, 1.0), (0.0, 1.0), 4)
    sep_field = domain.Model("x")(
        LinearTrefftzField(sep_basis, initial_scale=0.3, key=jr.key(12))
    )
    report_sep = audit_trial_space(sep_field, batch)
    assert bool(report_sep.valid)
    assert float(report_sep.maximum_residual) < 1e-11

    square = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
    )
    helm_poly = PolygonExponentialTestBasis.from_polygon(
        square, shift=-(2.3**2), num_frequencies=2
    )
    helm_field = domain.Model("x")(
        LinearTrefftzField(helm_poly, initial_scale=0.2, key=jr.key(13))
    )
    report_helm = audit_trial_space(helm_field, batch)
    assert bool(report_helm.valid)
    assert float(report_helm.maximum_residual) < 1e-11


# ---------------------------------------------------------------------------
# 6. BoundaryPartition and TraceComponent validation tests
# ---------------------------------------------------------------------------


def test_trace_component_and_boundary_partition_validation() -> None:
    u_trace = TraceComponent("dirichlet")
    dn_trace = TraceComponent("neumann")
    lap_trace = TraceComponent("laplacian")
    dn_lap_trace = TraceComponent("normal_laplacian")
    d2_trace = TraceComponent("derivative", 2)

    assert u_trace.label == "u" and u_trace.order == 0
    assert dn_trace.label == "dn_u" and dn_trace.order == 1
    assert lap_trace.label == "lap_u" and lap_trace.order == 2
    assert dn_lap_trace.label == "dn_lap_u" and dn_lap_trace.order == 3
    assert d2_trace.label == "d2_u" and d2_trace.order == 2
    assert u_trace.component_id == TraceComponent("dirichlet", 0, "u").component_id

    with pytest.raises(ValueError):
        TraceComponent("invalid_kind")  # ty: ignore[invalid-argument-type]

    # Valid mixed elliptic partition
    partition = BoundaryPartition(
        prescribed={"left": (u_trace,), "right": (dn_trace,)},
        unknown_encoded={"left": (dn_trace,), "right": (u_trace,)},
        patch_order=("left", "right"),
    )
    partition.validate_against_identity(EllipticGreenIdentity(2))

    # Missing biharmonic traces MUST raise ValueError
    with pytest.raises(ValueError, match="missing required Cauchy trace labels"):
        partition.validate_against_identity(BiharmonicGreenIdentity(2))

    # Overlapping traces across prescribed and unknown_encoded MUST raise ValueError
    with pytest.raises(ValueError, match="overlapping trace labels"):
        BoundaryPartition(
            prescribed={"edge": (u_trace,)},
            unknown_encoded={"edge": (u_trace, dn_trace)},
        )

    # Overlapping traces across unknown_encoded and unknown_auxiliary MUST raise ValueError
    with pytest.raises(ValueError, match="overlapping trace labels"):
        BoundaryPartition(
            prescribed={"edge": (u_trace,)},
            unknown_encoded={"edge": (dn_trace,)},
            unknown_auxiliary={"edge": (dn_trace,)},
        )

    # Patch absent from patch_order MUST raise ValueError
    with pytest.raises(ValueError, match="absent from patch_order"):
        BoundaryPartition(
            prescribed={"left": (u_trace,), "extra": (u_trace,)},
            unknown_encoded={"left": (dn_trace,)},
            patch_order=("left",),
        )


# ---------------------------------------------------------------------------
# 7. strict_jax compliance & facade export tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_strict_jax_green_identities_and_test_bases() -> None:
    v_c, v_w, b_c, b_n, b_w = _box_2d_quadrature((0.0, 1.0), (0.0, 1.0), n_1d=14)
    sep = SeparatedHarmonicTestBasis((0.0, 1.0), (0.0, 1.0), 3)
    poisson = EllipticGreenIdentity(2)
    cert = audit_green_identity(
        poisson,
        lambda x: jnp.sin(x[0]) * jnp.cos(x[1]),
        sep.evaluate,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
    )
    assert bool(cert.certified)
    assert float(cert.defect) < 1e-11
    assert float(cert.adjoint_residual_norm) < 1e-11

    b_c_jax = jnp.asarray(b_c, dtype=jnp.float64)
    b_n_jax = jnp.asarray(b_n, dtype=jnp.float64)
    traces = evaluate_trefftz_traces(
        sep, b_c_jax, b_n_jax, ("u", "dn_u", "grad_u", "lap_u")
    )
    weights = poisson.concomitant_weights(traces, b_n_jax, b_c_jax)
    assert weights["u"].shape == (b_c.shape[0], sep.rank)

    # Radial modified Helmholtz under strict_jax (2D and 3D)
    rad2 = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 5.0, 3)
    dv_c, dv_w, db_c, db_n, db_w = _disk_2d_quadrature(
        (0.0, 0.0), 1.0, n_r=10, n_theta=24
    )
    rad_traces = evaluate_trefftz_traces(
        rad2, db_c, db_n, ("u", "dn_u", "grad_u", "lap_u")
    )
    assert bool(jnp.all(jnp.isfinite(rad_traces["dn_u"])))

    # Evolution heat under strict_jax
    evo = EvolutionGreenIdentity(EllipticGreenIdentity(2), (0.3,), t_start=0.0)
    st_heat = SpaceTimeHeatRadialBasis((0.0, 0.0), 1.0, (1.5,), 2, t_start=0.0, t_end=0.3)
    t_nodes, t_weights = _gauss_legendre_1d(0.0, 0.3, 8)
    cert_evo = audit_evolution_green_identity(
        evo,
        lambda xt: jnp.exp(-0.2 * xt[2]) * jnp.sin(xt[0] + xt[1]),
        st_heat.evaluate,
        volume_coords=dv_c,
        volume_weights=dv_w,
        boundary_coords=db_c,
        boundary_normals=db_n,
        boundary_weights=db_w,
        time_nodes=t_nodes,
        time_weights=t_weights,
    )
    assert bool(cert_evo.certified)
    assert float(cert_evo.defect) < 1e-11

    # 1D KdV evolution under strict_jax
    def _kdv_flux_strict(u: Array) -> Array:
        return jnp.asarray(0.5, dtype=u.dtype) * u * u

    kdv_evo = EvolutionGreenIdentity(
        OrderR1DGreenIdentity(
            (0.0, 0.0, 0.0, 1.0),
            conservative_flux=_kdv_flux_strict,
            flux_id="kdv-strict-flux",
        ),
        (0.25,),
        t_start=0.0,
    )
    st_disp = SpaceTimeDispersionBasis(
        (-0.5, 0.5), (0.0, 0.0, 0.0, 1.0), (1.0, 2.0), t_start=0.0, t_end=0.25
    )
    iv_c, iv_w, ib_c, ib_n, ib_w = _interval_quadrature(-0.5, 0.5, n_vol=16)
    kt_nodes, kt_weights = _gauss_legendre_1d(0.0, 0.25, 10)
    cert_kdv = audit_evolution_green_identity(
        kdv_evo,
        lambda xt: jnp.sin(xt[0] - xt[1]),
        st_disp.evaluate,
        volume_coords=iv_c,
        volume_weights=iv_w,
        boundary_coords=ib_c,
        boundary_normals=ib_n,
        boundary_weights=ib_w,
        time_nodes=kt_nodes,
        time_weights=kt_weights,
    )
    assert bool(cert_kdv.certified)
    assert float(cert_kdv.defect) < 1e-11


def test_facade_exports_match_canonical_owners() -> None:
    assert SeparatedHarmonicTestBasis is TrefftzSeparatedBasis
    assert ModifiedHelmholtzRadialBasis is TrefftzModifiedHelmholtzBasis
    assert PolygonExponentialTestBasis is TrefftzPolygonBasis
    assert DispersionExponentialTestBasis is TrefftzDispersionBasis
    assert SpaceTimeHeatRadialBasis is TrefftzSpaceTimeHeatBasis
    assert SpaceTimeDispersionBasis is TrefftzSpaceTimeDispersionBasis
    assert evaluate_trefftz_traces is trefftz_evaluate_traces


# ---------------------------------------------------------------------------
# 8. Regression tests for C2, C3, H1, H3, H4, H6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("coeffs", "expected_rank", "expected_powers"),
    [
        ((-1.0, 3.0, -3.0, 1.0), 3, (0, 1, 2)),
        ((1.0, -4.0, 6.0, -4.0, 1.0), 4, (0, 1, 2, 3)),
        ((1.0, 0.0, 2.0, 0.0, 1.0), 4, (0, 1)),
    ],
    ids=["triple-real-root", "quadruple-real-root", "double-conjugate-pair"],
)
def test_c2_dispersion_high_multiplicity_roots_and_green_identity(
    coeffs: tuple[float, ...],
    expected_rank: int,
    expected_powers: tuple[int, ...],
) -> None:
    bounds = (-0.5, 0.8)
    basis = DispersionExponentialTestBasis(bounds, coeffs, shift=0.0)
    assert basis.rank == expected_rank
    assert basis.poly_powers == expected_powers

    v_c, v_w, b_c, b_n, b_w = _interval_quadrature(bounds[0], bounds[1], n_vol=28)
    identity = OrderR1DGreenIdentity(coeffs, shift=0.0)

    def u_fn(x: Array) -> Array:
        return jnp.sin(1.4 * x[0]) + 0.3 * x[0] ** 4

    cert = audit_green_identity(
        identity,
        u_fn,
        basis.evaluate,
        volume_coords=v_c,
        volume_weights=v_w,
        boundary_coords=b_c,
        boundary_normals=b_n,
        boundary_weights=b_w,
    )
    assert bool(cert.certified)
    assert float(cert.defect) < 1e-11
    assert float(cert.adjoint_residual_norm) < 1e-11


def test_c2_dispersion_user_roots_canonicalization_and_duplicate_refusal() -> None:
    # Single negative-imaginary root [-1j] for u_xx + u = 0 must canonicalize cleanly to +1j.
    basis = DispersionExponentialTestBasis((0.0, 1.0), (1.0, 0.0, 1.0), roots=(-1j,))
    assert basis.rank == 2
    assert basis.poly_powers == (0,)
    assert float(jnp.imag(basis.roots[0])) > 0.0

    # Invalid duplicate simple roots [1.0, 1.0] for -u_xx + u = 0 must raise ValueError!
    with pytest.raises(ValueError, match="violates"):
        DispersionExponentialTestBasis((0.0, 1.0), (1.0, 0.0, -1.0), roots=(1.0, 1.0))

    # Bool entries must be rejected with TypeError.
    with pytest.raises(TypeError, match="bool"):
        DispersionExponentialTestBasis((0.0, 1.0), (1.0, 0.0, -1.0), roots=(True,))
    with pytest.raises(TypeError, match="bool"):
        SpaceTimeDispersionBasis((0.0, 1.0), (0.0, 0.0, 0.0, 1.0), wavenumbers=(True,))


@pytest.mark.parametrize(
    "case",
    [
        "modified-helmholtz-2d",
        "polygon-modified-helmholtz",
        "polygon-shifted-complex",
        "dispersion-ode-1d",
        "spacetime-adjoint-heat-2d",
        "spacetime-adjoint-dispersion-1d",
    ],
)
def test_c3_truthful_trial_space_certificates_pass_audit_trial_space(case: str) -> None:
    square = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
    )
    if case == "modified-helmholtz-2d":
        basis = ModifiedHelmholtzRadialBasis((0.5, 0.5), 1.0, 3.2, 4)
        assert basis.certificate.equation_family == "modified-helmholtz"
        domain = phx.domain.HyperRectangle(
            jnp.asarray([0.1, 0.1], dtype=jnp.float64),
            jnp.asarray([0.9, 0.9], dtype=jnp.float64),
        )
    elif case == "polygon-modified-helmholtz":
        basis = PolygonExponentialTestBasis.from_polygon(
            square, shift=4.5, num_frequencies=2
        )
        assert basis.certificate.equation_family == "modified-helmholtz"
        domain = phx.domain.HyperRectangle(
            jnp.asarray([0.0, 0.0], dtype=jnp.float64),
            jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        )
    elif case == "polygon-shifted-complex":
        basis = PolygonExponentialTestBasis.from_polygon(
            square, shift=1.5 + 2.0j, num_frequencies=2
        )
        assert basis.certificate.equation_family == "shifted-laplace"
        domain = phx.domain.HyperRectangle(
            jnp.asarray([0.0, 0.0], dtype=jnp.float64),
            jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        )
    elif case == "dispersion-ode-1d":
        basis = DispersionExponentialTestBasis(
            (-0.5, 1.0), (0.2, -0.4, 0.3, 1.0), shift=1.5
        )
        assert basis.certificate.equation_family == "constant-coefficient-ode-1d"
        assert basis.certificate.ambient_dimension == 1
        domain = phx.domain.HyperRectangle(
            jnp.asarray([-0.5], dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
        )
    elif case == "spacetime-adjoint-heat-2d":
        basis = SpaceTimeHeatRadialBasis(
            (0.5, 0.5), 1.0, (0.0, 1.8, 2.5), 3, t_start=0.0, t_end=0.6, diffusivity=0.4
        )
        assert basis.certificate.equation_family == "adjoint-heat"
        assert basis.certificate.ambient_dimension == 3
        domain = phx.domain.HyperRectangle(
            jnp.asarray([0.1, 0.1, 0.0], dtype=jnp.float64),
            jnp.asarray([0.9, 0.9, 0.6], dtype=jnp.float64),
        )
    else:
        basis = SpaceTimeDispersionBasis(
            (-0.5, 1.0), (0.1, -0.3, 0.0, 1.0), (0.0, 1.1, 2.2), t_start=0.0, t_end=0.5
        )
        assert basis.certificate.equation_family == "adjoint-dispersion-1d"
        assert basis.certificate.ambient_dimension == 2
        domain = phx.domain.HyperRectangle(
            jnp.asarray([-0.5, 0.0], dtype=jnp.float64),
            jnp.asarray([1.0, 0.5], dtype=jnp.float64),
        )

    batch = domain.component().sample(phx.domain.PointSampling(12), key=jr.key(31))
    assert isinstance(batch, phx.domain.PointBatch)
    field = domain.Model("x")(
        LinearTrefftzField(basis, initial_scale=0.2, key=jr.key(32))
    )
    report = audit_trial_space(field, batch)
    assert bool(report.valid)
    assert float(report.maximum_residual) < 1e-10


def test_h1_modified_helmholtz_high_order_220_no_bessel_underflow() -> None:
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 5.0, 220)
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    b_pts = jnp.asarray(
        np.stack((np.cos(angles), np.sin(angles)), axis=-1), dtype=jnp.float64
    )
    b_nrm = b_pts
    int_pts = jnp.asarray(
        [[0.0, 0.0], [0.25, -0.3], [0.7, 0.5], [-0.8, -0.4]], dtype=jnp.float64
    )
    int_nrm = jnp.asarray(
        [[1.0, 0.0], [0.6, -0.8], [0.8, 0.6], [-0.6, -0.8]], dtype=jnp.float64
    )

    b_vals = basis.evaluate(b_pts)
    int_vals = basis.evaluate(int_pts)
    assert bool(jnp.all(jnp.isfinite(b_vals)))
    assert bool(jnp.all(jnp.isfinite(int_vals)))
    assert float(jnp.max(jnp.abs(b_vals))) <= 1.001
    assert float(jnp.max(jnp.abs(int_vals))) <= 1.001

    # Value-only trace path (L1) and gradient trace path must both stay finite.
    val_only = basis.evaluate_traces(b_pts, b_nrm, ("u", "lap_u"))
    assert float(jnp.max(jnp.abs(val_only["u"] - b_vals))) == 0.0
    assert float(jnp.max(jnp.abs(val_only["lap_u"] - 25.0 * b_vals))) < 1e-12

    b_traces = basis.evaluate_traces(b_pts, b_nrm, ("u", "dn_u"))
    int_traces = basis.evaluate_traces(int_pts, int_nrm, ("u", "dn_u"))
    assert bool(jnp.all(jnp.isfinite(b_traces["dn_u"])))
    assert bool(jnp.all(jnp.isfinite(int_traces["dn_u"])))


def test_h3_h4_h6_evolution_traces_flux_id_and_convex_polygon_validation() -> None:
    # H3: EvolutionGreenIdentity.extract_cauchy_traces preserves anisotropic diffusion.
    diff = np.asarray([[2.5, 0.4], [0.4, 1.3]], dtype=np.float64)
    spatial = EllipticGreenIdentity(2, diffusion=diff)
    evo = EvolutionGreenIdentity(spatial, (0.5,), t_start=0.0)
    assert evo.is_spacetime
    assert not evo.has_conservative_flux

    def u_st(xt: Array) -> Array:
        return jnp.sin(xt[0]) * jnp.cos(xt[1]) * jnp.exp(-0.3 * xt[2])

    st_coords = jnp.asarray([[0.2, 0.3, 0.1], [0.6, -0.2, 0.4]], dtype=jnp.float64)
    sp_normals = jnp.asarray([[1.0, 0.0], [0.6, 0.8]], dtype=jnp.float64)
    cauchy = evo.extract_cauchy_traces(u_st, st_coords, sp_normals)
    test_tr = evo.extract_test_traces(u_st, st_coords, sp_normals)
    assert "conormal_u" in cauchy
    assert "grad_u" in test_tr
    expected_conormal = phx.ein.contract(
        "qi,ij,qj->q", sp_normals, jnp.asarray(diff), test_tr["grad_u"]
    )
    assert float(jnp.max(jnp.abs(cauchy["conormal_u"] - expected_conormal))) < 1e-13

    # Empty (0, d+1) coords on apply_conservative_flux_divergence must never crash.
    empty_st = jnp.zeros((0, 3), dtype=jnp.float64)
    assert evo.apply_conservative_flux_divergence(u_st, empty_st) is None

    # H3: audit_green_identity MUST reject EvolutionGreenIdentity with TypeError.
    v_c, v_w, b_c, b_n, b_w = _box_2d_quadrature((0.0, 1.0), (0.0, 1.0), n_1d=4)
    with pytest.raises(TypeError, match="audit_evolution_green_identity"):
        audit_green_identity(
            evo,
            u_st,
            u_st,
            volume_coords=v_c,
            volume_weights=v_w,
            boundary_coords=b_c,
            boundary_normals=b_n,
            boundary_weights=b_w,
        )

    # H4: OrderR1DGreenIdentity requires explicit flux_id when conservative_flux is provided.
    def _sq_flux(u: Array) -> Array:
        return jnp.asarray(0.5, dtype=u.dtype) * u * u

    with pytest.raises(ValueError, match="flux_id is required"):
        OrderR1DGreenIdentity((0.0, 0.0, 0.0, 1.0), conservative_flux=_sq_flux)

    kdv_evo = EvolutionGreenIdentity(
        OrderR1DGreenIdentity(
            (0.0, 0.0, 0.0, 1.0), conservative_flux=_sq_flux, flux_id="sq-flux"
        ),
        (0.5,),
        t_start=0.0,
    )
    assert kdv_evo.has_conservative_flux
    empty_1d_st = jnp.zeros((0, 2), dtype=jnp.float64)
    empty_div = kdv_evo.apply_conservative_flux_divergence(
        lambda xt: jnp.sin(xt[0] - xt[1]), empty_1d_st
    )
    assert empty_div is not None and empty_div.shape == (0,)

    # M2: nonlinear_flux_concomitant validates non-empty 1D weight arrays.
    with pytest.raises(ValueError, match="time_weights"):
        kdv_evo.nonlinear_flux_concomitant(
            u_boundary=jnp.zeros((1, 2)),
            phi_boundary=jnp.zeros((1, 2, 1)),
            boundary_normals=jnp.asarray([[-1.0], [1.0]]),
            boundary_weights=jnp.asarray([1.0, 1.0]),
            u_volume=jnp.zeros((1, 3)),
            phi_grad_volume=jnp.zeros((1, 3, 1, 1)),
            volume_weights=jnp.asarray([1.0, 1.0, 1.0]),
            time_weights=jnp.zeros((0,)),
        )

    # H6: PolygonExponentialTestBasis.from_polygon rejects non-convex, CW, collinear, and star polygons.
    l_shape = np.asarray(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="strictly convex"):
        PolygonExponentialTestBasis.from_polygon(l_shape, num_frequencies=2)

    cw_square = np.asarray(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float64
    )
    with pytest.raises(ValueError, match="positive counter-clockwise signed area"):
        PolygonExponentialTestBasis.from_polygon(cw_square, num_frequencies=2)

    collinear_quad = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 1.0]], dtype=np.float64
    )
    with pytest.raises(ValueError, match="strictly convex"):
        PolygonExponentialTestBasis.from_polygon(collinear_quad, num_frequencies=2)

    star_angles = np.asarray([0, 2, 4, 1, 3], dtype=np.float64) * (2.0 * math.pi / 5.0)
    star_pentagram = np.stack((np.cos(star_angles), np.sin(star_angles)), axis=-1)
    with pytest.raises(ValueError, match="self-intersection"):
        PolygonExponentialTestBasis.from_polygon(star_pentagram, num_frequencies=2)


@pytest.mark.strict_jax
def test_b2_dispersion_exponential_basis_scale_invariance() -> None:
    """Small/large coefficient scaling must preserve root validation and multiplicity."""
    # P*(lam) = 1e-12 * (lam + 1)(lam + 2) -> roots are -1, -2; bogus [10, -5] must fail.
    tiny_quad = tuple(float(v) for v in (1e-12 * np.poly([1.0, 2.0])[::-1]))
    with pytest.raises(ValueError, match="violates"):
        DispersionExponentialTestBasis((0.0, 1.0), tiny_quad, roots=[10.0, -5.0])

    valid_tiny = DispersionExponentialTestBasis((0.0, 1.0), tiny_quad, roots=[-1.0, -2.0])
    assert valid_tiny.poly_powers == (0, 0)

    # Closely spaced simple roots under 1e-13 scaling must NOT collapse into a triple root.
    base_cubic = np.poly([1.0, 1.001, 1.002])[::-1]
    unit_cubic = tuple(float(v) for v in base_cubic)
    tiny_cubic = tuple(float(v) for v in (1e-13 * base_cubic))
    huge_cubic = tuple(float(v) for v in (1e12 * base_cubic))
    basis_unit = DispersionExponentialTestBasis((0.0, 1.0), unit_cubic)
    basis_tiny = DispersionExponentialTestBasis((0.0, 1.0), tiny_cubic)
    basis_huge = DispersionExponentialTestBasis((0.0, 1.0), huge_cubic)
    assert basis_unit.poly_powers == (0, 0, 0)
    assert basis_tiny.poly_powers == (0, 0, 0)
    assert basis_huge.poly_powers == (0, 0, 0)
    unit_roots = np.sort(np.real(np.asarray(basis_unit.roots)))
    tiny_roots = np.sort(np.real(np.asarray(basis_tiny.roots)))
    huge_roots = np.sort(np.real(np.asarray(basis_huge.roots)))
    # Scale invariance: tiny/huge coefficients recover the same float64 roots as unit scale.
    np.testing.assert_allclose(tiny_roots, unit_roots, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(huge_roots, unit_roots, rtol=1e-10, atol=1e-10)
    # Roots match true [-1.002, -1.001, -1.0] within O(eps / delta^2) ~ 1e-9 conditioning.
    np.testing.assert_allclose(
        tiny_roots,
        np.asarray([-1.002, -1.001, -1.0], dtype=np.float64),
        rtol=1e-8,
        atol=1e-8,
    )

    # Constant-term + shift cancellation certifies an exact double root at lambda = 0.
    cancel_basis = DispersionExponentialTestBasis(
        (0.0, 1.0), (-0.1 - 0.2, 0.0, 1.0), shift=0.3
    )
    assert cancel_basis.poly_powers == (0, 1)
    np.testing.assert_allclose(
        np.asarray(cancel_basis.roots),
        np.asarray([0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128),
        atol=1e-13,
    )


@pytest.mark.strict_jax
def test_b3_modified_helmholtz_high_order_underflow_continuity() -> None:
    """High-order ModifiedHelmholtzRadialBasis stays smooth across u = 4(a+1) and ive underflow."""

    def _exact_log_bessel_i(alpha: float, z: float) -> float:
        u = 0.25 * z * z
        log_terms = [0.0]
        lt = 0.0
        for k in range(1, 220):
            lt += math.log(u / (k * (alpha + k)))
            log_terms.append(lt)
        peak = max(log_terms)
        log_s = peak + math.log(sum(math.exp(val - peak) for val in log_terms))
        return alpha * math.log(0.5 * z) - math.lgamma(alpha + 1.0) + log_s

    # R=0.25, kappa=500, alpha=500 keeps (r/R)^500 non-underflowed while crossing BOTH
    # u = 4*(alpha+1) (r ~ 0.179065) AND ive(500, 500*r) <= 1e-300 (r ~ 0.2318).
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 0.25, 500.0, 500)
    radii = (0.178, 0.179065, 0.180, 0.200, 0.231, 0.232, 0.245)
    pts = jnp.asarray([[r, 0.0] for r in radii], dtype=jnp.float64)
    nrms = jnp.asarray([[1.0, 0.0] for _ in radii], dtype=jnp.float64)
    vals = np.asarray(basis.evaluate(pts), dtype=np.float64)[:, -2]
    traces = basis.evaluate_traces(pts, nrms, ("u", "dn_u", "lap_u"))
    dn_vals = np.asarray(traces["dn_u"], dtype=np.float64)[:, -2]
    lap_vals = np.asarray(traces["lap_u"], dtype=np.float64)[:, -2]

    log_i_r = _exact_log_bessel_i(500.0, 125.0)
    for idx, r in enumerate(radii):
        z = 500.0 * r
        ref_u = math.exp(_exact_log_bessel_i(500.0, z) - log_i_r)
        ref_dn = (500.0 / r) * ref_u + 500.0 * math.exp(
            _exact_log_bessel_i(501.0, z) - log_i_r
        )
        assert abs(vals[idx] - ref_u) / ref_u < 1e-11
        assert abs(dn_vals[idx] - ref_dn) / ref_dn < 1e-11
        assert abs(lap_vals[idx] - 250000.0 * vals[idx]) / (250000.0 * vals[idx]) < 1e-12
    assert bool(np.all(np.diff(vals) > 0.0))

    # Unit-disk kappa=500, max_order=500 remains finite and bounded <= 1 across all regimes.
    unit_basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 500.0, 500)
    unit_pts = jnp.asarray(
        [[0.0, 0.0], [0.178, 0.0], [0.179065, 0.0], [0.200, 0.0], [0.5, 0.0], [1.0, 0.0]],
        dtype=jnp.float64,
    )
    unit_nrms = jnp.asarray([[1.0, 0.0]] * 6, dtype=jnp.float64)
    unit_tr = unit_basis.evaluate_traces(unit_pts, unit_nrms, ("u", "dn_u", "lap_u"))
    for key in ("u", "dn_u", "lap_u"):
        assert bool(jnp.all(jnp.isfinite(unit_tr[key])))
    assert float(jnp.max(jnp.abs(unit_tr["u"]))) <= 1.001
