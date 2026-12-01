#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for parameterized affine trace lifts and space-time incremental lifts."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.domain import Boundary, GeometryDomain
from phydrax.enforcement import (
    BoundaryCover,
    BoundaryPatch,
    BoundarySupportEvidence,
)
from phydrax.geometry import (
    AbstractAffineTraceLift,
    CauchyTraceLift,
    Circle,
    CornerCompatibilityReport,
    EndpointHermiteLift,
    HarmonicBallLift,
    HarmonicDiskLift,
    PreparedTraceExtension,
    SpaceTimeIncrementalLift,
    TraceExtensionLiftAdapter,
    TransfiniteCoonsLift,
)
from phydrax.geometry._trace_extension import (
    ClosestPointCorrectionProvider,
    DiscreteTraceCorrectionProvider,
    EllipticExtensionCorrectionProvider,
    PartitionOfUnityCorrectionProvider,
    TransfiniteCorrectionProvider,
)
from phydrax.linalg import DenseLinearOperator
from phydrax.typing import validate


pytestmark = pytest.mark.strict_jax


_ALL_TRACE_KINDS = (
    "dirichlet",
    "neumann",
    "laplacian",
    "normal_laplacian",
    "derivative_1",
    "derivative_2",
    "derivative_3",
)


def _jacfwd_reference_traces(
    fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    spatial_dim: int,
    /,
) -> dict[str, Array]:
    """Independent reference implementation of all 7 trace kinds using ``jax.jacfwd``."""
    point_shape = coords.shape[:-1]
    flat_x = coords.reshape((-1, spatial_dim))
    flat_n = normals.reshape((-1, spatial_dim))

    def _jac1(x: Array, /) -> Array:
        return jax.jacfwd(fn)(x)

    def _hess(x: Array, /) -> Array:
        return jax.jacfwd(_jac1)(x)

    def _lap(x: Array, /) -> Array:
        h = _hess(x)
        return jnp.trace(h, axis1=-2, axis2=-1)

    def _eval_one(x: Array, n: Array, /) -> tuple[Array, ...]:
        val = fn(x)
        j1 = _jac1(x)
        neumann = jnp.sum(j1 * n[None, :], axis=-1)
        lap = _lap(x)
        nlap = jnp.sum(jax.jacfwd(_lap)(x) * n[None, :], axis=-1)

        if spatial_dim == 1:

            def _d1_1d(y: Array, /) -> Array:
                return jax.jacfwd(fn)(y)[..., 0]

            def _d2_1d(y: Array, /) -> Array:
                return jax.jacfwd(_d1_1d)(y)[..., 0]

            def _d3_1d(y: Array, /) -> Array:
                return jax.jacfwd(_d2_1d)(y)[..., 0]

            d1 = _d1_1d(x)
            d2 = _d2_1d(x)
            d3 = _d3_1d(x)
        else:

            def _d1_nd(y: Array, /) -> Array:
                return jnp.sum(jax.jacfwd(fn)(y) * n[None, :], axis=-1)

            def _d2_nd(y: Array, /) -> Array:
                return jnp.sum(jax.jacfwd(_d1_nd)(y) * n[None, :], axis=-1)

            def _d3_nd(y: Array, /) -> Array:
                return jnp.sum(jax.jacfwd(_d2_nd)(y) * n[None, :], axis=-1)

            d1 = _d1_nd(x)
            d2 = _d2_nd(x)
            d3 = _d3_nd(x)
        return val, neumann, lap, nlap, d1, d2, d3

    raw = jax.vmap(_eval_one)(flat_x, flat_n)
    return {
        kind: arr.reshape((*point_shape, arr.shape[-1]))
        for kind, arr in zip(_ALL_TRACE_KINDS, raw, strict=True)
    }


def _disk_boundary_points(
    center: tuple[float, float],
    radius: float,
    angles: Array,
    /,
) -> tuple[Array, Array]:
    cx, cy = center
    cos_t = jnp.cos(angles)
    sin_t = jnp.sin(angles)
    normals = jnp.stack((cos_t, sin_t), axis=-1)
    coords = jnp.stack((cx + radius * cos_t, cy + radius * sin_t), axis=-1)
    return coords, normals


def _ball_boundary_points(
    center: tuple[float, float, float],
    radius: float,
    /,
) -> tuple[Array, Array]:
    thetas = jnp.asarray([0.0, 0.4, 1.1, 1.9, 2.7, jnp.pi], dtype=jnp.float64)
    phis = jnp.asarray([0.0, 0.7, 1.8, 3.1, 4.5, 5.6], dtype=jnp.float64)
    nx = jnp.sin(thetas) * jnp.cos(phis)
    ny = jnp.sin(thetas) * jnp.sin(phis)
    nz = jnp.cos(thetas)
    normals = jnp.stack((nx, ny, nz), axis=-1)
    c = jnp.asarray(center, dtype=jnp.float64)
    coords = c[None, :] + jnp.asarray(radius, dtype=jnp.float64) * normals
    return coords, normals


def _build_polynomial_trace_extension(
    provider_kind: str,
    /,
) -> tuple[
    PreparedTraceExtension, Array, Callable[[Array], Array], Callable[[Array], Array]
]:
    """Build a real ``PreparedTraceExtension`` over degree-2 polynomials on the unit disk."""
    circle = Circle((0.0, 0.0), 1.0).compile()
    domain = GeometryDomain(circle)
    collar_kwargs: dict[str, Any] = (
        {
            "collar_provider": circle,
            "collar_certificate_id": "cert:disk:collar",
        }
        if provider_kind == "closest_point"
        else {}
    )
    patch = BoundaryPatch(
        domain.component({"x": Boundary()}),
        variable="x",
        topology_certificate_id="cert:disk:topo",
        represented_geometry_id="geom:disk:analytic",
        **collar_kwargs,
    )
    evidence = BoundarySupportEvidence(
        support_ids=(patch.support_id,),
        junction_ids=(),
        represented_geometry_ids=(patch.represented_geometry_id,),
        physical_geometry_ids=(patch.physical_geometry_id,),
        coverage_certificate_id="cert:disk:coverage",
        topology_certificate_ids=(patch.topology_certificate_id,),
        orientation_valid=True,
        intersections_resolved=True,
        coverage_complete=True,
        physical_exact=False,
    )
    cover = BoundaryCover((patch,), (), disjoint_pairs=(), evidence=evidence)

    # 6 polynomial basis functions [1, x, y, x^2, xy, y^2] with 5 distinct boundary nodes
    # on the unit circle (rank 5: on x^2 + y^2 = 1 the space restricts to 1, cos t, sin t, cos 2t, sin 2t).
    def _field_basis_fn(coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        return jnp.stack((jnp.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)

    angles = jnp.linspace(0.0, 2.0 * jnp.pi, 5, endpoint=False, dtype=jnp.float64)
    b_coords, _ = _disk_boundary_points((0.0, 0.0), 1.0, angles)
    trace_mat = _field_basis_fn(b_coords)  # (5, 6), full row rank 5
    cand_mat = jnp.eye(6, dtype=jnp.float64)
    trace_op = DenseLinearOperator(trace_mat)
    cand_op = DenseLinearOperator(cand_mat)

    if provider_kind == "transfinite":
        provider: Any = TransfiniteCorrectionProvider(
            trace_op, cand_op, cover, cardinal_certificate_id="cert:cardinal"
        )
    elif provider_kind == "elliptic":
        provider = EllipticExtensionCorrectionProvider(
            trace_op, cand_op, cover, coercivity_certificate_id="cert:coercive"
        )
    elif provider_kind == "partition_of_unity":
        provider = PartitionOfUnityCorrectionProvider(
            trace_op, cand_op, cover, partition_certificate_id="cert:pou"
        )
    elif provider_kind == "closest_point":
        provider = ClosestPointCorrectionProvider(
            trace_op, cand_op, cover, collar_certificate_id="cert:disk:collar"
        )
    else:
        provider = DiscreteTraceCorrectionProvider(
            trace_op,
            cand_op,
            cover,
            representation_id="rep:poly2",
            representation_certificate_id="cert:poly2",
        )

    def _gate_fn(coords: Array, /) -> Array:
        return jnp.asarray(1.0, dtype=coords.dtype) - (
            coords[..., 0] * coords[..., 0] + coords[..., 1] * coords[..., 1]
        )

    return provider.prepare(), b_coords, _field_basis_fn, _gate_fn


# ---------------------------------------------------------------------------
# 1. HarmonicDiskLift tests
# ---------------------------------------------------------------------------


def test_harmonic_disk_lift_traces_harmonicity_and_neumann_eigenvalues() -> None:
    center = (0.3, -0.7)
    radius = 2.5
    max_mode = 4
    lift = HarmonicDiskLift(center=center, radius=radius, max_mode=max_mode, gate_order=1)
    validate(lift)
    assert isinstance(lift, AbstractAffineTraceLift)
    assert lift.spatial_dim == 2
    assert lift.num_unknowns == 2 * max_mode + 1
    assert lift.gate_vanishing_order == 1

    # Boundary points on ∂B_R: check exact Neumann eigenvalue ∂_n ℓ_k = (k/R) ℓ_k.
    angles = jnp.linspace(0.1, 5.9, 13, dtype=jnp.float64)
    b_coords, b_normals = _disk_boundary_points(center, radius, angles)
    b_traces = lift.basis_traces(b_coords, b_normals, _ALL_TRACE_KINDS)

    expected_ks = [0]
    for k in range(1, max_mode + 1):
        expected_ks.extend((k, k))
    k_over_r = jnp.asarray(expected_ks, dtype=jnp.float64) / radius
    assert (
        jnp.max(jnp.abs(b_traces["neumann"] - b_traces["dirichlet"] * k_over_r[None, :]))
        < 1e-13
    )
    assert jnp.max(jnp.abs(b_traces["laplacian"])) == 0.0
    assert jnp.max(jnp.abs(b_traces["normal_laplacian"])) == 0.0

    # Check exact agreement with independent jax.jacfwd at interior points INCLUDING exact center!
    interior = jnp.asarray(
        [
            [center[0], center[1]],
            [center[0] + 0.4, center[1] - 0.9],
            [center[0] - 1.1, center[1] + 0.8],
        ],
        dtype=jnp.float64,
    )
    arb_normals = jnp.asarray(
        [[1.0, 0.0], [0.6, -0.8], [-0.3, 0.9539392014169457]],
        dtype=jnp.float64,
    )
    closed = lift.basis_traces(interior, arb_normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(lift.basis, interior, arb_normals, 2)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(closed[kind] - ref[kind])) < 1e-12
    assert jnp.max(jnp.abs(ref["laplacian"])) < 1e-12


def test_harmonic_disk_lift_particular_modes_and_gate_orders() -> None:
    center = (-0.2, 0.5)
    radius = 1.6
    lift_g1 = HarmonicDiskLift(center=center, radius=radius, max_mode=3, gate_order=1)
    lift_g2 = HarmonicDiskLift(center=center, radius=radius, max_mode=3, gate_order=2)

    # 1) dirichlet_fourier (batched & unbatched)
    coeffs = jnp.asarray([1.2, -0.5, 0.8, 0.3, -0.4, 0.1, 0.25], dtype=jnp.float64)
    angles = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False, dtype=jnp.float64)
    b_coords, b_normals = _disk_boundary_points(center, radius, angles)
    expected_g = (
        coeffs[0]
        + coeffs[1] * jnp.cos(angles)
        + coeffs[2] * jnp.sin(angles)
        + coeffs[3] * jnp.cos(2.0 * angles)
        + coeffs[4] * jnp.sin(2.0 * angles)
        + coeffs[5] * jnp.cos(3.0 * angles)
        + coeffs[6] * jnp.sin(3.0 * angles)
    )
    l0 = lift_g1.particular(b_coords, {"dirichlet_fourier": coeffs})
    assert jnp.max(jnp.abs(l0 - expected_g)) < 1e-13

    # Exact harmonicity of L_0 inside the disk.
    interior = jnp.asarray([[center[0] + 0.3, center[1] - 0.2]], dtype=jnp.float64)
    n_int = jnp.asarray([[1.0, 0.0]], dtype=jnp.float64)
    p_traces = lift_g1.particular_traces(
        interior, n_int, {"dirichlet_fourier": coeffs}, ("laplacian", "normal_laplacian")
    )
    assert jnp.max(jnp.abs(p_traces["laplacian"])) < 1e-12
    assert jnp.max(jnp.abs(p_traces["normal_laplacian"])) < 1e-12

    # 2) dirichlet_values on uniform angular nodes (even AND odd N_theta)
    for n_theta in (12, 13):
        thetas = jnp.linspace(
            0.0, 2.0 * jnp.pi, n_theta, endpoint=False, dtype=jnp.float64
        )
        node_coords, _ = _disk_boundary_points(center, radius, thetas)
        vals = (
            0.7
            + jnp.cos(thetas)
            - 0.4 * jnp.sin(2.0 * thetas)
            + 0.2 * jnp.cos(3.0 * thetas)
        )
        l0_vals = lift_g1.particular(node_coords, {"dirichlet_values": vals})
        assert jnp.max(jnp.abs(l0_vals - vals)) < 1e-13

    # 3) dirichlet_fn / particular_fn
    def _g_fn(x: Array, /) -> Array:
        return jnp.sin(x[..., 0]) + jnp.cos(x[..., 1])

    assert (
        jnp.max(
            jnp.abs(
                lift_g1.particular(b_coords, {"dirichlet_fn": _g_fn}) - _g_fn(b_coords)
            )
        )
        < 1e-14
    )
    assert (
        jnp.max(
            jnp.abs(
                lift_g1.particular(b_coords, {"particular_fn": _g_fn}) - _g_fn(b_coords)
            )
        )
        < 1e-14
    )

    # 4) Gate vanishing order: order 1 vs order 2
    assert jnp.max(jnp.abs(lift_g1.gate(b_coords))) < 1e-14
    assert jnp.max(jnp.abs(lift_g2.gate(b_coords))) < 1e-14

    dn_g1 = jax.vmap(lambda x, n: jax.jvp(lift_g1.gate, (x,), (n,))[1])(
        b_coords, b_normals
    )
    dn_g2 = jax.vmap(lambda x, n: jax.jvp(lift_g2.gate, (x,), (n,))[1])(
        b_coords, b_normals
    )
    assert jnp.min(jnp.abs(dn_g1)) > 0.5  # -2 / R != 0
    assert jnp.max(jnp.abs(dn_g2)) < 1e-14

    # 5) Partial selected_modes, m == 0 bypass, and batched evaluation
    partial_lift = HarmonicDiskLift(
        center=center, radius=radius, max_mode=3, selected_modes=(0, 2, 5)
    )
    assert partial_lift.num_unknowns == 3
    z_batch = jnp.asarray([[0.1, -0.2, 0.3], [-0.4, 0.5, 0.2]], dtype=jnp.float64)
    coeffs_batch = jnp.stack((coeffs, 2.0 * coeffs), axis=0)
    v_batch = jnp.ones((2, b_coords.shape[0]), dtype=jnp.float64) * 7.5
    completed = partial_lift.completed_value(
        b_coords, z_batch, v_batch, {"dirichlet_fourier": coeffs_batch}
    )
    expected_batched = partial_lift.evaluate(
        b_coords, z_batch, {"dirichlet_fourier": coeffs_batch}
    )
    assert completed.shape == (2, b_coords.shape[0])
    assert jnp.max(jnp.abs(completed - expected_batched)) < 1e-13

    zero_lift = HarmonicDiskLift(
        center=center, radius=radius, max_mode=2, selected_modes=()
    )
    assert zero_lift.num_unknowns == 0
    z_empty = jnp.zeros((2, 0), dtype=jnp.float64)
    eval_empty = zero_lift.evaluate(
        b_coords, z_empty, {"dirichlet_fourier": coeffs_batch}
    )
    assert eval_empty.shape == (2, b_coords.shape[0])
    assert jnp.max(jnp.abs(eval_empty[0] - expected_g)) < 1e-13
    assert zero_lift.basis_traces(b_coords, b_normals, _ALL_TRACE_KINDS)[
        "dirichlet"
    ].shape == (
        b_coords.shape[0],
        0,
    )


# ---------------------------------------------------------------------------
# 2. HarmonicBallLift tests
# ---------------------------------------------------------------------------


def test_harmonic_ball_lift_orthonormality_harmonicity_and_traces() -> None:
    center = (0.2, -0.4, 0.5)
    radius = 1.8
    max_degree = 3
    lift = HarmonicBallLift(
        center=center, radius=radius, max_degree=max_degree, gate_order=2
    )
    validate(lift)
    assert lift.spatial_dim == 3
    assert lift.num_unknowns == (max_degree + 1) ** 2
    assert lift.gate_vanishing_order == 2

    # 1) Exact L^2(S^2) orthonormality via Gauss-Legendre in u=cos(theta) and uniform phi.
    unit_lift = HarmonicBallLift(max_degree=max_degree)
    u_nodes, u_weights = np.polynomial.legendre.leggauss(max_degree + 3)
    n_phi = 2 * max_degree + 3
    phi_nodes = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    phi_weight = 2.0 * np.pi / n_phi
    uu, pp = np.meshgrid(u_nodes, phi_nodes, indexing="ij")
    ww = np.outer(u_weights, np.full(n_phi, phi_weight))
    sin_t = np.sqrt(1.0 - uu * uu)
    sphere_pts = jnp.asarray(
        np.stack((sin_t * np.cos(pp), sin_t * np.sin(pp), uu), axis=-1),
        dtype=jnp.float64,
    )
    vals = unit_lift.basis(sphere_pts).reshape((-1, unit_lift.num_unknowns))
    weights_flat = jnp.asarray(ww.reshape((-1,)), dtype=jnp.float64)
    gram = (vals * weights_flat[:, None]).T @ vals
    assert (
        jnp.max(jnp.abs(gram - jnp.eye(unit_lift.num_unknowns, dtype=jnp.float64)))
        < 1e-13
    )

    # 2) Exact Neumann eigenvalue ∂_n ℓ_{l,m} = (l/R) ℓ_{l,m} on ∂B_R.
    b_coords, b_normals = _ball_boundary_points(center, radius)
    b_traces = lift.basis_traces(b_coords, b_normals, _ALL_TRACE_KINDS)
    degrees = [ell for ell in range(max_degree + 1) for _ in range(2 * ell + 1)]
    ell_over_r = jnp.asarray(degrees, dtype=jnp.float64) / radius
    assert (
        jnp.max(
            jnp.abs(b_traces["neumann"] - b_traces["dirichlet"] * ell_over_r[None, :])
        )
        < 1e-13
    )
    assert jnp.max(jnp.abs(b_traces["laplacian"])) == 0.0

    # 3) Exact agreement with jax.jacfwd at interior points INCLUDING exact center & poles.
    interior = jnp.asarray(
        [
            [center[0], center[1], center[2]],
            [center[0], center[1], center[2] + 0.9],
            [center[0] + 0.5, center[1] - 0.6, center[2] + 0.3],
        ],
        dtype=jnp.float64,
    )
    arb_normals = jnp.asarray(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.2, -0.7, 0.6855654600401044]],
        dtype=jnp.float64,
    )
    closed = lift.basis_traces(interior, arb_normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(lift.basis, interior, arb_normals, 3)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(closed[kind] - ref[kind])) < 1e-12
    assert jnp.max(jnp.abs(ref["laplacian"])) < 1e-12

    # 4) Gate order 2 vanishing and dirichlet_harmonics particular lift
    assert jnp.max(jnp.abs(lift.gate(b_coords))) < 1e-14
    dn_gate = jax.vmap(lambda x, n: jax.jvp(lift.gate, (x,), (n,))[1])(
        b_coords, b_normals
    )
    assert jnp.max(jnp.abs(dn_gate)) < 1e-14

    coeffs = jnp.linspace(-0.5, 0.9, lift.num_unknowns, dtype=jnp.float64)
    l0 = lift.particular(b_coords, {"dirichlet_harmonics": coeffs})
    expected = lift.basis(b_coords) @ coeffs
    assert jnp.max(jnp.abs(l0 - expected)) < 1e-13

    # 5) m == 0 bypass
    zero_ball = HarmonicBallLift(
        center=center, radius=radius, max_degree=1, selected_modes=()
    )
    assert zero_ball.num_unknowns == 0
    z0 = jnp.zeros((0,), dtype=jnp.float64)
    assert (
        jnp.max(
            jnp.abs(
                zero_ball.evaluate(b_coords, z0, {"dirichlet_harmonics": coeffs})
                - expected
            )
        )
        < 1e-13
    )


# ---------------------------------------------------------------------------
# 3. TransfiniteCoonsLift tests (rectangle + sheared parallelogram)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_bounds": (-1.0, 2.0), "y_bounds": (0.5, 3.5)},
        {"origin": (0.5, -0.2), "edge_u": (2.0, 0.4), "edge_v": (0.6, 1.5)},
    ],
    ids=["rectangle", "sheared_parallelogram"],
)
def test_transfinite_coons_lift_blending_traces_and_gates(kwargs: dict[str, Any]) -> None:
    lift = TransfiniteCoonsLift(
        **kwargs,
        unknown_edges=("east", "north"),
        edge_modes=3,
        edge_basis="legendre",
        include_corners=True,
        gate_order=2,
    )
    validate(lift)
    # 2 unknown edges * 3 modes + 1 corner ("ne", shared by east & north) = 7
    assert lift.unknown_corners == ("ne",)
    assert lift.num_unknowns == 7
    assert lift.gate_vanishing_order == 2

    # Verify unknown basis vanishes identically on prescribed edges (west & south).
    s = jnp.linspace(0.0, 1.0, 11, dtype=jnp.float64)
    west_pts = lift.physical_coords(jnp.zeros_like(s), s)
    south_pts = lift.physical_coords(s, jnp.zeros_like(s))
    east_pts = lift.physical_coords(jnp.ones_like(s), s)
    north_pts = lift.physical_coords(s, jnp.ones_like(s))
    assert jnp.max(jnp.abs(lift.basis(west_pts))) < 1e-15
    assert jnp.max(jnp.abs(lift.basis(south_pts))) < 1e-15

    # Exact transfinite boundary satisfaction for compatible data on all 4 edges.
    def _exact_fn(xy: Array, /) -> Array:
        x = xy[..., 0]
        y = xy[..., 1]
        return 1.2 + 0.5 * x - 0.7 * y + 0.3 * x * y + jnp.sin(x) * jnp.cos(y)

    bdata = {"dirichlet_fn": _exact_fn}
    report = lift.audit_corner_compatibility(bdata)
    assert isinstance(report, CornerCompatibilityReport)
    assert bool(report.compatible)
    assert float(report.corner_jump_defect) < 1e-14

    z = jnp.zeros((lift.num_unknowns,), dtype=jnp.float64)
    v = jnp.full((s.shape[0],), 3.7, dtype=jnp.float64)
    for pts in (west_pts, east_pts, south_pts, north_pts):
        comp = lift.completed_value(pts, z, v, bdata)
        assert jnp.max(jnp.abs(comp - _exact_fn(pts))) < 1e-13
        assert jnp.max(jnp.abs(lift.gate(pts))) < 1e-14

    # Gate vanishing order 2: normal derivative of gate vanishes on all 4 edges.
    n_test = jnp.broadcast_to(jnp.asarray([0.6, 0.8], dtype=jnp.float64), west_pts.shape)
    for pts in (west_pts, east_pts, south_pts, north_pts):
        dn_beta = jax.vmap(lambda x, n: jax.jvp(lift.gate, (x,), (n,))[1])(pts, n_test)
        assert jnp.max(jnp.abs(dn_beta)) < 1e-14

    # Closed-form basis_traces match jax.jacfwd for all 7 trace kinds!
    interior = lift.physical_coords(
        jnp.asarray([0.2, 0.5, 0.8], dtype=jnp.float64),
        jnp.asarray([0.3, 0.7, 0.4], dtype=jnp.float64),
    )
    arb_normals = jnp.asarray(
        [[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8]],
        dtype=jnp.float64,
    )
    closed = lift.basis_traces(interior, arb_normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(lift.basis, interior, arb_normals, 2)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(closed[kind] - ref[kind])) < 1e-12


def test_transfinite_coons_corner_compatibility_and_chebyshev_and_zero_unknowns() -> None:
    lift = TransfiniteCoonsLift(
        x_bounds=(0.0, 2.0),
        y_bounds=(0.0, 1.0),
        unknown_edges=("west", "east", "south", "north"),
        edge_modes=2,
        edge_basis="chebyshev",
        include_corners=True,
        gated_edges=("west", "south"),
        gate_order=1,
    )
    assert lift.num_unknowns == 4 * 2 + 4

    # Incompatible corner data MUST be caught explicitly!
    bad_data = {
        "west": lambda eta: 1.0 + 0.5 * eta,
        "south": lambda xi: 0.0 * xi,
        "east": lambda eta: 0.2 * eta,
        "north": lambda xi: 1.5 - 1.3 * xi,
    }
    bad_report = lift.audit_corner_compatibility(bad_data)
    assert not bool(bad_report.compatible)
    assert float(bad_report.sw_jump) == pytest.approx(1.0, abs=1e-14)
    assert float(bad_report.corner_jump_defect) == pytest.approx(1.0, abs=1e-14)

    # Compatible edge data passes cleanly.
    good_data = {
        "west": lambda eta: 2.0 + 3.0 * eta,
        "east": lambda eta: 4.0 + 3.0 * eta,
        "south": lambda xi: 2.0 + 2.0 * xi,
        "north": lambda xi: 5.0 + 2.0 * xi,
    }
    good_report = lift.audit_corner_compatibility(good_data)
    assert bool(good_report.compatible)
    assert float(good_report.corner_jump_defect) < 1e-14

    # Partial gate vanishes on west/south and stays positive on east/north interior.
    west_mid = lift.physical_coords(jnp.asarray([0.0]), jnp.asarray([0.5]))
    east_mid = lift.physical_coords(jnp.asarray([1.0]), jnp.asarray([0.5]))
    assert float(lift.gate(west_mid)[0]) == pytest.approx(0.0, abs=1e-15)
    assert float(lift.gate(east_mid)[0]) > 0.1

    # Negative Jacobian determinant is rejected.
    with pytest.raises(ValueError, match="Jacobian determinant"):
        TransfiniteCoonsLift(origin=(0.0, 0.0), edge_u=(0.0, 1.0), edge_v=(1.0, 0.0))

    # m == 0 bypass
    zero_coons = TransfiniteCoonsLift(x_bounds=(0.0, 2.0), y_bounds=(0.0, 1.0))
    assert zero_coons.num_unknowns == 0
    pts = zero_coons.physical_coords(jnp.asarray([0.3, 0.7]), jnp.asarray([0.4, 0.6]))
    z_empty = jnp.zeros((0,), dtype=jnp.float64)
    val = zero_coons.evaluate(pts, z_empty, good_data)
    expected = zero_coons.particular(pts, good_data)
    assert jnp.max(jnp.abs(val - expected)) < 1e-14


# ---------------------------------------------------------------------------
# 4. EndpointHermiteLift tests (r = 2, 3, 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("order", "left_order", "right_order", "unknown_jets"),
    [
        (2, None, None, (("right", 0),)),
        (2, 2, 2, (("left", 1), ("right", 1))),
        (3, None, None, (("right", 1),)),
        (3, 2, 2, (("left", 1),)),
        (4, None, None, (("left", 1), ("right", 0))),
        (4, 3, 3, (("left", 2), ("right", 2))),
    ],
    ids=[
        "r2_dirichlet",
        "r2_cauchy",
        "r3_kdv_default",
        "r3_kdv_with_ua_prime",
        "r4_biharmonic",
        "r4_order3_jets",
    ],
)
def test_endpoint_hermite_lift_jets_gates_and_traces(
    order: Any,
    left_order: int | None,
    right_order: int | None,
    unknown_jets: tuple[tuple[Any, int], ...],
) -> None:
    a, b = -1.5, 2.5
    lift = EndpointHermiteLift(
        a,
        b,
        order=order,
        left_order=left_order,
        right_order=right_order,
        unknown_jets=unknown_jets,
    )
    validate(lift)
    assert lift.spatial_dim == 1
    assert lift.num_unknowns == len(unknown_jets)

    # Prescribed boundary data + unknown values z.
    prescribed: dict[str, float] = {
        f"{side}_{q}": float(0.7 + 0.3 * idx - 0.2 * q)
        for idx, (side, q) in enumerate(lift.prescribed_jets)
    }
    z = jnp.asarray([0.4 - 0.5 * i for i in range(lift.num_unknowns)], dtype=jnp.float64)

    def _u_scalar(x_val: Array, /) -> Array:
        v_fn = jnp.sin(x_val) + 0.3 * x_val * x_val
        return lift.completed_value(
            x_val.reshape((1,)), z, v_fn.reshape(()), prescribed
        ).reshape(())

    # Verify exact derivatives at x = a (orders 0..p_a-1) and x = b (orders 0..p_b-1).
    def _nth_deriv(fn: Callable[[Array], Array], x0: float, n: int) -> float:
        cur = fn
        for _ in range(n):
            cur = jax.grad(cur)
        return float(cur(jnp.asarray(x0, dtype=jnp.float64)))

    unk_map = {jet: float(z[i]) for i, jet in enumerate(lift.unknown_jets)}
    for side, q in lift.all_jets:
        x_end = a if side == "left" else b
        expected = (
            unk_map[(side, q)] if (side, q) in unk_map else prescribed[f"{side}_{q}"]
        )
        actual = _nth_deriv(_u_scalar, x_end, q)
        assert abs(actual - expected) < 1e-12

    # Verify exact gate vanishing order at a (p_a) and b (p_b).
    def _gate_scalar(x_val: Array, /) -> Array:
        return lift.gate(x_val.reshape((1,))).reshape(())

    for q in range(lift.left_order):
        assert abs(_nth_deriv(_gate_scalar, a, q)) < 1e-13
    assert abs(_nth_deriv(_gate_scalar, a, lift.left_order)) > 1e-6

    for q in range(lift.right_order):
        assert abs(_nth_deriv(_gate_scalar, b, q)) < 1e-13
    assert abs(_nth_deriv(_gate_scalar, b, lift.right_order)) > 1e-6

    # Closed-form basis_traces match jax.jacfwd for all 7 trace kinds!
    pts = jnp.asarray([[a], [0.25], [b]], dtype=jnp.float64)
    normals = jnp.asarray([[-1.0], [1.0], [1.0]], dtype=jnp.float64)
    closed = lift.basis_traces(pts, normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(lift.basis, pts, normals, 1)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(closed[kind] - ref[kind])) < 1e-12


def test_endpoint_hermite_lift_zero_unknowns_and_batched() -> None:
    lift = EndpointHermiteLift(0.0, 2.0, order=3)
    assert lift.num_unknowns == 0
    bdata = {
        "left_0": jnp.asarray([1.0, -2.0], dtype=jnp.float64),
        "right_0": jnp.asarray([3.0, 4.0], dtype=jnp.float64),
        "right_1": jnp.asarray([-0.5, 1.5], dtype=jnp.float64),
    }
    pts = jnp.asarray([[0.0], [1.0], [2.0]], dtype=jnp.float64)
    z_empty = jnp.zeros((2, 0), dtype=jnp.float64)
    vals = lift.evaluate(pts, z_empty, bdata)
    assert vals.shape == (2, 3)
    assert jnp.allclose(
        vals[:, 0], jnp.asarray([1.0, -2.0], dtype=jnp.float64), atol=1e-14
    )
    assert jnp.allclose(
        vals[:, 2], jnp.asarray([3.0, 4.0], dtype=jnp.float64), atol=1e-14
    )


# ---------------------------------------------------------------------------
# 5. CauchyTraceLift tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "compensate",
    [True, False],
    ids=["compensated", "uncompensated"],
)
def test_cauchy_trace_lift_dirichlet_neumann_and_gate_order2(compensate: bool) -> None:
    center = (0.1, -0.3)
    radius = 1.4

    def _disk_psi(coords: Array, /) -> Array:
        dx = coords[..., 0] - jnp.asarray(center[0], dtype=coords.dtype)
        dy = coords[..., 1] - jnp.asarray(center[1], dtype=coords.dtype)
        r = jnp.asarray(radius, dtype=coords.dtype)
        return (dx * dx + dy * dy - r * r) / (jnp.asarray(2.0, dtype=coords.dtype) * r)

    d_basis_lift = HarmonicDiskLift(center=center, radius=radius, max_mode=1)
    n_basis_lift = HarmonicDiskLift(center=center, radius=radius, max_mode=1)
    lift = CauchyTraceLift(
        2,
        _disk_psi,
        dirichlet_basis_fn=d_basis_lift.basis,
        num_dirichlet_unknowns=d_basis_lift.num_unknowns,
        neumann_basis_fn=n_basis_lift.basis,
        num_neumann_unknowns=n_basis_lift.num_unknowns,
        compensate_dirichlet_normal_derivative=compensate,
    )
    validate(lift)
    assert lift.spatial_dim == 2
    assert lift.num_unknowns == 6
    assert lift.gate_vanishing_order == 2

    def _g0(x: Array, /) -> Array:
        return jnp.sin(x[..., 0]) + 0.5 * x[..., 1] * x[..., 1]

    def _w0(x: Array, /) -> Array:
        return jnp.cos(x[..., 1]) - 0.3 * x[..., 0]

    bdata = {"dirichlet_fn": _g0, "neumann_fn": _w0}
    z_d = jnp.asarray([0.4, -0.2, 0.7], dtype=jnp.float64)
    z_n = jnp.asarray([-0.5, 0.3, 0.6], dtype=jnp.float64)
    z = jnp.concatenate((z_d, z_n), axis=0)

    def _v_fn(x: Array, /) -> Array:
        return jnp.exp(0.2 * x[..., 0]) * jnp.cos(x[..., 1])

    def _u_fn(x: Array, /) -> Array:
        return lift.completed_value(x, z, _v_fn(x), bdata)

    angles = jnp.linspace(0.2, 5.8, 10, dtype=jnp.float64)
    b_coords, b_normals = _disk_boundary_points(center, radius, angles)

    # Check Dirichlet trace u|_{∂Ω} = g_0 + ∑ z_j^D ℓ_j^D.
    u_b = _u_fn(b_coords)
    expected_u = _g0(b_coords) + d_basis_lift.basis(b_coords) @ z_d
    assert jnp.max(jnp.abs(u_b - expected_u)) < 1e-13

    # Check Neumann trace ∂_n u|_{∂Ω}.
    du_dn = jax.vmap(lambda x, n: jax.jvp(_u_fn, (x,), (n,))[1])(b_coords, b_normals)
    if compensate:
        expected_du = _w0(b_coords) + n_basis_lift.basis(b_coords) @ z_n
    else:
        dg0_dn = jax.vmap(lambda x, n: jax.jvp(_g0, (x,), (n,))[1])(b_coords, b_normals)
        dl_d_dn = d_basis_lift.basis_traces(b_coords, b_normals, ("neumann",))["neumann"]
        expected_du = (
            dg0_dn + _w0(b_coords) + dl_d_dn @ z_d + n_basis_lift.basis(b_coords) @ z_n
        )
    assert jnp.max(jnp.abs(du_dn - expected_du)) < 1e-13

    # Gate β = ψ² vanishes to order 2 on ∂Ω.
    assert jnp.max(jnp.abs(lift.gate(b_coords))) < 1e-14
    dn_beta = jax.vmap(lambda x, n: jax.jvp(lift.gate, (x,), (n,))[1])(
        b_coords, b_normals
    )
    assert jnp.max(jnp.abs(dn_beta)) < 1e-14

    # basis_traces matches jax.jacfwd for all 7 trace kinds.
    interior = jnp.asarray([[0.4, 0.2], [-0.5, -0.1]], dtype=jnp.float64)
    arb_normals = jnp.asarray([[1.0, 0.0], [0.6, -0.8]], dtype=jnp.float64)
    traces = lift.basis_traces(interior, arb_normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(lift.basis, interior, arb_normals, 2)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(traces[kind] - ref[kind])) < 1e-12


def test_cauchy_trace_lift_zero_unknowns() -> None:
    def _psi(x: Array, /) -> Array:
        return (x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1] - 1.0) * 0.5

    lift = CauchyTraceLift(2, _psi)
    assert lift.num_unknowns == 0
    pts, _ = _disk_boundary_points(
        (0.0, 0.0), 1.0, jnp.asarray([0.0, 1.5], dtype=jnp.float64)
    )
    z0 = jnp.zeros((0,), dtype=jnp.float64)
    val = lift.evaluate(pts, z0, {"dirichlet_fn": lambda x: x[..., 0] + 2.0})
    assert jnp.max(jnp.abs(val - (pts[..., 0] + 2.0))) < 1e-14


# ---------------------------------------------------------------------------
# 6. TraceExtensionLiftAdapter tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider_kind",
    ["transfinite", "elliptic", "partition_of_unity", "closest_point", "discrete"],
)
def test_trace_extension_lift_adapter_exact_right_inverse_and_traces(
    provider_kind: str,
) -> None:
    prepared, b_coords, field_basis_fn, gate_fn = _build_polynomial_trace_extension(
        provider_kind
    )
    e_basis = jnp.asarray(
        [
            [1.0, 0.0],
            [0.5, 1.0],
            [-0.2, 0.4],
            [0.3, -0.7],
            [0.8, 0.2],
        ],
        dtype=jnp.float64,
    )
    lift = TraceExtensionLiftAdapter(
        prepared,
        e_basis,
        field_basis_fn=field_basis_fn,
        gate_fn=gate_fn,
        spatial_dim=2,
        gate_vanishing_order=1,
    )
    validate(lift)
    assert lift.spatial_dim == 2
    assert lift.num_unknowns == 2

    # Exact trace recovery on boundary nodes: basis(x_b) == E_basis and L_0(x_b) == g!
    assert jnp.max(jnp.abs(lift.basis(b_coords) - e_basis)) < 1e-12

    g = jnp.asarray([1.1, -0.4, 0.7, 2.3, -1.5], dtype=jnp.float64)
    z = jnp.asarray([0.6, -0.9], dtype=jnp.float64)
    v = jnp.asarray([5.0, -3.0, 2.0, 4.0, -1.0], dtype=jnp.float64)
    comp = lift.completed_value(b_coords, z, v, {"trace_data": g})
    expected = g + e_basis @ z
    assert jnp.max(jnp.abs(comp - expected)) < 1e-12
    assert jnp.max(jnp.abs(lift.gate(b_coords))) < 1e-14

    # Batched trace_data + batched z
    g_batch = jnp.stack((g, -0.5 * g), axis=0)
    z_batch = jnp.stack((z, 2.0 * z), axis=0)
    batched_val = lift.evaluate(b_coords, z_batch, {"trace_data": g_batch})
    assert batched_val.shape == (2, 5)
    assert jnp.max(jnp.abs(batched_val[0] - expected)) < 1e-12
    assert jnp.max(jnp.abs(batched_val[1] - (-0.5 * g + e_basis @ (2.0 * z)))) < 1e-12

    # AD basis_traces matches jax.jacfwd
    interior = jnp.asarray([[0.2, -0.3], [-0.4, 0.1]], dtype=jnp.float64)
    arb_normals = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    traces = lift.basis_traces(interior, arb_normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(lift.basis, interior, arb_normals, 2)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(traces[kind] - ref[kind])) < 1e-12

    # m == 0 bypass
    empty_basis = jnp.zeros((5, 0), dtype=jnp.float64)
    zero_adapter = TraceExtensionLiftAdapter(
        prepared,
        empty_basis,
        field_basis_fn=field_basis_fn,
        gate_fn=gate_fn,
        spatial_dim=2,
    )
    assert zero_adapter.num_unknowns == 0
    z_empty = jnp.zeros((0,), dtype=jnp.float64)
    assert (
        jnp.max(jnp.abs(zero_adapter.evaluate(b_coords, z_empty, {"trace_data": g}) - g))
        < 1e-12
    )


# ---------------------------------------------------------------------------
# 7. SpaceTimeIncrementalLift tests
# ---------------------------------------------------------------------------


def test_spacetime_incremental_lift_1d_kdv_initial_boundary_and_traces() -> None:
    spatial = EndpointHermiteLift(
        0.0, 2.0, order=3, left_order=2, right_order=2, unknown_jets=(("left", 1),)
    )
    t0, t1 = 0.5, 2.5
    st_lift = SpaceTimeIncrementalLift(spatial, t0=t0, t1=t1, num_time_modes=4)
    validate(st_lift)
    assert st_lift.space_dim == 1
    assert st_lift.spatial_dim == 2
    assert st_lift.num_unknowns == spatial.num_unknowns * 4
    assert st_lift.gate_vanishing_order == 1

    # Exact initial condition u(x, t_0) = u_0(x) for ANY z and ANY v_theta!
    def _u0(x: Array, /) -> Array:
        return jnp.sin(jnp.pi * x[..., 0] / 2.0) + 0.5 * x[..., 0]

    def _bdata_fn(t: Array, /) -> dict[str, Array]:
        dt = t - jnp.asarray(t0, dtype=t.dtype)
        return {
            "left_0": jnp.asarray(0.0, dtype=t.dtype) + 0.4 * dt * dt,
            "right_0": jnp.asarray(1.0, dtype=t.dtype) + jnp.sin(dt),
            # Compatible with u0'(2) = (pi/2) cos(pi) + 0.5 = 0.5 - pi/2 at t = t0.
            "right_1": jnp.asarray(0.5 - 0.5 * jnp.pi, dtype=t.dtype) + 0.3 * dt,
        }

    bdata = {"initial_fn": _u0, "boundary_data_fn": _bdata_fn}
    z = jnp.asarray([0.3, -0.7, 0.2, 0.9], dtype=jnp.float64)

    xs = jnp.linspace(0.0, 2.0, 15, dtype=jnp.float64)
    t0_coords = jnp.stack((xs, jnp.full_like(xs, t0)), axis=-1)
    v_vals = jnp.cos(3.0 * xs) + 2.0
    u_t0 = st_lift.completed_value(t0_coords, z, v_vals, bdata)
    assert jnp.max(jnp.abs(u_t0 - _u0(xs[:, None]))) < 1e-14
    assert jnp.max(jnp.abs(st_lift.gate(t0_coords))) < 1e-15
    assert jnp.max(jnp.abs(st_lift.basis(t0_coords))) < 1e-15

    # Exact lateral boundary conditions at x = 0 and x = 2 for all t ∈ [t_0, t_1]!
    ts = jnp.linspace(t0, t1, 9, dtype=jnp.float64)
    left_coords = jnp.stack((jnp.zeros_like(ts), ts), axis=-1)
    right_coords = jnp.stack((jnp.full_like(ts, 2.0), ts), axis=-1)
    v_lat = jnp.sin(2.0 * ts) - 1.5
    u_left = st_lift.completed_value(left_coords, z, v_lat, bdata)
    u_right = st_lift.completed_value(right_coords, z, v_lat, bdata)
    expected_left = jax.vmap(lambda ti: _bdata_fn(ti)["left_0"])(ts)
    expected_right = jax.vmap(lambda ti: _bdata_fn(ti)["right_0"])(ts)
    expected_right_1 = jax.vmap(lambda ti: _bdata_fn(ti)["right_1"])(ts)
    assert jnp.max(jnp.abs(u_left - expected_left)) < 1e-13
    assert jnp.max(jnp.abs(u_right - expected_right)) < 1e-13

    def _u_completed_pt(xt: Array, /) -> Array:
        v_pt = jnp.sin(2.0 * xt[1]) - 1.5 + 0.25 * xt[0] * xt[0]
        return st_lift.completed_value(xt, z, v_pt, bdata)

    ux_right = jax.vmap(
        lambda pt: jax.jvp(
            _u_completed_pt,
            (pt,),
            (jnp.asarray([1.0, 0.0], dtype=jnp.float64),),
        )[1]
    )(right_coords)
    assert jnp.max(jnp.abs(ux_right - expected_right_1)) < 1e-13
    assert jnp.max(jnp.abs(st_lift.gate(left_coords))) < 1e-15
    assert jnp.max(jnp.abs(st_lift.gate(right_coords))) < 1e-15

    # Closed-form basis_traces match jax.jacfwd for all 7 trace kinds (including mixed n_x, n_t)!
    sample_coords = jnp.asarray([[0.4, 0.9], [1.3, 2.1], [0.0, 1.7]], dtype=jnp.float64)
    sample_normals = jnp.asarray([[-1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=jnp.float64)
    closed = st_lift.basis_traces(sample_coords, sample_normals, _ALL_TRACE_KINDS)
    ref = _jacfwd_reference_traces(st_lift.basis, sample_coords, sample_normals, 2)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(closed[kind] - ref[kind])) < 1e-12


def test_spacetime_incremental_lift_2d_disk_jit_and_zero_unknowns() -> None:
    disk = HarmonicDiskLift(center=(0.0, 0.0), radius=1.2, max_mode=2)
    st_lift = SpaceTimeIncrementalLift(disk, t0=0.0, t1=1.0, num_time_modes=3)
    assert st_lift.spatial_dim == 3
    assert st_lift.num_unknowns == disk.num_unknowns * 3

    # Verify closed-form basis_traces match jax.jacfwd in 2D+1D space-time under jax.jit!
    coords = jnp.asarray(
        [[0.3, -0.4, 0.25], [-0.5, 0.2, 0.8], [0.0, 0.0, 0.6]],
        dtype=jnp.float64,
    )
    normals = jnp.asarray(
        [[0.6, -0.8, 0.0], [0.3, 0.4, 0.8660254037844386], [0.0, 0.0, 1.0]],
        dtype=jnp.float64,
    )
    closed = jax.jit(lambda c, n: st_lift.basis_traces(c, n, _ALL_TRACE_KINDS))(
        coords, normals
    )
    ref = _jacfwd_reference_traces(st_lift.basis, coords, normals, 3)
    for kind in _ALL_TRACE_KINDS:
        assert jnp.max(jnp.abs(closed[kind] - ref[kind])) < 1e-12

    # Zero-unknown spatial lift composes cleanly with m == 0.
    zero_disk = HarmonicDiskLift(radius=1.2, max_mode=1, selected_modes=())
    zero_st = SpaceTimeIncrementalLift(zero_disk, t0=0.0, t1=2.0, num_time_modes=3)
    assert zero_st.num_unknowns == 0
    z0 = jnp.zeros((2, 0), dtype=jnp.float64)
    val = zero_st.evaluate(
        coords,
        z0,
        {
            "initial_fn": lambda x: x[..., 0] + 2.0 * x[..., 1],
            "spatial_boundary_data": {
                "dirichlet_fourier": jnp.asarray(
                    [[0.5, 0.2, -0.1], [1.0, -0.3, 0.4]], dtype=jnp.float64
                )
            },
        },
    )
    assert val.shape == (2, 3)
    # At t = t_0 = 0.0, increment vanishes identically!
    t0_pts = jnp.asarray([[0.3, -0.4, 0.0], [-0.5, 0.2, 0.0]], dtype=jnp.float64)
    val_t0 = zero_st.evaluate(
        t0_pts,
        z0,
        {
            "initial_fn": lambda x: x[..., 0] + 2.0 * x[..., 1],
            "spatial_boundary_data": {
                "dirichlet_fourier": jnp.asarray(
                    [[0.5, 0.2, -0.1], [1.0, -0.3, 0.4]], dtype=jnp.float64
                )
            },
        },
    )
    expected_u0 = t0_pts[..., 0] + 2.0 * t0_pts[..., 1]
    assert jnp.max(jnp.abs(val_t0[0] - expected_u0)) < 1e-14
    assert jnp.max(jnp.abs(val_t0[1] - expected_u0)) < 1e-14


def test_spacetime_incremental_lift_with_coons_and_delta_particular_fn() -> None:
    coons = TransfiniteCoonsLift(
        origin=(0.0, 0.0),
        edge_u=(1.5, 0.2),
        edge_v=(0.3, 1.0),
        unknown_edges=("east",),
        edge_modes=2,
    )
    st = SpaceTimeIncrementalLift(coons, t0=1.0, t1=3.0, num_time_modes=3)
    assert st.spatial_dim == 3
    assert st.num_unknowns == 6

    def _u0(x: Array, /) -> Array:
        return x[..., 0] * x[..., 0] - x[..., 1]

    def _delta(xt: Array, /) -> Array:
        return jnp.sin(xt[..., 2]) * (xt[..., 0] + xt[..., 1])

    bdata = {"initial_fn": _u0, "delta_particular_fn": _delta}
    z = jnp.linspace(-0.3, 0.4, 6, dtype=jnp.float64)
    xy = coons.physical_coords(
        jnp.asarray([0.2, 0.6, 0.9], dtype=jnp.float64),
        jnp.asarray([0.3, 0.5, 0.8], dtype=jnp.float64),
    )
    t0_coords = jnp.concatenate((xy, jnp.full((3, 1), 1.0, dtype=jnp.float64)), axis=-1)
    v = jnp.asarray([4.0, -2.0, 7.0], dtype=jnp.float64)
    # ΔL_0(x, t_0) = 0 identically, so u(x, t_0) == u_0(x) to machine precision.
    u_t0 = st.completed_value(t0_coords, z, v, bdata)
    assert jnp.max(jnp.abs(u_t0 - _u0(xy))) < 1e-14


def test_lift_input_validation_and_public_exports() -> None:
    import phydrax.geometry as geom

    for symbol in (
        "AbstractAffineTraceLift",
        "CauchyTraceLift",
        "CornerCompatibilityReport",
        "EndpointHermiteLift",
        "HarmonicBallLift",
        "HarmonicDiskLift",
        "PointDim",
        "SpaceTimeIncrementalLift",
        "SpatialDim",
        "TimeModeDim",
        "TraceExtensionLiftAdapter",
        "TransfiniteCoonsLift",
        "UnknownDim",
    ):
        assert hasattr(geom, symbol)

    with pytest.raises(ValueError, match="gate_order"):
        HarmonicDiskLift(gate_order=3)  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="order"):
        EndpointHermiteLift(0.0, 1.0, order=5)  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="t1 > t0"):
        SpaceTimeIncrementalLift(HarmonicDiskLift(max_mode=1), t0=2.0, t1=1.0)

    with pytest.raises(TypeError):
        SpaceTimeIncrementalLift("not-a-lift")  # ty: ignore[invalid-argument-type]

    disk = HarmonicDiskLift(max_mode=1)
    with pytest.raises(ValueError, match="trace_kinds"):
        disk.basis_traces(
            jnp.asarray([[0.5, 0.0]], dtype=jnp.float64),
            jnp.asarray([[1.0, 0.0]], dtype=jnp.float64),
            ("invalid_trace",),
        )


@pytest.mark.parametrize(
    "import_stmt",
    [
        "from phydrax.geometry import HarmonicDiskLift, TraceExtensionLiftAdapter",
        "from phydrax.geometry import TraceExtensionLiftAdapter, HarmonicDiskLift",
    ],
    ids=["disk-then-adapter", "adapter-then-disk"],
)
def test_fresh_subprocess_import_has_no_circular_import(import_stmt: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", import_stmt],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_coons_omitted_unknown_edge_and_compatibility_validation() -> None:
    lift = TransfiniteCoonsLift(
        x_bounds=(0.0, 2.0),
        y_bounds=(0.0, 1.0),
        unknown_edges=("east",),
        edge_modes=2,
    )

    def _west(eta: Array, /) -> Array:
        return 1.0 + 2.0 * eta

    def _south(xi: Array, /) -> Array:
        return 1.0 + 3.0 * xi

    def _north(xi: Array, /) -> Array:
        return 3.0 + 5.0 * xi

    # Omit the unknown "east" edge: chord connects south(1)=4.0 to north(1)=8.0.
    omitted_data = {"west": _west, "south": _south, "north": _north}
    report = lift.audit_corner_compatibility(omitted_data)
    assert bool(report.compatible)
    assert float(report.corner_jump_defect) < 1e-14

    s = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64)
    west_pts = lift.physical_coords(jnp.zeros_like(s), s)
    south_pts = lift.physical_coords(s, jnp.zeros_like(s))
    north_pts = lift.physical_coords(s, jnp.ones_like(s))
    east_pts = lift.physical_coords(jnp.ones_like(s), s)
    assert jnp.max(jnp.abs(lift.particular(west_pts, omitted_data) - _west(s))) < 1e-14
    assert jnp.max(jnp.abs(lift.particular(south_pts, omitted_data) - _south(s))) < 1e-14
    assert jnp.max(jnp.abs(lift.particular(north_pts, omitted_data) - _north(s))) < 1e-14
    assert (
        jnp.max(jnp.abs(lift.particular(east_pts, omitted_data) - (4.0 + 4.0 * s)))
        < 1e-14
    )

    # M3: audit_corner_compatibility enforces callable and conflict validation like particular().
    with pytest.raises(TypeError, match="callable"):
        lift.audit_corner_compatibility({"particular_fn": 123})
    with pytest.raises(ValueError, match="both particular_fn"):
        lift.audit_corner_compatibility({"particular_fn": _west, "west": _west})


@pytest.mark.parametrize(
    "compensate", [True, False], ids=["compensated", "uncompensated"]
)
def test_cauchy_trace_lift_basis_shape_refusal_and_equivalence(
    compensate: bool,
) -> None:
    def _disk_psi(coords: Array, /) -> Array:
        return (
            coords[..., 0] * coords[..., 0]
            + coords[..., 1] * coords[..., 1]
            - jnp.asarray(1.0, dtype=coords.dtype)
        ) * jnp.asarray(0.5, dtype=coords.dtype)

    def _good_basis(coords: Array, /) -> Array:
        return jnp.stack((jnp.ones_like(coords[..., 0]), coords[..., 0]), axis=-1)

    def _bad_basis(coords: Array, /) -> Array:
        return jnp.ones((*coords.shape[:-1], 5), dtype=coords.dtype)

    pts = jnp.asarray([[0.2, -0.3], [0.5, 0.4]], dtype=jnp.float64)

    bad_d = CauchyTraceLift(
        2,
        _disk_psi,
        dirichlet_basis_fn=_bad_basis,
        num_dirichlet_unknowns=2,
        compensate_dirichlet_normal_derivative=compensate,
    )
    with pytest.raises(ValueError, match="dirichlet_basis_fn must return shape"):
        bad_d.basis(pts)

    bad_n = CauchyTraceLift(
        2,
        _disk_psi,
        neumann_basis_fn=_bad_basis,
        num_neumann_unknowns=2,
        compensate_dirichlet_normal_derivative=compensate,
    )
    with pytest.raises(ValueError, match="neumann_basis_fn must return shape"):
        bad_n.basis(pts)

    both = CauchyTraceLift(
        2,
        _disk_psi,
        dirichlet_basis_fn=_good_basis,
        num_dirichlet_unknowns=2,
        neumann_basis_fn=_good_basis,
        num_neumann_unknowns=2,
        compensate_dirichlet_normal_derivative=compensate,
    )
    dir_only = CauchyTraceLift(
        2,
        _disk_psi,
        dirichlet_basis_fn=_good_basis,
        num_dirichlet_unknowns=2,
        compensate_dirichlet_normal_derivative=compensate,
    )
    neu_only = CauchyTraceLift(
        2,
        _disk_psi,
        neumann_basis_fn=_good_basis,
        num_neumann_unknowns=2,
        compensate_dirichlet_normal_derivative=compensate,
    )
    out = both.basis(pts)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out[:, :2], dir_only.basis(pts), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(out[:, 2:], neu_only.basis(pts), rtol=1e-14, atol=1e-14)

    # H4: distinct basis callables produce distinct lift_id values.
    lift_a = CauchyTraceLift(
        2,
        _disk_psi,
        dirichlet_basis_fn=HarmonicDiskLift(radius=1.0, max_mode=1).basis,
        num_dirichlet_unknowns=3,
    )
    lift_b = CauchyTraceLift(
        2,
        _disk_psi,
        dirichlet_basis_fn=HarmonicDiskLift(radius=2.0, max_mode=1).basis,
        num_dirichlet_unknowns=3,
    )
    assert lift_a.lift_id != lift_b.lift_id


def test_trace_extension_adapter_identity_and_hermite_and_spacetime_validation() -> None:
    prepared, _, field_basis_fn, gate_fn = _build_polynomial_trace_extension("discrete")
    e_basis = jnp.eye(5, 2, dtype=jnp.float64)

    def _alt_gate_fn(coords: Array, /) -> Array:
        return jnp.asarray(2.0, dtype=coords.dtype) * gate_fn(coords)

    adapter_a = TraceExtensionLiftAdapter(
        prepared, e_basis, field_basis_fn=field_basis_fn, gate_fn=gate_fn, spatial_dim=2
    )
    adapter_b = TraceExtensionLiftAdapter(
        prepared,
        e_basis,
        field_basis_fn=field_basis_fn,
        gate_fn=_alt_gate_fn,
        spatial_dim=2,
    )
    assert adapter_a.lift_id != adapter_b.lift_id

    # M3: EndpointHermiteLift rejects conflicting particular_fn + jet keys and ignores tuple aliases.
    hermite = EndpointHermiteLift(0.0, 1.0, order=2)
    pts_1d = jnp.asarray([[0.0], [0.5], [1.0]], dtype=jnp.float64)

    def _p_fn(x: Array, /) -> Array:
        return x[..., 0]

    with pytest.raises(ValueError, match="both particular_fn"):
        hermite.particular(pts_1d, {"particular_fn": _p_fn, "left_0": 1.0})
    # Tuple key ("left", 0) is not a canonical alias (canonical string key is "left_0").
    tuple_only = hermite.particular(pts_1d, {("left", 0): 5.0})  # ty: ignore[invalid-argument-type]
    assert float(jnp.max(jnp.abs(tuple_only))) == 0.0

    # M5: SpaceTimeIncrementalLift.temporal_coord / temporal_basis reject integer dtypes.
    st = SpaceTimeIncrementalLift(hermite, t0=0.0, t1=2.0, num_time_modes=3)
    with pytest.raises(TypeError, match="floating dtype"):
        st.temporal_coord(jnp.asarray([0, 1], dtype=jnp.int32))
    with pytest.raises(TypeError, match="floating dtype"):
        st.temporal_basis(jnp.asarray([0, 1], dtype=jnp.int32))
