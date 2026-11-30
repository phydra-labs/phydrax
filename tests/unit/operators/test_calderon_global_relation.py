#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the Calderón BEM arbitrary-geometry Global Relation bridge."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import GeometryDomain
from phydrax.enforcement import (
    complete_global_relation_batch,
    ConditionEvaluationContext,
    GlobalRelationCompletion,
    GlobalRelationSolverConfig,
    PreparedGlobalRelation,
    solve_global_relation,
)
from phydrax.geometry import (
    AbstractAffineTraceLift,
    CauchyTraceLift,
    HarmonicBallLift,
    HarmonicDiskLift,
    MeshRegion,
    Rectangle,
)
from phydrax.operators.integral.layer_potential import (
    audit_calderon_bridge,
    CalderonBoundaryPartition,
    CalderonBridgeEvidence,
    CalderonGlobalRelationPlan,
    CalderonKernelFamily,
    ClosedPolygonalCurve2D,
    ClosedScalarCalderon3D,
    LaplaceSingleLayerDP0GalerkinPolicy3D,
    prepare_calderon_global_relation,
    prepare_closed_scalar_calderon_3d,
    prepare_scalar_laplace_galerkin_2d,
    ScalarKernelFamily3D,
    ScalarLaplaceGalerkin2D,
    ScalarLaplaceGalerkinPolicy2D,
)


# ---------------------------------------------------------------------------
# Geometry & Quadrature Helpers
# ---------------------------------------------------------------------------


def _subdivide_polygon(
    corners: list[tuple[float, float]],
    per_edge: int,
) -> np.ndarray:
    points: list[np.ndarray] = []
    count = len(corners)
    for idx in range(count):
        start = np.asarray(corners[idx], dtype=np.float64)
        stop = np.asarray(corners[(idx + 1) % count], dtype=np.float64)
        for step in range(per_edge):
            points.append(start + (step / per_edge) * (stop - start))
    return np.asarray(points, dtype=np.float64)


def _gl_box_2d(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    nx: int,
    ny: int,
) -> tuple[np.ndarray, np.ndarray]:
    tx, wx = np.polynomial.legendre.leggauss(nx)
    ty, wy = np.polynomial.legendre.leggauss(ny)
    x = 0.5 * (x1 - x0) * tx + 0.5 * (x1 + x0)
    wx_scaled = 0.5 * (x1 - x0) * wx
    y = 0.5 * (y1 - y0) * ty + 0.5 * (y1 + y0)
    wy_scaled = 0.5 * (y1 - y0) * wy
    xx, yy = np.meshgrid(x, y, indexing="ij")
    weights = wx_scaled[:, None] * wy_scaled[None, :]
    coords = np.stack((xx.ravel(), yy.ravel()), axis=-1).astype(np.float64)
    return coords, weights.ravel().astype(np.float64)


def _gl_boxes_2d(
    boxes: list[tuple[float, float, float, float]],
    n_per_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    coords_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    for box in boxes:
        c, w = _gl_box_2d(*box, n_per_axis, n_per_axis)
        coords_list.append(c)
        weights_list.append(w)
    return np.concatenate(coords_list, axis=0), np.concatenate(weights_list, axis=0)


def _l_shape_vertices(per_edge: int) -> np.ndarray:
    corners = [
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 1.0),
        (1.0, 1.0),
        (1.0, 2.0),
        (0.0, 2.0),
    ]
    return _subdivide_polygon(corners, per_edge)


def _l_shape_volume_quadrature(n_per_axis: int = 8) -> tuple[np.ndarray, np.ndarray]:
    return _gl_boxes_2d(
        [
            (0.0, 1.0, 0.0, 1.0),
            (1.0, 2.0, 0.0, 1.0),
            (0.0, 1.0, 1.0, 2.0),
        ],
        n_per_axis,
    )


def _square_ccw(half: float, per_edge: int) -> np.ndarray:
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    return _subdivide_polygon(corners, per_edge)


def _annulus_volume_quadrature(
    outer_half: float,
    inner_half: float,
    n_per_axis: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    xs = [(-outer_half, -inner_half), (-inner_half, inner_half), (inner_half, outer_half)]
    ys = [(-outer_half, -inner_half), (-inner_half, inner_half), (inner_half, outer_half)]
    boxes = [
        (x0, x1, y0, y1)
        for ix, (x0, x1) in enumerate(xs)
        for iy, (y0, y1) in enumerate(ys)
        if not (ix == 1 and iy == 1)
    ]
    return _gl_boxes_2d(boxes, n_per_axis)


def _cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _cube_volume_quadrature(n_per_axis: int = 6) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.legendre.leggauss(n_per_axis)
    xx, yy, zz = np.meshgrid(t, t, t, indexing="ij")
    coords = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=-1).astype(np.float64)
    weights = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    return coords, weights.astype(np.float64)


@cache
def _cached_l_shape_galerkin(per_edge: int) -> ScalarLaplaceGalerkin2D:
    curve = ClosedPolygonalCurve2D(
        _l_shape_vertices(per_edge), source_id=f"l-shape-{per_edge}"
    )
    return prepare_scalar_laplace_galerkin_2d(curve)


@cache
def _cached_cube_calderon_3d(kappa: float) -> ClosedScalarCalderon3D:
    verts, faces = _cube_mesh()
    region = MeshRegion(jnp.asarray(verts), jnp.asarray(faces, dtype=jnp.int32))
    kernel = (
        ScalarKernelFamily3D.laplace()
        if kappa == 0.0
        else ScalarKernelFamily3D.modified_helmholtz(kappa)
    )
    policy = LaplaceSingleLayerDP0GalerkinPolicy3D(
        regular_order=3,
        singular_order=3,
        near_order=3,
        near_ratio=1.0,
        absolute_tolerance=5.0e-2,
        relative_tolerance=5.0e-2,
        target_block_size=4,
        source_block_size=4,
    )
    return prepare_closed_scalar_calderon_3d(region, kernel=kernel, policy=policy)


# ---------------------------------------------------------------------------
# Custom Annulus Lift (includes log(r) harmonic mode singular inside the hole)
# ---------------------------------------------------------------------------


@final
class _LShapeHarmonicLift(AbstractAffineTraceLift):
    """Harmonic linear lift with an order-2 polynomial gate vanishing on all 6 L-shape edges."""

    spatial_dim: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.spatial_dim = 2
        self.num_unknowns = 3
        self.gate_vanishing_order = 2
        self.lift_id = "test-l-shape-harmonic-lift"

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        fn = boundary_data.get("particular_fn")
        if callable(fn):
            return jnp.asarray(fn(coords), dtype=coords.dtype)
        return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)

    def basis(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        c = jnp.asarray(0.75, dtype=coords.dtype)
        inv_r = jnp.asarray(0.5, dtype=coords.dtype)
        return jnp.stack((jnp.ones_like(x), (x - c) * inv_r, (y - c) * inv_r), axis=-1)

    def gate(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        one = jnp.asarray(1.0, dtype=coords.dtype)
        two = jnp.asarray(2.0, dtype=coords.dtype)
        raw = x * y * (two - x) * (two - y) * (x - one) * (y - one)
        return raw * raw


@final
class _AnnulusLogHarmonicLift(AbstractAffineTraceLift):
    """Affine trace lift on a 2D square annulus with basis ``[1, log(r), x, y]``."""

    outer_half: float = eqx.field(static=True)
    inner_half: float = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        outer_half: float = 2.0,
        inner_half: float = 0.5,
    ) -> None:
        self.outer_half = outer_half
        self.inner_half = inner_half
        self.spatial_dim = 2
        self.num_unknowns = 4
        self.gate_vanishing_order = 2
        self.lift_id = f"test-annulus-log-harmonic-lift-{outer_half:.6g}-{inner_half:.6g}"

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        fn = boundary_data.get("particular_fn")
        if callable(fn):
            return jnp.asarray(fn(coords), dtype=coords.dtype)
        return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)

    def basis(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        r_sq = x * x + y * y
        log_r = jnp.asarray(0.5, dtype=coords.dtype) * jnp.log(r_sq)
        ones = jnp.ones_like(x)
        return jnp.stack((ones, log_r, x, y), axis=-1)

    def gate(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        o2 = jnp.asarray(self.outer_half * self.outer_half, dtype=coords.dtype)
        i2 = jnp.asarray(self.inner_half * self.inner_half, dtype=coords.dtype)
        raw = (x * x - o2) * (y * y - o2) * (x * x - i2) * (y * y - i2)
        return raw * raw


def _l_shape_mixed_partition(per_edge: int) -> CalderonBoundaryPartition:
    """Dirichlet on edges 0, 1, 5 (y=0, x=2, x=0); Neumann on edges 2, 3, 4 (reentrant + top)."""
    n_total = 6 * per_edge
    # Panels on edges 0, 1, 5 have prescribed Dirichlet and auxiliary Neumann.
    dir_panels = list(range(0, 2 * per_edge)) + list(range(5 * per_edge, 6 * per_edge))
    neu_panels = list(range(2 * per_edge, 5 * per_edge))
    # Vertices strictly inside the Neumann edges 2, 3, 4 are encoded unknown Dirichlet.
    enc_verts = list(range(2 * per_edge + 1, 5 * per_edge))
    pre_verts = [v for v in range(n_total) if v not in enc_verts]
    return CalderonBoundaryPartition(
        n_total,
        n_total,
        prescribed_dirichlet=pre_verts,
        unknown_encoded_dirichlet=enc_verts,
        prescribed_neumann=neu_panels,
        unknown_auxiliary_neumann=dir_panels,
    )


# ---------------------------------------------------------------------------
# Test 1: 2D Non-Convex L-Shaped Polygon (Harmonic, Nonlinear Poisson, IFT)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_l_shape_polygon_harmonic_audit_and_exact_recovery() -> None:
    per_edge = 5
    galerkin = _cached_l_shape_galerkin(per_edge)
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=8)
    partition = _l_shape_mixed_partition(per_edge)
    lift = HarmonicDiskLift(center=(0.75, 0.75), radius=2.0, max_mode=1)

    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=True,
        verify_gate=False,
    )
    evidence = audit_calderon_bridge(plan, tolerance=1e-10)
    assert isinstance(evidence, CalderonBridgeEvidence)
    assert evidence.geometry_kind == "polygon-2d"
    assert evidence.kernel_family == "laplace"
    assert evidence.panel_count == 6 * per_edge
    assert evidence.boundary_dofs == 12 * per_edge
    assert bool(evidence.identity_certified)
    assert not evidence.gate_certified
    assert evidence.gate_defect > 0.1
    assert float(evidence.constant_harmonic_defect) < 1e-10
    assert float(evidence.linear_harmonic_defect) < 1e-10

    prepared = prepare_calderon_global_relation(plan)
    assert isinstance(prepared, PreparedGlobalRelation)
    assert prepared.num_unknowns == 3
    assert prepared.num_aux == 3 * per_edge
    assert prepared.num_reduced == 3 * per_edge
    assert prepared.rank_K == 3

    # Exact linear harmonic field: u(x, y) = 0.7 + 1.2*(x-0.75)/2 - 0.9*(y-0.75)/2
    z_exact = jnp.asarray([0.7, 1.2, -0.9], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _dn_exact(pts: Array, normals: Array) -> Array:
        del pts
        return (
            jnp.asarray(0.6, dtype=jnp.float64) * normals[:, 0]
            - jnp.asarray(0.45, dtype=jnp.float64) * normals[:, 1]
        )

    bd: dict[str, Any] = {
        "prescribed_dirichlet": _u_exact,
        "prescribed_neumann": _dn_exact,
    }
    report = prepared.audit_exact_solution(
        _u_exact,
        None,
        bd,
        z_exact=z_exact,
        tolerance=1e-9,
    )
    assert bool(report.certified)
    assert float(report.z_error) < 1e-10
    assert float(report.relative_residual) < 1e-10


@pytest.mark.strict_jax
def test_l_shape_nonlinear_poisson_completion_and_ift_gradients() -> None:
    per_edge = 5
    galerkin = _cached_l_shape_galerkin(per_edge)
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=8)
    partition = _l_shape_mixed_partition(per_edge)
    lift = _LShapeHarmonicLift()

    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=False,
    )
    ev_gate = audit_calderon_bridge(plan, tolerance=1e-10)
    assert bool(ev_gate.identity_certified)
    assert ev_gate.gate_certified
    assert ev_gate.gate_defect < 1e-12

    prepared = prepare_calderon_global_relation(plan)

    # Nonlinear PDE: -Delta u + 0.5 u^3 - F(x) = 0 on L-shaped polygon!
    # Manufactured solution with exact P1/DP0 trace AND active cubic nonlinearity.
    z_exact = jnp.asarray([0.4, 0.8, -0.6], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _nonlinear(u: Array, pts: Array) -> Array:
        u_ref = _u_exact(pts)
        forcing = jnp.asarray(0.5, dtype=jnp.float64) * u_ref**3
        return jnp.asarray(0.5, dtype=jnp.float64) * u**3 - forcing

    verts_pre = jnp.asarray(
        np.asarray(galerkin.curve.vertices)[list(partition.prescribed_dirichlet)],
        dtype=jnp.float64,
    )
    normals_pre = jnp.asarray(
        np.asarray(galerkin.curve.normals)[list(partition.prescribed_neumann)],
        dtype=jnp.float64,
    )
    g_pre_exact = _u_exact(verts_pre)
    h_pre_exact = (
        jnp.asarray(0.4, dtype=jnp.float64) * normals_pre[:, 0]
        - jnp.asarray(0.3, dtype=jnp.float64) * normals_pre[:, 1]
    )
    bd_exact: dict[str, Any] = {
        "prescribed_dirichlet": g_pre_exact,
        "prescribed_neumann": h_pre_exact,
    }
    report = prepared.audit_exact_solution(
        _u_exact,
        _nonlinear,
        bd_exact,
        z_exact=z_exact,
        tolerance=1e-9,
    )
    assert bool(report.certified)
    assert float(report.z_error) < 1e-10
    assert float(report.nonlinear_moment_norm) < 1e-10

    # Active Newton potential test: u_pois = u_exact + 0.2*(x^2 + y^2), -Delta u = -0.8.
    def _u_poisson(pts: Array) -> Array:
        return _u_exact(pts) + jnp.asarray(0.2, dtype=jnp.float64) * (
            pts[:, 0] ** 2 + pts[:, 1] ** 2
        )

    def _nl_poisson(u: Array, pts: Array) -> Array:
        u_ref = _u_poisson(pts)
        forcing = (
            jnp.asarray(-0.8, dtype=jnp.float64)
            + jnp.asarray(0.5, dtype=jnp.float64) * u_ref**3
        )
        return jnp.asarray(0.5, dtype=jnp.float64) * u**3 - forcing

    def _dn_poisson(pts: Array, normals: Array) -> Array:
        gx = (
            jnp.asarray(0.4, dtype=jnp.float64)
            + jnp.asarray(0.4, dtype=jnp.float64) * pts[:, 0]
        )
        gy = (
            jnp.asarray(-0.3, dtype=jnp.float64)
            + jnp.asarray(0.4, dtype=jnp.float64) * pts[:, 1]
        )
        return gx * normals[:, 0] + gy * normals[:, 1]

    # Build refined L-shape and verify active Newton volume moment accurately solves!
    plan_pois = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=_cached_l_shape_galerkin(8),
        partition=_l_shape_mixed_partition(8),
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=False,
    )
    prep_pois = prepare_calderon_global_relation(plan_pois)
    sol_pois = solve_global_relation(
        prep_pois,
        jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64),
        _nl_poisson,
        {
            "prescribed_dirichlet": _u_poisson,
            "prescribed_neumann": _dn_poisson,
            "particular_fn": lambda pts: (
                jnp.asarray(0.2, dtype=jnp.float64)
                * (pts[..., 0] ** 2 + pts[..., 1] ** 2)
            ),
        },
    )
    assert bool(sol_pois.evidence.converged)
    assert float(jnp.linalg.norm(sol_pois.z - z_exact)) < 5e-3

    # Exact IFT sensitivity: jax.grad vs central finite differences wrt BOTH
    # prescribed boundary data AND interior gated field v_vol (valid since gate vanishes on dOmega)!
    cfg = GlobalRelationSolverConfig(residual_tolerance=1e-14, step_tolerance=1e-15)
    v_probe = jnp.asarray(
        0.05 * np.sin(vol_coords[:, 0]) * np.cos(vol_coords[:, 1]),
        dtype=jnp.float64,
    )

    def _loss(d_scale: Array, v_scale: Array) -> Array:
        sol = solve_global_relation(
            prepared,
            v_scale * v_probe,
            _nonlinear,
            {
                "prescribed_dirichlet": d_scale * g_pre_exact,
                "prescribed_neumann": h_pre_exact,
            },
            config=cfg,
        )
        return jnp.sum(sol.z * sol.z)

    d0 = jnp.asarray(1.05, dtype=jnp.float64)
    v0 = jnp.asarray(0.6, dtype=jnp.float64)
    grad_d, grad_v = jax.grad(_loss, argnums=(0, 1))(d0, v0)
    eps = 1e-6
    fd_d = (_loss(d0 + eps, v0) - _loss(d0 - eps, v0)) / (2.0 * eps)
    fd_v = (_loss(d0, v0 + eps) - _loss(d0, v0 - eps)) / (2.0 * eps)
    assert abs(float(grad_d - fd_d)) < 1e-6 * max(1.0, abs(float(fd_d)))
    assert abs(float(grad_v - fd_v)) < 1e-6 * max(1.0, abs(float(fd_v)))


@pytest.mark.strict_jax
def test_l_shape_cauchy_trace_lift_compatibility() -> None:
    """Verify CauchyTraceLift encodes unknown Neumann flux and recovers harmonic modes on L-shape."""
    per_edge = 6
    galerkin = _cached_l_shape_galerkin(per_edge)
    n_total = 6 * per_edge
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=6)

    # Pure Dirichlet BVP: prescribed gamma_0 on all vertices, encoded gamma_1 on all panels.
    partition = CalderonBoundaryPartition(
        n_total,
        n_total,
        prescribed_dirichlet=range(n_total),
        unknown_encoded_neumann=range(n_total),
    )

    # psi(x, y) = x, neumann_modes = [1, y, x^2 - 3 y^2] -> basis = [x, x*y, x^3 - 3 x y^2],
    # all three exact harmonic polynomials!
    def _psi(x: Array) -> Array:
        return x[..., 0]

    def _neumann_modes(x: Array) -> Array:
        x0 = x[..., 0]
        x1 = x[..., 1]
        return jnp.stack(
            (
                jnp.ones_like(x0),
                x1,
                x0 * x0 - jnp.asarray(3.0, dtype=x.dtype) * x1 * x1,
            ),
            axis=-1,
        )

    lift = CauchyTraceLift(
        2,
        _psi,
        neumann_basis_fn=_neumann_modes,
        num_neumann_unknowns=3,
    )
    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=True,
        verify_gate=False,
    )
    prepared = prepare_calderon_global_relation(plan)
    assert prepared.num_unknowns == 3
    assert prepared.num_aux == 0
    assert prepared.rank_K == 3

    z_exact = jnp.asarray([0.8, -0.4, 0.15], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    sol = solve_global_relation(
        prepared,
        jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64),
        None,
        {"prescribed_dirichlet": _u_exact},
    )
    assert bool(sol.evidence.converged)
    assert float(jnp.linalg.norm(sol.z - z_exact)) < 2e-2


@pytest.mark.strict_jax
def test_l_shape_global_relation_completion_drop_in() -> None:
    """Verify prepared Calderón Global Relation drops directly into GlobalRelationCompletion."""
    per_edge = 4
    galerkin = _cached_l_shape_galerkin(per_edge)
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=6)
    partition = _l_shape_mixed_partition(per_edge)
    lift = _LShapeHarmonicLift()

    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=True,
    )
    prepared = prepare_calderon_global_relation(plan)
    assert prepared.num_unknowns == 3
    assert prepared.rank_K == 3

    z_exact = jnp.asarray([0.3, 1.5, -0.7], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _dn_exact(pts: Array, normals: Array) -> Array:
        del pts
        return (
            jnp.asarray(0.75, dtype=jnp.float64) * normals[:, 0]
            - jnp.asarray(0.35, dtype=jnp.float64) * normals[:, 1]
        )

    bd: dict[str, Any] = {
        "prescribed_dirichlet": _u_exact,
        "prescribed_neumann": _dn_exact,
    }
    report = prepared.audit_exact_solution(
        _u_exact, None, bd, z_exact=z_exact, tolerance=1e-9
    )
    assert bool(report.certified)
    assert float(report.z_error) < 1e-10

    # Realize a 2D DomainFunction through GlobalRelationCompletion directly!
    domain = GeometryDomain(Rectangle((1.0, 1.0), (2.0, 2.0)).compile(), label="x")
    base_field = domain.Function("x")(
        lambda x: jnp.asarray(0.0, dtype=jnp.float64) * x[0]
    )
    support = domain.component()
    codomain = FieldCodomain(support)
    cond = Condition(
        "calderon-l-shape",
        ProductFieldSpec((FieldSpec("u", codomain),)),
        CallableConditionOperator(lambda values, *, key=None, **kwargs: values["u"]),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )
    completion = GlobalRelationCompletion(prepared, source_field="u", boundary_data=bd)
    realized = completion.realize(
        {"u": base_field}, context=ConditionEvaluationContext(cond, accepted_step=0)
    )
    assert realized.successful
    assert realized.fields is not None
    probe = jnp.asarray([[0.5, 0.5], [1.5, 0.5], [0.5, 1.5]], dtype=jnp.float64)
    batch = support.points({"x": probe})
    np.testing.assert_allclose(
        jnp.asarray(realized.fields["u"](batch).data, dtype=jnp.float64),
        _u_exact(probe),
        rtol=1e-9,
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# Test 2: 2D Multiply-Connected Polygonal Annulus (Outer CCW + Inner CW Hole)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_polygonal_annulus_log_r_harmonic_and_poisson_recovery() -> None:
    outer_half, inner_half = 2.0, 0.5
    outer_coarse = _square_ccw(outer_half, per_edge=4)
    inner_coarse = _square_ccw(inner_half, per_edge=4)[::-1].copy()
    outer_fine = _square_ccw(outer_half, per_edge=14)
    inner_fine = _square_ccw(inner_half, per_edge=14)[::-1].copy()
    vol_coords, vol_weights = _annulus_volume_quadrature(
        outer_half, inner_half, n_per_axis=12
    )
    lift = _AnnulusLogHarmonicLift(outer_half=outer_half, inner_half=inner_half)

    def _build_annulus_plan(
        outer: np.ndarray,
        inner: np.ndarray,
        *,
        is_linear: bool,
    ) -> tuple[CalderonGlobalRelationPlan, CalderonBoundaryPartition]:
        n_o = outer.shape[0]
        n_i = inner.shape[0]
        n_tot = n_o + n_i
        # Mixed BCs: Dirichlet prescribed on outer boundary (auxiliary Neumann on outer),
        # Neumann prescribed on inner hole (encoded Dirichlet on inner vertices).
        partition = CalderonBoundaryPartition(
            n_tot,
            n_tot,
            prescribed_dirichlet=range(0, n_o),
            unknown_encoded_dirichlet=range(n_o, n_tot),
            prescribed_neumann=range(n_o, n_tot),
            unknown_auxiliary_neumann=range(0, n_o),
        )
        plan = CalderonGlobalRelationPlan(
            geometry_kind="multi-polygon-2d",
            outer_vertices_2d=outer,
            hole_vertices_2d=(inner,),
            partition=partition,
            lift=lift,
            volume_coords=vol_coords,
            volume_weights=vol_weights,
            rule="least-squares",
            is_linear=is_linear,
        )
        return plan, partition

    plan_coarse, _ = _build_annulus_plan(outer_coarse, inner_coarse, is_linear=True)
    ev = audit_calderon_bridge(plan_coarse, tolerance=1e-10)
    assert ev.geometry_kind == "multi-polygon-2d"
    assert ev.kernel_family == "laplace"
    assert bool(ev.identity_certified)
    assert float(ev.constant_harmonic_defect) < 1e-10
    assert float(ev.linear_harmonic_defect) < 1e-10

    # Exact singular-inside-hole harmonic field: u = 0.5 + 0.6*log(r) + 0.4*x - 0.3*y
    z_harm = jnp.asarray([0.5, 0.6, 0.4, -0.3], dtype=jnp.float64)

    def _u_harm(pts: Array) -> Array:
        return lift.evaluate(pts, z_harm, {})

    def _dn_harm(pts: Array, normals: Array) -> Array:
        r_sq = pts[:, 0] ** 2 + pts[:, 1] ** 2
        gx = jnp.asarray(0.6, dtype=jnp.float64) * pts[:, 0] / r_sq + jnp.asarray(
            0.4, dtype=jnp.float64
        )
        gy = jnp.asarray(0.6, dtype=jnp.float64) * pts[:, 1] / r_sq - jnp.asarray(
            0.3, dtype=jnp.float64
        )
        return gx * normals[:, 0] + gy * normals[:, 1]

    prep_coarse = prepare_calderon_global_relation(plan_coarse)
    sol_coarse = solve_global_relation(
        prep_coarse,
        jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64),
        None,
        {"prescribed_dirichlet": _u_harm, "prescribed_neumann": _dn_harm},
    )
    err_coarse = float(jnp.linalg.norm(sol_coarse.z - z_harm))

    plan_fine, _ = _build_annulus_plan(outer_fine, inner_fine, is_linear=True)
    prep_fine = prepare_calderon_global_relation(plan_fine)
    sol_fine = solve_global_relation(
        prep_fine,
        jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64),
        None,
        {"prescribed_dirichlet": _u_harm, "prescribed_neumann": _dn_harm},
    )
    err_fine = float(jnp.linalg.norm(sol_fine.z - z_harm))
    assert bool(sol_coarse.evidence.converged) and bool(sol_fine.evidence.converged)
    # Linear modes (x, y) are exact to machine precision even on the coarse annulus.
    assert float(jnp.linalg.norm(sol_coarse.z[2:] - z_harm[2:])) < 1e-10
    assert err_fine < 2e-3
    # Refinement strictly reduces discretization error on the singular log(r) mode.
    assert err_fine < 0.5 * err_coarse

    # Poisson on annulus: u = 0.2 + 0.5*log(r) + 0.3*x - 0.2*y + 0.25*(x^2 + y^2)
    # -> -Delta u = -1.0 -> q = +1.0!
    z_pois = jnp.asarray([0.2, 0.5, 0.3, -0.2], dtype=jnp.float64)

    def _u_pois_part(pts: Array) -> Array:
        return jnp.asarray(0.25, dtype=jnp.float64) * (
            pts[..., 0] ** 2 + pts[..., 1] ** 2
        )

    def _u_pois(pts: Array) -> Array:
        return lift.evaluate(pts, z_pois, {"particular_fn": _u_pois_part})

    def _dn_pois(pts: Array, normals: Array) -> Array:
        r_sq = pts[:, 0] ** 2 + pts[:, 1] ** 2
        gx = (
            jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 0] / r_sq
            + jnp.asarray(0.3, dtype=jnp.float64)
            + jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 0]
        )
        gy = (
            jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 1] / r_sq
            - jnp.asarray(0.2, dtype=jnp.float64)
            + jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 1]
        )
        return gx * normals[:, 0] + gy * normals[:, 1]

    def _nl_const_q(u: Array, pts: Array) -> Array:
        del pts
        return jnp.ones_like(u)

    sol_pois = solve_global_relation(
        prep_fine,
        jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64),
        _nl_const_q,
        {
            "prescribed_dirichlet": _u_pois,
            "prescribed_neumann": _dn_pois,
            "particular_fn": _u_pois_part,
        },
    )
    assert bool(sol_pois.evidence.converged)
    assert float(jnp.linalg.norm(sol_pois.z - z_pois)) < 5e-3


@pytest.mark.strict_jax
def test_multi_polygon_orientation_and_topology_validation() -> None:
    outer_ccw = _square_ccw(2.0, per_edge=2)
    inner_cw = _square_ccw(0.5, per_edge=2)[::-1].copy()
    n_tot = outer_ccw.shape[0] + inner_cw.shape[0]
    partition = CalderonBoundaryPartition(
        n_tot,
        n_tot,
        prescribed_dirichlet=range(0, outer_ccw.shape[0]),
        unknown_encoded_dirichlet=range(outer_ccw.shape[0], n_tot),
        prescribed_neumann=range(outer_ccw.shape[0], n_tot),
        unknown_auxiliary_neumann=range(0, outer_ccw.shape[0]),
    )
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=3.0, max_mode=1)
    vc, vw = _annulus_volume_quadrature(2.0, 0.5, n_per_axis=3)

    # CW outer polygon refused.
    with pytest.raises(ValueError, match="counter-clockwise"):
        CalderonGlobalRelationPlan(
            geometry_kind="multi-polygon-2d",
            outer_vertices_2d=outer_ccw[::-1].copy(),
            hole_vertices_2d=(inner_cw,),
            partition=partition,
            lift=lift,
            volume_coords=vc,
            volume_weights=vw,
        )

    # CCW inner hole refused.
    with pytest.raises(ValueError, match="clockwise"):
        CalderonGlobalRelationPlan(
            geometry_kind="multi-polygon-2d",
            outer_vertices_2d=outer_ccw,
            hole_vertices_2d=(inner_cw[::-1].copy(),),
            partition=partition,
            lift=lift,
            volume_coords=vc,
            volume_weights=vw,
        )

    # Hole outside outer boundary refused.
    outside_hole = inner_cw + np.asarray([5.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="strictly inside"):
        CalderonGlobalRelationPlan(
            geometry_kind="multi-polygon-2d",
            outer_vertices_2d=outer_ccw,
            hole_vertices_2d=(outside_hole,),
            partition=partition,
            lift=lift,
            volume_coords=vc,
            volume_weights=vw,
        )

    # Touching / crossing hole refused.
    crossing_hole = inner_cw + np.asarray([2.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="disjoint"):
        CalderonGlobalRelationPlan(
            geometry_kind="multi-polygon-2d",
            outer_vertices_2d=outer_ccw,
            hole_vertices_2d=(crossing_hole,),
            partition=partition,
            lift=lift,
            volume_coords=vc,
            volume_weights=vw,
        )


# ---------------------------------------------------------------------------
# Test 3: 3D Watertight Surface Mesh (Laplace + Modified Helmholtz + Batch)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "include_row2", [False, True], ids=["row1-only", "row1-and-row2"]
)
def test_3d_cube_laplace_mixed_and_adjoint_double_layer_completion(
    include_row2: bool,
) -> None:
    closed_3d = _cached_cube_calderon_3d(0.0)
    n_verts = closed_3d.calderon.spaces.vertex_count  # 8
    n_faces = closed_3d.calderon.spaces.face_count  # 12
    vol_coords, vol_weights = _cube_volume_quadrature(n_per_axis=6)

    # Mixed BCs on cube: Dirichlet on 3 bottom vertices (0, 1, 2) and auxiliary Neumann
    # on bottom faces (0, 1); Neumann prescribed on remaining 10 faces with non-coplanar
    # encoded Dirichlet vertices (3, 4, 5, 6, 7) spanning all 4 degree-1 harmonic modes.
    partition = CalderonBoundaryPartition(
        n_verts,
        n_faces,
        prescribed_dirichlet=(0, 1, 2),
        unknown_encoded_dirichlet=(3, 4, 5, 6, 7),
        prescribed_neumann=range(2, n_faces),
        unknown_auxiliary_neumann=(0, 1),
    )
    lift = HarmonicBallLift(center=(0.0, 0.0, 0.0), radius=2.0, max_degree=1)

    plan = CalderonGlobalRelationPlan(
        geometry_kind="surface-mesh-3d",
        calderon_3d=closed_3d,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        include_adjoint_double_layer=include_row2,
        rule="least-squares",
        is_linear=False,
        verify_gate=False,
    )
    ev = audit_calderon_bridge(plan, tolerance=1e-3)
    assert ev.geometry_kind == "surface-mesh-3d"
    assert ev.kernel_family == "laplace"
    assert ev.equation_count == (n_faces + n_verts if include_row2 else n_faces)
    assert bool(ev.identity_certified)
    assert float(ev.constant_harmonic_defect) < 5e-4
    assert float(ev.linear_harmonic_defect) < 5e-4

    prepared = prepare_calderon_global_relation(plan)
    assert prepared.num_tests == (n_faces + n_verts if include_row2 else n_faces)
    assert prepared.num_aux == 2
    assert prepared.rank_K == 4

    # Nonlinear Laplace-cubic completion: -Delta u + 0.25 u^3 - F(x) = 0
    z_exact = jnp.asarray([0.5, 0.8, -0.6, 0.4], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _nl_cube(u: Array, pts: Array) -> Array:
        u_ref = _u_exact(pts)
        return jnp.asarray(0.25, dtype=jnp.float64) * (u**3 - u_ref**3)

    def _dn_exact(pts: Array, normals: Array) -> Array:
        del pts
        # HarmonicBallLift(radius=2, max_degree=1): modes [1, z/2, x/2, y/2]
        grad_basis = lift.basis_traces(jnp.zeros_like(normals), normals, ("neumann",))[
            "neumann"
        ]
        return grad_basis @ z_exact

    report = prepared.audit_exact_solution(
        _u_exact,
        _nl_cube,
        {"prescribed_dirichlet": _u_exact, "prescribed_neumann": _dn_exact},
        z_exact=z_exact,
        tolerance=2e-3,
    )
    assert bool(report.certified)
    assert float(report.z_error) < 1e-3


@pytest.mark.strict_jax
def test_3d_cube_modified_helmholtz_pure_neumann_nonlinear_and_batch() -> None:
    kappa = 0.7
    sigma = kappa * kappa
    closed_3d = _cached_cube_calderon_3d(kappa)
    n_verts = closed_3d.calderon.spaces.vertex_count
    n_faces = closed_3d.calderon.spaces.face_count
    vol_coords, vol_weights = _cube_volume_quadrature(n_per_axis=6)

    # Pure Neumann BVP on 3D cube: modified Helmholtz (-Delta + kappa^2) is coercive
    # EVEN WITH the constant mode included in HarmonicBallLift!
    partition = CalderonBoundaryPartition(
        n_verts,
        n_faces,
        unknown_encoded_dirichlet=range(n_verts),
        prescribed_neumann=range(n_faces),
    )
    lift = HarmonicBallLift(center=(0.0, 0.0, 0.0), radius=2.0, max_degree=1)
    plan = CalderonGlobalRelationPlan(
        geometry_kind="surface-mesh-3d",
        calderon_3d=closed_3d,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        include_adjoint_double_layer=True,
        rule="least-squares",
        is_linear=False,
        verify_gate=False,
    )
    ev = audit_calderon_bridge(plan, tolerance=5e-3)
    assert ev.geometry_kind == "surface-mesh-3d"
    assert ev.kernel_family == "modified-helmholtz"
    assert ev.equation_count == n_faces + n_verts
    assert bool(ev.identity_certified)

    prepared = prepare_calderon_global_relation(plan)
    assert prepared.num_unknowns == 4
    assert prepared.num_aux == 0
    assert prepared.rank_K == 4

    # Manufactured linear field solving (-Delta + kappa^2) u + (0.2 u^3 - F) = 0
    # -> q(u, x) = 0.2 u^3 - (sigma * u_exact + 0.2 * u_exact^3)
    z_exact = jnp.asarray([0.6, 0.5, -0.4, 0.3], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _nl_mh(u: Array, pts: Array) -> Array:
        u_ref = _u_exact(pts)
        forcing = (
            jnp.asarray(sigma, dtype=jnp.float64) * u_ref
            + jnp.asarray(0.2, dtype=jnp.float64) * u_ref**3
        )
        return jnp.asarray(0.2, dtype=jnp.float64) * u**3 - forcing

    verts_np, faces_np = _cube_mesh()
    tris = verts_np[faces_np]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    face_normals = jnp.asarray(
        cross / np.linalg.norm(cross, axis=1, keepdims=True), dtype=jnp.float64
    )
    grad_basis = lift.basis_traces(
        jnp.zeros_like(face_normals), face_normals, ("neumann",)
    )["neumann"]
    h_exact = grad_basis @ z_exact

    report = prepared.audit_exact_solution(
        _u_exact,
        _nl_mh,
        {"prescribed_neumann": h_exact},
        z_exact=z_exact,
        tolerance=5e-3,
    )
    assert bool(report.certified)
    assert float(report.z_error) < 5e-3

    # Verify complete_global_relation_batch compatibility (vmap over 4 scaled Neumann cases)!
    scales = jnp.asarray([0.8, 1.0, 1.2, 1.4], dtype=jnp.float64)
    batched_h = scales[:, None] * h_exact[None, :]
    batched_v = jnp.zeros((4, vol_coords.shape[0]), dtype=jnp.float64)
    batch_sol = complete_global_relation_batch(
        prepared,
        batched_v,
        _nl_mh,
        {"prescribed_neumann": batched_h},
        execution="vmap",
    )
    assert batch_sol.z.shape == (4, 4)
    assert bool(batch_sol.all_certified)
    # Case index 1 has scale == 1.0 -> matches single-case exact recovery!
    assert float(jnp.linalg.norm(batch_sol.z[1] - z_exact)) < 5e-3


# ---------------------------------------------------------------------------
# Test 4: Resource Cap, Partition Validation, Deterministic IDs, & strict_jax
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_partition_validation_and_deterministic_ids() -> None:
    # Overlapping Dirichlet indices refused.
    with pytest.raises(ValueError, match="overlap"):
        CalderonBoundaryPartition(
            4,
            4,
            prescribed_dirichlet=(0, 1, 2),
            unknown_encoded_dirichlet=(2, 3),
            prescribed_neumann=(0, 1, 2, 3),
        )

    # Overlapping Neumann indices refused.
    with pytest.raises(ValueError, match="overlap"):
        CalderonBoundaryPartition(
            4,
            4,
            prescribed_dirichlet=(0, 1, 2, 3),
            prescribed_neumann=(0, 1),
            unknown_auxiliary_neumann=(1, 2, 3),
        )

    # Missing Dirichlet DOF refused.
    with pytest.raises(ValueError, match="missing"):
        CalderonBoundaryPartition(
            4,
            4,
            prescribed_dirichlet=(0, 1),
            unknown_encoded_dirichlet=(3,),
            prescribed_neumann=(0, 1, 2, 3),
        )

    # Missing Neumann DOF refused.
    with pytest.raises(ValueError, match="missing"):
        CalderonBoundaryPartition(
            4,
            4,
            prescribed_dirichlet=(0, 1, 2, 3),
            prescribed_neumann=(0, 2, 3),
        )

    # Out-of-range and duplicate index refused.
    with pytest.raises(ValueError, match="out of range"):
        CalderonBoundaryPartition(
            4,
            4,
            prescribed_dirichlet=(0, 1, 2, 4),
            prescribed_neumann=(0, 1, 2, 3),
        )
    with pytest.raises(ValueError, match="duplicate"):
        CalderonBoundaryPartition(
            4,
            4,
            prescribed_dirichlet=(0, 0, 1, 2, 3),
            prescribed_neumann=(0, 1, 2, 3),
        )

    # Canonical deterministic partition_id regardless of input index order.
    p_a = CalderonBoundaryPartition(
        4,
        4,
        prescribed_dirichlet=(2, 0),
        unknown_encoded_dirichlet=(3, 1),
        prescribed_neumann=(3, 1),
        unknown_auxiliary_neumann=(2, 0),
    )
    p_b = CalderonBoundaryPartition(
        4,
        4,
        prescribed_dirichlet=(0, 2),
        unknown_encoded_dirichlet=(1, 3),
        prescribed_neumann=(1, 3),
        unknown_auxiliary_neumann=(0, 2),
    )
    assert p_a.partition_id == p_b.partition_id
    assert p_a.prescribed_dirichlet == (0, 2)


@pytest.mark.strict_jax
def test_resource_cap_plan_validation_and_deterministic_plan_id() -> None:
    per_edge = 4
    galerkin = _cached_l_shape_galerkin(per_edge)
    n_total = 6 * per_edge
    partition = _l_shape_mixed_partition(per_edge)
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=4)
    lift = HarmonicDiskLift(center=(0.75, 0.75), radius=2.0, max_mode=1)

    # max_boundary_dofs refusal (total boundary DOFs = 2 * n_total = 48).
    with pytest.raises(ValueError, match="max_boundary_dofs"):
        CalderonGlobalRelationPlan(
            geometry_kind="polygon-2d",
            galerkin_2d=galerkin,
            partition=partition,
            lift=lift,
            volume_coords=vol_coords,
            volume_weights=vol_weights,
            max_boundary_dofs=2 * n_total - 1,
        )

    # Partition DOF mismatch refused.
    wrong_partition = CalderonBoundaryPartition(
        n_total + 1,
        n_total,
        prescribed_dirichlet=range(n_total + 1),
        unknown_encoded_neumann=range(n_total),
    )
    with pytest.raises(ValueError, match="num_dirichlet_dofs"):
        CalderonGlobalRelationPlan(
            geometry_kind="polygon-2d",
            galerkin_2d=galerkin,
            partition=wrong_partition,
            lift=lift,
            volume_coords=vol_coords,
            volume_weights=vol_weights,
        )

    # include_adjoint_double_layer=True on 2D refused.
    with pytest.raises(ValueError, match="surface-mesh-3d"):
        CalderonGlobalRelationPlan(
            geometry_kind="polygon-2d",
            galerkin_2d=galerkin,
            partition=partition,
            lift=lift,
            volume_coords=vol_coords,
            volume_weights=vol_weights,
            include_adjoint_double_layer=True,
        )

    # Complex outgoing-helmholtz 3D kernel refused before heavy assembly.
    verts, faces = _cube_mesh()
    region = MeshRegion(jnp.asarray(verts), jnp.asarray(faces, dtype=jnp.int32))
    cube_part = CalderonBoundaryPartition(
        8, 12, unknown_encoded_dirichlet=range(8), prescribed_neumann=range(12)
    )
    vc3, vw3 = _cube_volume_quadrature(n_per_axis=3)
    lift3 = HarmonicBallLift(center=(0.0, 0.0, 0.0), radius=2.0, max_degree=1)
    with pytest.raises(ValueError, match="outgoing-helmholtz"):
        CalderonGlobalRelationPlan(
            geometry_kind="surface-mesh-3d",
            calderon_3d=region,
            kernel_3d=ScalarKernelFamily3D.outgoing_helmholtz(0.5),
            partition=cube_part,
            lift=lift3,
            volume_coords=vc3,
            volume_weights=vw3,
        )

    # Invalid geometry_kind selector refused.
    with pytest.raises(ValueError, match="geometry_kind"):
        CalderonGlobalRelationPlan(
            geometry_kind="curved-2d",  # ty: ignore[invalid-argument-type]
            galerkin_2d=galerkin,
            partition=partition,
            lift=lift,
            volume_coords=vol_coords,
            volume_weights=vol_weights,
        )

    # Deterministic plan_id equality and parameter sensitivity.
    plan_1 = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        is_linear=True,
    )
    plan_2 = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        is_linear=True,
    )
    plan_3 = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        is_linear=False,
    )
    assert plan_1.plan_id == plan_2.plan_id
    assert plan_1.plan_id != plan_3.plan_id


@pytest.mark.strict_jax
def test_calderon_global_relation_strict_jax_execution() -> None:
    """Core preparation, audit, nonlinear solve, IFT grad, and batch under strict JAX."""
    per_edge = 4
    galerkin = _cached_l_shape_galerkin(per_edge)
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=6)
    partition = _l_shape_mixed_partition(per_edge)
    lift = _LShapeHarmonicLift()

    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=jnp.asarray(vol_coords, dtype=jnp.float64),
        volume_weights=jnp.asarray(vol_weights, dtype=jnp.float64),
        rule="least-squares",
        is_linear=False,
    )
    ev = audit_calderon_bridge(plan, tolerance=1e-10)
    assert bool(ev.identity_certified)
    assert ev.gate_certified
    kernel_type_check: CalderonKernelFamily = ev.kernel_family
    assert kernel_type_check == "laplace"

    prepared = prepare_calderon_global_relation(plan)
    z_exact = jnp.asarray([0.5, 0.6, -0.4], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _nl(u: Array, pts: Array) -> Array:
        u_ref = _u_exact(pts)
        return jnp.asarray(0.25, dtype=jnp.float64) * (u**3 - u_ref**3)

    verts_pre = jnp.asarray(
        np.asarray(galerkin.curve.vertices)[list(partition.prescribed_dirichlet)],
        dtype=jnp.float64,
    )
    normals_pre = jnp.asarray(
        np.asarray(galerkin.curve.normals)[list(partition.prescribed_neumann)],
        dtype=jnp.float64,
    )
    g_pre = _u_exact(verts_pre)
    h_pre = (
        jnp.asarray(0.3, dtype=jnp.float64) * normals_pre[:, 0]
        - jnp.asarray(0.2, dtype=jnp.float64) * normals_pre[:, 1]
    )
    v_zero = jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64)
    cfg = GlobalRelationSolverConfig(residual_tolerance=1e-12, step_tolerance=1e-13)
    sol = solve_global_relation(
        prepared,
        v_zero,
        _nl,
        {"prescribed_dirichlet": g_pre, "prescribed_neumann": h_pre},
        config=cfg,
    )
    assert sol.z.dtype == jnp.float64
    assert bool(sol.evidence.converged)
    assert float(jnp.linalg.norm(sol.z - z_exact)) < 1e-10

    # Strict JAX IFT gradient and batched vmap execution.
    grad_val = jax.grad(
        lambda s: jnp.sum(
            solve_global_relation(
                prepared,
                v_zero,
                _nl,
                {"prescribed_dirichlet": s * g_pre, "prescribed_neumann": h_pre},
            ).z
            ** 2
        )
    )(jnp.asarray(1.0, dtype=jnp.float64))
    assert grad_val.dtype == jnp.float64
    assert bool(jnp.isfinite(grad_val))

    scales = jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64)
    batch_sol = complete_global_relation_batch(
        prepared,
        jnp.zeros((3, vol_coords.shape[0]), dtype=jnp.float64),
        _nl,
        {
            "prescribed_dirichlet": scales[:, None] * g_pre[None, :],
            "prescribed_neumann": h_pre,
        },
        execution="vmap",
    )
    assert batch_sol.z.shape == (3, 3)
    assert batch_sol.z.dtype == jnp.float64
    assert bool(batch_sol.all_certified)


# ---------------------------------------------------------------------------
# Test 5: Audit Regressions (Gate Refusal, Fault Adequacy, Multi-Hole Topology)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_calderon_bridge_verify_gate_refuses_non_vanishing_lift() -> None:
    """Default verify_gate=True refuses non-vanishing gate on encoded Dirichlet and Neumann DOFs."""
    per_edge = 4
    galerkin = _cached_l_shape_galerkin(per_edge)
    vol_coords, vol_weights = _l_shape_volume_quadrature(n_per_axis=4)

    # Encoded Dirichlet DOFs with HarmonicDiskLift whose gate does not vanish on L-shape edges.
    plan_dir = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=_l_shape_mixed_partition(per_edge),
        lift=HarmonicDiskLift(center=(0.75, 0.75), radius=2.0, max_mode=1),
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
    )
    ev_dir = audit_calderon_bridge(plan_dir, tolerance=1e-10)
    assert not ev_dir.gate_certified
    assert ev_dir.gate_defect > 0.1
    with pytest.raises(ValueError, match="Lift gate does not vanish"):
        prepare_calderon_global_relation(plan_dir)

    # Encoded Neumann DOFs with CauchyTraceLift whose gate does not vanish on L-shape panels.
    n_total = 6 * per_edge
    part_neu = CalderonBoundaryPartition(
        n_total,
        n_total,
        prescribed_dirichlet=range(n_total),
        unknown_encoded_neumann=range(n_total),
    )
    cauchy_lift = CauchyTraceLift(
        2,
        lambda x: x[..., 0],
        neumann_basis_fn=lambda x: jnp.ones((x.shape[0], 1), dtype=x.dtype),
        num_neumann_unknowns=1,
    )
    plan_neu = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=part_neu,
        lift=cauchy_lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
    )
    ev_neu = audit_calderon_bridge(plan_neu, tolerance=1e-10)
    assert not ev_neu.gate_certified
    assert ev_neu.gate_defect > 0.1
    with pytest.raises(ValueError, match="Lift gate does not vanish"):
        prepare_calderon_global_relation(plan_neu)

    # C5 regression: pure prescribed Dirichlet (zero encoded DOFs) with non-conforming
    # HarmonicDiskLift must still be rejected by verify_gate=True!
    part_pure_prescribed = CalderonBoundaryPartition(
        n_total,
        n_total,
        prescribed_dirichlet=range(n_total),
        unknown_auxiliary_neumann=range(n_total),
    )
    plan_pure_prescribed = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=part_pure_prescribed,
        lift=HarmonicDiskLift(center=(0.75, 0.75), radius=2.0, max_mode=1),
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
    )
    ev_pre = audit_calderon_bridge(plan_pure_prescribed, tolerance=1e-10)
    assert not ev_pre.gate_certified
    assert ev_pre.gate_defect > 0.1
    with pytest.raises(ValueError, match="Lift gate does not vanish"):
        prepare_calderon_global_relation(plan_pure_prescribed)

    # C5 regression: order-1-only gate (beta=0 on edges, dn_beta!=0 on prescribed_neumann)
    # must also be rejected when prescribed_neumann panels are present.
    @final
    class _Order1LShapeLift(AbstractAffineTraceLift):
        spatial_dim: int = eqx.field(static=True)
        num_unknowns: int = eqx.field(static=True)
        gate_vanishing_order: int = eqx.field(static=True)
        lift_id: str = eqx.field(static=True)

        def __init__(self) -> None:
            self.spatial_dim = 2
            self.num_unknowns = 3
            self.gate_vanishing_order = 1
            self.lift_id = "test-order1-l-shape-lift"

        def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
            del boundary_data
            return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)

        def basis(self, coords: Array, /) -> Array:
            x = coords[..., 0]
            y = coords[..., 1]
            return jnp.stack((jnp.ones_like(x), x, y), axis=-1)

        def gate(self, coords: Array, /) -> Array:
            x = coords[..., 0]
            y = coords[..., 1]
            one = jnp.asarray(1.0, dtype=coords.dtype)
            two = jnp.asarray(2.0, dtype=coords.dtype)
            return x * y * (two - x) * (two - y) * (x - one) * (y - one)

    plan_ord1_neu = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=_l_shape_mixed_partition(per_edge),
        lift=_Order1LShapeLift(),
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
    )
    ev_ord1 = audit_calderon_bridge(plan_ord1_neu, tolerance=1e-10)
    assert not ev_ord1.gate_certified
    assert ev_ord1.gate_defect > 0.1
    with pytest.raises(ValueError, match="Lift gate does not vanish"):
        prepare_calderon_global_relation(plan_ord1_neu)


@pytest.mark.strict_jax
def test_calderon_bridge_fault_adequacy_catches_wrong_newton_sign() -> None:
    """audit_calderon_bridge must fail identity_certified when Newton potential sign is flipped."""
    kappa = 0.7
    closed_3d = _cached_cube_calderon_3d(kappa)
    n_verts = closed_3d.calderon.spaces.vertex_count
    n_faces = closed_3d.calderon.spaces.face_count
    vol_coords, vol_weights = _cube_volume_quadrature(n_per_axis=6)
    partition = CalderonBoundaryPartition(
        n_verts,
        n_faces,
        unknown_encoded_dirichlet=range(n_verts),
        prescribed_neumann=range(n_faces),
    )
    lift = HarmonicBallLift(center=(0.0, 0.0, 0.0), radius=2.0, max_degree=1)

    healthy_plan = CalderonGlobalRelationPlan(
        geometry_kind="surface-mesh-3d",
        calderon_3d=closed_3d,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        include_adjoint_double_layer=True,
        verify_gate=False,
    )
    corrupted_plan = CalderonGlobalRelationPlan(
        geometry_kind="surface-mesh-3d",
        calderon_3d=closed_3d,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=-vol_weights,
        include_adjoint_double_layer=True,
        verify_gate=False,
    )
    ev_ok = audit_calderon_bridge(healthy_plan, tolerance=5e-3)
    ev_bad = audit_calderon_bridge(corrupted_plan, tolerance=5e-3)
    assert bool(ev_ok.identity_certified)
    assert not bool(ev_bad.identity_certified)
    assert float(ev_bad.constant_harmonic_defect) > 0.1


@pytest.mark.strict_jax
def test_multi_polygon_two_disjoint_holes_and_nested_holes_refusal() -> None:
    """Verify two disjoint holes certify and recover harmonics, while nested holes are refused."""
    outer = _square_ccw(3.0, per_edge=4)
    hole_left = _square_ccw(0.4, per_edge=3)[::-1].copy() + np.asarray(
        [-1.2, 0.0], dtype=np.float64
    )
    hole_right = _square_ccw(0.4, per_edge=3)[::-1].copy() + np.asarray(
        [1.2, 0.0], dtype=np.float64
    )
    n_o = outer.shape[0]
    n_h = hole_left.shape[0] + hole_right.shape[0]
    n_tot = n_o + n_h
    partition = CalderonBoundaryPartition(
        n_tot,
        n_tot,
        prescribed_dirichlet=range(0, n_o),
        unknown_encoded_dirichlet=range(n_o, n_tot),
        prescribed_neumann=range(n_o, n_tot),
        unknown_auxiliary_neumann=range(0, n_o),
    )
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=4.0, max_mode=1)
    vc, vw = _gl_box_2d(-2.8, 2.8, 1.0, 2.8, 4, 4)

    # Use regular_order=2 to also verify cross-component Kronrod certification & promotion!
    plan_two_holes = CalderonGlobalRelationPlan(
        geometry_kind="multi-polygon-2d",
        outer_vertices_2d=outer,
        hole_vertices_2d=(hole_left, hole_right),
        policy_2d=ScalarLaplaceGalerkinPolicy2D(regular_order=2),
        partition=partition,
        lift=lift,
        volume_coords=vc,
        volume_weights=vw,
        rule="least-squares",
        is_linear=True,
        verify_gate=False,
    )
    ev = audit_calderon_bridge(plan_two_holes, tolerance=1e-9)
    assert bool(ev.identity_certified)
    assert float(ev.constant_harmonic_defect) < 1e-9
    assert float(ev.linear_harmonic_defect) < 1e-9

    prep = prepare_calderon_global_relation(plan_two_holes)
    z_exact = jnp.asarray([0.6, -1.2, 0.8], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _dn_exact(pts: Array, normals: Array) -> Array:
        del pts
        return (
            jnp.asarray(-0.3, dtype=jnp.float64) * normals[:, 0]
            + jnp.asarray(0.2, dtype=jnp.float64) * normals[:, 1]
        )

    sol = solve_global_relation(
        prep,
        jnp.zeros((vc.shape[0],), dtype=jnp.float64),
        None,
        {"prescribed_dirichlet": _u_exact, "prescribed_neumann": _dn_exact},
    )
    assert bool(sol.evidence.converged)
    np.testing.assert_allclose(sol.z, z_exact, rtol=1e-9, atol=1e-9)

    # Nested holes (small hole strictly inside larger hole) must be refused.
    hole_big = _square_ccw(1.5, per_edge=2)[::-1].copy()
    hole_small = _square_ccw(0.4, per_edge=2)[::-1].copy()
    n_nested = outer.shape[0] + hole_big.shape[0] + hole_small.shape[0]
    nested_part = CalderonBoundaryPartition(
        n_nested,
        n_nested,
        prescribed_dirichlet=range(0, outer.shape[0]),
        unknown_encoded_dirichlet=range(outer.shape[0], n_nested),
        prescribed_neumann=range(outer.shape[0], n_nested),
        unknown_auxiliary_neumann=range(0, outer.shape[0]),
    )
    with pytest.raises(ValueError, match="nested"):
        CalderonGlobalRelationPlan(
            geometry_kind="multi-polygon-2d",
            outer_vertices_2d=outer,
            hole_vertices_2d=(hole_big, hole_small),
            partition=nested_part,
            lift=lift,
            volume_coords=vc,
            volume_weights=vw,
            verify_gate=False,
        )
