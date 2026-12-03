#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for manifold heat-kernel graphs, local PCA frames, and Procrustes transports."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._model import artifact_value, artifact_value_id
from phydrax.graph import (
    estimate_local_tangent_frames,
    graph_laplacian_apply,
    graph_to_cochain_complex,
    LocalTangentFrameResult,
    manifold_heat_kernel_graph,
    ManifoldHeatKernelResult,
    procrustes_edge_transports,
    ProcrustesTransportEvidence,
)
from phydrax.metrix import AffineInvariantSPDManifold, SphereManifold
from phydrax.typing import validate as validate_contract


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    indices = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_points)
    golden_angle = math.pi * (1.0 + math.sqrt(5.0))
    theta = golden_angle * indices
    sin_phi = np.sin(phi)
    return np.stack(
        (sin_phi * np.cos(theta), sin_phi * np.sin(theta), np.cos(phi)),
        axis=-1,
    )


def _icosphere_level1() -> np.ndarray:
    """Return the 42-vertex symmetric geodesic subdivision of the unit sphere S^2."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    base = np.asarray(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    base /= np.linalg.norm(base, axis=-1, keepdims=True)
    faces = (
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    )
    vertices = list(base)
    midpoints: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            if key not in midpoints:
                mid = vertices[u] + vertices[v]
                mid = mid / np.linalg.norm(mid)
                midpoints[key] = len(vertices)
                vertices.append(mid)
    return np.asarray(vertices, dtype=np.float64)


def _flat_torus_grid(n_side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_side, endpoint=False, dtype=np.float64)
    phi, psi = np.meshgrid(angles, angles, indexing="ij")
    phi_flat = phi.reshape((-1,))
    psi_flat = psi.reshape((-1,))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    points = inv_sqrt2 * np.stack(
        (np.cos(phi_flat), np.sin(phi_flat), np.cos(psi_flat), np.sin(psi_flat)),
        axis=-1,
    )
    normal_1 = np.stack(
        (
            np.cos(phi_flat),
            np.sin(phi_flat),
            np.zeros_like(phi_flat),
            np.zeros_like(phi_flat),
        ),
        axis=-1,
    )
    normal_2 = np.stack(
        (
            np.zeros_like(psi_flat),
            np.zeros_like(psi_flat),
            np.cos(psi_flat),
            np.sin(psi_flat),
        ),
        axis=-1,
    )
    return points, normal_1, normal_2


def _assert_reciprocal_graph(result: ManifoldHeatKernelResult) -> None:
    graph = result.graph
    assert graph.senders is not None
    assert graph.receivers is not None
    senders = np.asarray(graph.senders, dtype=np.int32)
    receivers = np.asarray(graph.receivers, dtype=np.int32)
    weights = np.asarray(graph.edges["weight"], dtype=np.float64)
    assert not np.any(senders == receivers)
    edge_map: dict[tuple[int, int], float] = {}
    for s, r, w in zip(
        senders.tolist(), receivers.tolist(), weights.tolist(), strict=True
    ):
        assert (s, r) not in edge_map
        edge_map[(s, r)] = w
    for (s, r), w in edge_map.items():
        assert (r, s) in edge_map
        np.testing.assert_allclose(w, edge_map[(r, s)], rtol=1e-12, atol=1e-14)


def test_euclidean_complete_graph_weights_and_cochain_interop() -> None:
    points = jnp.asarray(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        dtype=jnp.float64,
    )
    bandwidth = 0.5
    result = manifold_heat_kernel_graph(
        points,
        bandwidth=bandwidth,
        connectivity="complete",
        alpha=0.0,
    )
    validate_contract(result)
    assert result.connectivity == "complete"
    assert result.bandwidth == bandwidth
    assert result.alpha == 0.0
    assert result.intrinsic_dim is None
    assert result.graph.num_nodes == 4
    assert result.graph.num_edges == 12
    _assert_reciprocal_graph(result)

    senders = result.graph.senders
    receivers = result.graph.receivers
    assert senders is not None and receivers is not None
    expected_rel = points[receivers] - points[senders]
    expected_d2 = jnp.sum(jnp.square(expected_rel), axis=-1)
    expected_w = jnp.exp(-expected_d2 / (4.0 * bandwidth))
    np.testing.assert_allclose(result.graph.edges["relative"], expected_rel, atol=1e-14)
    np.testing.assert_allclose(
        result.graph.edges["squared_distance"], expected_d2, atol=1e-14
    )
    np.testing.assert_allclose(result.graph.edges["weight"], expected_w, atol=1e-14)
    np.testing.assert_allclose(result.graph.nodes["coordinates"], points, atol=1e-14)
    np.testing.assert_allclose(
        result.density, 1.0 + result.effective_neighbors, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(result.belkin_niyogi_scale, 1.0, atol=1e-14)

    cochain = graph_to_cochain_complex(
        result.graph,
        edge_weight_key="weight",
        edge_semantics="reciprocal",
    )
    assert cochain.cell_counts == (4, 6)


def test_knn_union_mutual_symmetry_and_large_n_parity() -> None:
    # Dense cluster around 0 plus a distant outlier makes directed kNN asymmetric.
    points = jnp.asarray(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            [0.2, 0.05],
            [5.0, 0.0],
            [5.1, 0.0],
            [5.0, 0.1],
            [12.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    union_res = manifold_heat_kernel_graph(
        points,
        bandwidth=1.0,
        connectivity="knn",
        k=2,
        symmetrization="union",
    )
    mutual_res = manifold_heat_kernel_graph(
        points,
        bandwidth=1.0,
        connectivity="knn",
        k=2,
        symmetrization="mutual",
    )
    _assert_reciprocal_graph(union_res)
    _assert_reciprocal_graph(mutual_res)

    assert union_res.graph.senders is not None and union_res.graph.receivers is not None
    assert mutual_res.graph.senders is not None and mutual_res.graph.receivers is not None
    union_edges = set(
        zip(
            np.asarray(union_res.graph.senders).tolist(),
            np.asarray(union_res.graph.receivers).tolist(),
            strict=True,
        )
    )
    mutual_edges = set(
        zip(
            np.asarray(mutual_res.graph.senders).tolist(),
            np.asarray(mutual_res.graph.receivers).tolist(),
            strict=True,
        )
    )
    assert mutual_edges < union_edges
    # Outlier node 8 has no mutual neighbors because none of the clusters pick it.
    assert all(8 not in edge for edge in mutual_edges)
    assert any(8 in edge for edge in union_edges)

    # Bounded-memory sparse Euclidean fallback (n > max_complete_nodes) matches dense path.
    for sym in ("union", "mutual"):
        dense = manifold_heat_kernel_graph(
            points,
            bandwidth=1.0,
            connectivity="knn",
            k=2,
            symmetrization=sym,
            alpha=0.5,
            max_complete_nodes=64,
        )
        sparse = manifold_heat_kernel_graph(
            points,
            bandwidth=1.0,
            connectivity="knn",
            k=2,
            symmetrization=sym,
            alpha=0.5,
            max_complete_nodes=4,
        )
        np.testing.assert_array_equal(dense.graph.senders, sparse.graph.senders)
        np.testing.assert_array_equal(dense.graph.receivers, sparse.graph.receivers)
        np.testing.assert_allclose(
            dense.graph.edges["weight"], sparse.graph.edges["weight"], rtol=1e-13
        )
        np.testing.assert_allclose(dense.density, sparse.density, rtol=1e-13)


def test_radius_graph_and_single_node_and_max_complete_guard() -> None:
    points = jnp.asarray(
        [[0.0, 0.0], [0.5, 0.0], [2.0, 0.0], [2.4, 0.0]], dtype=jnp.float64
    )
    dense = manifold_heat_kernel_graph(
        points,
        bandwidth=0.25,
        connectivity="radius",
        radius=0.6,
        max_complete_nodes=16,
    )
    sparse = manifold_heat_kernel_graph(
        points,
        bandwidth=0.25,
        connectivity="radius",
        radius=0.6,
        max_complete_nodes=2,
    )
    _assert_reciprocal_graph(dense)
    assert dense.graph.num_edges == 4  # (0,1),(1,0),(2,3),(3,2)
    np.testing.assert_array_equal(dense.graph.senders, sparse.graph.senders)
    np.testing.assert_array_equal(dense.graph.receivers, sparse.graph.receivers)
    np.testing.assert_allclose(
        dense.graph.edges["weight"], sparse.graph.edges["weight"], rtol=1e-13
    )

    empty_radius = manifold_heat_kernel_graph(
        points, bandwidth=0.25, connectivity="radius", radius=0.05
    )
    assert empty_radius.graph.num_edges == 0
    np.testing.assert_allclose(empty_radius.density, jnp.ones((4,), dtype=jnp.float64))
    np.testing.assert_allclose(
        empty_radius.effective_neighbors, jnp.zeros((4,), dtype=jnp.float64)
    )

    single = jnp.asarray([[1.0, 2.0]], dtype=jnp.float64)
    for res_one in (
        manifold_heat_kernel_graph(single, bandwidth=0.5, connectivity="complete"),
        manifold_heat_kernel_graph(single, bandwidth=0.5, connectivity="knn", k=4),
        manifold_heat_kernel_graph(
            single, bandwidth=0.5, connectivity="radius", radius=1.0
        ),
    ):
        assert res_one.graph.num_nodes == 1
        assert res_one.graph.num_edges == 0
        np.testing.assert_allclose(res_one.density, jnp.ones((1,), dtype=jnp.float64))

    with pytest.raises(ValueError, match="max_complete_nodes"):
        manifold_heat_kernel_graph(
            points,
            bandwidth=0.5,
            connectivity="complete",
            max_complete_nodes=3,
        )

    with pytest.raises(ValueError, match="max_complete_nodes"):
        manifold_heat_kernel_graph(
            jnp.asarray(
                [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=jnp.float64
            ),
            bandwidth=0.5,
            connectivity="knn",
            k=2,
            manifold=SphereManifold(2),
            max_complete_nodes=3,
        )


def test_geodesic_sphere_manifold_and_custom_distance_and_spd_points() -> None:
    angles = jnp.linspace(0.0, 2.0 * math.pi, 12, endpoint=False, dtype=jnp.float64)
    circle_pts = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)
    sphere = SphereManifold(2)
    bandwidth = 0.2

    geodesic_res = manifold_heat_kernel_graph(
        circle_pts,
        bandwidth=bandwidth,
        connectivity="complete",
        manifold=sphere,
    )
    validate_contract(geodesic_res)
    _assert_reciprocal_graph(geodesic_res)
    assert "relative" not in geodesic_res.graph.edges
    assert geodesic_res.graph.nodes is not None
    assert "coordinates" in geodesic_res.graph.nodes

    assert geodesic_res.graph.senders is not None
    assert geodesic_res.graph.receivers is not None
    diff_angle = jnp.abs(
        angles[geodesic_res.graph.receivers] - angles[geodesic_res.graph.senders]
    )
    arc = jnp.minimum(diff_angle, 2.0 * math.pi - diff_angle)
    np.testing.assert_allclose(
        geodesic_res.graph.edges["squared_distance"],
        jnp.square(arc),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        geodesic_res.graph.edges["weight"],
        jnp.exp(-jnp.square(arc) / (4.0 * bandwidth)),
        rtol=1e-11,
        atol=1e-12,
    )

    def arc_distance(x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.arccos(jnp.clip(jnp.sum(x * y), -1.0, 1.0))

    custom_res = manifold_heat_kernel_graph(
        circle_pts,
        bandwidth=bandwidth,
        connectivity="complete",
        distance_fn=arc_distance,
    )
    np.testing.assert_allclose(
        custom_res.graph.edges["weight"],
        geodesic_res.graph.edges["weight"],
        rtol=1e-11,
        atol=1e-12,
    )

    # Matrix-valued manifold points (n, 2, 2) on SPD(2).
    spd_pts = jnp.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.2], [0.2, 1.5]],
            [[1.5, -0.3], [-0.3, 2.5]],
            [[3.0, 0.1], [0.1, 0.8]],
        ],
        dtype=jnp.float64,
    )
    spd_res = manifold_heat_kernel_graph(
        spd_pts,
        bandwidth=0.5,
        connectivity="knn",
        k=2,
        manifold=AffineInvariantSPDManifold(2),
    )
    validate_contract(spd_res)
    _assert_reciprocal_graph(spd_res)
    assert spd_res.graph.nodes is None
    assert jnp.all(jnp.isfinite(spd_res.graph.edges["weight"]))


def test_coifman_lafon_alpha_one_density_invariance_on_nonuniform_circle() -> None:
    n_nodes = 400
    u = jnp.linspace(0.0, 2.0 * math.pi, n_nodes, endpoint=False, dtype=jnp.float64)
    # Strongly skewed angular density: d(theta)/du = 1 + 0.5 * cos(u) -> ~3x density variation.
    theta = u + 0.5 * jnp.sin(u)
    points = jnp.stack((jnp.cos(theta), jnp.sin(theta)), axis=-1)
    f = jnp.cos(theta)  # Exact -Delta_{S^1} f = f
    bandwidth = 0.02

    res_alpha0 = manifold_heat_kernel_graph(
        points,
        bandwidth=bandwidth,
        connectivity="complete",
        manifold=SphereManifold(2),
        alpha=0.0,
    )
    res_alpha1 = manifold_heat_kernel_graph(
        points,
        bandwidth=bandwidth,
        connectivity="complete",
        manifold=SphereManifold(2),
        alpha=1.0,
    )

    lap_0 = (
        graph_laplacian_apply(
            res_alpha0.graph, f, weight_key="weight", normalization="random_walk"
        )
        / bandwidth
    )
    lap_1 = (
        graph_laplacian_apply(
            res_alpha1.graph, f, weight_key="weight", normalization="random_walk"
        )
        / bandwidth
    )

    err_0 = float(jnp.sqrt(jnp.mean(jnp.square(lap_0 - f))))
    err_1 = float(jnp.sqrt(jnp.mean(jnp.square(lap_1 - f))))
    assert err_0 > 0.3
    assert err_1 < 0.05
    assert err_1 < 0.15 * err_0


def test_belkin_niyogi_convergence_on_circle() -> None:
    errors: list[float] = []
    for n_nodes, bandwidth in ((64, 0.04), (128, 0.02), (256, 0.01), (512, 0.005)):
        theta = jnp.linspace(
            0.0, 2.0 * math.pi, n_nodes, endpoint=False, dtype=jnp.float64
        )
        points = jnp.stack((jnp.cos(theta), jnp.sin(theta)), axis=-1)
        f = jnp.cos(2.0 * theta)
        exact = 4.0 * f

        result = manifold_heat_kernel_graph(
            points,
            bandwidth=bandwidth,
            connectivity="complete",
            alpha=0.0,
            belkin_niyogi_dim=1,
            volume=2.0 * math.pi,
        )
        assert result.intrinsic_dim == 1
        lap_f = graph_laplacian_apply(
            result.graph, f, weight_key="weight", normalization="none"
        )
        scaled = result.belkin_niyogi_scale * lap_f
        max_err = float(jnp.max(jnp.abs(scaled - exact)))
        errors.append(max_err)

    for prev, curr in zip(errors[:-1], errors[1:], strict=True):
        assert curr < prev
    assert errors[-1] < 0.05


def test_local_tangent_frames_and_procrustes_transports_on_s2() -> None:
    # Symmetric geodesic icosphere: every vertex's 1-ring tangent frame is exact to machine precision.
    ico_points = jnp.asarray(_icosphere_level1(), dtype=jnp.float64)
    ico_frames = estimate_local_tangent_frames(ico_points, 2, radius=0.7)
    validate_contract(ico_frames)
    assert isinstance(ico_frames, LocalTangentFrameResult)
    assert ico_frames.frames.shape == (42, 3, 2)
    assert bool(jnp.all(ico_frames.valid))
    ico_normal_dots = jnp.sum(ico_frames.frames * ico_points[:, :, None], axis=1)
    assert float(jnp.max(jnp.abs(ico_normal_dots))) < 1e-12

    # Dense Fibonacci sphere cloud: default k and tapered kNN/radius frames.
    points = jnp.asarray(_fibonacci_sphere(500), dtype=jnp.float64)
    default_res = estimate_local_tangent_frames(points, 2)
    validate_contract(default_res)
    assert default_res.frames.shape == (500, 3, 2)
    assert default_res.intrinsic_dim == 2
    assert bool(jnp.all(default_res.valid))
    assert float(jnp.min(default_res.explained_variance_ratio)) > 0.98

    frame_res = estimate_local_tangent_frames(points, 2, k=20, bandwidth=0.005)
    validate_contract(frame_res)
    assert bool(jnp.all(frame_res.valid))
    assert float(jnp.min(frame_res.explained_variance_ratio)) > 0.98

    # Deterministic sign canonicalization reproduces identical frames.
    frame_res_repeat = estimate_local_tangent_frames(points, 2, k=20, bandwidth=0.005)
    np.testing.assert_array_equal(frame_res.frames, frame_res_repeat.frames)

    # Orthonormality O^T O = I_2 and orthogonality to exact unit-sphere normal n = x.
    gram = jnp.swapaxes(frame_res.frames, -1, -2) @ frame_res.frames
    eye_2 = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), gram.shape)
    np.testing.assert_allclose(gram, eye_2, atol=1e-12)
    normal_dots = jnp.abs(jnp.sum(frame_res.frames * points[:, :, None], axis=1))
    assert float(jnp.median(normal_dots)) < 1e-3
    assert float(jnp.max(normal_dots)) < 1e-2

    # Radius-mode local tangent frames also succeed and stay accurate.
    radius_res = estimate_local_tangent_frames(points, 2, radius=0.4, bandwidth=0.005)
    validate_contract(radius_res)
    assert bool(jnp.all(radius_res.valid))
    radius_normal_dots = jnp.abs(jnp.sum(radius_res.frames * points[:, :, None], axis=1))
    assert float(jnp.median(radius_normal_dots)) < 1e-3
    assert float(jnp.max(radius_normal_dots)) < 1e-2

    # Singer-Wu Procrustes edge transports along kNN graph edges.
    graph_res = manifold_heat_kernel_graph(points, bandwidth=0.1, connectivity="knn", k=8)
    senders = graph_res.graph.senders
    receivers = graph_res.graph.receivers
    assert senders is not None and receivers is not None

    ev_o = procrustes_edge_transports(
        frame_res.frames, senders, receivers, enforce_so=False
    )
    validate_contract(ev_o)
    assert isinstance(ev_o, ProcrustesTransportEvidence)
    eye_e = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), ev_o.transports.shape)
    np.testing.assert_allclose(
        jnp.swapaxes(ev_o.transports, -1, -2) @ ev_o.transports,
        eye_e,
        atol=1e-12,
    )
    assert float(jnp.min(ev_o.min_singular_value)) > 0.85

    # Reciprocal edges satisfy O_{v -> u} == O_{u -> v}^T.
    senders_np = np.asarray(senders, dtype=np.int32)
    receivers_np = np.asarray(receivers, dtype=np.int32)
    index_by_pair = {
        (s, r): idx
        for idx, (s, r) in enumerate(
            zip(senders_np.tolist(), receivers_np.tolist(), strict=True)
        )
    }
    rev_indices = jnp.asarray(
        [
            index_by_pair[(r, s)]
            for s, r in zip(senders_np.tolist(), receivers_np.tolist(), strict=True)
        ],
        dtype=jnp.int32,
    )
    np.testing.assert_allclose(
        ev_o.transports[rev_indices],
        jnp.swapaxes(ev_o.transports, -1, -2),
        atol=1e-12,
    )

    # SO(2) projection enforces det == +1 while retaining orientation_reversing diagnosis.
    ev_so = procrustes_edge_transports(
        frame_res.frames, senders, receivers, enforce_so=True
    )
    validate_contract(ev_so)
    np.testing.assert_allclose(
        jnp.swapaxes(ev_so.transports, -1, -2) @ ev_so.transports,
        eye_e,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ev_so.determinants, jnp.ones_like(ev_so.determinants), atol=1e-12
    )
    np.testing.assert_array_equal(ev_so.orientation_reversing, ev_o.orientation_reversing)


def test_local_tangent_frames_and_procrustes_on_codimension_two_flat_torus() -> None:
    points_np, normal_1_np, normal_2_np = _flat_torus_grid(16)
    points = jnp.asarray(points_np, dtype=jnp.float64)
    normal_1 = jnp.asarray(normal_1_np, dtype=jnp.float64)
    normal_2 = jnp.asarray(normal_2_np, dtype=jnp.float64)

    frame_res = estimate_local_tangent_frames(points, 2, k=12)
    validate_contract(frame_res)
    assert frame_res.frames.shape == (256, 4, 2)
    assert bool(jnp.all(frame_res.valid))
    assert float(jnp.min(frame_res.explained_variance_ratio)) > 0.90

    dot_n1 = jnp.sum(frame_res.frames * normal_1[:, :, None], axis=1)
    dot_n2 = jnp.sum(frame_res.frames * normal_2[:, :, None], axis=1)
    assert float(jnp.max(jnp.abs(dot_n1))) < 1e-3
    assert float(jnp.max(jnp.abs(dot_n2))) < 1e-3

    graph_res = manifold_heat_kernel_graph(points, bandwidth=0.1, connectivity="knn", k=8)
    assert graph_res.graph.senders is not None
    assert graph_res.graph.receivers is not None
    ev_so = procrustes_edge_transports(
        frame_res.frames,
        graph_res.graph.senders,
        graph_res.graph.receivers,
        enforce_so=True,
    )
    validate_contract(ev_so)
    eye_e = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), ev_so.transports.shape)
    np.testing.assert_allclose(
        jnp.swapaxes(ev_so.transports, -1, -2) @ ev_so.transports,
        eye_e,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ev_so.determinants, jnp.ones_like(ev_so.determinants), atol=1e-12
    )


def test_procrustes_orientation_reversing_and_empty_edges() -> None:
    frame_0 = jnp.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float64)
    # Frame 1 flips orientation of column 1 relative to frame 0 (det = -1).
    frame_1 = jnp.asarray([[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]], dtype=jnp.float64)
    # Frame 2 rotates in-plane by 90 degrees (det = +1).
    frame_2 = jnp.asarray([[0.0, -1.0], [1.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)
    frames = jnp.stack((frame_0, frame_1, frame_2), axis=0)
    senders = jnp.asarray([0, 0], dtype=jnp.int32)
    receivers = jnp.asarray([1, 2], dtype=jnp.int32)

    ev_o = procrustes_edge_transports(frames, senders, receivers, enforce_so=False)
    np.testing.assert_array_equal(ev_o.orientation_reversing, np.asarray([True, False]))
    np.testing.assert_allclose(ev_o.determinants, np.asarray([-1.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(
        ev_o.transports[0], np.asarray([[1.0, 0.0], [0.0, -1.0]]), atol=1e-12
    )
    np.testing.assert_allclose(
        ev_o.transports[1], np.asarray([[0.0, 1.0], [-1.0, 0.0]]), atol=1e-12
    )

    ev_so = procrustes_edge_transports(frames, senders, receivers, enforce_so=True)
    np.testing.assert_array_equal(ev_so.orientation_reversing, np.asarray([True, False]))
    np.testing.assert_allclose(ev_so.determinants, np.asarray([1.0, 1.0]), atol=1e-12)
    eye_2 = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), ev_so.transports.shape)
    np.testing.assert_allclose(
        jnp.swapaxes(ev_so.transports, -1, -2) @ ev_so.transports, eye_2, atol=1e-12
    )

    empty_idx = jnp.zeros((0,), dtype=jnp.int32)
    for enforce_so in (False, True):
        ev_empty = procrustes_edge_transports(
            frames, empty_idx, empty_idx, enforce_so=enforce_so
        )
        validate_contract(ev_empty)
        assert ev_empty.transports.shape == (0, 2, 2)
        assert ev_empty.singular_values.shape == (0, 2)
        assert ev_empty.min_singular_value.shape == (0,)
        assert ev_empty.determinants.shape == (0,)
        assert ev_empty.orientation_reversing.shape == (0,)


def test_validation_errors_and_degenerate_neighborhood() -> None:
    points = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float64,
    )

    with pytest.raises(ValueError, match="bandwidth"):
        manifold_heat_kernel_graph(points, bandwidth=0.0)
    with pytest.raises(ValueError, match="bandwidth"):
        manifold_heat_kernel_graph(points, bandwidth=-1.0)
    with pytest.raises(ValueError, match="bandwidth"):
        manifold_heat_kernel_graph(points, bandwidth=math.nan)
    with pytest.raises(ValueError, match="alpha"):
        manifold_heat_kernel_graph(points, bandwidth=1.0, alpha=-0.1)
    with pytest.raises(ValueError, match="alpha"):
        manifold_heat_kernel_graph(points, bandwidth=1.0, alpha=1.2)
    with pytest.raises(ValueError, match="connectivity"):
        manifold_heat_kernel_graph(
            points,
            bandwidth=1.0,
            connectivity="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="symmetrization"):
        manifold_heat_kernel_graph(
            points,
            bandwidth=1.0,
            symmetrization="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="Cannot specify both"):
        manifold_heat_kernel_graph(
            jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64),
            bandwidth=1.0,
            connectivity="complete",
            manifold=SphereManifold(2),
            distance_fn=lambda x, y: jnp.linalg.norm(x - y),
        )
    with pytest.raises(ValueError, match="k"):
        manifold_heat_kernel_graph(points, bandwidth=1.0, connectivity="knn", k=0)
    with pytest.raises(ValueError, match="k"):
        manifold_heat_kernel_graph(points, bandwidth=1.0, connectivity="knn", k=4)
    with pytest.raises(ValueError, match="radius"):
        manifold_heat_kernel_graph(points, bandwidth=1.0, connectivity="radius")
    with pytest.raises(ValueError, match="radius"):
        manifold_heat_kernel_graph(
            points, bandwidth=1.0, connectivity="radius", radius=-0.5
        )

    with pytest.raises(ValueError, match="intrinsic_dim"):
        estimate_local_tangent_frames(points, 0)
    with pytest.raises(ValueError, match="intrinsic_dim"):
        estimate_local_tangent_frames(points, 3)
    with pytest.raises(ValueError, match="intrinsic_dim"):
        estimate_local_tangent_frames(points, 5)
    with pytest.raises(ValueError, match="at most one"):
        estimate_local_tangent_frames(points, 2, k=2, radius=1.0)

    # Isolated node in radius mode yields valid=False with finite orthonormal frame.
    isolated_res = estimate_local_tangent_frames(points, 2, radius=0.05)
    validate_contract(isolated_res)
    assert not bool(jnp.any(isolated_res.valid))
    assert bool(jnp.all(jnp.isfinite(isolated_res.frames)))
    assert bool(jnp.all(isolated_res.neighborhood_counts == 0))

    frames = jnp.zeros((2, 3, 2), dtype=jnp.float64)
    with pytest.raises(ValueError, match="entries must lie"):
        procrustes_edge_transports(
            frames,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([2], dtype=jnp.int32),
        )
    with pytest.raises(ValueError, match="same length"):
        procrustes_edge_transports(
            frames,
            jnp.asarray([0, 1], dtype=jnp.int32),
            jnp.asarray([1], dtype=jnp.int32),
        )
    with pytest.raises(ValueError, match="cannot exceed"):
        procrustes_edge_transports(
            jnp.zeros((2, 2, 3), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
        )
    with pytest.raises(TypeError, match="integer"):
        procrustes_edge_transports(
            frames,
            jnp.asarray([0.0], dtype=jnp.float64),
            jnp.asarray([1], dtype=jnp.int32),
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_strict_jax_dtype_preservation(dtype: jnp.dtype) -> None:
    points = jnp.asarray(_fibonacci_sphere(32), dtype=dtype)
    hk_res = manifold_heat_kernel_graph(
        points,
        bandwidth=0.2,
        connectivity="knn",
        k=6,
        alpha=1.0,
        belkin_niyogi_dim=2,
        volume=4.0 * math.pi,
    )
    assert hk_res.density.dtype == dtype
    assert hk_res.effective_neighbors.dtype == dtype
    assert hk_res.belkin_niyogi_scale.dtype == dtype
    assert hk_res.graph.edges["weight"].dtype == dtype

    frame_res = estimate_local_tangent_frames(points, 2, k=8)
    assert frame_res.frames.dtype == dtype
    assert frame_res.singular_values.dtype == dtype
    assert frame_res.explained_variance_ratio.dtype == dtype

    radius_frames = estimate_local_tangent_frames(points, 2, radius=1.1)
    assert radius_frames.frames.dtype == dtype
    assert radius_frames.singular_values.dtype == dtype

    sphere_res = manifold_heat_kernel_graph(
        points,
        bandwidth=0.2,
        connectivity="radius",
        radius=1.1,
        manifold=SphereManifold(3),
    )
    assert sphere_res.graph.edges["weight"].dtype == dtype
    assert sphere_res.density.dtype == dtype

    assert hk_res.graph.senders is not None
    assert hk_res.graph.receivers is not None
    ev = procrustes_edge_transports(
        frame_res.frames,
        hk_res.graph.senders,
        hk_res.graph.receivers,
        enforce_so=True,
    )
    assert ev.transports.dtype == dtype
    assert ev.singular_values.dtype == dtype
    assert ev.min_singular_value.dtype == dtype
    assert ev.determinants.dtype == dtype


def test_tangent_frames_sparse_large_n_parity_and_traced_guard() -> None:
    points_f64 = jnp.asarray(_fibonacci_sphere(48), dtype=jnp.float64)
    points_f32 = points_f64.astype(jnp.float32)

    # Sparse concrete fallback (n > max_complete_nodes) matches dense path in both kNN and radius modes.
    for pts, atol in ((points_f64, 1e-12), (points_f32, 1e-5)):
        dense_k = estimate_local_tangent_frames(pts, 2, k=10, max_complete_nodes=128)
        sparse_k = estimate_local_tangent_frames(pts, 2, k=10, max_complete_nodes=16)
        validate_contract(sparse_k)
        assert sparse_k.frames.dtype == pts.dtype
        np.testing.assert_allclose(sparse_k.frames, dense_k.frames, atol=atol)
        np.testing.assert_allclose(
            sparse_k.singular_values, dense_k.singular_values, atol=atol
        )
        np.testing.assert_array_equal(
            sparse_k.neighborhood_counts, dense_k.neighborhood_counts
        )
        np.testing.assert_array_equal(sparse_k.valid, dense_k.valid)

        dense_r = estimate_local_tangent_frames(
            pts, 2, radius=0.8, bandwidth=0.05, max_complete_nodes=128
        )
        sparse_r = estimate_local_tangent_frames(
            pts, 2, radius=0.8, bandwidth=0.05, max_complete_nodes=16
        )
        validate_contract(sparse_r)
        assert sparse_r.frames.dtype == pts.dtype
        np.testing.assert_allclose(sparse_r.frames, dense_r.frames, atol=atol)
        np.testing.assert_allclose(
            sparse_r.singular_values, dense_r.singular_values, atol=atol
        )
        np.testing.assert_array_equal(
            sparse_r.neighborhood_counts, dense_r.neighborhood_counts
        )
        np.testing.assert_array_equal(sparse_r.valid, dense_r.valid)

    # Sparse radius path handles isolated points (zero neighbors) cleanly.
    sparse_empty = estimate_local_tangent_frames(
        points_f64, 2, radius=1e-4, max_complete_nodes=16
    )
    validate_contract(sparse_empty)
    assert not bool(jnp.any(sparse_empty.valid))
    assert bool(jnp.all(sparse_empty.neighborhood_counts == 0))
    assert bool(jnp.all(jnp.isfinite(sparse_empty.frames)))

    # Traced mode succeeds when n <= max_complete_nodes and fails closed when n > max_complete_nodes.
    small_pts = jnp.asarray(_fibonacci_sphere(16), dtype=jnp.float64)
    jit_k = eqx.filter_jit(
        lambda p: estimate_local_tangent_frames(p, 2, k=6, max_complete_nodes=16)
    )(small_pts)
    eager_k = estimate_local_tangent_frames(small_pts, 2, k=6, max_complete_nodes=16)
    np.testing.assert_allclose(jit_k.frames, eager_k.frames, atol=1e-12)

    jit_r = eqx.filter_jit(
        lambda p: estimate_local_tangent_frames(p, 2, radius=1.2, max_complete_nodes=16)
    )(small_pts)
    eager_r = estimate_local_tangent_frames(
        small_pts, 2, radius=1.2, max_complete_nodes=16
    )
    np.testing.assert_allclose(jit_r.frames, eager_r.frames, atol=1e-12)

    with pytest.raises(ValueError, match="max_complete_nodes"):
        eqx.filter_jit(
            lambda p: estimate_local_tangent_frames(p, 2, k=6, max_complete_nodes=16)
        )(points_f64)
    with pytest.raises(ValueError, match="max_complete_nodes"):
        eqx.filter_jit(
            lambda p: estimate_local_tangent_frames(
                p, 2, radius=0.8, max_complete_nodes=16
            )
        )(points_f64)


def test_tangent_frames_scale_and_dtype_relative_singularity_detection() -> None:
    # 1. float32 collinear 1D line tilted off-axis in R^3: transverse roundoff noise
    #    (~1e-8) must be detected as rank-deficient when estimating intrinsic_dim=2.
    t = jnp.linspace(-2.0, 2.0, 24, dtype=jnp.float32)
    direction = jnp.asarray([1.0, math.sqrt(2.0), math.sqrt(3.0)], dtype=jnp.float32)
    direction = direction / jnp.linalg.norm(direction)
    collinear_f32 = t[:, None] * direction[None, :]
    collinear_res = estimate_local_tangent_frames(collinear_f32, 2, k=8)
    validate_contract(collinear_res)
    assert collinear_res.frames.dtype == jnp.dtype(jnp.float32)
    assert not bool(jnp.any(collinear_res.valid))

    # 2. 1e-13-scaled float64 2D manifold: well-conditioned relative to its scale
    #    must report valid=True and accurate tangent planes (both 1-ring radius and kNN).
    scale = jnp.asarray(1e-13, dtype=jnp.float64)
    unit_ico = jnp.asarray(_icosphere_level1(), dtype=jnp.float64)
    tiny_ico = scale * unit_ico
    tiny_radius_res = estimate_local_tangent_frames(tiny_ico, 2, radius=0.7e-13)
    validate_contract(tiny_radius_res)
    assert bool(jnp.all(tiny_radius_res.valid))
    normal_dots = jnp.sum(tiny_radius_res.frames * unit_ico[:, :, None], axis=1)
    assert float(jnp.max(jnp.abs(normal_dots))) < 1e-12

    unit_fib = jnp.asarray(_fibonacci_sphere(64), dtype=jnp.float64)
    unit_k_res = estimate_local_tangent_frames(unit_fib, 2, k=10)
    tiny_k_res = estimate_local_tangent_frames(scale * unit_fib, 2, k=10)
    validate_contract(tiny_k_res)
    assert bool(jnp.all(tiny_k_res.valid))
    unit_proj = unit_k_res.frames @ jnp.swapaxes(unit_k_res.frames, -1, -2)
    tiny_proj = tiny_k_res.frames @ jnp.swapaxes(tiny_k_res.frames, -1, -2)
    np.testing.assert_allclose(tiny_proj, unit_proj, atol=1e-11)


def test_manifold_heat_kernel_jit_traced_validation_and_artifact_registration() -> None:
    # Artifact registrations for all three manifold-graph result types.
    for cls in (
        ManifoldHeatKernelResult,
        LocalTangentFrameResult,
        ProcrustesTransportEvidence,
    ):
        expected_id = f"phydrax.graph.manifold:{cls.__name__}"
        assert artifact_value_id(cls) == expected_id
        assert artifact_value(expected_id) is cls

    points = jnp.asarray(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        dtype=jnp.float64,
    )

    # connectivity='complete' executes cleanly under jax.jit and matches eager output.
    @eqx.filter_jit
    def jit_complete(pts: jax.Array) -> ManifoldHeatKernelResult:
        return manifold_heat_kernel_graph(
            pts, bandwidth=0.5, connectivity="complete", alpha=0.5
        )

    jit_res = jit_complete(points)
    eager_res = manifold_heat_kernel_graph(
        points, bandwidth=0.5, connectivity="complete", alpha=0.5
    )
    np.testing.assert_array_equal(jit_res.graph.senders, eager_res.graph.senders)
    np.testing.assert_array_equal(jit_res.graph.receivers, eager_res.graph.receivers)
    np.testing.assert_allclose(
        jit_res.graph.edges["weight"], eager_res.graph.edges["weight"], atol=1e-14
    )
    np.testing.assert_allclose(jit_res.density, eager_res.density, atol=1e-14)

    # Traced knn / radius fail explicitly with TypeError (not ConcretizationTypeError).
    with pytest.raises(TypeError, match="concrete points"):
        eqx.filter_jit(
            lambda p: manifold_heat_kernel_graph(
                p, bandwidth=0.5, connectivity="knn", k=2
            )
        )(points)
    with pytest.raises(TypeError, match="concrete points"):
        eqx.filter_jit(
            lambda p: manifold_heat_kernel_graph(
                p, bandwidth=0.5, connectivity="radius", radius=1.5
            )
        )(points)

    # Traced non-finite points and invalid distance_fn fail closed via eqx.error_if.
    bad_points = points.at[0, 0].set(jnp.nan)
    with pytest.raises(eqx.EquinoxRuntimeError, match="finite"):
        jax.block_until_ready(jit_complete(bad_points).density)

    sphere_pts = jnp.asarray(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=jnp.float64
    )
    bad_sphere = sphere_pts.at[0, 0].set(jnp.inf)

    @eqx.filter_jit
    def jit_sphere(pts: jax.Array) -> ManifoldHeatKernelResult:
        return manifold_heat_kernel_graph(
            pts, bandwidth=0.5, connectivity="complete", manifold=SphereManifold(2)
        )

    with pytest.raises(eqx.EquinoxRuntimeError, match="finite"):
        jax.block_until_ready(jit_sphere(bad_sphere).density)

    @eqx.filter_jit
    def jit_negative_dist(pts: jax.Array) -> ManifoldHeatKernelResult:
        return manifold_heat_kernel_graph(
            pts,
            bandwidth=0.5,
            connectivity="complete",
            distance_fn=lambda x, y: -jnp.linalg.norm(x - y),
        )

    with pytest.raises(eqx.EquinoxRuntimeError, match="nonnegative"):
        jax.block_until_ready(jit_negative_dist(points).density)

    @eqx.filter_jit
    def jit_frames(pts: jax.Array) -> LocalTangentFrameResult:
        return estimate_local_tangent_frames(pts, 1, k=2)

    with pytest.raises(eqx.EquinoxRuntimeError, match="finite"):
        jax.block_until_ready(jit_frames(bad_points).frames)
