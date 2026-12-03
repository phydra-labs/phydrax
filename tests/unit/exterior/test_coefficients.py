#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax.exterior as exterior
from phydrax.discretization import cubical_cell_complex, simplicial_cell_complex
from phydrax.discretization._topology import (
    CellComplexTopology,
    EntitySet,
    OrientedIncidence,
)
from phydrax.exterior._coefficients import (
    bloch_coefficient_system,
    CoefficientSystem,
    curvature_evidence,
    graph_to_coefficient_system,
    normalized_sheaf_laplacian,
    orientation_coefficient_system,
    sheaf_laplacian,
    SheafNormalization,
    twisted_differential,
)
from phydrax.graph import graph_to_cochain_complex, GraphIR
from phydrax.linalg import (
    ArraySpace,
    LocalBlockDiagonalLinearOperator,
    OperatorPairing,
)
from phydrax.sparse import EdgeRelation


def test_bloch_circle_has_shifted_spectrum_and_wrap_holonomy() -> None:
    count = 7
    wave = 0.23
    system = bloch_coefficient_system(
        cubical_cell_complex((count,), periodic=True), jnp.asarray([wave])
    )
    derivative = twisted_differential(system, 0).as_dense()
    expected = -np.eye(count, dtype=np.complex128)
    expected[np.arange(count - 1), np.arange(1, count)] = 1.0
    expected[-1, 0] = np.exp(1j * wave * count)
    np.testing.assert_allclose(derivative, expected, atol=1e-14)
    frequencies = (2 * np.pi * np.arange(count) + wave * count) / count
    laplacian = sheaf_laplacian(system, 0)
    eigenvalues = np.linalg.eigvalsh(
        np.asarray(laplacian.mv_block(jnp.eye(count, dtype=jnp.complex128)))
    )
    np.testing.assert_allclose(
        eigenvalues, np.sort(4 * np.sin(frequencies / 2) ** 2), atol=1e-12
    )
    assert eigenvalues[0] > 0.01


def test_bloch_torus_is_flat_with_nontrivial_global_holonomy() -> None:
    cubical = cubical_cell_complex((3, 4, 3), periodic=True)
    system = bloch_coefficient_system(cubical, jnp.asarray([0.13, -0.29, 0.41]))
    evidence = eqx.filter_jit(curvature_evidence)(system)
    np.testing.assert_allclose(evidence.residual_norms, 0.0, atol=2e-14)
    assert bool(evidence.flat)
    values = jnp.arange(system.spaces[0].size, dtype=jnp.float64).astype(jnp.complex128)
    np.testing.assert_allclose(
        eqx.filter_jit(lambda s, v: s.chain_residual(0, v))(system, values),
        0.0,
        atol=1e-12,
    )


def _triangle() -> CellComplexTopology:
    return simplicial_cell_complex(
        (
            np.asarray([[0], [1], [2]], dtype=np.int32),
            np.asarray([[0, 1], [0, 2], [1, 2]], dtype=np.int32),
            np.asarray([[0, 1, 2]], dtype=np.int32),
        )
    )


def test_real_transport_preserves_complex_fibers_in_mixed_connection() -> None:
    topology = _triangle()
    system = CoefficientSystem(
        topology,
        (
            jnp.ones(topology.incidences[0].relation.route_shape, dtype=jnp.float64),
            jnp.full(
                topology.incidences[1].relation.route_shape, 1j, dtype=jnp.complex128
            ),
        ),
    )
    values = jnp.asarray([1j, 2j, 4j], dtype=jnp.complex128)
    np.testing.assert_array_equal(system.exterior_derivative(0, values), [1j, 3j, 2j])


def test_matrix_connection_curvature_is_holonomy_minus_identity() -> None:
    topology = _triangle()
    identity = np.eye(2, dtype=np.complex128)
    first = np.asarray([[0, 1], [-1, 0]], dtype=np.complex128)
    second = np.diag(np.exp(1j * np.asarray([0.4, -0.4])))
    edge_links = (first, identity, second)
    incidence = topology.incidences[0]
    routes = np.broadcast_to(identity, incidence.relation.route_shape + (2, 2)).copy()
    for index, (edge, sign) in enumerate(
        zip(
            np.asarray(incidence.relation.target_indices),
            np.asarray(incidence.signs),
            strict=True,
        )
    ):
        if sign > 0:
            routes[index] = edge_links[int(edge)]
    face_incidence = topology.incidences[1]
    face_routes = np.broadcast_to(
        identity, face_incidence.relation.route_shape + (2, 2)
    ).copy()
    face_routes[np.asarray(face_incidence.relation.source_indices) == 2] = first
    system = CoefficientSystem(topology, (routes, face_routes))
    evidence = curvature_evidence(system)
    expected = np.zeros((2, 6), dtype=np.complex128)
    expected[:, 4:] = first @ second - identity
    np.testing.assert_allclose(evidence.operators[0].as_dense(), expected, atol=1e-14)
    np.testing.assert_allclose(
        evidence.residual_norms, [np.linalg.norm(first @ second - identity)], atol=1e-14
    )
    assert not bool(evidence.flat)


def test_flat_matrix_gauge_change_preserves_chain_and_laplacian_pairing() -> None:
    topology = _triangle()
    angles = (
        np.asarray([0.1, -0.4, 0.8]),
        np.asarray([0.2, 0.7, -0.3]),
        np.asarray([0.6]),
    )
    frames = tuple(
        np.stack([np.diag(np.exp(1j * np.asarray([angle, -angle]))) for angle in degree])
        for degree in angles
    )
    transports = tuple(
        frames[degree + 1][np.asarray(incidence.relation.target_indices)]
        @ np.swapaxes(
            np.conj(frames[degree][np.asarray(incidence.relation.source_indices)]), -1, -2
        )
        for degree, incidence in enumerate(topology.incidences)
    )
    system = CoefficientSystem(topology, transports)
    assert bool(curvature_evidence(system).flat)
    value = jnp.asarray([1 + 2j, 3 - 1j, -2 + 1j, 0.4j, -1j, 2.0], dtype=jnp.complex128)
    laplacian = sheaf_laplacian(system, 1)
    quadratic = jnp.vdot(value, laplacian.mv(value))
    lower = twisted_differential(system, 0).adjoint_mv(value)
    upper = twisted_differential(system, 1).mv(value)
    np.testing.assert_allclose(
        quadratic, jnp.vdot(lower, lower) + jnp.vdot(upper, upper), atol=1e-12
    )


def test_prepared_coefficient_refresh_differentiates_without_rebinding() -> None:
    cubical = cubical_cell_complex((5,), periodic=True)
    base = bloch_coefficient_system(cubical, jnp.asarray([0.2]), key="circle-binding")
    incidence = cubical.topology.incidences[0]
    wraps = (np.asarray(incidence.relation.target_indices) == 4) & (
        np.asarray(incidence.signs) > 0
    )
    vector = jnp.asarray([1, 2, 3, 4, 5], dtype=jnp.complex128)

    def energy(wave: Array) -> Array:
        transports = jnp.exp(1j * wave * 5 * jnp.asarray(wraps))
        refreshed = base.refresh((transports,))
        result = refreshed.exterior_derivative(0, vector)
        return jnp.real(jnp.vdot(result, result))

    derivative = jax.jit(jax.grad(energy))(jnp.asarray(0.2))
    np.testing.assert_allclose(derivative, 50 * np.sin(1.0), atol=1e-12)
    refreshed = base.refresh((jnp.exp(1j * 0.3 * 5 * jnp.asarray(wraps)),))
    assert refreshed.system_id == base.system_id


def _klein_bottle() -> CellComplexTopology:
    nx, ny = 3, 4

    def vertex(x: int, y: int) -> int:
        return x * ny + y % ny

    def horizontal(x: int, y: int) -> int:
        return x * ny + y % ny

    def vertical(x: int, y: int) -> int:
        return nx * ny + x * ny + y % ny

    entities = tuple(
        EntitySet(f"klein_{degree}", degree, np.arange(count, dtype=np.int64))
        for degree, count in enumerate((nx * ny, 2 * nx * ny, nx * ny))
    )
    sources: list[int] = []
    targets: list[int] = []
    signs: list[float] = []
    for x in range(nx):
        for y in range(ny):
            head = vertex(x + 1, y) if x < nx - 1 else vertex(0, -y)
            for edge, tail, tip in (
                (horizontal(x, y), vertex(x, y), head),
                (vertical(x, y), vertex(x, y), vertex(x, y + 1)),
            ):
                sources.extend((tail, tip))
                targets.extend((edge, edge))
                signs.extend((-1.0, 1.0))
    edge_relation = EdgeRelation(
        np.asarray(sources, dtype=np.int32),
        np.asarray(targets, dtype=np.int32),
        source_size=entities[0].count,
        target_size=entities[1].count,
    )
    edge_incidence = OrientedIncidence(
        1, entities[0], entities[1], edge_relation, np.asarray(signs, dtype=np.float64)
    )
    sources = []
    targets = []
    signs = []
    for x in range(nx):
        for y in range(ny):
            right = vertical(x + 1, y) if x < nx - 1 else vertical(0, -y - 1)
            sources.extend(
                (horizontal(x, y), right, horizontal(x, y + 1), vertical(x, y))
            )
            targets.extend((vertex(x, y),) * 4)
            signs.extend((1.0, 1.0 if x < nx - 1 else -1.0, -1.0, -1.0))
    face_relation = EdgeRelation(
        np.asarray(sources, dtype=np.int32),
        np.asarray(targets, dtype=np.int32),
        source_size=entities[1].count,
        target_size=entities[2].count,
    )
    face_incidence = OrientedIncidence(
        2, entities[1], entities[2], face_relation, np.asarray(signs, dtype=np.float64)
    )
    return CellComplexTopology(entities, (edge_incidence, face_incidence))


def test_klein_bottle_orientation_coefficients_restore_top_class() -> None:
    topology = _klein_bottle()
    ordinary = np.asarray(topology.incidences[1].exterior_derivative().as_dense())
    twisted = orientation_coefficient_system(topology)
    assert topology.entity_sets[2].count - np.linalg.matrix_rank(ordinary) == 0
    assert (
        topology.entity_sets[2].count
        - np.linalg.matrix_rank(np.asarray(twisted_differential(twisted, 1).as_dense()))
        == 1
    )
    assert bool(curvature_evidence(twisted).flat)
    assert (
        np.linalg.matrix_rank(np.asarray(twisted_differential(twisted, 0).as_dense()))
        == topology.entity_sets[0].count
    )


def test_klein_polygon_occurrences_encode_orientation_character() -> None:
    entities = tuple(
        EntitySet(f"klein_polygon_{degree}", degree, np.arange(count, dtype=np.int64))
        for degree, count in enumerate((1, 2, 1))
    )
    edges = OrientedIncidence(
        1,
        entities[0],
        entities[1],
        EdgeRelation(
            np.asarray([0, 0, 0, 0], dtype=np.int32),
            np.asarray([0, 0, 1, 1], dtype=np.int32),
            source_size=1,
            target_size=2,
        ),
        np.asarray([-1, 1, -1, 1], dtype=np.float64),
    )
    faces = OrientedIncidence(
        2,
        entities[1],
        entities[2],
        EdgeRelation(
            np.asarray([0, 1, 0, 1], dtype=np.int32),
            np.asarray([0, 0, 0, 0], dtype=np.int32),
            source_size=2,
            target_size=1,
        ),
        np.asarray([1, 1, -1, 1], dtype=np.float64),
    )
    topology = CellComplexTopology(entities, (edges, faces))
    system = orientation_coefficient_system(topology)
    np.testing.assert_array_equal(twisted_differential(system, 0).as_dense(), [[0], [-2]])
    np.testing.assert_array_equal(twisted_differential(system, 1).as_dense(), [[0, 0]])
    assert bool(curvature_evidence(system).flat)


def _rotation2(angle: float, /) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray([[c, -s], [s, c]], dtype=np.float64)


def _reciprocal_graph(
    num_nodes: int,
    undirected_edges: tuple[tuple[int, int], ...],
    /,
    *,
    edge_weights: tuple[float, ...] | None = None,
    weight_key: str | None = None,
) -> GraphIR:
    senders: list[int] = []
    receivers: list[int] = []
    weights: list[float] = []
    for index, (u, v) in enumerate(undirected_edges):
        senders.extend((u, v))
        receivers.extend((v, u))
        if edge_weights is not None:
            weights.extend((edge_weights[index], edge_weights[index]))
    edges: dict[str, Array] | Array | None = None
    if edge_weights is not None:
        weight_array = jnp.asarray(weights, dtype=jnp.float64)
        edges = weight_array if weight_key is None else {weight_key: weight_array}
    return GraphIR(
        nodes=jnp.zeros((num_nodes, 1), dtype=jnp.float64),
        edges=edges,
        senders=jnp.asarray(senders, dtype=jnp.int32),
        receivers=jnp.asarray(receivers, dtype=jnp.int32),
        n_node=jnp.asarray([num_nodes], dtype=jnp.int32),
        n_edge=jnp.asarray([len(senders)], dtype=jnp.int32),
    )


def _dense_reference_normalized(
    raw: np.ndarray,
    num_cells: int,
    rank: int,
    /,
    *,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent dense NumPy oracle for Euclidean-paired block normalization."""
    inv_sqrt_blocks: list[np.ndarray] = []
    inv_blocks: list[np.ndarray] = []
    for cell in range(num_cells):
        sl = slice(cell * rank, (cell + 1) * rank)
        block = 0.5 * (raw[sl, sl] + raw[sl, sl].conj().T)
        evals, evecs = np.linalg.eigh(block)
        active = evals > tolerance
        inv_sqrt_vals = np.where(active, 1.0 / np.sqrt(np.where(active, evals, 1.0)), 0.0)
        inv_vals = np.where(active, 1.0 / np.where(active, evals, 1.0), 0.0)
        inv_sqrt_blocks.append((evecs * inv_sqrt_vals[None, :]) @ evecs.conj().T)
        inv_blocks.append((evecs * inv_vals[None, :]) @ evecs.conj().T)
    size = num_cells * rank
    d_inv_sqrt = np.zeros((size, size), dtype=raw.dtype)
    d_inv = np.zeros((size, size), dtype=raw.dtype)
    for cell in range(num_cells):
        sl = slice(cell * rank, (cell + 1) * rank)
        d_inv_sqrt[sl, sl] = inv_sqrt_blocks[cell]
        d_inv[sl, sl] = inv_blocks[cell]
    return d_inv_sqrt @ raw @ d_inv_sqrt, d_inv @ raw


def test_normalized_sheaf_laplacian_none_matches_sheaf_laplacian() -> None:
    topology = _triangle()
    transports = (
        jnp.ones(topology.incidences[0].relation.route_shape + (2, 2), dtype=jnp.float64),
        jnp.ones(topology.incidences[1].relation.route_shape + (2, 2), dtype=jnp.float64),
    )
    system = CoefficientSystem(topology, transports)
    for degree in (0, 1, 2):
        raw = sheaf_laplacian(system, degree)
        none_norm = normalized_sheaf_laplacian(system, degree, normalization="none")
        size = system.spaces[degree].size
        basis = jnp.eye(size, dtype=jnp.float64)
        np.testing.assert_allclose(
            np.asarray(none_norm.mv_block(basis)),
            np.asarray(raw.mv_block(basis)),
            atol=1e-14,
        )


def test_normalized_sheaf_laplacian_unitary_spectrum_and_rw_parity() -> None:
    graph = _reciprocal_graph(4, ((0, 1), (1, 2), (2, 3), (0, 3), (0, 2)))
    transports = jnp.stack(
        [
            _rotation2(0.35),
            _rotation2(-0.8),
            _rotation2(1.1),
            _rotation2(0.5),
            _rotation2(-0.4),
        ]
    )
    system = graph_to_coefficient_system(graph, transports)
    size = system.spaces[0].size
    sym = normalized_sheaf_laplacian(system, 0, normalization="symmetric")
    rw = normalized_sheaf_laplacian(system, 0, normalization="random_walk")

    assert sym.properties.self_adjoint
    assert sym.properties.positive_semidefinite
    assert sym.properties.certifies("self_adjoint")
    assert sym.properties.certifies("positive_semidefinite")

    sym_dense = np.asarray(sym.mv_block(jnp.eye(size, dtype=jnp.float64)))
    rw_dense = np.asarray(rw.mv_block(jnp.eye(size, dtype=jnp.float64)))
    np.testing.assert_allclose(sym_dense, sym_dense.T, atol=1e-13)
    for node in range(4):
        sl = slice(2 * node, 2 * (node + 1))
        np.testing.assert_allclose(sym_dense[sl, sl], np.eye(2), atol=1e-13)
        np.testing.assert_allclose(rw_dense[sl, sl], np.eye(2), atol=1e-13)

    sym_eigs = np.linalg.eigvalsh(sym_dense)
    rw_eigs_raw = np.linalg.eigvals(rw_dense)
    assert np.all(sym_eigs >= -1e-12)
    assert np.all(sym_eigs <= 2.0 + 1e-12)
    np.testing.assert_allclose(np.imag(rw_eigs_raw), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.sort(np.real(rw_eigs_raw)), sym_eigs, atol=1e-12)

    vector = jnp.linspace(-1.0, 2.0, size, dtype=jnp.float64).reshape((4, 2))
    np.testing.assert_allclose(
        np.asarray(eqx.filter_jit(sym.mv)(vector)),
        (sym_dense @ np.asarray(vector).reshape((-1,))).reshape((4, 2)),
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(sym.adjoint_mv(vector)),
        np.asarray(sym.mv(vector)),
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(rw.transpose_mv(vector)),
        (rw_dense.T @ np.asarray(vector).reshape((-1,))).reshape((4, 2)),
        atol=1e-13,
    )


def test_normalized_sheaf_laplacian_isolated_zero_degree_vertex_clean() -> None:
    # Vertex 2 is isolated (degree 0); vertices 0, 1, 3 form a triangle.
    graph = _reciprocal_graph(4, ((0, 1), (1, 3), (0, 3)))
    transports = jnp.stack([_rotation2(0.4), _rotation2(-0.6), _rotation2(0.9)])
    system = graph_to_coefficient_system(graph, transports, key="isolated-test")

    sym = normalized_sheaf_laplacian(system, 0, normalization="symmetric")
    rw = normalized_sheaf_laplacian(system, 0, normalization="random_walk")
    size = system.spaces[0].size
    sym_dense = np.asarray(sym.mv_block(jnp.eye(size, dtype=jnp.float64)))
    rw_dense = np.asarray(rw.mv_block(jnp.eye(size, dtype=jnp.float64)))

    assert np.all(np.isfinite(sym_dense))
    assert np.all(np.isfinite(rw_dense))
    isolated = slice(4, 6)
    np.testing.assert_array_equal(sym_dense[isolated, :], 0.0)
    np.testing.assert_array_equal(sym_dense[:, isolated], 0.0)
    np.testing.assert_array_equal(rw_dense[isolated, :], 0.0)
    np.testing.assert_array_equal(rw_dense[:, isolated], 0.0)

    sym_eigs = np.linalg.eigvalsh(sym_dense)
    rw_eigs = np.sort(np.real(np.linalg.eigvals(rw_dense)))
    np.testing.assert_allclose(sym_eigs, rw_eigs, atol=1e-12)
    assert np.all(sym_eigs >= -1e-12)
    assert np.all(sym_eigs <= 2.0 + 1e-12)

    # Differentiating with an isolated zero-degree vertex must remain finite (no NaN grad).
    probe = jnp.arange(1, size + 1, dtype=jnp.float64).reshape((4, 2))

    def energy(angles: Array) -> Array:
        cos_a, sin_a = jnp.cos(angles), jnp.sin(angles)
        rot = jnp.stack(
            [jnp.stack([cos_a, -sin_a], axis=-1), jnp.stack([sin_a, cos_a], axis=-1)],
            axis=-2,
        )
        sheaf = graph_to_coefficient_system(graph, rot, key="isolated-grad")
        lap = normalized_sheaf_laplacian(sheaf, 0, normalization="symmetric")
        return jnp.sum(probe * lap.mv(probe))

    grad = eqx.filter_jit(jax.grad(energy))(jnp.asarray([0.4, -0.6, 0.9]))
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_normalized_sheaf_laplacian_general_rectangular_non_unitary_restrictions() -> (
    None
):
    # Path 0 - 1 - 2 with vertex rank d_v = 3 and edge rank d_e = 2:
    # interior vertex 1 has full-rank non-scalar SPD D_1 (3x3), while leaf
    # vertices 0 and 2 have rank-2 PSD degree blocks in R^3.
    graph = _reciprocal_graph(3, ((0, 1), (1, 2)))
    restrictions = jnp.asarray(
        [
            [[1.2, -0.4, 0.3], [0.2, 1.5, -0.7]],  # F_{0 <= (0,1)}
            [[0.8, 0.5, -0.6], [-0.3, 1.1, 0.9]],  # F_{1 <= (0,1)}
            [[0.4, -0.9, 1.3], [1.4, 0.2, 0.5]],  # F_{1 <= (1,2)}
            [[-0.7, 0.8, 0.6], [0.5, -1.2, 0.4]],  # F_{2 <= (1,2)}
        ],
        dtype=jnp.float64,
    )
    system = graph_to_coefficient_system(graph, restrictions)
    size = system.spaces[0].size
    raw_dense = np.asarray(
        sheaf_laplacian(system, 0).mv_block(jnp.eye(size, dtype=jnp.float64))
    )
    # Confirm D_1 is genuinely non-scalar SPD.
    d1 = raw_dense[3:6, 3:6]
    assert np.linalg.norm(d1 - np.diag(np.diag(d1))) > 0.1

    expected_sym, expected_rw = _dense_reference_normalized(raw_dense, 3, 3)
    sym = normalized_sheaf_laplacian(system, 0, normalization="symmetric")
    rw = normalized_sheaf_laplacian(system, 0, normalization="random_walk")
    sym_dense = np.asarray(sym.mv_block(jnp.eye(size, dtype=jnp.float64)))
    rw_dense = np.asarray(rw.mv_block(jnp.eye(size, dtype=jnp.float64)))

    np.testing.assert_allclose(sym_dense, expected_sym, atol=1e-12)
    np.testing.assert_allclose(rw_dense, expected_rw, atol=1e-12)

    sym_eigs = np.linalg.eigvalsh(sym_dense)
    rw_eigs = np.sort(np.real(np.linalg.eigvals(rw_dense)))
    assert np.all(sym_eigs >= -1e-12)
    assert np.all(sym_eigs <= 2.0 + 1e-12)
    np.testing.assert_allclose(sym_eigs, rw_eigs, atol=1e-12)


def test_normalized_sheaf_laplacian_higher_degree_and_duplicate_routes() -> None:
    topology = _triangle()
    edge_routes = np.asarray(
        [
            [[1.1, 0.2j], [-0.3j, 0.9]],
            [[0.8, -0.4], [0.5j, 1.3]],
            [[1.0, 0.3], [0.2, 1.2]],
            [[0.9j, -0.5], [0.4, 0.7]],
            [[1.2, 0.1j], [-0.2, 1.1]],
            [[0.7, 0.6], [-0.4j, 1.0]],
        ],
        dtype=np.complex128,
    )
    face_routes = np.asarray(
        [
            [[1.3, -0.2j], [0.4, 0.8]],
            [[0.9, 0.5], [-0.3j, 1.1]],
            [[1.1j, 0.3], [0.2, 0.9]],
        ],
        dtype=np.complex128,
    )
    system = CoefficientSystem(topology, (edge_routes, face_routes))

    for degree in (0, 1, 2):
        size = system.spaces[degree].size
        num_cells = topology.entity_sets[degree].count
        raw_dense = np.asarray(
            sheaf_laplacian(system, degree).mv_block(jnp.eye(size, dtype=jnp.complex128))
        )
        expected_sym, expected_rw = _dense_reference_normalized(raw_dense, num_cells, 2)
        sym = normalized_sheaf_laplacian(system, degree, normalization="symmetric")
        rw = normalized_sheaf_laplacian(system, degree, normalization="random_walk")
        sym_dense = np.asarray(sym.mv_block(jnp.eye(size, dtype=jnp.complex128)))
        rw_dense = np.asarray(rw.mv_block(jnp.eye(size, dtype=jnp.complex128)))
        np.testing.assert_allclose(sym_dense, expected_sym, atol=1e-12)
        np.testing.assert_allclose(rw_dense, expected_rw, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(sym_dense),
            np.sort(np.real(np.linalg.eigvals(rw_dense))),
            atol=1e-12,
        )

    # Duplicate (source, target) routes on a 1-vertex presentation must coalesce
    # before forming D_c so cancelling routes give D_c = 0 cleanly.
    vertices = EntitySet("v", 0, np.asarray([0], dtype=np.int32))
    edges = EntitySet("e", 1, np.asarray([0], dtype=np.int32))
    inc = OrientedIncidence(
        1,
        vertices,
        edges,
        EdgeRelation(
            np.asarray([0, 0], dtype=np.int32),
            np.asarray([0, 0], dtype=np.int32),
            source_size=1,
            target_size=1,
        ),
        np.asarray([-1.0, 1.0], dtype=np.float64),
    )
    loop_system = CoefficientSystem(
        CellComplexTopology((vertices, edges), (inc,)),
        (jnp.ones((2, 1, 1), dtype=jnp.float64),),
    )
    loop_sym = normalized_sheaf_laplacian(loop_system, 0, normalization="symmetric")
    np.testing.assert_allclose(
        np.asarray(loop_sym.mv_block(jnp.eye(1, dtype=jnp.float64))), 0.0, atol=1e-14
    )


def test_graph_to_coefficient_system_canonical_ordering_weights_and_measures() -> None:
    # Unsorted input edges: canonical u < v ordering must yield (0, 1), (0, 2), (1, 2).
    graph = GraphIR(
        nodes=jnp.zeros((3, 1), dtype=jnp.float64),
        edges={"w": jnp.asarray([3.0, 3.0, 1.5, 1.5, 2.0, 2.0], dtype=jnp.float64)},
        senders=jnp.asarray([2, 1, 2, 0, 1, 0], dtype=jnp.int32),
        receivers=jnp.asarray([1, 2, 0, 2, 0, 1], dtype=jnp.int32),
        n_node=jnp.asarray([3], dtype=jnp.int32),
        n_edge=jnp.asarray([6], dtype=jnp.int32),
    )
    # Scalar identity transports reproduce graph_to_cochain_complex Hodge Laplacian.
    cochain = graph_to_cochain_complex(graph, edge_weight_key="w", node_measure="degree")
    scalar_sheaf = graph_to_coefficient_system(
        graph,
        jnp.ones((3, 1, 1), dtype=jnp.float64),
        edge_weight_key="w",
        node_measure="degree",
    )
    assert scalar_sheaf.topology.topology_id == cochain.topology.topology_id
    values = jnp.asarray([1.0, -2.5, 4.0], dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(sheaf_laplacian(scalar_sheaf, 0).mv(values[:, None])).reshape((-1,)),
        np.asarray(cochain.hodge_laplacian(0, values)),
        atol=1e-13,
    )

    # Endpoint transports (E, d, d): (d_0 x)_e = P_{v -> u} x_v - x_u with u < v.
    # Canonical order: e0=(0,1) w=2.0, e1=(0,2) w=1.5, e2=(1,2) w=3.0.
    p01, p02, p12 = _rotation2(0.3), _rotation2(-0.5), _rotation2(0.8)
    edge_weights = jnp.asarray([2.0, 1.5, 3.0], dtype=jnp.float64)
    system = graph_to_coefficient_system(
        graph,
        jnp.stack([p01, p02, p12]),
        edge_weights=edge_weights,
    )
    x = jnp.asarray([[1.0, -0.5], [0.3, 2.0], [-1.2, 0.7]], dtype=jnp.float64)
    d0x = np.asarray(twisted_differential(system, 0).mv(x))
    expected_d0x = np.stack(
        [
            p01 @ np.asarray(x[1]) - np.asarray(x[0]),
            p02 @ np.asarray(x[2]) - np.asarray(x[0]),
            p12 @ np.asarray(x[2]) - np.asarray(x[1]),
        ]
    )
    np.testing.assert_allclose(d0x, expected_d0x, atol=1e-13)
    lap = sheaf_laplacian(system, 0)
    energy = system.spaces[0].inner(x, lap.mv(x))
    expected_energy = np.sum(np.asarray(edge_weights) * np.sum(expected_d0x**2, axis=1))
    np.testing.assert_allclose(np.asarray(energy), expected_energy, atol=1e-13)

    # undirected_once semantics and edgeless graph with d > 1 both work cleanly.
    undirected = GraphIR(
        nodes=jnp.zeros((2, 1), dtype=jnp.float64),
        senders=jnp.asarray([1], dtype=jnp.int32),
        receivers=jnp.asarray([0], dtype=jnp.int32),
        n_node=jnp.asarray([2], dtype=jnp.int32),
        n_edge=jnp.asarray([1], dtype=jnp.int32),
    )
    once_sys = graph_to_coefficient_system(
        undirected,
        jnp.asarray([p01]),
        edge_semantics="undirected_once",
    )
    np.testing.assert_allclose(
        np.asarray(twisted_differential(once_sys, 0).mv(x[:2])),
        (p01 @ np.asarray(x[1]) - np.asarray(x[0]))[None, :],
        atol=1e-13,
    )

    edgeless = GraphIR(
        nodes=jnp.zeros((2, 1), dtype=jnp.float64),
        n_node=jnp.asarray([2], dtype=jnp.int32),
        n_edge=jnp.asarray([0], dtype=jnp.int32),
    )
    empty_sys = graph_to_coefficient_system(
        edgeless, jnp.zeros((0, 2, 2), dtype=jnp.float64)
    )
    np.testing.assert_array_equal(
        np.asarray(normalized_sheaf_laplacian(empty_sys, 0).mv(x[:2])), 0.0
    )


def test_graph_to_coefficient_system_fiber_metrics_self_adjoint_and_jit() -> None:
    graph = _reciprocal_graph(3, ((0, 1), (1, 2), (0, 2)))
    transports = jnp.asarray(
        [
            [[0.9, 0.3], [-0.4, 1.1]],
            [[1.2, -0.2], [0.5, 0.8]],
            [[0.7, 0.6], [-0.3, 1.3]],
        ],
        dtype=jnp.float64,
    )
    edge_weights = jnp.asarray([1.5, 2.2, 0.8], dtype=jnp.float64)
    node_measure = jnp.asarray([1.3, 0.9, 2.1], dtype=jnp.float64)
    fiber_metrics = jnp.asarray(
        [
            [[2.0, 0.4], [0.4, 1.5]],
            [[3.0, -0.6], [-0.6, 2.2]],
            [[1.4, 0.3], [0.3, 2.5]],
        ],
        dtype=jnp.float64,
    )
    system = graph_to_coefficient_system(
        graph,
        transports,
        edge_weights=edge_weights,
        node_measure=node_measure,
        fiber_metrics=fiber_metrics,
    )
    space = system.spaces[0]
    assert isinstance(space, ArraySpace)
    assert isinstance(space.pairing, OperatorPairing)
    assert isinstance(space.pairing.operator, LocalBlockDiagonalLinearOperator)

    lap = sheaf_laplacian(system, 0)
    x = jnp.asarray([[1.1, -0.7], [0.4, 1.8], [-1.3, 0.5]], dtype=jnp.float64)
    y = jnp.asarray([[-0.6, 1.2], [1.5, -0.9], [0.2, 0.8]], dtype=jnp.float64)

    # Exact G-metric self-adjointness: <x, Δ y>_G == <Δ x, y>_G and PSD energy.
    np.testing.assert_allclose(
        np.asarray(space.inner(x, lap.mv(y))),
        np.asarray(space.inner(lap.mv(x), y)),
        atol=1e-12,
    )
    assert float(space.inner(x, lap.mv(x))) >= -1e-12

    # Independent dense oracle: Δ = M_0^{-1} d_0^T W d_0 with M_0 = block_diag(mu_v G_v).
    d0 = np.asarray(twisted_differential(system, 0).as_dense())
    m0 = np.zeros((6, 6), dtype=np.float64)
    for node in range(3):
        sl = slice(2 * node, 2 * (node + 1))
        m0[sl, sl] = float(node_measure[node]) * np.asarray(fiber_metrics[node])
    w1 = np.diag(np.repeat(np.asarray(edge_weights), 2))
    expected_raw = np.linalg.solve(m0, d0.T @ w1 @ d0)
    raw_dense = np.asarray(lap.mv_block(jnp.eye(6, dtype=jnp.float64)))
    np.testing.assert_allclose(raw_dense, expected_raw, atol=1e-12)

    # Symmetric normalized Laplacian is also G-self-adjoint PSD with spectrum in [0, 2]
    # and matches random-walk normalized spectrum exactly.
    sym = normalized_sheaf_laplacian(system, 0, normalization="symmetric")
    rw = normalized_sheaf_laplacian(system, 0, normalization="random_walk")
    assert sym.properties.certifies("self_adjoint")
    assert sym.properties.certifies("positive_semidefinite")
    np.testing.assert_allclose(
        np.asarray(space.inner(x, sym.mv(y))),
        np.asarray(space.inner(sym.mv(x), y)),
        atol=1e-12,
    )
    assert float(space.inner(x, sym.mv(x))) >= -1e-12

    sym_dense = np.asarray(sym.mv_block(jnp.eye(6, dtype=jnp.float64)))
    rw_dense = np.asarray(rw.mv_block(jnp.eye(6, dtype=jnp.float64)))
    sym_eigs = np.sort(np.real(np.linalg.eigvals(sym_dense)))
    rw_eigs = np.sort(np.real(np.linalg.eigvals(rw_dense)))
    np.testing.assert_allclose(np.imag(np.linalg.eigvals(sym_dense)), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.imag(np.linalg.eigvals(rw_dense)), 0.0, atol=1e-12)
    assert np.all(sym_eigs >= -1e-12)
    assert np.all(sym_eigs <= 2.0 + 1e-12)
    np.testing.assert_allclose(sym_eigs, rw_eigs, atol=1e-12)

    # Degree-1 normalized Laplacian exercises block-metric source whitening (M_0^{-1})
    # paired with diagonal edge weights M_1 = W_1.
    sym_e1 = normalized_sheaf_laplacian(system, 1, normalization="symmetric")
    rw_e1 = normalized_sheaf_laplacian(system, 1, normalization="random_walk")
    e1_space = system.spaces[1]
    u1 = jnp.asarray([[0.5, -1.2], [1.1, 0.3], [-0.8, 0.9]], dtype=jnp.float64)
    v1 = jnp.asarray([[-0.3, 0.7], [0.4, -1.5], [1.2, 0.2]], dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(e1_space.inner(u1, sym_e1.mv(v1))),
        np.asarray(e1_space.inner(sym_e1.mv(u1), v1)),
        atol=1e-12,
    )
    sym_e1_dense = np.asarray(sym_e1.mv_block(jnp.eye(6, dtype=jnp.float64)))
    rw_e1_dense = np.asarray(rw_e1.mv_block(jnp.eye(6, dtype=jnp.float64)))
    np.testing.assert_allclose(
        np.sort(np.real(np.linalg.eigvals(sym_e1_dense))),
        np.sort(np.real(np.linalg.eigvals(rw_e1_dense))),
        atol=1e-12,
    )
    raw_e1_expected = d0 @ np.linalg.solve(m0, d0.T @ w1)
    np.testing.assert_allclose(
        np.asarray(sheaf_laplacian(system, 1).mv_block(jnp.eye(6, dtype=jnp.float64))),
        raw_e1_expected,
        atol=1e-12,
    )

    # Explicit key makes OperatorPairing + normalized_sheaf_laplacian JIT-safe & differentiable.
    def metric_energy(metrics: Array) -> Array:
        sheaf = graph_to_coefficient_system(
            graph,
            transports,
            edge_weights=edge_weights,
            node_measure=node_measure,
            fiber_metrics=metrics,
            key="jit-metric-sheaf",
        )
        norm_lap = normalized_sheaf_laplacian(sheaf, 0, normalization="symmetric")
        return sheaf.spaces[0].inner(x, norm_lap.mv(x))

    val, grad = eqx.filter_jit(jax.value_and_grad(metric_energy))(fiber_metrics)
    assert np.isfinite(float(val))
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_normalized_sheaf_laplacian_and_graph_builder_validation_and_exports() -> None:
    assert exterior.SheafNormalization is SheafNormalization
    assert exterior.normalized_sheaf_laplacian is normalized_sheaf_laplacian
    assert exterior.graph_to_coefficient_system is graph_to_coefficient_system

    graph = _reciprocal_graph(2, ((0, 1),))
    transports = jnp.asarray([np.eye(2, dtype=np.float64)])
    system = graph_to_coefficient_system(graph, transports)

    with pytest.raises(TypeError):
        normalized_sheaf_laplacian("not-a-system", 0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        normalized_sheaf_laplacian(system, 2)
    with pytest.raises(ValueError):
        normalized_sheaf_laplacian(
            system,
            0,
            normalization="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError):
        normalized_sheaf_laplacian(system, 0, tolerance=0.0)
    with pytest.raises(TypeError):
        normalized_sheaf_laplacian(system, 0, tolerance=True)

    with pytest.raises(TypeError):
        graph_to_coefficient_system("not-a-graph", transports)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        graph_to_coefficient_system(
            graph,
            transports,
            edge_weights=jnp.asarray([1.0]),
            edge_weight_key="w",
        )
    with pytest.raises(ValueError):
        graph_to_coefficient_system(
            graph,
            transports,
            fiber_metrics=jnp.asarray(
                [[[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]],
                dtype=jnp.float64,
            ),
        )
    with pytest.raises(ValueError):
        graph_to_coefficient_system(
            graph,
            transports,
            fiber_metrics=jnp.asarray(
                [[[2.0, 0.5], [-0.5, 2.0]], [[1.0, 0.0], [0.0, 1.0]]],
                dtype=jnp.float64,
            ),
        )
    with pytest.raises(ValueError):
        eqx.filter_jit(lambda t: graph_to_coefficient_system(graph, t))(transports)


def test_sheaf_normalization_selector_and_dtype_and_failure_guards() -> None:
    assert get_args(SheafNormalization) == ("none", "symmetric", "random_walk")

    graph = _reciprocal_graph(3, ((0, 1), (1, 2)))
    transports = jnp.stack([_rotation2(0.3), _rotation2(-0.5)])

    # Boolean transports and fiber_metrics are refused with TypeError (never cast to float64).
    with pytest.raises(TypeError, match="transports"):
        graph_to_coefficient_system(graph, jnp.ones((2, 2, 2), dtype=jnp.bool_))
    with pytest.raises(TypeError, match="fiber_metrics"):
        graph_to_coefficient_system(
            graph,
            transports,
            fiber_metrics=jnp.ones((3, 2, 2), dtype=jnp.bool_),
        )

    # Integer transports and fiber_metrics remain accepted and promote cleanly to float64.
    int_metrics = jnp.broadcast_to(jnp.eye(2, dtype=jnp.int32)[None, :, :], (3, 2, 2))
    int_sys = graph_to_coefficient_system(
        graph,
        jnp.broadcast_to(jnp.eye(2, dtype=jnp.int32)[None, :, :], (2, 2, 2)),
        fiber_metrics=int_metrics,
    )
    assert isinstance(int_sys.spaces[0], ArraySpace)
    assert int_sys.spaces[0].dtype == jnp.dtype(jnp.float64)

    # _metric_square_roots SPD tolerance is decoupled from caller degree-nullspace tolerance:
    # a valid SPD fiber metric with eigenvalue 0.1 succeeds even when tolerance=0.5.
    small_spd = jnp.broadcast_to(
        jnp.asarray([[0.1, 0.0], [0.0, 0.2]], dtype=jnp.float64)[None, :, :],
        (3, 2, 2),
    )
    small_sys = graph_to_coefficient_system(
        graph,
        transports,
        fiber_metrics=small_spd,
        key="small-spd-large-tol",
    )
    for norm_kind in ("symmetric", "random_walk"):
        lap = normalized_sheaf_laplacian(
            small_sys, 0, normalization=norm_kind, tolerance=0.5
        )
        probe = jnp.ones((3, 2), dtype=jnp.float64)
        out = lap.mv(probe)
        assert bool(jnp.all(jnp.isfinite(out)))

    # Complex Hermitian SPD fiber metrics on degree 1 verify native block solve M_0 X = D_0^H.
    complex_metrics = jnp.asarray(
        [
            [[2.0, 0.3j], [-0.3j, 1.5]],
            [[2.5, -0.4j], [0.4j, 1.8]],
            [[1.7, 0.2j], [-0.2j, 2.2]],
        ],
        dtype=jnp.complex128,
    )
    complex_transports = jnp.asarray(
        [
            [[0.8, 0.2j], [-0.3, 1.1]],
            [[1.0, -0.4j], [0.5j, 0.9]],
        ],
        dtype=jnp.complex128,
    )
    c_sys = graph_to_coefficient_system(
        graph,
        complex_transports,
        fiber_metrics=complex_metrics,
    )
    d0 = np.asarray(twisted_differential(c_sys, 0).as_dense())
    m0 = np.zeros((6, 6), dtype=np.complex128)
    for node in range(3):
        sl = slice(2 * node, 2 * (node + 1))
        m0[sl, sl] = np.asarray(complex_metrics[node])
    sym_e1 = normalized_sheaf_laplacian(c_sys, 1, normalization="symmetric")
    rw_e1 = normalized_sheaf_laplacian(c_sys, 1, normalization="random_walk")
    raw_e1 = d0 @ np.linalg.solve(m0, d0.conj().T)
    exp_sym_e1, exp_rw_e1 = _dense_reference_normalized(raw_e1, 2, 2)
    np.testing.assert_allclose(
        np.asarray(sym_e1.mv_block(jnp.eye(4, dtype=jnp.complex128))),
        exp_sym_e1,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(rw_e1.mv_block(jnp.eye(4, dtype=jnp.complex128))),
        exp_rw_e1,
        atol=1e-12,
    )


def test_normalized_sheaf_laplacian_fails_closed_on_invalid_metrics_and_factors() -> None:
    graph = _reciprocal_graph(2, ((0, 1),))
    transports = jnp.asarray([_rotation2(0.4)], dtype=jnp.float64)
    base_sys = graph_to_coefficient_system(
        graph,
        transports,
        fiber_metrics=jnp.broadcast_to(
            jnp.eye(2, dtype=jnp.float64)[None, :, :], (2, 2, 2)
        ),
        key="valid-base",
    )

    # Replace vertex pairing blocks with an indefinite matrix to exercise metric checks directly.
    indefinite_blocks = jnp.asarray(
        [[[1.0, 2.0], [2.0, 1.0]], [[2.0, 0.0], [0.0, 2.0]]],
        dtype=jnp.float64,
    )
    bad_metric_sys = eqx.tree_at(
        lambda s: s.spaces[0].pairing.operator.blocks,
        base_sys,
        indefinite_blocks,
    )
    for degree in (0, 1):
        for norm_kind in ("symmetric", "random_walk"):
            with pytest.raises(ValueError, match="positive definite"):
                normalized_sheaf_laplacian(
                    bad_metric_sys, degree, normalization=norm_kind
                )

    @eqx.filter_jit
    def jit_apply_norm(
        blocks: Array, degree: int, norm_kind: SheafNormalization
    ) -> Array:
        sys = eqx.tree_at(lambda s: s.spaces[0].pairing.operator.blocks, base_sys, blocks)
        lap = normalized_sheaf_laplacian(sys, degree, normalization=norm_kind)
        shape = (2, 2) if degree == 0 else (1, 2)
        return lap.mv(jnp.ones(shape, dtype=jnp.float64))

    for degree in (0, 1):
        for norm_kind in ("symmetric", "random_walk"):
            with pytest.raises(eqx.EquinoxRuntimeError, match="positive definite"):
                jax.block_until_ready(
                    jit_apply_norm(indefinite_blocks, degree, norm_kind)
                )

    # Corrupting a degree block to NaN fails closed in HermitianSpectrum (eager and JIT).
    nan_coeffs = base_sys.differentials[0].coefficients.at[0, 0, 0].set(jnp.nan)
    nan_sys = eqx.tree_at(lambda s: s.differentials[0].coefficients, base_sys, nan_coeffs)
    with pytest.raises(ValueError, match="spectrum"):
        normalized_sheaf_laplacian(nan_sys, 0, normalization="symmetric")

    @eqx.filter_jit
    def jit_nan_norm(coeffs: Array) -> Array:
        sys = eqx.tree_at(lambda s: s.differentials[0].coefficients, base_sys, coeffs)
        lap = normalized_sheaf_laplacian(sys, 0, normalization="symmetric")
        return lap.mv(jnp.ones((2, 2), dtype=jnp.float64))

    with pytest.raises(eqx.EquinoxRuntimeError, match="spectrum"):
        jax.block_until_ready(jit_nan_norm(nan_coeffs))

    # _LocalBlockInverseActionOperator fails closed via eqx.error_if when a block solve fails
    # (never silently returning zeros).
    rw_lap = normalized_sheaf_laplacian(base_sys, 0, normalization="random_walk")
    corrupted_rw = eqx.tree_at(
        lambda op: op.left.factorization.failed_blocks,
        rw_lap,
        jnp.asarray([True, False], dtype=jnp.bool_),
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="block solve failed"):
        corrupted_rw.mv(jnp.ones((2, 2), dtype=jnp.float64))
    with pytest.raises(eqx.EquinoxRuntimeError, match="block solve failed"):
        corrupted_rw.left._inverse_blocks()
    with pytest.raises(eqx.EquinoxRuntimeError, match="block solve failed"):
        jax.block_until_ready(
            eqx.filter_jit(corrupted_rw.mv)(jnp.ones((2, 2), dtype=jnp.float64))
        )
