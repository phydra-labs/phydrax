#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpy as np
import pytest
from jax import Array

import phydrax.exterior as exterior
import phydrax.graph as graph_pkg
import phydrax.linalg as la
from phydrax._model import artifact_value, artifact_value_id
from phydrax._strict import StrictModule
from phydrax._trainable import (
    ArrayRole,
    ParameterOwner,
    require_parameter_roles,
    resolve_array_roles,
)
from phydrax.discretization._topology import (
    CellComplexTopology,
    EntitySet,
    OrientedIncidence,
)
from phydrax.exterior._coefficients import (
    CoefficientSystem,
    normalized_sheaf_laplacian,
    sheaf_laplacian,
    SheafNormalization,
)
from phydrax.graph import (
    CirculantOrthogonalTransport,
    ContinuousConnectionTransport,
    DelayEdgeTransport,
    DenseOrthogonalTransport,
    DiagonalEdgeTransport,
    EdgeTransportContext,
    FixedMatrixEdgeTransport,
    GeneralRestrictionTransport,
    GraphIR,
    IdentityEdgeTransport,
    LowRankCayleyTransport,
    pad_with_graphs,
    sheaf_coboundary_apply,
    sheaf_dirichlet_energy,
    sheaf_from_bundle_samples,
    sheaf_harmonic_extension,
    sheaf_heat_flow,
    sheaf_holonomy_evidence,
    sheaf_laplacian_apply,
    sheaf_laplacian_apply_modal,
    SheafHolonomyEvidence,
    SheafLaplacianEvidence,
    SheafLaplacianOperator,
)
from phydrax.graph._sheaf import _canonical_graph_edge_features
from phydrax.metrix import (
    bures_wasserstein_fiber_gram,
    bures_wasserstein_whitening_factor,
    BuresWassersteinSPDManifold,
    EuclideanManifold,
)
from phydrax.sparse import EdgeRelation


_MAT_POLICY = la.MaterializationPolicy(max_entries=100_000, max_bytes=2_000_000)


def _reciprocal_graph(
    num_nodes: int,
    undirected_edges: tuple[tuple[int, int], ...],
    *,
    weights: list[float] | None = None,
    node_mask: Array | None = None,
    edge_mask: Array | None = None,
) -> GraphIR:
    senders: list[int] = []
    receivers: list[int] = []
    dir_weights: list[float] = []
    for idx, (u, v) in enumerate(undirected_edges):
        senders.extend((u, v))
        receivers.extend((v, u))
        if weights is not None:
            dir_weights.extend((weights[idx], weights[idx]))
    edge_payload = (
        {"weight": jnp.asarray(dir_weights, dtype=jnp.float64)}
        if weights is not None
        else None
    )
    return GraphIR(
        nodes=jnp.zeros((num_nodes, 1), dtype=jnp.float64),
        edges=edge_payload,
        senders=jnp.asarray(senders, dtype=jnp.int32),
        receivers=jnp.asarray(receivers, dtype=jnp.int32),
        n_node=jnp.asarray([num_nodes], dtype=jnp.int32),
        n_edge=jnp.asarray([len(senders)], dtype=jnp.int32),
        node_mask=node_mask,
        edge_mask=edge_mask,
        validate=True,
    )


def _rotation2(theta: float) -> np.ndarray:
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return np.asarray([[c, -s], [s, c]], dtype=np.float64)


def _random_orthogonal(key: Array, count: int, dim: int) -> Array:
    raw = jr.normal(key, (count, dim, dim), dtype=jnp.float64)
    q, r = jnp.linalg.qr(raw)
    diag = jnp.diagonal(r, axis1=-2, axis2=-1)
    signs = jnp.where(
        diag < jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(-1.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    return q * signs[:, None, :]


def _random_spd(key: Array, count: int, dim: int) -> Array:
    mat = jr.normal(key, (count, dim, dim), dtype=jnp.float64)
    eye = jnp.eye(dim, dtype=jnp.float64)[None, :, :]
    return jnp.swapaxes(mat, -1, -2) @ mat + jnp.asarray(1.5, dtype=jnp.float64) * eye


def _assert_operator_contracts(op: SheafLaplacianOperator, key: Array) -> None:
    k1, k2 = jr.split(key)
    shape = (op.num_nodes, op.fiber_dim)
    dtype = op.source.dtype
    if jnp.issubdtype(dtype, jnp.complexfloating):
        x = jax.lax.complex(
            jr.normal(k1, shape, dtype=jnp.float64),
            jr.normal(k2, shape, dtype=jnp.float64),
        ).astype(dtype)
        y = jax.lax.complex(
            jr.normal(k2, shape, dtype=jnp.float64),
            -jr.normal(k1, shape, dtype=jnp.float64),
        ).astype(dtype)
    else:
        x = jr.normal(k1, shape, dtype=dtype)
        y = jr.normal(k2, shape, dtype=dtype)

    dense = la.materialize(op, _MAT_POLICY)
    np.testing.assert_allclose(
        np.asarray(op.mv(x)).reshape((-1,)),
        np.asarray(dense @ x.reshape((-1,))),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(op.transpose_mv(y)).reshape((-1,)),
        np.asarray(dense.T @ y.reshape((-1,))),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(op.source.inner(op.mv(x), y)),
        np.asarray(op.source.inner(x, op.adjoint_mv(y))),
        atol=1e-12,
        rtol=1e-12,
    )
    diag = la.assemble_diagonal(op)
    np.testing.assert_allclose(
        np.asarray(diag),
        np.asarray(jnp.diag(dense)),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("normalization", ["none", "symmetric", "random_walk"])
def test_equivalence_with_exterior_coefficient_system_and_roundtrip(
    normalization: SheafNormalization,
) -> None:
    graph = _reciprocal_graph(
        4,
        ((0, 1), (1, 2), (2, 3), (0, 3), (0, 2)),
        weights=[1.2, 2.5, 0.8, 1.7, 3.1],
    )
    k1, k2, k3, k4 = jr.split(jr.key(11), 4)
    ortho = _random_orthogonal(k1, 5, 3)
    metrics = _random_spd(k2, 4, 3)

    # Case 1: Unitary endpoint transport + SPD fiber metrics.
    op_unitary = SheafLaplacianOperator(
        graph,
        FixedMatrixEdgeTransport(ortho, is_unitary=True, verify_unitary=True),
        edge_weight_key="weight",
        normalization=normalization,
        fiber_metrics=metrics,
    )
    _assert_operator_contracts(op_unitary, k3)

    system = op_unitary.to_coefficient_system()
    ref_op = (
        sheaf_laplacian(system, 0)
        if normalization == "none"
        else normalized_sheaf_laplacian(system, 0, normalization=normalization)
    )
    x = jr.normal(k4, (4, 3), dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(op_unitary.mv(x)),
        np.asarray(ref_op.mv(x)),
        atol=1e-12,
        rtol=1e-12,
    )
    roundtripped = SheafLaplacianOperator.from_coefficient_system(
        system, degree=0, normalization=normalization
    )
    np.testing.assert_allclose(
        np.asarray(roundtripped.mv(x)),
        np.asarray(op_unitary.mv(x)),
        atol=1e-12,
        rtol=1e-12,
    )

    # Case 2: Non-unitary rectangular GeneralRestrictionTransport (d_e = 2 != d_v = 3).
    k5, k6 = jr.split(jr.key(22))
    src_maps = jr.normal(k5, (5, 2, 3), dtype=jnp.float64)
    tgt_maps = jr.normal(k6, (5, 2, 3), dtype=jnp.float64)
    op_rect = SheafLaplacianOperator(
        graph,
        GeneralRestrictionTransport(src_maps, tgt_maps),
        edge_weight_key="weight",
        normalization=normalization,
    )
    _assert_operator_contracts(op_rect, k3)
    rect_sys = op_rect.to_coefficient_system()
    ref_rect = (
        sheaf_laplacian(rect_sys, 0)
        if normalization == "none"
        else normalized_sheaf_laplacian(rect_sys, 0, normalization=normalization)
    )
    np.testing.assert_allclose(
        np.asarray(op_rect.mv(x)),
        np.asarray(ref_rect.mv(x)),
        atol=1e-12,
        rtol=1e-12,
    )
    rect_rt = SheafLaplacianOperator.from_coefficient_system(
        rect_sys, degree=0, normalization=normalization
    )
    np.testing.assert_allclose(
        np.asarray(rect_rt.mv(x)),
        np.asarray(op_rect.mv(x)),
        atol=1e-12,
        rtol=1e-12,
    )

    # Case 3: Complex unitary transport U(2) satisfies all strict-JAX operator contracts.
    k7, k8 = jr.split(jr.key(33))
    raw_u = jr.normal(k7, (5, 4), dtype=jnp.float64)
    op_complex = SheafLaplacianOperator(
        graph,
        DenseOrthogonalTransport(raw_u, fiber_dim=2, complex_unitary=True),
        edge_weight_key="weight",
        normalization=normalization,
    )
    _assert_operator_contracts(op_complex, k8)


@pytest.mark.parametrize("normalization", ["none", "symmetric", "random_walk"])
def test_complex_unitary_exterior_coefficient_system_parity_and_roundtrip(
    normalization: SheafNormalization,
) -> None:
    graph = _reciprocal_graph(
        4,
        ((0, 1), (1, 2), (2, 3), (0, 3), (0, 2)),
        weights=[1.2, 2.5, 0.8, 1.7, 3.1],
    )
    k1, k2 = jr.split(jr.key(33))
    raw_u = jr.normal(k1, (5, 4), dtype=jnp.float64)
    op_complex = SheafLaplacianOperator(
        graph,
        DenseOrthogonalTransport(raw_u, fiber_dim=2, complex_unitary=True),
        edge_weight_key="weight",
        normalization=normalization,
    )
    complex_sys = op_complex.to_coefficient_system()
    ref_complex = (
        sheaf_laplacian(complex_sys, 0)
        if normalization == "none"
        else normalized_sheaf_laplacian(complex_sys, 0, normalization=normalization)
    )
    xc = jax.lax.complex(
        jr.normal(k1, (4, 2), dtype=jnp.float64),
        jr.normal(k2, (4, 2), dtype=jnp.float64),
    )
    np.testing.assert_allclose(
        np.asarray(op_complex.mv(xc)),
        np.asarray(ref_complex.mv(xc)),
        atol=1e-12,
        rtol=1e-12,
    )
    roundtripped = SheafLaplacianOperator.from_coefficient_system(
        complex_sys, degree=0, normalization=normalization
    )
    np.testing.assert_allclose(
        np.asarray(roundtripped.mv(xc)),
        np.asarray(op_complex.mv(xc)),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.strict_jax
def test_dirichlet_energy_and_coboundary_identities_across_modes() -> None:
    graph = _reciprocal_graph(
        5,
        ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3)),
        weights=[1.5, 0.7, 2.2, 1.1, 0.9, 1.8],
    )
    k1, k2, k3, k4, k5 = jr.split(jr.key(44), 5)
    x = jr.normal(k1, (5, 3), dtype=jnp.float64)

    # 1. Unitary transport.
    t_unitary = FixedMatrixEdgeTransport(
        _random_orthogonal(k2, 6, 3), is_unitary=True, verify_unitary=True
    )
    op_u = SheafLaplacianOperator(graph, t_unitary, edge_weight_key="weight")
    e_u = sheaf_dirichlet_energy(graph, x, t_unitary, edge_weight_key="weight")
    cob_u = sheaf_coboundary_apply(graph, x, t_unitary, edge_weight_key="weight")
    np.testing.assert_allclose(np.asarray(e_u), np.asarray(op_u.energy(x)), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(e_u), np.asarray(jnp.sum(jnp.square(cob_u))), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(e_u), np.asarray(op_u.source.inner(x, op_u.mv(x))), atol=1e-12
    )

    # 2. Rectangular non-unitary GeneralRestrictionTransport (d_e = 4 != d_v = 3).
    t_gen = GeneralRestrictionTransport(
        jr.normal(k3, (6, 4, 3), dtype=jnp.float64),
        jr.normal(k4, (6, 4, 3), dtype=jnp.float64),
    )
    op_g = SheafLaplacianOperator(graph, t_gen, edge_weight_key="weight")
    e_g = sheaf_dirichlet_energy(graph, x, t_gen, edge_weight_key="weight")
    cob_g = sheaf_coboundary_apply(graph, x, t_gen, edge_weight_key="weight")
    assert cob_g.shape == (6, 4)
    np.testing.assert_allclose(
        np.asarray(e_g), np.asarray(jnp.sum(jnp.square(cob_g))), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(e_g), np.asarray(op_g.source.inner(x, op_g.mv(x))), atol=1e-12
    )

    # 3. Metric-weighted fiber_metrics: <x, Delta_G x>_G == sheaf_dirichlet_energy(x).
    metrics = _random_spd(k5, 5, 3)
    op_m = SheafLaplacianOperator(
        graph, t_unitary, edge_weight_key="weight", fiber_metrics=metrics
    )
    assert op_m.properties.certifies("self_adjoint")
    assert op_m.properties.certifies("positive_semidefinite")
    np.testing.assert_allclose(
        np.asarray(op_m.source.inner(x, op_m.mv(x))),
        np.asarray(e_u),
        atol=1e-12,
    )

    # 4. Complex unitary transport.
    t_complex = DiagonalEdgeTransport(
        jr.normal(k2, (6, 3), dtype=jnp.float64), unitary=True
    )
    xc = jax.lax.complex(x, jr.normal(k3, (5, 3), dtype=jnp.float64))
    op_c = SheafLaplacianOperator(graph, t_complex, edge_weight_key="weight")
    e_c = sheaf_dirichlet_energy(graph, xc, t_complex, edge_weight_key="weight")
    cob_c = sheaf_coboundary_apply(graph, xc, t_complex, edge_weight_key="weight")
    np.testing.assert_allclose(
        np.asarray(e_c),
        np.asarray(jnp.real(jnp.sum(jnp.conj(cob_c) * cob_c))),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(e_c),
        np.asarray(jnp.real(op_c.source.inner(xc, op_c.mv(xc)))),
        atol=1e-12,
    )

    # 5. Symmetric normalized: <x, Delta_sym x> == sheaf_dirichlet_energy(D^{-1/2} x).
    op_sym = SheafLaplacianOperator(
        graph, t_unitary, edge_weight_key="weight", normalization="symmetric"
    )
    deg = np.zeros((5,), dtype=np.float64)
    for (u, v), w in zip(
        ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3)),
        (1.5, 0.7, 2.2, 1.1, 0.9, 1.8),
        strict=True,
    ):
        deg[u] += w
        deg[v] += w
    x_scaled = x / jnp.sqrt(jnp.asarray(deg, dtype=jnp.float64))[:, None]
    np.testing.assert_allclose(
        np.asarray(op_sym.source.inner(x, op_sym.mv(x))),
        np.asarray(
            sheaf_dirichlet_energy(graph, x_scaled, t_unitary, edge_weight_key="weight")
        ),
        atol=1e-12,
    )

    # 6. Multi-channel (N, d, C) and leading-batch (B, N, d) consistency.
    x_chan = jr.normal(k4, (5, 3, 4), dtype=jnp.float64)
    out_chan = sheaf_laplacian_apply(graph, x_chan, t_unitary, edge_weight_key="weight")
    assert out_chan.shape == (5, 3, 4)
    for ch in range(4):
        np.testing.assert_allclose(
            np.asarray(out_chan[:, :, ch]),
            np.asarray(op_u.mv(x_chan[:, :, ch])),
            atol=1e-12,
        )
    np.testing.assert_allclose(
        np.asarray(op_u.apply_section(x_chan)), np.asarray(out_chan), atol=1e-12
    )

    x_batch = jr.normal(k5, (2, 5, 3), dtype=jnp.float64)
    out_batch = sheaf_laplacian_apply(
        graph, x_batch, t_unitary, edge_weight_key="weight", batch_ndim=1
    )
    e_batch = sheaf_dirichlet_energy(
        graph, x_batch, t_unitary, edge_weight_key="weight", batch_ndim=1
    )
    cob_batch = sheaf_coboundary_apply(
        graph, x_batch, t_unitary, edge_weight_key="weight", batch_ndim=1
    )
    assert out_batch.shape == (2, 5, 3)
    assert e_batch.shape == (2,)
    assert cob_batch.shape == (2, 6, 3)
    for b in range(2):
        np.testing.assert_allclose(
            np.asarray(out_batch[b]), np.asarray(op_u.mv(x_batch[b])), atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(e_batch[b]), np.asarray(op_u.energy(x_batch[b])), atol=1e-12
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("fiber_dim", [6, 7])
@pytest.mark.parametrize("normalization", ["none", "symmetric", "random_walk"])
def test_modal_fast_path_parity_for_delay_and_circulant(
    fiber_dim: int,
    normalization: SheafNormalization,
) -> None:
    graph = _reciprocal_graph(
        5,
        ((0, 1), (1, 2), (2, 3), (3, 4), (0, 2)),
        weights=[1.3, 0.9, 2.1, 1.4, 0.6],
    )
    k1, k2, k3, k4 = jr.split(jr.key(100 + fiber_dim), 4)
    num_free = (fiber_dim - 1) // 2
    transports = (
        DelayEdgeTransport(
            jr.uniform(k1, (5,), minval=-0.5, maxval=0.5, dtype=jnp.float64),
            fiber_dim=fiber_dim,
            period=1.0,
        ),
        CirculantOrthogonalTransport(
            jr.normal(k2, (5, num_free), dtype=jnp.float64),
            fiber_dim=fiber_dim,
        ),
    )
    x = jr.normal(k3, (5, fiber_dim), dtype=jnp.float64)
    x_chan = jr.normal(k4, (5, fiber_dim, 3), dtype=jnp.float64)

    for transport in transports:
        x_hat = jnp.fft.rfft(x, axis=1)
        out_spatial = sheaf_laplacian_apply(
            graph,
            x,
            transport,
            edge_weight_key="weight",
            normalization=normalization,
        )
        out_modal = sheaf_laplacian_apply_modal(
            graph,
            x_hat,
            transport,
            fiber_dim=fiber_dim,
            edge_weight_key="weight",
            normalization=normalization,
        )
        np.testing.assert_allclose(
            np.asarray(out_modal),
            np.asarray(jnp.fft.rfft(out_spatial, axis=1)),
            atol=1e-12,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(jnp.fft.irfft(out_modal, n=fiber_dim, axis=1)),
            np.asarray(out_spatial),
            atol=1e-12,
            rtol=1e-12,
        )

        # Operator helper + multi-channel parity.
        op = SheafLaplacianOperator(
            graph,
            transport,
            fiber_dim=fiber_dim,
            edge_weight_key="weight",
            normalization=normalization,
        )
        x_chan_hat = jnp.fft.rfft(x_chan, axis=1)
        np.testing.assert_allclose(
            np.asarray(op.apply_modal_section(x_chan_hat)),
            np.asarray(jnp.fft.rfft(op.apply_section(x_chan), axis=1)),
            atol=1e-12,
            rtol=1e-12,
        )

    non_modal = FixedMatrixEdgeTransport(
        _random_orthogonal(k1, 5, fiber_dim), is_unitary=True
    )
    with pytest.raises(ValueError, match="modal fast path"):
        sheaf_laplacian_apply_modal(
            graph,
            jnp.fft.rfft(x, axis=1),
            non_modal,
            fiber_dim=fiber_dim,
            edge_weight_key="weight",
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("normalization", ["none", "symmetric", "random_walk"])
def test_heterogeneous_fiber_mask_matches_explicit_reduced_block_reference(
    normalization: SheafNormalization,
) -> None:
    graph = _reciprocal_graph(
        3,
        ((0, 1), (1, 2), (0, 2)),
        weights=[1.5, 2.0, 0.8],
    )
    # Per-node active fiber ranks: d_0 = 1, d_1 = 2, d_2 = 3 inside padded d_max = 3.
    fiber_mask = jnp.asarray(
        [
            [True, False, False],
            [True, True, False],
            [True, True, True],
        ],
        dtype=jnp.bool_,
    )
    k1, k2, k3 = jr.split(jr.key(202), 3)
    src_maps = jr.normal(k1, (3, 2, 3), dtype=jnp.float64)
    tgt_maps = jr.normal(k2, (3, 2, 3), dtype=jnp.float64)
    transport = GeneralRestrictionTransport(src_maps, tgt_maps)

    op = SheafLaplacianOperator(
        graph,
        transport,
        edge_weight_key="weight",
        normalization=normalization,
        fiber_mask=fiber_mask,
    )
    x = jr.normal(k3, (3, 3), dtype=jnp.float64)
    y = op.mv(x)

    # Inactive slots must remain identically zero.
    np.testing.assert_array_equal(np.asarray(y)[~np.asarray(fiber_mask)], 0.0)

    # Independent dense reference on active coordinates only (size 1 + 2 + 3 = 6).
    active_flat = np.asarray(fiber_mask).reshape((-1,))
    unmasked_dense = np.asarray(
        la.materialize(
            SheafLaplacianOperator(graph, transport, edge_weight_key="weight"),
            _MAT_POLICY,
        )
    )
    reduced_raw = unmasked_dense[np.ix_(active_flat, active_flat)]
    # Block-diagonal degree matrix on heterogeneous active blocks of sizes (1, 2, 3).
    offsets = (0, 1, 3, 6)
    d_blocks = np.zeros_like(reduced_raw)
    d_inv_sqrt = np.zeros_like(reduced_raw)
    d_inv = np.zeros_like(reduced_raw)
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        blk = reduced_raw[start:end, start:end]
        d_blocks[start:end, start:end] = blk
        evals, evecs = np.linalg.eigh(blk)
        d_inv_sqrt[start:end, start:end] = (evecs * (evals**-0.5)) @ evecs.T
        d_inv[start:end, start:end] = (evecs * (evals**-1.0)) @ evecs.T

    if normalization == "none":
        expected_mat = reduced_raw
    elif normalization == "symmetric":
        expected_mat = d_inv_sqrt @ reduced_raw @ d_inv_sqrt
    else:
        expected_mat = d_inv @ reduced_raw

    x_active = np.asarray(x).reshape((-1,))[active_flat]
    y_active = np.asarray(y).reshape((-1,))[active_flat]
    np.testing.assert_allclose(y_active, expected_mat @ x_active, atol=1e-12, rtol=1e-12)

    # Zero gradient leakage into inactive slots.
    grad_x = jax.grad(lambda v: jnp.sum(jnp.square(op.mv(v))))(x)
    np.testing.assert_array_equal(np.asarray(grad_x)[~np.asarray(fiber_mask)], 0.0)


@pytest.mark.strict_jax
def test_edge_cases_empty_edges_isolated_node_and_padded_masks() -> None:
    # 1. Empty edges (E = 0): zero operator, zero energy, valid evidence.
    edgeless = GraphIR(
        nodes=jnp.zeros((3, 1), dtype=jnp.float64),
        n_node=jnp.asarray([3], dtype=jnp.int32),
        n_edge=jnp.asarray([0], dtype=jnp.int32),
        validate=True,
    )
    t_empty = FixedMatrixEdgeTransport(
        jnp.zeros((0, 2, 2), dtype=jnp.float64), is_unitary=True
    )
    x3 = jnp.asarray([[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]], dtype=jnp.float64)
    for norm in ("none", "symmetric", "random_walk"):
        op_empty = SheafLaplacianOperator(edgeless, t_empty, normalization=norm)
        np.testing.assert_array_equal(np.asarray(op_empty.mv(x3)), 0.0)
        np.testing.assert_array_equal(np.asarray(la.assemble_diagonal(op_empty)), 0.0)
    cob_empty = sheaf_coboundary_apply(edgeless, x3, t_empty)
    assert cob_empty.shape == (0, 2)
    np.testing.assert_array_equal(
        np.asarray(sheaf_dirichlet_energy(edgeless, x3, t_empty)), 0.0
    )
    ev_empty = SheafLaplacianOperator(edgeless, t_empty).evidence()
    assert ev_empty.edge_count == 0
    assert float(ev_empty.min_degree) == 0.0
    assert float(ev_empty.orthogonality_defect) == 0.0

    # 2. Isolated zero-degree node under symmetric & random_walk (no NaN, zero grad).
    iso_graph = _reciprocal_graph(3, ((0, 1),), weights=[2.0])
    t_iso = FixedMatrixEdgeTransport(
        jnp.asarray([_rotation2(0.4)], dtype=jnp.float64), is_unitary=True
    )
    for norm in ("symmetric", "random_walk"):
        op_iso = SheafLaplacianOperator(
            iso_graph, t_iso, edge_weight_key="weight", normalization=norm
        )
        out_iso = op_iso.mv(x3)
        assert bool(jnp.all(jnp.isfinite(out_iso)))
        np.testing.assert_array_equal(np.asarray(out_iso[2]), 0.0)
        grad_iso = jax.grad(lambda v: jnp.sum(jnp.square(op_iso.mv(v))))(x3)
        assert bool(jnp.all(jnp.isfinite(grad_iso)))
        np.testing.assert_array_equal(np.asarray(grad_iso[2]), 0.0)

    # 3. Padded graph via pad_with_graphs and explicit node_mask / edge_mask.
    base_graph = _reciprocal_graph(3, ((0, 1), (1, 2)), weights=[1.5, 2.5])
    padded = pad_with_graphs(base_graph, n_node=5, n_edge=8)
    x_pad = jnp.asarray(
        [[1.0, -0.5], [0.2, 1.4], [-0.8, 0.7], [99.0, -77.0], [55.0, 44.0]],
        dtype=jnp.float64,
    )
    p01, p12 = _rotation2(0.3), _rotation2(-0.6)
    eye2 = np.eye(2, dtype=np.float64)
    t_base = FixedMatrixEdgeTransport(
        jnp.asarray([p01, p12], dtype=jnp.float64), is_unitary=True
    )
    t_pad = FixedMatrixEdgeTransport(
        jnp.asarray([p01, p12, eye2, eye2], dtype=jnp.float64), is_unitary=True
    )

    for norm in ("none", "symmetric", "random_walk"):
        out_base = sheaf_laplacian_apply(
            base_graph, x_pad[:3], t_base, edge_weight_key="weight", normalization=norm
        )
        out_pad = eqx.filter_jit(
            lambda g, v, tr: sheaf_laplacian_apply(
                g, v, tr, edge_weight_key="weight", normalization=norm
            )
        )(padded, x_pad, t_pad)
        np.testing.assert_allclose(
            np.asarray(out_pad[:3]), np.asarray(out_base), atol=1e-12
        )
        np.testing.assert_array_equal(np.asarray(out_pad[3:]), 0.0)

        grad_pad = eqx.filter_jit(
            jax.grad(
                lambda v: jnp.sum(
                    jnp.square(
                        sheaf_laplacian_apply(
                            padded, v, t_pad, edge_weight_key="weight", normalization=norm
                        )
                    )
                )
            )
        )(x_pad)
        np.testing.assert_array_equal(np.asarray(grad_pad[3:]), 0.0)


@pytest.mark.strict_jax
def test_twisted_s1_mobius_bundle_spectrum_converges_to_half_integer_squares() -> None:
    """HilbNets Theorem 1 oracle: twisted S^1 spectrum converges to (k + 1/2)^2."""
    errors: list[float] = []
    expected_twisted = np.asarray([0.25, 0.25, 2.25, 2.25, 6.25, 6.25], dtype=np.float64)
    expected_untwisted = np.asarray([0.0, 1.0, 1.0, 4.0, 4.0, 9.0], dtype=np.float64)

    for n in (24, 48, 96):
        h = 2.0 * np.pi / n
        w = 1.0 / (h * h)
        # Canonical sorted undirected cycle edges: (0,1), (0,n-1), (1,2), ..., (n-2,n-1).
        undirected = tuple((i, (i + 1) % n) for i in range(n))
        graph = _reciprocal_graph(n, undirected, weights=[w] * n)
        # In canonical u < v sorted order, seam edge (0, n - 1) sits at index 1.
        seam_transports = np.ones((n, 1, 1), dtype=np.float64)
        seam_transports[1, 0, 0] = -1.0
        t_twisted = FixedMatrixEdgeTransport(
            jnp.asarray(seam_transports, dtype=jnp.float64),
            is_unitary=True,
            verify_unitary=True,
        )
        t_flat = IdentityEdgeTransport(num_edges=n, fiber_dim=1)

        op_twisted = SheafLaplacianOperator(graph, t_twisted, edge_weight_key="weight")
        op_flat = SheafLaplacianOperator(graph, t_flat, edge_weight_key="weight")

        eigs_twisted = np.linalg.eigvalsh(
            np.asarray(la.materialize(op_twisted, _MAT_POLICY))
        )[:6]
        eigs_flat = np.linalg.eigvalsh(np.asarray(la.materialize(op_flat, _MAT_POLICY)))[
            :6
        ]

        # Exact discrete analytical dispersion relations for both twisted and untwisted S^1.
        discrete_exact = np.sort(
            np.asarray(
                [(4.0 / (h * h)) * np.sin(np.pi * (m + 0.5) / n) ** 2 for m in range(n)],
                dtype=np.float64,
            )
        )[:6]
        discrete_flat_exact = np.sort(
            np.asarray(
                [(4.0 / (h * h)) * np.sin(np.pi * m / n) ** 2 for m in range(n)],
                dtype=np.float64,
            )
        )[:6]
        np.testing.assert_allclose(eigs_twisted, discrete_exact, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(eigs_flat, discrete_flat_exact, atol=1e-11, rtol=1e-11)
        errors.append(float(np.max(np.abs(eigs_twisted - expected_twisted))))

        if n == 96:
            np.testing.assert_allclose(
                eigs_twisted, expected_twisted, rtol=5e-3, atol=1e-2
            )
            np.testing.assert_allclose(
                eigs_flat, expected_untwisted, rtol=5e-3, atol=1e-2
            )
            # Twisted Möbius bundle has strictly positive ground state (no global section).
            assert eigs_twisted[0] > 0.24
            assert abs(eigs_flat[0]) < 1e-11

            cycle = list(range(n))
            hol_twisted = sheaf_holonomy_evidence(graph, t_twisted, [cycle])
            hol_flat = sheaf_holonomy_evidence(graph, t_flat, [cycle])
            np.testing.assert_allclose(
                np.asarray(hol_twisted.holonomies[0]), [[-1.0]], atol=1e-12
            )
            np.testing.assert_allclose(
                np.asarray(hol_twisted.frobenius_deviations), [2.0], atol=1e-12
            )
            np.testing.assert_allclose(
                np.asarray(hol_twisted.normalized_traces), [-1.0], atol=1e-12
            )
            assert not bool(hol_twisted.flat)
            assert bool(hol_flat.flat)
            np.testing.assert_allclose(
                np.asarray(hol_flat.frobenius_deviations), [0.0], atol=1e-12
            )

    # Confirm second-order O(1/n^2) convergence as n doubles (ratio ~ 4x per doubling).
    assert errors[1] < 0.3 * errors[0]
    assert errors[2] < 0.3 * errors[1]


@pytest.mark.strict_jax
def test_bures_wasserstein_statistical_bundle_whitening_and_curvature_holonomy() -> None:
    """BuresWassersteinSPDManifold(2) oracle: O(3) whitening parity and curvature holonomy."""
    manifold = BuresWassersteinSPDManifold(2, transport_steps=32)
    # 6 strictly SPD 2x2 matrices with non-commuting eigenbases (curved Bures-Wasserstein).
    points = jnp.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.8, 0.5], [0.5, 1.2]],
            [[1.1, -0.45], [-0.45, 2.1]],
            [[2.3, 0.7], [0.7, 1.5]],
            [[1.4, -0.6], [-0.6, 1.7]],
            [[1.9, 0.25], [0.25, 2.4]],
        ],
        dtype=jnp.float64,
    )
    grams = bures_wasserstein_fiber_gram(points)
    assert grams.shape == (6, 3, 3)

    def raw_lc_transport(src: Array, tgt: Array, /) -> Array:
        return manifold.transport_matrix(src, tgt, whitened=False)

    op_white, hk_res, ev_white = sheaf_from_bundle_samples(
        points,
        raw_lc_transport,
        bandwidth=0.8,
        connectivity="complete",
        manifold=manifold,
        fiber_metrics=grams,
        whiten_metrics=True,
        is_unitary=True,
        verify_unitary=True,
    )
    assert isinstance(ev_white, SheafLaplacianEvidence)
    assert op_white.fiber_dim == 3
    assert op_white.fiber_metrics is None
    assert hk_res.bandwidth == pytest.approx(0.8)
    assert float(ev_white.orthogonality_defect) < 1e-6

    # Whitened O(3) operator is strictly isospectral to the unwhitened Riemannian
    # connection Laplacian with orthonormal edge restrictions F_u = R_u, F_v = R_u T_{v->u}
    # and vertex metric G_u = R_u^T R_u (similarity transform R Delta_Riem R^{-1} = Delta_white).
    whitening = bures_wasserstein_whitening_factor(points)
    raw_edge_transports = jax.vmap(raw_lc_transport)(
        points[op_white.receivers], points[op_white.senders]
    )
    r_u = whitening[op_white.senders]
    op_riem = SheafLaplacianOperator(
        op_white.graph,
        GeneralRestrictionTransport(r_u, r_u @ raw_edge_transports),
        edge_weights=op_white.edge_weights,
        fiber_metrics=grams,
    )
    eigs_white = np.linalg.eigvalsh(np.asarray(la.materialize(op_white, _MAT_POLICY)))
    eigs_riem = np.sort(
        np.real(np.linalg.eigvals(np.asarray(la.materialize(op_riem, _MAT_POLICY))))
    )
    np.testing.assert_allclose(eigs_white, eigs_riem, atol=1e-10, rtol=1e-10)
    assert np.all(eigs_white >= -1e-9)

    # Also verify whiten_metrics=False preserves explicit fiber_metrics and G-self-adjointness.
    op_metric, _, ev_metric = sheaf_from_bundle_samples(
        points,
        raw_lc_transport,
        bandwidth=0.8,
        connectivity="complete",
        manifold=manifold,
        fiber_metrics=grams,
        whiten_metrics=False,
        is_unitary=False,
        verify_unitary=False,
    )
    assert ev_metric.has_fiber_metrics is True
    assert op_metric.properties.certifies("self_adjoint")
    _assert_operator_contracts(op_metric, jr.key(777))

    # Geodesic triangle holonomy detects positive Bures-Wasserstein curvature.
    hol = sheaf_holonomy_evidence(
        op_white.graph,
        op_white.transport,
        [[0, 1, 2], [0, 3, 4]],
        tolerance=1e-6,
    )
    assert isinstance(hol, SheafHolonomyEvidence)
    assert hol.holonomies.shape == (2, 3, 3)
    assert float(hol.max_deviation) > 1e-3
    assert not bool(hol.flat)
    # Holonomy matrices themselves are orthogonal in O(3).
    h0 = np.asarray(hol.holonomies[0])
    np.testing.assert_allclose(h0.T @ h0, np.eye(3), atol=1e-6)

    # Commuting diagonal SPD(2) submanifold is flat -> zero holonomy.
    flat_points = jnp.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 1.3]],
            [[1.4, 0.0], [0.0, 2.5]],
        ],
        dtype=jnp.float64,
    )
    flat_grams = bures_wasserstein_fiber_gram(flat_points)
    op_flat_bw, _, _ = sheaf_from_bundle_samples(
        flat_points,
        raw_lc_transport,
        bandwidth=0.8,
        connectivity="complete",
        manifold=manifold,
        fiber_metrics=flat_grams,
        whiten_metrics=True,
        is_unitary=True,
        verify_unitary=True,
    )
    hol_flat_bw = sheaf_holonomy_evidence(
        op_flat_bw.graph, op_flat_bw.transport, [[0, 1, 2]], tolerance=1e-6
    )
    assert bool(hol_flat_bw.flat)
    assert float(hol_flat_bw.max_deviation) < 1e-8

    # Midpoint mode on BuresWassersteinSPDManifold(2) with Belkin-Niyogi scaling.
    op_mid, hk_mid, ev_mid = sheaf_from_bundle_samples(
        flat_points,
        lambda src, tgt: manifold.transport_matrix(src, tgt, whitened=True),
        bandwidth=0.8,
        connectivity="complete",
        manifold=manifold,
        belkin_niyogi_dim=3,
        midpoint_mode=True,
        is_unitary=True,
        verify_unitary=True,
    )
    assert ev_mid.belkin_niyogi_scale is not None
    np.testing.assert_allclose(
        np.asarray(ev_mid.belkin_niyogi_scale),
        np.asarray(hk_mid.belkin_niyogi_scale),
        atol=1e-14,
    )
    assert float(ev_mid.orthogonality_defect) < 1e-6
    assert op_mid.fiber_dim == 3


@pytest.mark.strict_jax
def test_sheaf_heat_flow_decays_energy_and_converges_to_harmonic_projection() -> None:
    # Flat SO(2) connection on a 4-cycle: 2-dimensional harmonic kernel spanned by Q_i e_a.
    graph = _reciprocal_graph(
        4, ((0, 1), (1, 2), (2, 3), (0, 3)), weights=[1.2, 0.9, 1.5, 1.1]
    )
    frames = np.stack([_rotation2(theta) for theta in (0.0, 0.4, -0.7, 1.1)])
    # Canonical sorted edges: (0,1), (0,3), (1,2), (2,3).
    canonical = ((0, 1), (0, 3), (1, 2), (2, 3))
    transports = np.stack([frames[u] @ frames[v].T for u, v in canonical])
    op = SheafLaplacianOperator(
        graph,
        FixedMatrixEdgeTransport(jnp.asarray(transports), is_unitary=True),
        edge_weight_key="weight",
    )

    s0 = jr.normal(jr.key(303), (4, 2), dtype=jnp.float64)
    times = (0.0, 0.1, 0.5, 2.0, 15.0)
    energies: list[float] = []
    dense_l = np.asarray(la.materialize(op, _MAT_POLICY))

    final_state: Array = s0
    for t in times:
        res = sheaf_heat_flow(op, s0, t)
        assert bool(jnp.all(res.status == 0))
        state = jnp.asarray(res.value)
        expected = np.asarray(
            jsp.linalg.expm(-t * dense_l) @ np.asarray(s0).reshape((-1,))
        )
        np.testing.assert_allclose(
            np.asarray(state).reshape((-1,)), expected, atol=1e-7, rtol=1e-7
        )
        energies.append(float(op.energy(state)))
        final_state = state

    # Strictly non-increasing Dirichlet energy along heat flow.
    for prev, curr in zip(energies[:-1], energies[1:], strict=True):
        assert curr <= prev + 1e-12
    assert energies[-1] < 1e-9

    # Final state matches exact orthogonal projection onto ker(Delta_F).
    evals, evecs = np.linalg.eigh(dense_l)
    kernel = evecs[:, evals < 1e-10]
    assert kernel.shape == (8, 2)
    projected = kernel @ (kernel.T @ np.asarray(s0).reshape((-1,)))
    np.testing.assert_allclose(
        np.asarray(final_state).reshape((-1,)), projected, atol=1e-7
    )


@pytest.mark.strict_jax
def test_sheaf_harmonic_extension_recovers_exact_harmonic_section() -> None:
    # 5-node path graph with arbitrary SO(2) connection (tree => flat, exact harmonic sections).
    graph = _reciprocal_graph(
        5, ((0, 1), (1, 2), (2, 3), (3, 4)), weights=[1.0, 1.5, 0.8, 2.0]
    )
    thetas = (0.2, -0.5, 0.9, -0.3)
    transports = np.stack([_rotation2(theta) for theta in thetas])
    op = SheafLaplacianOperator(
        graph,
        FixedMatrixEdgeTransport(jnp.asarray(transports), is_unitary=True),
        edge_weight_key="weight",
    )

    # Boundary nodes: endpoints 0 and 4; interior nodes: 1, 2, 3.
    bmask = jnp.asarray([True, False, False, False, True], dtype=jnp.bool_)
    bvals = jnp.asarray(
        [[1.2, -0.7], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-0.4, 2.1]],
        dtype=jnp.float64,
    )
    result = sheaf_harmonic_extension(op, bmask, bvals)
    assert bool(result.successful)
    solution = jnp.asarray(result.value)
    assert solution.shape == (5, 2)

    # Boundary values preserved identically; interior Laplacian residual vanishes.
    np.testing.assert_allclose(np.asarray(solution[0]), np.asarray(bvals[0]), atol=1e-14)
    np.testing.assert_allclose(np.asarray(solution[4]), np.asarray(bvals[4]), atol=1e-14)
    residual = op.mv(solution)
    np.testing.assert_allclose(np.asarray(residual[1:4]), 0.0, atol=1e-10)

    # Also test harmonic extension with SPD fiber_metrics and heterogeneous fiber_mask.
    metrics = _random_spd(jr.key(404), 5, 2)
    fiber_mask = jnp.asarray(
        [[True, True], [True, False], [True, True], [True, True], [True, True]],
        dtype=jnp.bool_,
    )
    op_masked = SheafLaplacianOperator(
        graph,
        FixedMatrixEdgeTransport(jnp.asarray(transports), is_unitary=True),
        edge_weight_key="weight",
        fiber_metrics=metrics,
        fiber_mask=fiber_mask,
    )
    res_masked = sheaf_harmonic_extension(op_masked, bmask, bvals)
    assert bool(res_masked.successful)
    sol_masked = jnp.asarray(res_masked.value)
    np.testing.assert_array_equal(np.asarray(sol_masked[1, 1]), 0.0)
    res_interior = op_masked.mv(sol_masked)[1:4]
    np.testing.assert_allclose(np.asarray(res_interior), 0.0, atol=1e-10)


@pytest.mark.strict_jax
def test_jit_and_grad_through_trainable_transports_and_role_resolution() -> None:
    graph = _reciprocal_graph(
        4, ((0, 1), (1, 2), (2, 3), (0, 3)), weights=[1.0, 1.5, 2.0, 0.7]
    )
    k1, k2, k3, k4, k5 = jr.split(jr.key(505), 5)
    x = jr.normal(k1, (4, 5), dtype=jnp.float64)

    # 1. CirculantOrthogonalTransport (fiber_dim = 5 -> 2 free phases).
    circ = CirculantOrthogonalTransport(
        jr.normal(k2, (4, 2), dtype=jnp.float64), fiber_dim=5
    )

    def circ_loss(transport: CirculantOrthogonalTransport) -> Array:
        op = SheafLaplacianOperator(
            graph, transport, edge_weight_key="weight", normalization="symmetric"
        )
        return jnp.sum(jnp.square(op.mv(x))) + op.energy(x)

    val_c, grad_c = eqx.filter_jit(eqx.filter_value_and_grad(circ_loss))(circ)
    assert np.isfinite(float(val_c))
    assert bool(jnp.all(jnp.isfinite(grad_c.phases)))
    assert float(jnp.linalg.norm(grad_c.phases)) > 1e-6

    # 2. LowRankCayleyTransport.
    cayley = LowRankCayleyTransport(
        jr.normal(k3, (4, 5, 2), dtype=jnp.float64),
        jr.normal(k4, (4, 5, 2), dtype=jnp.float64),
    )

    def cayley_loss(transport: LowRankCayleyTransport) -> Array:
        op = SheafLaplacianOperator(graph, transport, edge_weight_key="weight")
        return op.energy(x) + jnp.sum(jnp.square(op.mv(x)))

    val_k, grad_k = eqx.filter_jit(eqx.filter_value_and_grad(cayley_loss))(cayley)
    assert np.isfinite(float(val_k))
    assert bool(jnp.all(jnp.isfinite(grad_k.left_factors)))
    assert bool(jnp.all(jnp.isfinite(grad_k.right_factors)))
    assert float(jnp.linalg.norm(grad_k.left_factors)) > 1e-6

    # 3. ContinuousConnectionTransport with EdgeTransportContext.
    coords = jr.normal(k5, (4, 2), dtype=jnp.float64)
    senders_canon = jnp.asarray([0, 0, 1, 2], dtype=jnp.int32)
    receivers_canon = jnp.asarray([1, 3, 2, 3], dtype=jnp.int32)
    ctx = EdgeTransportContext(
        source_coordinates=coords[senders_canon],
        target_coordinates=coords[receivers_canon],
    )
    conn = ContinuousConnectionTransport(
        coord_dim=2, head="circulant", fiber_dim=5, hidden_width=8, depth=1, key=k5
    )

    def conn_loss(transport: ContinuousConnectionTransport) -> Array:
        op = SheafLaplacianOperator(
            graph, transport, edge_weight_key="weight", transport_context=ctx
        )
        return op.energy(x)

    val_n, grad_n = eqx.filter_jit(eqx.filter_value_and_grad(conn_loss))(conn)
    assert np.isfinite(float(val_n))
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grad_n, eqx.is_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in grad_leaves)

    # 4. Role resolution inside a ParameterOwner holding SheafLaplacianOperator.
    class _TrainableSheafModel(StrictModule, ParameterOwner):
        operator: SheafLaplacianOperator

    model = _TrainableSheafModel(
        SheafLaplacianOperator(graph, circ, edge_weight_key="weight")
    )
    require_parameter_roles(model, context="sheaf-training")
    roles = resolve_array_roles(model)
    assert not roles.unclassified
    assert not roles.violations
    role_map = dict(zip(roles.paths, roles.roles, strict=True))
    assert role_map[".operator.transport.phases"] is ArrayRole.PARAMETER
    assert role_map[".operator.edge_weights"] is ArrayRole.FIXED

    # 5. Portable artifact registry checks.
    for cls in (
        SheafLaplacianOperator,
        SheafLaplacianEvidence,
        SheafHolonomyEvidence,
    ):
        aid = artifact_value_id(cls)
        assert artifact_value(aid) is cls


@pytest.mark.strict_jax
def test_validation_errors_and_public_graph_exports() -> None:
    # Public facade export completeness across Wave 3B, 3C, and 3D.
    expected_exports = (
        "AmbientDim",
        "EdgeDim",
        "IntrinsicDim",
        "KNNSymmetrization",
        "LocalTangentFrameResult",
        "ManifoldGraphConnectivity",
        "ManifoldHeatKernelResult",
        "NodeDim",
        "ProcrustesTransportEvidence",
        "estimate_local_tangent_frames",
        "manifold_heat_kernel_graph",
        "procrustes_edge_transports",
        "AbstractEdgeTransport",
        "CirculantOrthogonalTransport",
        "ContinuousConnectionHead",
        "ContinuousConnectionTransport",
        "DelayEdgeTransport",
        "DenseOrthogonalTransport",
        "DiagonalEdgeTransport",
        "EdgeTransportContext",
        "EdgeTransportKind",
        "FixedMatrixEdgeTransport",
        "GeneralRestrictionTransport",
        "IdentityEdgeTransport",
        "LowRankCayleyTransport",
        "TransportOrthogonalityEvidence",
        "project_to_circulant_orthogonal",
        "SheafHolonomyEvidence",
        "SheafLaplacianEvidence",
        "SheafLaplacianOperator",
        "SheafNormalization",
        "sheaf_coboundary_apply",
        "sheaf_dirichlet_energy",
        "sheaf_from_bundle_samples",
        "sheaf_harmonic_extension",
        "sheaf_heat_flow",
        "sheaf_holonomy_evidence",
        "sheaf_laplacian_apply",
        "sheaf_laplacian_apply_modal",
    )
    for name in expected_exports:
        assert name in graph_pkg.__all__
        assert getattr(graph_pkg, name) is not None
    assert graph_pkg.SheafNormalization is exterior.SheafNormalization

    # Input validation error contracts.
    graph = _reciprocal_graph(3, ((0, 1), (1, 2)), weights=[1.0, 2.0])
    t = IdentityEdgeTransport(num_edges=2, fiber_dim=2)
    op = SheafLaplacianOperator(graph, t, edge_weight_key="weight")
    x = jnp.ones((3, 2), dtype=jnp.float64)

    with pytest.raises(ValueError, match="normalization"):
        SheafLaplacianOperator(
            graph,
            t,
            normalization="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="At most one|at most one"):
        SheafLaplacianOperator(
            graph, t, edge_weights=jnp.ones((2,)), edge_weight_key="weight"
        )
    with pytest.raises(ValueError, match="nonnegative"):
        SheafLaplacianOperator(graph, t, edge_weights=jnp.asarray([1.0, -0.5]))
    with pytest.raises(ValueError, match="time"):
        sheaf_heat_flow(op, x, -0.1)
    with pytest.raises(ValueError, match="at least one boundary"):
        sheaf_harmonic_extension(op, jnp.zeros((3,), dtype=jnp.bool_), x)
    with pytest.raises(ValueError, match="at least one interior"):
        sheaf_harmonic_extension(op, jnp.ones((3,), dtype=jnp.bool_), x)
    with pytest.raises(ValueError, match="not present in graph"):
        sheaf_holonomy_evidence(graph, t, [[0, 1, 2]])
    with pytest.raises(ValueError, match="reverse"):
        one_dir = GraphIR(
            senders=jnp.asarray([0], dtype=jnp.int32),
            receivers=jnp.asarray([1], dtype=jnp.int32),
            n_node=jnp.asarray([2], dtype=jnp.int32),
            n_edge=jnp.asarray([1], dtype=jnp.int32),
        )
        SheafLaplacianOperator(one_dir, IdentityEdgeTransport(fiber_dim=2))
    with pytest.raises(ValueError, match="Self-loops"):
        self_loop = GraphIR(
            senders=jnp.asarray([0, 0], dtype=jnp.int32),
            receivers=jnp.asarray([0, 0], dtype=jnp.int32),
            n_node=jnp.asarray([2], dtype=jnp.int32),
            n_edge=jnp.asarray([2], dtype=jnp.int32),
        )
        SheafLaplacianOperator(self_loop, IdentityEdgeTransport(fiber_dim=2))


@pytest.mark.strict_jax
def test_explicit_batch_ndim_disambiguates_equal_extent_shapes() -> None:
    # Equal extents B == N == d == C == 3: old heuristic misparsed B as N.
    graph = _reciprocal_graph(3, ((0, 1), (1, 2), (0, 2)), weights=[1.2, 0.7, 2.3])
    k1, k2, k3, k4 = jr.split(jr.key(601), 4)
    transport = FixedMatrixEdgeTransport(
        _random_orthogonal(k1, 3, 3), is_unitary=True, verify_unitary=True
    )
    op = SheafLaplacianOperator(graph, transport, edge_weight_key="weight")

    # 1. Shape (B=3, N=3, d=3): batch_ndim=1 matches jax.vmap; batch_ndim=0 treats axis 2 as channels.
    x_333 = jr.normal(k2, (3, 3, 3), dtype=jnp.float64)
    out_batched = sheaf_laplacian_apply(
        graph, x_333, transport, edge_weight_key="weight", batch_ndim=1
    )
    ref_vmap = jax.vmap(op.mv)(x_333)
    np.testing.assert_allclose(np.asarray(out_batched), np.asarray(ref_vmap), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(op.apply_section(x_333, batch_ndim=1)),
        np.asarray(ref_vmap),
        atol=1e-12,
    )
    e_batched = sheaf_dirichlet_energy(
        graph, x_333, transport, edge_weight_key="weight", batch_ndim=1
    )
    assert e_batched.shape == (3,)
    np.testing.assert_allclose(
        np.asarray(e_batched), np.asarray(jax.vmap(op.energy)(x_333)), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(op.energy(x_333, batch_ndim=1)),
        np.asarray(e_batched),
        atol=1e-12,
    )
    cob_batched = sheaf_coboundary_apply(
        graph, x_333, transport, edge_weight_key="weight", batch_ndim=1
    )
    assert cob_batched.shape == (3, 3, 3)
    np.testing.assert_allclose(
        np.asarray(cob_batched),
        np.asarray(
            jax.vmap(
                lambda s: sheaf_coboundary_apply(
                    graph, s, transport, edge_weight_key="weight"
                )
            )(x_333)
        ),
        atol=1e-12,
    )

    out_channels = op.apply_section(x_333, batch_ndim=0)
    expected_channels = jnp.stack([op.mv(x_333[:, :, c]) for c in range(3)], axis=-1)
    np.testing.assert_allclose(
        np.asarray(out_channels), np.asarray(expected_channels), atol=1e-12
    )
    assert not np.allclose(np.asarray(out_batched), np.asarray(out_channels))

    # 2. Shape (B=2, N=3, d=3, C=3) with batch_ndim=1 matches jax.vmap(op.apply_section).
    x_2333 = jr.normal(k3, (2, 3, 3, 3), dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(op.apply_section(x_2333, batch_ndim=1)),
        np.asarray(jax.vmap(op.apply_section)(x_2333)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(op.energy(x_2333, batch_ndim=1)),
        np.asarray(jax.vmap(op.energy)(x_2333)),
        atol=1e-12,
    )

    # 3. Modal fast path with equal extents (B=3, N=3, M=3) for fiber_dim=5 (M = 5 // 2 + 1 = 3).
    delay_t = DelayEdgeTransport(
        jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float64), fiber_dim=5, period=1.0
    )
    op_modal = SheafLaplacianOperator(
        graph, delay_t, fiber_dim=5, edge_weight_key="weight"
    )
    x_spatial = jr.normal(k4, (3, 3, 5), dtype=jnp.float64)
    x_hat = jnp.fft.rfft(x_spatial, axis=-1)
    assert x_hat.shape == (3, 3, 3)
    modal_batched = sheaf_laplacian_apply_modal(
        graph, x_hat, delay_t, fiber_dim=5, edge_weight_key="weight", batch_ndim=1
    )
    ref_modal = jax.vmap(op_modal.apply_modal_section)(x_hat)
    np.testing.assert_allclose(
        np.asarray(modal_batched), np.asarray(ref_modal), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(op_modal.apply_modal_section(x_hat, batch_ndim=1)),
        np.asarray(ref_modal),
        atol=1e-12,
    )

    # 4. Invalid batch_ndim and axis mismatches fail closed.
    with pytest.raises(ValueError, match="nonnegative"):
        op.apply_section(x_333, batch_ndim=-1)
    with pytest.raises(TypeError, match="integer"):
        op.apply_section(x_333, batch_ndim=True)
    with pytest.raises(TypeError, match="integer"):
        op.apply_section(
            x_333,
            batch_ndim=1.5,  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="num_nodes"):
        op.apply_section(x_2333, batch_ndim=0)
    with pytest.raises(ValueError, match="expected size"):
        op.apply_section(jnp.zeros((3, 4), dtype=jnp.float64))


@pytest.mark.strict_jax
def test_canonical_graph_edge_features_alignment() -> None:
    # 1. Reciprocal graph with unsorted directed edges and asymmetric/symmetric features.
    senders = jnp.asarray([2, 0, 1, 2, 0, 1], dtype=jnp.int32)
    receivers = jnp.asarray([0, 2, 2, 1, 1, 0], dtype=jnp.int32)
    # Directed pairs: (2,0), (0,2), (1,2), (2,1), (0,1), (1,0)
    # Canonical sorted undirected pairs: (0,1), (0,2), (1,2)
    feats = jnp.asarray(
        [
            [20.0, 2.0],  # (2, 0)
            [10.0, 4.0],  # (0, 2)
            [30.0, 6.0],  # (1, 2)
            [50.0, 8.0],  # (2, 1)
            [1.0, 3.0],  # (0, 1)
            [5.0, 7.0],  # (1, 0)
        ],
        dtype=jnp.float64,
    )
    g_recip = GraphIR(
        nodes=jnp.zeros((3, 1), dtype=jnp.float64),
        edges={"features": feats},
        senders=senders,
        receivers=receivers,
        n_node=jnp.asarray([3], dtype=jnp.int32),
        n_edge=jnp.asarray([6], dtype=jnp.int32),
        validate=True,
    )
    aligned_recip = eqx.filter_jit(
        lambda g: _canonical_graph_edge_features(g, "features", "reciprocal")
    )(g_recip)
    assert aligned_recip is not None
    expected_recip = np.asarray(
        [
            [3.0, 5.0],  # avg((0,1), (1,0))
            [15.0, 3.0],  # avg((0,2), (2,0))
            [40.0, 7.0],  # avg((1,2), (2,1))
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.asarray(aligned_recip), expected_recip, atol=1e-14)
    assert _canonical_graph_edge_features(g_recip, "missing", "reciprocal") is None

    # 2. Undirected-once graph with reversed/unsorted endpoints matches lexsort permutation.
    g_once = GraphIR(
        nodes=jnp.zeros((3, 1), dtype=jnp.float64),
        edges={
            "features": jnp.asarray(
                [[2.0, 20.0], [3.0, 30.0], [1.0, 10.0]], dtype=jnp.float64
            )
        },
        senders=jnp.asarray([2, 2, 1], dtype=jnp.int32),
        receivers=jnp.asarray([0, 1, 0], dtype=jnp.int32),
        n_node=jnp.asarray([3], dtype=jnp.int32),
        n_edge=jnp.asarray([3], dtype=jnp.int32),
        validate=True,
    )
    aligned_once = _canonical_graph_edge_features(g_once, "features", "undirected_once")
    assert aligned_once is not None
    # Sorted canonical order: (0,1) from index 2, (0,2) from index 0, (1,2) from index 1.
    np.testing.assert_allclose(
        np.asarray(aligned_once),
        np.asarray([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float64),
        atol=1e-14,
    )

    # 3. Padded reciprocal graph zeroes inactive edge slots.
    padded = pad_with_graphs(g_recip, n_node=5, n_edge=10)
    aligned_pad = _canonical_graph_edge_features(padded, "features", "reciprocal")
    assert aligned_pad is not None
    assert aligned_pad.shape == (5, 2)
    np.testing.assert_allclose(np.asarray(aligned_pad[:3]), expected_recip, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(aligned_pad[3:]), 0.0)


@pytest.mark.strict_jax
def test_midpoint_mode_unitary_whitening_with_scale_isometries() -> None:
    manifold = EuclideanManifold((2,))
    points = jnp.asarray(
        [[0.0, 0.0], [0.8, 0.2], [0.3, 1.1], [-0.6, 0.9], [1.2, -0.4]],
        dtype=jnp.float64,
    )

    def scale_fn(x: Array, /) -> Array:
        return jnp.asarray(1.0, dtype=jnp.float64) + jnp.asarray(
            0.35, dtype=jnp.float64
        ) * jnp.sum(x * x)

    scales = jax.vmap(scale_fn)(points)
    eye2 = jnp.eye(2, dtype=jnp.float64)[None, :, :]
    metrics = (scales * scales)[:, None, None] * eye2

    # Exact scale isometry f(x, y) = (s(x) / s(y)) I: G_y(f w, f w) == G_x(w, w).
    def scale_isometry(x: Array, y: Array, /) -> Array:
        return (scale_fn(x) / scale_fn(y)) * jnp.eye(2, dtype=jnp.float64)

    op, _, ev = sheaf_from_bundle_samples(
        points,
        scale_isometry,
        bandwidth=1.0,
        connectivity="complete",
        manifold=manifold,
        fiber_metrics=metrics,
        whiten_metrics=True,
        midpoint_mode=True,
        is_unitary=True,
        verify_unitary=True,
    )
    assert op.fiber_metrics is None
    assert float(ev.orthogonality_defect) < 1e-12

    # Scale + orthogonal rotation isometry f(x, y) = (s(x) / s(y)) R(theta(x) - theta(y)).
    def rot_scale_isometry(x: Array, y: Array, /) -> Array:
        theta = x[0] - y[0] + jnp.asarray(0.5, dtype=jnp.float64) * (x[1] - y[1])
        c, s = jnp.cos(theta), jnp.sin(theta)
        rot = jnp.asarray([[c, -s], [s, c]], dtype=jnp.float64)
        return (scale_fn(x) / scale_fn(y)) * rot

    _, _, ev_rot = sheaf_from_bundle_samples(
        points,
        rot_scale_isometry,
        bandwidth=1.0,
        connectivity="complete",
        manifold=manifold,
        fiber_metrics=metrics,
        whiten_metrics=True,
        midpoint_mode=True,
        is_unitary=True,
        verify_unitary=True,
    )
    assert float(ev_rot.orthogonality_defect) < 1e-12

    # Singular and rectangular midpoint maps fail closed.
    with pytest.raises(ValueError, match="invertible"):
        sheaf_from_bundle_samples(
            points,
            lambda _x, _y: jnp.zeros((2, 2), dtype=jnp.float64),
            bandwidth=1.0,
            connectivity="complete",
            manifold=manifold,
            fiber_metrics=metrics,
            whiten_metrics=True,
            midpoint_mode=True,
            is_unitary=True,
        )
    with pytest.raises(ValueError, match="square"):
        sheaf_from_bundle_samples(
            points,
            lambda _x, _y: jnp.ones((3, 2), dtype=jnp.float64),
            bandwidth=1.0,
            connectivity="complete",
            manifold=manifold,
            fiber_metrics=metrics,
            whiten_metrics=True,
            midpoint_mode=True,
            is_unitary=True,
        )


@pytest.mark.strict_jax
def test_holonomy_non_unitary_general_restrictions_and_duplicate_edge_refusal() -> None:
    # 1. Backtracking 2-cycle [0, 1] on non-unitary DiagonalEdgeTransport(2.0, unitary=False).
    edge_graph = _reciprocal_graph(2, ((0, 1),), weights=[1.0])
    diag_t = DiagonalEdgeTransport(
        jnp.asarray([[2.0, 3.0]], dtype=jnp.float64), unitary=False
    )
    hol_back = sheaf_holonomy_evidence(edge_graph, diag_t, [[0, 1]])
    assert float(hol_back.max_deviation) < 1e-12
    assert bool(hol_back.flat)

    # 2. Constant GeneralRestrictionTransport(2I, 2I) and non-orthogonal (A, A) on triangle.
    tri_graph = _reciprocal_graph(3, ((0, 1), (1, 2), (0, 2)), weights=[1.0, 1.0, 1.0])
    two_eye = jnp.broadcast_to(
        jnp.asarray(2.0, dtype=jnp.float64) * jnp.eye(2, dtype=jnp.float64), (3, 2, 2)
    )
    hol_const = sheaf_holonomy_evidence(
        tri_graph, GeneralRestrictionTransport(two_eye, two_eye), [[0, 1, 2]]
    )
    assert float(hol_const.max_deviation) < 1e-12
    assert bool(hol_const.flat)

    a_mat = jnp.asarray([[2.0, 0.7], [-0.3, 1.5]], dtype=jnp.float64)
    a_batch = jnp.broadcast_to(a_mat[None, :, :], (3, 2, 2))
    hol_nonortho = sheaf_holonomy_evidence(
        tri_graph, GeneralRestrictionTransport(a_batch, a_batch), [[0, 1, 2]]
    )
    assert float(hol_nonortho.max_deviation) < 1e-12
    assert bool(hol_nonortho.flat)

    # 3. Nontrivial GeneralRestrictionTransport matches exact product of F_u^{-1} F_v / F_v^{-1} F_u.
    f_u = jnp.asarray(
        [
            [[2.0, 0.5], [0.0, 1.5]],  # (0, 1)
            [[1.2, -0.4], [0.3, 2.0]],  # (0, 2)
            [[1.8, 0.2], [-0.5, 1.1]],  # (1, 2)
        ],
        dtype=jnp.float64,
    )
    f_v = jnp.asarray(
        [
            [[1.5, -0.2], [0.4, 2.2]],  # (0, 1)
            [[2.1, 0.6], [-0.1, 0.9]],  # (0, 2)
            [[0.8, 0.3], [0.2, 1.7]],  # (1, 2)
        ],
        dtype=jnp.float64,
    )
    hol_gen = sheaf_holonomy_evidence(
        tri_graph, GeneralRestrictionTransport(f_u, f_v), [[0, 1, 2]]
    )
    # Cycle 0 -> 1 (fwd, e=0), 1 -> 2 (fwd, e=2), 2 -> 0 (rev, e=1):
    # step_01 = F_v0^{-1} F_u0, step_12 = F_v2^{-1} F_u2, step_20 = F_u1^{-1} F_v1.
    f_u_np, f_v_np = np.asarray(f_u), np.asarray(f_v)
    expected_h = (
        np.linalg.solve(f_u_np[1], f_v_np[1])
        @ np.linalg.solve(f_v_np[2], f_u_np[2])
        @ np.linalg.solve(f_v_np[0], f_u_np[0])
    )
    np.testing.assert_allclose(np.asarray(hol_gen.holonomies[0]), expected_h, atol=1e-12)

    # 4. Singular and rectangular restrictions/transports fail closed.
    with pytest.raises(ValueError, match="invertible"):
        sheaf_holonomy_evidence(
            edge_graph,
            GeneralRestrictionTransport(
                jnp.zeros((1, 2, 2), dtype=jnp.float64),
                jnp.eye(2, dtype=jnp.float64)[None, :, :],
            ),
            [[0, 1]],
        )
    with pytest.raises(ValueError, match="square"):
        sheaf_holonomy_evidence(
            edge_graph,
            GeneralRestrictionTransport(
                jnp.ones((1, 3, 2), dtype=jnp.float64),
                jnp.ones((1, 3, 2), dtype=jnp.float64),
            ),
            [[0, 1]],
        )
    with pytest.raises(ValueError, match="invertible"):
        sheaf_holonomy_evidence(
            edge_graph,
            DiagonalEdgeTransport(
                jnp.asarray([[0.0, 1.0]], dtype=jnp.float64), unitary=False
            ),
            [[0, 1]],
        )

    # 5. Duplicate active edge under edge_mask fails closed instead of silently overwriting.
    dup_graph = GraphIR(
        nodes=jnp.zeros((2, 1), dtype=jnp.float64),
        senders=jnp.asarray([0, 0], dtype=jnp.int32),
        receivers=jnp.asarray([1, 1], dtype=jnp.int32),
        n_node=jnp.asarray([2], dtype=jnp.int32),
        n_edge=jnp.asarray([2], dtype=jnp.int32),
        edge_mask=jnp.asarray([True, True], dtype=jnp.bool_),
        validate=True,
    )
    with pytest.raises(ValueError, match="duplicate active edge"):
        sheaf_holonomy_evidence(
            dup_graph,
            IdentityEdgeTransport(num_edges=2, fiber_dim=2),
            [[0, 1]],
            edge_semantics="undirected_once",
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("normalization", ["none", "symmetric", "random_walk"])
def test_inactive_mask_nan_and_inf_never_contaminates_active_outputs(
    normalization: SheafNormalization,
) -> None:
    base = _reciprocal_graph(3, ((0, 1), (1, 2), (0, 2)), weights=[1.5, 2.0, 0.8])
    padded = pad_with_graphs(base, n_node=4, n_edge=8)
    fiber_mask = jnp.asarray(
        [
            [True, False, True],
            [True, True, False],
            [False, True, True],
            [True, True, True],  # node 3 is masked out via node_mask=False
        ],
        dtype=jnp.bool_,
    )
    k1, k2, k3, k4 = jr.split(jr.key(707), 4)
    ortho = _random_orthogonal(k1, 4, 3)
    src_maps = jr.normal(k2, (4, 2, 3), dtype=jnp.float64)
    tgt_maps = jr.normal(k3, (4, 2, 3), dtype=jnp.float64)
    metrics = _random_spd(k4, 4, 3)

    x_clean = jr.normal(jr.key(708), (4, 3), dtype=jnp.float64)
    active_mask = padded.node_mask[:, None] & fiber_mask  # ty: ignore[not-subscriptable]
    x_clean = jnp.where(active_mask, x_clean, jnp.asarray(0.0, dtype=jnp.float64))
    x_poisoned = x_clean.at[0, 1].set(jnp.nan).at[1, 2].set(jnp.inf).at[3, 0].set(jnp.nan)

    operators = (
        SheafLaplacianOperator(
            padded,
            FixedMatrixEdgeTransport(ortho, is_unitary=True),
            edge_weight_key="weight",
            normalization=normalization,
            fiber_mask=fiber_mask,
        ),
        SheafLaplacianOperator(
            padded,
            FixedMatrixEdgeTransport(ortho, is_unitary=True),
            edge_weight_key="weight",
            normalization=normalization,
            fiber_metrics=metrics,
            fiber_mask=fiber_mask,
        ),
        SheafLaplacianOperator(
            padded,
            GeneralRestrictionTransport(src_maps, tgt_maps),
            edge_weight_key="weight",
            normalization=normalization,
            fiber_mask=fiber_mask,
        ),
    )

    active_np = np.asarray(active_mask)
    for op in operators:
        y_clean = op.mv(x_clean)
        y_poison = op.mv(x_poisoned)
        assert bool(jnp.all(jnp.isfinite(y_poison)))
        np.testing.assert_allclose(
            np.asarray(y_poison)[active_np],
            np.asarray(y_clean)[active_np],
            atol=1e-13,
            rtol=1e-13,
        )
        np.testing.assert_array_equal(np.asarray(y_poison)[~active_np], 0.0)

        adj_clean = op.adjoint_mv(x_clean)
        adj_poison = op.adjoint_mv(x_poisoned)
        assert bool(jnp.all(jnp.isfinite(adj_poison)))
        np.testing.assert_allclose(
            np.asarray(adj_poison)[active_np],
            np.asarray(adj_clean)[active_np],
            atol=1e-13,
            rtol=1e-13,
        )
        np.testing.assert_array_equal(np.asarray(adj_poison)[~active_np], 0.0)

        grad_poison = jax.grad(lambda v: jnp.sum(jnp.square(op.mv(v))))(x_poisoned)
        assert bool(jnp.all(jnp.isfinite(grad_poison)))
        np.testing.assert_array_equal(np.asarray(grad_poison)[~active_np], 0.0)


@pytest.mark.strict_jax
def test_native_linalg_failure_evidence_fails_closed() -> None:
    graph = _reciprocal_graph(2, ((0, 1),), weights=[1.0])
    t = IdentityEdgeTransport(num_edges=1, fiber_dim=2)
    # SPD fiber_metrics whose smallest eigenvalue 1e-12 is strictly below degree_tolerance=1e-6:
    # Cholesky validation passes, but hermitian_inverse_sqrt reports valid=False and must fail closed.
    near_singular = jnp.asarray(
        [
            [[1.0, 0.0], [0.0, 1e-12]],
            [[1.0, 0.0], [0.0, 1.0]],
        ],
        dtype=jnp.float64,
    )
    op = SheafLaplacianOperator(
        graph,
        t,
        edge_weight_key="weight",
        normalization="symmetric",
        fiber_metrics=near_singular,
        degree_tolerance=1e-6,
    )
    x = jnp.ones((2, 2), dtype=jnp.float64)
    with pytest.raises(ValueError, match="positive definite"):
        op.mv(x)

    # Traced non-SPD fiber_metrics fails closed under JIT via eqx.error_if.
    bad_metrics = jnp.asarray(
        [
            [[-1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ],
        dtype=jnp.float64,
    )
    with pytest.raises(Exception, match="positive definite"):
        eqx.filter_jit(
            lambda m: sheaf_laplacian_apply(
                graph, x, t, edge_weight_key="weight", fiber_metrics=m
            )
        )(bad_metrics)


@pytest.mark.strict_jax
def test_from_coefficient_system_rejects_parallel_edges_and_traces_without_host_sync() -> (
    None
):
    # 1. Parallel 1-cells between vertices (0, 1) fail closed with ValueError.
    verts = EntitySet("vertices", 0, np.asarray([0, 1], dtype=np.int32))
    edges = EntitySet("edges", 1, np.asarray([0, 1], dtype=np.int32))
    relation = EdgeRelation(
        jnp.asarray([0, 1, 0, 1], dtype=jnp.int32),
        jnp.asarray([0, 0, 1, 1], dtype=jnp.int32),
        source_size=2,
        target_size=2,
    )
    incidence = OrientedIncidence(
        1,
        verts,
        edges,
        relation,
        jnp.asarray([-1.0, 1.0, -1.0, 1.0], dtype=jnp.float64),
    )
    topology = CellComplexTopology((verts, edges), (incidence,))
    parallel_sys = CoefficientSystem(
        topology,
        (jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (4, 2, 2)),),
    )
    with pytest.raises(ValueError, match="Parallel edges"):
        SheafLaplacianOperator.from_coefficient_system(parallel_sys)

    # 2. JIT tracing from_coefficient_system with traced edge coefficients & diagonal edge weights.
    graph = _reciprocal_graph(3, ((0, 1), (1, 2), (0, 2)), weights=[1.2, 0.9, 1.7])
    k1, k2 = jr.split(jr.key(808))
    ortho = _random_orthogonal(k1, 3, 2)
    base_sys = SheafLaplacianOperator(
        graph,
        FixedMatrixEdgeTransport(ortho, is_unitary=True),
        edge_weight_key="weight",
    ).to_coefficient_system()
    x = jr.normal(k2, (3, 2), dtype=jnp.float64)

    def apply_from_system(sys: CoefficientSystem, vec: Array) -> Array:
        op = SheafLaplacianOperator.from_coefficient_system(
            sys, degree=0, normalization="symmetric"
        )
        return op.mv(vec)

    eager_out = apply_from_system(base_sys, x)
    traced_out = eqx.filter_jit(apply_from_system)(base_sys, x)
    np.testing.assert_allclose(np.asarray(traced_out), np.asarray(eager_out), atol=1e-12)


@pytest.mark.strict_jax
def test_operator_id_distinguishes_graphs_metrics_tolerances_and_supports_tracing() -> (
    None
):
    g1 = _reciprocal_graph(3, ((0, 1), (1, 2)), weights=[1.0, 2.0])
    g2 = _reciprocal_graph(3, ((0, 1), (0, 2)), weights=[1.0, 2.0])
    t = IdentityEdgeTransport(num_edges=2, fiber_dim=2)

    op1 = SheafLaplacianOperator(g1, t, edge_weight_key="weight")
    op1_same = SheafLaplacianOperator(g1, t, edge_weight_key="weight")
    op2 = SheafLaplacianOperator(g2, t, edge_weight_key="weight")
    assert op1.operator_id == op1_same.operator_id
    assert op1.operator_id != op2.operator_id
    assert op1.source.space_id != op2.source.space_id

    op_tol = SheafLaplacianOperator(
        g1, t, edge_weight_key="weight", degree_tolerance=1e-6
    )
    assert op1.operator_id != op_tol.operator_id

    k1, k2 = jr.split(jr.key(909))
    m1 = _random_spd(k1, 3, 2)
    m2 = _random_spd(k2, 3, 2)
    op_m1 = SheafLaplacianOperator(g1, t, edge_weight_key="weight", fiber_metrics=m1)
    op_m2 = SheafLaplacianOperator(g1, t, edge_weight_key="weight", fiber_metrics=m2)
    assert op_m1.operator_id != op_m2.operator_id
    assert op_m1.source.pairing.pairing_id != op_m2.source.pairing.pairing_id
    assert op_m1.source.space_id != op_m2.source.space_id

    # Traced construction with default and explicit operator_id succeeds without host sync.
    x = jnp.ones((3, 2), dtype=jnp.float64)
    out_default = eqx.filter_jit(
        lambda m: SheafLaplacianOperator(
            g1, t, edge_weight_key="weight", fiber_metrics=m
        ).mv(x)
    )(m1)
    out_explicit = eqx.filter_jit(
        lambda m: SheafLaplacianOperator(
            g1, t, edge_weight_key="weight", fiber_metrics=m, operator_id="traced-custom"
        ).mv(x)
    )(m1)
    np.testing.assert_allclose(
        np.asarray(out_default), np.asarray(op_m1.mv(x)), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(out_explicit), np.asarray(op_m1.mv(x)), atol=1e-12
    )


@pytest.mark.strict_jax
def test_harmonic_extension_masks_connectivity_and_padded_nodes() -> None:
    # 1. Padded graph: boundary ONLY on padded node -> ValueError.
    path = _reciprocal_graph(3, ((0, 1), (1, 2)), weights=[1.2, 0.8])
    padded = pad_with_graphs(path, n_node=5, n_edge=6)
    p01, p12 = _rotation2(0.3), _rotation2(-0.5)
    eye2 = np.eye(2, dtype=np.float64)
    op_base = SheafLaplacianOperator(
        path,
        FixedMatrixEdgeTransport(jnp.asarray([p01, p12]), is_unitary=True),
        edge_weight_key="weight",
    )
    op_pad = SheafLaplacianOperator(
        padded,
        FixedMatrixEdgeTransport(jnp.asarray([p01, p12, eye2]), is_unitary=True),
        edge_weight_key="weight",
    )
    bvals_pad = jnp.asarray(
        [[1.0, -0.5], [0.0, 0.0], [-0.3, 1.4], [99.0, -77.0], [42.0, -11.0]],
        dtype=jnp.float64,
    )
    with pytest.raises(ValueError, match="at least one boundary"):
        sheaf_harmonic_extension(
            op_pad,
            jnp.asarray([False, False, False, True, False], dtype=jnp.bool_),
            bvals_pad,
        )

    # 2. Boundary on active endpoints AND padded node 3 with garbage values -> clean padded zeros.
    res_base = sheaf_harmonic_extension(
        op_base,
        jnp.asarray([True, False, True], dtype=jnp.bool_),
        bvals_pad[:3],
    )
    res_pad = sheaf_harmonic_extension(
        op_pad,
        jnp.asarray([True, False, True, True, False], dtype=jnp.bool_),
        bvals_pad,
    )
    assert bool(res_pad.successful)
    sol_pad = jnp.asarray(res_pad.value)
    np.testing.assert_allclose(
        np.asarray(sol_pad[:3]), np.asarray(res_base.value), atol=1e-11
    )
    np.testing.assert_array_equal(np.asarray(sol_pad[3:]), 0.0)

    # 3. Disconnected interior component fails closed.
    disconn = _reciprocal_graph(4, ((0, 1), (2, 3)), weights=[1.0, 1.0])
    op_disconn = SheafLaplacianOperator(
        disconn, IdentityEdgeTransport(num_edges=2, fiber_dim=2), edge_weight_key="weight"
    )
    with pytest.raises(ValueError, match="disconnected"):
        sheaf_harmonic_extension(
            op_disconn,
            jnp.asarray([True, False, False, False], dtype=jnp.bool_),
            jnp.ones((4, 2), dtype=jnp.float64),
        )

    # 4. Zero-weight edge disconnecting interior fails closed.
    zero_cut = _reciprocal_graph(3, ((0, 1), (1, 2)), weights=[1.0, 0.0])
    op_cut = SheafLaplacianOperator(
        zero_cut,
        IdentityEdgeTransport(num_edges=2, fiber_dim=2),
        edge_weight_key="weight",
    )
    with pytest.raises(ValueError, match="disconnected"):
        sheaf_harmonic_extension(
            op_cut,
            jnp.asarray([True, False, False], dtype=jnp.bool_),
            jnp.ones((3, 2), dtype=jnp.float64),
        )

    # 5. fiber_mask cleanliness: inactive fiber slots stay identically 0.0 even with NaN boundary junk.
    fiber_mask = jnp.asarray([[True, False], [True, True], [True, True]], dtype=jnp.bool_)
    op_fmask = SheafLaplacianOperator(
        path,
        FixedMatrixEdgeTransport(jnp.asarray([p01, p12]), is_unitary=True),
        edge_weight_key="weight",
        fiber_mask=fiber_mask,
    )
    bvals_clean = jnp.asarray([[1.0, 0.0], [0.0, 0.0], [-0.3, 1.4]], dtype=jnp.float64)
    bvals_dirty = bvals_clean.at[0, 1].set(jnp.nan)
    sol_clean = jnp.asarray(
        sheaf_harmonic_extension(
            op_fmask, jnp.asarray([True, False, True], dtype=jnp.bool_), bvals_clean
        ).value
    )
    sol_dirty = jnp.asarray(
        sheaf_harmonic_extension(
            op_fmask, jnp.asarray([True, False, True], dtype=jnp.bool_), bvals_dirty
        ).value
    )
    assert bool(jnp.all(jnp.isfinite(sol_dirty)))
    np.testing.assert_allclose(np.asarray(sol_dirty), np.asarray(sol_clean), atol=1e-13)
    np.testing.assert_array_equal(np.asarray(sol_dirty[0, 1]), 0.0)


@pytest.mark.strict_jax
def test_evidence_active_degree_bounds_consistent_across_unitary_and_non_unitary() -> (
    None
):
    # 4-node graph where node 3 is masked out via node_mask=False,
    # node 2 has an all-False fiber_mask row, and node 0 has a partial fiber_mask row.
    base = _reciprocal_graph(3, ((0, 1), (1, 2), (0, 2)), weights=[1.5, 2.5, 1.0])
    padded = pad_with_graphs(base, n_node=4, n_edge=8)
    fiber_mask = jnp.asarray(
        [
            [True, False],  # active degree = 1.5 + 1.0 = 2.5
            [True, True],  # active degree = 1.5 + 2.5 = 4.0
            [False, False],  # all-False fiber row: must be excluded!
            [True, True],  # node_mask=False: must be excluded!
        ],
        dtype=jnp.bool_,
    )
    blocks = _random_orthogonal(jr.key(999), 4, 2)
    eye_batch = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (4, 2, 2))

    op_unitary = SheafLaplacianOperator(
        padded,
        FixedMatrixEdgeTransport(blocks, is_unitary=True),
        edge_weight_key="weight",
        fiber_mask=fiber_mask,
    )
    op_nonunitary = SheafLaplacianOperator(
        padded,
        FixedMatrixEdgeTransport(blocks, is_unitary=False),
        edge_weight_key="weight",
        fiber_mask=fiber_mask,
    )
    op_general = SheafLaplacianOperator(
        padded,
        GeneralRestrictionTransport(eye_batch, blocks),
        edge_weight_key="weight",
        fiber_mask=fiber_mask,
    )

    ev_u = op_unitary.evidence()
    ev_n = op_nonunitary.evidence()
    ev_g = op_general.evidence()

    for ev in (ev_u, ev_n, ev_g):
        np.testing.assert_allclose(float(ev.min_degree), 2.5, atol=1e-12)
        np.testing.assert_allclose(float(ev.max_degree), 4.0, atol=1e-12)

    # Genuine active isolated node still reports min_degree == 0.0 while padded node is ignored.
    iso_base = _reciprocal_graph(3, ((0, 1),), weights=[3.0])
    iso_pad = pad_with_graphs(iso_base, n_node=4, n_edge=4)
    ev_iso = SheafLaplacianOperator(
        iso_pad,
        FixedMatrixEdgeTransport(blocks[:2], is_unitary=False),
        edge_weight_key="weight",
    ).evidence()
    np.testing.assert_allclose(float(ev_iso.min_degree), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(ev_iso.max_degree), 3.0, atol=1e-12)
