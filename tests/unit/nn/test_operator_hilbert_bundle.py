#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for Hilbert bundle spectral convolutions, fiber codecs, operators, and losses."""

from __future__ import annotations

from pathlib import Path
from typing import Any, final, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax._strict import StrictModule
from phydrax._trainable import (
    ArrayRole,
    parameter_field,
    ParameterOwner,
    require_parameter_roles,
)
from phydrax.discretization import BasisTransformPlan
from phydrax.graph import (
    CirculantOrthogonalTransport,
    ContinuousConnectionTransport,
    DelayEdgeTransport,
    DenseOrthogonalTransport,
    DiagonalEdgeTransport,
    EdgeTransportContext,
    FixedMatrixEdgeTransport,
    GraphIR,
    IdentityEdgeTransport,
    LowRankCayleyTransport,
    project_to_circulant_orthogonal,
    SheafLaplacianOperator,
)
from phydrax.kernels import SquaredExponentialKernel
from phydrax.metrix import BuresWassersteinSPDManifold
from phydrax.nn.operator.architectures import (
    BasisTransformFiberCodec,
    BundleFilterKind,
    BundleFilterSpec,
    FourierFiberCodec,
    FunctionFrameFiberCodec,
    FunctionFrameReconstructor,
    FunctionFrameSource,
    FunctionProjectionPolicy,
    HilbertBundleConvLayer,
    HilbertBundleOperator,
    IdentityFiberCodec,
    LearnedFunctionFrame,
)
from phydrax.nn.operator.architectures.geometric._hilbert_bundle import BundleInitKind
from phydrax.nn.operator.training import (
    fit_operator,
    load_trained_operator,
    OperatorDataset,
    OperatorLossContext,
    save_operator_artifact,
    SheafAlignmentLoss,
    SheafAlignmentMode,
    SupervisedOperatorLoss,
    TrainedOperator,
)
from phydrax.nn.operator.training._losses import (
    _kernel_alignment_single_case,
    SheafAlignmentSpace,
)


def _cycle_graph(num_nodes: int) -> tuple[GraphIR, jax.Array]:
    """Build a reciprocal cycle graph with 2D circle coordinates and unit weights."""
    angles = jnp.linspace(0.0, 2.0 * jnp.pi, num_nodes, endpoint=False, dtype=jnp.float64)
    coords = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)
    u = jnp.arange(num_nodes, dtype=jnp.int32)
    v = (u + 1) % num_nodes
    senders = jnp.concatenate((u, v), axis=0)
    receivers = jnp.concatenate((v, u), axis=0)
    weights = jnp.ones((2 * num_nodes,), dtype=jnp.float64)
    graph = GraphIR(
        nodes={"coordinates": coords},
        edges={"weight": weights},
        senders=senders,
        receivers=receivers,
        n_node=jnp.asarray([num_nodes], dtype=jnp.int32),
        n_edge=jnp.asarray([2 * num_nodes], dtype=jnp.int32),
    )
    return graph, coords


def _graph_batch(
    graph: GraphIR,
    coords: jax.Array,
    values: jax.Array,
    *,
    case_axes: tuple[str, ...] = (),
    mask: jax.Array | None = None,
) -> phx.nn.operator.OperatorBatch:
    topology = phx.nn.operator.OperatorTopology.from_graph(graph)
    source = phx.nn.operator.FunctionSamples(
        values=values,
        coordinates=coords,
        mask=mask,
        topology=topology,
    )
    query = phx.nn.operator.FunctionSamples(
        values=None,
        coordinates=coords,
        mask=mask,
        topology=topology,
    )
    return phx.nn.operator.OperatorBatch(
        inputs={"u": source},
        queries={"query": query},
        case_axes=case_axes,
    )


def _point_cloud_batch(
    coords: jax.Array,
    values: jax.Array,
    *,
    case_axes: tuple[str, ...] = (),
) -> phx.nn.operator.OperatorBatch:
    source = phx.nn.operator.FunctionSamples(values=values, coordinates=coords)
    query = phx.nn.operator.FunctionSamples(values=None, coordinates=coords)
    return phx.nn.operator.OperatorBatch(
        inputs={"u": source},
        queries={"query": query},
        case_axes=case_axes,
    )


def _edge_context(graph: GraphIR, coords: jax.Array) -> EdgeTransportContext:
    assert graph.senders is not None and graph.receivers is not None
    mask = graph.senders < graph.receivers
    u = graph.senders[mask]
    v = graph.receivers[mask]
    order = jnp.lexsort((v, u))
    return EdgeTransportContext(
        source_coordinates=coords[u[order]],
        target_coordinates=coords[v[order]],
    )


def _learned_frame(rank: int, *, seed: int = 0) -> LearnedFunctionFrame:
    mlp = phx.nn.models.MLP(
        in_size=1,
        out_size=rank,
        width_size=12,
        depth=2,
        key=jr.key(seed),
    )
    return LearnedFunctionFrame(
        basis_model=mlp,
        rank=rank,
        coord_dim=1,
        out_size="scalar",
        frame_id=f"frame-{seed}",
    )


def test_bundle_filter_spec_validation() -> None:
    default_spec = BundleFilterSpec()
    assert default_spec.kind == "chebyshev"
    assert default_spec.order == 3
    assert BundleFilterSpec(kind="heat", heat_scales=(0.2, 1.0)).order == 2
    assert (
        BundleFilterSpec(
            kind="rational",
            rational_poles=(-1.0 + 0.0j, -1.5 + 0.5j, -1.5 - 0.5j),
        ).order
        == 4
    )

    with pytest.raises(ValueError, match="kind"):
        # ty: ignore[invalid-argument-type]
        BundleFilterSpec(kind="unknown")
    with pytest.raises(ValueError, match="strictly positive"):
        BundleFilterSpec(spectral_bound=0.0)
    with pytest.raises(ValueError, match="len\\(heat_scales\\)"):
        BundleFilterSpec(kind="heat", order=4, heat_scales=(0.5, 1.0))
    with pytest.raises(ValueError, match="1 \\+ len\\(rational_poles\\)"):
        BundleFilterSpec(kind="rational", order=2, rational_poles=(-1.0, -2.0))
    with pytest.raises(ValueError, match="off \\[0, \\+inf\\)"):
        BundleFilterSpec(kind="rational", rational_poles=(0.0 + 0.0j,))
    with pytest.raises(ValueError, match="off \\[0, \\+inf\\)"):
        BundleFilterSpec(kind="rational", rational_poles=(1.5 + 0.0j,))


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(BundleFilterSpec(kind="chebyshev", order=4), id="chebyshev"),
        pytest.param(BundleFilterSpec(kind="monomial", order=3), id="monomial"),
        pytest.param(
            BundleFilterSpec(kind="heat", heat_scales=(0.25, 1.0)),
            id="heat",
        ),
        pytest.param(
            BundleFilterSpec(
                kind="rational",
                rational_poles=(-1.0 + 0.0j, -1.5 + 0.5j, -1.5 - 0.5j),
            ),
            id="rational",
        ),
    ],
)
def test_conv_layer_all_filter_kinds_and_skip_shapes(spec: BundleFilterSpec) -> None:
    graph, _ = _cycle_graph(6)
    transport = CirculantOrthogonalTransport(
        jr.uniform(jr.key(1), (6, 2), minval=-0.5, maxval=0.5, dtype=jnp.float64),
        fiber_dim=6,
    )
    sheaf_op = SheafLaplacianOperator(
        graph,
        transport,
        edge_weight_key="weight",
        normalization="symmetric",
    )
    layer = HilbertBundleConvLayer(
        3,
        5,
        filter_spec=spec,
        residual=True,
        init_mode="near_identity",
        key=jr.key(2),
    )
    unbatched = jr.normal(jr.key(3), (6, 6, 3), dtype=jnp.float64)
    batched = jr.normal(jr.key(4), (2, 6, 6, 3), dtype=jnp.float64)

    out_single = layer(unbatched, sheaf_op)
    out_batch = layer(batched, sheaf_op)

    assert out_single.shape == (6, 6, 5)
    assert out_batch.shape == (2, 6, 6, 5)
    assert jnp.all(jnp.isfinite(out_single))
    assert jnp.all(jnp.isfinite(out_batch))
    assert jnp.allclose(
        out_batch,
        jax.vmap(lambda x: layer(x, sheaf_op))(batched),
        atol=1e-12,
        rtol=1e-12,
    )
    if spec.kind == "heat":
        assert layer.heat_log_scales is not None
        assert jnp.allclose(
            jax.nn.softplus(layer.heat_log_scales),
            jnp.asarray(spec.heat_scales, dtype=jnp.float64),
            atol=1e-12,
        )
    else:
        assert layer.heat_log_scales is None


@pytest.mark.parametrize("kind", ["chebyshev", "monomial"])
def test_conv_layer_modal_fast_path_matches_general_path(kind: Any) -> None:
    graph, coords = _cycle_graph(7)
    fiber_dim = 8
    spec = BundleFilterSpec(kind=kind, order=4, spectral_bound=2.0)
    layer = HilbertBundleConvLayer(
        3,
        4,
        filter_spec=spec,
        activation=jax.nn.tanh,
        residual=True,
        init_mode="glorot",
        key=jr.key(10),
    )
    values = jr.normal(jr.key(11), (2, 7, fiber_dim, 3), dtype=jnp.float64)

    transports_and_contexts: tuple[
        tuple[Any, EdgeTransportContext | None],
        ...,
    ] = (
        (
            CirculantOrthogonalTransport(
                jr.uniform(
                    jr.key(12), (7, 3), minval=-1.0, maxval=1.0, dtype=jnp.float64
                ),
                fiber_dim=fiber_dim,
            ),
            None,
        ),
        (
            DelayEdgeTransport(
                jr.uniform(jr.key(13), (7,), minval=-0.4, maxval=0.4, dtype=jnp.float64),
                fiber_dim=fiber_dim,
            ),
            None,
        ),
        (
            ContinuousConnectionTransport(
                coord_dim=2,
                head="circulant",
                fiber_dim=fiber_dim,
                hidden_width=8,
                depth=1,
                key=jr.key(14),
            ),
            _edge_context(graph, coords),
        ),
    )

    for transport, context in transports_and_contexts:
        assert transport.supports_modal_fast_path
        modal_op = SheafLaplacianOperator(
            graph,
            transport,
            edge_weight_key="weight",
            normalization="symmetric",
            transport_context=context,
        )
        dense_blocks = transport.as_dense_blocks(
            num_edges=7,
            fiber_dim=fiber_dim,
            context=context,
        )
        general_transport = FixedMatrixEdgeTransport(dense_blocks, is_unitary=True)
        assert not general_transport.supports_modal_fast_path
        general_op = SheafLaplacianOperator(
            graph,
            general_transport,
            edge_weight_key="weight",
            normalization="symmetric",
        )
        out_modal = layer(values, modal_op)
        out_general = layer(values, general_op)
        assert jnp.max(jnp.abs(out_modal - out_general)) < 1e-12


@pytest.mark.parametrize(
    "transport_name",
    [
        "circulant",
        "low_rank_cayley",
        "delay",
        "continuous_connection",
        "dense_orthogonal",
    ],
)
def test_conv_layer_jit_and_grad_through_weights_and_transports(
    transport_name: str,
) -> None:
    graph, coords = _cycle_graph(5)
    fiber_dim = 6
    context: EdgeTransportContext | None = None
    if transport_name == "circulant":
        transport: Any = CirculantOrthogonalTransport(
            jr.normal(jr.key(20), (5, 2), dtype=jnp.float64) * 0.2,
            fiber_dim=fiber_dim,
        )
    elif transport_name == "low_rank_cayley":
        transport = LowRankCayleyTransport(
            jr.normal(jr.key(21), (5, fiber_dim, 2), dtype=jnp.float64) * 0.1,
            jr.normal(jr.key(22), (5, fiber_dim, 2), dtype=jnp.float64) * 0.1,
        )
    elif transport_name == "delay":
        transport = DelayEdgeTransport(
            jr.normal(jr.key(23), (5,), dtype=jnp.float64) * 0.1,
            fiber_dim=fiber_dim,
        )
    elif transport_name == "continuous_connection":
        transport = ContinuousConnectionTransport(
            coord_dim=2,
            head="circulant",
            fiber_dim=fiber_dim,
            hidden_width=8,
            depth=1,
            key=jr.key(24),
        )
        context = _edge_context(graph, coords)
    else:
        packed_dim = fiber_dim * (fiber_dim - 1) // 2
        transport = DenseOrthogonalTransport(
            jr.normal(jr.key(25), (5, packed_dim), dtype=jnp.float64) * 0.1,
            fiber_dim=fiber_dim,
        )

    layer = HilbertBundleConvLayer(
        2,
        2,
        filter_spec=BundleFilterSpec(kind="chebyshev", order=3),
        key=jr.key(26),
    )
    section = jr.normal(jr.key(27), (5, fiber_dim, 2), dtype=jnp.float64)

    def objective(pair: tuple[HilbertBundleConvLayer, Any]) -> jax.Array:
        conv_layer, tr = pair
        op = SheafLaplacianOperator(
            graph,
            tr,
            edge_weight_key="weight",
            normalization="symmetric",
            transport_context=context,
        )
        return jnp.sum(conv_layer(section, op) ** 2)

    val, (g_layer, g_transport) = eqx.filter_jit(eqx.filter_value_and_grad(objective))(
        (layer, transport)
    )
    assert jnp.isfinite(val)
    layer_grads = jax.tree_util.tree_leaves(eqx.filter(g_layer, eqx.is_inexact_array))
    transport_grads = jax.tree_util.tree_leaves(
        eqx.filter(g_transport, eqx.is_inexact_array)
    )
    assert layer_grads and all(bool(jnp.all(jnp.isfinite(g))) for g in layer_grads)
    assert transport_grads and all(
        bool(jnp.all(jnp.isfinite(g))) for g in transport_grads
    )
    assert any(float(jnp.linalg.norm(g)) > 0.0 for g in transport_grads)


def test_all_four_fiber_codecs_and_roles() -> None:
    values = jr.normal(jr.key(30), (2, 5, 16, 2), dtype=jnp.float64)

    identity = IdentityFiberCodec()
    enc_id, res_id = identity.encode(values)
    assert jnp.array_equal(enc_id, values)
    assert float(res_id) == 0.0
    assert jnp.array_equal(identity.decode(enc_id), values)

    fourier = FourierFiberCodec(4, 16)
    enc_f, res_f = fourier.encode(values)
    dec_f = fourier.decode(enc_f)
    assert enc_f.shape == (2, 5, 9, 2)
    assert dec_f.shape == values.shape
    assert jnp.isfinite(res_f) and float(res_f) > 0.0
    # Bandlimited signal should reconstruct with zero tail energy.
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False, dtype=jnp.float64)
    bandlimited = jnp.broadcast_to(
        (jnp.cos(theta) + 0.5 * jnp.sin(3.0 * theta))[None, None, :, None],
        (2, 5, 16, 2),
    )
    enc_bl, res_bl = fourier.encode(bandlimited)
    assert float(res_bl) < 1e-13
    assert jnp.allclose(fourier.decode(enc_bl), bandlimited, atol=1e-13)
    # Nyquist boundary signal_length == 2 * num_modes.
    fourier_nyquist = FourierFiberCodec(8, 16)
    enc_nyq, res_nyq = fourier_nyquist.encode(values)
    assert float(res_nyq) < 1e-12
    assert jnp.allclose(fourier_nyquist.decode(enc_nyq), values, atol=1e-12)

    nodes = jnp.linspace(0.0, 1.0, 16, dtype=jnp.float64)
    for basis in ("fourier", "sine", "cosine", "legendre"):
        plan = BasisTransformPlan(
            (nodes,), (None,), (basis == "fourier",), (basis,), (6,)
        )
        codec = BasisTransformFiberCodec(plan, num_modes=5)
        enc_b, res_b = codec.encode(values)
        dec_b = codec.decode(enc_b)
        assert enc_b.shape == (2, 5, 5, 2)
        assert dec_b.shape == values.shape
        assert jnp.isfinite(res_b) and float(res_b) >= 0.0

    # LearnedFunctionFrame codec (trainable and frozen).
    frame = _learned_frame(rank=4, seed=31)
    ff_codec = FunctionFrameFiberCodec(frame, fiber_coordinates=nodes[:, None])
    enc_ff, res_ff = ff_codec.encode(values)
    dec_ff = ff_codec.decode(enc_ff)
    assert enc_ff.shape == (2, 5, 4, 2)
    assert dec_ff.shape == values.shape
    assert jnp.isfinite(res_ff)
    trainable_roles = require_parameter_roles(ff_codec, context="trainable-ff-codec")
    assert any(role is ArrayRole.PARAMETER for role in trainable_roles.roles)

    frozen_codec = FunctionFrameFiberCodec(
        frame.frozen(), fiber_coordinates=nodes[:, None]
    )
    frozen_roles = require_parameter_roles(frozen_codec, context="frozen-ff-codec")
    assert all(role is ArrayRole.FIXED for role in frozen_roles.roles)

    # FunctionFrameReconstructor codec.
    reconstructor = FunctionFrameReconstructor(
        sources=(
            FunctionFrameSource(
                "fiber",
                _learned_frame(rank=4, seed=32),
                projection_policy=FunctionProjectionPolicy(
                    ridge=1e-5, rank_policy="regularized"
                ),
            ),
        ),
        target_frame=_learned_frame(rank=4, seed=33),
    )
    rec_codec = FunctionFrameFiberCodec(reconstructor, fiber_coordinates=nodes[:, None])
    enc_rec, res_rec = rec_codec.encode(values)
    dec_rec = rec_codec.decode(enc_rec)
    assert enc_rec.shape == (2, 5, 4, 2)
    assert dec_rec.shape == values.shape
    assert jnp.isfinite(res_rec)


def test_operator_graph_and_point_cloud_modes_and_codecs() -> None:
    graph, coords = _cycle_graph(8)
    values = jr.normal(jr.key(40), (2, 8, 12), dtype=jnp.float64)
    batch = _graph_batch(graph, coords, values, case_axes=("case",))

    # Per-layer transports with FourierFiberCodec (12 -> 7 -> 12).
    t0 = CirculantOrthogonalTransport(
        jr.normal(jr.key(41), (8, 3), dtype=jnp.float64) * 0.1,
        fiber_dim=7,
    )
    t1 = CirculantOrthogonalTransport(
        jr.normal(jr.key(42), (8, 3), dtype=jnp.float64) * 0.1,
        fiber_dim=7,
    )
    model = HilbertBundleOperator(
        (t0, t1),
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        fiber_codec=FourierFiberCodec(3, 12),
        key=jr.key(43),
    )
    out = model(batch)
    assert out.shape == (2, 8, 12)
    assert jnp.all(jnp.isfinite(out))
    assert model.model_execution_contract().regularity is not None

    # Point-cloud mode (coordinates only -> automatic heat-kernel graph).
    pc_batch = _point_cloud_batch(coords, values, case_axes=("case",))
    pc_transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        hidden_width=8,
        depth=1,
        key=jr.key(44),
    )
    pc_model = HilbertBundleOperator(
        pc_transport,
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        fiber_codec=FourierFiberCodec(3, 12),
        point_cloud_bandwidth=0.5,
        point_cloud_k=4,
        point_cloud_alpha=0.5,
        key=jr.key(45),
    )
    pc_out = pc_model(pc_batch)
    assert pc_out.shape == (2, 8, 12)
    assert jnp.all(jnp.isfinite(pc_out))

    # Refusal when neither topology nor point_cloud_bandwidth is provided.
    no_pc_model = HilbertBundleOperator(
        pc_transport,
        fiber_dim=12,
        width=4,
        depth=1,
        key=jr.key(46),
    )
    with pytest.raises(ValueError, match="point_cloud_bandwidth"):
        no_pc_model(pc_batch)

    # Flattened fiber readout collapses fiber axis to out_channels per node.
    flat_model = HilbertBundleOperator(
        IdentityEdgeTransport(fiber_dim=12),
        fiber_dim=12,
        in_channels=1,
        out_channels=3,
        width=4,
        depth=1,
        flatten_fiber_readout=True,
        key=jr.key(47),
    )
    flat_out = flat_model(batch)
    assert flat_out.shape == (2, 8, 3)
    assert jnp.all(jnp.isfinite(flat_out))


def test_inductive_n_d_zero_shot_transfer_and_transductive_refusal() -> None:
    inductive_transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        hidden_width=12,
        depth=2,
        key=jr.key(50),
    )
    inductive_model = HilbertBundleOperator(
        inductive_transport,
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        key=jr.key(51),
    )
    assert inductive_model.operator_contract.capabilities.resolution_transfer is True
    assert (
        dict(inductive_model.operator_contract.configuration)["inductive_transport"]
        is True
    )

    g_small, c_small = _cycle_graph(12)
    v_small = jr.normal(jr.key(52), (2, 12, 8), dtype=jnp.float64)
    batch_small = _graph_batch(g_small, c_small, v_small, case_axes=("case",))
    pred_small = inductive_model.evaluate(batch_small)
    assert pred_small.field("output").values.shape == (2, 12, 8)
    assert jnp.all(jnp.isfinite(pred_small.field("output").values))

    # Zero-shot transfer from (n=12, d=8) to (n'=20, d'=16) with identical parameters.
    g_large, c_large = _cycle_graph(20)
    v_large = jr.normal(jr.key(53), (2, 20, 16), dtype=jnp.float64)
    batch_large = _graph_batch(g_large, c_large, v_large, case_axes=("case",))
    pred_large = inductive_model.evaluate(batch_large)
    assert pred_large.field("output").values.shape == (2, 20, 16)
    assert jnp.all(jnp.isfinite(pred_large.field("output").values))

    # IdentityEdgeTransport also reports resolution_transfer=True.
    id_model = HilbertBundleOperator(
        IdentityEdgeTransport(),
        width=4,
        depth=1,
        key=jr.key(54),
    )
    assert id_model.operator_contract.capabilities.resolution_transfer is True

    # Transductive CirculantOrthogonalTransport reports resolution_transfer=False
    # and refuses mismatched edge counts.
    transductive_transport = CirculantOrthogonalTransport(
        jr.normal(jr.key(55), (12, 3), dtype=jnp.float64) * 0.1,
        fiber_dim=8,
    )
    transductive_model = HilbertBundleOperator(
        transductive_transport,
        width=4,
        depth=1,
        key=jr.key(56),
    )
    assert transductive_model.operator_contract.capabilities.resolution_transfer is False
    assert (
        dict(transductive_model.operator_contract.configuration)["inductive_transport"]
        is False
    )
    report = transductive_model.operator_contract.validate(
        batch_small,
        problem=phx.nn.operator.OperatorProblemSpec(requires_resolution_transfer=True),
    )
    assert "RESOLUTION_TRANSFER_UNSUPPORTED" in report.codes
    assert transductive_model(batch_small).shape == (2, 12, 8)

    # Mismatched graph edge count E'=20 != E=12 must raise fail-closed.
    v_mismatch_n = jr.normal(jr.key(57), (2, 20, 8), dtype=jnp.float64)
    batch_mismatch_n = _graph_batch(g_large, c_large, v_mismatch_n, case_axes=("case",))
    with pytest.raises(
        ValueError,
        match=r"transport\.num_edges \(12\) does not match canonical undirected edge count \(20\)",
    ):
        transductive_model(batch_mismatch_n)


def test_fit_operator_with_sheaf_alignment_losses_and_checkpoint_resume(
    tmp_path: Path,
) -> None:
    graph, coords = _cycle_graph(6)
    fiber_dim = 6
    in_channels = 2
    num_cases = 6
    raw_inputs = jr.normal(
        jr.key(60), (num_cases, 6, fiber_dim * in_channels), dtype=jnp.float64
    )
    # Smooth target on the graph for supervised + alignment training.
    targets_arr = 0.5 * raw_inputs
    batch = _graph_batch(graph, coords, raw_inputs, case_axes=("case",))
    targets = phx.nn.operator.OperatorTargetBatch.from_arrays({"y": targets_arr}, batch)
    dataset = OperatorDataset(batch, targets)

    transport = CirculantOrthogonalTransport(
        jr.normal(jr.key(61), (6, 2), dtype=jnp.float64) * 0.25,
        fiber_dim=fiber_dim,
    )
    model = HilbertBundleOperator(
        transport,
        in_channels=in_channels,
        out_channels=in_channels,
        width=6,
        depth=2,
        key=jr.key(62),
    )
    require_parameter_roles(model, context="hilbert-bundle-training")

    dirichlet_loss = SheafAlignmentLoss(
        name="dirichlet_align",
        weight=0.1,
        mode="dirichlet",
        on_prediction=True,
    )
    kernel_loss = SheafAlignmentLoss(
        name="kernel_align",
        weight=0.1,
        mode="kernel",
        kernel=SquaredExponentialKernel(length_scale=1.0),
        channel_index=0,
        on_prediction=False,
    )
    assert dirichlet_loss.fingerprint != kernel_loss.fingerprint

    # Train with both Dirichlet and kernel alignment losses and verify loss decreases.
    result = fit_operator(
        model,
        dataset,
        epochs=6,
        batch_size=3,
        learning_rate=2e-2,
        shuffle=False,
        loss_terms=(
            SupervisedOperatorLoss(prediction_field="output", target_field="y"),
            dirichlet_loss,
            kernel_loss,
        ),
    )
    losses = [entry["loss"] for entry in result.history.train_metrics]
    assert all(jnp.isfinite(val) for val in losses)
    assert losses[-1] < losses[0]
    assert "dirichlet_align" in result.history.train_metrics[0]
    assert "kernel_align" in result.history.train_metrics[0]

    # Exact bitwise checkpoint resume test.
    common: dict[str, Any] = {
        "batch_size": 3,
        "learning_rate": 1e-2,
        "seed": 7,
        "checkpoint_every": 1,
        "loss_terms": (
            SupervisedOperatorLoss(prediction_field="output", target_field="y"),
            dirichlet_loss,
            kernel_loss,
        ),
    }
    uninterrupted = fit_operator(model, dataset, epochs=2, steps=4, **common)
    ckpt_dir = tmp_path / "hilbert-bundle-ckpt"
    fit_operator(
        model,
        dataset,
        epochs=1,
        steps=2,
        checkpoint_path=ckpt_dir,
        **common,
    )
    resumed = fit_operator(
        model,
        dataset,
        epochs=2,
        steps=4,
        checkpoint_path=ckpt_dir,
        resume=True,
        **common,
    )
    assert resumed.resumed_from_step == 2
    assert resumed.history == uninterrupted.history
    for full_leaf, res_leaf in zip(
        jax.tree_util.tree_leaves(uninterrupted.last_execution_model),
        jax.tree_util.tree_leaves(resumed.last_execution_model),
        strict=True,
    ):
        if isinstance(full_leaf, jax.Array):
            assert jnp.array_equal(full_leaf, res_leaf)


def test_portable_artifact_roundtrip_parity(tmp_path: Path) -> None:
    graph, coords = _cycle_graph(6)
    values = jr.normal(jr.key(70), (2, 6, 12), dtype=jnp.float64)
    batch = _graph_batch(graph, coords, values, case_axes=("case",))

    transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        hidden_width=8,
        depth=1,
        key=jr.key(71),
    )
    model = HilbertBundleOperator(
        transport,
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        filter_spec=BundleFilterSpec(kind="chebyshev", order=3),
        fiber_codec=FourierFiberCodec(3, 12),
        key=jr.key(72),
    )
    task = phx.nn.operator.OperatorTask(
        "hilbert-bundle-roundtrip",
        dimension_basis=("length",),
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "u",
                channels=12,
                role="source",
                source_name="u",
            ),
            phx.nn.operator.OperatorFieldSpec(
                "y",
                channels=12,
                role="target",
                query_name="query",
            ),
        ),
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "query",
                geometry_kind="graph",
                coordinate_components=("x", "y"),
                coordinate_dimensions=(phx.units.LENGTH, phx.units.LENGTH),
                topology_site="node",
            ),
        ),
        problem=phx.nn.operator.OperatorProblemSpec(
            source_query_relation="coincident",
            query_is_fixed=False,
        ),
    )
    y_port = task.field_by_name["y"].value_port()
    trained = TrainedOperator(
        model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence("task_specific"),
        output_ports={"output": y_port},
        port_mapping=phx.PortMapping(outputs=((y_port.port_id, y_port.port_id),)),
    )
    artifact_path = save_operator_artifact(
        tmp_path / "hilbert-bundle-artifact",
        trained,
        portable=True,
    )
    restored = load_trained_operator(artifact_path)

    expected = trained.predict(batch).field("y").values
    actual = restored.predict(batch).field("y").values
    assert jnp.max(jnp.abs(expected - actual)) < 1e-12

    # Also verify portable round-trip for heat filter + BasisTransformFiberCodec.
    nodes = jnp.linspace(0.0, 1.0, 12, dtype=jnp.float64)
    plan = BasisTransformPlan((nodes,), (None,), (False,), ("cosine",), (6,))
    heat_model = HilbertBundleOperator(
        CirculantOrthogonalTransport(
            jr.normal(jr.key(73), (6, 2), dtype=jnp.float64) * 0.1,
            fiber_dim=6,
        ),
        in_channels=1,
        out_channels=1,
        width=4,
        depth=1,
        filter_spec=BundleFilterSpec(kind="heat", heat_scales=(0.25, 1.0)),
        fiber_codec=BasisTransformFiberCodec(plan, num_modes=6),
        key=jr.key(74),
    )
    trained_heat = TrainedOperator(
        heat_model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence("task_specific"),
        output_ports={"output": y_port},
        port_mapping=phx.PortMapping(outputs=((y_port.port_id, y_port.port_id),)),
    )
    heat_path = save_operator_artifact(
        tmp_path / "hilbert-bundle-heat-artifact",
        trained_heat,
        portable=True,
    )
    restored_heat = load_trained_operator(heat_path)
    expected_heat = trained_heat.predict(batch).field("y").values
    actual_heat = restored_heat.predict(batch).field("y").values
    assert jnp.max(jnp.abs(expected_heat - actual_heat)) < 1e-12

    # Verify portable round-trip with activation=None (identity activation).
    linear_model = HilbertBundleOperator(
        transport,
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        activation=None,
        fiber_codec=FourierFiberCodec(3, 12),
        key=jr.key(75),
    )
    trained_linear = TrainedOperator(
        linear_model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence("task_specific"),
        output_ports={"output": y_port},
        port_mapping=phx.PortMapping(outputs=((y_port.port_id, y_port.port_id),)),
    )
    linear_path = save_operator_artifact(
        tmp_path / "hilbert-bundle-no-act-artifact",
        trained_linear,
        portable=True,
    )
    restored_linear = load_trained_operator(linear_path)
    assert (
        jnp.max(
            jnp.abs(
                trained_linear.predict(batch).field("y").values
                - restored_linear.predict(batch).field("y").values
            )
        )
        < 1e-12
    )


def test_sheaf_alignment_loss_validation() -> None:
    with pytest.raises(ValueError, match="mode"):
        # ty: ignore[invalid-argument-type]
        SheafAlignmentLoss(mode="invalid")
    with pytest.raises(TypeError, match="AbstractPositiveDefiniteKernel"):
        SheafAlignmentLoss(mode="kernel", kernel=None)
    with pytest.raises(ValueError, match="only be specified"):
        SheafAlignmentLoss(
            mode="dirichlet",
            kernel=SquaredExponentialKernel(length_scale=1.0),
        )
    with pytest.raises(ValueError, match="nonnegative"):
        SheafAlignmentLoss(weight=-1.0)
    with pytest.raises(TypeError, match="weight"):
        # ty: ignore[invalid-argument-type]
        SheafAlignmentLoss(weight="bad")
    with pytest.raises(TypeError, match="weight"):
        SheafAlignmentLoss(weight=True)
    with pytest.raises(TypeError, match="epsilon"):
        # ty: ignore[invalid-argument-type]
        SheafAlignmentLoss(epsilon="bad")
    with pytest.raises(TypeError, match="epsilon"):
        SheafAlignmentLoss(epsilon=True)
    with pytest.raises(ValueError, match="channel_index"):
        SheafAlignmentLoss(channel_index=-1)
    with pytest.raises(ValueError, match="space"):
        # ty: ignore[invalid-argument-type]
        SheafAlignmentLoss(space="invalid")

    k_small = SheafAlignmentLoss(
        mode="kernel",
        kernel=SquaredExponentialKernel(length_scale=0.1),
    )
    k_large = SheafAlignmentLoss(
        mode="kernel",
        kernel=SquaredExponentialKernel(length_scale=10.0),
    )
    k_small_dup = SheafAlignmentLoss(
        mode="kernel",
        kernel=SquaredExponentialKernel(length_scale=0.1),
    )
    assert k_small.fingerprint != k_large.fingerprint
    assert k_small.fingerprint == k_small_dup.fingerprint


def test_bures_wasserstein_transport_recovery_oracle() -> None:
    """HilbNets Table 1 oracle: recover whitened Levi-Civita transport on SPD(2)."""
    manifold = BuresWassersteinSPDManifold(2, transport_steps=32)
    # Construct 4 well-conditioned non-commuting SPD(2) matrices on a cycle.
    raw = jr.normal(jr.key(80), (4, 2, 2), dtype=jnp.float64) * 0.6
    spd_points = (
        phx.ein.contract("eij,ekj->eik", raw, raw)
        + 0.5 * jnp.eye(2, dtype=jnp.float64)[None, :, :]
    )
    src_idx = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)
    dst_idx = jnp.asarray([1, 2, 3, 0], dtype=jnp.int32)
    targets = manifold.transport_matrix(
        spd_points[src_idx], spd_points[dst_idx], whitened=True
    )
    assert targets.shape == (4, 3, 3)
    # Whitened Levi-Civita transports on connected SPD(2) lie in SO(3).
    gram = phx.ein.contract("eoi,eoj->eij", targets, targets)
    assert jnp.allclose(gram, jnp.eye(3, dtype=jnp.float64)[None, :, :], atol=1e-6)
    assert jnp.all(jnp.linalg.det(targets) > 0.999)

    # Analytical Frobenius projection floor for CirculantOrthogonalTransport.
    _, _, circ_floor = project_to_circulant_orthogonal(targets)
    expected_floor_rms = float(jnp.sqrt(jnp.mean(circ_floor**2)))

    def optimize_transport(transport: Any, steps: int = 350, lr: float = 5e-2) -> float:
        opt = phx.optim.adam(lr)
        params, static = eqx.partition(transport, eqx.is_inexact_array)
        opt_state = opt.init(params)

        def loss_fn(p: Any) -> jax.Array:
            tr = eqx.combine(p, static)
            blocks = tr.as_dense_blocks(num_edges=4, fiber_dim=3)
            return jnp.mean(jnp.sum((blocks - targets) ** 2, axis=(-2, -1)))

        @eqx.filter_jit
        def step_fn(p: Any, s: Any) -> tuple[Any, Any, jax.Array]:
            loss, grads = eqx.filter_value_and_grad(loss_fn)(p)
            updates, next_s = opt.update(grads, s, p)
            return eqx.apply_updates(p, updates), next_s, loss

        for _ in range(steps):
            params, opt_state, _ = step_fn(params, opt_state)
        final_blocks = eqx.combine(params, static).as_dense_blocks(
            num_edges=4, fiber_dim=3
        )
        per_edge_frob = jnp.sqrt(jnp.sum((final_blocks - targets) ** 2, axis=(-2, -1)))
        return float(jnp.sqrt(jnp.mean(per_edge_frob**2)))

    dense_tr = DenseOrthogonalTransport(jnp.zeros((4, 3), dtype=jnp.float64), fiber_dim=3)
    cayley_tr = LowRankCayleyTransport(
        jr.normal(jr.key(81), (4, 3, 2), dtype=jnp.float64) * 0.05,
        jr.normal(jr.key(82), (4, 3, 2), dtype=jnp.float64) * 0.05,
    )
    circ_tr = CirculantOrthogonalTransport(
        jnp.zeros((4, 1), dtype=jnp.float64), fiber_dim=3
    )

    dense_err = optimize_transport(dense_tr, steps=350, lr=5e-2)
    cayley_err = optimize_transport(cayley_tr, steps=450, lr=3e-2)
    circ_err = optimize_transport(circ_tr, steps=350, lr=5e-2)

    assert dense_err < 1e-4
    assert cayley_err < 1e-3
    assert circ_err >= expected_floor_rms - 1e-7
    assert abs(circ_err - expected_floor_rms) < 1e-4


def _loss_context(
    batch: phx.nn.operator.OperatorBatch,
    prediction: phx.nn.operator.OperatorPrediction,
) -> OperatorLossContext:
    targets = phx.nn.operator.OperatorTargetBatch(
        {},
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )
    return OperatorLossContext(
        execution_prediction=prediction,
        execution_batch=batch,
        execution_targets=targets,
        physical_prediction=prediction,
        physical_batch=batch,
        physical_targets=targets,
    )


def test_closed_selector_aliases_support_runtime_get_args() -> None:
    assert get_args(BundleFilterKind) == ("chebyshev", "rational", "heat", "monomial")
    assert get_args(BundleInitKind) == ("near_identity", "glorot")
    assert get_args(SheafAlignmentMode) == ("dirichlet", "kernel")
    assert get_args(SheafAlignmentSpace) == ("execution", "physical")


def test_per_case_geometry_batches_topology_and_point_cloud() -> None:
    g0, c0 = _cycle_graph(5)
    g1, c1 = _cycle_graph(7)
    v0 = jr.normal(jr.key(100), (5, 4), dtype=jnp.float64)
    v1 = jr.normal(jr.key(101), (7, 4), dtype=jnp.float64)
    b0 = _graph_batch(g0, c0, v0)
    b1 = _graph_batch(g1, c1, v1)
    stacked_topo = phx.nn.operator.stack_operator_batches((b0, b1), case_axis="case")
    assert stacked_topo.case_shape == (2,)
    stacked_topology = stacked_topo.function_input("u").topology
    assert stacked_topology is not None
    assert stacked_topology.case_shape == (2,)

    transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        fiber_dim=4,
        hidden_width=8,
        depth=1,
        key=jr.key(102),
    )
    topo_model = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        key=jr.key(103),
    )
    out_stacked = topo_model(stacked_topo)
    pred_stacked = topo_model.evaluate(stacked_topo)
    assert out_stacked.shape == (2, 7, 4)
    assert pred_stacked.field("output").values.shape == (2, 7, 4)
    assert jnp.allclose(out_stacked, pred_stacked.field("output").values, atol=1e-12)
    out0 = topo_model(b0)
    out1 = topo_model(b1)
    assert jnp.allclose(out_stacked[0, :5], out0, atol=1e-12)
    assert jnp.allclose(out_stacked[1, :7], out1, atol=1e-12)
    assert jnp.all(out_stacked[0, 5:] == 0.0)

    # Single-case per-case batch works with transport_operator.
    single_per_case = phx.nn.operator.stack_operator_batches((b0,), case_axis="case")
    single_op = topo_model.transport_operator(single_per_case)
    assert single_op.num_nodes == 5

    # Per-case point-cloud (B=2, N=6, D=2) batch.
    pc_c0 = jr.normal(jr.key(104), (6, 2), dtype=jnp.float64)
    pc_c1 = jr.normal(jr.key(105), (6, 2), dtype=jnp.float64) + 3.0
    pc_v0 = jr.normal(jr.key(106), (6, 4), dtype=jnp.float64)
    pc_v1 = jr.normal(jr.key(107), (6, 4), dtype=jnp.float64)
    pc_b0 = _point_cloud_batch(pc_c0, pc_v0)
    pc_b1 = _point_cloud_batch(pc_c1, pc_v1)
    pc_stacked = phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.stack((pc_v0, pc_v1), axis=0),
                coordinates=jnp.stack((pc_c0, pc_c1), axis=0),
            )
        },
        queries={
            "query": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=jnp.stack((pc_c0, pc_c1), axis=0),
            )
        },
        case_axes=("case",),
    )
    pc_model = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        in_channels=1,
        out_channels=1,
        width=6,
        depth=2,
        point_cloud_bandwidth=0.8,
        key=jr.key(108),
    )
    pc_out = pc_model(pc_stacked)
    pc_pred = pc_model.evaluate(pc_stacked)
    assert pc_out.shape == (2, 6, 4)
    assert pc_pred.field("output").values.shape == (2, 6, 4)
    assert jnp.allclose(pc_out[0], pc_model(pc_b0), atol=1e-12)
    assert jnp.allclose(pc_out[1], pc_model(pc_b1), atol=1e-12)
    assert jnp.allclose(pc_pred.field("output").values, pc_out, atol=1e-12)


def test_evaluate_explicit_fiber_axis_with_fixed_fiber_dim() -> None:
    graph, coords = _cycle_graph(5)
    model = HilbertBundleOperator(
        IdentityEdgeTransport(fiber_dim=4),
        fiber_dim=4,
        in_channels=2,
        out_channels=3,
        width=6,
        depth=2,
        key=jr.key(110),
    )
    unbatched_vals = jr.normal(jr.key(111), (5, 4, 2), dtype=jnp.float64)
    unbatched_batch = _graph_batch(graph, coords, unbatched_vals)
    raw_out = model(unbatched_batch)
    pred = model.evaluate(unbatched_batch)
    assert raw_out.shape == (5, 4, 3)
    assert pred.field("output").values.shape == (5, 12)
    assert jnp.allclose(pred.field("output").values, raw_out.reshape((5, 12)), atol=1e-12)

    batched_vals = jr.normal(jr.key(112), (2, 5, 4, 2), dtype=jnp.float64)
    batched_batch = _graph_batch(graph, coords, batched_vals, case_axes=("case",))
    raw_batch = model(batched_batch)
    pred_batch = model.evaluate(batched_batch)
    assert raw_batch.shape == (2, 5, 4, 3)
    assert pred_batch.field("output").values.shape == (2, 5, 12)
    assert jnp.allclose(
        pred_batch.field("output").values, raw_batch.reshape((2, 5, 12)), atol=1e-12
    )


def test_complex_unitary_transports_and_complex_sections_preserve_imaginary_part() -> (
    None
):
    graph, coords = _cycle_graph(5)
    real_vals = jr.normal(jr.key(120), (5, 3, 2), dtype=jnp.float64)
    real_batch = _graph_batch(graph, coords, real_vals)

    diag_tr = DiagonalEdgeTransport(
        jr.uniform(jr.key(121), (5, 3), minval=0.3, maxval=1.2, dtype=jnp.float64),
        unitary=True,
    )
    dense_u_tr = DenseOrthogonalTransport(
        jr.normal(jr.key(122), (5, 9), dtype=jnp.float64) * 0.4,
        fiber_dim=3,
        complex_unitary=True,
    )
    for idx, tr in enumerate((diag_tr, dense_u_tr)):
        model = HilbertBundleOperator(
            tr,
            fiber_dim=3,
            in_channels=2,
            out_channels=2,
            width=4,
            depth=2,
            activation=jax.nn.gelu,
            key=jr.key(123 + idx),
        )
        out = model(real_batch)
        assert out.shape == (5, 3, 2)
        assert jnp.iscomplexobj(out)
        assert jnp.all(jnp.isfinite(out))
        assert float(jnp.max(jnp.abs(out.imag))) > 1e-4

    # Complex input sections with a real operator preserve imaginary part across all 4 filter kinds.
    real_op = SheafLaplacianOperator(
        graph,
        IdentityEdgeTransport(fiber_dim=4),
        edge_weight_key="weight",
        normalization="symmetric",
    )
    sec_r = jr.normal(jr.key(126), (5, 4, 2), dtype=jnp.float64)
    sec_i = jr.normal(jr.key(127), (5, 4, 2), dtype=jnp.float64)
    complex_sec = jax.lax.complex(sec_r, sec_i)
    for spec in (
        BundleFilterSpec(kind="chebyshev", order=3),
        BundleFilterSpec(kind="monomial", order=3),
        BundleFilterSpec(kind="heat", heat_scales=(0.25, 0.8)),
        BundleFilterSpec(
            kind="rational",
            rational_poles=(-1.0 + 0.0j, -1.5 + 0.5j, -1.5 - 0.5j),
        ),
    ):
        layer = HilbertBundleConvLayer(
            2,
            3,
            filter_spec=spec,
            activation=None,
            residual=True,
            key=jr.key(128),
        )
        out_c = layer(complex_sec, real_op)
        assert out_c.shape == (5, 4, 3)
        assert jnp.iscomplexobj(out_c)
        assert jnp.all(jnp.isfinite(out_c))
        assert float(jnp.max(jnp.abs(out_c.imag))) > 1e-4
        # For linear (activation=None) real-parameter layer with real bias=0,
        # L(x_r + i x_i) == L(x_r) + i L(x_i) for real-pole/heat/polynomial filters.
        if spec.kind != "rational":
            out_r = layer(sec_r, real_op)
            out_i = layer(sec_i, real_op)
            assert jnp.allclose(out_c.real, out_r, atol=1e-9, rtol=1e-9)
            assert jnp.allclose(out_c.imag, out_i, atol=1e-9, rtol=1e-9)


def test_rational_conjugate_poles_distinct_gradients_and_failure_guards() -> None:
    with pytest.raises(ValueError, match="complex-conjugate pairs"):
        BundleFilterSpec(kind="rational", rational_poles=(-1.5 + 0.5j,))
    with pytest.raises(ValueError, match="complex-conjugate pairs"):
        BundleFilterSpec(kind="rational", rational_poles=(-1.5 + 0.5j, -2.0 - 0.5j))

    graph, _ = _cycle_graph(5)
    sheaf_op = SheafLaplacianOperator(
        graph,
        CirculantOrthogonalTransport(
            jr.uniform(jr.key(130), (5, 1), minval=-0.4, maxval=0.4, dtype=jnp.float64),
            fiber_dim=4,
        ),
        edge_weight_key="weight",
        normalization="symmetric",
    )
    pole = -1.5 + 0.5j
    spec = BundleFilterSpec(kind="rational", rational_poles=(pole, pole.conjugate()))
    layer = HilbertBundleConvLayer(
        2,
        2,
        filter_spec=spec,
        activation=None,
        residual=False,
        init_mode="glorot",
        key=jr.key(131),
    )
    section = jr.normal(jr.key(132), (5, 4, 2), dtype=jnp.float64)

    # Exact spectral check against dense (p I - L)^{-1} x for Re and Im basis responses.
    dense_l = phx.linalg.materialize(sheaf_op, phx.linalg.MaterializationPolicy())
    flat_x = section[:, :, 0].reshape((-1,))
    exact_res = jnp.linalg.solve(
        pole * jnp.eye(dense_l.shape[0], dtype=jnp.complex128)
        - dense_l.astype(jnp.complex128),
        flat_x.astype(jnp.complex128),
    ).reshape((5, 4))
    w_re = jnp.zeros((3, 2, 2), dtype=jnp.float64).at[1, 0, 0].set(1.0)
    w_im = jnp.zeros((3, 2, 2), dtype=jnp.float64).at[2, 0, 0].set(1.0)
    layer_re = eqx.tree_at(lambda item: item.weight, layer, w_re)
    layer_im = eqx.tree_at(lambda item: item.weight, layer, w_im)
    out_re = layer_re(section, sheaf_op)
    out_im = layer_im(section, sheaf_op)
    assert not jnp.iscomplexobj(out_re)
    assert not jnp.iscomplexobj(out_im)
    assert jnp.allclose(out_re[:, :, 0], exact_res.real, atol=1e-8, rtol=1e-8)
    assert jnp.allclose(out_im[:, :, 0], exact_res.imag, atol=1e-8, rtol=1e-8)

    # Conjugate pair weights must receive distinct non-zero gradients under JIT.
    def objective(conv: HilbertBundleConvLayer) -> jax.Array:
        return jnp.sum(conv(section, sheaf_op) ** 2)

    val, grads = eqx.filter_jit(eqx.filter_value_and_grad(objective))(layer)
    assert jnp.isfinite(val)
    assert float(jnp.max(jnp.abs(grads.weight[1] - grads.weight[2]))) > 1e-4

    # Non-finite sections must trigger failure guards on both heat and rational filters.
    nan_section = section.at[0, 0, 0].set(jnp.nan)
    heat_layer = HilbertBundleConvLayer(
        2,
        2,
        filter_spec=BundleFilterSpec(kind="heat", heat_scales=(0.25, 0.75)),
        key=jr.key(133),
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="heat filter action failed"):
        heat_layer(nan_section, sheaf_op)
    with pytest.raises(eqx.EquinoxRuntimeError, match="rational filter action failed"):
        layer(nan_section, sheaf_op)


def test_masked_node_zero_leakage_and_point_cloud_jit() -> None:
    # 1. Topology mode: masked node must produce exact 0.0 change on active nodes across 2 layers.
    graph, coords = _cycle_graph(6)
    mask = jnp.asarray([True, True, True, True, True, False], dtype=jnp.bool_)
    vals_a = jr.normal(jr.key(140), (6, 4), dtype=jnp.float64)
    vals_b = vals_a.at[5].set(vals_a[5] + 250.0)
    coords_b = coords.at[5].set(coords[5] + 100.0)
    transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        fiber_dim=4,
        hidden_width=8,
        depth=1,
        key=jr.key(141),
    )
    topo_model = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        width=6,
        depth=2,
        key=jr.key(142),
    )
    out_a = topo_model(_graph_batch(graph, coords, vals_a, mask=mask))
    out_b = topo_model(_graph_batch(graph, coords_b, vals_b, mask=mask))
    assert float(jnp.max(jnp.abs(out_a[:5] - out_b[:5]))) == 0.0
    assert float(jnp.max(jnp.abs(out_a[5]))) == 0.0

    # Per-case varying source.mask (B=2, N=6) in topology mode.
    mask_case0 = jnp.asarray([True, True, True, True, True, False], dtype=jnp.bool_)
    mask_case1 = jnp.asarray([True, True, True, True, False, True], dtype=jnp.bool_)
    vals_pair = jr.normal(jr.key(143), (2, 6, 4), dtype=jnp.float64)
    batch_per_case_mask = _graph_batch(
        graph,
        coords,
        vals_pair,
        case_axes=("case",),
        mask=jnp.stack((mask_case0, mask_case1), axis=0),
    )
    out_pair = topo_model(batch_per_case_mask)
    assert jnp.allclose(
        out_pair[0],
        topo_model(_graph_batch(graph, coords, vals_pair[0], mask=mask_case0)),
        atol=1e-12,
    )
    assert jnp.allclose(
        out_pair[1],
        topo_model(_graph_batch(graph, coords, vals_pair[1], mask=mask_case1)),
        atol=1e-12,
    )

    # 2. Point-cloud mode: complete (point_cloud_k=None) and kNN (point_cloud_k=3), alpha=0.5, depth=2.
    pc_coords_a = jr.normal(jr.key(144), (6, 2), dtype=jnp.float64)
    pc_coords_b = pc_coords_a.at[5].set(pc_coords_a[5] + 50.0)
    pc_vals_a = jr.normal(jr.key(145), (6, 4), dtype=jnp.float64)
    pc_vals_b = pc_vals_a.at[5].set(pc_vals_a[5] - 75.0)
    for pc_k in (None, 3):
        pc_model = HilbertBundleOperator(
            transport,
            fiber_dim=4,
            width=6,
            depth=2,
            point_cloud_bandwidth=0.7,
            point_cloud_k=pc_k,
            point_cloud_alpha=0.5,
            key=jr.key(146),
        )
        batch_pc_a = phx.nn.operator.OperatorBatch(
            inputs={
                "u": phx.nn.operator.FunctionSamples(
                    values=pc_vals_a, coordinates=pc_coords_a, mask=mask
                )
            },
            queries={
                "query": phx.nn.operator.FunctionSamples(
                    values=None, coordinates=pc_coords_a, mask=mask
                )
            },
        )
        batch_pc_b = phx.nn.operator.OperatorBatch(
            inputs={
                "u": phx.nn.operator.FunctionSamples(
                    values=pc_vals_b, coordinates=pc_coords_b, mask=mask
                )
            },
            queries={
                "query": phx.nn.operator.FunctionSamples(
                    values=None, coordinates=pc_coords_b, mask=mask
                )
            },
        )
        pc_out_a = pc_model(batch_pc_a)
        pc_out_b = pc_model(batch_pc_b)
        assert float(jnp.max(jnp.abs(pc_out_a[:5] - pc_out_b[:5]))) == 0.0
        assert float(jnp.max(jnp.abs(pc_out_a[5]))) == 0.0

        # Complete point-cloud mode works directly under jax.jit (masked and unmasked).
        if pc_k is None:
            jitted = eqx.filter_jit(pc_model)
            assert jnp.allclose(jitted(batch_pc_a), pc_out_a, atol=1e-12)
            unmasked_pc = _point_cloud_batch(pc_coords_a, pc_vals_a)
            assert jnp.allclose(jitted(unmasked_pc), pc_model(unmasked_pc), atol=1e-12)


def test_continuous_connection_edge_features_canonical_alignment() -> None:
    coords = jnp.asarray(
        [[0.0, 0.0], [1.0, 0.2], [0.4, 1.1], [1.3, 0.9]], dtype=jnp.float64
    )
    # Canonical sorted undirected edges: (0,1), (0,2), (1,2), (1,3), (2,3).
    canon_s = jnp.asarray([0, 0, 1, 1, 2], dtype=jnp.int32)
    canon_r = jnp.asarray([1, 2, 2, 3, 3], dtype=jnp.int32)
    canon_w = jnp.asarray([1.0, 1.2, 0.8, 1.5, 0.9], dtype=jnp.float64)
    canon_f = jnp.asarray(
        [[0.1, -0.2], [0.5, 0.3], [-0.4, 0.7], [0.9, -0.1], [-0.6, -0.5]],
        dtype=jnp.float64,
    )
    g_canon = GraphIR(
        nodes={"coordinates": coords},
        edges={"weight": canon_w, "features": canon_f},
        senders=canon_s,
        receivers=canon_r,
        n_node=jnp.asarray([4], dtype=jnp.int32),
        n_edge=jnp.asarray([5], dtype=jnp.int32),
    )

    # Permuted & reversed undirected_once graph representing the exact same undirected edges.
    perm = jnp.asarray([3, 0, 4, 2, 1], dtype=jnp.int32)
    unsorted_s = jnp.asarray([3, 0, 3, 2, 2], dtype=jnp.int32)
    unsorted_r = jnp.asarray([1, 1, 2, 1, 0], dtype=jnp.int32)
    g_unsorted = GraphIR(
        nodes={"coordinates": coords},
        edges={"weight": canon_w[perm], "features": canon_f[perm]},
        senders=unsorted_s,
        receivers=unsorted_r,
        n_node=jnp.asarray([4], dtype=jnp.int32),
        n_edge=jnp.asarray([5], dtype=jnp.int32),
    )

    # Reciprocal graph with (2E, 2) edge features.
    g_recip = GraphIR(
        nodes={"coordinates": coords},
        edges={
            "weight": jnp.concatenate((canon_w, canon_w), axis=0),
            "features": jnp.concatenate((canon_f, canon_f), axis=0),
        },
        senders=jnp.concatenate((canon_s, canon_r), axis=0),
        receivers=jnp.concatenate((canon_r, canon_s), axis=0),
        n_node=jnp.asarray([4], dtype=jnp.int32),
        n_edge=jnp.asarray([10], dtype=jnp.int32),
    )

    # Perturbed edge features to confirm edge features genuinely affect the output.
    g_recip_perturbed = g_recip.replace(
        edges={
            "weight": jnp.concatenate((canon_w, canon_w), axis=0),
            "features": jnp.concatenate((canon_f + 2.5, canon_f + 2.5), axis=0),
        },
        validate=True,
    )

    transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        edge_feature_dim=2,
        fiber_dim=5,
        hidden_width=8,
        depth=1,
        key=jr.key(150),
    )
    model_once = HilbertBundleOperator(
        transport,
        fiber_dim=5,
        width=4,
        depth=1,
        edge_weight_key="weight",
        edge_semantics="undirected_once",
        key=jr.key(151),
    )
    model_recip = HilbertBundleOperator(
        transport,
        fiber_dim=5,
        width=4,
        depth=1,
        edge_weight_key="weight",
        edge_semantics="reciprocal",
        key=jr.key(151),
    )

    vals = jr.normal(jr.key(152), (4, 5), dtype=jnp.float64)
    out_canon = model_once(_graph_batch(g_canon, coords, vals))
    out_unsorted = model_once(_graph_batch(g_unsorted, coords, vals))
    out_recip = model_recip(_graph_batch(g_recip, coords, vals))
    out_perturbed = model_recip(_graph_batch(g_recip_perturbed, coords, vals))

    assert jnp.allclose(out_canon, out_unsorted, atol=1e-12, rtol=1e-12)
    assert jnp.allclose(out_canon, out_recip, atol=1e-12, rtol=1e-12)
    assert float(jnp.max(jnp.abs(out_recip - out_perturbed))) > 1e-4


def test_function_frame_fiber_codec_policy_binding_and_failure_guard() -> None:
    nodes = jnp.linspace(0.0, 1.0, 12, dtype=jnp.float64)[:, None]
    reconstructor = FunctionFrameReconstructor(
        sources=(
            FunctionFrameSource(
                "fiber",
                _learned_frame(rank=4, seed=160),
                projection_policy=FunctionProjectionPolicy(
                    ridge=1e-5, rank_policy="regularized"
                ),
            ),
        ),
        target_frame=_learned_frame(rank=4, seed=161),
    )
    codec_small = FunctionFrameFiberCodec(
        reconstructor,
        fiber_coordinates=nodes,
        projection_policy=FunctionProjectionPolicy(ridge=1e-8, rank_policy="regularized"),
    )
    codec_large = FunctionFrameFiberCodec(
        reconstructor,
        fiber_coordinates=nodes,
        projection_policy=FunctionProjectionPolicy(ridge=1e4, rank_policy="regularized"),
    )
    values = jr.normal(jr.key(162), (3, 12, 1), dtype=jnp.float64)
    enc_small, _ = codec_small.encode(values)
    enc_large, _ = codec_large.encode(values)
    assert float(jnp.max(jnp.abs(enc_small - enc_large))) > 1e-3

    # Non-finite input must fail closed on both LearnedFunctionFrame and FunctionFrameReconstructor.
    nan_values = values.at[0, 0, 0].set(jnp.nan)
    with pytest.raises(eqx.EquinoxRuntimeError):
        codec_small.encode(nan_values)
    frame_codec = FunctionFrameFiberCodec(
        _learned_frame(rank=4, seed=163),
        fiber_coordinates=nodes,
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="projection failed"):
        frame_codec.encode(nan_values)


@final
class _TrainableScaleActivation(StrictModule, ParameterOwner):
    """Minimal parameterized StrictModule activation for dynamic-field testing."""

    scale: jax.Array = parameter_field()

    def __call__(self, x: jax.Array, /) -> jax.Array:
        return jax.nn.tanh(self.scale * x)


def test_conv_layer_supports_parameterized_strict_module_activation() -> None:
    graph, _ = _cycle_graph(5)
    op = SheafLaplacianOperator(
        graph,
        IdentityEdgeTransport(fiber_dim=4),
        edge_weight_key="weight",
        normalization="symmetric",
    )
    act = _TrainableScaleActivation(scale=jnp.asarray(1.25, dtype=jnp.float64))
    layer = HilbertBundleConvLayer(
        2,
        2,
        activation=act,
        key=jr.key(170),
    )
    section = jr.normal(jr.key(171), (5, 4, 2), dtype=jnp.float64)

    def objective(conv: HilbertBundleConvLayer) -> jax.Array:
        return jnp.sum(conv(section, op) ** 2)

    val, grads = eqx.filter_jit(eqx.filter_value_and_grad(objective))(layer)
    assert jnp.isfinite(val)
    assert isinstance(grads.activation, _TrainableScaleActivation)
    assert jnp.isfinite(grads.activation.scale)
    assert float(jnp.abs(grads.activation.scale)) > 1e-6


def test_catalog_contract_point_cloud_graph_configuration() -> None:
    coords = jr.normal(jr.key(180), (6, 2), dtype=jnp.float64)
    values = jr.normal(jr.key(181), (2, 6, 4), dtype=jnp.float64)
    pc_batch = _point_cloud_batch(coords, values, case_axes=("case",))
    transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        fiber_dim=4,
        hidden_width=8,
        depth=1,
        key=jr.key(182),
    )
    model_no_pc = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        width=4,
        depth=1,
        point_cloud_bandwidth=None,
        key=jr.key(183),
    )
    model_pc = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        width=4,
        depth=1,
        point_cloud_bandwidth=0.5,
        key=jr.key(184),
    )
    report_no_pc = model_no_pc.operator_contract.validate(pc_batch)
    report_pc = model_pc.operator_contract.validate(pc_batch)
    assert report_no_pc.accepted is False
    assert "TOPOLOGY_REQUIRED" in report_no_pc.codes
    assert report_pc.accepted is True


def test_sheaf_alignment_loss_per_case_geometry_batches() -> None:
    g0, c0 = _cycle_graph(5)
    g1, c1 = _cycle_graph(7)
    v0 = jr.normal(jr.key(190), (5, 4), dtype=jnp.float64)
    v1 = jr.normal(jr.key(191), (7, 4), dtype=jnp.float64)
    b0 = _graph_batch(g0, c0, v0)
    b1 = _graph_batch(g1, c1, v1)
    stacked_topo = phx.nn.operator.stack_operator_batches((b0, b1), case_axis="case")

    transport = ContinuousConnectionTransport(
        coord_dim=2,
        head="circulant",
        fiber_dim=4,
        hidden_width=8,
        depth=1,
        key=jr.key(192),
    )
    topo_model = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        width=4,
        depth=1,
        key=jr.key(193),
    )
    pred_stacked = topo_model.evaluate(stacked_topo)
    pred0 = topo_model.evaluate(b0)
    pred1 = topo_model.evaluate(b1)
    step = jnp.asarray(0, dtype=jnp.int32)
    key = jr.key(194)

    for loss in (
        SheafAlignmentLoss(mode="dirichlet", on_prediction=False),
        SheafAlignmentLoss(mode="dirichlet", on_prediction=True),
        SheafAlignmentLoss(
            mode="kernel",
            kernel=SquaredExponentialKernel(length_scale=1.0),
            on_prediction=False,
        ),
        SheafAlignmentLoss(
            mode="kernel",
            kernel=SquaredExponentialKernel(length_scale=1.0),
            on_prediction=True,
        ),
    ):
        val_stacked = loss(
            topo_model,
            pred_stacked,
            stacked_topo,
            phx.nn.operator.OperatorTargetBatch({}, case_axes=("case",), case_shape=(2,)),
            key=key,
            step=step,
            training=True,
            context=_loss_context(stacked_topo, pred_stacked),
        )
        val0 = loss(
            topo_model,
            pred0,
            b0,
            phx.nn.operator.OperatorTargetBatch({}, case_axes=(), case_shape=()),
            key=key,
            step=step,
            training=True,
            context=_loss_context(b0, pred0),
        )
        val1 = loss(
            topo_model,
            pred1,
            b1,
            phx.nn.operator.OperatorTargetBatch({}, case_axes=(), case_shape=()),
            key=key,
            step=step,
            training=True,
            context=_loss_context(b1, pred1),
        )
        assert jnp.isfinite(val_stacked)
        assert jnp.allclose(val_stacked, 0.5 * (val0 + val1), atol=1e-11, rtol=1e-11)

    # Per-case point-cloud batch (B=2, N=6, D=2).
    pc_c0 = jr.normal(jr.key(195), (6, 2), dtype=jnp.float64)
    pc_c1 = jr.normal(jr.key(196), (6, 2), dtype=jnp.float64) + 2.0
    pc_v0 = jr.normal(jr.key(197), (6, 4), dtype=jnp.float64)
    pc_v1 = jr.normal(jr.key(198), (6, 4), dtype=jnp.float64)
    pc_b0 = _point_cloud_batch(pc_c0, pc_v0)
    pc_b1 = _point_cloud_batch(pc_c1, pc_v1)
    pc_stacked = phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.stack((pc_v0, pc_v1), axis=0),
                coordinates=jnp.stack((pc_c0, pc_c1), axis=0),
            )
        },
        queries={
            "query": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=jnp.stack((pc_c0, pc_c1), axis=0),
            )
        },
        case_axes=("case",),
    )
    pc_model = HilbertBundleOperator(
        transport,
        fiber_dim=4,
        width=4,
        depth=1,
        point_cloud_bandwidth=0.8,
        key=jr.key(199),
    )
    pc_pred_stacked = pc_model.evaluate(pc_stacked)
    pc_pred0 = pc_model.evaluate(pc_b0)
    pc_pred1 = pc_model.evaluate(pc_b1)
    for loss in (
        SheafAlignmentLoss(mode="dirichlet", on_prediction=True),
        SheafAlignmentLoss(
            mode="kernel",
            kernel=SquaredExponentialKernel(length_scale=1.0),
            on_prediction=True,
        ),
    ):
        val_pc = loss(
            pc_model,
            pc_pred_stacked,
            pc_stacked,
            phx.nn.operator.OperatorTargetBatch({}, case_axes=("case",), case_shape=(2,)),
            key=key,
            step=step,
            training=True,
            context=_loss_context(pc_stacked, pc_pred_stacked),
        )
        v_pc0 = loss(
            pc_model,
            pc_pred0,
            pc_b0,
            phx.nn.operator.OperatorTargetBatch({}, case_axes=(), case_shape=()),
            key=key,
            step=step,
            training=True,
            context=_loss_context(pc_b0, pc_pred0),
        )
        v_pc1 = loss(
            pc_model,
            pc_pred1,
            pc_b1,
            phx.nn.operator.OperatorTargetBatch({}, case_axes=(), case_shape=()),
            key=key,
            step=step,
            training=True,
            context=_loss_context(pc_b1, pc_pred1),
        )
        assert jnp.isfinite(val_pc)
        assert jnp.allclose(val_pc, 0.5 * (v_pc0 + v_pc1), atol=1e-11, rtol=1e-11)


def test_sheaf_alignment_loss_subset_query_and_mismatched_raw_fiber_dim() -> None:
    # 1. Constant prediction on subset [0, 1] of 3-node triangle yields Dirichlet energy 0.0.
    tri_graph, tri_coords = _cycle_graph(3)
    src_topo = phx.nn.operator.OperatorTopology.from_graph(tri_graph)
    qry_topo = phx.nn.operator.OperatorTopology.from_graph(
        tri_graph, jnp.asarray([0, 1], dtype=jnp.int32)
    )
    src_vals = jr.normal(jr.key(200), (3, 3), dtype=jnp.float64)
    subset_batch = phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=src_vals, coordinates=tri_coords, topology=src_topo
            )
        },
        queries={
            "query": phx.nn.operator.FunctionSamples(
                values=None, coordinates=tri_coords[:2], topology=qry_topo
            )
        },
    )
    id_model = HilbertBundleOperator(
        IdentityEdgeTransport(fiber_dim=3),
        fiber_dim=3,
        width=4,
        depth=1,
        key=jr.key(201),
    )
    const_pred_vals = jnp.broadcast_to(
        jnp.asarray([1.5, -0.5, 2.0], dtype=jnp.float64), (2, 3)
    )
    const_pred = phx.nn.operator.OperatorPrediction.from_field(
        "output",
        const_pred_vals,
        "query",
        subset_batch.query("query"),
        spec=phx.nn.operator.OperatorOutputSpec(3),
        case_axes=(),
        case_shape=(),
    )
    ctx = _loss_context(subset_batch, const_pred)
    empty_targets = phx.nn.operator.OperatorTargetBatch({}, case_axes=(), case_shape=())
    dirichlet = SheafAlignmentLoss(mode="dirichlet", on_prediction=True)
    energy = dirichlet(
        id_model,
        const_pred,
        subset_batch,
        empty_targets,
        key=jr.key(202),
        step=jnp.asarray(0, dtype=jnp.int32),
        training=True,
        context=ctx,
    )
    assert float(energy) == 0.0

    # 2. Mismatched out_raw_fiber_dim != raw_fiber_dim fails closed with clear ValueError.
    in_grid = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float64)[:, None]
    out_grid = jnp.linspace(0.0, 1.0, 12, dtype=jnp.float64)[:, None]
    asym_codec = FunctionFrameFiberCodec(
        _learned_frame(rank=4, seed=203),
        fiber_coordinates=in_grid,
        decode_coordinates=out_grid,
    )
    asym_model = HilbertBundleOperator(
        IdentityEdgeTransport(fiber_dim=4),
        fiber_codec=asym_codec,
        width=4,
        depth=1,
        key=jr.key(204),
    )
    asym_vals = jr.normal(jr.key(205), (3, 8), dtype=jnp.float64)
    asym_batch = _graph_batch(tri_graph, tri_coords, asym_vals)
    asym_pred = asym_model.evaluate(asym_batch)
    with pytest.raises(
        ValueError,
        match="requires matching input and output raw fiber dimensions",
    ):
        dirichlet(
            asym_model,
            asym_pred,
            asym_batch,
            empty_targets,
            key=jr.key(206),
            step=jnp.asarray(0, dtype=jnp.int32),
            training=True,
            context=_loss_context(asym_batch, asym_pred),
        )


def test_kernel_alignment_respects_edge_weights_and_fiber_mask() -> None:
    tri_graph, _ = _cycle_graph(3)
    # Zero out edge (1, 2) while keeping (0, 1) and (0, 2) active with weight 1.0.
    # Canonical undirected edges of cycle(3) are (0, 1), (0, 2), (1, 2).
    edge_weights = jnp.asarray([1.0, 1.0, 0.0], dtype=jnp.float64)
    fiber_mask = jnp.asarray(
        [[True, True, False], [True, True, False], [True, True, False]],
        dtype=jnp.bool_,
    )
    op = SheafLaplacianOperator(
        tri_graph,
        IdentityEdgeTransport(fiber_dim=3),
        edge_weights=edge_weights,
        fiber_mask=fiber_mask,
    )
    kernel = SquaredExponentialKernel(length_scale=1.0)
    # Node 0 = [1, 0, ?], Node 1 = [1, 0, ?], Node 2 = [1, 0, ?] -> active part equal everywhere.
    sec_a = jnp.asarray(
        [[1.0, 0.0, 5.0], [1.0, 0.0, -9.0], [1.0, 0.0, 42.0]],
        dtype=jnp.float64,
    )
    sec_b = sec_a.at[:, 2].set(jnp.asarray([-100.0, 200.0, -300.0], dtype=jnp.float64))
    val_a = _kernel_alignment_single_case(sec_a, op, kernel, 1e-12)
    val_b = _kernel_alignment_single_case(sec_b, op, kernel, 1e-12)
    assert float(val_a) == 0.0
    assert float(val_b) == 0.0

    # Zero-weight edge (1, 2) contributes 0: compare against a graph with only (0, 1) and (0, 2).
    sec_nonconst = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-2.0, 3.0, 0.0]],
        dtype=jnp.float64,
    )
    sub_graph = GraphIR(
        nodes=tri_graph.nodes,
        senders=jnp.asarray([0, 1, 0, 2], dtype=jnp.int32),
        receivers=jnp.asarray([1, 0, 2, 0], dtype=jnp.int32),
        n_node=jnp.asarray([3], dtype=jnp.int32),
        n_edge=jnp.asarray([4], dtype=jnp.int32),
    )
    sub_op = SheafLaplacianOperator(
        sub_graph,
        IdentityEdgeTransport(fiber_dim=3),
        edge_weights=jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        fiber_mask=fiber_mask,
    )
    val_zero_w = _kernel_alignment_single_case(sec_nonconst, op, kernel, 1e-12)
    val_sub = _kernel_alignment_single_case(sec_nonconst, sub_op, kernel, 1e-12)
    assert jnp.allclose(val_zero_w, val_sub, atol=1e-12, rtol=1e-12)
