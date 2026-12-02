#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike

import phydrax as phx
import phydrax.axes as cx
from phydrax._holomorphic_linear import (
    HolomorphicLinearFrame,
    HolomorphicLinearFrameCertificate,
)
from phydrax._model import AbstractArrayModel
from phydrax._model._array import ModelInputSize
from phydrax._numerics._least_squares import (
    normalize_least_squares_design,
    solve_weighted_least_squares,
)
from phydrax._strict import StrictModule
from phydrax._trainable import (
    ArrayRole,
    combine_parameters,
    partition_parameters,
    require_parameter_roles,
)
from phydrax.nn._keys import EvalKey
from phydrax.nn.operator import (
    AbstractOperatorModel,
    FunctionSamples,
    operator_spectral_loss,
    OperatorAxis,
    OperatorBatch,
    OperatorFieldSpec,
    OperatorProblemSpec,
    OperatorQuerySpec,
    OperatorTask,
    OperatorTrainingEvidence,
)
from phydrax.nn.operator.adapters import (
    bind_operator_context,
    OperatorContextModel,
    prepare_operator_context,
    SupportsPreparedOperatorContext,
)
from phydrax.nn.operator.architectures import (
    ConditionalHarmonicOperator2D,
    ConditionalHolomorphicDeepONet,
    DeepONet,
    FixedBranchEncoder,
    FunctionFrameReconstructor,
    FunctionFrameSource,
    HolomorphicBasisTrunk,
    LearnedFunctionFrame,
)
from phydrax.nn.operator.training import (
    AffineNormalizer,
    HardConstraintTransform,
    OperatorDTypePolicy,
    OperatorNormalizationPolicy,
    OperatorOutputPipeline,
    TrainedOperator,
)


class _InvocationCounter:
    """Host-side counter compatible with JAX debug callbacks and Python calls."""

    def __init__(self) -> None:
        self.element_calls: int = 0
        self.python_calls: int = 0

    def reset(self) -> None:
        self.element_calls = 0
        self.python_calls = 0

    def record_element(self, _value: Any) -> None:
        self.element_calls += 1

    def record_python(self) -> None:
        self.python_calls += 1


@final
class _CountingArrayModel(AbstractArrayModel):
    """Pointwise model wrapper that counts element evaluations under vmap."""

    inner: AbstractArrayModel
    counter: _InvocationCounter = eqx.field(static=True)
    in_size: ModelInputSize = eqx.field(static=True)
    out_size: int | tuple[int, ...] | Literal["scalar"] = eqx.field(static=True)

    def __init__(
        self,
        inner: AbstractArrayModel,
        counter: _InvocationCounter,
        /,
    ) -> None:
        self.inner = inner
        self.counter = counter
        self.in_size = inner.in_size
        self.out_size = inner.out_size

    def __call__(self, x: Any, /, *, key: EvalKey = None) -> Array:
        jax.debug.callback(self.counter.record_element, x)
        return self.inner(x, key=key)


@final
class _CountingBranchEncoder(phx.nn.operator.architectures.AbstractBranchEncoder):
    """Branch encoder wrapper tracking both Python invocations and per-case elements."""

    inner: phx.nn.operator.architectures.AbstractBranchEncoder
    counter: _InvocationCounter = eqx.field(static=True)
    latent_size: int = eqx.field(static=True)

    def __init__(
        self,
        inner: phx.nn.operator.architectures.AbstractBranchEncoder,
        counter: _InvocationCounter,
        /,
    ) -> None:
        self.inner = inner
        self.counter = counter
        self.latent_size = inner.latent_size

    def __call__(
        self,
        samples: FunctionSamples,
        /,
        *,
        case_ndim: int,
        key: EvalKey = None,
    ) -> Array:
        self.counter.record_python()
        encoded = self.inner(samples, case_ndim=case_ndim, key=key)
        flat = encoded.reshape((-1, self.latent_size))
        jax.vmap(lambda row: jax.debug.callback(self.counter.record_element, row))(flat)
        return encoded


@final
class _CountingHolomorphicFrame(StrictModule):
    """HolomorphicLinearFrame proxy counting per-point basis evaluations."""

    inner: Any
    counter: _InvocationCounter = eqx.field(static=True)

    def __init__(
        self, inner: HolomorphicLinearFrame, counter: _InvocationCounter, /
    ) -> None:
        self.inner = inner
        self.counter = counter

    def linear_frame_certificate(self) -> HolomorphicLinearFrameCertificate:
        return self.inner.linear_frame_certificate()

    def basis_derivative(
        self,
        coordinates: ArrayLike,
        multi_index: Sequence[int],
        /,
    ) -> Array:
        jax.debug.callback(self.counter.record_element, coordinates)
        return self.inner.basis_derivative(coordinates, multi_index)


@final
class _AffineCoordinateOperator(AbstractOperatorModel):
    """Simple operator without prepared point-context support for fallback tests."""

    scale: Array
    in_size: int = eqx.field(static=True)
    out_size: Literal["scalar"] = eqx.field(static=True)

    def __init__(self, scale: ArrayLike = 2.5) -> None:
        self.scale = jnp.asarray(scale, dtype=jnp.float64)
        self.in_size = 1
        self.out_size = "scalar"

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        del key
        source = batch.function_input("forcing").values
        assert source is not None
        coords = batch.require_single_query().coordinates_array(
            case_shape=batch.case_shape
        )
        coeff = jnp.mean(source, axis=-1)[..., None]
        return self.scale * coeff * (coords[..., 0] ** 2 + 0.5 * coords[..., 0])

    def __call__(self, x: Any, /, *, key: EvalKey = None) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("_AffineCoordinateOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)


def _mlp(
    in_size: int,
    out_size: int,
    *,
    width: int = 8,
    depth: int = 2,
    key: Array,
) -> phx.nn.models.MLP:
    return phx.nn.models.MLP(
        in_size=in_size,
        out_size=out_size,
        width_size=width,
        depth=depth,
        activation=jnp.tanh,
        key=key,
    )


def _make_deeponet(
    *,
    sensor_count: int = 5,
    coord_dim: int = 2,
    latent_size: int = 4,
    out_size: int | Literal["scalar"] = "scalar",
    query_chunk_size: int | None = None,
    branch_counter: _InvocationCounter | None = None,
    trunk_counter: _InvocationCounter | None = None,
    seed: int = 0,
) -> DeepONet:
    k_branch, k_trunk = jr.split(jr.key(seed), 2)
    out_count = 1 if out_size == "scalar" else out_size
    branch_mlp = _mlp(sensor_count, latent_size, key=k_branch)
    trunk_mlp: AbstractArrayModel = _mlp(coord_dim, latent_size * out_count, key=k_trunk)
    if trunk_counter is not None:
        trunk_mlp = _CountingArrayModel(trunk_mlp, trunk_counter)
    branch_encoder: (
        AbstractArrayModel | phx.nn.operator.architectures.AbstractBranchEncoder
    )
    if branch_counter is not None:
        branch_encoder = _CountingBranchEncoder(
            FixedBranchEncoder(branch_mlp, latent_size),
            branch_counter,
        )
    else:
        branch_encoder = branch_mlp
    return DeepONet(
        branch=branch_encoder,
        trunk=trunk_mlp,
        coord_dim=coord_dim,
        latent_size=latent_size,
        out_size=out_size,
        query_chunk_size=query_chunk_size,
        use_bias=True,
    )


def _squared_root_norm_sum(data: Any) -> Array:
    total = jnp.asarray(0.0, dtype=jnp.float64)
    for residual, coefficient in zip(data.residuals, data.coefficients, strict=True):
        assert isinstance(residual, cx.AxisArray)
        assert isinstance(coefficient, cx.AxisArray)
        assert all(dim is not None for dim in coefficient.dims)
        root = cx.AxisArray(
            jnp.sqrt(jnp.asarray(coefficient.data, dtype=jnp.float64)),
            dims=coefficient.dims,
        )
        weighted = root * residual
        values = jnp.asarray(weighted.data)
        total = total + jnp.sum(jnp.real(jnp.conj(values) * values))
    return total


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("out_size", "query_chunk_size"),
    [
        pytest.param("scalar", None, id="scalar-unchunked"),
        pytest.param(3, None, id="vector-unchunked"),
        pytest.param(2, 3, id="vector-chunked"),
    ],
)
def test_deeponet_shared_query_matches_per_case_and_evaluates_trunk_once(
    out_size: int | Literal["scalar"],
    query_chunk_size: int | None,
) -> None:
    trunk_counter = _InvocationCounter()
    model = _make_deeponet(
        sensor_count=5,
        coord_dim=2,
        latent_size=4,
        out_size=out_size,
        query_chunk_size=query_chunk_size,
        trunk_counter=trunk_counter,
        seed=11,
    )
    case_shape = (2, 3)
    case_count = 6
    num_points = 7
    k_src, k_pts, k_eval = jr.split(jr.key(17), 3)
    source_values = jr.normal(k_src, case_shape + (5,), dtype=jnp.float64)
    shared_coords = jr.uniform(
        k_pts, (num_points, 2), minval=-1.0, maxval=1.0, dtype=jnp.float64
    )
    per_case_coords = jnp.broadcast_to(shared_coords, case_shape + (num_points, 2))

    shared_query = FunctionSamples(values=None, coordinates=shared_coords)
    per_case_query = FunctionSamples(values=None, coordinates=per_case_coords)
    source_samples = FunctionSamples(values=source_values)

    shared_batch = OperatorBatch(
        inputs={"input": source_samples},
        queries={"query": shared_query},
        case_axes=("batch", "ensemble"),
        case_shape=case_shape,
    )
    per_case_batch = OperatorBatch(
        inputs={"input": source_samples},
        queries={"query": per_case_query},
        case_axes=("batch", "ensemble"),
        case_shape=case_shape,
    )

    trunk_counter.reset()
    shared_out = model(shared_batch, key=k_eval)
    jax.effects_barrier()
    shared_trunk_evals = trunk_counter.element_calls

    trunk_counter.reset()
    per_case_out = model(per_case_batch, key=k_eval)
    jax.effects_barrier()
    per_case_trunk_evals = trunk_counter.element_calls

    assert shared_trunk_evals == num_points
    assert per_case_trunk_evals == case_count * num_points
    np.testing.assert_allclose(shared_out, per_case_out, rtol=0.0, atol=1e-13)

    # Verify decode_encoded matches full evaluation and evaluates trunk once per query point
    branch_key, trunk_key = jr.split(k_eval, 2)
    coefficients = model.encode_sources(shared_batch, key=branch_key)
    trunk_counter.reset()
    decoded = model.decode_encoded(
        coefficients,
        shared_query,
        case_shape,
        key=trunk_key,
    )
    jax.effects_barrier()
    assert trunk_counter.element_calls == num_points
    expected_shape = (
        case_shape + (num_points,)
        if out_size == "scalar"
        else case_shape + (num_points, out_size)
    )
    assert decoded.shape == expected_shape
    np.testing.assert_allclose(decoded, shared_out, rtol=0.0, atol=1e-13)

    with pytest.raises(ValueError, match="Encoded branch coefficients"):
        model.decode_encoded(coefficients[..., :-1], shared_query, case_shape)


def test_deeponet_per_case_distinct_coordinates_remain_case_specific() -> None:
    model = _make_deeponet(sensor_count=4, coord_dim=2, latent_size=3, seed=21)
    k_src, k_pts = jr.split(jr.key(22), 2)
    source = jnp.broadcast_to(
        jr.normal(k_src, (4,), dtype=jnp.float64),
        (3, 4),
    )
    coords = jr.uniform(k_pts, (3, 5, 2), minval=-1.0, maxval=1.0, dtype=jnp.float64)
    batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=source)},
        queries={"query": FunctionSamples(values=None, coordinates=coords)},
        case_axes=("case",),
        case_shape=(3,),
    )
    batched = model(batch, key=jr.key(23))
    for index in range(3):
        single = OperatorBatch(
            inputs={"input": FunctionSamples(values=source[index])},
            queries={"query": FunctionSamples(values=None, coordinates=coords[index])},
        )
        expected = model(single, key=jr.key(23))
        np.testing.assert_allclose(batched[index], expected, rtol=0.0, atol=1e-13)


def test_holomorphic_basis_trunk_shared_query_equivalence_and_call_count() -> None:
    base_frame = phx.equations.HolomorphicPolynomialFrame.one_variable(3)
    counter = _InvocationCounter()
    counted_frame = _CountingHolomorphicFrame(base_frame, counter)
    assert isinstance(counted_frame, HolomorphicLinearFrame)

    functionals = (
        phx.equations.HolomorphicPointFunctional.value(-1.0),
        phx.equations.HolomorphicPointFunctional.value(1.0),
    )
    constraint_op = phx.equations.HolomorphicConstraintOperatorPlan(
        base_frame,
        functionals,
    ).prepare()
    coefficient_map = constraint_op.affine_map(
        jnp.asarray([0.25, -0.35], dtype=jnp.float64)
    )
    trunk = HolomorphicBasisTrunk(counted_frame, coefficient_map=coefficient_map)
    branch = _mlp(4, trunk.latent_size, key=jr.key(31))
    deeponet = DeepONet(
        branch=branch,
        trunk=trunk,
        coord_dim=2,
        latent_size=trunk.latent_size,
        use_bias=False,
    )
    model = ConditionalHolomorphicDeepONet(deeponet)

    case_shape = (4,)
    num_points = 5
    source = jr.normal(jr.key(32), case_shape + (4,), dtype=jnp.float64)
    shared_coords = jr.uniform(
        jr.key(33), (num_points, 2), minval=-0.8, maxval=0.8, dtype=jnp.float64
    )
    per_case_coords = jnp.broadcast_to(shared_coords, case_shape + (num_points, 2))
    shared_query = FunctionSamples(values=None, coordinates=shared_coords)
    per_case_query = FunctionSamples(values=None, coordinates=per_case_coords)

    counter.reset()
    shared_basis = trunk.evaluate(shared_query, case_shape=case_shape)
    jax.effects_barrier()
    assert counter.element_calls == num_points

    counter.reset()
    per_case_basis = trunk.evaluate(per_case_query, case_shape=case_shape)
    jax.effects_barrier()
    assert counter.element_calls == case_shape[0] * num_points
    np.testing.assert_allclose(shared_basis, per_case_basis, rtol=0.0, atol=1e-13)

    counter.reset()
    shared_offset = trunk.evaluate_offset(shared_query, case_shape=case_shape)
    jax.effects_barrier()
    assert counter.element_calls == num_points

    counter.reset()
    per_case_offset = trunk.evaluate_offset(per_case_query, case_shape=case_shape)
    jax.effects_barrier()
    assert counter.element_calls == case_shape[0] * num_points
    np.testing.assert_allclose(shared_offset, per_case_offset, rtol=0.0, atol=1e-13)

    shared_batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=source)},
        queries={"query": shared_query},
        case_axes=("case",),
        case_shape=case_shape,
    )
    per_case_batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=source)},
        queries={"query": per_case_query},
        case_axes=("case",),
        case_shape=case_shape,
    )
    shared_pred = model(shared_batch, key=jr.key(34))
    per_case_pred = model(per_case_batch, key=jr.key(34))
    np.testing.assert_allclose(shared_pred, per_case_pred, rtol=0.0, atol=1e-13)


@pytest.mark.strict_jax
def test_learned_function_frame_shared_query_equivalence_and_call_count() -> None:
    basis_counter = _InvocationCounter()
    offset_counter = _InvocationCounter()
    rank = 3
    channels = 2
    coord_dim = 2
    frame = LearnedFunctionFrame(
        basis_model=_CountingArrayModel(
            _mlp(coord_dim, rank * channels, key=jr.key(41)),
            basis_counter,
        ),
        offset_model=_CountingArrayModel(
            _mlp(coord_dim, channels, key=jr.key(42)),
            offset_counter,
        ),
        rank=rank,
        coord_dim=coord_dim,
        out_size=channels,
        frame_id="counted-vector-frame",
    )

    case_shape = (2, 2)
    case_count = 4
    num_points = 6
    shared_coords = jr.uniform(
        jr.key(43), (num_points, coord_dim), minval=-1.0, maxval=1.0, dtype=jnp.float64
    )
    per_case_coords = jnp.broadcast_to(
        shared_coords, case_shape + (num_points, coord_dim)
    )
    shared_query = FunctionSamples(values=None, coordinates=shared_coords)
    per_case_query = FunctionSamples(values=None, coordinates=per_case_coords)
    coefficients = jr.normal(jr.key(44), case_shape + (rank,), dtype=jnp.float64)

    basis_counter.reset()
    shared_basis = frame.evaluate(shared_query, case_shape=case_shape)
    jax.effects_barrier()
    assert basis_counter.element_calls == num_points

    basis_counter.reset()
    per_case_basis = frame.evaluate(per_case_query, case_shape=case_shape)
    jax.effects_barrier()
    assert basis_counter.element_calls == case_count * num_points
    np.testing.assert_allclose(shared_basis, per_case_basis, rtol=0.0, atol=1e-13)

    offset_counter.reset()
    shared_offset = frame.evaluate_offset(shared_query, case_shape=case_shape)
    jax.effects_barrier()
    assert offset_counter.element_calls == num_points

    offset_counter.reset()
    per_case_offset = frame.evaluate_offset(per_case_query, case_shape=case_shape)
    jax.effects_barrier()
    assert offset_counter.element_calls == case_count * num_points
    np.testing.assert_allclose(shared_offset, per_case_offset, rtol=0.0, atol=1e-13)

    basis_counter.reset()
    offset_counter.reset()
    shared_decoded = frame.decode(
        coefficients,
        shared_query,
        case_shape=case_shape,
        key=jr.key(45),
    )
    jax.effects_barrier()
    assert basis_counter.element_calls == num_points
    assert offset_counter.element_calls == num_points

    basis_counter.reset()
    offset_counter.reset()
    per_case_decoded = frame.decode(
        coefficients,
        per_case_query,
        case_shape=case_shape,
        key=jr.key(45),
    )
    jax.effects_barrier()
    assert basis_counter.element_calls == case_count * num_points
    assert offset_counter.element_calls == case_count * num_points
    np.testing.assert_allclose(shared_decoded, per_case_decoded, rtol=0.0, atol=1e-13)


def test_function_frame_reconstructor_prepared_context_and_lean_pytree() -> None:
    source_frame = LearnedFunctionFrame(
        basis_model=_mlp(1, 2, key=jr.key(46)),
        rank=2,
        coord_dim=1,
        out_size="scalar",
        frame_id="src-frame",
    )
    target_frame = LearnedFunctionFrame(
        basis_model=_mlp(1, 2, key=jr.key(47)),
        rank=2,
        coord_dim=1,
        out_size="scalar",
        frame_id="tgt-frame",
    )
    reconstructor = FunctionFrameReconstructor(
        sources=(FunctionFrameSource("forcing", source_frame),),
        target_frame=target_frame,
    )
    src_coords = jnp.linspace(-1.0, 1.0, 6, dtype=jnp.float64)[:, None]
    src_vals = jnp.stack((jnp.sin(src_coords[:, 0]), jnp.cos(src_coords[:, 0])), axis=0)
    ff_batch = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(values=src_vals, coordinates=src_coords),
        },
        queries={"query": FunctionSamples(values=None, coordinates=src_coords)},
        case_axes=("case",),
        case_shape=(2,),
    )
    uncached_ff = bind_operator_context(reconstructor, ff_batch)
    prepared_ff = prepare_operator_context(reconstructor, ff_batch, key=jr.key(48))
    # Prepared context drops source frame weights & FunctionProjectionReport leaves
    assert len(jax.tree_util.tree_leaves(eqx.filter(prepared_ff, eqx.is_array))) < len(
        jax.tree_util.tree_leaves(eqx.filter(uncached_ff, eqx.is_array))
    )
    probe = jnp.asarray([[-0.3], [0.4]], dtype=jnp.float64)
    np.testing.assert_allclose(
        prepared_ff(probe),
        uncached_ff(probe, key=jr.key(48)),
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.strict_jax
def test_prepared_operator_context_matches_uncached_values_derivatives_and_param_grads() -> (
    None
):
    model = _make_deeponet(
        sensor_count=6,
        coord_dim=2,
        latent_size=5,
        out_size="scalar",
        seed=51,
    )
    assert isinstance(model, SupportsPreparedOperatorContext)
    case_shape = (3,)
    sources = jr.normal(jr.key(52), case_shape + (6,), dtype=jnp.float64)
    grid_points = jr.uniform(
        jr.key(53), (9, 2), minval=-0.9, maxval=0.9, dtype=jnp.float64
    )
    batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=sources)},
        queries={"query": FunctionSamples(values=None, coordinates=grid_points)},
        case_axes=("case",),
        case_shape=case_shape,
    )
    domain = phx.domain.GeometryDomain(
        phx.geometry.Square(center=(0.0, 0.0), side=2.0).compile()
    )
    eval_key = jr.key(54)

    uncached = OperatorContextModel(model, batch)
    prepared = uncached.prepare_for_key(eval_key)
    prepared_direct = prepare_operator_context(model, batch, key=eval_key)

    probe_point = jnp.asarray([0.23, -0.41], dtype=jnp.float64)
    probe_grid = jr.uniform(
        jr.key(55), (2, 4, 2), minval=-0.8, maxval=0.8, dtype=jnp.float64
    )
    np.testing.assert_allclose(
        prepared(probe_point),
        uncached(probe_point, key=eval_key),
        rtol=0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        prepared_direct(probe_grid),
        uncached(probe_grid, key=eval_key),
        rtol=0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        prepared(
            jnp.asarray(0.23, dtype=jnp.float64), jnp.asarray(-0.41, dtype=jnp.float64)
        ),
        uncached(
            jnp.asarray(0.23, dtype=jnp.float64),
            jnp.asarray(-0.41, dtype=jnp.float64),
            key=eval_key,
        ),
        rtol=0.0,
        atol=1e-13,
    )

    # Spatial derivatives (gradient and Laplacian)
    u_uncached = uncached.domain_function(domain, "x")
    u_prepared = prepared.domain_function(domain, "x")
    grad_uncached = phx.operators.grad(u_uncached, var="x").func(
        probe_point, key=eval_key
    )
    grad_prepared = phx.operators.grad(u_prepared, var="x").func(
        probe_point, key=eval_key
    )
    lap_uncached = phx.operators.laplacian(u_uncached, var="x").func(
        probe_point, key=eval_key
    )
    lap_prepared = phx.operators.laplacian(u_prepared, var="x").func(
        probe_point, key=eval_key
    )
    np.testing.assert_allclose(grad_prepared, grad_uncached, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(lap_prepared, lap_uncached, rtol=0.0, atol=1e-13)

    # Exact parameter gradients (both branch and trunk/bias leaves)
    def uncached_pde_loss(candidate: DeepONet) -> Array:
        ctx = OperatorContextModel(candidate, batch)
        u = ctx.domain_function(domain, "x")
        res = phx.operators.laplacian(u, var="x") + 0.3 * u
        grad_u = phx.operators.grad(u, var="x")
        vals = jax.vmap(lambda pt: res.func(pt, key=eval_key))(grid_points)
        gvals = jax.vmap(lambda pt: grad_u.func(pt, key=eval_key))(grid_points)
        return jnp.mean(vals**2) + 0.5 * jnp.mean(gvals**2)

    def cached_pde_loss(candidate: DeepONet) -> Array:
        ctx = prepare_operator_context(candidate, batch, key=eval_key)
        u = ctx.domain_function(domain, "x")
        res = phx.operators.laplacian(u, var="x") + 0.3 * u
        grad_u = phx.operators.grad(u, var="x")
        vals = jax.vmap(lambda pt: res.func(pt, key=eval_key))(grid_points)
        gvals = jax.vmap(lambda pt: grad_u.func(pt, key=eval_key))(grid_points)
        return jnp.mean(vals**2) + 0.5 * jnp.mean(gvals**2)

    uncached_loss, uncached_grad = eqx.filter_value_and_grad(uncached_pde_loss)(model)
    cached_loss, cached_grad = eqx.filter_value_and_grad(cached_pde_loss)(model)
    np.testing.assert_allclose(cached_loss, uncached_loss, rtol=0.0, atol=1e-13)

    for leaf_cached, leaf_uncached in zip(
        jax.tree_util.tree_leaves(eqx.filter(cached_grad, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(uncached_grad, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(leaf_cached, leaf_uncached, rtol=0.0, atol=1e-13)

    branch_grad_leaves = jax.tree_util.tree_leaves(
        eqx.filter(cached_grad.branches, eqx.is_array)
    )
    assert any(bool(jnp.any(jnp.abs(leaf) > 1e-8)) for leaf in branch_grad_leaves)


def test_differential_pino_hoists_branch_encoding_once_not_per_collocation_point() -> (
    None
):
    branch_counter = _InvocationCounter()
    trunk_counter = _InvocationCounter()
    model = _make_deeponet(
        sensor_count=5,
        coord_dim=1,
        latent_size=4,
        out_size="scalar",
        branch_counter=branch_counter,
        trunk_counter=trunk_counter,
        seed=61,
    )
    num_cases = 4
    num_points = 11
    axis = OperatorAxis("x", jnp.linspace(-1.0, 1.0, num_points, dtype=jnp.float64))
    sources = jr.normal(jr.key(62), (num_cases, 5), dtype=jnp.float64)
    batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=sources)},
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    domain = phx.domain.Interval1d(-1.0, 1.0)
    function = domain.Model("x")(model)
    term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
        "u",
        batch,
        domain,
        "x",
        lambda u: phx.operators.laplacian(u, var="x") - 0.5 * u,
        loss="l2",
        squared=True,
        weight=1.7,
    )
    eval_key = jr.key(63)

    branch_counter.reset()
    trunk_counter.reset()
    cached_loss = term.loss({"u": function}, key=eval_key)
    jax.effects_barrier()

    # Branch runs ONCE outside vmap (1 Python call, B element encodings — NOT Q*B!).
    assert branch_counter.python_calls == 1
    assert branch_counter.element_calls == num_cases
    # Trunk runs per AD pass over Q points, never multiplied by num_cases (B=4).
    assert trunk_counter.element_calls % num_points == 0
    assert trunk_counter.element_calls < num_cases * num_points

    # Compare against uncached OperatorContextModel inside vmap (re-encodes per AD pass)
    branch_counter.reset()
    trunk_counter.reset()
    batch_key = jr.split(eval_key, 1)[0]
    uncached_ctx = OperatorContextModel(model, batch)
    uncached_res = phx.operators.laplacian(
        uncached_ctx.domain_function(domain, "x"), var="x"
    ) - 0.5 * uncached_ctx.domain_function(domain, "x")
    coords = batch.require_single_query().coordinates_array(flatten=True)
    uncached_flat = jax.vmap(lambda pt: uncached_res.func(pt, key=batch_key))(coords)
    jax.effects_barrier()
    assert branch_counter.python_calls > 1
    assert branch_counter.element_calls == branch_counter.python_calls * num_cases

    # Compare sequential Q point evaluations: prepared encodes 1x, uncached encodes Qx.
    branch_counter.reset()
    prepared_ctx = prepare_operator_context(model, batch, key=batch_key)
    prepared_seq = jnp.stack(tuple(prepared_ctx(pt) for pt in coords), axis=0)
    jax.effects_barrier()
    assert branch_counter.python_calls == 1
    assert branch_counter.element_calls == num_cases

    branch_counter.reset()
    uncached_seq = jnp.stack(
        tuple(uncached_ctx(pt, key=batch_key) for pt in coords), axis=0
    )
    jax.effects_barrier()
    assert branch_counter.python_calls == num_points
    assert branch_counter.element_calls == num_cases * num_points
    np.testing.assert_allclose(prepared_seq, uncached_seq, rtol=0.0, atol=1e-13)

    uncached_vals = jnp.moveaxis(uncached_flat, 0, len(batch.case_shape))
    uncached_loss = term.weight * phx.nn.operator.operator_l2_loss(
        uncached_vals,
        jnp.zeros_like(uncached_vals),
        batch.require_single_query(),
        relative=False,
        squared=True,
    )
    np.testing.assert_allclose(cached_loss, uncached_loss, rtol=0.0, atol=1e-13)


def _context_probe_batch() -> OperatorBatch:
    axis = OperatorAxis("x", jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64))
    return OperatorBatch(
        inputs={
            "forcing": FunctionSamples(
                values=jr.normal(jr.key(72), (3, 5), dtype=jnp.float64),
                axes=(axis,),
            )
        },
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(3,),
    )


def _normalized_context_probe(
    output_pipeline: OperatorOutputPipeline,
) -> tuple[TrainedOperator, phx.PortMapping, phx.ModelPorts, _InvocationCounter]:
    branch_counter = _InvocationCounter()
    model = _make_deeponet(coord_dim=1, branch_counter=branch_counter, seed=71)
    task = OperatorTask(
        "test-prepared-trained",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "forcing",
                role="source",
                source_name="forcing",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
                scale=2.0,
            ),
            OperatorFieldSpec(
                "response",
                role="target",
                query_name="query",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
                scale=3.5,
            ),
        ),
        queries=(
            OperatorQuerySpec(
                "query",
                geometry_kind="tensor_grid",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
            ),
        ),
        problem=OperatorProblemSpec(
            source_query_relation="coincident",
            query_is_fixed=False,
        ),
    )
    target_port = task.field_by_name["response"].value_port()
    query_port = task.query_by_name["query"].value_port()
    normalization = OperatorNormalizationPolicy(
        input_values={
            "forcing": AffineNormalizer(
                mean=jnp.asarray(0.25, dtype=jnp.float64),
                scale=jnp.asarray(1.5, dtype=jnp.float64),
                channel_axis=None,
                epsilon=1e-8,
            )
        },
        input_coordinates={},
        query_coordinates={
            "query": AffineNormalizer(
                mean=jnp.asarray([0.1], dtype=jnp.float64),
                scale=jnp.asarray([0.8], dtype=jnp.float64),
                channel_axis=-1,
                epsilon=1e-8,
            )
        },
        targets={
            "response": AffineNormalizer(
                mean=jnp.asarray(-0.4, dtype=jnp.float64),
                scale=jnp.asarray(2.2, dtype=jnp.float64),
                channel_axis=None,
                epsilon=1e-8,
            )
        },
    )
    dtype_policy = OperatorDTypePolicy(
        parameter_dtype="float64",
        compute_dtype="float64",
        reduction_dtype="float64",
    )
    trained = TrainedOperator(
        model,
        task,
        training_evidence=OperatorTrainingEvidence("task_specific"),
        output_ports={"output": target_port},
        port_mapping=phx.PortMapping(
            outputs=((target_port.port_id, target_port.port_id),)
        ),
        normalization=normalization,
        output_pipeline=output_pipeline,
        dtype_policy=dtype_policy,
    )
    context_mapping = phx.PortMapping(
        inputs=((query_port.port_id, query_port.port_id),),
        outputs=((target_port.port_id, target_port.port_id),),
    )
    owner_ports = phx.ModelPorts(inputs=(query_port,), outputs=(target_port,))
    return trained, context_mapping, owner_ports, branch_counter


def test_prepared_trained_context_preserves_normalized_values_and_laplacian() -> None:
    trained_identity, context_mapping, owner_ports, branch_counter = (
        _normalized_context_probe(OperatorOutputPipeline())
    )
    batch = _context_probe_batch()
    eval_key = jr.key(73)
    points = jnp.asarray([[-0.6], [-0.1], [0.35], [0.8]], dtype=jnp.float64)

    uncached_trained = bind_operator_context(
        trained_identity,
        batch,
        port_mapping=context_mapping,
        owner_ports=owner_ports,
    )
    branch_counter.reset()
    prepared_trained = prepare_operator_context(
        trained_identity,
        batch,
        key=eval_key,
        port_mapping=context_mapping,
        owner_ports=owner_ports,
    )
    prepared_vals = jax.vmap(lambda pt: prepared_trained(pt))(points)
    jax.effects_barrier()
    assert branch_counter.python_calls == 1
    assert branch_counter.element_calls == 3

    uncached_vals = jax.vmap(lambda pt: uncached_trained(pt, key=eval_key))(points)
    np.testing.assert_allclose(prepared_vals, uncached_vals, rtol=0.0, atol=1e-13)

    # Spatial derivative through normalized TrainedOperator matches uncached exactly
    domain = phx.domain.Interval1d(-1.0, 1.0)
    lap_prepared = phx.operators.laplacian(
        prepared_trained.domain_function(domain, "x"), var="x"
    ).func(jnp.asarray([0.25], dtype=jnp.float64))
    lap_uncached = phx.operators.laplacian(
        uncached_trained.domain_function(domain, "x"), var="x"
    ).func(jnp.asarray([0.25], dtype=jnp.float64), key=eval_key)
    np.testing.assert_allclose(lap_prepared, lap_uncached, rtol=0.0, atol=1e-13)


def test_prepared_context_fallback_preserves_hard_constraint_envelope() -> None:
    trained_constrained, context_mapping, owner_ports, _ = _normalized_context_probe(
        OperatorOutputPipeline(
            HardConstraintTransform(
                "response",
                lambda coords, _batch, *, key=None: 1.0 - coords[..., 0] ** 2,
                identity="dirichlet-envelope",
            )
        )
    )
    batch = _context_probe_batch()
    eval_key = jr.key(73)
    points = jnp.asarray([[-0.6], [-0.1], [0.35], [0.8]], dtype=jnp.float64)
    prepared_constrained = prepare_operator_context(
        trained_constrained,
        batch,
        key=eval_key,
        port_mapping=context_mapping,
        owner_ports=owner_ports,
    )
    uncached_constrained = bind_operator_context(
        trained_constrained,
        batch,
        port_mapping=context_mapping,
        owner_ports=owner_ports,
    )
    constrained_vals = prepared_constrained(points)
    np.testing.assert_allclose(
        constrained_vals,
        uncached_constrained(points, key=eval_key),
        rtol=0.0,
        atol=1e-13,
    )
    # Envelope 1 - x^2 enforces zero boundary values at x = +/-1 (proves transform runs)
    boundary_pts = jnp.asarray([[-1.0], [1.0]], dtype=jnp.float64)
    np.testing.assert_allclose(
        prepared_constrained(boundary_pts),
        jnp.zeros((3, 2), dtype=jnp.float64),
        rtol=0.0,
        atol=1e-13,
    )


def test_prepared_context_fallback_accepts_operator_without_preparation() -> None:
    batch = _context_probe_batch()
    eval_key = jr.key(73)
    points = jnp.asarray([[-0.6], [-0.1], [0.35], [0.8]], dtype=jnp.float64)
    fallback_op = _AffineCoordinateOperator()
    assert not isinstance(fallback_op, SupportsPreparedOperatorContext)
    prepared_fallback = prepare_operator_context(fallback_op, batch, key=eval_key)
    uncached_fallback = bind_operator_context(fallback_op, batch)
    np.testing.assert_allclose(
        prepared_fallback(points),
        uncached_fallback(points, key=eval_key),
        rtol=0.0,
        atol=1e-13,
    )


def test_operator_context_model_pytree_and_roles_unchanged() -> None:
    model = _make_deeponet(sensor_count=4, coord_dim=1, latent_size=3, seed=81)
    axis = OperatorAxis("x", jnp.linspace(0.0, 1.0, 4, dtype=jnp.float64))
    batch = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jnp.linspace(0.5, 1.5, 8, dtype=jnp.float64).reshape((2, 4)),
                axes=(axis,),
            )
        },
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    context = bind_operator_context(model, batch)
    resolution = require_parameter_roles(context, context="operator context")
    batch_roles = {
        role
        for path, role in zip(resolution.paths, resolution.roles, strict=True)
        if path.startswith(".batch")
    }
    assert batch_roles == {ArrayRole.FIXED}
    params, state, fixed = partition_parameters(context)
    loss_grad = jax.grad(
        lambda p: jnp.sum(
            combine_parameters(p, state, fixed)(jnp.asarray([0.3], dtype=jnp.float64))
            ** 2
        )
    )(params)
    assert jax.tree_util.tree_leaves(loss_grad.batch) == []


def test_operator_dataset_term_quadratic_residual_data_exact_equality() -> None:
    model = _make_deeponet(
        sensor_count=5,
        coord_dim=1,
        latent_size=4,
        out_size=2,
        seed=91,
    )
    axis_a = OperatorAxis(
        "x",
        jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64),
        quadrature_weights=jnp.asarray(
            [0.1, 0.2, 0.15, 0.25, 0.2, 0.1], dtype=jnp.float64
        ),
    )
    batch_a = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(92), (3, 5), dtype=jnp.float64)
            )
        },
        queries={
            "query": FunctionSamples(
                values=None,
                axes=(axis_a,),
                mask=jnp.asarray([True, True, False, True, True, True], dtype=jnp.bool_),
            )
        },
        case_axes=("case",),
        case_shape=(3,),
    )
    batch_b = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(93), (2, 2, 5), dtype=jnp.float64)
            )
        },
        queries={
            "query": FunctionSamples(
                values=None,
                coordinates=jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64)[:, None],
                quadrature_weights=jnp.asarray(
                    [0.3, 0.5, 0.4, 0.5, 0.3], dtype=jnp.float64
                ),
            )
        },
        case_axes=("batch", "member"),
        case_shape=(2, 2),
    )
    targets = (
        jr.normal(jr.key(94), (3, 6, 2), dtype=jnp.float64),
        jr.normal(jr.key(95), (2, 2, 5, 2), dtype=jnp.float64),
    )
    domain = phx.domain.Interval1d(-1.0, 1.0)
    term = phx.terms.OperatorDatasetTerm(
        "u",
        (batch_a, batch_b),
        targets,
        loss="l2",
        relative=False,
        squared=True,
        weight=2.75,
    )
    eval_key = jr.key(96)

    def loss_from_term(candidate: DeepONet) -> Array:
        return term.loss({"u": domain.Model("x")(candidate)}, key=eval_key)

    def loss_from_roots(candidate: DeepONet) -> Array:
        data = term._quadratic_residual_data(
            {"u": domain.Model("x")(candidate)},
            key=eval_key,
        )
        return _squared_root_norm_sum(data)

    data = term._quadratic_residual_data({"u": domain.Model("x")(model)}, key=eval_key)
    assert len(data.residuals) == 2
    assert len(data.coefficients) == 2

    loss_val, loss_grad = eqx.filter_value_and_grad(loss_from_term)(model)
    root_val, root_grad = eqx.filter_value_and_grad(loss_from_roots)(model)
    np.testing.assert_allclose(root_val, loss_val, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(data.loss, loss_val, rtol=0.0, atol=1e-13)
    for g_root, g_loss in zip(
        jax.tree_util.tree_leaves(eqx.filter(root_grad, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(loss_grad, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(g_root, g_loss, rtol=0.0, atol=1e-13)


def test_physics_informed_operator_term_quadratic_residual_data_exact_equality() -> None:
    model = _make_deeponet(
        sensor_count=5,
        coord_dim=1,
        latent_size=4,
        out_size="scalar",
        seed=101,
    )
    axis_a = OperatorAxis(
        "x",
        jnp.linspace(0.0, 1.0, 7, dtype=jnp.float64),
        quadrature_weights=jnp.full((7,), 1.0 / 7.0, dtype=jnp.float64),
    )
    axis_b = OperatorAxis(
        "x",
        jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64),
        quadrature_weights=jnp.full((9,), 1.0 / 9.0, dtype=jnp.float64),
    )
    batch_a = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(102), (2, 5), dtype=jnp.float64)
            )
        },
        queries={"query": FunctionSamples(values=None, axes=(axis_a,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    batch_b = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(103), (5,), dtype=jnp.float64)
            )
        },
        queries={"query": FunctionSamples(values=None, axes=(axis_b,))},
    )
    domain = phx.domain.Interval1d(0.0, 1.0)
    term = phx.terms.PhysicsInformedOperatorTerm(
        "u",
        (batch_a, batch_b),
        lambda pred, b: pred - jnp.sin(b.require_single_query().axes[0].nodes),
        loss="l2",
        squared=True,
        weight=1.35,
    )
    eval_key = jr.key(104)

    def loss_from_term(candidate: DeepONet) -> Array:
        return term.loss({"u": domain.Model("x")(candidate)}, key=eval_key)

    def loss_from_roots(candidate: DeepONet) -> Array:
        data = term._quadratic_residual_data(
            {"u": domain.Model("x")(candidate)},
            key=eval_key,
        )
        return _squared_root_norm_sum(data)

    data = term._quadratic_residual_data({"u": domain.Model("x")(model)}, key=eval_key)
    loss_val, loss_grad = eqx.filter_value_and_grad(loss_from_term)(model)
    root_val, root_grad = eqx.filter_value_and_grad(loss_from_roots)(model)
    np.testing.assert_allclose(root_val, loss_val, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(data.loss, loss_val, rtol=0.0, atol=1e-13)
    for g_root, g_loss in zip(
        jax.tree_util.tree_leaves(eqx.filter(root_grad, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(loss_grad, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(g_root, g_loss, rtol=0.0, atol=1e-13)


def test_differential_pino_term_quadratic_residual_data_exact_equality() -> None:
    model = _make_deeponet(
        sensor_count=5,
        coord_dim=1,
        latent_size=4,
        out_size="scalar",
        seed=111,
    )
    axis_a = OperatorAxis(
        "x",
        jnp.linspace(-1.0, 1.0, 7, dtype=jnp.float64),
        quadrature_weights=jnp.asarray(
            [0.15, 0.35, 0.35, 0.30, 0.35, 0.35, 0.15], dtype=jnp.float64
        ),
    )
    axis_b = OperatorAxis(
        "x",
        jnp.linspace(-1.0, 1.0, 9, dtype=jnp.float64),
        quadrature_weights=jnp.full((9,), 2.0 / 9.0, dtype=jnp.float64),
    )
    batch_a = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(112), (3, 5), dtype=jnp.float64)
            )
        },
        queries={"query": FunctionSamples(values=None, axes=(axis_a,))},
        case_axes=("case",),
        case_shape=(3,),
    )
    batch_b = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(113), (2, 5), dtype=jnp.float64)
            )
        },
        queries={"query": FunctionSamples(values=None, axes=(axis_b,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    domain = phx.domain.Interval1d(-1.0, 1.0)
    term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
        "u",
        (batch_a, batch_b),
        domain,
        "x",
        lambda u: phx.operators.laplacian(u, var="x") - 1.5 * u,
        loss="l2",
        squared=True,
        weight=0.65,
    )
    eval_key = jr.key(114)

    def loss_from_term(candidate: DeepONet) -> Array:
        return term.loss({"u": domain.Model("x")(candidate)}, key=eval_key)

    def loss_from_roots(candidate: DeepONet) -> Array:
        data = term._quadratic_residual_data(
            {"u": domain.Model("x")(candidate)},
            key=eval_key,
        )
        return _squared_root_norm_sum(data)

    data = term._quadratic_residual_data({"u": domain.Model("x")(model)}, key=eval_key)
    assert len(data.residuals) == 2
    assert len(data.coefficients) == 2

    loss_val, loss_grad = eqx.filter_value_and_grad(loss_from_term)(model)
    root_val, root_grad = eqx.filter_value_and_grad(loss_from_roots)(model)
    np.testing.assert_allclose(root_val, loss_val, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(data.loss, loss_val, rtol=0.0, atol=1e-13)
    for g_root, g_loss in zip(
        jax.tree_util.tree_leaves(eqx.filter(root_grad, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(loss_grad, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(g_root, g_loss, rtol=0.0, atol=1e-13)

    # Verify residual_override is honored on DifferentialPhysicsInformedOperatorTerm
    override_fn = phx.domain.DomainFunction(
        domain=domain,
        deps=("x",),
        func=lambda x, *, key=None: jnp.full((3,), x[0] ** 2),
    )
    single_term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
        "u",
        batch_a,
        domain,
        "x",
        lambda u: phx.operators.laplacian(u, var="x"),
        loss="l2",
        squared=True,
        weight=1.0,
    )
    override_data = single_term._quadratic_residual_data(
        {"u": domain.Model("x")(model)},
        residual_override=override_fn,
        key=eval_key,
    )
    assert axis_a.quadrature_weights is not None
    expected_override = jnp.sum(axis_a.quadrature_weights * (axis_a.nodes**2) ** 2)
    np.testing.assert_allclose(
        _squared_root_norm_sum(override_data),
        expected_override,
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.parametrize(
    ("term_kind", "kwargs", "message"),
    [
        pytest.param(
            "dataset",
            {"loss": "l2", "relative": True, "squared": True},
            "relative=True",
            id="dataset-relative",
        ),
        pytest.param(
            "dataset",
            {"loss": "l2", "relative": False, "squared": False},
            "squared=True",
            id="dataset-unsquared",
        ),
        pytest.param(
            "dataset",
            {"loss": "h1", "relative": False, "squared": True},
            "loss='l2'",
            id="dataset-h1",
        ),
        pytest.param(
            "dataset",
            {"loss": "spectral", "relative": False, "squared": True},
            "loss='l2'",
            id="dataset-spectral",
        ),
        pytest.param(
            "physics",
            {"loss": "l2", "squared": False},
            "squared=True",
            id="physics-unsquared",
        ),
        pytest.param(
            "physics", {"loss": "h1", "squared": True}, "loss='l2'", id="physics-h1"
        ),
        pytest.param(
            "physics",
            {"loss": "spectral", "squared": True},
            "loss='l2'",
            id="physics-spectral",
        ),
        pytest.param(
            "diff_pino",
            {"loss": "l2", "squared": False},
            "squared=True",
            id="diff-pino-unsquared",
        ),
        pytest.param(
            "diff_pino", {"loss": "h1", "squared": True}, "loss='l2'", id="diff-pino-h1"
        ),
        pytest.param(
            "diff_pino",
            {"loss": "spectral", "squared": True},
            "loss='l2'",
            id="diff-pino-spectral",
        ),
    ],
)
def test_operator_terms_quadratic_residual_data_fail_closed(
    term_kind: Literal["dataset", "physics", "diff_pino"],
    kwargs: dict[str, Any],
    message: str,
) -> None:
    model = _make_deeponet(sensor_count=5, coord_dim=1, latent_size=3, seed=121)
    axis = OperatorAxis("x", jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64))
    batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=jnp.ones((2, 5), dtype=jnp.float64))},
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    domain = phx.domain.Interval1d(0.0, 1.0)
    functions = {"u": domain.Model("x")(model)}

    term: (
        phx.terms.OperatorDatasetTerm
        | phx.terms.PhysicsInformedOperatorTerm
        | phx.terms.DifferentialPhysicsInformedOperatorTerm
    )
    if term_kind == "dataset":
        term = phx.terms.OperatorDatasetTerm(
            "u",
            batch,
            jnp.zeros((2, 6), dtype=jnp.float64),
            **kwargs,
        )
    elif term_kind == "physics":
        term = phx.terms.PhysicsInformedOperatorTerm(
            "u",
            batch,
            lambda pred, _: pred,
            **kwargs,
        )
    else:
        term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
            "u",
            batch,
            domain,
            "x",
            lambda u: phx.operators.laplacian(u, var="x"),
            **kwargs,
        )

    with pytest.raises(ValueError, match=message):
        term._quadratic_residual_data(functions)


@pytest.mark.strict_jax
def test_operator_spectral_loss_and_dataset_term_squared_semantics() -> None:
    axis = OperatorAxis("x", jnp.linspace(0.0, 1.0, 8, dtype=jnp.float64))
    query = FunctionSamples(values=None, axes=(axis,))
    pred = jr.normal(jr.key(131), (3, 8), dtype=jnp.float64)
    truth = jr.normal(jr.key(132), (3, 8), dtype=jnp.float64)

    for relative in (False, True):
        unsquared = operator_spectral_loss(
            pred,
            truth,
            query,
            frequency_power=0.5,
            relative=relative,
            squared=False,
            reduction="none",
        )
        default_val = operator_spectral_loss(
            pred,
            truth,
            query,
            frequency_power=0.5,
            relative=relative,
            reduction="none",
        )
        squared = operator_spectral_loss(
            pred,
            truth,
            query,
            frequency_power=0.5,
            relative=relative,
            squared=True,
            reduction="none",
        )
        np.testing.assert_allclose(default_val, unsquared, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(squared, unsquared**2, rtol=1e-13, atol=1e-14)

    # OperatorDatasetTerm forwards squared=True/False to operator_spectral_loss
    model = _make_deeponet(sensor_count=5, coord_dim=1, latent_size=4, seed=133)
    batch = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(134), (5,), dtype=jnp.float64)
            )
        },
        queries={"query": query},
    )
    target = jr.normal(jr.key(135), (8,), dtype=jnp.float64)
    domain = phx.domain.Interval1d(0.0, 1.0)
    functions = {"u": domain.Model("x")(model)}
    term_sq = phx.terms.OperatorDatasetTerm(
        "u", batch, target, loss="spectral", relative=True, squared=True
    )
    term_unsq = phx.terms.OperatorDatasetTerm(
        "u", batch, target, loss="spectral", relative=True, squared=False
    )
    eval_key = jr.key(136)
    val_sq = term_sq.loss(functions, key=eval_key)
    val_unsq = term_unsq.loss(functions, key=eval_key)
    np.testing.assert_allclose(val_sq, val_unsq**2, rtol=1e-13, atol=1e-14)

    # Multi-batch DifferentialPhysicsInformedOperatorTerm rejects residual_override
    batch_two = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(137), (2, 5), dtype=jnp.float64)
            )
        },
        queries={"query": query},
        case_axes=("case",),
        case_shape=(2,),
    )
    multi_term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
        "u",
        (batch, batch_two),
        domain,
        "x",
        lambda u: phx.operators.laplacian(u, var="x"),
        loss="l2",
        squared=True,
    )
    override_fn = phx.domain.DomainFunction(
        domain=domain,
        deps=("x",),
        func=lambda x, *, key=None: x[0] ** 2,
    )
    with pytest.raises(ValueError, match="single batch"):
        multi_term._quadratic_residual_data(functions, residual_override=override_fn)


def test_prepared_context_for_conditional_holomorphic_and_harmonic_operators() -> None:
    base_frame = phx.equations.HolomorphicPolynomialFrame.one_variable(3)
    basis_counter = _InvocationCounter()
    branch_counter = _InvocationCounter()
    counted_frame = _CountingHolomorphicFrame(base_frame, basis_counter)
    trunk = HolomorphicBasisTrunk(counted_frame)
    branch = _CountingBranchEncoder(
        FixedBranchEncoder(
            _mlp(4, trunk.latent_size, key=jr.key(141)), trunk.latent_size
        ),
        branch_counter,
    )
    deeponet = DeepONet(
        branch=branch,
        trunk=trunk,
        coord_dim=2,
        latent_size=trunk.latent_size,
        use_bias=False,
    )
    holo_op = ConditionalHolomorphicDeepONet(deeponet)
    harm_op = ConditionalHarmonicOperator2D(holo_op)
    assert isinstance(holo_op, SupportsPreparedOperatorContext)
    assert isinstance(harm_op, SupportsPreparedOperatorContext)

    num_cases = 3
    num_points = 5
    source = jr.normal(jr.key(142), (num_cases, 4), dtype=jnp.float64)
    coords = jr.uniform(
        jr.key(143), (num_points, 2), minval=-0.7, maxval=0.7, dtype=jnp.float64
    )
    batch = OperatorBatch(
        inputs={"input": FunctionSamples(values=source)},
        queries={"query": FunctionSamples(values=None, coordinates=coords)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    eval_key = jr.key(144)

    # Shared-query contraction on AbstractBasisTrunk evaluates basis once per query point
    basis_counter.reset()
    _ = holo_op(batch, key=eval_key)
    jax.effects_barrier()
    assert basis_counter.element_calls == num_points

    # ConditionalHolomorphicDeepONet prepared context encodes branch once & matches uncached
    branch_counter.reset()
    prepared_holo = prepare_operator_context(holo_op, batch, key=eval_key)
    uncached_holo = bind_operator_context(holo_op, batch)
    holo_seq = jnp.stack(tuple(prepared_holo(pt) for pt in coords), axis=0)
    jax.effects_barrier()
    assert branch_counter.python_calls == 1
    assert branch_counter.element_calls == num_cases
    uncached_holo_seq = jnp.stack(
        tuple(uncached_holo(pt, key=eval_key) for pt in coords), axis=0
    )
    np.testing.assert_allclose(holo_seq, uncached_holo_seq, rtol=0.0, atol=1e-13)

    # ConditionalHarmonicOperator2D prepared context matches uncached & is harmonic (Laplacian=0)
    branch_counter.reset()
    prepared_harm = prepare_operator_context(harm_op, batch, key=eval_key)
    uncached_harm = bind_operator_context(harm_op, batch)
    harm_seq = jnp.stack(tuple(prepared_harm(pt) for pt in coords), axis=0)
    jax.effects_barrier()
    assert branch_counter.python_calls == 1
    assert branch_counter.element_calls == num_cases
    uncached_harm_seq = jnp.stack(
        tuple(uncached_harm(pt, key=eval_key) for pt in coords), axis=0
    )
    np.testing.assert_allclose(harm_seq, uncached_harm_seq, rtol=0.0, atol=1e-13)

    domain = phx.domain.GeometryDomain(
        phx.geometry.Square(center=(0.0, 0.0), side=2.0).compile()
    )
    probe = jnp.asarray([0.2, -0.35], dtype=jnp.float64)
    lap_harm = phx.operators.laplacian(
        prepared_harm.domain_function(domain, "x"), var="x"
    ).func(probe)
    np.testing.assert_allclose(
        lap_harm, jnp.zeros((num_cases,), dtype=jnp.float64), rtol=0.0, atol=1e-12
    )


@pytest.mark.strict_jax
def test_prepared_context_lean_pytree_multi_chunk_jit_and_float32_preservation() -> None:
    model = _make_deeponet(
        sensor_count=6,
        coord_dim=2,
        latent_size=5,
        out_size="scalar",
        seed=151,
    )
    batch = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(152), (4, 6), dtype=jnp.float64)
            )
        },
        queries={
            "query": FunctionSamples(
                values=None,
                coordinates=jr.uniform(jr.key(153), (4, 2), dtype=jnp.float64),
            )
        },
        case_axes=("case",),
        case_shape=(4,),
    )
    eval_key = jr.key(154)
    uncached_ctx = bind_operator_context(model, batch)
    prepared_ctx = prepare_operator_context(model, batch, key=eval_key)
    uncached_leaves = jax.tree_util.tree_leaves(eqx.filter(uncached_ctx, eqx.is_array))
    prepared_leaves = jax.tree_util.tree_leaves(eqx.filter(prepared_ctx, eqx.is_array))
    # Prepared context drops branch network leaves & fixed source batch leaves
    assert len(prepared_leaves) < len(uncached_leaves)

    @eqx.filter_jit
    def eval_chunk(ctx: Any, chunk: Array) -> Array:
        return ctx(chunk)

    chunks = [
        jr.uniform(jr.key(160 + i), (5, 2), minval=-1.0, maxval=1.0, dtype=jnp.float64)
        for i in range(4)
    ]
    for chunk in chunks:
        np.testing.assert_allclose(
            eval_chunk(prepared_ctx, chunk),
            uncached_ctx(chunk, key=eval_key),
            rtol=0.0,
            atol=1e-13,
        )

    # Float32 coordinate dtype is preserved (never silently promoted to float64)
    model_f32 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float32) if eqx.is_array(leaf) else leaf,
        model,
    )
    batch_f32 = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(175), (2, 6), dtype=jnp.float32)
            )
        },
        queries={
            "query": FunctionSamples(
                values=None,
                coordinates=jr.uniform(jr.key(176), (3, 2), dtype=jnp.float32),
            )
        },
        case_axes=("case",),
        case_shape=(2,),
    )
    prepared_f32 = prepare_operator_context(model_f32, batch_f32, key=eval_key)
    out_f32 = prepared_f32(jr.uniform(jr.key(177), (4, 2), dtype=jnp.float32))
    assert out_f32.dtype == jnp.float32


@pytest.mark.strict_jax
def test_float32_preserved_across_function_frame_deeponet_lff_and_uncached_context() -> (
    None
):
    def _to_f32(tree: Any) -> Any:
        return jax.tree.map(
            lambda leaf: leaf.astype(jnp.float32) if eqx.is_array(leaf) else leaf,
            tree,
        )

    eval_key = jr.key(180)
    probe_1d = jnp.asarray([[-0.35], [0.2], [0.75]], dtype=jnp.float32)
    probe_2d = jr.uniform(jr.key(181), (4, 2), minval=-1.0, maxval=1.0, dtype=jnp.float32)

    # 1. Uncached bind_operator_context(deeponet_f32, ...) preserves float32 under strict_jax
    deeponet_f32 = _to_f32(
        _make_deeponet(
            sensor_count=6,
            coord_dim=2,
            latent_size=4,
            out_size="scalar",
            seed=182,
        )
    )
    batch_2d_f32 = OperatorBatch(
        inputs={
            "input": FunctionSamples(
                values=jr.normal(jr.key(183), (2, 6), dtype=jnp.float32)
            )
        },
        queries={
            "query": FunctionSamples(
                values=None,
                coordinates=jr.uniform(jr.key(184), (3, 2), dtype=jnp.float32),
                dtype=jnp.float32,
            )
        },
        case_axes=("case",),
        case_shape=(2,),
    )
    uncached_dn = bind_operator_context(deeponet_f32, batch_2d_f32)
    prepared_dn = prepare_operator_context(deeponet_f32, batch_2d_f32, key=eval_key)
    uncached_dn_out = uncached_dn(probe_2d, key=eval_key)
    prepared_dn_out = prepared_dn(probe_2d)
    assert uncached_dn_out.dtype == jnp.float32
    assert prepared_dn_out.dtype == jnp.float32
    np.testing.assert_allclose(prepared_dn_out, uncached_dn_out, rtol=1e-5, atol=1e-6)

    # 2. prepare_operator_context(deeponet_lff_f32, ...) with LearnedFunctionFrame trunk
    #    (offset_model=None) preserves float32 under strict_jax
    lff_trunk = LearnedFunctionFrame(
        basis_model=_mlp(2, 4, key=jr.key(185)),
        rank=4,
        coord_dim=2,
        out_size="scalar",
        frame_id="lff-trunk-f32",
    )
    deeponet_lff_f32 = _to_f32(
        DeepONet(
            branch=_mlp(6, 4, key=jr.key(186)),
            trunk=lff_trunk,
            coord_dim=2,
            latent_size=4,
            out_size="scalar",
            use_bias=True,
        )
    )
    prepared_lff = prepare_operator_context(deeponet_lff_f32, batch_2d_f32, key=eval_key)
    uncached_lff = bind_operator_context(deeponet_lff_f32, batch_2d_f32)
    prepared_lff_out = prepared_lff(probe_2d)
    uncached_lff_out = uncached_lff(probe_2d, key=eval_key)
    assert prepared_lff_out.dtype == jnp.float32
    assert uncached_lff_out.dtype == jnp.float32
    np.testing.assert_allclose(prepared_lff_out, uncached_lff_out, rtol=1e-5, atol=1e-6)

    # 3. prepare_operator_context(ffr_f32, ...) with FunctionFrameReconstructor
    #    (offset_model=None on source & target frames) preserves float32 under strict_jax
    source_frame = LearnedFunctionFrame(
        basis_model=_mlp(1, 2, key=jr.key(187)),
        rank=2,
        coord_dim=1,
        out_size="scalar",
        frame_id="src-frame-f32",
    )
    target_frame = LearnedFunctionFrame(
        basis_model=_mlp(1, 2, key=jr.key(188)),
        rank=2,
        coord_dim=1,
        out_size="scalar",
        frame_id="tgt-frame-f32",
    )
    ffr_f32 = _to_f32(
        FunctionFrameReconstructor(
            sources=(FunctionFrameSource("forcing", source_frame),),
            target_frame=target_frame,
        )
    )
    src_coords_f32 = jnp.linspace(-1.0, 1.0, 6, dtype=jnp.float32)[:, None]
    src_vals_f32 = jnp.stack(
        (jnp.sin(src_coords_f32[:, 0]), jnp.cos(src_coords_f32[:, 0])),
        axis=0,
    )
    ff_batch_f32 = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(
                values=src_vals_f32,
                coordinates=src_coords_f32,
                dtype=jnp.float32,
            )
        },
        queries={
            "query": FunctionSamples(
                values=None,
                coordinates=src_coords_f32,
                dtype=jnp.float32,
            )
        },
        case_axes=("case",),
        case_shape=(2,),
    )
    prepared_ffr = prepare_operator_context(ffr_f32, ff_batch_f32, key=eval_key)
    uncached_ffr = bind_operator_context(ffr_f32, ff_batch_f32)
    prepared_ffr_out = prepared_ffr(probe_1d)
    uncached_ffr_out = uncached_ffr(probe_1d, key=eval_key)
    assert prepared_ffr_out.dtype == jnp.float32
    assert uncached_ffr_out.dtype == jnp.float32
    np.testing.assert_allclose(prepared_ffr_out, uncached_ffr_out, rtol=1e-5, atol=1e-6)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("complex_dtype", "real_dtype", "tol"),
    [
        pytest.param(jnp.complex128, jnp.float64, 1e-12, id="complex128"),
        pytest.param(jnp.complex64, jnp.float32, 1e-5, id="complex64"),
    ],
)
def test_least_squares_complex_design_strict_jax(
    complex_dtype: Any,
    real_dtype: Any,
    tol: float,
) -> None:
    design = jnp.asarray(
        [
            [1.0 + 2.0j, 3.0 - 1.0j],
            [2.0 + 0.5j, -1.0 + 4.0j],
            [0.5 - 1.5j, 2.0 + 2.0j],
            [-1.0 + 1.0j, 0.5 - 2.5j],
        ],
        dtype=complex_dtype,
    )
    true_coeff = jnp.asarray([0.75 - 0.5j, -1.25 + 0.8j], dtype=complex_dtype)
    target = design @ true_coeff
    weights = jnp.asarray([1.0, 2.0, 0.5, 1.5], dtype=real_dtype)

    normalized = normalize_least_squares_design(
        design,
        weights=weights,
        center=True,
        scale=True,
    )
    assert normalized.values.dtype == complex_dtype
    assert normalized.offset.dtype == complex_dtype
    assert normalized.scale.dtype == real_dtype

    ridge = 1e-2
    result = solve_weighted_least_squares(
        design,
        target,
        weights=weights,
        center=True,
        scale=True,
        ridge=ridge,
        feature_mask=jnp.asarray([True, True], dtype=jnp.bool_),
    )
    assert bool(result.valid)
    assert result.coefficients.dtype == complex_dtype
    assert result.raw_coefficients.dtype == complex_dtype
    assert result.intercept.dtype == complex_dtype
    assert float(result.normal_equation_error) < tol

    # Independent NumPy weighted-ridge reference on the normalized design
    a_np = np.asarray(normalized.values, dtype=np.complex128)
    y_np = np.asarray(target, dtype=np.complex128)
    w_np = np.asarray(weights, dtype=np.float64)
    w_norm = w_np / np.sum(w_np)
    gram = a_np.conj().T @ (w_norm[:, None] * a_np) + ridge * np.eye(
        a_np.shape[1], dtype=np.complex128
    )
    rhs = a_np.conj().T @ (w_norm * y_np)
    ref_norm_coeff = np.linalg.solve(gram, rhs)
    ref_raw_coeff = ref_norm_coeff / np.asarray(normalized.scale, dtype=np.float64)
    np.testing.assert_allclose(result.coefficients, ref_norm_coeff, rtol=tol, atol=tol)
    np.testing.assert_allclose(result.raw_coefficients, ref_raw_coeff, rtol=tol, atol=tol)

    # Zero-ridge path exercises dense SVD + pseudoinverse under strict_jax.
    unregularized = solve_weighted_least_squares(
        design,
        target,
        weights=weights,
        center=False,
        scale=False,
        ridge=0.0,
    )
    assert bool(unregularized.valid)
    assert unregularized.coefficients.dtype == complex_dtype
    np.testing.assert_allclose(unregularized.coefficients, true_coeff, rtol=tol, atol=tol)
