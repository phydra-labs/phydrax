import io
import json
from typing import get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
import scipy.linalg as spla

from phydrax._model import (
    artifact_value,
    artifact_value_id,
    deserialize_model_leaf,
    model_from_structure_recipe,
    model_structure_recipe,
    serialize_model_leaf,
)
from phydrax.nn.layers import Linear
from phydrax.nn.parameters import (
    HurwitzTransform,
    IntervalTransform,
    OrthogonalParameterization,
    OrthogonalTransform,
    PackedSkewSymmetricTransform,
    PositiveDefiniteTransform,
    PositiveSemidefiniteTransform,
    PositiveTransform,
    SchurStableTransform,
    SimplexTransform,
    SkewSymmetricTransform,
    StiefelTransform,
    SymmetricTransform,
    TransformedParameter,
)


def test_scalar_parameter_transforms_are_strict_and_differentiable() -> None:
    raw = jnp.asarray([-3.0, 0.0, 2.0])
    positive = PositiveTransform(0.25)
    bounded = IntervalTransform(-2.0, 3.0)

    positive_value = jax.jit(positive)(raw)
    bounded_value = jax.jit(bounded)(raw)

    assert jnp.all(positive_value > 0.25)
    assert jnp.all((bounded_value > -2.0) & (bounded_value < 3.0))
    assert jnp.all(jnp.isfinite(jax.jacrev(positive)(raw)))
    assert jnp.all(jnp.isfinite(jax.jacrev(bounded)(raw)))


def test_simplex_transform_is_strict_positive_and_identifiable() -> None:
    raw = jnp.asarray([[1.0, -2.0], [0.5, 0.25]])
    transform = SimplexTransform()
    value = jax.jit(transform)(raw)

    assert value.shape == (2, 3)
    assert jnp.all(value > 0.0)
    assert jnp.allclose(jnp.sum(value, axis=-1), 1.0)
    assert jnp.all(jnp.isfinite(jax.jacrev(transform)(raw)))


def test_matrix_projection_transforms_enforce_exact_structure() -> None:
    raw_matrix = jnp.asarray([[1.0, 2.0], [-3.0, 4.0]])
    symmetric = SymmetricTransform()(raw_matrix)
    skew = SkewSymmetricTransform()(raw_matrix)
    assert jnp.array_equal(symmetric, symmetric.T)
    assert jnp.array_equal(skew, -skew.T)
    assert jnp.array_equal(jnp.diag(skew), jnp.zeros((2,)))


def test_positive_definite_transform_uses_packed_coordinates() -> None:
    positive_raw = jnp.asarray([0.2, -0.4, 0.7, 0.3, -0.2, 0.1])
    positive = PositiveDefiniteTransform(1e-4)
    positive_matrix = jax.jit(positive)(positive_raw)
    assert positive_matrix.shape == (3, 3)
    assert jnp.allclose(positive_matrix, positive_matrix.T)
    assert jnp.min(jnp.linalg.eigvalsh(positive_matrix)) > 0.0
    assert jnp.all(jnp.isfinite(jax.jacrev(positive)(positive_raw)))


def test_packed_skew_transform_uses_only_independent_coordinates() -> None:
    packed_raw = jnp.asarray([[1.0, -2.0, 3.0], [0.5, 0.25, -0.75]])
    packed = PackedSkewSymmetricTransform()
    packed_matrices = jax.jit(packed)(packed_raw)
    assert packed_matrices.shape == (2, 3, 3)
    assert jnp.array_equal(
        packed_matrices,
        -jnp.swapaxes(packed_matrices, -1, -2),
    )
    assert jnp.array_equal(
        jnp.diagonal(packed_matrices, axis1=-2, axis2=-1),
        jnp.zeros((2, 3)),
    )
    assert jnp.all(jnp.isfinite(jax.jacrev(packed)(packed_raw)))


def test_positive_semidefinite_transform_preserves_exact_zero_factor() -> None:
    semidefinite_raw = jnp.asarray([[0.0, 0.0, 0.0], [1.0, -2.0, 0.5]])
    semidefinite = PositiveSemidefiniteTransform()
    factors = jax.jit(semidefinite.factor)(semidefinite_raw)
    semidefinite_matrices = semidefinite(semidefinite_raw)
    assert factors.shape == (2, 2, 2)
    assert jnp.array_equal(factors[0], jnp.zeros((2, 2)))
    assert jnp.array_equal(semidefinite_matrices[0], jnp.zeros((2, 2)))
    assert jnp.all(jnp.linalg.eigvalsh(semidefinite_matrices) >= -1e-12)
    assert jnp.all(jnp.isfinite(jax.jacrev(semidefinite)(semidefinite_raw)))


def test_stability_transforms_enforce_continuous_and_discrete_stability() -> None:
    stability_raw = (
        jnp.asarray([[0.1, 1.2], [-0.3, 0.7]]),
        jnp.asarray([0.2, -0.1, 0.4]),
    )
    continuous = HurwitzTransform(1e-3)(stability_raw)
    assert jnp.max(jnp.linalg.eigvalsh(0.5 * (continuous + continuous.T))) < 0.0
    discrete = SchurStableTransform(minimum_damping=1e-3, step=0.25)(stability_raw)
    assert jnp.max(jnp.abs(jnp.linalg.eigvals(discrete))) < 1.0


def test_stiefel_transform_returns_orthonormal_columns() -> None:
    stiefel = StiefelTransform()(
        jnp.asarray([[1.0, 2.0], [0.5, -1.0], [2.5, 0.25], [-0.3, 0.8]])
    )
    assert stiefel.shape == (4, 2)
    assert jnp.allclose(stiefel.T @ stiefel, jnp.eye(2), atol=1e-12, rtol=1e-12)


def test_transformed_parameter_exposes_only_raw_coordinates_as_arrays() -> None:
    parameter = TransformedParameter(
        jnp.asarray([-1.0, 0.5]),
        PositiveTransform(0.1),
    )
    assert jnp.allclose(parameter(), PositiveTransform(0.1)(parameter.raw))
    leaves = jax.tree_util.tree_leaves(parameter)
    assert len(leaves) == 1
    assert leaves[0] is parameter.raw


def test_linear_applies_parameter_transforms_to_effective_weights() -> None:
    positive_layer = Linear(
        in_size=2,
        out_size=1,
        rwf=False,
        use_bias=False,
        weight_transform=PositiveTransform(0.1),
        key=jr.key(0),
    )
    positive_layer = eqx.tree_at(
        lambda node: node.weight,
        positive_layer,
        -jnp.ones((1, 2)),
    )
    assert jnp.all(positive_layer.weight < 0.0)
    assert jnp.all(positive_layer(jnp.ones(2)) > 0.0)
    assert jnp.all(jnp.isfinite(jax.jacrev(positive_layer)(jnp.ones(2))))

    stiefel_layer = Linear(
        in_size=2,
        out_size=3,
        rwf=False,
        use_bias=False,
        weight_transform=StiefelTransform(),
        key=jr.key(3),
    )
    # ty: ignore[not-callable]
    effective_weight = stiefel_layer.weight_transform(stiefel_layer.weight)
    assert jnp.allclose(
        effective_weight.T @ effective_weight,
        jnp.eye(2),
        atol=1e-12,
        rtol=1e-12,
    )
    assert stiefel_layer(jnp.ones(2)).shape == (3,)


def test_linear_rejects_incompatible_weight_parameterizations() -> None:
    with pytest.raises(ValueError, match="shape-preserving"):
        Linear(
            in_size=2,
            out_size=2,
            rwf=False,
            weight_transform=SimplexTransform(),
            key=jr.key(1),
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        Linear(
            in_size=2,
            out_size=2,
            rwf=True,
            weight_transform=PositiveTransform(),
            key=jr.key(2),
        )


def test_transforms_reject_invalid_coordinate_shapes() -> None:
    with pytest.raises(ValueError, match="packed-triangle"):
        PositiveDefiniteTransform()(jnp.ones((4,)))
    with pytest.raises(ValueError, match="strict-triangle"):
        PackedSkewSymmetricTransform()(jnp.ones((2,)))
    with pytest.raises(ValueError, match="packed-triangle"):
        PositiveSemidefiniteTransform()(jnp.ones((4,)))
    with pytest.raises(ValueError, match="square matrix"):
        SymmetricTransform()(jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="rows >= columns"):
        StiefelTransform()(jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="strict-triangle"):
        OrthogonalTransform()(jnp.ones((2,)))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "parameterization",
    get_args(OrthogonalParameterization),
    ids=["cayley", "exponential"],
)
@pytest.mark.parametrize(
    "reflect_first_axis",
    [False, True],
    ids=["so", "reflected-o"],
)
def test_orthogonal_transform_maps_batched_coordinates_to_exact_orthogonal_group(
    parameterization: OrthogonalParameterization,
    reflect_first_axis: bool,
) -> None:
    dimension = 4
    packed_size = dimension * (dimension - 1) // 2
    batch_shape = (2, 4)
    raw = jnp.linspace(
        -0.9,
        1.1,
        batch_shape[0] * batch_shape[1] * packed_size,
        dtype=jnp.float64,
    ).reshape((*batch_shape, packed_size))
    transform = OrthogonalTransform(
        parameterization=parameterization,
        reflect_first_axis=reflect_first_axis,
    )

    orthogonal = jax.jit(transform)(raw)
    assert orthogonal.shape == (*batch_shape, dimension, dimension)
    assert orthogonal.dtype == jnp.dtype(jnp.float64)

    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=jnp.float64),
        orthogonal.shape,
    )
    transpose = jnp.swapaxes(orthogonal, -1, -2)
    assert jnp.allclose(transpose @ orthogonal, identity, atol=1e-12, rtol=1e-12)
    assert jnp.allclose(orthogonal @ transpose, identity, atol=1e-12, rtol=1e-12)

    expected_det = jnp.full(
        batch_shape,
        -1.0 if reflect_first_axis else 1.0,
        dtype=jnp.float64,
    )
    assert jnp.allclose(jnp.linalg.det(orthogonal), expected_det, atol=1e-12, rtol=1e-12)

    # Independent SciPy/NumPy reference on one batch item.
    sample_skew = np.zeros((dimension, dimension), dtype=np.float64)
    rows, cols = np.tril_indices(dimension, k=-1)
    sample_raw = np.asarray(raw[1, 2], dtype=np.float64)
    sample_skew[rows, cols] = sample_raw
    sample_skew[cols, rows] = -sample_raw
    if parameterization == "cayley":
        eye_np = np.eye(dimension, dtype=np.float64)
        reference = np.linalg.solve(
            eye_np - 0.5 * sample_skew,
            eye_np + 0.5 * sample_skew,
        )
    else:
        reference = spla.expm(sample_skew)
    if reflect_first_axis:
        reference = reference.copy()
        reference[0, :] *= -1.0
    assert jnp.allclose(
        orthogonal[1, 2],
        jnp.asarray(reference, dtype=jnp.float64),
        atol=1e-12,
        rtol=1e-12,
    )

    jacobian = jax.jacrev(transform)(raw)
    assert jacobian.shape == (
        *batch_shape,
        dimension,
        dimension,
        *batch_shape,
        packed_size,
    )
    assert jnp.all(jnp.isfinite(jacobian))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "parameterization",
    get_args(OrthogonalParameterization),
    ids=["cayley", "exponential"],
)
@pytest.mark.parametrize(
    "reflect_first_axis",
    [False, True],
    ids=["so", "reflected-o"],
)
def test_orthogonal_transform_at_zero_has_exact_identity_and_nonzero_jacobian(
    parameterization: OrthogonalParameterization,
    reflect_first_axis: bool,
) -> None:
    dimension = 3
    packed_size = dimension * (dimension - 1) // 2
    raw = jnp.zeros((packed_size,), dtype=jnp.float64)
    transform = OrthogonalTransform(
        parameterization=parameterization,
        reflect_first_axis=reflect_first_axis,
    )

    orthogonal = jax.jit(transform)(raw)
    expected = jnp.eye(dimension, dtype=jnp.float64)
    if reflect_first_axis:
        expected = expected.at[0, 0].set(-1.0)
    assert jnp.allclose(orthogonal, expected, atol=1e-15, rtol=0.0)

    jacobian = jax.jacrev(transform)(raw)
    assert jacobian.shape == (dimension, dimension, packed_size)
    assert jnp.all(jnp.isfinite(jacobian))
    assert float(jnp.max(jnp.abs(jacobian))) > 0.0

    # Both exp(S) and (I - 0.5 S)^{-1}(I + 0.5 S) satisfy dQ(0)[dS] = D @ dS.
    basis_jacobian = jax.jacrev(PackedSkewSymmetricTransform())(raw)
    if reflect_first_axis:
        basis_jacobian = basis_jacobian.at[0, :, :].multiply(
            jnp.asarray(-1.0, dtype=jnp.float64)
        )
    assert jnp.allclose(jacobian, basis_jacobian, atol=1e-12, rtol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "parameterization",
    get_args(OrthogonalParameterization),
    ids=["cayley", "exponential"],
)
@pytest.mark.parametrize(
    "reflect_first_axis",
    [False, True],
    ids=["so", "reflected-o"],
)
@pytest.mark.parametrize(
    "raw_shape",
    [(0,), (2, 3, 0)],
    ids=["unbatched-d1", "batched-d1"],
)
def test_orthogonal_transform_handles_one_dimensional_edge_case(
    parameterization: OrthogonalParameterization,
    reflect_first_axis: bool,
    raw_shape: tuple[int, ...],
) -> None:
    raw = jnp.zeros(raw_shape, dtype=jnp.float64)
    transform = OrthogonalTransform(
        parameterization=parameterization,
        reflect_first_axis=reflect_first_axis,
    )

    orthogonal = jax.jit(transform)(raw)
    expected_shape = (*raw_shape[:-1], 1, 1)
    expected = jnp.full(
        expected_shape,
        -1.0 if reflect_first_axis else 1.0,
        dtype=jnp.float64,
    )
    assert orthogonal.shape == expected_shape
    assert jnp.array_equal(orthogonal, expected)

    jacobian = jax.jacrev(transform)(raw)
    assert jacobian.shape == (*expected_shape, *raw_shape)
    assert jnp.all(jnp.isfinite(jacobian))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "parameterization",
    get_args(OrthogonalParameterization),
    ids=["cayley", "exponential"],
)
def test_orthogonal_transform_preserves_float32_and_empty_batches(
    parameterization: OrthogonalParameterization,
) -> None:
    transform = OrthogonalTransform(
        parameterization=parameterization, reflect_first_axis=True
    )
    raw_f32 = jnp.asarray([0.3, -0.4, 0.5], dtype=jnp.float32)
    orthogonal_f32 = jax.jit(transform)(raw_f32)
    assert orthogonal_f32.dtype == jnp.dtype(jnp.float32)
    assert jnp.allclose(
        orthogonal_f32.T @ orthogonal_f32,
        jnp.eye(3, dtype=jnp.float32),
        atol=1e-6,
        rtol=1e-6,
    )
    assert jnp.allclose(
        jnp.linalg.det(orthogonal_f32),
        jnp.asarray(-1.0, dtype=jnp.float32),
        atol=1e-6,
        rtol=1e-6,
    )

    empty_raw = jnp.zeros((0, 3), dtype=jnp.float64)
    empty_out = jax.jit(transform)(empty_raw)
    assert empty_out.shape == (0, 3, 3)
    assert empty_out.dtype == jnp.dtype(jnp.float64)
    assert jax.jacrev(transform)(empty_raw).shape == (0, 3, 3, 0, 3)


def test_orthogonal_transform_rejects_invalid_inputs_and_configuration() -> None:
    assert get_args(OrthogonalParameterization) == ("cayley", "exponential")
    assert OrthogonalTransform.preserves_shape is False

    with pytest.raises(ValueError, match="parameterization"):
        OrthogonalTransform("householder")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="parameterization"):
        OrthogonalTransform(123)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="reflect_first_axis"):
        OrthogonalTransform(reflect_first_axis=1)  # ty: ignore[invalid-argument-type]

    transform = OrthogonalTransform()
    with pytest.raises(TypeError, match="real coordinates"):
        transform(jnp.asarray([1.0 + 0.5j, 0.0, 0.0], dtype=jnp.complex128))
    with pytest.raises(TypeError, match="real coordinates"):
        transform(jnp.asarray([True, False, True], dtype=jnp.bool_))
    with pytest.raises(ValueError, match="packed trailing axis"):
        transform(jnp.asarray(0.0, dtype=jnp.float64))
    with pytest.raises(ValueError, match="strict-triangle"):
        transform(jnp.zeros((4,), dtype=jnp.float64))


@pytest.mark.parametrize(
    ("parameterization", "reflect_first_axis"),
    [("cayley", False), ("exponential", True)],
    ids=["cayley-so", "exponential-reflected"],
)
def test_orthogonal_transform_round_trips_through_transformed_parameter_and_artifacts(
    parameterization: OrthogonalParameterization,
    reflect_first_axis: bool,
) -> None:
    assert (
        artifact_value_id(OrthogonalTransform)
        == "phydrax.nn.parameter:OrthogonalTransform"
    )
    assert (
        artifact_value("phydrax.nn.parameter:OrthogonalTransform") is OrthogonalTransform
    )

    transform = OrthogonalTransform(
        parameterization=parameterization,
        reflect_first_axis=reflect_first_axis,
    )
    raw = jnp.asarray([[0.2, -0.5, 0.8], [-0.1, 0.3, -0.4]], dtype=jnp.float64)
    parameter = TransformedParameter(raw, transform)

    leaves = jax.tree_util.tree_leaves(parameter)
    assert len(leaves) == 1
    assert leaves[0] is parameter.raw

    recipe = json.loads(json.dumps(model_structure_recipe(parameter)))
    skeleton = model_from_structure_recipe(recipe)
    buffer = io.BytesIO()
    eqx.tree_serialise_leaves(buffer, parameter, filter_spec=serialize_model_leaf)
    buffer.seek(0)
    restored = eqx.tree_deserialise_leaves(
        buffer, skeleton, filter_spec=deserialize_model_leaf
    )
    assert isinstance(restored, TransformedParameter)
    assert isinstance(restored.transform, OrthogonalTransform)
    assert restored.transform.parameterization == parameterization
    assert restored.transform.reflect_first_axis is reflect_first_axis
    assert jnp.allclose(restored(), parameter(), atol=1e-15, rtol=0.0)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "reflect_first_axis",
    [False, True],
    ids=["so", "reflected-o"],
)
def test_orthogonal_cayley_returns_nan_on_nonfinite_and_overflow_inputs(
    reflect_first_axis: bool,
) -> None:
    cayley = OrthogonalTransform("cayley", reflect_first_axis=reflect_first_axis)
    jitted_cayley = jax.jit(cayley)

    bad_inputs = (
        jnp.asarray([jnp.nan, 0.2, -0.3], dtype=jnp.float64),
        jnp.asarray([jnp.inf, 0.2, -0.3], dtype=jnp.float64),
        jnp.asarray([-jnp.inf, 0.2, -0.3], dtype=jnp.float64),
        jnp.asarray([1e160, 1e160, 1e160], dtype=jnp.float64),
    )
    for bad in bad_inputs:
        out_eager = cayley(bad)
        out_jit = jitted_cayley(bad)
        assert out_eager.shape == (3, 3)
        assert bool(jnp.all(jnp.isnan(out_eager)))
        assert bool(jnp.all(jnp.isnan(out_jit)))

    valid_row = jnp.asarray([0.3, -0.5, 0.7], dtype=jnp.float64)
    mixed = jnp.stack((valid_row, *bad_inputs), axis=0)
    mixed_out = jitted_cayley(mixed)
    assert mixed_out.shape == (5, 3, 3)
    eye3 = jnp.eye(3, dtype=jnp.float64)
    assert jnp.allclose(mixed_out[0].T @ mixed_out[0], eye3, atol=1e-12, rtol=1e-12)
    assert bool(jnp.all(jnp.isnan(mixed_out[1:])))
