#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from phydrax.nn._base import _AbstractBaseModel
from phydrax.nn._keys import EvalKey
from phydrax.nn.operator import FunctionSamples, OperatorAxis, OperatorBatch
from phydrax.nn.operator.architectures import (
    LocalDifferentialOperator,
    LocalIntegralOperator,
)


class _LogKernel(_AbstractBaseModel):
    scale: Array
    in_size: int = eqx.field(static=True, default=7)
    out_size: int = eqx.field(static=True, default=2)

    def __call__(self, value: Array, /, *, key: EvalKey = None) -> Array:
        if key is None:
            raise ValueError("The test kernel requires its evaluation key.")
        log = self.scale * jr.uniform(key, dtype=value.dtype) * jnp.log(value[0])
        return jnp.stack((log, 2.0 * log))


class _DistanceKernel(_AbstractBaseModel):
    in_size: int = eqx.field(static=True, default=2)
    out_size: Literal["scalar"] = eqx.field(static=True, default="scalar")

    def __call__(self, value: Array, /, *, key: EvalKey = None) -> Array:
        del key
        return value[1]


def test_integral_worksets_restore_case_grid_and_preserve_key_and_gradients() -> None:
    scale = jnp.asarray(1.25, dtype=jnp.float64)
    model = LocalIntegralOperator(
        kernel_model=_LogKernel(scale=scale),
        coord_dim=2,
        out_channels=2,
        radius=0.1,
        normalize=True,
        query_chunk_size=2,
    )
    key = jr.key(31)
    values = jnp.concatenate(
        (jnp.arange(1.0, 13.0).reshape(2, 2, 3), jnp.full((2, 2, 1), jnp.nan)),
        axis=-1,
    )
    query_mask = jnp.ones((2, 2, 3, 3), dtype=jnp.bool_).at[1, 0, 1, 1].set(False)
    batch = OperatorBatch(
        inputs={
            "u": FunctionSamples(
                values=values,
                coordinates=jnp.array(
                    [[0.0, 0.0], [1.0, 1.0], [9.0, 2.0], [jnp.nan, jnp.nan]]
                ),
                quadrature_weights=jnp.array([1.0, 2.0, 3.0, 1.0]),
                mask=jnp.array([True, True, True, False]),
            ),
        },
        queries={
            "query": FunctionSamples(
                values=None,
                axes=(
                    OperatorAxis("x", jnp.array([0.0, 1.0, 9.0])),
                    OperatorAxis("y", jnp.array([0.0, 1.0, 2.0])),
                ),
                mask=query_mask,
            ),
        },
        case_axes=("ensemble", "time"),
    )

    def evaluate(source_values: Array, kernel_scale: Array) -> Array:
        updated = eqx.tree_at(
            lambda item: item.function_input("u").values, batch, source_values
        )
        updated_model = eqx.tree_at(
            lambda item: item.kernel_model, model, _LogKernel(scale=kernel_scale)
        )
        return updated_model(updated, key=key)

    gain = float(scale * jr.uniform(key, dtype=values.dtype))
    host_values = np.asarray(values)
    expected = np.zeros((2, 2, 3, 3, 2), dtype=np.float64)
    for index, (x, y) in enumerate(((0, 0), (1, 1), (2, 2))):
        logarithm = gain * np.log(host_values[..., index])
        expected[..., x, y, 0] = logarithm
        expected[..., x, y, 1] = 2.0 * logarithm
    expected[1, 0, 1, 1] = 0.0
    expected_gradient = np.zeros_like(host_values)
    expected_gradient[..., :3] = 3.0 * gain / host_values[..., :3]
    expected_gradient[1, 0, 1] = 0.0

    np.testing.assert_allclose(jax.jit(evaluate)(values, scale), expected, atol=1e-12)
    value_gradient, scale_gradient = jax.jit(
        jax.grad(lambda v, s: jnp.sum(evaluate(v, s)), argnums=(0, 1))
    )(values, scale)
    np.testing.assert_allclose(value_gradient, expected_gradient, atol=1e-12)
    np.testing.assert_allclose(scale_gradient, expected.sum() / scale, atol=1e-12)


def test_differential_worksets_have_finite_coordinate_gradients_at_zero_support() -> None:
    model = LocalDifferentialOperator(
        kernel_model=_DistanceKernel(),
        coord_dim=1,
        radius=0.5,
        differential_order=0.0,
        query_chunk_size=2,
    )
    coordinates = jnp.array([[0.0], [6.0], [jnp.nan], [5.0], [0.125]])
    batch = OperatorBatch(
        inputs={
            "u": FunctionSamples(
                values=jnp.array([0.0, 2.0]), coordinates=jnp.array([[0.0], [0.25]])
            ),
        },
        queries={
            "query": FunctionSamples(
                values=None,
                coordinates=coordinates,
                mask=jnp.array([True, True, False, True, True]),
            ),
        },
    )

    def evaluate(points: Array) -> Array:
        updated = eqx.tree_at(lambda item: item.query("query").coordinates, batch, points)
        return model(updated)

    np.testing.assert_allclose(
        jax.jit(evaluate)(coordinates), [0.25, 0.0, 0.0, 0.0, 0.0], atol=1e-12
    )
    gradient = jax.jit(jax.grad(lambda points: jnp.sum(evaluate(points))))(coordinates)
    # The coincident route uses a zero subgradient; the other route is smooth.
    np.testing.assert_allclose(gradient[:, 0], [-1.0, 0.0, 0.0, 0.0, -2.0], atol=1e-12)
