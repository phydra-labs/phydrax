#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from abc import abstractmethod
from typing import Any, assert_never, ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jspla
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ...linalg import prepare_local_block_factorization, solve_local_blocks_detailed
from ...typing import parse


class AbstractParameterTransform(StrictModule):
    """Differentiable map from unconstrained coordinates to physical parameters."""

    preserves_shape: ClassVar[bool] = False

    @abstractmethod
    def __call__(self, raw: Any, /) -> Array:
        raise NotImplementedError


class IdentityTransform(AbstractParameterTransform):
    """Leave unconstrained coordinates unchanged."""

    preserves_shape: ClassVar[bool] = True

    def __call__(self, raw: ArrayLike, /) -> Array:
        return jnp.asarray(raw)


class PositiveTransform(AbstractParameterTransform):
    """Map real coordinates to values strictly above a configured minimum."""

    preserves_shape: ClassVar[bool] = True
    minimum: float = eqx.field(static=True)

    def __init__(self, minimum: float = 0.0) -> None:
        minimum_value = float(minimum)
        if not math.isfinite(minimum_value):
            raise ValueError("minimum must be finite.")
        self.minimum = minimum_value

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("PositiveTransform requires real coordinates.")
        return jnp.asarray(self.minimum, dtype=value.dtype) + jax.nn.softplus(value)


class IntervalTransform(AbstractParameterTransform):
    """Map real coordinates into an open finite interval."""

    preserves_shape: ClassVar[bool] = True
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __init__(self, lower: float, upper: float) -> None:
        lower_value = float(lower)
        upper_value = float(upper)
        if not math.isfinite(lower_value) or not math.isfinite(upper_value):
            raise ValueError("interval bounds must be finite.")
        if upper_value <= lower_value:
            raise ValueError("upper must exceed lower.")
        self.lower = lower_value
        self.upper = upper_value

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("IntervalTransform requires real coordinates.")
        lower = jnp.asarray(self.lower, dtype=value.dtype)
        width = jnp.asarray(self.upper - self.lower, dtype=value.dtype)
        return lower + width * jax.nn.sigmoid(value)


class SimplexTransform(AbstractParameterTransform):
    """Map additive log-ratio coordinates into the interior of a simplex.

    A raw trailing axis of length ``k - 1`` produces ``k`` positive
    coordinates whose sum is one. The final logit is fixed at zero, removing
    the translation degeneracy of an unconstrained ``k``-logit softmax.
    """

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("SimplexTransform requires real coordinates.")
        if value.ndim < 1 or value.shape[-1] < 1:
            raise ValueError(
                "SimplexTransform requires a non-empty trailing coordinate axis."
            )
        reference = jnp.zeros(value.shape[:-1] + (1,), dtype=value.dtype)
        return jax.nn.softmax(jnp.concatenate((value, reference), axis=-1), axis=-1)


def _square_matrix(raw: ArrayLike, /, *, name: str) -> Array:
    value = jnp.asarray(raw)
    if jnp.issubdtype(value.dtype, jnp.complexfloating):
        raise TypeError(f"{name} requires real coordinates.")
    if value.ndim < 2 or value.shape[-2] != value.shape[-1]:
        raise ValueError(f"{name} requires a square matrix in the trailing axes.")
    return value


class SymmetricTransform(AbstractParameterTransform):
    """Project a square real matrix onto the symmetric matrices."""

    preserves_shape: ClassVar[bool] = True

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = _square_matrix(raw, name="SymmetricTransform")
        return 0.5 * (value + jnp.swapaxes(value, -1, -2))


class SkewSymmetricTransform(AbstractParameterTransform):
    """Project a square real matrix onto the skew-symmetric matrices."""

    preserves_shape: ClassVar[bool] = True

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = _square_matrix(raw, name="SkewSymmetricTransform")
        return 0.5 * (value - jnp.swapaxes(value, -1, -2))


def _packed_dimension(size: int, /, *, name: str) -> int:
    discriminant = 1 + 8 * int(size)
    root = math.isqrt(discriminant)
    dimension = (root - 1) // 2
    if root * root != discriminant or dimension * (dimension + 1) // 2 != size:
        raise ValueError(
            f"{name} requires a trailing packed-triangle size n(n+1)/2; got {size}."
        )
    return dimension


def _strict_packed_dimension(size: int, /, *, name: str) -> int:
    discriminant = 1 + 8 * int(size)
    root = math.isqrt(discriminant)
    dimension = (1 + root) // 2
    if root * root != discriminant or dimension * (dimension - 1) // 2 != size:
        raise ValueError(
            f"{name} requires a trailing strict-triangle size n(n-1)/2; got {size}."
        )
    return dimension


class PackedSkewSymmetricTransform(AbstractParameterTransform):
    """Construct a skew-symmetric matrix from packed strict-lower coordinates."""

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("PackedSkewSymmetricTransform requires real coordinates.")
        if value.ndim < 1:
            raise ValueError(
                "PackedSkewSymmetricTransform requires a packed trailing axis."
            )
        dimension = _strict_packed_dimension(
            value.shape[-1], name="PackedSkewSymmetricTransform"
        )
        row, column = jnp.tril_indices(dimension, k=-1)
        matrix = jnp.zeros(value.shape[:-1] + (dimension, dimension), dtype=value.dtype)
        matrix = matrix.at[..., row, column].set(value)
        return matrix.at[..., column, row].set(-value)


class PositiveSemidefiniteTransform(AbstractParameterTransform):
    """Construct a PSD matrix from packed lower-triangular factor coordinates."""

    def factor(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("PositiveSemidefiniteTransform requires real coordinates.")
        if value.ndim < 1:
            raise ValueError(
                "PositiveSemidefiniteTransform requires a packed trailing axis."
            )
        dimension = _packed_dimension(
            value.shape[-1], name="PositiveSemidefiniteTransform"
        )
        row, column = jnp.tril_indices(dimension)
        factor = jnp.zeros(value.shape[:-1] + (dimension, dimension), dtype=value.dtype)
        return factor.at[..., row, column].set(value)

    def __call__(self, raw: ArrayLike, /) -> Array:
        factor = self.factor(raw)
        return factor @ jnp.swapaxes(factor, -1, -2)


class PositiveDefiniteTransform(AbstractParameterTransform):
    """Construct an SPD matrix from packed lower-triangular coordinates."""

    minimum_diagonal: float = eqx.field(static=True)

    def __init__(self, minimum_diagonal: float = 1e-6) -> None:
        minimum = float(minimum_diagonal)
        if not math.isfinite(minimum) or minimum <= 0.0:
            raise ValueError("minimum_diagonal must be finite and positive.")
        self.minimum_diagonal = minimum

    def factor(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("PositiveDefiniteTransform requires real coordinates.")
        if value.ndim < 1:
            raise ValueError("PositiveDefiniteTransform requires a packed trailing axis.")
        dimension = _packed_dimension(value.shape[-1], name="PositiveDefiniteTransform")
        row, column = jnp.tril_indices(dimension)
        factor = jnp.zeros(value.shape[:-1] + (dimension, dimension), dtype=value.dtype)
        factor = factor.at[..., row, column].set(value)
        diagonal = jnp.diagonal(factor, axis1=-2, axis2=-1)
        positive = jax.nn.softplus(diagonal) + jnp.asarray(
            self.minimum_diagonal, dtype=value.dtype
        )
        diagonal_index = jnp.arange(dimension)
        return factor.at[..., diagonal_index, diagonal_index].set(positive)

    def __call__(self, raw: ArrayLike, /) -> Array:
        factor = self.factor(raw)
        return factor @ jnp.swapaxes(factor, -1, -2)


class HurwitzTransform(AbstractParameterTransform):
    """Construct a matrix with strictly negative-definite symmetric part."""

    minimum_damping: float = eqx.field(static=True)

    def __init__(self, minimum_damping: float = 1e-6) -> None:
        minimum = float(minimum_damping)
        if not math.isfinite(minimum) or minimum <= 0.0:
            raise ValueError("minimum_damping must be finite and positive.")
        self.minimum_damping = minimum

    def __call__(self, raw: tuple[ArrayLike, ArrayLike], /) -> Array:
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise TypeError("HurwitzTransform requires (skew_raw, damping_raw).")
        skew = SkewSymmetricTransform()(raw[0])
        damping = PositiveDefiniteTransform(self.minimum_damping)(raw[1])
        if skew.shape != damping.shape:
            raise ValueError(
                "Hurwitz skew and damping coordinates imply different shapes."
            )
        return skew - damping


class SchurStableTransform(AbstractParameterTransform):
    """Map Hurwitz coordinates into a strictly Schur-stable matrix."""

    minimum_damping: float = eqx.field(static=True)
    step: float = eqx.field(static=True)

    def __init__(self, *, minimum_damping: float = 1e-6, step: float = 1.0) -> None:
        minimum = float(minimum_damping)
        step_value = float(step)
        if not math.isfinite(minimum) or minimum <= 0.0:
            raise ValueError("minimum_damping must be finite and positive.")
        if not math.isfinite(step_value) or step_value <= 0.0:
            raise ValueError("step must be finite and positive.")
        self.minimum_damping = minimum
        self.step = step_value

    def __call__(self, raw: tuple[ArrayLike, ArrayLike], /) -> Array:
        generator = HurwitzTransform(self.minimum_damping)(raw)
        dimension = generator.shape[-1]
        identity = jnp.eye(dimension, dtype=generator.dtype)
        step = jnp.asarray(self.step, dtype=generator.dtype)
        return jnp.linalg.solve(
            identity - step * generator,
            identity + step * generator,
        )


class StiefelTransform(AbstractParameterTransform):
    """Map a full-rank matrix to the Stiefel manifold by canonicalized thin QR."""

    preserves_shape: ClassVar[bool] = True

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("StiefelTransform requires real coordinates.")
        if value.ndim < 2 or value.shape[-2] < value.shape[-1]:
            raise ValueError(
                "StiefelTransform requires trailing shape (rows, columns) with rows >= columns."
            )
        orthogonal, triangular = jnp.linalg.qr(value, mode="reduced")
        diagonal = jnp.diagonal(triangular, axis1=-2, axis2=-1)
        signs = jnp.where(diagonal < 0.0, -1.0, 1.0)
        return orthogonal * signs[..., None, :]


OrthogonalParameterization: TypeAlias = Literal["cayley", "exponential"]


def _cayley_orthogonal(skew: Array, /) -> Array:
    """Solve ``(I - 0.5 S) Q = I + 0.5 S`` for batched skew-symmetric blocks."""
    batch_shape = skew.shape[:-2]
    dimension = skew.shape[-1]
    flat_skew = skew.reshape((-1, dimension, dimension))
    if flat_skew.shape[0] == 0:
        return jnp.zeros_like(skew)
    half = jnp.asarray(0.5, dtype=skew.dtype)
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=skew.dtype),
        flat_skew.shape,
    )
    # Real skew-symmetric S makes I - 0.5 S unconditionally nonsingular (sigma_min >= 1),
    # so a zero pivot cutoff preserves orthogonality even at large coordinate magnitudes.
    factorization = prepare_local_block_factorization(
        identity - half * flat_skew,
        relative_pivot_tolerance=0.0,
    )
    result = solve_local_blocks_detailed(
        factorization,
        identity + half * flat_skew,
    )
    solution = jnp.where(
        result.failed_blocks[:, None, None],
        jnp.asarray(jnp.nan, dtype=result.value.dtype),
        result.value,
    )
    return solution.reshape((*batch_shape, dimension, dimension))


@final
class OrthogonalTransform(AbstractParameterTransform):
    """Map packed strict-lower coordinates onto orthogonal matrices in SO(d) or O(d).

    A trailing packed axis of length ``d(d - 1)/2`` produces an orthogonal
    matrix of shape ``(..., d, d)`` via either the Cayley transform
    ``(I - 0.5 S)^{-1} (I + 0.5 S)`` or the matrix exponential ``exp(S)``.
    Setting ``reflect_first_axis=True`` negates row zero to target the
    orientation-reversing connected component ``det(Q) = -1`` of ``O(d)``.
    """

    preserves_shape: ClassVar[bool] = False
    parameterization: OrthogonalParameterization = eqx.field(static=True)
    reflect_first_axis: bool = eqx.field(static=True)

    def __init__(
        self,
        parameterization: OrthogonalParameterization = "cayley",
        reflect_first_axis: bool = False,
    ) -> None:
        parsed_parameterization = parse(
            parameterization,
            OrthogonalParameterization,
            "parameterization",
        )
        if not isinstance(reflect_first_axis, bool):
            raise TypeError("reflect_first_axis must be a bool.")
        self.parameterization = parsed_parameterization
        self.reflect_first_axis = reflect_first_axis

    def __call__(self, raw: ArrayLike, /) -> Array:
        value = jnp.asarray(raw)
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise TypeError("OrthogonalTransform requires real coordinates.")
        if not jnp.issubdtype(value.dtype, jnp.floating):
            if jnp.issubdtype(value.dtype, jnp.integer):
                value = value.astype(jax.dtypes.canonicalize_dtype(jnp.float64))
            else:
                raise TypeError("OrthogonalTransform requires real coordinates.")
        if value.ndim < 1:
            raise ValueError("OrthogonalTransform requires a packed trailing axis.")
        dimension = _strict_packed_dimension(
            value.shape[-1],
            name="OrthogonalTransform",
        )
        if dimension == 1:
            sign = jnp.asarray(
                -1.0 if self.reflect_first_axis else 1.0,
                dtype=value.dtype,
            )
            return jnp.full((*value.shape[:-1], 1, 1), sign, dtype=value.dtype)
        skew = PackedSkewSymmetricTransform()(value)
        match self.parameterization:
            case "cayley":
                orthogonal = _cayley_orthogonal(skew)
            case "exponential":
                # Dense small-block orthogonal matrix materialization is the requested
                # scientific result and phydrax.linalg does not yet expose a batched
                # small-block dense expm.
                orthogonal = jspla.expm(skew)
            case _:
                assert_never(self.parameterization)
        if self.reflect_first_axis:
            neg_one = jnp.asarray(-1.0, dtype=orthogonal.dtype)
            orthogonal = orthogonal.at[..., 0, :].multiply(neg_one)
        return orthogonal


__all__ = [
    "AbstractParameterTransform",
    "HurwitzTransform",
    "IdentityTransform",
    "IntervalTransform",
    "OrthogonalParameterization",
    "OrthogonalTransform",
    "PackedSkewSymmetricTransform",
    "PositiveDefiniteTransform",
    "PositiveSemidefiniteTransform",
    "PositiveTransform",
    "SchurStableTransform",
    "SimplexTransform",
    "SkewSymmetricTransform",
    "StiefelTransform",
    "SymmetricTransform",
]
