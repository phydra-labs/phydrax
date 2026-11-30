#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .._strict import StrictModule
from ._dense_svd import economy_svd
from ._policies import RankPolicy
from ._rank import numerical_rank_data


class DensePseudoinverseFactors(StrictModule):
    matrix: Array
    left_vectors: Array
    singular_values: Array
    right_adjoint: Array
    retained: Array
    rank: Array
    rank_cutoff: Array
    condition_estimate: Array
    finite: Array
    hermitian: bool = eqx.field(static=True)


def factor_pseudoinverse(
    matrix: Array,
    rank_policy: RankPolicy,
    /,
    *,
    hermitian: bool = False,
) -> DensePseudoinverseFactors:
    """Compute one batched economy factorization for Moore-Penrose operations."""
    value = jnp.asarray(matrix)
    if value.ndim < 2:
        raise ValueError("matrix must have at least two dimensions.")
    if not jnp.issubdtype(value.dtype, jnp.inexact):
        value = value.astype(jnp.float64)
    rows, columns = value.shape[-2:]
    if hermitian and rows != columns:
        raise ValueError("Hermitian pseudoinverse requires square matrices.")
    if hermitian:
        value = 0.5 * (value + jnp.conj(jnp.swapaxes(value, -1, -2)))
    left, singular_values, right_adjoint = economy_svd(value, hermitian=hermitian)
    rank = numerical_rank_data(singular_values, rows, columns, rank_policy)
    finite = rank.finite & jnp.all(jnp.isfinite(value), axis=(-2, -1))
    return DensePseudoinverseFactors(
        matrix=value,
        left_vectors=left,
        singular_values=singular_values,
        right_adjoint=right_adjoint,
        retained=rank.retained,
        rank=rank.rank,
        rank_cutoff=rank.cutoff,
        condition_estimate=rank.condition_estimate,
        finite=finite,
        hermitian=hermitian,
    )


def apply_pseudoinverse(
    factors: DensePseudoinverseFactors,
    rhs: Array,
    /,
) -> Array:
    """Apply A⁺ without materializing its dense coordinate matrix."""
    value = jnp.asarray(rhs)
    vector_rhs = value.ndim == factors.left_vectors.ndim - 1
    if vector_rhs:
        value = value[..., None]
    reciprocal = _reciprocal_singular_values(factors.singular_values, factors.retained)
    result = _apply_factor_columns(
        factors.left_vectors,
        reciprocal,
        factors.right_adjoint,
        value,
    )
    return result[..., 0] if vector_rhs else result


def _reciprocal_singular_values(singular_values: Array, retained: Array, /) -> Array:
    return jnp.where(retained, 1.0 / jnp.where(retained, singular_values, 1.0), 0.0)


def _apply_factor_columns(
    left: Array,
    reciprocal: Array,
    right_adjoint: Array,
    rhs: Array,
    /,
) -> Array:
    """Economy-factor action on coordinate columns, without a dense inverse."""
    projected = _adjoint(left) @ rhs
    return _adjoint(right_adjoint) @ (
        reciprocal[..., :, None].astype(projected.dtype) * projected
    )


def fixed_rank_pseudoinverse_action(
    matrix: Array,
    left: Array,
    singular_values: Array,
    right_adjoint: Array,
    retained: Array,
    rhs: Array,
    hermitian: bool,
    /,
) -> Array:
    """Fixed-rank solution action and derivative using existing economy factors."""
    if hermitian:
        matrix = 0.5 * (matrix + _adjoint(matrix))
    reciprocal = _reciprocal_singular_values(singular_values, retained)
    return _fixed_rank_pseudoinverse_action(matrix, left, reciprocal, right_adjoint, rhs)


@jax.custom_jvp
def _fixed_rank_pseudoinverse_action(
    matrix: Array,
    left: Array,
    reciprocal: Array,
    right_adjoint: Array,
    rhs: Array,
    /,
) -> Array:
    del matrix
    return _apply_factor_columns(left, reciprocal, right_adjoint, rhs)


@_fixed_rank_pseudoinverse_action.defjvp
def _fixed_rank_pseudoinverse_action_jvp(
    primals: tuple[Array, Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array, Array],
) -> tuple[Array, Array]:
    matrix, left, reciprocal, right_adjoint, rhs = primals
    matrix_tangent, _, _, _, rhs_tangent = tangents

    def apply(columns: Array) -> Array:
        return _fixed_rank_pseudoinverse_action(
            matrix, left, reciprocal, right_adjoint, columns
        )

    def apply_adjoint(columns: Array) -> Array:
        return _fixed_rank_pseudoinverse_action(
            _adjoint(matrix),
            _adjoint(right_adjoint),
            reciprocal,
            _adjoint(left),
            columns,
        )

    value = apply(rhs)
    residual = rhs - matrix @ value
    tangent_adjoint = _adjoint(matrix_tangent)
    null_direction = tangent_adjoint @ apply_adjoint(value)
    # d(P b) = P(db - dA x) + P P* dA* r + (I - P A) dA* P* x.
    # Apply the complements to columns: no source/target square buffer exists,
    # even for a one-row design with a large source nullspace.
    tangent = (
        apply(rhs_tangent - matrix_tangent @ value)
        + apply(apply_adjoint(tangent_adjoint @ residual))
        + null_direction
        - apply(matrix @ null_direction)
    )
    return value, tangent


def materialize_pseudoinverse(
    factors: DensePseudoinverseFactors,
    /,
) -> Array:
    """Materialize A⁺ directly from economy factors with one matrix product."""
    reciprocal = _reciprocal_singular_values(factors.singular_values, factors.retained)
    scaled_right = jnp.conj(jnp.swapaxes(factors.right_adjoint, -1, -2)) * reciprocal[
        ..., None, :
    ].astype(factors.right_adjoint.dtype)
    value = jnp.matmul(
        scaled_right,
        jnp.conj(jnp.swapaxes(factors.left_vectors, -1, -2)),
    )
    return fixed_rank_pseudoinverse_value(
        factors.matrix,
        value,
        factors.hermitian,
    )


def fixed_rank_pseudoinverse_value(
    matrix: Array,
    value: Array,
    hermitian: bool,
    /,
) -> Array:
    return (
        _fixed_rank_hermitian_pseudoinverse(matrix, value)
        if hermitian
        else _fixed_rank_pseudoinverse(matrix, value)
    )


def _adjoint(value: Array, /) -> Array:
    return jnp.conj(jnp.swapaxes(value, -1, -2))


def _pseudoinverse_tangent(
    matrix: Array,
    pseudoinverse: Array,
    tangent: Array,
    /,
) -> Array:
    rows, columns = matrix.shape[-2:]
    pseudoinverse_adjoint = _adjoint(pseudoinverse)
    tangent_adjoint = _adjoint(tangent)
    # Associate every square intermediate on the smaller coordinate side.
    # Complements act on the tangent directly; no identity is materialized.
    if columns <= rows:
        leading = -(pseudoinverse @ tangent) @ pseudoinverse
        target_term = (pseudoinverse @ pseudoinverse_adjoint) @ tangent_adjoint
        target_term = target_term - (target_term @ matrix) @ pseudoinverse
        source_term = (tangent_adjoint @ pseudoinverse_adjoint) @ pseudoinverse
        source_term = source_term - (pseudoinverse @ matrix) @ source_term
    else:
        leading = -pseudoinverse @ (tangent @ pseudoinverse)
        target_term = pseudoinverse @ (pseudoinverse_adjoint @ tangent_adjoint)
        target_term = target_term - target_term @ (matrix @ pseudoinverse)
        source_term = tangent_adjoint @ (pseudoinverse_adjoint @ pseudoinverse)
        source_term = source_term - pseudoinverse @ (matrix @ source_term)
    return leading + target_term + source_term


@jax.custom_jvp
def _fixed_rank_pseudoinverse(matrix: Array, value: Array, /) -> Array:
    del matrix
    return value


@_fixed_rank_pseudoinverse.defjvp
def _fixed_rank_pseudoinverse_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    matrix, value = primals
    matrix_tangent, _ = tangents
    return value, _pseudoinverse_tangent(matrix, value, matrix_tangent)


@jax.custom_jvp
def _fixed_rank_hermitian_pseudoinverse(
    matrix: Array,
    value: Array,
    /,
) -> Array:
    del matrix
    return value


@_fixed_rank_hermitian_pseudoinverse.defjvp
def _fixed_rank_hermitian_pseudoinverse_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    matrix, value = primals
    matrix_tangent, _ = tangents
    matrix_tangent = 0.5 * (matrix_tangent + _adjoint(matrix_tangent))
    return value, _pseudoinverse_tangent(matrix, value, matrix_tangent)


__all__ = [
    "DensePseudoinverseFactors",
    "apply_pseudoinverse",
    "factor_pseudoinverse",
    "materialize_pseudoinverse",
]
