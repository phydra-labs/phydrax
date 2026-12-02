#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Any, assert_never, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.ein as ein
from phydrax.typing import PyTree

from .._dtype_names import inexact_result_type
from .._trainable import fixed_field
from ..typing import checked, parse
from ._operators import (
    _array_value,
    _assemble_operator_diagonal,
    _generic_adjoint,
    _id,
    _validate_action_dtype,
    _validate_properties,
    AbstractLinearOperator,
    adjoint,
    AdjointLinearOperator,
    ComposedLinearOperator,
    DenseLinearOperator,
    DiagonalLinearOperator,
    IdentityLinearOperator,
    ScaledLinearOperator,
)
from ._preconditioners import AbstractPreconditioner
from ._properties import (
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
    PropertyEvidence,
)
from ._space_extensions import TensorProductSpace
from ._spaces import (
    _coordinate_dtype,
    _coordinate_pairing_weights,
    _has_diagonal_pairing,
    _has_euclidean_pairing,
    AbstractVectorSpace,
    ArraySpace,
    BlockSpace,
)
from ._sparse_contract import AbstractSparseLinearOperator
from ._tree import TreeLinearOperator


if TYPE_CHECKING:
    from ..sparse._linear import _SparseStoragePlan


def _same(left: AbstractVectorSpace, right: AbstractVectorSpace, /) -> None:
    if not left.compatible(right):
        raise ValueError("Operator spaces are incompatible.")


def _space(
    size: int, dtype: DTypeLike, supplied: AbstractVectorSpace | None, /
) -> AbstractVectorSpace:
    result = ArraySpace((size,), dtype=dtype) if supplied is None else supplied
    if not isinstance(result, AbstractVectorSpace) or result.size != size:
        raise ValueError("space must have the operator's coordinate dimension.")
    return result


def _apply_factor_axis(
    value: Array,
    factor: AbstractLinearOperator,
    axis: int,
    mode: Literal["forward", "transpose", "adjoint"],
    /,
) -> Array:
    if mode == "forward":
        input_space, output_space, action = factor.source, factor.target, factor.mv
    elif mode == "transpose":
        input_space, output_space, action = (
            factor.target,
            factor.source,
            factor.transpose_mv,
        )
    else:
        input_space, output_space, action = (
            factor.target,
            factor.source,
            factor.adjoint_mv,
        )
    moved = jnp.moveaxis(value, axis, 0)
    trailing_shape = moved.shape[1:]
    columns = moved.reshape((input_space.size, -1)).T

    def apply_column(coordinates: Array) -> Array:
        vector = input_space.unflatten(coordinates)
        return output_space.flatten(action(vector))

    applied = jax.vmap(apply_column)(columns).T
    return jnp.moveaxis(
        applied.reshape((output_space.size,) + trailing_shape),
        0,
        axis,
    )


def _apply_matrix(
    matrix: Array,
    source: AbstractVectorSpace,
    target: AbstractVectorSpace,
    vector: PyTree[Any],
    /,
) -> PyTree[Array]:
    coordinates = source.flatten(vector)
    return target.unflatten(matrix @ coordinates)


def _construction_evidence(
    **claims: bool | int | None,
) -> dict[str, PropertyEvidence]:
    return {
        name: "construction"
        for name, value in claims.items()
        if value is not False and value is not None
    }


def _derived_rank_evidence(
    operators: Sequence[AbstractLinearOperator],
    rank: int | None,
    /,
) -> dict[str, PropertyEvidence]:
    if rank is not None and all(
        operator.properties.certifies("rank") for operator in operators
    ):
        return {"rank": "transformed"}
    return {}


def _validated_permutation(permutation: Array, size: int, /) -> Array:
    invalid = jnp.any(jnp.sort(permutation) != jnp.arange(size, dtype=permutation.dtype))
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(
            permutation,
            invalid,
            "permutation must contain each coordinate exactly once.",
        )
    if bool(invalid):
        raise ValueError("permutation must contain each coordinate exactly once.")
    return permutation


class PermutationLinearOperator(AbstractLinearOperator):
    """Exact coordinate permutation without materializing a permutation matrix."""

    permutation: Array
    inverse_permutation: Array

    def __init__(
        self,
        permutation: ArrayLike,
        /,
        *,
        space: AbstractVectorSpace | None = None,
        dtype: Any = np.float64,
        operator_id: str | None = None,
    ) -> None:
        permutation_ = jnp.asarray(permutation)
        if permutation_.ndim != 1 or not jnp.issubdtype(permutation_.dtype, jnp.integer):
            raise TypeError("permutation must be one integer vector.")
        size = permutation_.size
        permutation_ = _validated_permutation(permutation_, size)
        space_ = _space(size, dtype, space)
        self.source = space_
        self.target = space_
        self.permutation = permutation_.astype(jnp.int32)
        self.inverse_permutation = jnp.argsort(self.permutation)
        self.properties = OperatorProperties(
            rank=size,
            evidence={"rank": "construction"},
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id, {"kind": "permutation", "space": space_.space_id}
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.source.unflatten(self.source.flatten(vector)[self.permutation])

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.source.unflatten(
            self.source.flatten(vector)[self.inverse_permutation]
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        dtype = self.source.structure()
        coordinate_dtype = jax.tree.leaves(dtype)[0].dtype
        return jnp.eye(self.source.size, dtype=coordinate_dtype)[self.permutation]

    def _assemble_diagonal(self, /) -> Array:
        dtype = self.source.structure()
        coordinate_dtype = jax.tree.leaves(dtype)[0].dtype
        identity = jnp.arange(self.source.size, dtype=self.permutation.dtype)
        return (self.permutation == identity).astype(coordinate_dtype)


class TriangularLinearOperator(AbstractLinearOperator):
    """Explicit lower or upper triangular endomorphism."""

    matrix: Array
    lower: bool
    unit_diagonal: bool

    def __init__(
        self,
        matrix: ArrayLike,
        /,
        *,
        lower: bool,
        unit_diagonal: bool = False,
        space: AbstractVectorSpace | None = None,
        operator_id: str | None = None,
    ) -> None:
        matrix_ = jnp.asarray(matrix)
        if matrix_.ndim != 2 or matrix_.shape[0] != matrix_.shape[1]:
            raise ValueError("matrix must be one square matrix.")
        if not jnp.issubdtype(matrix_.dtype, jnp.inexact):
            matrix_ = matrix_.astype("float64")
        lower_ = bool(lower)
        expected = jnp.tril(matrix_) if lower_ else jnp.triu(matrix_)
        expected = eqx.error_if(
            expected,
            jnp.any(matrix_ != expected),
            "matrix has entries outside its declared triangle.",
        )
        if unit_diagonal:
            expected = expected.at[jnp.diag_indices(matrix_.shape[0])].set(1)
        size = matrix_.shape[0]
        space_ = _space(size, matrix_.dtype, space)
        _validate_action_dtype(matrix_.dtype, space_, space_, "triangular matrix")
        rank = size if unit_diagonal else None
        self.source = space_
        self.target = space_
        self.matrix = expected
        self.lower = lower_
        self.unit_diagonal = bool(unit_diagonal)
        self.properties = OperatorProperties(
            triangular=True,
            rank=rank,
            evidence=_construction_evidence(triangular=True, rank=rank),
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "triangular",
                "space": space_.space_id,
                "lower": lower_,
                "unit_diagonal": bool(unit_diagonal),
            },
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _apply_matrix(self.matrix, self.source, self.target, vector)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _apply_matrix(self.matrix.T, self.target, self.source, vector)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        return self.matrix

    def _assemble_diagonal(self, /) -> Array:
        return jnp.diagonal(self.matrix)


class TridiagonalLinearOperator(AbstractLinearOperator):
    """Exact tridiagonal endomorphism stored in three vectors."""

    lower: Array
    diagonal: Array
    upper: Array

    def __init__(
        self,
        lower: ArrayLike,
        diagonal: ArrayLike,
        upper: ArrayLike,
        /,
        *,
        space: AbstractVectorSpace | None = None,
        operator_id: str | None = None,
    ) -> None:
        lower_, diagonal_, upper_ = map(jnp.asarray, (lower, diagonal, upper))
        if (
            diagonal_.ndim != 1
            or lower_.shape != (diagonal_.size - 1,)
            or upper_.shape != (diagonal_.size - 1,)
        ):
            raise ValueError("Tridiagonal storage must have lengths n-1, n, n-1.")
        dtype = inexact_result_type(lower_, diagonal_, upper_)
        lower_, diagonal_, upper_ = (
            value.astype(dtype) for value in (lower_, diagonal_, upper_)
        )
        size = diagonal_.size
        space_ = _space(size, dtype, space)
        self.source = space_
        self.target = space_
        self.lower = lower_
        self.diagonal = diagonal_
        self.upper = upper_
        self.properties = OperatorProperties(
            triangular=False,
            evidence={},
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id, {"kind": "tridiagonal", "space": space_.space_id}
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        x = self.source.flatten(vector)
        y = self.diagonal * x
        y = y.at[1:].add(self.lower * x[:-1])
        y = y.at[:-1].add(self.upper * x[1:])
        return self.target.unflatten(y)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        x = self.target.flatten(vector)
        y = self.diagonal * x
        y = y.at[1:].add(self.upper * x[:-1])
        y = y.at[:-1].add(self.lower * x[1:])
        return self.source.unflatten(y)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        matrix = jnp.diag(self.diagonal)
        matrix = matrix + jnp.diag(self.lower, -1)
        return matrix + jnp.diag(self.upper, 1)

    def _assemble_diagonal(self, /) -> Array:
        return self.diagonal


class BandedLinearOperator(AbstractLinearOperator):
    """General fixed-bandwidth matrix with optional operator batches."""

    bands: Array
    lower_bandwidth: int = eqx.field(static=True)
    upper_bandwidth: int = eqx.field(static=True)

    def __init__(
        self,
        bands: ArrayLike,
        /,
        *,
        lower_bandwidth: int,
        upper_bandwidth: int,
        space: AbstractVectorSpace | None = None,
        operator_id: str | None = None,
    ) -> None:
        bands_ = jnp.asarray(bands)
        lower_ = int(lower_bandwidth)
        upper_ = int(upper_bandwidth)
        if lower_ < 0 or upper_ < 0:
            raise ValueError("bandwidths must be non-negative.")
        if bands_.ndim < 2 or bands_.shape[-2] != lower_ + upper_ + 1:
            raise ValueError(
                "bands must have shape batch_shape + (lower + upper + 1, n)."
            )
        if not jnp.issubdtype(bands_.dtype, jnp.inexact):
            bands_ = bands_.astype("float64")
        size = bands_.shape[-1]
        space_ = _space(size, bands_.dtype, space)
        _validate_action_dtype(bands_.dtype, space_, space_, "bands")
        _validate_action_dtype(bands_.dtype, space_, space_, "transposed bands")
        batch = tuple(bands_.shape[:-2])
        if batch and not isinstance(space_, ArraySpace):
            raise ValueError("Batched banded operators require ArraySpace values.")
        self.source = space_
        self.target = space_
        self.bands = bands_
        self.lower_bandwidth = lower_
        self.upper_bandwidth = upper_
        diagonal = lower_ == 0 and upper_ == 0
        triangular = lower_ == 0 or upper_ == 0
        self.properties = OperatorProperties(
            diagonal=diagonal,
            triangular=triangular,
            evidence=_construction_evidence(diagonal=diagonal, triangular=triangular),
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = batch
        self.operator_id = _id(
            operator_id,
            {
                "kind": "banded",
                "space": space_.space_id,
                "lower": lower_,
                "upper": upper_,
                "batch_shape": list(batch),
            },
        )

    def _apply_bands(
        self,
        coordinates: Array,
        /,
        *,
        transpose: bool,
        conjugate: bool,
    ) -> Array:
        size = self.source.size
        result = jnp.zeros_like(coordinates)
        for offset in range(-self.upper_bandwidth, self.lower_bandwidth + 1):
            if abs(offset) >= size:
                continue
            column_start = max(0, -offset)
            column_stop = min(size, size - offset)
            row_start = column_start + offset
            row_stop = column_stop + offset
            values = self.bands[
                ...,
                self.upper_bandwidth + offset,
                column_start:column_stop,
            ]
            if conjugate:
                values = jnp.conj(values)
            if transpose:
                result = result.at[..., column_start:column_stop, :].add(
                    values[..., :, None] * coordinates[..., row_start:row_stop, :]
                )
            else:
                result = result.at[..., row_start:row_stop, :].add(
                    values[..., :, None] * coordinates[..., column_start:column_stop, :]
                )
        return result

    def _array_action(
        self,
        vector: ArrayLike,
        /,
        *,
        transpose: bool,
        conjugate: bool,
    ) -> Array:
        source = self.target if transpose else self.source
        target = self.source if transpose else self.target
        if not isinstance(source, ArraySpace) or not isinstance(target, ArraySpace):
            coordinates = source.flatten(vector)
            result = self._apply_bands(
                coordinates[..., None],
                transpose=transpose,
                conjugate=conjugate,
            )[..., 0]
            return target.unflatten(result)
        value, rhs_shape = _array_value(source, self.batch_shape, vector, "vector")
        rhs_size = prod(rhs_shape) if rhs_shape else 1
        coordinates = value.reshape(self.batch_shape + (source.size, rhs_size))
        result = self._apply_bands(
            coordinates,
            transpose=transpose,
            conjugate=conjugate,
        )
        return result.reshape(self.batch_shape + target.shape + rhs_shape)

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._array_action(vector, transpose=False, conjugate=False)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._array_action(vector, transpose=True, conjugate=False)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if _has_euclidean_pairing(self.source):
            return self._array_action(vector, transpose=True, conjugate=True)
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        size = self.source.size
        matrix = jnp.zeros(
            self.batch_shape + (size, size),
            dtype=self.bands.dtype,
        )
        for offset in range(-self.upper_bandwidth, self.lower_bandwidth + 1):
            if abs(offset) >= size:
                continue
            column_start = max(0, -offset)
            column_stop = min(size, size - offset)
            columns = jnp.arange(column_start, column_stop)
            rows = columns + offset
            matrix = matrix.at[..., rows, columns].set(
                self.bands[
                    ...,
                    self.upper_bandwidth + offset,
                    column_start:column_stop,
                ]
            )
        return matrix

    def _assemble_diagonal(self, /) -> Array:
        return self.bands[..., self.upper_bandwidth, :]


class LocalBlockDiagonalLinearOperator(AbstractLinearOperator):
    """Homogeneous local blocks forming one global structured linear action."""

    blocks: Array
    source: ArraySpace  # ty: ignore[incompatible-mutable-override]
    target: ArraySpace  # ty: ignore[incompatible-mutable-override]
    num_blocks: int = eqx.field(static=True)
    input_block_size: int = eqx.field(static=True)
    output_block_size: int = eqx.field(static=True)

    def __init__(
        self,
        blocks: ArrayLike,
        /,
        *,
        source: ArraySpace | None = None,
        target: ArraySpace | None = None,
        properties: OperatorProperties | None = None,
        operator_id: str | None = None,
    ) -> None:
        blocks_ = jnp.asarray(blocks)
        if blocks_.ndim != 3:
            raise ValueError(
                "blocks must have shape (num_blocks, output_block_size, input_block_size)."
            )
        if any(size < 1 for size in blocks_.shape):
            raise ValueError("Local block dimensions must be positive.")
        if not jnp.issubdtype(blocks_.dtype, jnp.inexact):
            blocks_ = blocks_.astype("float64")
        num_blocks, output_size, input_size = map(int, blocks_.shape)
        source_ = (
            ArraySpace((num_blocks, input_size), dtype=blocks_.dtype)
            if source is None
            else source
        )
        target_ = (
            ArraySpace((num_blocks, output_size), dtype=blocks_.dtype)
            if target is None
            else target
        )
        if not isinstance(source_, ArraySpace) or not isinstance(target_, ArraySpace):
            raise TypeError("Local block source and target must be ArraySpace values.")
        if source_.shape != (num_blocks, input_size):
            raise ValueError("source shape must match the local block input layout.")
        if target_.shape != (num_blocks, output_size):
            raise ValueError("target shape must match the local block output layout.")
        _validate_action_dtype(blocks_.dtype, source_, target_, "local blocks")
        _validate_action_dtype(blocks_.dtype, target_, source_, "transposed local blocks")

        diagonal = input_size == output_size == 1 and source_.compatible(target_)
        if properties is None:
            properties_ = OperatorProperties(
                diagonal=diagonal,
                block_diagonal=True,
                evidence=_construction_evidence(
                    diagonal=diagonal,
                    block_diagonal=True,
                ),
            )
        else:
            if not isinstance(properties, OperatorProperties):
                raise TypeError("properties must be OperatorProperties or None.")
            evidence = dict(properties.evidence)
            evidence["block_diagonal"] = "construction"
            properties_ = OperatorProperties(
                diagonal=properties.diagonal,
                triangular=properties.triangular,
                self_adjoint=properties.self_adjoint,
                positive_definite=properties.positive_definite,
                positive_semidefinite=properties.positive_semidefinite,
                block_diagonal=True,
                rank=properties.rank,
                evidence=evidence,
            )
        _validate_properties(properties_, source_, target_)

        self.blocks = blocks_
        self.source = source_
        self.target = target_
        self.num_blocks = num_blocks
        self.input_block_size = input_size
        self.output_block_size = output_size
        self.properties = properties_
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=source_.compatible(target_),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "local-block-diagonal",
                "source": source_.space_id,
                "target": target_.space_id,
                "num_blocks": num_blocks,
                "input_block_size": input_size,
                "output_block_size": output_size,
            },
        )

    @staticmethod
    def _apply_blocks(
        blocks: Array,
        source: ArraySpace,
        target: ArraySpace,
        vector: PyTree[Any],
        /,
    ) -> Array:
        value, rhs_shape = _array_value(source, (), vector, "vector")
        columns = value.reshape(
            (blocks.shape[0], blocks.shape[2], prod(rhs_shape) if rhs_shape else 1)
        )
        image = ein.contract("boi,bir->bor", blocks, columns)
        return image.reshape(target.shape + rhs_shape)

    def mv(self, vector: PyTree[Any], /) -> Array:
        return self._apply_blocks(self.blocks, self.source, self.target, vector)

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        return self._apply_blocks(
            jnp.swapaxes(self.blocks, -1, -2),
            self.target,
            self.source,
            vector,
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        if not (
            _has_diagonal_pairing(self.source) and _has_diagonal_pairing(self.target)
        ):
            return _generic_adjoint(self, vector)
        value, rhs_shape = _array_value(self.target, (), vector, "vector")
        target_weights = _coordinate_pairing_weights(self.target).reshape(
            self.target.shape + (1,) * len(rhs_shape)
        )
        weighted = value * target_weights
        image = self._apply_blocks(
            jnp.conj(jnp.swapaxes(self.blocks, -1, -2)),
            self.target,
            self.source,
            weighted,
        )
        source_weights = _coordinate_pairing_weights(self.source).reshape(
            self.source.shape + (1,) * len(rhs_shape)
        )
        return image / source_weights

    def _materialize(self, /) -> Array:
        identity = jnp.eye(self.num_blocks, dtype=self.blocks.dtype)
        assembled = identity[:, :, None, None] * self.blocks[:, None, :, :]
        return jnp.swapaxes(assembled, 1, 2).reshape(
            (
                self.num_blocks * self.output_block_size,
                self.num_blocks * self.input_block_size,
            )
        )

    def _assemble_diagonal(self, /) -> Array:
        return jnp.diagonal(self.blocks, axis1=-2, axis2=-1).reshape((-1,))


class BlockDiagonalLinearOperator(AbstractLinearOperator):
    """Exact block diagonal operator preserving block-vector structure."""

    blocks: tuple[AbstractLinearOperator, ...]
    source: BlockSpace  # ty: ignore[incompatible-mutable-override]
    target: BlockSpace  # ty: ignore[incompatible-mutable-override]

    def __init__(
        self,
        blocks: Sequence[AbstractLinearOperator],
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        blocks_ = tuple(blocks)
        if not blocks_ or not all(
            isinstance(block, AbstractLinearOperator) for block in blocks_
        ):
            raise TypeError("blocks must contain AbstractLinearOperator values.")
        if any(block.batch_shape for block in blocks_):
            raise ValueError(
                "BlockDiagonalLinearOperator does not accept batched blocks."
            )
        source = BlockSpace(tuple(block.source for block in blocks_))
        target = BlockSpace(tuple(block.target for block in blocks_))
        rank: int | None = 0
        for block in blocks_:
            block_rank = block.properties.rank
            if block_rank is None:
                rank = None
                break
            rank += block_rank
        self.blocks = blocks_
        self.source = source
        self.target = target
        self.properties = OperatorProperties(
            block_diagonal=True,
            rank=rank,
            evidence={
                "block_diagonal": "construction",
                **_derived_rank_evidence(blocks_, rank),
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=all(block.capabilities.transpose for block in blocks_),
            adjoint=all(block.capabilities.adjoint for block in blocks_),
            materialize=all(block.capabilities.materialize for block in blocks_),
            diagonal_assembly=(
                source.compatible(target)
                and all(block.capabilities.diagonal_assembly for block in blocks_)
            ),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {"kind": "block-diagonal", "blocks": [b.operator_id for b in blocks_]},
        )

    def mv(self, vector: PyTree[Any], /) -> tuple[PyTree[Array], ...]:
        values = self.source.validate(vector)
        return tuple(
            block.mv(value) for block, value in zip(self.blocks, values, strict=True)
        )

    def transpose_mv(self, vector: PyTree[Any], /) -> tuple[PyTree[Array], ...]:
        values = self.target.validate(vector)
        return tuple(
            block.transpose_mv(value)
            for block, value in zip(self.blocks, values, strict=True)
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> tuple[PyTree[Array], ...]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        rows = []
        dtype = jnp.result_type(*[block._materialize().dtype for block in self.blocks])
        for row_index, row_block in enumerate(self.blocks):
            rows.append(
                jnp.concatenate(
                    tuple(
                        row_block._materialize()
                        if row_index == column_index
                        else jnp.zeros(
                            (row_block.target.size, column_block.source.size),
                            dtype=dtype,
                        )
                        for column_index, column_block in enumerate(self.blocks)
                    ),
                    axis=1,
                )
            )
        return jnp.concatenate(tuple(rows), axis=0)

    def _assemble_diagonal(self, /) -> Array:
        return jnp.concatenate(
            tuple(_assemble_operator_diagonal(block) for block in self.blocks)
        )


class LowRankLinearOperator(AbstractLinearOperator):
    """Rectangular operator ``U Vᴴ`` with explicit rank factors."""

    left_factor: Array
    right_factor: Array

    def __init__(
        self,
        left_factor: ArrayLike,
        right_factor: ArrayLike,
        /,
        *,
        source: AbstractVectorSpace | None = None,
        target: AbstractVectorSpace | None = None,
        exact_rank: bool = False,
        operator_id: str | None = None,
    ) -> None:
        left_, right_ = jnp.asarray(left_factor), jnp.asarray(right_factor)
        if left_.ndim != 2 or right_.ndim != 2 or left_.shape[1] != right_.shape[1]:
            raise ValueError("factors must have shapes (m, r) and (n, r).")
        dtype = inexact_result_type(left_, right_)
        left_, right_ = left_.astype(dtype), right_.astype(dtype)
        target_ = _space(left_.shape[0], dtype, target)
        source_ = _space(right_.shape[0], dtype, source)
        rank = left_.shape[1] if exact_rank else None
        self.source = source_
        self.target = target_
        self.left_factor = left_
        self.right_factor = right_
        self.properties = OperatorProperties(
            rank=rank,
            evidence={"rank": "asserted"} if rank is not None else {},
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=source_.compatible(target_),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {"kind": "low-rank", "source": source_.space_id, "target": target_.space_id},
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        x = self.source.flatten(vector)
        return self.target.unflatten(
            self.left_factor @ (jnp.conj(self.right_factor.T) @ x)
        )

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        y = self.target.flatten(vector)
        return self.source.unflatten(
            jnp.conj(self.right_factor) @ (self.left_factor.T @ y)
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        return self.left_factor @ jnp.conj(self.right_factor.T)

    def _assemble_diagonal(self, /) -> Array:
        return jnp.sum(
            self.left_factor * jnp.conj(self.right_factor),
            axis=1,
        )


class SymmetricLowRankLinearOperator(AbstractLinearOperator):
    """Self-adjoint low-rank operator ``U diag(weights) Uᴴ``."""

    factor: Array
    weights: Array

    def __init__(
        self,
        factor: ArrayLike,
        /,
        *,
        weights: ArrayLike | None = None,
        space: AbstractVectorSpace | None = None,
        positive_semidefinite: bool = False,
        operator_id: str | None = None,
    ) -> None:
        factor_ = jnp.asarray(factor)
        if factor_.ndim != 2:
            raise ValueError("factor must have shape (n, r).")
        if not jnp.issubdtype(factor_.dtype, jnp.inexact):
            factor_ = factor_.astype("float64")
        weights_ = (
            jnp.ones((factor_.shape[1],), dtype=factor_.real.dtype)
            if weights is None
            else jnp.asarray(weights, dtype=factor_.real.dtype)
        )
        if weights_.shape != (factor_.shape[1],):
            raise ValueError("weights must have one entry per factor column.")
        factor_ = eqx.error_if(
            factor_,
            jnp.any(~jnp.isfinite(factor_)),
            "factor entries must be finite.",
        )
        invalid_weights = ~jnp.isfinite(weights_)
        if positive_semidefinite:
            invalid_weights = invalid_weights | (weights_ < 0.0)
        weights_ = eqx.error_if(
            weights_,
            jnp.any(invalid_weights),
            "weights must be finite and satisfy the declared semidefiniteness.",
        )
        space_ = _space(factor_.shape[0], factor_.dtype, space)
        self_adjoint = _has_euclidean_pairing(space_)
        if positive_semidefinite and not self_adjoint:
            raise ValueError(
                "positive_semidefinite requires a Euclidean pairing for SymmetricLowRankLinearOperator."
            )
        rank = None
        self.source = space_
        self.target = space_
        self.factor = factor_
        self.weights = weights_
        self.properties = OperatorProperties(
            self_adjoint=self_adjoint,
            positive_semidefinite=positive_semidefinite,
            rank=rank,
            evidence=_construction_evidence(
                self_adjoint=self_adjoint,
                positive_semidefinite=positive_semidefinite,
                rank=rank,
            ),
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id, {"kind": "symmetric-low-rank", "space": space_.space_id}
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        x = self.source.flatten(vector)
        weights = self.weights.astype(self.factor.dtype)
        return self.target.unflatten(
            self.factor @ (weights * (jnp.conj(self.factor.T) @ x))
        )

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        coordinates = self.target.flatten(vector)
        weights = self.weights.astype(self.factor.dtype)
        return self.source.unflatten(
            jnp.conj(self.factor) @ (weights * (self.factor.T @ coordinates))
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        weights = self.weights.astype(self.factor.dtype)
        return (self.factor * weights[None, :]) @ jnp.conj(self.factor.T)

    def _assemble_diagonal(self, /) -> Array:
        weights = self.weights.astype(self.factor.dtype)
        return jnp.sum(
            self.factor * jnp.conj(self.factor) * weights[None, :],
            axis=1,
        )


class TwoSidedScaledLinearOperator(AbstractLinearOperator):
    """Coordinate transform ``diag(left) A diag(right)`` without materialization."""

    operator: AbstractLinearOperator
    left_scale: Array
    right_scale: Array
    congruence: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operator: AbstractLinearOperator,
        left_scale: ArrayLike,
        right_scale: ArrayLike | None = None,
        /,
        *,
        congruence: bool = False,
        operator_id: str | None = None,
    ) -> None:
        if operator.batch_shape:
            raise ValueError(
                "Two-sided scaling currently requires an unbatched operator."
            )
        if congruence and right_scale is not None:
            raise ValueError(
                "A congruence transform derives its right scale from the left."
            )
        if not congruence and right_scale is None:
            raise ValueError("A general two-sided transform requires right_scale.")
        left = jnp.asarray(left_scale)
        right = left if congruence else jnp.asarray(right_scale)
        dtype = _coordinate_dtype(operator.source)
        if _coordinate_dtype(operator.target) != dtype:
            raise TypeError("Source and target coordinate dtypes must match.")
        if congruence and (
            not operator.source.compatible(operator.target)
            or not _has_diagonal_pairing(operator.source)
            or np.issubdtype(dtype, np.complexfloating)
        ):
            raise ValueError(
                "Congruence scaling requires a real, diagonal-pairing endomorphism."
            )
        if left.shape != (operator.target.size,) or right.shape != (
            operator.source.size,
        ):
            raise ValueError("Scaling arrays must match target and source dimensions.")
        if np.dtype(left.dtype) != dtype or np.dtype(right.dtype) != dtype:
            raise TypeError("Scaling dtype must match the operator coordinate dtype.")
        coefficients = jnp.concatenate((left, right))
        coefficients = eqx.error_if(
            coefficients,
            jnp.any(~jnp.isfinite(coefficients)) | jnp.any(coefficients == 0),
            "Two-sided scaling coefficients must be finite and nonzero.",
        )
        left = coefficients[: operator.target.size]
        right = coefficients[operator.target.size :]
        preserves_diagonal = operator.source.compatible(
            operator.target
        ) and operator.properties.certifies("diagonal")
        preserves_triangular = operator.source.compatible(
            operator.target
        ) and operator.properties.certifies("triangular")
        preserves_blocks = operator.properties.certifies("block_diagonal")
        rank = operator.properties.rank if operator.properties.certifies("rank") else None
        self_adjoint = congruence and operator.properties.certifies("self_adjoint")
        positive_definite = congruence and operator.properties.certifies(
            "positive_definite"
        )
        positive_semidefinite = congruence and operator.properties.certifies(
            "positive_semidefinite"
        )
        claims = {
            "diagonal": preserves_diagonal,
            "triangular": preserves_triangular,
            "self_adjoint": self_adjoint,
            "positive_definite": positive_definite,
            "positive_semidefinite": positive_semidefinite,
            "block_diagonal": preserves_blocks,
            "rank": rank,
        }
        self.operator = operator
        self.left_scale = left
        self.right_scale = right
        self.congruence = bool(congruence)
        self.source = operator.source
        self.target = operator.target
        self.properties = OperatorProperties(
            diagonal=preserves_diagonal,
            triangular=preserves_triangular,
            self_adjoint=self_adjoint,
            positive_definite=positive_definite,
            positive_semidefinite=positive_semidefinite,
            block_diagonal=preserves_blocks,
            rank=rank,
            evidence={
                name: "transformed"
                for name, value in claims.items()
                if value is not False and value is not None
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=operator.capabilities.transpose,
            adjoint=operator.capabilities.adjoint,
            materialize=operator.capabilities.materialize,
            diagonal_assembly=(
                operator.source.compatible(operator.target)
                and operator.capabilities.diagonal_assembly
            ),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "two-sided-scaled",
                "operator": operator.operator_id,
                "source": operator.source.space_id,
                "target": operator.target.space_id,
                "congruence": self.congruence,
            },
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        coordinates = self.source.flatten(vector)
        scaled = self.source.unflatten(self.right_scale * coordinates)
        result = self.target.flatten(self.operator.mv(scaled))
        return self.target.unflatten(self.left_scale * result)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        coordinates = self.target.flatten(vector)
        scaled = self.target.unflatten(self.left_scale * coordinates)
        result = self.source.flatten(self.operator.transpose_mv(scaled))
        return self.source.unflatten(self.right_scale * result)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        coordinates = self.target.flatten(vector)
        scaled = self.target.unflatten(jnp.conj(self.left_scale) * coordinates)
        result = self.source.flatten(self.operator.adjoint_mv(scaled))
        return self.source.unflatten(jnp.conj(self.right_scale) * result)

    def _materialize(self, /) -> Array:
        return (
            self.left_scale[:, None]
            * self.operator._materialize()
            * self.right_scale[None, :]
        )

    def _assemble_diagonal(self, /) -> Array:
        diagonal = _assemble_operator_diagonal(self.operator)
        return self.left_scale * diagonal * self.right_scale


class BasePlusLowRankLinearOperator(AbstractLinearOperator):
    """Endomorphism ``B + U C Vᴴ`` with an arbitrary reusable base operator."""

    base: AbstractLinearOperator
    left_factor: Array
    core: Array
    right_factor: Array

    @checked
    def __init__(
        self,
        base: AbstractLinearOperator,
        left_factor: ArrayLike,
        right_factor: ArrayLike | None = None,
        core: ArrayLike | None = None,
        /,
        *,
        properties: OperatorProperties | None = None,
        operator_id: str | None = None,
    ) -> None:
        if base.batch_shape or not base.source.compatible(base.target):
            raise ValueError(
                "BasePlusLowRankLinearOperator requires an unbatched endomorphism base."
            )
        left = jnp.asarray(left_factor)
        right = left if right_factor is None else jnp.asarray(right_factor)
        if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
            raise ValueError("Low-rank factors must have matching shape (n, rank).")
        if left.shape[1] < 1:
            raise ValueError("Low-rank factors must contain at least one column.")
        if left.shape[0] != base.source.size:
            raise ValueError("Low-rank factor rows must match the base dimension.")
        dtype = _coordinate_dtype(base.source)
        if np.dtype(left.dtype) != dtype or np.dtype(right.dtype) != dtype:
            raise TypeError("Low-rank factor dtype must match the base coordinate dtype.")
        rank = left.shape[1]
        core_ = jnp.eye(rank, dtype=dtype) if core is None else jnp.asarray(core)
        if core_.shape != (rank, rank) or np.dtype(core_.dtype) != dtype:
            raise ValueError(
                "Low-rank core must have shape (rank, rank) and coordinate dtype."
            )
        coefficients = jnp.concatenate(
            (left.reshape(-1), right.reshape(-1), core_.reshape(-1))
        )
        coefficients = eqx.error_if(
            coefficients,
            jnp.any(~jnp.isfinite(coefficients)),
            "Low-rank update coefficients must be finite.",
        )
        left_size = left.size
        right_size = right.size
        left = coefficients[:left_size].reshape(left.shape)
        right = coefficients[left_size : left_size + right_size].reshape(right.shape)
        core_ = coefficients[left_size + right_size :].reshape(core_.shape)
        properties_ = OperatorProperties() if properties is None else properties
        _validate_properties(properties_, base.source, base.target)
        self.base = base
        self.left_factor = left
        self.core = core_
        self.right_factor = right
        self.source = base.source
        self.target = base.target
        self.properties = properties_
        self.capabilities = OperatorCapabilities(
            transpose=base.capabilities.transpose,
            adjoint=base.capabilities.adjoint,
            materialize=base.capabilities.materialize,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "base-plus-low-rank",
                "base": base.operator_id,
                "space": base.source.space_id,
                "rank": rank,
            },
        )

    @property
    def rank(self) -> int:
        return self.left_factor.shape[1]

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        coordinates = self.source.flatten(vector)
        update = self.left_factor @ (
            self.core @ (jnp.conj(self.right_factor.T) @ coordinates)
        )
        base_value = self.target.flatten(self.base.mv(vector))
        return self.target.unflatten(base_value + update)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        coordinates = self.target.flatten(vector)
        update = jnp.conj(self.right_factor) @ (
            self.core.T @ (self.left_factor.T @ coordinates)
        )
        base_value = self.source.flatten(self.base.transpose_mv(vector))
        return self.source.unflatten(base_value + update)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        return self.base._materialize() + self.left_factor @ (
            self.core @ jnp.conj(self.right_factor.T)
        )


class DiagonalPlusLowRankLinearOperator(AbstractLinearOperator):
    """Structured endomorphism ``diag(d) + U Vᴴ`` supporting Woodbury solves."""

    diagonal: Array
    left_factor: Array
    right_factor: Array
    nonsingular_diagonal: bool = eqx.field(static=True)

    def __init__(
        self,
        diagonal: ArrayLike,
        left_factor: ArrayLike,
        right_factor: ArrayLike | None = None,
        /,
        *,
        space: AbstractVectorSpace | None = None,
        nonsingular_diagonal: bool = False,
        operator_id: str | None = None,
    ) -> None:
        diagonal_ = jnp.asarray(diagonal)
        left_ = jnp.asarray(left_factor)
        right_ = left_ if right_factor is None else jnp.asarray(right_factor)
        if diagonal_.ndim != 1 or left_.ndim != 2 or right_.shape != left_.shape:
            raise ValueError("Expected diagonal (n,) and factors (n, r).")
        if left_.shape[0] != diagonal_.size:
            raise ValueError("Factor rows must match diagonal length.")
        dtype = inexact_result_type(diagonal_, left_, right_)
        diagonal_, left_, right_ = (
            value.astype(dtype) for value in (diagonal_, left_, right_)
        )
        nonsingular = bool(nonsingular_diagonal)
        if nonsingular:
            diagonal_ = eqx.error_if(
                diagonal_,
                jnp.any(~jnp.isfinite(diagonal_) | (diagonal_ == 0)),
                "A certified nonsingular diagonal must be finite and nonzero.",
            )
        space_ = _space(diagonal_.size, dtype, space)
        self.source = space_
        self.target = space_
        self.diagonal = diagonal_
        self.left_factor = left_
        self.right_factor = right_
        self.nonsingular_diagonal = nonsingular
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "diagonal-plus-low-rank",
                "space": space_.space_id,
                "nonsingular_diagonal": nonsingular,
            },
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        x = self.source.flatten(vector)
        y = self.diagonal * x + self.left_factor @ (jnp.conj(self.right_factor.T) @ x)
        return self.target.unflatten(y)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        x = self.target.flatten(vector)
        y = self.diagonal * x + jnp.conj(self.right_factor) @ (self.left_factor.T @ x)
        return self.source.unflatten(y)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        return jnp.diag(self.diagonal) + self.left_factor @ jnp.conj(self.right_factor.T)

    def _assemble_diagonal(self, /) -> Array:
        update = jnp.sum(
            self.left_factor * jnp.conj(self.right_factor),
            axis=1,
        )
        return self.diagonal + update


class KroneckerLinearOperator(AbstractLinearOperator):
    """Kronecker product whose action contracts one factor axis at a time."""

    factors: tuple[AbstractLinearOperator, ...]
    source: TensorProductSpace  # ty: ignore[incompatible-mutable-override]
    target: TensorProductSpace  # ty: ignore[incompatible-mutable-override]

    def __init__(
        self,
        factors: Sequence[AbstractLinearOperator],
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        factors_ = tuple(factors)
        if not factors_ or any(factor.batch_shape for factor in factors_):
            raise ValueError("Kronecker factors must be nonempty and unbatched.")
        source = TensorProductSpace(tuple(factor.source for factor in factors_))
        target = TensorProductSpace(tuple(factor.target for factor in factors_))
        factor_ranks = tuple(factor.properties.rank for factor in factors_)
        rank = (
            prod(value for value in factor_ranks if value is not None)
            if all(value is not None for value in factor_ranks)
            else None
        )
        self.factors = factors_
        self.source = source
        self.target = target
        self.properties = OperatorProperties(
            rank=rank,
            evidence=_derived_rank_evidence(factors_, rank),
        )
        self.capabilities = OperatorCapabilities(
            transpose=all(factor.capabilities.transpose for factor in factors_),
            adjoint=all(factor.capabilities.adjoint for factor in factors_),
            materialize=all(factor.capabilities.materialize for factor in factors_),
            diagonal_assembly=(
                source.compatible(target)
                and all(factor.capabilities.diagonal_assembly for factor in factors_)
            ),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {"kind": "kronecker", "factors": [factor.operator_id for factor in factors_]},
        )

    def _apply(
        self, vector: Any, mode: Literal["forward", "transpose", "adjoint"]
    ) -> Array:
        value = (
            self.source.validate(vector)
            if mode == "forward"
            else self.target.validate(vector)
        )
        for axis, factor in enumerate(self.factors):
            value = _apply_factor_axis(value, factor, axis, mode)
        return value

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "forward")

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "transpose")

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        result = jnp.asarray([[1.0]], dtype=self.source.structure().dtype)
        for factor in self.factors:
            result = jnp.kron(result, factor._materialize())
        return result

    def _assemble_diagonal(self, /) -> Array:
        result = jnp.asarray([1.0], dtype=self.source.structure().dtype)
        for factor in self.factors:
            result = jnp.kron(result, _assemble_operator_diagonal(factor))
        return result


class EmbeddedTensorProductLinearOperator(AbstractLinearOperator):
    """Local operator embedded into selected factors of a tensor-product space."""

    local_operator: AbstractLinearOperator
    axes: tuple[int, ...] = eqx.field(static=True)
    source: TensorProductSpace  # ty: ignore[incompatible-mutable-override]
    target: TensorProductSpace  # ty: ignore[incompatible-mutable-override]

    @checked
    def __init__(
        self,
        local_operator: AbstractLinearOperator,
        ambient_space: TensorProductSpace,
        axes: Sequence[int],
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        if local_operator.batch_shape:
            raise ValueError("local_operator must be unbatched.")
        axes_ = tuple(axes)
        if not axes_:
            raise ValueError("axes must be nonempty.")
        if len(set(axes_)) != len(axes_):
            raise ValueError("axes must be unique.")
        if any(axis < 0 or axis >= len(ambient_space.factors) for axis in axes_):
            raise ValueError("axes entries must index ambient tensor factors.")
        local_size = prod(ambient_space.factors[axis].size for axis in axes_)
        if (
            local_operator.source.size != local_size
            or local_operator.target.size != local_size
        ):
            raise ValueError(
                "local_operator source and target sizes must match the selected factors."
            )
        ambient_dtype = _coordinate_dtype(ambient_space)
        if (
            _coordinate_dtype(local_operator.source) != ambient_dtype
            or _coordinate_dtype(local_operator.target) != ambient_dtype
        ):
            raise TypeError(
                "local_operator and ambient_space must share one coordinate dtype."
            )

        untouched_size = prod(
            factor.size
            for axis, factor in enumerate(ambient_space.factors)
            if axis not in axes_
        )
        properties = local_operator.properties
        certified_full_rank = properties.positive_definite and properties.certifies(
            "positive_definite"
        )
        local_rank = (
            local_size
            if properties.rank is None and certified_full_rank
            else properties.rank
        )
        rank = int(local_rank) * untouched_size if local_rank is not None else None
        euclidean = (
            all(_has_euclidean_pairing(factor) for factor in ambient_space.factors)
            and _has_euclidean_pairing(local_operator.source)
            and _has_euclidean_pairing(local_operator.target)
        )
        evidence: dict[str, PropertyEvidence] = {}
        for name in (
            "diagonal",
            "self_adjoint",
            "positive_semidefinite",
            "positive_definite",
        ):
            if euclidean and properties.certifies(name):
                evidence[name] = "transformed"
        if rank is not None and (properties.certifies("rank") or certified_full_rank):
            evidence["rank"] = "transformed"

        self.local_operator = local_operator
        self.axes = axes_
        self.source = ambient_space
        self.target = ambient_space
        self.properties = OperatorProperties(
            diagonal=bool(euclidean and properties.diagonal),
            self_adjoint=bool(euclidean and properties.self_adjoint),
            positive_semidefinite=bool(euclidean and properties.positive_semidefinite),
            positive_definite=bool(euclidean and properties.positive_definite),
            rank=rank,
            evidence=evidence,
        )
        self.capabilities = OperatorCapabilities(
            transpose=local_operator.capabilities.transpose,
            adjoint=local_operator.capabilities.adjoint,
            materialize=local_operator.capabilities.materialize,
            diagonal_assembly=(
                local_operator.capabilities.diagonal_assembly and euclidean
            ),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "embedded-tensor-product",
                "ambient_space": ambient_space.space_id,
                "local_operator": local_operator.operator_id,
                "axes": list(axes_),
            },
        )

    def _apply(
        self,
        vector: Any,
        mode: Literal["forward", "transpose", "adjoint"],
        /,
    ) -> Array:
        value = (
            self.source.validate(vector)
            if mode == "forward"
            else self.target.validate(vector)
        )
        if mode == "forward":
            input_space = self.local_operator.source
            output_space = self.local_operator.target
            action = self.local_operator.mv
        elif mode == "transpose":
            input_space = self.local_operator.target
            output_space = self.local_operator.source
            action = self.local_operator.transpose_mv
        else:
            input_space = self.local_operator.target
            output_space = self.local_operator.source
            action = self.local_operator.adjoint_mv

        untouched = tuple(axis for axis in range(value.ndim) if axis not in self.axes)
        permutation = self.axes + untouched
        inverse_permutation = tuple(np.argsort(np.asarray(permutation)))
        selected_shape = tuple(value.shape[axis] for axis in self.axes)
        trailing_shape = tuple(value.shape[axis] for axis in untouched)
        moved = jnp.transpose(value, permutation)
        columns = moved.reshape((input_space.size, -1)).T

        def apply_column(coordinates: Array) -> Array:
            local_vector = input_space.unflatten(coordinates)
            return output_space.flatten(action(local_vector))

        applied = jax.vmap(apply_column)(columns).T
        restored = applied.reshape(selected_shape + trailing_shape)
        return jnp.transpose(restored, inverse_permutation)

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "forward")

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "transpose")

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "adjoint")

    def _materialize(self, /) -> Array:
        coordinate_dtype = _coordinate_dtype(self.source)
        basis = jnp.eye(self.source.size, dtype=coordinate_dtype)

        def apply_column(coordinates: Array) -> Array:
            vector = self.source.unflatten(coordinates)
            return self.target.flatten(self.mv(vector))

        return jax.vmap(apply_column, in_axes=1, out_axes=1)(basis)

    def _assemble_diagonal(self, /) -> Array:
        diagonal = _assemble_operator_diagonal(self.local_operator)
        local_shape = tuple(self.source.factors[axis].size for axis in self.axes)
        untouched = tuple(
            axis for axis in range(len(self.source.factors)) if axis not in self.axes
        )
        trailing_shape = tuple(self.source.factors[axis].size for axis in untouched)
        broadcast = jnp.broadcast_to(
            diagonal.reshape(local_shape + (1,) * len(untouched)),
            local_shape + trailing_shape,
        )
        permutation = self.axes + untouched
        inverse_permutation = tuple(np.argsort(np.asarray(permutation)))
        return jnp.transpose(broadcast, inverse_permutation).reshape((-1,))


class KroneckerSumLinearOperator(AbstractLinearOperator):
    """Kronecker sum of square factors without materializing the full matrix."""

    factors: tuple[AbstractLinearOperator, ...]
    source: TensorProductSpace  # ty: ignore[incompatible-mutable-override]
    target: TensorProductSpace  # ty: ignore[incompatible-mutable-override]

    def __init__(
        self,
        factors: Sequence[AbstractLinearOperator],
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        factors_ = tuple(factors)
        if not factors_ or any(
            factor.batch_shape or not factor.source.compatible(factor.target)
            for factor in factors_
        ):
            raise ValueError("Kronecker-sum factors must be square and unbatched.")
        space = TensorProductSpace(tuple(factor.source for factor in factors_))
        self.factors = factors_
        self.source = space
        self.target = space
        diagonal = all(factor.properties.diagonal for factor in factors_)
        self_adjoint = all(factor.properties.self_adjoint for factor in factors_)
        positive_semidefinite = all(
            factor.properties.positive_semidefinite for factor in factors_
        )
        positive_definite = positive_semidefinite and any(
            factor.properties.positive_definite for factor in factors_
        )
        certified_positive = (
            positive_definite
            and all(
                factor.properties.certifies("positive_semidefinite")
                for factor in factors_
            )
            and any(
                factor.properties.certifies("positive_definite") for factor in factors_
            )
        )
        rank = space.size if certified_positive else None
        evidence: dict[str, PropertyEvidence] = {}
        if diagonal and all(
            factor.properties.certifies("diagonal") for factor in factors_
        ):
            evidence["diagonal"] = "transformed"
        if self_adjoint and all(
            factor.properties.certifies("self_adjoint") for factor in factors_
        ):
            evidence["self_adjoint"] = "transformed"
        if positive_semidefinite and all(
            factor.properties.certifies("positive_semidefinite") for factor in factors_
        ):
            evidence["positive_semidefinite"] = "transformed"
        if certified_positive:
            evidence["positive_definite"] = "transformed"
            evidence["rank"] = "transformed"
        self.properties = OperatorProperties(
            diagonal=diagonal,
            self_adjoint=self_adjoint,
            positive_semidefinite=positive_semidefinite,
            positive_definite=positive_definite,
            rank=rank,
            evidence=evidence,
        )
        self.capabilities = OperatorCapabilities(
            transpose=all(factor.capabilities.transpose for factor in factors_),
            adjoint=all(factor.capabilities.adjoint for factor in factors_),
            materialize=all(factor.capabilities.materialize for factor in factors_),
            diagonal_assembly=all(
                factor.capabilities.diagonal_assembly for factor in factors_
            ),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "kronecker-sum",
                "factors": [factor.operator_id for factor in factors_],
            },
        )

    def _apply(
        self, vector: Any, mode: Literal["forward", "transpose", "adjoint"]
    ) -> Array:
        value = self.source.validate(vector)
        output = jnp.zeros_like(value)
        for axis, factor in enumerate(self.factors):
            output = output + _apply_factor_axis(value, factor, axis, mode)
        return output

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "forward")

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self._apply(vector, "transpose")

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        sizes = tuple(factor.source.size for factor in self.factors)
        dtype = self.source.structure().dtype
        result = jnp.zeros((self.source.size, self.source.size), dtype=dtype)
        for index, factor in enumerate(self.factors):
            term = jnp.asarray([[1.0]], dtype=dtype)
            for axis, size in enumerate(sizes):
                matrix = (
                    factor._materialize() if axis == index else jnp.eye(size, dtype=dtype)
                )
                term = jnp.kron(term, matrix)
            result = result + term
        return result

    def _assemble_diagonal(self, /) -> Array:
        sizes = tuple(factor.source.size for factor in self.factors)
        result = jnp.zeros(sizes, dtype=self.source.structure().dtype)
        for axis, factor in enumerate(self.factors):
            shape = [1] * len(sizes)
            shape[axis] = sizes[axis]
            result = result + _assemble_operator_diagonal(factor).reshape(tuple(shape))
        return result.reshape((-1,))


def _diagonal_factor(operator: AbstractLinearOperator, /) -> Array | None:
    """Coordinate diagonal of a diagonal-structured factor, or ``None``."""
    if isinstance(operator, DiagonalLinearOperator) and not operator.batch_shape:
        return operator.diagonal.reshape((-1,))
    if isinstance(operator, IdentityLinearOperator):
        return jnp.ones((operator.source.size,), dtype=_coordinate_dtype(operator.source))
    if isinstance(operator, ScaledLinearOperator) and not operator.batch_shape:
        inner = _diagonal_factor(operator.operator)
        return None if inner is None else operator.scalar * inner
    return None


def _weighted_row_squares(
    operator: AbstractLinearOperator,
    column_weights: Array,
    storage_plan: _SparseStoragePlan | None,
    /,
) -> Array | None:
    """``r_i = sum_j |a_ij|^2 w_j`` from exact entries, or ``None`` when unknown.

    Explicit dense and native sparse operators supply their entries directly;
    diagonal factors of compositions and scalings rescale rows or columns.
    Nothing is materialized and no product operator is formed. ``storage_plan``
    is the host plan of the coordinate sparse factor, if any.
    """
    if operator.batch_shape:
        return None
    diagonal = _diagonal_factor(operator)
    if diagonal is not None:
        return jnp.abs(diagonal) ** 2 * column_weights
    if isinstance(operator, DenseLinearOperator):
        return (jnp.abs(operator.matrix) ** 2) @ column_weights
    if isinstance(operator, AbstractSparseLinearOperator):
        from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap

        storage = (
            storage_plan.apply(operator.coefficients, relation=operator.relation)
            if storage_plan is not None
            and isinstance(operator, (SparseCoordinateOperator, SparseLinearMap))
            else operator.sparse_storage()
        )
        rows = storage.shape[0]
        row_ids = (
            jnp.searchsorted(
                storage.indptr,
                jnp.arange(storage.nnz, dtype=storage.indptr.dtype),
                side="right",
            )
            - 1
        )
        return jax.ops.segment_sum(
            jnp.abs(storage.values) ** 2 * column_weights[storage.indices],
            row_ids,
            num_segments=rows,
        )
    if isinstance(operator, ScaledLinearOperator):
        inner = _weighted_row_squares(operator.operator, column_weights, storage_plan)
        return None if inner is None else jnp.abs(operator.scalar) ** 2 * inner
    if isinstance(operator, TwoSidedScaledLinearOperator):
        inner = _weighted_row_squares(
            operator.operator,
            jnp.abs(operator.right_scale) ** 2 * column_weights,
            storage_plan,
        )
        return None if inner is None else jnp.abs(operator.left_scale) ** 2 * inner
    if isinstance(operator, ComposedLinearOperator):
        left = _diagonal_factor(operator.left)
        if left is not None:
            inner = _weighted_row_squares(operator.right, column_weights, storage_plan)
            return None if inner is None else jnp.abs(left) ** 2 * inner
        right = _diagonal_factor(operator.right)
        if right is not None:
            return _weighted_row_squares(
                operator.left, jnp.abs(right) ** 2 * column_weights, storage_plan
            )
    return None


def _row_squares_factor(
    operator: AbstractLinearOperator, /
) -> AbstractLinearOperator | None:
    """Explicit factor whose entries :func:`_weighted_row_squares` reads, or ``None``.

    Static structure walk; nothing is evaluated.
    """
    if operator.batch_shape:
        return None
    if isinstance(
        operator,
        (
            DiagonalLinearOperator,
            IdentityLinearOperator,
            DenseLinearOperator,
            AbstractSparseLinearOperator,
        ),
    ):
        return operator
    if isinstance(operator, (ScaledLinearOperator, TwoSidedScaledLinearOperator)):
        return _row_squares_factor(operator.operator)
    if isinstance(operator, ComposedLinearOperator):
        if _diagonal_structured(operator.left):
            return _row_squares_factor(operator.right)
        if _diagonal_structured(operator.right):
            return _row_squares_factor(operator.left)
    return None


def _row_squares_storage_plan(
    factor: AbstractLinearOperator, /
) -> _SparseStoragePlan | None:
    """Host canonical-storage plan of a coordinate sparse row-square factor.

    Diagonal assembly traces the operator, and canonical sparse storage needs
    concrete topology, so the plan is prepared before tracing. Traced topology
    and other factors carry no plan.
    """
    from ..sparse._linear import (
        _SparseStoragePlan,
        SparseCoordinateOperator,
        SparseLinearMap,
    )
    from ..sparse._relation import _relation_traced

    if not isinstance(factor, (SparseCoordinateOperator, SparseLinearMap)):
        return None
    if isinstance(factor, SparseCoordinateOperator) and factor._storage_plan is not None:
        return factor._storage_plan
    if _relation_traced(factor.relation):
        return None
    return _SparseStoragePlan(
        factor.relation,
        block_shape=factor.block_shape
        if isinstance(factor, SparseCoordinateOperator)
        else None,
    )


def _diagonal_structured(operator: AbstractLinearOperator, /) -> bool:
    if operator.batch_shape:
        return False
    if isinstance(operator, (DiagonalLinearOperator, IdentityLinearOperator)):
        return True
    return isinstance(operator, ScaledLinearOperator) and _diagonal_structured(
        operator.operator
    )


def _row_gram_properties(operator: AbstractLinearOperator, /) -> OperatorProperties:
    """Self-adjoint positive-semidefinite evidence of ``B B*`` in the target pairing.

    ``B B*`` is positive definite exactly when ``B`` has full row rank, which is
    claimed only from certified rank evidence of ``B``.
    """
    full_row_rank = (
        operator.properties.certifies("rank")
        and operator.properties.rank == operator.target.size
    )
    return OperatorProperties(
        self_adjoint=True,
        positive_semidefinite=True,
        positive_definite=full_row_rank,
        rank=operator.target.size if full_row_rank else None,
        evidence={
            "self_adjoint": "construction",
            "positive_semidefinite": "construction",
            **(
                {"positive_definite": "transformed", "rank": "transformed"}
                if full_row_rank
                else {}
            ),
        },
    )


class RowGramLinearOperator(AbstractLinearOperator):
    """Matrix-free row Gram endomorphism ``B B*`` of a rectangular operator.

    It acts on ``B.target`` with that space's pairing, in which ``B B*`` is
    self-adjoint and positive semidefinite by construction. The action is one
    adjoint and one forward action of ``B``; ``B B*`` is never formed. Its exact
    coordinate diagonal ``N_i sum_j |b_ij|^2 / M_j`` (source and target diagonal
    pairings ``M``, ``N``) is assembled from the entries of explicit, sparse, and
    diagonally scaled ``B`` without any product; the canonical storage of a
    sparse factor is planned from its concrete topology at construction.
    """

    operator: AbstractLinearOperator
    gram: ComposedLinearOperator
    _storage_plan: _SparseStoragePlan | None

    def __init__(
        self, operator: AbstractLinearOperator, /, *, operator_id: str | None = None
    ) -> None:
        if not isinstance(operator, AbstractLinearOperator):
            raise TypeError("operator must be an AbstractLinearOperator.")
        if operator.batch_shape:
            raise ValueError("A row Gram operator requires an unbatched operator.")
        if not operator.capabilities.adjoint:
            raise ValueError("A row Gram operator requires an explicit adjoint action.")
        gram = ComposedLinearOperator(operator, adjoint(operator))
        factor = _row_squares_factor(operator)
        diagonal_assembly = (
            _has_diagonal_pairing(operator.source)
            and _has_diagonal_pairing(operator.target)
            and factor is not None
        )
        self.operator = operator
        self.gram = gram
        self._storage_plan = (
            _row_squares_storage_plan(factor)
            if diagonal_assembly and factor is not None
            else None
        )
        self.source = operator.target
        self.target = operator.target
        self.properties = _row_gram_properties(operator)
        self.capabilities = OperatorCapabilities(
            transpose=gram.capabilities.transpose,
            adjoint=True,
            materialize=gram.capabilities.materialize,
            diagonal_assembly=diagonal_assembly,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id, {"kind": "row-gram", "operator": operator.operator_id}
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.gram.mv(vector)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.gram.transpose_mv(vector)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        # Self-adjoint in the target pairing: (B B*)* = B B*.
        return self.gram.mv(vector)

    def _materialize(self, /) -> Array:
        return self.gram._materialize()

    def _assemble_diagonal(self, /) -> Array:
        source_weights = jnp.real(_coordinate_pairing_weights(self.operator.source))
        target_weights = jnp.real(_coordinate_pairing_weights(self.operator.target))
        squares = _weighted_row_squares(
            self.operator, 1.0 / source_weights, self._storage_plan
        )
        if squares is None:
            raise LinearCapabilityError(
                "Row Gram diagonal assembly needs explicit or diagonally scaled entries."
            )
        dtype = _coordinate_dtype(self.source)
        return (target_weights * squares).astype(dtype)


StackAxis: TypeAlias = Literal["vertical", "horizontal"]


class StackedLinearOperator(AbstractLinearOperator):
    """Vertical or horizontal stack retaining explicit block-vector structure.

    A vertical stack ``[B_1; ...; B_k]`` represents stacked least-squares rows,
    e.g. the relaxed objective ``[sqrt(rho) D^-1 A S; I]``; its target is the
    ``BlockSpace`` of the block targets with their own pairings. A block whose rank
    certifies full column rank (vertical) or full row rank (horizontal) certifies
    the same full rank for the stack.
    """

    operators: tuple[AbstractLinearOperator, ...]
    axis: StackAxis = eqx.field(static=True)

    def __init__(
        self,
        operators: Sequence[AbstractLinearOperator],
        /,
        *,
        axis: StackAxis = "vertical",
        operator_id: str | None = None,
    ) -> None:
        operators_ = tuple(operators)
        if not operators_ or any(operator.batch_shape for operator in operators_):
            raise ValueError("Stacked operators must be nonempty and unbatched.")
        axis_ = parse(axis, StackAxis, "axis")
        match axis_:
            case "vertical":
                source = operators_[0].source
                if any(not source.compatible(operator.source) for operator in operators_):
                    raise ValueError(
                        "Vertical stack operators must share a source space."
                    )
                target = BlockSpace(tuple(operator.target for operator in operators_))
                full_rank = source.size
            case "horizontal":
                target = operators_[0].target
                if any(not target.compatible(operator.target) for operator in operators_):
                    raise ValueError(
                        "Horizontal stack operators must share a target space."
                    )
                source = BlockSpace(tuple(operator.source for operator in operators_))
                full_rank = target.size
            case _:
                assert_never(axis_)
        # Every vertical block shares the stack source (every horizontal block the
        # stack target), so one full-rank block bounds the stack rank from below.
        full_rank_certified = any(
            operator.properties.certifies("rank")
            and operator.properties.rank == full_rank
            for operator in operators_
        )
        self.operators = operators_
        self.axis = axis_
        self.source = source
        self.target = target
        self.properties = (
            OperatorProperties(rank=full_rank, evidence={"rank": "transformed"})
            if full_rank_certified
            else OperatorProperties()
        )
        self.capabilities = OperatorCapabilities(
            transpose=all(operator.capabilities.transpose for operator in operators_),
            adjoint=all(operator.capabilities.adjoint for operator in operators_),
            materialize=all(operator.capabilities.materialize for operator in operators_),
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "stacked",
                "axis": axis_,
                "operators": [o.operator_id for o in operators_],
            },
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if self.axis == "vertical":
            return tuple(operator.mv(vector) for operator in self.operators)
        values = self.source.validate(vector)
        images = tuple(
            operator.mv(value)
            for operator, value in zip(self.operators, values, strict=True)
        )
        result = images[0]
        for image in images[1:]:
            result = jax.tree.map(lambda left, right: left + right, result, image)
        return result

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if self.axis == "horizontal":
            return tuple(operator.transpose_mv(vector) for operator in self.operators)
        values = self.target.validate(vector)
        images = tuple(
            operator.transpose_mv(value)
            for operator, value in zip(self.operators, values, strict=True)
        )
        result = images[0]
        for image in images[1:]:
            result = jax.tree.map(lambda left, right: left + right, result, image)
        return result

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        matrices = tuple(operator._materialize() for operator in self.operators)
        return jnp.concatenate(matrices, axis=0 if self.axis == "vertical" else 1)


class SchurComplementLinearOperator(AbstractLinearOperator):
    """Matrix-free Schur complement ``D - C M B`` with a typed inverse action."""

    diagonal_block: AbstractLinearOperator = fixed_field()
    lower_block: AbstractLinearOperator = fixed_field()
    upper_block: AbstractLinearOperator = fixed_field()
    inverse_action: AbstractPreconditioner

    @checked
    def __init__(
        self,
        diagonal_block: AbstractLinearOperator,
        lower_block: AbstractLinearOperator,
        inverse_action: AbstractPreconditioner,
        upper_block: AbstractLinearOperator,
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        blocks = (diagonal_block, lower_block, upper_block)
        if any(not isinstance(block, AbstractLinearOperator) for block in blocks):
            raise TypeError("Schur complement blocks must be linear operators.")
        if any(block.batch_shape for block in blocks):
            raise ValueError("SchurComplementLinearOperator requires unbatched blocks.")
        _same(upper_block.target, lower_block.source)
        _same(diagonal_block.source, upper_block.source)
        _same(diagonal_block.target, lower_block.target)
        if not inverse_action.space.compatible(upper_block.target):
            raise ValueError(
                "inverse_action must act on the Schur complement pivot space."
            )
        if not inverse_action.properties.certifies(
            "linear"
        ) or not inverse_action.properties.certifies("stationary"):
            raise ValueError(
                "inverse_action must certify fixed linear, stationary semantics."
            )
        self.source = diagonal_block.source
        self.target = diagonal_block.target
        self.diagonal_block = diagonal_block
        self.lower_block = lower_block
        self.upper_block = upper_block
        self.inverse_action = inverse_action
        paired_off_diagonals = (
            isinstance(upper_block, AdjointLinearOperator)
            and upper_block.operator is lower_block
        ) or (
            isinstance(lower_block, AdjointLinearOperator)
            and lower_block.operator is upper_block
        )
        self_adjoint = (
            diagonal_block.properties.certifies("self_adjoint")
            and inverse_action.properties.certifies("self_adjoint")
            and paired_off_diagonals
        )
        self.properties = OperatorProperties(
            self_adjoint=self_adjoint,
            evidence={"self_adjoint": "transformed"} if self_adjoint else {},
        )
        self.capabilities = OperatorCapabilities(
            transpose=False, adjoint=False, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "schur-complement",
                "diagonal": diagonal_block.operator_id,
                "lower": lower_block.operator_id,
                "upper": upper_block.operator_id,
                "inverse_action": inverse_action.preconditioner_id,
            },
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        direct = self.diagonal_block.mv(vector)
        correction = self.lower_block.mv(
            self.inverse_action.apply(self.upper_block.mv(vector))
        )
        return jax.tree.map(lambda left, right: left - right, direct, correction)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        raise ValueError(
            "SchurComplementLinearOperator has no declared transpose action."
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        raise ValueError("SchurComplementLinearOperator has no declared adjoint action.")

    def _materialize(self, /) -> Array:
        raise ValueError("SchurComplementLinearOperator is intentionally matrix-free.")


def _is_structured_exact(operator: AbstractLinearOperator, /) -> bool:
    """Return whether the native structured backend can solve the operator exactly."""
    from ._bordered import _bordered_base
    from ._transform_operators import TransformDiagonalLinearOperator

    if _bordered_base(operator) is not None:
        return True
    if isinstance(operator, KroneckerSumLinearOperator):
        return all(
            factor.capabilities.materialize
            and factor.properties.certifies("self_adjoint")
            and _has_diagonal_pairing(factor.source)
            for factor in operator.factors
        )
    if isinstance(operator, KroneckerLinearOperator):
        return all(
            factor.source.size == factor.target.size
            and (isinstance(factor, DenseLinearOperator) or _is_structured_exact(factor))
            for factor in operator.factors
        )
    if isinstance(operator, LocalBlockDiagonalLinearOperator):
        return operator.input_block_size == operator.output_block_size
    if isinstance(operator, BandedLinearOperator):
        return True
    if isinstance(
        operator,
        (
            IdentityLinearOperator,
            DiagonalLinearOperator,
            PermutationLinearOperator,
            TriangularLinearOperator,
            TridiagonalLinearOperator,
            TreeLinearOperator,
            DiagonalPlusLowRankLinearOperator,
            TransformDiagonalLinearOperator,
        ),
    ):
        return not operator.batch_shape
    return isinstance(operator, BlockDiagonalLinearOperator) and all(
        block.source.size == block.target.size
        and (isinstance(block, DenseLinearOperator) or _is_structured_exact(block))
        for block in operator.blocks
    )


__all__ = [
    "BandedLinearOperator",
    "BasePlusLowRankLinearOperator",
    "BlockDiagonalLinearOperator",
    "DiagonalPlusLowRankLinearOperator",
    "KroneckerLinearOperator",
    "KroneckerSumLinearOperator",
    "LowRankLinearOperator",
    "LocalBlockDiagonalLinearOperator",
    "PermutationLinearOperator",
    "RowGramLinearOperator",
    "SchurComplementLinearOperator",
    "StackAxis",
    "StackedLinearOperator",
    "SymmetricLowRankLinearOperator",
    "TriangularLinearOperator",
    "TwoSidedScaledLinearOperator",
    "TridiagonalLinearOperator",
]
