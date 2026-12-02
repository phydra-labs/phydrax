#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Structural precision lowering for vector spaces and linear operators.

Lowering maps spaces and operators from a wider coordinate format to a format
that embeds cleanly in the parent format (``F_child <= F_parent``), preserving
sparse relations, storage plans, structured decompositions, and honest
mathematical properties without dense materialization or index copying.
Matrix-free or opaque operators fall back to :class:`CastLinearOperator`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, final, Literal, NoReturn, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import DTypeLike

import phydrax.axes as cx
from phydrax.typing import PyTree

from .._dtype_names import (
    accumulation_dtype_for,
    canonical_dtype,
    format_embeds,
    is_precision_dtype,
    precision_dtype_name,
    strictly_narrower,
)
from .._fingerprint import canonical_fingerprint
from ..typing import checked
from ._operators import (
    _array_value,
    _id,
    _validate_properties,
    AbstractLinearOperator,
    AdjointLinearOperator,
    BlockLinearOperator,
    ComposedLinearOperator,
    DenseLinearOperator,
    DiagonalLinearOperator,
    IdentityLinearOperator,
    ScaledLinearOperator,
    SumLinearOperator,
    TransposeLinearOperator,
)
from ._pairings import AbstractPairing, DiagonalPairing, EuclideanPairing
from ._properties import (
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
    PropertyEvidence,
)
from ._space_extensions import AxisArraySpace, TensorProductSpace
from ._spaces import (
    _coordinate_dtype,
    _has_euclidean_pairing,
    _space_metadata,
    AbstractVectorSpace,
    ArraySpace,
    BlockSpace,
    DualSpace,
    PyTreeSpace,
)
from ._structured_operators import (
    BandedLinearOperator,
    BlockDiagonalLinearOperator,
    DiagonalPlusLowRankLinearOperator,
    KroneckerLinearOperator,
    KroneckerSumLinearOperator,
    LocalBlockDiagonalLinearOperator,
    LowRankLinearOperator,
    PermutationLinearOperator,
    SymmetricLowRankLinearOperator,
    TriangularLinearOperator,
    TridiagonalLinearOperator,
    TwoSidedScaledLinearOperator,
)


LoweringKind: TypeAlias = Literal["identity", "native-lowered", "cast-wrapper"]


def _real_dtype(dtype: np.dtype, /) -> np.dtype:
    return np.dtype(jnp.finfo(dtype).dtype)


def _require_embeds(target_dtype: np.dtype, parent_dtype: np.dtype, /) -> None:
    if not is_precision_dtype(target_dtype):
        raise LinearCapabilityError(
            f"Unsupported target precision dtype {target_dtype.name!r}."
        )
    if not is_precision_dtype(parent_dtype):
        raise LinearCapabilityError(
            f"Unsupported parent precision dtype {parent_dtype.name!r}."
        )
    if not format_embeds(target_dtype, parent_dtype):
        raise LinearCapabilityError(
            f"Cannot lower from coordinate dtype {parent_dtype} to {target_dtype}: "
            "target precision does not embed in parent precision."
        )


def _properties_payload(properties: OperatorProperties, /) -> dict[str, object]:
    return {
        "diagonal": properties.diagonal,
        "triangular": properties.triangular,
        "self_adjoint": properties.self_adjoint,
        "positive_definite": properties.positive_definite,
        "positive_semidefinite": properties.positive_semidefinite,
        "block_diagonal": properties.block_diagonal,
        "rank": properties.rank,
        "evidence": properties.evidence,
    }


def _preserves_self_adjoint(operator: AbstractLinearOperator, /) -> bool:
    return operator.properties.diagonal or _has_euclidean_pairing(operator.source)


def _cast_tree(value: PyTree[Any], dtype: np.dtype, /) -> PyTree[Array]:
    return jax.tree.map(lambda leaf: jnp.asarray(leaf).astype(dtype), value)


def _custom_space_id(
    space: AbstractVectorSpace,
    default_payload: dict[str, Any],
    target_dtype: np.dtype,
    /,
) -> str | None:
    if space.space_id == canonical_fingerprint(default_payload):
        return None
    return canonical_fingerprint(
        {
            "kind": "lowered-space",
            "space": space.space_id,
            "dtype": precision_dtype_name(target_dtype),
        }
    )


def _lower_pairing(
    pairing: AbstractPairing,
    target_dtype: np.dtype,
    target_real_dtype: np.dtype,
    /,
) -> AbstractPairing:
    if isinstance(pairing, EuclideanPairing):
        return pairing
    if isinstance(pairing, DiagonalPairing):
        weights = jax.tree.map(
            lambda leaf: leaf.astype(
                target_dtype if jnp.iscomplexobj(leaf) else target_real_dtype
            ),
            pairing.weights,
        )
        return DiagonalPairing(weights)
    raise LinearCapabilityError(
        f"Cannot structurally lower vector-space pairing {type(pairing).__name__}; "
        "supported pairings are EuclideanPairing and DiagonalPairing."
    )


@checked
def lower_space(
    space: AbstractVectorSpace,
    dtype: DTypeLike,
    /,
) -> AbstractVectorSpace:
    """Lower a supported vector space to an embedded coordinate precision."""
    coord_dtype = _coordinate_dtype(space)
    target_dtype = canonical_dtype(dtype)
    _require_embeds(target_dtype, coord_dtype)
    if target_dtype == coord_dtype:
        return space

    target_real_dtype = _real_dtype(target_dtype)
    if type(space) is ArraySpace:
        pairing = _lower_pairing(space.pairing, target_dtype, target_real_dtype)
        space_id = _custom_space_id(
            space,
            {
                "kind": "array-space",
                "shape": list(space.shape),
                "dtype": space.dtype.str,
                "pairing": space.pairing.pairing_id,
            },
            target_dtype,
        )
        return ArraySpace(
            space.shape,
            dtype=target_dtype,
            pairing=pairing,
            space_id=space_id,
        )
    if type(space) is PyTreeSpace:
        pairing = _lower_pairing(space.pairing, target_dtype, target_real_dtype)
        structure = jax.tree.map(
            lambda spec: jax.ShapeDtypeStruct(spec.shape, target_dtype),
            space.structure(),
        )
        space_id = _custom_space_id(
            space,
            {
                "kind": "pytree-space",
                "structure": _space_metadata(space.structure()),
                "treedef": str(space.treedef),
                "pairing": space.pairing.pairing_id,
            },
            target_dtype,
        )
        return PyTreeSpace(structure, pairing=pairing, space_id=space_id)
    if type(space) is BlockSpace:
        blocks = tuple(lower_space(block, target_dtype) for block in space.spaces)
        space_id = _custom_space_id(
            space,
            {
                "kind": "block-space",
                "blocks": [
                    {"name": name, "space": block.space_id}
                    for name, block in zip(space.names, space.spaces, strict=True)
                ],
            },
            target_dtype,
        )
        return BlockSpace(blocks, names=space.names, space_id=space_id)
    if type(space) is AxisArraySpace:
        template = cx.AxisArray.tree_unflatten(
            space.layout,
            (jax.ShapeDtypeStruct(space.shape, target_dtype),),
        )
        space_id = _custom_space_id(
            space,
            {
                "kind": "axis-array-space",
                "delegate": space.delegate.space_id,
                "layout": repr(space.layout),
                "shape": list(space.shape),
            },
            target_dtype,
        )
        return AxisArraySpace(template, space_id=space_id)
    if type(space) is TensorProductSpace:
        factors = tuple(lower_space(factor, target_dtype) for factor in space.factors)
        space_id = _custom_space_id(
            space,
            {
                "kind": "tensor-product-space",
                "factors": [factor.space_id for factor in space.factors],
            },
            target_dtype,
        )
        return TensorProductSpace(factors, space_id=space_id)
    if type(space) is DualSpace:
        primal = lower_space(space.primal, target_dtype)
        space_id = _custom_space_id(
            space,
            {"kind": "dual-space", "primal": space.primal.space_id},
            target_dtype,
        )
        return DualSpace(primal, space_id=space_id)
    raise LinearCapabilityError(
        f"Cannot structurally lower vector space {type(space).__name__} to {target_dtype}."
    )


def _lower_array_space(space: ArraySpace, target_dtype: np.dtype, /) -> ArraySpace:
    lowered = lower_space(space, target_dtype)
    if not isinstance(lowered, ArraySpace):
        raise LinearCapabilityError(
            f"Expected ArraySpace after lowering; got {type(lowered).__name__}."
        )
    return lowered


def _lower_block_space(space: BlockSpace, target_dtype: np.dtype, /) -> BlockSpace:
    lowered = lower_space(space, target_dtype)
    if not isinstance(lowered, BlockSpace):
        raise LinearCapabilityError(
            f"Expected BlockSpace after lowering; got {type(lowered).__name__}."
        )
    return lowered


def _lowered_properties(
    properties: OperatorProperties,
    *,
    narrowing: bool,
    preserve_definite: bool,
    preserve_self_adjoint: bool,
) -> OperatorProperties:
    if not narrowing:
        return properties
    diagonal = properties.diagonal
    triangular = properties.triangular
    block_diagonal = properties.block_diagonal
    self_adjoint = properties.self_adjoint and preserve_self_adjoint
    keep_definite = preserve_definite and self_adjoint
    positive_definite = properties.positive_definite if keep_definite else False
    positive_semidefinite = properties.positive_semidefinite if keep_definite else False
    rank = properties.rank if preserve_definite else None
    claims: dict[str, bool | int | None] = {
        "diagonal": diagonal,
        "triangular": triangular,
        "self_adjoint": self_adjoint,
        "positive_definite": positive_definite,
        "positive_semidefinite": positive_semidefinite,
        "block_diagonal": block_diagonal,
        "rank": rank,
    }
    evidence: dict[str, PropertyEvidence] = {
        name: "transformed"
        for name, claimed in claims.items()
        if claimed is not False
        and claimed is not None
        and properties.evidence_for(name) != "unknown"
    }
    return OperatorProperties(
        diagonal=diagonal,
        triangular=triangular,
        self_adjoint=self_adjoint,
        positive_definite=positive_definite,
        positive_semidefinite=positive_semidefinite,
        block_diagonal=block_diagonal,
        rank=rank,
        evidence=evidence,
    )


def _combine_kinds(kinds: Sequence[LoweringKind], /) -> LoweringKind:
    if any(kind == "cast-wrapper" for kind in kinds):
        return "cast-wrapper"
    return "native-lowered"


@final
class CastLinearOperator(AbstractLinearOperator):
    """Precision-casting adapter for operators without structural lowering.

    Inputs are promoted to the wrapped operator's coordinate dtype, acted upon
    in parent precision, and cast back to the lowered coordinate dtype.
    """

    operator: AbstractLinearOperator
    source_parent_dtype: np.dtype = eqx.field(static=True)
    target_parent_dtype: np.dtype = eqx.field(static=True)
    lowered_dtype: np.dtype = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operator: AbstractLinearOperator,
        dtype: DTypeLike,
        /,
        *,
        preserve_definite: bool = False,
        operator_id: str | None = None,
    ) -> None:
        if type(preserve_definite) is not bool:
            raise TypeError("preserve_definite must be a bool.")
        source_parent = _coordinate_dtype(operator.source)
        target_parent = _coordinate_dtype(operator.target)
        target_dtype = canonical_dtype(dtype)
        _require_embeds(target_dtype, source_parent)
        _require_embeds(target_dtype, target_parent)

        source = lower_space(operator.source, target_dtype)
        target = lower_space(operator.target, target_dtype)
        narrowing = strictly_narrower(target_dtype, source_parent) or strictly_narrower(
            target_dtype, target_parent
        )
        properties = _lowered_properties(
            operator.properties,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
            preserve_self_adjoint=_preserves_self_adjoint(operator),
        )
        _validate_properties(properties, source, target)

        self.operator = operator
        self.source_parent_dtype = source_parent
        self.target_parent_dtype = target_parent
        self.lowered_dtype = target_dtype
        self.source = source
        self.target = target
        self.properties = properties
        self.capabilities = OperatorCapabilities(
            transpose=operator.capabilities.transpose,
            adjoint=operator.capabilities.adjoint,
            materialize=False,
            diagonal_assembly=False,
        )
        self.batch_shape = operator.batch_shape
        self.operator_id = _id(
            operator_id,
            {
                "kind": "cast",
                "operator": operator.operator_id,
                "source": source.space_id,
                "target": target.space_id,
                "dtype": target_dtype.name,
                "properties": _properties_payload(properties),
            },
        )

    def _validate_input(
        self,
        space: AbstractVectorSpace,
        vector: PyTree[Any],
        /,
    ) -> PyTree[Array]:
        if self.batch_shape and isinstance(space, ArraySpace):
            return _array_value(space, self.batch_shape, vector, "vector")[0]
        return space.validate(vector)

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        validated = self._validate_input(self.source, vector)
        promoted = _cast_tree(validated, self.source_parent_dtype)
        return _cast_tree(self.operator.mv(promoted), self.lowered_dtype)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if not self.capabilities.transpose:
            raise LinearCapabilityError(
                "Wrapped operator does not declare transpose capability."
            )
        validated = self._validate_input(self.target, vector)
        promoted = _cast_tree(validated, self.target_parent_dtype)
        return _cast_tree(self.operator.transpose_mv(promoted), self.lowered_dtype)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if not self.capabilities.adjoint:
            raise LinearCapabilityError(
                "Wrapped operator does not declare adjoint capability."
            )
        validated = self._validate_input(self.target, vector)
        promoted = _cast_tree(validated, self.target_parent_dtype)
        return _cast_tree(self.operator.adjoint_mv(promoted), self.lowered_dtype)

    def _materialize(self, /) -> NoReturn:
        raise LinearCapabilityError(
            "CastLinearOperator does not support dense materialization."
        )


def _lower_sparse_operator(
    operator: AbstractLinearOperator,
    target_dtype: np.dtype,
    /,
    *,
    narrowing: bool,
    preserve_definite: bool,
) -> AbstractLinearOperator | None:
    from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap

    if isinstance(operator, SparseCoordinateOperator):
        source = lower_space(operator.source, target_dtype)
        target = lower_space(operator.target, target_dtype)
        properties = _lowered_properties(
            operator.properties,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
            preserve_self_adjoint=_preserves_self_adjoint(operator),
        )
        accum_dtype = canonical_dtype(accumulation_dtype_for(target_dtype))
        operator_id = canonical_fingerprint(
            {
                "kind": "lowered-sparse-coordinate",
                "operator": operator.operator_id,
                "source": source.space_id,
                "target": target.space_id,
                "dtype": target_dtype.name,
                "accumulation_dtype": accum_dtype.name,
                "properties": _properties_payload(properties),
            }
        )
        return operator.with_coefficients(
            operator.coefficients.astype(target_dtype),
            source=source,
            target=target,
            properties=properties,
            operator_id=operator_id,
            accumulation_dtype=accum_dtype,
        )
    if isinstance(operator, SparseLinearMap):
        properties = _lowered_properties(
            operator.properties,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
            preserve_self_adjoint=_preserves_self_adjoint(operator),
        )
        target_name = precision_dtype_name(target_dtype)
        accum_name = accumulation_dtype_for(target_dtype)
        if accum_name != target_name:
            if operator.batch_shape:
                # SparseLinearMap accumulates in its coefficient dtype; batched
                # sub-float32 maps fall back to CastLinearOperator rather than
                # silently accumulating in float16/bfloat16.
                return None
            source = lower_space(operator.source, target_dtype)
            target = lower_space(operator.target, target_dtype)
            accum_dtype = canonical_dtype(accum_name)
            operator_id = canonical_fingerprint(
                {
                    "kind": "lowered-sparse-map-coordinate",
                    "operator": operator.operator_id,
                    "source": source.space_id,
                    "target": target.space_id,
                    "dtype": target_dtype.name,
                    "accumulation_dtype": accum_dtype.name,
                    "properties": _properties_payload(properties),
                }
            )
            return SparseCoordinateOperator(
                operator.relation,
                operator.coefficients.astype(target_dtype),
                source=source,
                target=target,
                properties=properties,
                operator_id=operator_id,
                accumulation_dtype=accum_dtype,
            )
        operator_id = canonical_fingerprint(
            {
                "kind": "lowered-sparse-linear-map",
                "operator": operator.operator_id,
                "dtype": target_dtype.name,
                "properties": _properties_payload(properties),
            }
        )
        return SparseLinearMap(
            operator.relation,
            operator.coefficients.astype(target_dtype),
            properties=properties,
            operator_id=operator_id,
        )
    return None


def _lower_low_rank_operator(
    operator: AbstractLinearOperator,
    target_dtype: np.dtype,
    /,
    *,
    keep_definite: bool,
) -> tuple[AbstractLinearOperator, LoweringKind] | None:
    if isinstance(operator, LowRankLinearOperator):
        source = lower_space(operator.source, target_dtype)
        target = lower_space(operator.target, target_dtype)
        return (
            LowRankLinearOperator(
                operator.left_factor.astype(target_dtype),
                operator.right_factor.astype(target_dtype),
                source=source,
                target=target,
                exact_rank=(operator.properties.rank is not None) and keep_definite,
            ),
            "native-lowered",
        )
    if isinstance(operator, SymmetricLowRankLinearOperator):
        space = lower_space(operator.source, target_dtype)
        target_real_dtype = _real_dtype(target_dtype)
        return (
            SymmetricLowRankLinearOperator(
                operator.factor.astype(target_dtype),
                weights=operator.weights.astype(target_real_dtype),
                space=space,
                positive_semidefinite=(
                    operator.properties.positive_semidefinite and keep_definite
                ),
            ),
            "native-lowered",
        )
    if isinstance(operator, DiagonalPlusLowRankLinearOperator):
        space = lower_space(operator.source, target_dtype)
        return (
            DiagonalPlusLowRankLinearOperator(
                operator.diagonal.astype(target_dtype),
                operator.left_factor.astype(target_dtype),
                operator.right_factor.astype(target_dtype),
                space=space,
                nonsingular_diagonal=operator.nonsingular_diagonal and keep_definite,
            ),
            "native-lowered",
        )
    return None


def _lowered_operator_id(
    kind: str,
    operator: AbstractLinearOperator,
    source: AbstractVectorSpace,
    target: AbstractVectorSpace,
    target_dtype: np.dtype,
    properties: OperatorProperties,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": kind,
            "operator": operator.operator_id,
            "source": source.space_id,
            "target": target.space_id,
            "dtype": precision_dtype_name(target_dtype),
            "properties": _properties_payload(properties),
        }
    )


def _lower_structured_operator(
    operator: AbstractLinearOperator,
    target_dtype: np.dtype,
    /,
    *,
    narrowing: bool,
    preserve_definite: bool,
) -> tuple[AbstractLinearOperator, LoweringKind] | None:
    keep_definite = preserve_definite or not narrowing
    low_rank = _lower_low_rank_operator(
        operator,
        target_dtype,
        keep_definite=keep_definite,
    )
    if low_rank is not None:
        return low_rank
    if isinstance(operator, DiagonalLinearOperator):
        space = lower_space(operator.source, target_dtype)
        properties = _lowered_properties(
            operator.properties,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
            preserve_self_adjoint=_preserves_self_adjoint(operator),
        )
        return (
            DiagonalLinearOperator(
                operator.diagonal.astype(target_dtype),
                space=space,
                properties=properties,
                operator_id=_lowered_operator_id(
                    "lowered-diagonal",
                    operator,
                    space,
                    space,
                    target_dtype,
                    properties,
                ),
            ),
            "native-lowered",
        )
    if isinstance(operator, IdentityLinearOperator):
        return (
            IdentityLinearOperator(lower_space(operator.source, target_dtype)),
            "native-lowered",
        )
    if isinstance(operator, PermutationLinearOperator):
        space = lower_space(operator.source, target_dtype)
        return (
            PermutationLinearOperator(
                operator.permutation,
                space=space,
                dtype=target_dtype,
            ),
            "native-lowered",
        )
    if isinstance(operator, TriangularLinearOperator):
        space = lower_space(operator.source, target_dtype)
        return (
            TriangularLinearOperator(
                operator.matrix.astype(target_dtype),
                lower=operator.lower,
                unit_diagonal=operator.unit_diagonal,
                space=space,
            ),
            "native-lowered",
        )
    if isinstance(operator, TridiagonalLinearOperator):
        space = lower_space(operator.source, target_dtype)
        return (
            TridiagonalLinearOperator(
                operator.lower.astype(target_dtype),
                operator.diagonal.astype(target_dtype),
                operator.upper.astype(target_dtype),
                space=space,
            ),
            "native-lowered",
        )
    if isinstance(operator, BandedLinearOperator):
        space = lower_space(operator.source, target_dtype)
        return (
            BandedLinearOperator(
                operator.bands.astype(target_dtype),
                lower_bandwidth=operator.lower_bandwidth,
                upper_bandwidth=operator.upper_bandwidth,
                space=space,
            ),
            "native-lowered",
        )
    if isinstance(operator, LocalBlockDiagonalLinearOperator):
        source = _lower_array_space(operator.source, target_dtype)
        target = _lower_array_space(operator.target, target_dtype)
        properties = _lowered_properties(
            operator.properties,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
            preserve_self_adjoint=_preserves_self_adjoint(operator),
        )
        return (
            LocalBlockDiagonalLinearOperator(
                operator.blocks.astype(target_dtype),
                source=source,
                target=target,
                properties=properties,
                operator_id=_lowered_operator_id(
                    "lowered-local-block-diagonal",
                    operator,
                    source,
                    target,
                    target_dtype,
                    properties,
                ),
            ),
            "native-lowered",
        )
    if isinstance(operator, TwoSidedScaledLinearOperator):
        inner, kind = lower_operator_with_kind(
            operator.operator,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        left = operator.left_scale.astype(target_dtype)
        right = None if operator.congruence else operator.right_scale.astype(target_dtype)
        return (
            TwoSidedScaledLinearOperator(
                inner,
                left,
                right,
                congruence=operator.congruence,
            ),
            _combine_kinds((kind,)),
        )
    return None


def _lower_operator_sequence(
    operators: Sequence[AbstractLinearOperator],
    target_dtype: np.dtype,
    /,
    *,
    preserve_definite: bool,
) -> tuple[list[AbstractLinearOperator], LoweringKind]:
    lowered: list[AbstractLinearOperator] = []
    kinds: list[LoweringKind] = []
    for child in operators:
        lowered_child, child_kind = lower_operator_with_kind(
            child,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        lowered.append(lowered_child)
        kinds.append(child_kind)
    return lowered, _combine_kinds(kinds)


def _lower_block_operator(
    operator: BlockLinearOperator,
    target_dtype: np.dtype,
    /,
    *,
    narrowing: bool,
    preserve_definite: bool,
) -> tuple[BlockLinearOperator, LoweringKind]:
    source = _lower_block_space(operator.source, target_dtype)
    target = _lower_block_space(operator.target, target_dtype)
    kinds: list[LoweringKind] = []
    rows: list[tuple[AbstractLinearOperator | None, ...]] = []
    for row in operator.blocks:
        lowered_row: list[AbstractLinearOperator | None] = []
        for block in row:
            if block is None:
                lowered_row.append(None)
            else:
                lowered_block, block_kind = lower_operator_with_kind(
                    block,
                    target_dtype,
                    preserve_definite=preserve_definite,
                )
                lowered_row.append(lowered_block)
                kinds.append(block_kind)
        rows.append(tuple(lowered_row))
    properties = _lowered_properties(
        operator.properties,
        narrowing=narrowing,
        preserve_definite=preserve_definite,
        preserve_self_adjoint=_preserves_self_adjoint(operator),
    )
    return (
        BlockLinearOperator(
            rows,
            source=source,
            target=target,
            properties=properties,
            operator_id=_lowered_operator_id(
                "lowered-block",
                operator,
                source,
                target,
                target_dtype,
                properties,
            ),
        ),
        _combine_kinds(kinds),
    )


def _lower_composite_operator(
    operator: AbstractLinearOperator,
    target_dtype: np.dtype,
    /,
    *,
    narrowing: bool,
    preserve_definite: bool,
) -> tuple[AbstractLinearOperator, LoweringKind] | None:
    if isinstance(operator, ScaledLinearOperator):
        inner, kind = lower_operator_with_kind(
            operator.operator,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return (
            ScaledLinearOperator(inner, operator.scalar.astype(target_dtype)),
            _combine_kinds((kind,)),
        )
    if isinstance(operator, TransposeLinearOperator):
        inner, kind = lower_operator_with_kind(
            operator.operator,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return TransposeLinearOperator(inner), _combine_kinds((kind,))
    if isinstance(operator, AdjointLinearOperator):
        inner, kind = lower_operator_with_kind(
            operator.operator,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return AdjointLinearOperator(inner), _combine_kinds((kind,))
    if isinstance(operator, SumLinearOperator):
        left, left_kind = lower_operator_with_kind(
            operator.left,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        right, right_kind = lower_operator_with_kind(
            operator.right,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return SumLinearOperator(left, right), _combine_kinds((left_kind, right_kind))
    if isinstance(operator, ComposedLinearOperator):
        left, left_kind = lower_operator_with_kind(
            operator.left,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        right, right_kind = lower_operator_with_kind(
            operator.right,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return (
            ComposedLinearOperator(left, right),
            _combine_kinds((left_kind, right_kind)),
        )
    if isinstance(operator, BlockLinearOperator):
        return _lower_block_operator(
            operator,
            target_dtype,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
        )
    if isinstance(operator, BlockDiagonalLinearOperator):
        lowered_blocks, kind = _lower_operator_sequence(
            operator.blocks,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return BlockDiagonalLinearOperator(lowered_blocks), kind
    if isinstance(operator, KroneckerLinearOperator):
        lowered_factors, kind = _lower_operator_sequence(
            operator.factors,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return KroneckerLinearOperator(lowered_factors), kind
    if isinstance(operator, KroneckerSumLinearOperator):
        lowered_factors, kind = _lower_operator_sequence(
            operator.factors,
            target_dtype,
            preserve_definite=preserve_definite,
        )
        return KroneckerSumLinearOperator(lowered_factors), kind
    return None


def _unwrap_cast_operator(
    operator: CastLinearOperator,
    target_dtype: np.dtype,
    /,
    *,
    preserve_definite: bool,
) -> tuple[CastLinearOperator, LoweringKind]:
    inner: AbstractLinearOperator = operator.operator
    while isinstance(inner, CastLinearOperator):
        inner = inner.operator
    effective_preserve_definite = preserve_definite and (
        operator.properties.positive_definite
        or operator.properties.positive_semidefinite
        or operator.properties.rank is not None
    )
    return (
        CastLinearOperator(
            inner,
            target_dtype,
            preserve_definite=effective_preserve_definite,
        ),
        "cast-wrapper",
    )


@checked
def lower_operator_with_kind(
    operator: AbstractLinearOperator,
    dtype: DTypeLike,
    /,
    *,
    preserve_definite: bool = False,
) -> tuple[AbstractLinearOperator, LoweringKind]:
    """Lower ``operator`` to ``dtype`` and report the lowering strategy used."""
    from ..sparse._linear import SparseCoordinateOperator

    if type(preserve_definite) is not bool:
        raise TypeError("preserve_definite must be a bool.")

    source_dtype = _coordinate_dtype(operator.source)
    target_coord_dtype = _coordinate_dtype(operator.target)
    target_dtype = canonical_dtype(dtype)
    _require_embeds(target_dtype, source_dtype)
    _require_embeds(target_dtype, target_coord_dtype)
    coeff_dtype = (
        operator.coefficients.dtype
        if isinstance(operator, SparseCoordinateOperator)
        else None
    )
    if coeff_dtype is not None:
        _require_embeds(target_dtype, coeff_dtype)
    if target_dtype == source_dtype == target_coord_dtype and (
        coeff_dtype is None or coeff_dtype == target_dtype
    ):
        return operator, "identity"

    if isinstance(operator, CastLinearOperator):
        return _unwrap_cast_operator(
            operator, target_dtype, preserve_definite=preserve_definite
        )

    narrowing = (
        strictly_narrower(target_dtype, source_dtype)
        or strictly_narrower(target_dtype, target_coord_dtype)
        or (coeff_dtype is not None and strictly_narrower(target_dtype, coeff_dtype))
    )
    if isinstance(operator, DenseLinearOperator):
        source = lower_space(operator.source, target_dtype)
        target = lower_space(operator.target, target_dtype)
        properties = _lowered_properties(
            operator.properties,
            narrowing=narrowing,
            preserve_definite=preserve_definite,
            preserve_self_adjoint=_preserves_self_adjoint(operator),
        )
        return (
            DenseLinearOperator(
                operator.matrix.astype(target_dtype),
                source=source,
                target=target,
                properties=properties,
                operator_id=_lowered_operator_id(
                    "lowered-dense",
                    operator,
                    source,
                    target,
                    target_dtype,
                    properties,
                ),
            ),
            "native-lowered",
        )

    sparse = _lower_sparse_operator(
        operator,
        target_dtype,
        narrowing=narrowing,
        preserve_definite=preserve_definite,
    )
    if sparse is not None:
        return sparse, "native-lowered"

    structured = _lower_structured_operator(
        operator,
        target_dtype,
        narrowing=narrowing,
        preserve_definite=preserve_definite,
    )
    if structured is not None:
        return structured

    composite = _lower_composite_operator(
        operator,
        target_dtype,
        narrowing=narrowing,
        preserve_definite=preserve_definite,
    )
    if composite is not None:
        return composite

    return (
        CastLinearOperator(
            operator,
            target_dtype,
            preserve_definite=preserve_definite,
        ),
        "cast-wrapper",
    )


def lower_operator(
    operator: AbstractLinearOperator,
    dtype: DTypeLike,
    /,
    *,
    preserve_definite: bool = False,
) -> AbstractLinearOperator:
    """Lower ``operator`` to ``dtype`` structurally or via cast wrapper."""
    lowered, _ = lower_operator_with_kind(
        operator,
        dtype,
        preserve_definite=preserve_definite,
    )
    return lowered


__all__ = [
    "CastLinearOperator",
    "LoweringKind",
    "lower_operator",
    "lower_operator_with_kind",
    "lower_space",
]
