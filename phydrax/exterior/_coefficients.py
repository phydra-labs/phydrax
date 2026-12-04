#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .. import ein
from .._dtype_names import join_precision_dtype
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._validation import finite_real_scalar
from ..discretization._cell_complex import CubicalCellComplex
from ..discretization._topology import CellComplexTopology, EntitySet, OrientedIncidence
from ..graph._cochain import (
    _graph_edge_weight,
    GraphEdgeSemantics,
    GraphNodeMeasure,
)
from ..graph._ir import GraphIR
from ..linalg import (
    AbstractLinearOperator,
    AbstractVectorSpace,
    adjoint,
    ArraySpace,
    ComposedLinearOperator,
    DiagonalPairing,
    EuclideanPairing,
    hermitian_inverse_sqrt,
    hermitian_sqrt,
    HermitianSpectrum,
    IdentityLinearOperator,
    LinearSolvePolicy,
    LinearSystem,
    LocalBlockDiagonalLinearOperator,
    LocalBlockFactorization,
    OperatorCapabilities,
    OperatorPairing,
    OperatorProperties,
    prepare,
    prepare_local_block_factorization,
    ScaledLinearOperator,
    solve_local_blocks_detailed,
    StructuredDirect,
    SumLinearOperator,
)
from ..linalg._operators import _generic_adjoint
from ..linalg._spaces import (
    _coordinate_dtype,
    _coordinate_pairing_weights,
    _has_diagonal_pairing,
    _has_euclidean_pairing,
)
from ..sparse import EdgeRelation, route_reduce, SparseCoordinateOperator
from ..typing import Bool, checked, Dim, Float, parse, PyTree, Scalar


SheafNormalization: TypeAlias = Literal["none", "symmetric", "random_walk"]


class CurvatureDegreeDim(Dim):
    pass


def _apply_coordinates(operator: AbstractLinearOperator, values: ArrayLike, /) -> Array:
    coordinates = jnp.asarray(values, dtype=_coordinate_dtype(operator.source))
    return operator.target.flatten(operator.mv(operator.source.unflatten(coordinates)))


def _transport_blocks(
    topology: CellComplexTopology, transports: Sequence[ArrayLike], /
) -> tuple[Array, ...]:
    values = tuple(jnp.asarray(value) for value in transports)
    if len(values) != topology.dimension:
        raise ValueError("One transport array is required for each incidence degree.")
    blocks: list[Array] = []
    for incidence, value in zip(topology.incidences, values, strict=True):
        if value.shape == incidence.relation.route_shape:
            value = value[..., None, None]
        if (
            value.ndim != 3
            or value.shape[0] != incidence.relation.route_shape[0]
            or min(value.shape[1:]) < 1
        ):
            raise ValueError(
                "Transports must have shape (routes,) or (routes, target fiber, source fiber)."
            )
        if not jnp.issubdtype(value.dtype, jnp.inexact):
            value = value.astype(jnp.float64)
        value = eqx.error_if(
            value,
            jnp.any(incidence.relation.valid[:, None, None] & ~jnp.isfinite(value)),
            "Active coefficient transports must be finite.",
        )
        blocks.append(value)
    for lower, upper in zip(blocks[:-1], blocks[1:], strict=True):
        if lower.shape[1] != upper.shape[2]:
            raise ValueError(
                "Consecutive coefficient fibers must agree at their common degree."
            )
    return tuple(blocks)


def _curvature_routes(
    topology: CellComplexTopology, /
) -> tuple[tuple[Array, Array, EdgeRelation, EdgeRelation], ...]:
    plans: list[tuple[Array, Array, EdgeRelation, EdgeRelation]] = []
    for lower, upper in zip(
        topology.incidences[:-1], topology.incidences[1:], strict=True
    ):
        low_valid = np.asarray(lower.relation.valid)
        up_valid = np.asarray(upper.relation.valid)
        low_targets = np.asarray(lower.relation.target_indices)
        up_sources = np.asarray(upper.relation.source_indices)
        groups: dict[int, list[int]] = {}
        for index in np.flatnonzero(low_valid):
            groups.setdefault(int(low_targets[index]), []).append(int(index))
        left: list[int] = []
        right: list[int] = []
        for index in np.flatnonzero(up_valid):
            for low_index in groups.get(int(up_sources[index]), ()):
                left.append(low_index)
                right.append(int(index))
        left_host = np.asarray(left, dtype=np.int32)
        right_host = np.asarray(right, dtype=np.int32)
        endpoints = np.stack(
            (
                np.asarray(lower.relation.source_indices)[left_host],
                np.asarray(upper.relation.target_indices)[right_host],
            ),
            axis=1,
        )
        unique, inverse = np.unique(endpoints, axis=0, return_inverse=True)
        relation = EdgeRelation(
            unique[:, 0],
            unique[:, 1],
            source_size=lower.relation.source_size,
            target_size=upper.relation.target_size,
        )
        reduction = EdgeRelation(
            np.arange(left_host.size, dtype=np.int32),
            inverse.astype(np.int32),
            source_size=left_host.size,
            target_size=unique.shape[0],
        )
        plans.append(
            (jnp.asarray(left_host), jnp.asarray(right_host), reduction, relation)
        )
    return tuple(plans)


def _coefficient_admission(
    topology: CellComplexTopology,
    blocks: tuple[Array, ...],
    spaces: Sequence[AbstractVectorSpace] | None,
    key: str | None,
    /,
) -> tuple[tuple[int, ...], tuple[AbstractVectorSpace, ...] | None, str, DTypeLike]:
    """Bind fiber ranks and scientific identity before constructing operators."""
    ranks = (
        ((blocks[0].shape[2],) + tuple(value.shape[1] for value in blocks))
        if blocks
        else (1,)
    )
    if key is None:
        if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(blocks)):
            raise ValueError(
                "Traced coefficient construction requires an explicit stable key."
            )
        numeric_identity: str | dict[str, object] = array_tree_fingerprint(blocks)
    else:
        if not key:
            raise ValueError("key must be nonempty.")
        numeric_identity = key
    provided_spaces = None if spaces is None else tuple(spaces)
    if provided_spaces is not None and any(
        not isinstance(space, AbstractVectorSpace) for space in provided_spaces
    ):
        raise TypeError("spaces must contain AbstractVectorSpace values.")
    identity = canonical_fingerprint(
        {
            "kind": "coefficient-system",
            "topology": topology.topology_id,
            "ranks": ranks,
            "binding": numeric_identity,
            "spaces": None
            if provided_spaces is None
            else tuple(space.space_id for space in provided_spaces),
        }
    )
    dtype = jnp.result_type(*(value.dtype for value in blocks), jnp.float64)
    return ranks, provided_spaces, identity, dtype


def _coefficient_spaces(
    topology: CellComplexTopology,
    ranks: tuple[int, ...],
    provided_spaces: tuple[AbstractVectorSpace, ...] | None,
    identity: str,
    dtype: DTypeLike,
    /,
) -> tuple[AbstractVectorSpace, ...]:
    """Admit coordinate spaces against the already bound cellular fibers."""
    spaces = (
        provided_spaces
        if provided_spaces is not None
        else tuple(
            ArraySpace(
                (entities.count * rank,),
                dtype=dtype,
                space_id=canonical_fingerprint({"system": identity, "degree": degree}),
            )
            for degree, (entities, rank) in enumerate(
                zip(topology.entity_sets, ranks, strict=True)
            )
        )
    )
    if len(spaces) != len(ranks) or any(
        not isinstance(space, AbstractVectorSpace) for space in spaces
    ):
        raise TypeError("spaces must provide an AbstractVectorSpace for each degree.")
    for entities, rank, space in zip(topology.entity_sets, ranks, spaces, strict=True):
        if space.size != entities.count * rank:
            raise ValueError(
                "Coefficient space size must equal cell count times fiber rank."
            )
    return spaces


@final
class CoefficientSystem(StrictModule):
    """Linear cellular coefficient routes, including curved connections.

    A transport maps a lower-cell fiber to an upper-cell fiber; incidence signs
    are supplied by the topology, not encoded a second time in transports.
    Curved systems deliberately do not claim to be de Rham/Hilbert complexes.
    ``key`` names a stable numerical binding when construction is traced.
    """

    topology: CellComplexTopology
    differentials: tuple[SparseCoordinateOperator, ...]
    spaces: tuple[AbstractVectorSpace, ...]
    curvature_routes: tuple[tuple[Array, Array, EdgeRelation, EdgeRelation], ...]
    curvature_templates: tuple[SparseCoordinateOperator, ...]
    fiber_ranks: tuple[int, ...] = eqx.field(static=True)
    system_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        topology: CellComplexTopology,
        transports: Sequence[ArrayLike],
        /,
        *,
        spaces: Sequence[AbstractVectorSpace] | None = None,
        key: str | None = None,
    ) -> None:
        blocks = _transport_blocks(topology, transports)
        ranks, provided_spaces, identity, dtype = _coefficient_admission(
            topology, blocks, spaces, key
        )
        spaces_ = _coefficient_spaces(topology, ranks, provided_spaces, identity, dtype)
        differentials = tuple(
            SparseCoordinateOperator(
                incidence.relation,
                value * incidence.signs[:, None, None],
                source=spaces_[degree],
                target=spaces_[degree + 1],
                block_shape=(value.shape[1], value.shape[2]),
                accumulation_dtype=jnp.result_type(
                    value.dtype,
                    _coordinate_dtype(spaces_[degree]),
                    _coordinate_dtype(spaces_[degree + 1]),
                ),
                operator_id=canonical_fingerprint(
                    {"system": identity, "differential": degree}
                ),
            )
            for degree, (incidence, value) in enumerate(
                zip(topology.incidences, blocks, strict=True)
            )
        )
        curvature_routes = _curvature_routes(topology)
        curvature_templates = tuple(
            SparseCoordinateOperator(
                relation,
                jnp.zeros(
                    relation.route_shape + (ranks[degree + 2], ranks[degree]), dtype=dtype
                ),
                source=spaces_[degree],
                target=spaces_[degree + 2],
                block_shape=(ranks[degree + 2], ranks[degree]),
                accumulation_dtype=jnp.result_type(
                    dtype,
                    _coordinate_dtype(spaces_[degree]),
                    _coordinate_dtype(spaces_[degree + 2]),
                ),
                operator_id=canonical_fingerprint(
                    {"system": identity, "curvature": degree}
                ),
            )
            for degree, (_, _, _, relation) in enumerate(curvature_routes)
        )
        self.topology = topology
        self.differentials = differentials
        self.spaces = spaces_
        self.curvature_routes = curvature_routes
        self.curvature_templates = curvature_templates
        self.fiber_ranks = ranks
        self.system_id = identity

    @property
    def dimension(self) -> int:
        return self.topology.dimension

    def refresh(self, transports: Sequence[ArrayLike], /) -> CoefficientSystem:
        """Refresh numerical leaves without changing relation or binding identity."""
        blocks = _transport_blocks(self.topology, transports)
        coefficients = tuple(
            value * incidence.signs[:, None, None]
            for value, incidence in zip(blocks, self.topology.incidences, strict=True)
        )
        for operator, value in zip(self.differentials, coefficients, strict=True):
            if (
                value.shape != operator.coefficients.shape
                or value.dtype != operator.coefficients.dtype
            ):
                raise ValueError("Refresh must preserve coefficient shape and dtype.")
        return eqx.tree_at(
            lambda system: tuple(
                operator.coefficients for operator in system.differentials
            ),
            self,
            coefficients,
        )

    def exterior_derivative(self, degree: int, values: ArrayLike, /) -> Array:
        return _apply_coordinates(twisted_differential(self, degree), values)

    def codifferential(self, degree: int, values: ArrayLike, /) -> Array:
        return _apply_coordinates(adjoint(twisted_differential(self, degree - 1)), values)

    def chain_residual(self, degree: int, values: ArrayLike, /) -> Array:
        return self.exterior_derivative(
            degree + 1, self.exterior_derivative(degree, values)
        )

    def hodge_laplacian(self, degree: int, values: ArrayLike, /) -> Array:
        return _apply_coordinates(sheaf_laplacian(self, degree), values)


def twisted_differential(
    system: CoefficientSystem, degree: int, /
) -> SparseCoordinateOperator:
    if not isinstance(system, CoefficientSystem):
        raise TypeError("system must be CoefficientSystem.")
    if degree < 0 or degree >= system.dimension:
        raise ValueError("Differential degree must be below the top degree.")
    return system.differentials[degree]


@final
class CurvatureEvidence(StrictModule):
    """Actual signed two-step route compositions and their coordinate norms."""

    __strict_contract__ = True

    operators: tuple[SparseCoordinateOperator, ...]
    residual_norms: Float[CurvatureDegreeDim]
    flat: Bool[Scalar]
    system_id: str = eqx.field(static=True)

    def __init__(
        self,
        operators: tuple[SparseCoordinateOperator, ...],
        system_id: str,
        tolerance: float,
        /,
    ) -> None:
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Curvature tolerance must be finite and nonnegative.")
        norms = (
            jnp.stack(
                tuple(jnp.linalg.norm(operator.coefficients) for operator in operators)
            )
            if operators
            else jnp.zeros((0,), dtype=jnp.float64)
        )
        self.operators = operators
        self.residual_norms = norms
        self.flat = jnp.all(norms <= tolerance)
        self.system_id = system_id


def curvature_evidence(
    system: CoefficientSystem, /, *, tolerance: float = 1e-12
) -> CurvatureEvidence:
    if not isinstance(system, CoefficientSystem):
        raise TypeError("system must be CoefficientSystem.")
    operators: list[SparseCoordinateOperator] = []
    for degree, (left, right, reduction, _) in enumerate(system.curvature_routes):
        lower = system.differentials[degree]
        upper = system.differentials[degree + 1]
        blocks = route_reduce(
            reduction, upper.coefficients[right] @ lower.coefficients[left]
        )
        operators.append(
            eqx.tree_at(
                lambda operator: operator.coefficients,
                system.curvature_templates[degree],
                blocks,
            )
        )
    return CurvatureEvidence(tuple(operators), system.system_id, tolerance)


def sheaf_laplacian(system: CoefficientSystem, degree: int, /) -> AbstractLinearOperator:
    if not isinstance(system, CoefficientSystem):
        raise TypeError("system must be CoefficientSystem.")
    if degree < 0 or degree > system.dimension:
        raise ValueError("Laplacian degree must lie in the coefficient system.")
    terms: list[AbstractLinearOperator] = []
    if degree > 0:
        lower = twisted_differential(system, degree - 1)
        terms.append(ComposedLinearOperator(lower, adjoint(lower)))
    if degree < system.dimension:
        upper = twisted_differential(system, degree)
        terms.append(ComposedLinearOperator(adjoint(upper), upper))
    if not terms:
        return ScaledLinearOperator(IdentityLinearOperator(system.spaces[0]), 0.0)
    return terms[0] if len(terms) == 1 else SumLinearOperator(terms[0], terms[1])


@dataclass(frozen=True, slots=True)
class _CellMetric:
    """Cell-local Riesz metric representation for one coefficient degree."""

    kind: Literal["euclidean", "diagonal", "block"]
    diagonal: Array | None = None
    blocks: Array | None = None


def _hermitian_part(blocks: Array, /) -> Array:
    half = jnp.asarray(0.5, dtype=blocks.dtype)
    return half * (blocks + jnp.conj(jnp.swapaxes(blocks, -1, -2)))


def _guard_valid(value: Array, invalid: Array, message: str, /) -> Array:
    if isinstance(invalid, jax.core.Tracer):
        return eqx.error_if(value, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return value


def _guard_factorization(
    factorization: LocalBlockFactorization,
    message: str,
    /,
) -> LocalBlockFactorization:
    failed = jnp.any(factorization.failed_blocks)
    if isinstance(failed, jax.core.Tracer):
        return eqx.tree_at(
            lambda fac: fac.factors,
            factorization,
            eqx.error_if(factorization.factors, failed, message),
        )
    if bool(failed):
        raise ValueError(message)
    return factorization


def _metric_spd_tolerance(dtype: np.dtype, /) -> float:
    real_dtype = np.dtype(jnp.empty((), dtype=dtype).real.dtype)
    return max(1e-12, 16.0 * float(np.finfo(real_dtype).eps))


def _extract_cell_metric(
    space: AbstractVectorSpace,
    num_cells: int,
    rank: int,
    /,
) -> _CellMetric:
    if _has_euclidean_pairing(space):
        return _CellMetric("euclidean")
    if _has_diagonal_pairing(space):
        weights = jnp.real(_coordinate_pairing_weights(space)).reshape((num_cells, rank))
        return _CellMetric("diagonal", diagonal=weights)
    if isinstance(space, ArraySpace) and isinstance(space.pairing, OperatorPairing):
        operator = space.pairing.operator
        if (
            isinstance(operator, LocalBlockDiagonalLinearOperator)
            and operator.num_blocks == num_cells
            and operator.input_block_size == rank
            and operator.output_block_size == rank
        ):
            if _has_euclidean_pairing(operator.source):
                return _CellMetric("block", blocks=operator.blocks)
            if _has_diagonal_pairing(operator.source):
                weights = jnp.real(_coordinate_pairing_weights(operator.source)).reshape(
                    (num_cells, rank)
                )
                scaled = (
                    weights.astype(operator.blocks.dtype)[:, :, None] * operator.blocks
                )
                return _CellMetric("block", blocks=scaled)
    raise ValueError(
        "Normalized sheaf Laplacian requires Euclidean, diagonal, or cell-block-diagonal OperatorPairing spaces."
    )


def _coalesce_incidence_routes(
    operator: SparseCoordinateOperator,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Sum duplicate ``(source, target)`` routes in pure JAX without host sync."""
    relation = (
        operator.relation
        if isinstance(operator.relation, EdgeRelation)
        else operator.relation.as_edge_relation()
    )
    route_count = relation.route_shape[0]
    coefficients = operator.coefficients.astype(dtype)
    if route_count == 0:
        return (
            relation.source_indices.astype(jnp.int32),
            relation.target_indices.astype(jnp.int32),
            relation.valid,
            coefficients,
        )
    valid = relation.valid
    safe_source = jnp.where(valid, relation.source_indices, 0).astype(jnp.int32)
    safe_target = jnp.where(valid, relation.target_indices, 0).astype(jnp.int32)
    masked = jnp.where(
        valid[:, None, None],
        coefficients,
        jnp.zeros((), dtype=dtype),
    )
    order = jnp.lexsort((safe_target, safe_source, ~valid))
    ordered_source = safe_source[order]
    ordered_target = safe_target[order]
    ordered_valid = valid[order]
    ordered_coeff = masked[order]
    is_new = jnp.concatenate(
        (
            jnp.asarray([True], dtype=jnp.bool_),
            (ordered_source[1:] != ordered_source[:-1])
            | (ordered_target[1:] != ordered_target[:-1])
            | (ordered_valid[1:] != ordered_valid[:-1]),
        )
    )
    group_id = jnp.cumsum(is_new, dtype=jnp.int32) - 1
    coalesced = jax.ops.segment_sum(ordered_coeff, group_id, num_segments=route_count)
    group_valid = (
        jax.ops.segment_sum(
            ordered_valid.astype(jnp.int32), group_id, num_segments=route_count
        )
        > 0
    )
    group_source = (
        jnp.zeros((route_count,), dtype=jnp.int32).at[group_id].set(ordered_source)
    )
    group_target = (
        jnp.zeros((route_count,), dtype=jnp.int32).at[group_id].set(ordered_target)
    )
    return group_source, group_target, group_valid, coalesced


def _upper_weak_degree_blocks(
    operator: SparseCoordinateOperator,
    target_metric: _CellMetric,
    num_cells: int,
    rank: int,
    dtype: np.dtype,
    /,
) -> Array:
    """Assemble cell-diagonal blocks of ``d_k^H M_{k+1} d_k``."""
    if operator.relation.valid.size == 0 or operator.target.size == 0:
        return jnp.zeros((num_cells, rank, rank), dtype=dtype)
    sources, targets, valid, coeffs = _coalesce_incidence_routes(operator, dtype)
    if target_metric.kind == "euclidean":
        weighted = coeffs
    elif target_metric.kind == "diagonal":
        if target_metric.diagonal is None:
            raise ValueError("Diagonal cell metric is missing weights.")
        weights = target_metric.diagonal.astype(dtype)[targets]
        weighted = weights[:, :, None] * coeffs
    else:
        if target_metric.blocks is None:
            raise ValueError("Block cell metric is missing blocks.")
        blocks = target_metric.blocks.astype(dtype)[targets]
        weighted = ein.contract("rij,rjk->rik", blocks, coeffs)
    route_blocks = ein.contract("rji,rjk->rik", jnp.conj(coeffs), weighted)
    route_blocks = jnp.where(
        valid[:, None, None], route_blocks, jnp.zeros((), dtype=dtype)
    )
    return jax.ops.segment_sum(route_blocks, sources, num_segments=num_cells)


def _lower_weak_degree_blocks(
    operator: SparseCoordinateOperator,
    source_metric: _CellMetric,
    cell_metric: _CellMetric,
    num_cells: int,
    rank: int,
    dtype: np.dtype,
    /,
) -> Array:
    """Assemble cell-diagonal blocks of ``M_k d_{k-1} M_{k-1}^{-1} d_{k-1}^H M_k``."""
    if operator.relation.valid.size == 0 or operator.source.size == 0:
        return jnp.zeros((num_cells, rank, rank), dtype=dtype)
    sources, targets, valid, coeffs = _coalesce_incidence_routes(operator, dtype)
    if source_metric.kind == "euclidean":
        route_blocks = ein.contract("rij,rkj->rik", coeffs, jnp.conj(coeffs))
    elif source_metric.kind == "diagonal":
        if source_metric.diagonal is None:
            raise ValueError("Diagonal cell metric is missing weights.")
        inv_weights = jnp.reciprocal(source_metric.diagonal).astype(dtype)[sources]
        scaled = coeffs * inv_weights[:, None, :]
        route_blocks = ein.contract("rij,rkj->rik", scaled, jnp.conj(coeffs))
    else:
        if source_metric.blocks is None:
            raise ValueError("Block cell metric is missing blocks.")
        source_blocks = source_metric.blocks.astype(dtype)
        source_factor = prepare_local_block_factorization(
            source_blocks,
            positive_definite=True,
            relative_pivot_tolerance=0.0,
        )
        source_factor = _guard_factorization(
            source_factor,
            "Source cell metric blocks must be finite, Hermitian, and positive definite.",
        )
        route_factor = LocalBlockFactorization(
            source_factor.factors[sources],
            source_factor.pivots[sources],
            source_factor.metric_sqrt[sources],
            source_factor.failed_blocks[sources],
            kind=source_factor.kind,
        )
        rhs = jnp.conj(jnp.swapaxes(coeffs, -1, -2))
        solved = solve_local_blocks_detailed(route_factor, rhs)
        x_blocks = _guard_valid(
            solved.value,
            jnp.any(solved.failed_blocks),
            "Source cell metric block solve failed.",
        )
        route_blocks = ein.contract("rij,rjk->rik", coeffs, x_blocks)
    route_blocks = jnp.where(
        valid[:, None, None], route_blocks, jnp.zeros((), dtype=dtype)
    )
    boundary = jax.ops.segment_sum(route_blocks, targets, num_segments=num_cells)
    if cell_metric.kind == "euclidean":
        return boundary
    if cell_metric.kind == "diagonal":
        if cell_metric.diagonal is None:
            raise ValueError("Diagonal cell metric is missing weights.")
        weights = cell_metric.diagonal.astype(dtype)
        return weights[:, :, None] * boundary * weights[:, None, :]
    if cell_metric.blocks is None:
        raise ValueError("Block cell metric is missing blocks.")
    metric = cell_metric.blocks.astype(dtype)
    return metric @ boundary @ metric


def _weak_degree_blocks(
    system: CoefficientSystem,
    degree: int,
    cell_metric: _CellMetric,
    dtype: np.dtype,
    /,
) -> Array:
    """Assemble ``(num_cells, d, d)`` Hermitian PSD weak degree blocks."""
    num_cells = system.topology.entity_sets[degree].count
    rank = system.fiber_ranks[degree]
    total = jnp.zeros((num_cells, rank, rank), dtype=dtype)
    if degree > 0:
        source_metric = _extract_cell_metric(
            system.spaces[degree - 1],
            system.topology.entity_sets[degree - 1].count,
            system.fiber_ranks[degree - 1],
        )
        total = total + _lower_weak_degree_blocks(
            system.differentials[degree - 1],
            source_metric,
            cell_metric,
            num_cells,
            rank,
            dtype,
        )
    if degree < system.dimension:
        target_metric = _extract_cell_metric(
            system.spaces[degree + 1],
            system.topology.entity_sets[degree + 1].count,
            system.fiber_ranks[degree + 1],
        )
        total = total + _upper_weak_degree_blocks(
            system.differentials[degree],
            target_metric,
            num_cells,
            rank,
            dtype,
        )
    return _hermitian_part(total)


def _metric_square_roots(
    cell_metric: _CellMetric,
    dtype: np.dtype,
    /,
) -> tuple[Array | None, Array | None, Array | None]:
    """Return diagonal or matrix square roots of a cell-local metric."""
    if cell_metric.kind == "euclidean":
        return None, None, None
    if cell_metric.kind == "diagonal":
        if cell_metric.diagonal is None:
            raise ValueError("Diagonal cell metric is missing weights.")
        diag = cell_metric.diagonal.astype(dtype)
        diag_real = jnp.real(diag)
        diag = _guard_valid(
            diag,
            jnp.any(~jnp.isfinite(diag_real) | (diag_real <= 0.0)),
            "Diagonal cell metric weights must be finite and strictly positive.",
        )
        return jnp.sqrt(diag).astype(dtype), None, None
    if cell_metric.blocks is None:
        raise ValueError("Block cell metric is missing blocks.")
    blocks = cell_metric.blocks.astype(dtype)
    metric_tol = _metric_spd_tolerance(dtype)
    sqrt_result = hermitian_sqrt(blocks, tolerance=metric_tol)
    inv_sqrt_result = hermitian_inverse_sqrt(blocks, tolerance=metric_tol)
    invalid = jnp.any(~sqrt_result.valid | ~inv_sqrt_result.valid)
    metric_sqrt = _guard_valid(
        sqrt_result.value,
        invalid,
        "Cell metric blocks must be finite, Hermitian, and positive definite.",
    )
    metric_inv_sqrt = _guard_valid(
        inv_sqrt_result.value,
        invalid,
        "Cell metric blocks must be finite, Hermitian, and positive definite.",
    )
    return None, metric_sqrt, metric_inv_sqrt


def _regularized_spectral_degree(
    metric_degree: Array,
    tolerance: float,
    /,
) -> tuple[Array, Array]:
    """Project out eigenmodes ``<= tolerance`` and shift the nullspace to SPD."""
    hermitian = _hermitian_part(metric_degree)
    spectrum = HermitianSpectrum(
        jax.lax.stop_gradient(hermitian),
        tolerance=tolerance,
    )
    eigenvalues = _guard_valid(
        spectrum.eigenvalues,
        jnp.any(~spectrum.valid),
        "Sheaf degree spectrum computation failed.",
    )
    eigenvectors = spectrum.eigenvectors
    active = eigenvalues > tolerance
    all_active = jnp.all(active, axis=-1)
    none_active = ~jnp.any(active, axis=-1)
    rank = hermitian.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(rank, dtype=hermitian.dtype), hermitian.shape)
    projector = (
        eigenvectors * active.astype(eigenvectors.dtype)[..., None, :]
    ) @ jnp.conj(jnp.swapaxes(eigenvectors, -1, -2))
    projector = _hermitian_part(projector)
    projector = jnp.where(all_active[:, None, None], eye, projector)
    projector = jnp.where(none_active[:, None, None], jnp.zeros_like(eye), projector)
    projector = jax.lax.stop_gradient(projector)
    null_projector = eye - projector
    shift = jnp.asarray(max(1.0, 2.0 * tolerance), dtype=hermitian.dtype)
    regularized = _hermitian_part(
        projector @ hermitian @ projector + shift * null_projector
    )
    return regularized, projector


@final
class _SpaceBlockDiagonalOperator(AbstractLinearOperator):
    """Adapt a ``(num_cells, d, d)`` local block operator to any space layout."""

    local: LocalBlockDiagonalLinearOperator

    def __init__(
        self,
        local: LocalBlockDiagonalLinearOperator,
        space: AbstractVectorSpace,
        /,
        *,
        properties: OperatorProperties,
        operator_id: str,
    ) -> None:
        self.local = local
        self.source = space
        self.target = space
        self.properties = properties
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = operator_id

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        grouped = self.source.flatten(vector).reshape(
            (self.local.num_blocks, self.local.input_block_size)
        )
        image = self.local.mv(grouped).reshape((-1,))
        return self.target.unflatten(image)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        grouped = self.target.flatten(vector).reshape(
            (self.local.num_blocks, self.local.output_block_size)
        )
        image = self.local.transpose_mv(grouped).reshape((-1,))
        return self.source.unflatten(image)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if self.properties.certifies("self_adjoint"):
            return self.mv(vector)
        return _generic_adjoint(self, vector)

    def _materialize(self, /) -> Array:
        return self.local._materialize()

    def _assemble_diagonal(self, /) -> Array:
        return self.local._assemble_diagonal()


@final
class _LocalBlockInverseActionOperator(AbstractLinearOperator):
    """Cell-block pseudoinverse action via prepared local Cholesky factors."""

    factorization: LocalBlockFactorization
    active_projector: Array
    metric_scale: Array | None
    metric_sqrt: Array | None
    metric_inv_sqrt: Array | None
    num_cells: int = eqx.field(static=True)
    fiber_rank: int = eqx.field(static=True)

    def __init__(
        self,
        factorization: LocalBlockFactorization,
        active_projector: Array,
        space: AbstractVectorSpace,
        /,
        *,
        metric_scale: Array | None,
        metric_sqrt: Array | None,
        metric_inv_sqrt: Array | None,
        operator_id: str,
    ) -> None:
        rank = factorization.block_size
        self.factorization = factorization
        self.active_projector = active_projector
        self.metric_scale = metric_scale
        self.metric_sqrt = metric_sqrt
        self.metric_inv_sqrt = metric_inv_sqrt
        self.num_cells = factorization.num_blocks
        self.fiber_rank = rank
        self.source = space
        self.target = space
        self.properties = OperatorProperties(
            diagonal=rank == 1,
            self_adjoint=True,
            positive_semidefinite=True,
            block_diagonal=True,
            evidence={
                **({"diagonal": "construction"} if rank == 1 else {}),
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
                "block_diagonal": "construction",
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = operator_id

    def _apply_grouped(self, values: Array, /) -> Array:
        if self.metric_sqrt is not None:
            lifted = ein.contract("nij,nj->ni", self.metric_sqrt, values)
        elif self.metric_scale is not None:
            lifted = self.metric_scale * values
        else:
            lifted = values
        projected = ein.contract("nij,nj->ni", self.active_projector, lifted)
        solved_result = solve_local_blocks_detailed(
            self.factorization, projected[..., None]
        )
        solved = eqx.error_if(
            solved_result.value,
            jnp.any(solved_result.failed_blocks),
            "Random-walk sheaf degree block solve failed.",
        )
        active_out = ein.contract("nij,nj->ni", self.active_projector, solved[..., 0])
        if self.metric_inv_sqrt is not None:
            return ein.contract("nij,nj->ni", self.metric_inv_sqrt, active_out)
        if self.metric_scale is not None:
            return active_out / self.metric_scale
        return active_out

    def _inverse_blocks(self, /) -> Array:
        solved_result = solve_local_blocks_detailed(
            self.factorization, self.active_projector
        )
        solved = eqx.error_if(
            solved_result.value,
            jnp.any(solved_result.failed_blocks),
            "Random-walk sheaf degree block solve failed.",
        )
        tilde = self.active_projector @ solved
        if self.metric_inv_sqrt is not None and self.metric_sqrt is not None:
            return self.metric_inv_sqrt @ tilde @ self.metric_sqrt
        if self.metric_scale is not None:
            return (
                jnp.reciprocal(self.metric_scale)[:, :, None]
                * tilde
                * self.metric_scale[:, None, :]
            )
        return tilde

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        grouped = self.source.flatten(vector).reshape((self.num_cells, self.fiber_rank))
        return self.target.unflatten(self._apply_grouped(grouped).reshape((-1,)))

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.mv(vector)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        conjugate = jax.tree.map(jnp.conj, self.target.validate(vector))
        result = self.source.riesz(self.mv(self.target.inverse_riesz(conjugate)))
        return jax.tree.map(jnp.conj, result)

    def _materialize(self, /) -> Array:
        blocks = self._inverse_blocks()
        identity = jnp.eye(self.num_cells, dtype=blocks.dtype)
        assembled = identity[:, :, None, None] * blocks[:, None, :, :]
        size = self.num_cells * self.fiber_rank
        return jnp.swapaxes(assembled, 1, 2).reshape((size, size))

    def _assemble_diagonal(self, /) -> Array:
        return jnp.diagonal(self._inverse_blocks(), axis1=-2, axis2=-1).reshape((-1,))


@final
class _SymmetricNormalizedSheafLaplacian(AbstractLinearOperator):
    """Symmetric normalized sheaf Laplacian with certified self-adjoint PSD claims."""

    operator: AbstractLinearOperator

    def __init__(
        self,
        operator: AbstractLinearOperator,
        /,
        *,
        operator_id: str,
    ) -> None:
        self.operator = operator
        self.source = operator.source
        self.target = operator.target
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=operator.capabilities.transpose,
            adjoint=operator.capabilities.adjoint,
            materialize=operator.capabilities.materialize,
        )
        self.batch_shape = operator.batch_shape
        self.operator_id = operator_id

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.operator.mv(vector)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.operator.transpose_mv(vector)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.operator.adjoint_mv(vector)

    def _materialize(self, /) -> Array:
        return self.operator._materialize()


def _cell_block_operator(
    blocks: Array,
    space: AbstractVectorSpace,
    /,
    *,
    properties: OperatorProperties,
    operator_id: str,
) -> AbstractLinearOperator:
    num_cells, rank, _ = blocks.shape
    if isinstance(space, ArraySpace) and space.shape == (num_cells, rank):
        return LocalBlockDiagonalLinearOperator(
            blocks,
            source=space,
            target=space,
            properties=properties,
            operator_id=operator_id,
        )
    local_space = ArraySpace(
        (num_cells, rank),
        dtype=_coordinate_dtype(space),
        space_id=canonical_fingerprint(
            {"kind": "sheaf-local-block-space", "space": space.space_id}
        ),
    )
    local = LocalBlockDiagonalLinearOperator(
        blocks,
        source=local_space,
        target=local_space,
        operator_id=f"{operator_id}:local",
    )
    return _SpaceBlockDiagonalOperator(
        local,
        space,
        properties=properties,
        operator_id=operator_id,
    )


def _symmetric_scaling_operator(
    regularized: Array,
    active_projector: Array,
    space: AbstractVectorSpace,
    /,
    *,
    metric_scale: Array | None,
    metric_sqrt: Array | None,
    metric_inv_sqrt: Array | None,
    rank: int,
    dtype: np.dtype,
    tolerance: float,
    operator_id: str,
) -> AbstractLinearOperator:
    real_dtype = np.dtype(jnp.empty((), dtype=dtype).real.dtype)
    inv_sqrt_tol = max(0.5 * tolerance, float(np.finfo(real_dtype).tiny))
    inv_sqrt_result = hermitian_inverse_sqrt(regularized, tolerance=inv_sqrt_tol)
    inv_sqrt_reg = _guard_valid(
        inv_sqrt_result.value,
        jnp.any(~inv_sqrt_result.valid),
        "Symmetric sheaf degree inverse square root failed.",
    )
    tilde_inv_sqrt = _hermitian_part(active_projector @ inv_sqrt_reg @ active_projector)
    if metric_inv_sqrt is not None and metric_sqrt is not None:
        scaling_blocks = metric_inv_sqrt @ tilde_inv_sqrt @ metric_sqrt
    elif metric_scale is not None:
        scaling_blocks = (
            jnp.reciprocal(metric_scale)[:, :, None]
            * tilde_inv_sqrt
            * metric_scale[:, None, :]
        )
    else:
        scaling_blocks = tilde_inv_sqrt
    scaling_properties = OperatorProperties(
        diagonal=rank == 1,
        self_adjoint=True,
        positive_semidefinite=True,
        block_diagonal=True,
        evidence={
            **({"diagonal": "construction"} if rank == 1 else {}),
            "self_adjoint": "construction",
            "positive_semidefinite": "construction",
            "block_diagonal": "construction",
        },
    )
    return _cell_block_operator(
        scaling_blocks.astype(dtype),
        space,
        properties=scaling_properties,
        operator_id=operator_id,
    )


def normalized_sheaf_laplacian(
    system: CoefficientSystem,
    degree: int,
    /,
    *,
    normalization: SheafNormalization = "symmetric",
    tolerance: float = 1e-10,
) -> AbstractLinearOperator:
    """Return the unnormalized, symmetric, or random-walk normalized sheaf Laplacian.

    Degree blocks are assembled directly from local incidence routes and cell
    pairings without materializing the global Laplacian. Modes with degree
    eigenvalue ``<= tolerance`` (including isolated zero-degree cells) map to
    zero cleanly without division by zero.
    """
    if not isinstance(system, CoefficientSystem):
        raise TypeError("system must be CoefficientSystem.")
    if degree < 0 or degree > system.dimension:
        raise ValueError("Laplacian degree must lie in the coefficient system.")
    normalization_ = parse(normalization, SheafNormalization, "normalization")
    tolerance_ = finite_real_scalar(tolerance, "tolerance")
    if tolerance_ <= 0.0:
        raise ValueError("tolerance must be positive.")
    base = sheaf_laplacian(system, degree)
    if normalization_ == "none":
        return base

    space = system.spaces[degree]
    num_cells = system.topology.entity_sets[degree].count
    rank = system.fiber_ranks[degree]
    operator_id = canonical_fingerprint(
        {
            "kind": "normalized-sheaf-laplacian",
            "normalization": normalization_,
            "system": system.system_id,
            "degree": degree,
            "tolerance": tolerance_,
        }
    )
    if num_cells == 0:
        return (
            _SymmetricNormalizedSheafLaplacian(base, operator_id=operator_id)
            if normalization_ == "symmetric"
            else base
        )

    dtype = _coordinate_dtype(space)
    cell_metric = _extract_cell_metric(space, num_cells, rank)
    weak_degree = _weak_degree_blocks(system, degree, cell_metric, dtype)
    metric_scale, metric_sqrt, metric_inv_sqrt = _metric_square_roots(cell_metric, dtype)
    if metric_inv_sqrt is not None:
        metric_degree = _hermitian_part(metric_inv_sqrt @ weak_degree @ metric_inv_sqrt)
    elif metric_scale is not None:
        inv_scale = jnp.reciprocal(metric_scale)
        metric_degree = _hermitian_part(
            inv_scale[:, :, None] * weak_degree * inv_scale[:, None, :]
        )
    else:
        metric_degree = weak_degree
    regularized, active_projector = _regularized_spectral_degree(
        metric_degree, tolerance_
    )

    match normalization_:
        case "symmetric":
            scaling = _symmetric_scaling_operator(
                regularized,
                active_projector,
                space,
                metric_scale=metric_scale,
                metric_sqrt=metric_sqrt,
                metric_inv_sqrt=metric_inv_sqrt,
                rank=rank,
                dtype=dtype,
                tolerance=tolerance_,
                operator_id=f"{operator_id}:inv-sqrt",
            )
            return _SymmetricNormalizedSheafLaplacian(
                scaling @ base @ scaling, operator_id=operator_id
            )
        case "random_walk":
            factorization = prepare_local_block_factorization(
                regularized,
                positive_definite=True,
                relative_pivot_tolerance=0.0,
            )
            factorization = _guard_factorization(
                factorization,
                "Random-walk sheaf degree Cholesky factorization failed.",
            )
            inverse_degree = _LocalBlockInverseActionOperator(
                factorization,
                active_projector,
                space,
                metric_scale=metric_scale,
                metric_sqrt=metric_sqrt,
                metric_inv_sqrt=metric_inv_sqrt,
                operator_id=f"{operator_id}:inv",
            )
            return inverse_degree @ base
        case _:
            assert_never(normalization_)


def _validate_positive_real(values: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(values)
    if jnp.issubdtype(array.dtype, jnp.bool_) or jnp.issubdtype(
        array.dtype, jnp.complexfloating
    ):
        raise TypeError(f"{name} must contain real numeric values.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    invalid = jnp.any(~jnp.isfinite(array) | (array <= 0.0))
    if isinstance(invalid, jax.core.Tracer):
        return eqx.error_if(
            array,
            invalid,
            f"{name} must be finite and strictly positive.",
        )
    if bool(invalid):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return array


def _extract_directed_graph_edges(
    graph: GraphIR,
    edge_weights: ArrayLike | None,
    edge_weight_key: str | None,
    /,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Validate one unpadded ``GraphIR`` and return active directed edges."""
    if not isinstance(graph, GraphIR):
        raise TypeError("graph_to_coefficient_system requires a GraphIR.")
    if edge_weights is not None and edge_weight_key is not None:
        raise ValueError("Supply at most one of edge_weights or edge_weight_key.")
    graph.validate()
    if graph.num_graphs != 1:
        raise ValueError("Graph-to-coefficient conversion requires exactly one graph.")
    if graph.node_mask is not None or graph.graph_mask is not None:
        raise ValueError("Padded node or graph masks are not supported.")
    node_count = graph.num_nodes
    if node_count <= 0:
        raise ValueError("Graph-to-coefficient conversion requires at least one node.")
    if graph.senders is None or graph.receivers is None:
        senders = np.zeros((0,), dtype=np.int32)
        receivers = np.zeros((0,), dtype=np.int32)
    else:
        senders = np.asarray(graph.senders, dtype=np.int32)
        receivers = np.asarray(graph.receivers, dtype=np.int32)
    raw_weights = (
        np.ones((senders.shape[0],), dtype=np.float64)
        if edge_weights is not None
        else _graph_edge_weight(graph, edge_weight_key)
    )
    if graph.edge_mask is not None:
        valid = np.asarray(graph.edge_mask, dtype=np.bool_)
        if valid.shape != senders.shape:
            raise ValueError("edge_mask must align with stored graph edges.")
        senders = senders[valid]
        receivers = receivers[valid]
        raw_weights = raw_weights[valid]
    if np.any(senders == receivers):
        raise ValueError("Self-loops do not define one-dimensional cochain cells.")
    if np.any(raw_weights <= 0.0):
        raise ValueError("Graph conductances must be finite and strictly positive.")
    return node_count, senders, receivers, raw_weights


def _canonical_graph_edges(
    graph: GraphIR,
    edge_weights: ArrayLike | None,
    edge_weight_key: str | None,
    edge_semantics: GraphEdgeSemantics,
    /,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Validate one unpadded graph and return canonical ``u < v`` undirected edges."""
    node_count, senders, receivers, raw_weights = _extract_directed_graph_edges(
        graph, edge_weights, edge_weight_key
    )
    edge_semantics_ = parse(edge_semantics, GraphEdgeSemantics, "edge_semantics")
    oriented: dict[tuple[int, int], float] = {}
    for source, target, weight in zip(senders, receivers, raw_weights, strict=True):
        pair = (int(source), int(target))
        oriented[pair] = oriented.get(pair, 0.0) + float(weight)
    canonical: dict[tuple[int, int], float] = {}
    match edge_semantics_:
        case "reciprocal":
            for (source, target), forward in oriented.items():
                reverse_pair = (target, source)
                if reverse_pair not in oriented:
                    raise ValueError(
                        "Reciprocal edge semantics require every reverse edge."
                    )
                reverse = oriented[reverse_pair]
                if not np.isclose(forward, reverse, rtol=1e-8, atol=1e-12):
                    raise ValueError(
                        "Reciprocal aggregate conductances are inconsistent."
                    )
                pair = (min(source, target), max(source, target))
                canonical[pair] = 0.5 * (forward + reverse)
        case "undirected_once":
            for (source, target), weight in oriented.items():
                pair = (min(source, target), max(source, target))
                canonical[pair] = canonical.get(pair, 0.0) + weight
        case _:
            assert_never(edge_semantics_)
    ordered = tuple(sorted(canonical))
    canonical_senders = np.asarray([pair[0] for pair in ordered], dtype=np.int32)
    canonical_receivers = np.asarray([pair[1] for pair in ordered], dtype=np.int32)
    conductances = np.asarray([canonical[pair] for pair in ordered], dtype=np.float64)
    return node_count, canonical_senders, canonical_receivers, conductances


def _canonical_graph_one_complex(
    graph: GraphIR,
    edge_weights: ArrayLike | None,
    edge_weight_key: str | None,
    edge_semantics: GraphEdgeSemantics,
    /,
) -> tuple[CellComplexTopology, Array, bool]:
    """Build the canonical ``u < v`` 1-complex topology matching ``graph_to_cochain_complex``."""
    node_count, senders, receivers, host_conductances = _canonical_graph_edges(
        graph, edge_weights, edge_weight_key, edge_semantics
    )
    edge_count = senders.shape[0]
    # Static topology lowering runs on concrete host arrays even when transports,
    # edge weights, or fiber metrics are traced inside jit/grad.
    with jax.ensure_compile_time_eval():
        vertices = EntitySet("vertices", 0, np.arange(node_count, dtype=np.int32))
        edges = EntitySet("edges", 1, np.arange(edge_count, dtype=np.int32))
        relation = EdgeRelation(
            np.stack((senders, receivers), axis=1).reshape((-1,)),
            np.repeat(np.arange(edge_count, dtype=np.int32), 2),
            source_size=node_count,
            target_size=edge_count,
        )
        incidence = OrientedIncidence(
            1,
            vertices,
            edges,
            relation,
            np.tile(np.asarray((-1.0, 1.0), dtype=np.float64), edge_count),
        )
        topology = CellComplexTopology((vertices, edges), (incidence,))
    if edge_weights is not None:
        conductances = _validate_positive_real(edge_weights, "edge_weights")
        if conductances.shape != (edge_count,):
            raise ValueError(
                f"edge_weights must have shape {(edge_count,)}; got {conductances.shape}."
            )
        return topology, conductances, False
    conductances = jnp.asarray(host_conductances, dtype=jnp.float64)
    unit_edges = edge_count == 0 or (edge_weight_key is None and graph.edges is None)
    return topology, conductances, unit_edges


def _as_numeric_inexact(values: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(values)
    if jnp.issubdtype(array.dtype, jnp.bool_) or not jnp.issubdtype(
        array.dtype, jnp.number
    ):
        raise TypeError(f"{name} must contain numeric values; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    return array


def _expand_graph_transports(transports: ArrayLike, edge_count: int, /) -> Array:
    """Expand ``(E, d, d)`` endpoint transports or accept ``(2E, d_e, d_v)`` routes."""
    array = _as_numeric_inexact(transports, "transports")
    if array.ndim != 3 or min(array.shape[1:]) < 1:
        raise ValueError(
            "transports must have shape (edges, d, d) or (2 * edges, d_e, d_v) with positive fiber ranks."
        )
    if edge_count == 0:
        if array.shape[0] != 0:
            raise ValueError("Edgeless graph transports must have leading size 0.")
        return array
    if array.shape[0] == edge_count:
        if array.shape[1] != array.shape[2]:
            raise ValueError(
                "Per-edge endpoint transports (E, d, d) must be square matrices."
            )
        rank = array.shape[1]
        identity = jnp.broadcast_to(
            jnp.eye(rank, dtype=array.dtype), (edge_count, rank, rank)
        )
        return jnp.stack((identity, array), axis=1).reshape((2 * edge_count, rank, rank))
    if array.shape[0] == 2 * edge_count:
        return array
    raise ValueError(
        f"transports leading axis must be {edge_count} or {2 * edge_count}; got {array.shape[0]}."
    )


def _resolve_graph_node_measure(
    node_measure: GraphNodeMeasure | ArrayLike,
    topology: CellComplexTopology,
    conductances: Array,
    /,
) -> tuple[Array, bool]:
    node_count = topology.entity_sets[0].count
    if isinstance(node_measure, str):
        measure_kind = parse(node_measure, GraphNodeMeasure, "node_measure")
        match measure_kind:
            case "uniform":
                return jnp.ones((node_count,), dtype=jnp.float64), True
            case "degree":
                relation = topology.incidences[0].relation
                if relation.valid.size == 0:
                    measure = jnp.zeros((node_count,), dtype=conductances.dtype)
                else:
                    measure = jax.ops.segment_sum(
                        conductances[relation.target_indices],
                        relation.source_indices,
                        num_segments=node_count,
                    )
                return _validate_positive_real(measure, "node_measure"), False
            case _:
                assert_never(measure_kind)
    measure = _validate_positive_real(node_measure, "node_measure")
    if measure.shape != (node_count,):
        raise ValueError(
            f"node_measure must have shape {(node_count,)}; got {measure.shape}."
        )
    return measure, False


def _build_fiber_metric_pairing(
    fiber_metrics: Array,
    measure: Array,
    node_count: int,
    vertex_rank: int,
    dtype: np.dtype,
    binding: str | dict[str, object],
    topology_id: str,
    /,
) -> OperatorPairing:
    effective = measure.astype(dtype)[:, None, None] * fiber_metrics.astype(dtype)
    check = prepare_local_block_factorization(effective, positive_definite=True)
    failed = jnp.any(check.failed_blocks)
    if isinstance(failed, jax.core.Tracer):
        effective = eqx.error_if(
            effective,
            failed,
            "fiber_metrics must be finite, Hermitian, and positive definite.",
        )
    elif bool(failed):
        raise ValueError(
            "fiber_metrics must be finite, Hermitian, and positive definite."
        )
    base_space = ArraySpace(
        (node_count, vertex_rank),
        dtype=dtype,
        space_id=canonical_fingerprint(
            {
                "kind": "graph-sheaf-metric-base",
                "topology": topology_id,
                "rank": vertex_rank,
                "dtype": dtype.str,
            }
        ),
    )
    metric_operator = LocalBlockDiagonalLinearOperator(
        effective,
        source=base_space,
        target=base_space,
        properties=OperatorProperties(
            diagonal=vertex_rank == 1,
            self_adjoint=True,
            positive_definite=True,
            block_diagonal=True,
            evidence={
                **({"diagonal": "construction"} if vertex_rank == 1 else {}),
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "block_diagonal": "construction",
            },
        ),
        operator_id=canonical_fingerprint(
            {
                "kind": "graph-sheaf-fiber-metric",
                "topology": topology_id,
                "binding": binding,
            }
        ),
    )
    prepared_inverse = prepare(
        LinearSystem(metric_operator),
        LinearSolvePolicy(StructuredDirect()),
    )
    return OperatorPairing(
        metric_operator,
        prepared_inverse=prepared_inverse,
        pairing_id=canonical_fingerprint(
            {
                "kind": "graph-sheaf-vertex-pairing",
                "topology": topology_id,
                "binding": binding,
            }
        ),
    )


def _graph_sheaf_spaces(
    topology: CellComplexTopology,
    measure: Array,
    conductances: Array,
    metrics: Array | None,
    /,
    *,
    vertex_rank: int,
    edge_rank: int,
    uniform_measure: bool,
    unit_edges: bool,
    dtype: np.dtype,
    vertex_binding: str | dict[str, object],
    edge_binding: str | dict[str, object],
) -> tuple[ArraySpace, ArraySpace]:
    node_count = topology.entity_sets[0].count
    edge_count = topology.entity_sets[1].count
    real_dtype = np.dtype(jnp.empty((), dtype=dtype).real.dtype)

    if metrics is not None:
        vertex_pairing = _build_fiber_metric_pairing(
            metrics,
            measure,
            node_count,
            vertex_rank,
            dtype,
            vertex_binding,
            topology.topology_id,
        )
    elif uniform_measure:
        vertex_pairing = EuclideanPairing()
    else:
        vertex_weights = jnp.broadcast_to(
            measure.astype(real_dtype)[:, None], (node_count, vertex_rank)
        )
        vertex_pairing = DiagonalPairing(
            vertex_weights,
            pairing_id=canonical_fingerprint(
                {
                    "kind": "graph-sheaf-vertex-pairing",
                    "topology": topology.topology_id,
                    "binding": vertex_binding,
                }
            ),
        )

    if edge_count == 0 or unit_edges:
        edge_pairing = EuclideanPairing()
    else:
        edge_diag = jnp.broadcast_to(
            conductances.astype(real_dtype)[:, None], (edge_count, edge_rank)
        )
        edge_pairing = DiagonalPairing(
            edge_diag,
            pairing_id=canonical_fingerprint(
                {
                    "kind": "graph-sheaf-edge-pairing",
                    "topology": topology.topology_id,
                    "binding": edge_binding,
                }
            ),
        )

    vertex_space = ArraySpace(
        (node_count, vertex_rank),
        dtype=dtype,
        pairing=vertex_pairing,
        space_id=canonical_fingerprint(
            {
                "kind": "graph-sheaf-space",
                "degree": 0,
                "topology": topology.topology_id,
                "rank": vertex_rank,
                "dtype": dtype.str,
                "pairing": vertex_pairing.pairing_id,
            }
        ),
    )
    edge_space = ArraySpace(
        (edge_count, edge_rank),
        dtype=dtype,
        pairing=edge_pairing,
        space_id=canonical_fingerprint(
            {
                "kind": "graph-sheaf-space",
                "degree": 1,
                "topology": topology.topology_id,
                "rank": edge_rank,
                "dtype": dtype.str,
                "pairing": edge_pairing.pairing_id,
            }
        ),
    )
    return vertex_space, edge_space


def graph_to_coefficient_system(
    graph: GraphIR,
    transports: ArrayLike,
    /,
    *,
    edge_weights: ArrayLike | None = None,
    edge_weight_key: str | None = None,
    node_measure: GraphNodeMeasure | ArrayLike = "uniform",
    fiber_metrics: ArrayLike | None = None,
    edge_semantics: GraphEdgeSemantics = "reciprocal",
    key: str | None = None,
) -> CoefficientSystem:
    """Build a cellular sheaf ``CoefficientSystem`` over a ``GraphIR``.

    Canonical undirected edges follow ``graph_to_cochain_complex`` ordering
    (``u < v``). ``transports`` accepts either ``(E, d, d)`` endpoint parallel
    transports ``P_{v -> u}`` (mapping ``F_{u <= e} = I_d``,
    ``F_{v <= e} = P_{v -> u}``) or ``(2E, d_e, d_v)`` explicit per-incidence
    restriction maps. Supply ``key`` for traced / JIT construction.
    """
    if key is not None:
        if not isinstance(key, str):
            raise TypeError("key must be a string or None.")
        if not key:
            raise ValueError("key must be nonempty.")
    topology, conductances, unit_edges = _canonical_graph_one_complex(
        graph, edge_weights, edge_weight_key, edge_semantics
    )
    node_count = topology.entity_sets[0].count
    edge_count = topology.entity_sets[1].count
    routes = _expand_graph_transports(transports, edge_count)
    edge_rank, vertex_rank = routes.shape[1], routes.shape[2]
    measure, uniform_measure = _resolve_graph_node_measure(
        node_measure, topology, conductances
    )
    metrics: Array | None = None
    dtype_inputs: list[DTypeLike] = [
        routes.dtype,
        conductances.dtype,
        measure.dtype,
        jnp.float64,
    ]
    if fiber_metrics is not None:
        metrics = _as_numeric_inexact(fiber_metrics, "fiber_metrics")
        if metrics.shape != (node_count, vertex_rank, vertex_rank):
            raise ValueError(
                f"fiber_metrics must have shape {(node_count, vertex_rank, vertex_rank)}; "
                f"got {metrics.shape}."
            )
        dtype_inputs.append(metrics.dtype)
    dtype = np.dtype(join_precision_dtype(*dtype_inputs))
    routes = routes.astype(dtype)

    traced = any(
        isinstance(leaf, jax.core.Tracer)
        for leaf in jax.tree.leaves((routes, conductances, measure, metrics))
    )
    if key is None:
        if traced:
            raise ValueError(
                "Traced coefficient construction requires an explicit stable key."
            )
        vertex_binding: str | dict[str, object] = array_tree_fingerprint(
            (measure, metrics)
        )
        edge_binding: str | dict[str, object] = array_tree_fingerprint(conductances)
    else:
        vertex_binding = key
        edge_binding = key

    vertex_space, edge_space = _graph_sheaf_spaces(
        topology,
        measure,
        conductances,
        metrics,
        vertex_rank=vertex_rank,
        edge_rank=edge_rank,
        uniform_measure=uniform_measure,
        unit_edges=unit_edges,
        dtype=dtype,
        vertex_binding=vertex_binding,
        edge_binding=edge_binding,
    )
    return CoefficientSystem(
        topology,
        (routes,),
        spaces=(vertex_space, edge_space),
        key=key,
    )


def _cubical_wrap_routes(cubical: CubicalCellComplex, /) -> tuple[np.ndarray, ...]:
    offsets = cubical.orientation_offsets
    wraps: list[np.ndarray] = []
    for degree, incidence in enumerate(cubical.topology.incidences):
        relation = incidence.relation
        source = np.asarray(relation.source_indices)
        target = np.asarray(relation.target_indices)
        valid = np.asarray(relation.valid)
        signs = np.asarray(incidence.signs)
        value = np.zeros((source.size, len(cubical.shape)), dtype=np.int32)
        for upper_orientation_index, upper_axes in enumerate(
            cubical.orientations[degree + 1]
        ):
            upper_start = offsets[degree + 1][upper_orientation_index]
            upper_end = upper_start + int(
                np.prod(cubical.orientation_shapes[degree + 1][upper_orientation_index])
            )
            upper_routes = valid & (target >= upper_start) & (target < upper_end)
            for position, axis in enumerate(upper_axes):
                if not cubical.periodic[axis]:
                    continue
                lower_axes = upper_axes[:position] + upper_axes[position + 1 :]
                lower_index = cubical.orientations[degree].index(lower_axes)
                lower_start = offsets[degree][lower_index]
                lower_end = lower_start + int(
                    np.prod(cubical.orientation_shapes[degree][lower_index])
                )
                selected = np.flatnonzero(
                    upper_routes
                    & (source >= lower_start)
                    & (source < lower_end)
                    & (signs == (-1) ** position)
                )
                upper_coordinates = np.asarray(cubical.cell_multi_indices[degree + 1])[
                    target[selected]
                ]
                value[
                    selected[upper_coordinates[:, axis] == cubical.shape[axis] - 1], axis
                ] = 1
        wraps.append(value)
    return tuple(wraps)


def bloch_coefficient_system(
    cubical: CubicalCellComplex,
    wavevector: ArrayLike,
    /,
    *,
    periods: ArrayLike | None = None,
    spaces: Sequence[AbstractVectorSpace] | None = None,
    key: str | None = None,
) -> CoefficientSystem:
    """Quasi-periodic quotient routes with nontrivial wrap holonomy.

    ``wavevector`` has inverse-length units; default periods are the cell counts
    (unit spacing). Values on a wrapped upper face acquire exp(+i k L).
    """
    if not isinstance(cubical, CubicalCellComplex):
        raise TypeError("cubical must be CubicalCellComplex.")
    if not all(cubical.periodic):
        raise ValueError("Bloch coefficients require periodic axes.")
    wave = jnp.asarray(wavevector, dtype=jnp.float64)
    lengths = jnp.asarray(
        cubical.shape if periods is None else periods, dtype=jnp.float64
    )
    if wave.shape != (cubical.topology.dimension,) or lengths.shape != wave.shape:
        raise ValueError("Wavevector and periods require one entry per cubical axis.")
    wave = eqx.error_if(wave, jnp.any(~jnp.isfinite(wave)), "Wavevector must be finite.")
    lengths = eqx.error_if(
        lengths,
        jnp.any(~jnp.isfinite(lengths)) | jnp.any(lengths <= 0),
        "Periods must be finite and positive.",
    )
    transports = tuple(
        jnp.exp(1j * (jnp.asarray(wrap) @ (wave * lengths)))
        for wrap in _cubical_wrap_routes(cubical)
    )
    return CoefficientSystem(cubical.topology, transports, spaces=spaces, key=key)


def _coface_stars(
    topology: CellComplexTopology, coface_degree: int, /, *, lowest_degree: int = 0
) -> tuple[tuple[set[int], ...], ...]:
    """Close each cell's selected-degree cofaces through native incidences."""
    stars: list[tuple[set[int], ...]] = [
        tuple() for _ in topology.entity_sets[: coface_degree + 1]
    ]
    stars[-1] = tuple({cell} for cell in range(topology.entity_sets[coface_degree].count))
    for degree in range(coface_degree - 1, lowest_degree - 1, -1):
        current = tuple(set() for _ in range(topology.entity_sets[degree].count))
        incidence = topology.incidences[degree]
        for source, target, valid in zip(
            np.asarray(incidence.relation.source_indices),
            np.asarray(incidence.relation.target_indices),
            np.asarray(incidence.relation.valid),
            strict=True,
        ):
            if valid:
                current[int(source)].update(stars[degree + 1][int(target)])
        stars[degree] = current
    return tuple(stars)


def _orientation_dual_edges(
    topology: CellComplexTopology, /
) -> list[tuple[int, int, int, int]]:
    """Admit manifold top-face gluings and their orientation character."""
    top = topology.incidences[-1]
    face_routes: dict[int, list[tuple[int, int]]] = {}
    for lower, upper, sign, valid in zip(
        np.asarray(top.relation.source_indices),
        np.asarray(top.relation.target_indices),
        np.asarray(top.signs),
        np.asarray(top.relation.valid),
        strict=True,
    ):
        if valid:
            face_routes.setdefault(int(lower), []).append((int(upper), int(sign)))
    dual_edges: list[tuple[int, int, int, int]] = []
    for face, occurrences in face_routes.items():
        if len(occurrences) > 2:
            raise ValueError("Orientation coefficients require manifold top-face stars.")
        if len(occurrences) == 2:
            (left, a), (right, b) = occurrences
            dual_edges.append((face, left, right, -a * b))
    return dual_edges


def _orientation_face_membership(
    topology: CellComplexTopology, degree: int, cell_count: int, /
) -> tuple[set[int], ...]:
    if degree == topology.dimension:
        return tuple(set() for _ in range(cell_count))
    if degree == topology.dimension - 1:
        return tuple({cell} for cell in range(cell_count))
    return _coface_stars(topology, topology.dimension - 1, lowest_degree=degree)[degree]


def _extend_orientation_frame(
    frame: dict[int, int], pending: list[int], neighbor: int, expected: int, /
) -> None:
    """Require path-independent local orientation before extending a frame."""
    if neighbor in frame:
        if frame[neighbor] != expected:
            raise ValueError(
                "A cell star has orientation holonomy; subdivide nonregular attaching cells first."
            )
    else:
        frame[neighbor] = expected
        pending.append(neighbor)


def _incident_dual_edges(
    top_cell_count: int, dual_edges: list[tuple[int, int, int, int]], /
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Index dual gluing edges by incident top cell in deterministic edge order."""
    incident: list[list[tuple[int, int, int]]] = [[] for _ in range(top_cell_count)]
    for face, left, right, parity in dual_edges:
        incident[left].append((face, right, parity))
        if right != left:
            incident[right].append((face, left, parity))
    return tuple(tuple(edges) for edges in incident)


def _walk_orientation_star(
    star: set[int],
    faces: set[int],
    incident_dual_edges: tuple[tuple[tuple[int, int, int], ...], ...],
    /,
) -> dict[int, int]:
    if not star:
        raise ValueError("Orientation system requires a pure manifold cell complex.")
    root = min(star)
    frame = {root: 1}
    pending = [root]
    while pending:
        top_cell = pending.pop()
        for face, neighbor, parity in incident_dual_edges[top_cell]:
            if face not in faces:
                continue
            _extend_orientation_frame(frame, pending, neighbor, frame[top_cell] * parity)
    if set(frame) != star:
        raise ValueError("Orientation system requires connected local manifold stars.")
    return frame


def _orientation_frames(
    topology: CellComplexTopology, /
) -> tuple[tuple[dict[int, int], ...], ...]:
    stars = _coface_stars(topology, topology.dimension)
    dual_edges = _orientation_dual_edges(topology)
    incident_dual_edges = _incident_dual_edges(
        topology.entity_sets[topology.dimension].count, dual_edges
    )
    frames: list[tuple[dict[int, int], ...]] = []
    for degree, degree_stars in enumerate(stars):
        face_membership = _orientation_face_membership(
            topology, degree, len(degree_stars)
        )
        degree_frames = tuple(
            _walk_orientation_star(star, face_membership[cell], incident_dual_edges)
            for cell, star in enumerate(degree_stars)
        )
        frames.append(degree_frames)
    return tuple(frames)


def _polygon_orientation_system(topology: CellComplexTopology, /) -> CoefficientSystem:
    """Orientation character for a one-vertex polygon presentation of a surface.

    Paired polygon sides with equal incidence signs reverse local orientation;
    opposite signs preserve it. Attaching occurrences remain separate routes.
    """
    edges, faces = topology.incidences
    edge_targets = np.asarray(edges.relation.target_indices)
    edge_signs = np.asarray(edges.signs)
    edge_valid = np.asarray(edges.relation.valid)
    face_sources = np.asarray(faces.relation.source_indices)
    face_signs = np.asarray(faces.signs)
    face_valid = np.asarray(faces.relation.valid)
    edge_maps = np.ones(edges.relation.route_shape, dtype=np.float64)
    face_maps = np.ones(faces.relation.route_shape, dtype=np.float64)
    for edge in range(topology.entity_sets[1].count):
        endpoints = np.flatnonzero(edge_valid & (edge_targets == edge))
        occurrences = np.flatnonzero(face_valid & (face_sources == edge))
        if (
            endpoints.size != 2
            or occurrences.size != 2
            or set(edge_signs[endpoints]) != {-1.0, 1.0}
        ):
            raise ValueError(
                "A surface polygon presentation requires paired sides and closed oriented edges."
            )
        orientation_character = -face_signs[occurrences[0]] * face_signs[occurrences[1]]
        edge_maps[endpoints[edge_signs[endpoints] > 0]] = orientation_character
        face_maps[occurrences[1]] = orientation_character
    return CoefficientSystem(topology, (edge_maps, face_maps))


def orientation_coefficient_system(topology: CellComplexTopology, /) -> CoefficientSystem:
    """Canonical orientation local system from signed manifold face gluings."""
    if not isinstance(topology, CellComplexTopology):
        raise TypeError("topology must be CellComplexTopology.")
    if topology.dimension == 0:
        return CoefficientSystem(topology, ())
    if (
        topology.dimension == 2
        and topology.entity_sets[0].count == topology.entity_sets[2].count == 1
    ):
        return _polygon_orientation_system(topology)
    frames = _orientation_frames(topology)
    transports: list[np.ndarray] = []
    for degree, incidence in enumerate(topology.incidences):
        value = np.ones(incidence.relation.route_shape, dtype=np.float64)
        for route, (lower, upper, valid) in enumerate(
            zip(
                np.asarray(incidence.relation.source_indices),
                np.asarray(incidence.relation.target_indices),
                np.asarray(incidence.relation.valid),
                strict=True,
            )
        ):
            if valid:
                lower_frame = frames[degree][int(lower)]
                upper_frame = frames[degree + 1][int(upper)]
                common = min(upper_frame)
                value[route] = lower_frame[common] * upper_frame[common]
        transports.append(value)
    return CoefficientSystem(topology, transports)


__all__ = [
    "CoefficientSystem",
    "CurvatureEvidence",
    "SheafNormalization",
    "twisted_differential",
    "curvature_evidence",
    "bloch_coefficient_system",
    "orientation_coefficient_system",
    "sheaf_laplacian",
    "normalized_sheaf_laplacian",
    "graph_to_coefficient_system",
]
