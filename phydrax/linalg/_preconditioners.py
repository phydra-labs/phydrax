#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Callable, Sequence
from typing import (
    Any,
    assert_never,
    ClassVar,
    final,
    Protocol,
    runtime_checkable,
    TYPE_CHECKING,
)

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import PyTree

from .._differentiation import ComponentAuthority
from .._dtype_names import format_embeds, precision_dtype_name, strictly_narrower
from .._fingerprint import canonical_fingerprint
from .._model._component import AbstractComponentSlot
from .._trainable import fixed_field, NonTrainableState
from ..typing import checked, parse
from ._costs import _array_tree_storage_bytes, PreconditionerCostEstimate
from ._dense_inverse import dense_inverse
from ._local_blocks import (
    LocalBlockFactorization,
    prepare_local_block_factorization,
    solve_local_blocks,
)
from ._materialization import MaterializationPolicy
from ._operators import AbstractLinearOperator
from ._precision_scaling import (
    default_exponent_bias,
    power_of_two_scale_tree,
    power_of_two_unscale_tree,
    PrecisionCastScaling,
)
from ._preconditioner_properties import PreconditionerProperties
from ._properties import PropertyEvidence
from ._spaces import (
    _coordinate_dtype,
    _coordinate_pairing_weights,
    _has_diagonal_pairing,
    _has_euclidean_pairing,
    AbstractVectorSpace,
    ArraySpace,
)


if TYPE_CHECKING:
    from ._policies import LinearSolvePolicy
    from ._prepared import PreparedLinearSolve
    from ._problems import LeastSquaresProblem, LinearSystem
    from ._results import LinearSolveResult


def _inexact(value: ArrayLike, /) -> Array:
    array = jnp.asarray(value)
    return array if jnp.issubdtype(array.dtype, jnp.inexact) else array.astype("float64")


def _validated(value: Array, invalid: Array, message: str, /) -> Array:
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(value, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return value


def _coerce_coefficients(
    value: Array,
    space: AbstractVectorSpace,
    name: str,
    /,
) -> Array:
    space_dtype = _coordinate_dtype(space)
    result_dtype = np.dtype(
        jax.dtypes.canonicalize_dtype(jnp.result_type(value.dtype, space_dtype))
    )
    if result_dtype != space_dtype:
        raise TypeError(
            f"{name} acting on {space_dtype} coordinates would produce {result_dtype} coordinates."
        )
    return value.astype(space_dtype)


def _fixed_linear_properties(
    *,
    self_adjoint: bool = False,
    positive_definite: bool = False,
    evidence: PropertyEvidence = "construction",
) -> PreconditionerProperties:
    claims = {
        "linear": True,
        "stationary": True,
        "self_adjoint": bool(self_adjoint),
        "positive_definite": bool(positive_definite),
    }
    return PreconditionerProperties(
        **claims,
        evidence={name: evidence for name, claimed in claims.items() if claimed},
    )


def _prepared_action_cost(
    action: Any,
    setup_operator: AbstractLinearOperator,
    /,
    *,
    apply_workspace_multiplier: int = 1,
    reason: str = "supplied prepared action storage and apply workspace",
) -> PreconditionerCostEstimate:
    if not isinstance(setup_operator, AbstractLinearOperator):
        raise TypeError("setup_operator must be an AbstractLinearOperator.")
    if not action.space.compatible(setup_operator.source):
        raise ValueError("Prepared action and setup operator spaces must match.")
    storage = _array_tree_storage_bytes(action)
    return PreconditionerCostEstimate(
        component=action.preconditioner_id,
        storage_bytes=storage,
        apply_workspace_bytes_per_rhs=(
            apply_workspace_multiplier
            * setup_operator.source.size
            * _coordinate_dtype(setup_operator.source).itemsize
        ),
        reason=reason,
    )


class AbstractPreconditioner(AbstractComponentSlot):
    """Prepared approximate inverse with explicit source-space semantics.

    The base is the neutral `ACCELERATOR` slot of Krylov and fixed-point solvers:
    an accelerator may change how fast a solve converges but never the equation
    it solves, because every solver re-evaluates the original operator residual.
    `space` and `properties` are FIXED. Analytic implementations are fixed
    `NonTrainableState` leaves; composites (precision cast, multigrid levels,
    subspace-correction terms, block factorizations) stay neutral so a learned
    child implementation keeps its PARAMETER arrays. A learned implementation
    holds its model as a dynamic child and never claims `linear` without
    construction evidence.
    """

    component_authority: ClassVar[ComponentAuthority] = ComponentAuthority.ACCELERATOR
    slot_semantic_id: ClassVar[str] = "phydrax.linalg.preconditioner"

    space: AbstractVectorSpace = fixed_field()
    properties: PreconditionerProperties = fixed_field()
    preconditioner_id: str = eqx.field(static=True)

    @property
    def preparation_failed(self) -> Array:
        """Native failure evidence for solve-status propagation.

        Actions with fallible numerical preparation override this flag. A
        failure-bearing action must return invalid values, not successful
        zeros or identity, if evaluated before the solve owner rejects it.
        """
        return jnp.asarray(False, dtype=jnp.bool_)

    @abc.abstractmethod
    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        raise NotImplementedError


@runtime_checkable
class _AdjointApplicablePreconditioner(Protocol):
    def apply_adjoint(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]: ...


def _supports_adjoint_action(action: AbstractPreconditioner, /) -> bool:
    """Whether ``action`` explicitly supplies an adjoint (unwrapping precision casts)."""
    if isinstance(action, PrecisionCastPreconditioner):
        return _supports_adjoint_action(action.inner)
    return isinstance(action, _AdjointApplicablePreconditioner)


def _apply_adjoint_action(
    action: AbstractPreconditioner,
    residual: PyTree[Any],
    /,
    *,
    iteration: ArrayLike | None = None,
) -> PyTree[Array]:
    """Apply the adjoint of ``action``, preserving precision-cast lowering."""
    if isinstance(action, PrecisionCastPreconditioner):
        return action._apply_cast(
            lambda lowered: _apply_adjoint_action(
                action.inner,
                lowered,
                iteration=iteration,
            ),
            residual,
        )
    if isinstance(action, _AdjointApplicablePreconditioner):
        return action.apply_adjoint(residual, iteration=iteration)
    raise TypeError("Adjoint preconditioner application requires an adjoint action.")


class _TransposePreconditioner(AbstractPreconditioner):
    """Algebraic coordinate transpose of an adjoint-capable or self-adjoint action."""

    inner: AbstractPreconditioner

    def __init__(self, inner: AbstractPreconditioner, /) -> None:
        if not (
            _supports_adjoint_action(inner) or inner.properties.certifies("self_adjoint")
        ):
            raise TypeError(
                "A transposed preconditioner requires an adjoint or self-adjoint action."
            )
        self.inner = inner
        self.space = inner.space
        if _has_euclidean_pairing(inner.space):
            self.properties = inner.properties
        elif inner.properties.linear and inner.properties.stationary:
            self.properties = _fixed_linear_properties(
                self_adjoint=False,
                positive_definite=False,
                evidence="transformed",
            )
        else:
            self.properties = PreconditionerProperties(
                linear=inner.properties.linear,
                stationary=inner.properties.stationary,
            )
        self.preconditioner_id = canonical_fingerprint(
            {"kind": "transpose-preconditioner", "inner": inner.preconditioner_id}
        )

    @property
    def preparation_failed(self) -> Array:
        return self.inner.preparation_failed

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        inner = self.inner
        # JAX cotangents use the algebraic coordinate transpose:
        # M^* = G^-1 M_c^H G => M_c^T r = conj(G M^* G^-1 conj(r)).
        conjugated = jax.tree.map(jnp.conj, residual)
        euclidean = _has_euclidean_pairing(self.space)
        argument = conjugated if euclidean else self.space.inverse_riesz(conjugated)
        if _supports_adjoint_action(inner):
            image = _apply_adjoint_action(inner, argument, iteration=iteration)
        elif inner.properties.certifies("self_adjoint"):
            image = inner.apply(argument, iteration=iteration)
        else:
            raise TypeError(
                "A transposed preconditioner requires an adjoint or self-adjoint action."
            )
        weighted = image if euclidean else self.space.riesz(image)
        return jax.tree.map(jnp.conj, weighted)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        if isinstance(self.inner, _CostedPreconditioner):
            return self.inner.cost_for(setup_operator, materialization=materialization)
        return _prepared_action_cost(self, setup_operator)


@final
class _AdjointPreconditioner(AbstractPreconditioner):
    """Hermitian adjoint of an action that explicitly supplies its adjoint."""

    inner: AbstractPreconditioner

    def __init__(self, inner: AbstractPreconditioner, /) -> None:
        if not _supports_adjoint_action(inner):
            raise TypeError("An adjoint preconditioner requires an adjoint action.")
        self.inner = inner
        self.space = inner.space
        self.properties = inner.properties
        self.preconditioner_id = canonical_fingerprint(
            {"kind": "adjoint-preconditioner", "inner": inner.preconditioner_id}
        )

    @property
    def preparation_failed(self) -> Array:
        return self.inner.preparation_failed

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        return _apply_adjoint_action(self.inner, residual, iteration=iteration)

    def apply_adjoint(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        return self.inner.apply(residual, iteration=iteration)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        if isinstance(self.inner, _CostedPreconditioner):
            return self.inner.cost_for(setup_operator, materialization=materialization)
        return _prepared_action_cost(self, setup_operator)


@runtime_checkable
class _CostedPreconditioner(Protocol):
    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate: ...


@final
class PrecisionCastPreconditioner(AbstractPreconditioner):
    """High-coordinate adapter around one lower-precision prepared action."""

    inner: AbstractPreconditioner
    compute_dtype: str = eqx.field(static=True)
    scaling: PrecisionCastScaling = eqx.field(static=True)

    @checked
    def __init__(
        self,
        inner: AbstractPreconditioner,
        space: AbstractVectorSpace,
        compute_dtype: DTypeLike,
        /,
        *,
        scaling: PrecisionCastScaling = "power-of-two",
    ) -> None:
        scaling_ = parse(scaling, PrecisionCastScaling, "scaling")
        compute_name = precision_dtype_name(compute_dtype)
        default_exponent_bias(compute_name)
        coord_dtype = _coordinate_dtype(space)
        if not format_embeds(compute_name, coord_dtype):
            raise ValueError(
                f"PrecisionCastPreconditioner compute_dtype {compute_name!r} does not "
                f"embed in space coordinate dtype {coord_dtype.name!r}."
            )
        if inner.space.size != space.size:
            raise ValueError(
                f"PrecisionCastPreconditioner inner space size ({inner.space.size}) "
                f"must match space size ({space.size})."
            )
        inner_dtype = _coordinate_dtype(inner.space)
        if inner_dtype.name != compute_name:
            raise ValueError(
                "PrecisionCastPreconditioner inner space coordinate dtype "
                f"({inner_dtype.name!r}) must match compute_dtype ({compute_name!r})."
            )
        if jax.tree.structure(inner.space.structure()) != jax.tree.structure(
            space.structure()
        ):
            raise ValueError(
                "PrecisionCastPreconditioner inner space PyTree structure must match "
                "space structure."
            )
        self.inner = inner
        self.space = space
        self.compute_dtype = compute_name
        self.scaling = scaling_
        self.properties = inner.properties
        self.preconditioner_id = canonical_fingerprint(
            {
                "kind": "precision-cast-preconditioner",
                "inner": inner.preconditioner_id,
                "space": space.space_id,
                "compute_dtype": self.compute_dtype,
                "scaling": scaling_,
            }
        )

    @property
    def preparation_failed(self) -> Array:
        return self.inner.preparation_failed

    def _uses_power_of_two_scaling(self) -> bool:
        match self.scaling:
            case "none":
                return False
            case "power-of-two":
                # Scale linear and linear-solve actions so small residuals do not
                # underflow in float16/bfloat16, while leaving inhomogeneous
                # learned nonlinear preconditioners unscaled.
                return self.inner.properties.certifies("linear") or isinstance(
                    self.inner, LinearSolvePreconditioner
                )
            case _:
                assert_never(self.scaling)

    def _apply_cast(
        self,
        fn: Callable[[PyTree[Array]], PyTree[Array]],
        residual: PyTree[Any],
        /,
    ) -> PyTree[Array]:
        validated = self.space.validate(residual)
        coord_dtype = _coordinate_dtype(self.space)
        if self._uses_power_of_two_scaling():
            lowered, exponent = power_of_two_scale_tree(
                validated,
                target_dtype=self.compute_dtype,
            )
            solved = fn(lowered)
            restored = power_of_two_unscale_tree(
                solved,
                exponent,
                output_dtype=coord_dtype,
            )
        else:
            lowered = jax.tree.map(
                lambda leaf: leaf.astype(self.compute_dtype),
                validated,
            )
            solved = fn(lowered)
            restored = jax.tree.map(
                lambda leaf: leaf.astype(coord_dtype),
                solved,
            )
        return self.space.validate(restored)

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        return self._apply_cast(
            lambda lowered: self.inner.apply(lowered, iteration=iteration),
            residual,
        )


class IdentityPreconditioner(AbstractPreconditioner, NonTrainableState):
    @checked
    def __init__(self, space: AbstractVectorSpace, /) -> None:
        self.space = space
        self.properties = _fixed_linear_properties(
            self_adjoint=True,
            positive_definite=True,
            evidence="construction",
        )
        self.preconditioner_id = canonical_fingerprint(
            {"kind": "identity", "space": space.space_id}
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        return self.space.validate(residual)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(self, setup_operator)


class DiagonalPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Jacobi inverse prepared from a nonzero canonical diagonal."""

    inverse_diagonal: Array

    def __init__(
        self,
        diagonal: ArrayLike,
        /,
        *,
        space: AbstractVectorSpace | None = None,
        positive_definite: bool | None = None,
        preconditioner_id: str | None = None,
    ) -> None:
        values = _inexact(diagonal)
        if values.ndim != 1:
            raise ValueError("diagonal must be one-dimensional.")
        values = _validated(
            values,
            jnp.any(~jnp.isfinite(values)) | jnp.any(values == 0),
            "diagonal entries must be finite and nonzero.",
        )
        space_ = ArraySpace(values.shape, dtype=values.dtype) if space is None else space
        if not isinstance(space_, AbstractVectorSpace) or space_.size != values.size:
            raise ValueError("space size must match the diagonal length.")
        values = _coerce_coefficients(values, space_, "diagonal")
        if positive_definite is None:
            positive_test = (
                not jnp.issubdtype(values.dtype, jnp.complexfloating)
                and _has_diagonal_pairing(space_)
                and jnp.all(values > 0.0)
            )
            positive = (
                False
                if isinstance(positive_test, jax_core.Tracer)
                else bool(positive_test)
            )
        else:
            positive = bool(positive_definite)
        self.inverse_diagonal = jnp.reciprocal(values)
        self.space = space_
        self.properties = _fixed_linear_properties(
            self_adjoint=positive
            or (
                not jnp.issubdtype(values.dtype, jnp.complexfloating)
                and _has_diagonal_pairing(space_)
            ),
            positive_definite=positive,
            evidence="asserted" if positive_definite is not None else "verified",
        )
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "diagonal",
            space_,
            extra={"size": values.size},
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        coordinates = self.space.flatten(residual)
        return self.space.unflatten(self.inverse_diagonal * coordinates)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(self, setup_operator)


class BlockDiagonalPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Prepared inverse of independent dense canonical-coordinate blocks."""

    inverse_blocks: tuple[Array, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        blocks: Sequence[ArrayLike],
        /,
        *,
        space: AbstractVectorSpace,
        positive_definite: bool = False,
        preconditioner_id: str | None = None,
    ) -> None:
        matrices = tuple(jnp.asarray(block) for block in blocks)
        if not matrices:
            raise ValueError("blocks must contain at least one matrix.")
        sizes: list[int] = []
        inverses: list[Array] = []
        for original in matrices:
            if original.ndim != 2 or original.shape[0] != original.shape[1]:
                raise ValueError("Each block must be a square matrix.")
            matrix = _coerce_coefficients(original, space, "block")
            matrix = _validated(
                matrix,
                jnp.any(~jnp.isfinite(matrix)),
                "Preconditioner blocks must contain only finite values.",
            )
            inverse = dense_inverse(matrix, positive_definite=positive_definite)
            inverse = _validated(
                inverse,
                jnp.any(~jnp.isfinite(inverse)),
                "Every preconditioner block must be nonsingular.",
            )
            sizes.append(matrix.shape[0])
            inverses.append(inverse)
        if sum(sizes) != space.size:
            raise ValueError("Block dimensions must partition the preconditioner space.")
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        self.space = space
        self.inverse_blocks = tuple(inverses)
        self.offsets = tuple(offsets)
        self.properties = _fixed_linear_properties(
            self_adjoint=positive_definite,
            positive_definite=positive_definite,
            evidence="asserted" if positive_definite else "construction",
        )
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "block-diagonal",
            space,
            extra={"sizes": sizes},
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        coordinates = self.space.flatten(residual)
        pieces = tuple(
            inverse @ coordinates[start:stop]
            for inverse, start, stop in zip(
                self.inverse_blocks,
                self.offsets[:-1],
                self.offsets[1:],
                strict=True,
            )
        )
        return self.space.unflatten(jnp.concatenate(pieces))

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(self, setup_operator)


class LocalBlockPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Prepared inverse of homogeneous local blocks without explicit inverses."""

    factorization: LocalBlockFactorization
    relaxation: float = eqx.field(static=True)
    space: AbstractVectorSpace

    def __init__(
        self,
        blocks: ArrayLike,
        /,
        *,
        space: AbstractVectorSpace | None = None,
        positive_definite: bool = False,
        relaxation: float = 1.0,
        preconditioner_id: str | None = None,
    ) -> None:
        matrices = _inexact(blocks)
        if (
            matrices.ndim != 3
            or matrices.shape[1] != matrices.shape[2]
            or any(size < 1 for size in matrices.shape)
        ):
            raise ValueError("blocks must contain nonempty equal-sized square matrices.")
        num_blocks, block_size, _ = map(int, matrices.shape)
        space_ = (
            ArraySpace((num_blocks, block_size), dtype=matrices.dtype)
            if space is None
            else space
        )
        if (
            not isinstance(space_, AbstractVectorSpace)
            or space_.size != num_blocks * block_size
        ):
            raise ValueError("space size must match the local block coordinates.")
        matrices = _coerce_coefficients(matrices, space_, "local blocks")
        relaxation_ = float(relaxation)
        if not np.isfinite(relaxation_) or relaxation_ <= 0.0:
            raise ValueError("relaxation must be finite and positive.")
        positive = bool(positive_definite)
        if positive and not _has_diagonal_pairing(space_):
            raise ValueError(
                "positive-definite local blocks require a coordinate-diagonal pairing."
            )
        metric_weights = (
            _coordinate_pairing_weights(space_).reshape((num_blocks, block_size))
            if positive
            else None
        )
        factorization = prepare_local_block_factorization(
            matrices,
            positive_definite=positive,
            metric_weights=metric_weights,
        )
        checked_factors = _validated(
            factorization.factors,
            jnp.any(factorization.failed_blocks),
            "Every local preconditioner block must be finite and nonsingular.",
        )
        factorization = eqx.tree_at(
            lambda state: state.factors,
            factorization,
            checked_factors,
        )

        self.factorization = factorization
        self.relaxation = relaxation_
        self.space = space_
        self.properties = _fixed_linear_properties(
            self_adjoint=positive,
            positive_definite=positive,
            evidence="asserted" if positive else "construction",
        )
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "local-block",
            space_,
            extra={
                "num_blocks": num_blocks,
                "block_size": block_size,
                "positive_definite": positive,
                "relaxation": relaxation_,
            },
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        coordinates = self.space.flatten(self.space.validate(residual))
        grouped = coordinates.reshape(
            (
                self.factorization.num_blocks,
                self.factorization.block_size,
            )
        )
        solution, failed = solve_local_blocks(self.factorization, grouped)
        solution = _validated(
            solution,
            failed,
            "Local block preconditioner application failed.",
        )
        return self.space.unflatten((self.relaxation * solution).reshape((-1,)))

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(
            self,
            setup_operator,
            apply_workspace_multiplier=3,
            reason="local block factors, pivots, and solve workspace",
        )


class IncompleteFactorizationPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Triangular-factor approximate inverse, suitable for ILU/IC factors."""

    lower: Array
    upper: Array
    unit_lower: bool = eqx.field(static=True)

    def __init__(
        self,
        lower: ArrayLike,
        upper: ArrayLike,
        /,
        *,
        space: AbstractVectorSpace | None = None,
        unit_lower: bool = False,
        positive_definite: bool = False,
        preconditioner_id: str | None = None,
    ) -> None:
        lower_ = _inexact(lower)
        upper_ = _inexact(upper)
        if (
            lower_.ndim != 2
            or upper_.shape != lower_.shape
            or lower_.shape[0] != lower_.shape[1]
        ):
            raise ValueError("lower and upper must be equal-sized square matrices.")
        size = lower_.shape[0]
        space_ = (
            ArraySpace((size,), dtype=jnp.result_type(lower_, upper_))
            if space is None
            else space
        )
        if not isinstance(space_, AbstractVectorSpace) or space_.size != size:
            raise ValueError("space size must match factor dimensions.")
        lower_ = _coerce_coefficients(lower_, space_, "lower factor")
        upper_ = _coerce_coefficients(upper_, space_, "upper factor")
        lower_ = _validated(
            lower_,
            jnp.any(~jnp.isfinite(lower_))
            | ((not unit_lower) & jnp.any(jnp.diag(lower_) == 0)),
            "Incomplete lower factors must be finite and nonsingular.",
        )
        upper_ = _validated(
            upper_,
            jnp.any(~jnp.isfinite(upper_)) | jnp.any(jnp.diag(upper_) == 0),
            "Incomplete upper factors must be finite and nonsingular.",
        )
        self.space = space_
        self.lower = lower_
        self.upper = upper_
        self.unit_lower = bool(unit_lower)
        self.properties = _fixed_linear_properties(
            self_adjoint=positive_definite,
            positive_definite=positive_definite,
            evidence="asserted" if positive_definite else "construction",
        )
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "incomplete-factorization",
            space_,
            extra={"unit_lower": self.unit_lower},
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        coordinates = self.space.flatten(residual)
        intermediate = jsp.linalg.solve_triangular(
            self.lower,
            coordinates,
            lower=True,
            unit_diagonal=self.unit_lower,
        )
        solution = jsp.linalg.solve_triangular(self.upper, intermediate, lower=False)
        return self.space.unflatten(solution)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(self, setup_operator, apply_workspace_multiplier=3)


class LowRankWoodburyPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Prepared inverse of ``diag(d) + U C Vᴴ`` via Woodbury."""

    inverse_diagonal: Array
    left: Array
    right: Array
    middle_inverse: Array

    def __init__(
        self,
        diagonal: ArrayLike,
        left: ArrayLike,
        core: ArrayLike,
        /,
        *,
        right: ArrayLike | None = None,
        space: AbstractVectorSpace | None = None,
        positive_definite: bool = False,
        preconditioner_id: str | None = None,
    ) -> None:
        diagonal_ = _inexact(diagonal)
        left_ = _inexact(left)
        core_ = _inexact(core)
        right_ = left_ if right is None else _inexact(right)
        if diagonal_.ndim != 1:
            raise ValueError("diagonal must be one-dimensional.")
        size = diagonal_.size
        if (
            left_.ndim != 2
            or right_.ndim != 2
            or left_.shape[0] != size
            or right_.shape[0] != size
        ):
            raise ValueError(
                "Low-rank factors must have leading dimension len(diagonal)."
            )
        rank = left_.shape[1]
        if right_.shape[1] != rank or core_.shape != (rank, rank):
            raise ValueError("Low-rank factors and core dimensions must agree.")
        dtype = jnp.result_type(diagonal_, left_, right_, core_)
        space_ = ArraySpace((size,), dtype=dtype) if space is None else space
        if not isinstance(space_, AbstractVectorSpace) or space_.size != size:
            raise ValueError("space size must match the diagonal length.")
        diagonal_ = _coerce_coefficients(diagonal_, space_, "diagonal")
        left_ = _coerce_coefficients(left_, space_, "left factor")
        right_ = _coerce_coefficients(right_, space_, "right factor")
        core_ = _coerce_coefficients(core_, space_, "core")
        invalid_coefficients = (
            jnp.any(~jnp.isfinite(diagonal_))
            | jnp.any(~jnp.isfinite(left_))
            | jnp.any(~jnp.isfinite(right_))
            | jnp.any(~jnp.isfinite(core_))
            | jnp.any(diagonal_ == 0)
        )
        diagonal_ = _validated(
            diagonal_,
            invalid_coefficients,
            "Woodbury coefficients must be finite and the diagonal nonzero.",
        )
        inverse_diagonal = jnp.reciprocal(diagonal_)
        weighted_left = inverse_diagonal[:, None] * left_
        core_inverse = dense_inverse(core_)
        core_inverse = _validated(
            core_inverse,
            jnp.any(~jnp.isfinite(core_inverse)),
            "Woodbury core must be nonsingular.",
        )
        middle = core_inverse + jnp.conj(right_.T) @ weighted_left
        middle_inverse = dense_inverse(middle)
        middle_inverse = _validated(
            middle_inverse,
            jnp.any(~jnp.isfinite(middle_inverse)),
            "Woodbury correction system must be nonsingular.",
        )
        self.space = space_
        self.inverse_diagonal = inverse_diagonal
        self.left = left_
        self.right = right_
        self.middle_inverse = middle_inverse
        self.properties = _fixed_linear_properties(
            self_adjoint=positive_definite,
            positive_definite=positive_definite,
            evidence="asserted" if positive_definite else "construction",
        )
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "low-rank-woodbury",
            space_,
            extra={"rank": rank},
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        coordinates = self.space.flatten(residual)
        diagonal_solution = self.inverse_diagonal * coordinates
        correction_coordinates = jnp.conj(self.right.T) @ diagonal_solution
        correction = (
            self.inverse_diagonal[:, None]
            * self.left
            @ (self.middle_inverse @ correction_coordinates)
        )
        return self.space.unflatten(diagonal_solution - correction)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(self, setup_operator, apply_workspace_multiplier=3)


class OperatorPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Adapter for an already-prepared inverse action."""

    operator: AbstractLinearOperator

    @checked
    def __init__(
        self,
        operator: AbstractLinearOperator,
        /,
        *,
        positive_definite: bool = False,
        preconditioner_id: str | None = None,
    ) -> None:
        if not operator.source.compatible(operator.target) or operator.batch_shape:
            raise ValueError(
                "A preconditioning operator must be an unbatched endomorphism."
            )
        self.space = operator.source
        self.operator = operator
        positive = bool(positive_definite) or operator.properties.certifies(
            "positive_definite"
        )
        self_adjoint = positive or operator.properties.certifies("self_adjoint")
        self.properties = _fixed_linear_properties(
            self_adjoint=self_adjoint,
            positive_definite=positive,
            evidence="asserted" if positive_definite else "transformed",
        )
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "operator",
            operator.source,
            extra={"operator": operator.operator_id},
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        return self.operator.mv(residual)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return _prepared_action_cost(self, setup_operator)


def _structured_prepared_failed(prepared: Any, /) -> Array:
    from ._tree import _TreeFactorization
    from .backends._jax_structured import (
        _BandedLUState,
        _BorderedState,
        _KroneckerSumState,
        _LUState,
        _TransformDiagonalState,
        _TridiagonalState,
        _WoodburyState,
    )

    if isinstance(
        prepared,
        (_LUState, _BandedLUState, _TransformDiagonalState, _TreeFactorization),
    ):
        return jnp.any(prepared.singular)
    if isinstance(prepared, _TridiagonalState):
        return jnp.any(prepared.singular_pivots)
    if isinstance(prepared, _KroneckerSumState):
        return jnp.any(prepared.preparation_failed) | jnp.any(prepared.singular_entries)
    if isinstance(prepared, _BorderedState):
        return jnp.any(prepared.failed_blocks) | jnp.any(prepared.schur.singular)
    if isinstance(prepared, LocalBlockFactorization):
        return jnp.any(prepared.failed_blocks)
    if isinstance(prepared, _WoodburyState):
        failed = jnp.any(prepared.singular_diagonal)
        if prepared.core is not None:
            failed = failed | jnp.any(prepared.core.singular)
        if prepared.dense is not None:
            failed = failed | jnp.any(prepared.dense.singular)
        return failed
    if isinstance(prepared, tuple):
        failed = jnp.asarray(False, dtype=jnp.bool_)
        for item in prepared:
            failed = failed | _structured_prepared_failed(item)
        return failed
    return jnp.asarray(False, dtype=jnp.bool_)


def _backend_preparation_failed(state: Any, /) -> Array:
    from .backends._cudss import CudssFactorState
    from .backends._jax_dense import (
        DenseCholeskyState,
        DenseLUState,
        DenseMixedPrecisionLUState,
        DenseQRState,
    )
    from .backends._jax_structured import StructuredState
    from .backends._native_refinement import NativeRefinementState

    if isinstance(state, (DenseLUState, DenseMixedPrecisionLUState)):
        return jnp.any(state.singular)
    if isinstance(state, DenseCholeskyState):
        return jnp.any(state.invalid)
    if isinstance(state, DenseQRState):
        return jnp.any(state.rank < state.r.shape[-1])
    if isinstance(state, StructuredState):
        return _structured_prepared_failed(state.prepared)
    if isinstance(state, CudssFactorState):
        return jnp.any(
            state.zero_inertia > jnp.asarray(0, dtype=state.zero_inertia.dtype)
        )
    if isinstance(state, NativeRefinementState):
        if state.fallback_template is not None:
            return jnp.asarray(False, dtype=jnp.bool_)
        failed = _backend_preparation_failed(state.child_prepared.state)
        child_prec = state.child_prepared.preconditioning_state
        if child_prec is not None:
            failed = failed | child_prec.action.preparation_failed
        if state.transform is not None:
            transform_finite = jnp.all(
                jnp.isfinite(state.transform.left_scale)
            ) & jnp.all(jnp.isfinite(state.transform.right_scale))
            failed = failed | ~transform_finite
        return failed
    return jnp.asarray(False, dtype=jnp.bool_)


def _inverse_problem_type(
    policy: LinearSolvePolicy, /
) -> type[LinearSystem] | type[LeastSquaresProblem]:
    from ._policies import DenseQR
    from ._problems import LeastSquaresProblem, LinearSystem

    # Only unweighted, full-rank square QR denotes an inverse action.
    return (
        LeastSquaresProblem
        if isinstance(policy.method, DenseQR) and policy.rank.require_full_rank
        else LinearSystem
    )


@final
class LinearSolvePreconditioner(AbstractPreconditioner):
    """Approximate inverse backed by one prepared native linear solve."""

    operator: AbstractLinearOperator
    policy: LinearSolvePolicy
    prepared: PreparedLinearSolve

    def __init__(
        self,
        operator: AbstractLinearOperator,
        policy: LinearSolvePolicy | None = None,
        /,
        *,
        preconditioner_id: str | None = None,
        prepared: PreparedLinearSolve | None = None,
    ) -> None:
        from ._policies import LinearSolvePolicy
        from ._prepared import PreparedLinearSolve
        from ._problems import LeastSquaresProblem
        from ._runtime import prepare
        from .backends._jax_dense import DenseMixedPrecisionLUState

        if not isinstance(operator, AbstractLinearOperator):
            raise TypeError("operator must be an AbstractLinearOperator.")
        if not operator.source.compatible(operator.target) or operator.batch_shape:
            raise ValueError(
                "LinearSolvePreconditioner requires an unbatched endomorphism."
            )
        policy_ = LinearSolvePolicy() if policy is None else policy
        if not isinstance(policy_, LinearSolvePolicy):
            raise TypeError("policy must be a LinearSolvePolicy or None.")
        problem_type = _inverse_problem_type(policy_)
        if prepared is None:
            prepared_ = prepare(problem_type(operator), policy_)
        else:
            if not isinstance(prepared, PreparedLinearSolve):
                raise TypeError("prepared must be a PreparedLinearSolve or None.")
            if not isinstance(prepared.problem, problem_type):
                raise TypeError(
                    f"Inverse policy requires a prepared {problem_type.__name__} solve."
                )
            if prepared.problem.nullspace_policy is not None or (
                isinstance(prepared.problem, LeastSquaresProblem)
                and (
                    prepared.problem.weights is not None
                    or prepared.problem.regularizer is not None
                )
            ):
                raise ValueError("Inverse action requires an unmodified square problem.")
            prepared_op = prepared.problem.operator
            if not prepared_op.source.compatible(
                operator.source
            ) or not prepared_op.target.compatible(operator.target):
                raise ValueError(
                    "prepared problem operator spaces must be compatible with operator."
                )
            if prepared_op.operator_id != operator.operator_id:
                raise ValueError(
                    "prepared problem operator identity must match operator.operator_id."
                )
            if prepared_op is not operator:
                raise ValueError(
                    "Prepared factors must be bound to the supplied operator instance; refresh or bind the new coefficients first."
                )
            if prepared.plan.policy is not policy_:
                from ._plans import _policy_configuration

                if _policy_configuration(prepared.plan.policy) != _policy_configuration(
                    policy_
                ):
                    raise ValueError(
                        "prepared plan policy must match LinearSolvePreconditioner policy."
                    )
            prepared_ = prepared
        precision = prepared_.plan.policy.precision
        coord_dtype = _coordinate_dtype(operator.source)
        narrowed = isinstance(prepared_.state, DenseMixedPrecisionLUState) or (
            precision is not None
            and any(
                stage is not None and strictly_narrower(stage, coord_dtype)
                for stage in (precision.operator_dtype, precision.factorization_dtype)
            )
        )
        match prepared_.plan.backend:
            case (
                "jax-dense"
                | "jax-structured"
                | "jax-sparse"
                | "host-sparse"
                | "cudss"
                | "cudss-mgmn"
            ):
                direct = not (
                    isinstance(prepared_.state, DenseMixedPrecisionLUState)
                    and prepared_.state.maximum_refinement_steps > 0
                )
            case _:
                direct = False
        positive = (
            direct and not narrowed and operator.properties.certifies("positive_definite")
        )
        self_adjoint = positive or (
            direct and not narrowed and operator.properties.certifies("self_adjoint")
        )
        if direct:
            properties = _fixed_linear_properties(
                self_adjoint=self_adjoint,
                positive_definite=positive,
                evidence="transformed",
            )
        else:
            properties = PreconditionerProperties(
                linear=False,
                stationary=False,
            )
        self.operator = operator
        self.policy = policy_
        self.prepared = prepared_
        self.space = operator.source
        self.properties = properties
        self.preconditioner_id = _identifier(
            preconditioner_id,
            "linear-solve",
            operator.source,
            extra={
                "operator": operator.operator_id,
                "inner_plan": prepared_.plan.plan_id,
            },
        )

    @property
    def preparation_failed(self) -> Array:
        failed = _backend_preparation_failed(self.prepared.state)
        state = self.prepared.preconditioning_state
        if state is not None:
            failed = failed | state.action.preparation_failed
        return failed

    def _mask_failed_result(self, result: LinearSolveResult, /) -> PyTree[Array]:
        from ._results import LinearSolveStatus

        status = jnp.asarray(result.status, dtype=jnp.int32)
        fatal_status = (
            (status == jnp.asarray(int(LinearSolveStatus.BREAKDOWN), dtype=jnp.int32))
            | (status == jnp.asarray(int(LinearSolveStatus.SINGULAR), dtype=jnp.int32))
            | (
                status
                == jnp.asarray(int(LinearSolveStatus.NONFINITE_INPUT), dtype=jnp.int32)
            )
            | (
                status
                == jnp.asarray(int(LinearSolveStatus.NONFINITE_OUTPUT), dtype=jnp.int32)
            )
            | (
                status
                == jnp.asarray(
                    int(LinearSolveStatus.CAPABILITY_REJECTED), dtype=jnp.int32
                )
            )
            | (
                status
                == jnp.asarray(
                    int(LinearSolveStatus.INCOMPATIBLE_STRUCTURE), dtype=jnp.int32
                )
            )
            | (
                status
                == jnp.asarray(int(LinearSolveStatus.ADJOINT_FAILED), dtype=jnp.int32)
            )
        )
        failed = self.preparation_failed | jnp.any(fatal_status)
        return jax.tree.map(
            lambda leaf: jnp.where(
                failed,
                jnp.full((), jnp.nan, dtype=leaf.dtype),
                leaf,
            ),
            result.value,
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        from ._runtime import solve

        del iteration
        return self._mask_failed_result(solve(self.prepared, residual))

    def apply_adjoint(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        """Apply the adjoint linear solve reusing prepared factors and preconditioners."""
        from ._runtime import solve_adjoint
        from .backends._jax_dense import _square_qr_inverse_adjoint, DenseQRState

        del iteration
        if isinstance(self.prepared.state, DenseQRState):
            coordinates = self.space.flatten(self.space.riesz(residual))
            dual = _square_qr_inverse_adjoint(self.prepared.state, coordinates)
            failed = self.preparation_failed | ~jnp.all(jnp.isfinite(dual))
            return self.space.inverse_riesz(
                self.space.unflatten(
                    jnp.where(failed, jnp.full_like(dual, jnp.nan), dual)
                )
            )
        return self._mask_failed_result(solve_adjoint(self.prepared, residual))

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        if not setup_operator.source.compatible(self.space):
            raise ValueError("Preconditioner space must match the setup operator space.")
        storage_bytes = _array_tree_storage_bytes(self.prepared)
        if self.prepared.plan.candidates:
            candidate = self.prepared.plan.candidates[-1]
            apply_workspace = (
                candidate.solve_workspace_bytes_per_rhs
                + candidate.operator_apply_workspace_bytes_per_rhs
                + candidate.krylov_basis_bytes_per_rhs
                + candidate.preconditioner_apply_workspace_bytes_per_rhs
            )
        else:
            itemsize = _coordinate_dtype(self.space).itemsize
            apply_workspace = 2 * self.space.size * itemsize
        return PreconditionerCostEstimate(
            component=self.preconditioner_id,
            storage_bytes=storage_bytes,
            preparation_workspace_bytes=0,
            apply_workspace_bytes_per_rhs=apply_workspace,
            setup_matvec_count=0,
            accepted=True,
            reason="nested linear-solve preconditioner storage and inner solve workspace",
        )


def _identifier(
    value: str | None,
    kind: str,
    space: AbstractVectorSpace,
    /,
    *,
    extra: dict[str, Any],
) -> str:
    if value is None:
        return canonical_fingerprint(
            {"kind": kind, "space": space.space_id, "structure": extra}
        )
    identifier = str(value)
    if not identifier:
        raise ValueError("preconditioner_id must be non-empty.")
    return identifier


__all__ = [
    "AbstractPreconditioner",
    "BlockDiagonalPreconditioner",
    "DiagonalPreconditioner",
    "IdentityPreconditioner",
    "IncompleteFactorizationPreconditioner",
    "LinearSolvePreconditioner",
    "LocalBlockPreconditioner",
    "LowRankWoodburyPreconditioner",
    "OperatorPreconditioner",
]
