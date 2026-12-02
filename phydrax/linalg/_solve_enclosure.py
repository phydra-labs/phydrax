#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Host qualification of dense coordinate solves and their linear-objective pullbacks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from math import isfinite
from typing import final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint, LazyCanonicalSequence
from ..axes import AxisArray
from ._exact_proof_resources import ExactProofResourceError, ExactProofResources
from ._operators import DenseLinearOperator
from ._plans import LinearSolvePlan
from ._prepared import PreparedLinearSolve
from ._problems import LinearSystem
from ._properties import LinearCapabilityError
from ._results import (
    LinearSolveDiagnostics,
    LinearSolveProvenance,
    LinearSolveResult,
    LinearSolveStatus,
)
from ._runtime import (
    _PackedRHSLayout,
    _prepared_transform_supported,
    _require_rhs_resources,
    _unpack_value,
    solve_many,
    solve_transpose,
)
from ._spaces import _coordinate_dtype, AbstractVectorSpace
from .backends._jax_dense import DenseLUState


type _Scalar = int | float | Fraction | Decimal | str | np.integer | np.floating
type _VectorInput = Array | np.ndarray | Sequence[_Scalar]
type _MatrixInput = Array | np.ndarray | Sequence[Sequence[_Scalar]]
type _Vector = tuple[Fraction, ...]
type _Matrix = tuple[_Vector, ...]
type _Box = tuple[Fraction, Fraction]
type _Boxes = tuple[_Box, ...]
type _MatrixBoxes = tuple[_Boxes, ...]
type _CoordinateIdentity = tuple[str, str, tuple[tuple[tuple[int, ...], str], ...]]

_ZERO = Fraction(0)
_ONE = Fraction(1)
_REAL_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_DEFAULT_RESOURCES = ExactProofResources()


class LinearSolveEnclosureStatus(str, Enum):
    """Exact proof outcome, distinct from a native numerical solve status."""

    PROVED = "proved"
    PRIMAL_ONLY = "primal-only"
    INCONCLUSIVE = "inconclusive"
    RESOURCE_REFUSED = "resource-refused"
    NATIVE_CANDIDATE_FAILED = "native-candidate-failed"


@final
@dataclass(frozen=True, slots=True)
class FamilyEnclosure:
    """Weighted contraction and exact closed boxes, if the contraction is strict."""

    theta: Fraction
    boxes: _Boxes | None


@final
@dataclass(frozen=True, slots=True)
class LinearSolveEnclosureCandidate:
    """Advisory native evidence in column order (primal followed by inverse columns)."""

    status: tuple[LinearSolveStatus, ...]
    diagnostics: LinearSolveDiagnostics
    provenance: LinearSolveProvenance


@final
@dataclass(frozen=True, slots=True)
class LinearSolveEnclosure:
    """Source-bound host receipt for a represented dense linear system.

    The transpose proof is in target-dual coordinates. Matrix cotangent rows
    index the target and columns index the source. Native evidence explains
    candidate acquisition but is not evidence of the exact contraction.
    """

    status: LinearSolveEnclosureStatus
    source_id: str | None = None
    primal: FamilyEnclosure | None = None
    transpose: FamilyEnclosure | None = None
    rhs_cotangent: _Boxes | None = None
    matrix_cotangent: _MatrixBoxes | None = None
    inverse: _Matrix | None = None
    primal_center: _Vector | None = None
    transpose_center: _Vector | None = None
    primal_candidate: LinearSolveEnclosureCandidate | None = None
    transpose_candidate: LinearSolveEnclosureCandidate | None = None
    certificate_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class _SolveSource:
    source_id: str
    matrix: _Matrix
    rhs: _Vector
    seed: _Vector | None
    matrix_radius: _Matrix
    rhs_radius: _Vector
    primal_weights: _Vector
    seed_radius: _Vector | None
    transpose_weights: _Vector | None
    rhs_coordinates: np.ndarray


def _transpose(matrix: _Matrix, /) -> _Matrix:
    return tuple(zip(*matrix, strict=True))


def _dot(
    left: _Vector,
    right: _Vector,
    resources: ExactProofResources,
    /,
    *,
    absolute_left: bool = False,
) -> Fraction:
    result = _ZERO
    for a, b in zip(left, right, strict=True):
        if a and b:
            product = resources.multiply(abs(a) if absolute_left else a, b)
            result = resources.add(result, product)
    return result


def _matvec(
    matrix: _Matrix,
    vector: _Vector,
    resources: ExactProofResources,
    /,
    *,
    absolute_left: bool = False,
) -> _Vector:
    return tuple(
        _dot(row, vector, resources, absolute_left=absolute_left) for row in matrix
    )


def _square(matrix: _Matrix, n: int, /) -> bool:
    return len(matrix) == n and all(len(row) == n for row in matrix)


def _require_rationals(vector: _Vector, resources: ExactProofResources, /) -> None:
    for value in vector:
        if type(value) is not Fraction:
            raise TypeError("Exact family theorem inputs must be normalized Fractions.")
        resources.fraction(value)


def family_majorant(
    matrix: _Matrix,
    matrix_radius: _Matrix,
    inverse: _Matrix,
    resources: ExactProofResources,
    /,
) -> _Matrix:
    """Exact nonnegative majorant of ``I − R(A+E)`` for ``|E| ≤ ΔA``.

    Inputs are nonempty square banks of already normalized rational entries.
    """
    n = len(matrix)
    resources.require_dimension(n)
    if n == 0 or not all(_square(bank, n) for bank in (matrix, matrix_radius, inverse)):
        raise ValueError(
            "Family majorant requires nonempty, equally sized square matrices."
        )
    resources.require_workspace(6 * n * n)
    for bank in (matrix, matrix_radius, inverse):
        for row in bank:
            _require_rationals(row, resources)
    if any(value < 0 for row in matrix_radius for value in row):
        raise ValueError("Matrix radii must be nonnegative.")
    columns = tuple(zip(_transpose(matrix), _transpose(matrix_radius), strict=True))
    return tuple(
        tuple(
            resources.add(
                abs(
                    resources.subtract(
                        _ONE if i == j else _ZERO, _dot(row, column, resources)
                    )
                ),
                _dot(row, radius, resources, absolute_left=True),
            )
            for j, (column, radius) in enumerate(columns)
        )
        for i, row in enumerate(inverse)
    )


def enclose_family(
    matrix: _Matrix,
    rhs: _Vector,
    received: _Vector,
    inverse: _Matrix,
    weights: _Vector,
    matrix_radius: _Matrix,
    rhs_radius: _Vector,
    resources: ExactProofResources,
    /,
) -> FamilyEnclosure:
    """Replay one weighted exact family theorem using rational candidate coordinates."""
    n = len(matrix)
    resources.require_dimension(n)
    resources.require_workspace(6 * n * n + 12 * n)
    if not all(len(vector) == n for vector in (rhs, received, weights, rhs_radius)):
        raise ValueError("Family vectors must match the matrix dimension.")
    for vector in (rhs, received, weights, rhs_radius):
        _require_rationals(vector, resources)
    if any(weight <= 0 for weight in weights) or any(radius < 0 for radius in rhs_radius):
        raise ValueError("Family weights must be positive and radii nonnegative.")
    majorant = family_majorant(matrix, matrix_radius, inverse, resources)
    weighted = _matvec(majorant, weights, resources)
    theta = max(
        resources.divide(value, weight)
        for value, weight in zip(weighted, weights, strict=True)
    )
    if theta >= 1:
        return FamilyEnclosure(theta, None)

    residual = tuple(
        resources.subtract(b, image)
        for b, image in zip(rhs, _matvec(matrix, received, resources), strict=True)
    )
    uncertain_rhs = tuple(
        resources.add(radius, image)
        for radius, image in zip(
            rhs_radius,
            _matvec(matrix_radius, tuple(map(abs, received)), resources),
            strict=True,
        )
    )
    forcing = tuple(
        resources.add(abs(center), uncertain)
        for center, uncertain in zip(
            _matvec(inverse, residual, resources),
            _matvec(inverse, uncertain_rhs, resources, absolute_left=True),
            strict=True,
        )
    )
    zeta = max(
        resources.divide(value, weight)
        for value, weight in zip(forcing, weights, strict=True)
    )
    tail = resources.divide(zeta, resources.subtract(_ONE, theta))
    widths = (
        resources.add(value, resources.multiply(weight, tail))
        for value, weight in zip(forcing, weighted, strict=True)
    )
    return FamilyEnclosure(
        theta,
        tuple(
            (resources.subtract(center, width), resources.add(center, width))
            for center, width in zip(received, widths, strict=True)
        ),
    )


def _represented(value: float, resources: ExactProofResources, /) -> Fraction:
    if not isfinite(value):
        raise ValueError("Solve enclosure coordinates must be finite.")
    # A binary32 value survives widening to binary64 exactly; neither path
    # traverses decimal text, so subnormals and rounding errors remain visible.
    return resources.fraction(Fraction.from_float(value))


def _option_scalar(value: _Scalar, resources: ExactProofResources, /) -> Fraction:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Enclosure radii and weights must be real numbers, not booleans.")
    if isinstance(value, np.integer):
        return resources.fraction(int(value))
    if isinstance(value, np.floating):
        if value.dtype.itemsize > np.dtype(np.float64).itemsize:
            raise TypeError("Enclosure radii and weights cannot narrow extended floats.")
        return _represented(float(value), resources)
    if isinstance(value, float):
        return _represented(value, resources)
    return resources.fraction(value)


def _proof_vector(
    values: _VectorInput | None,
    n: int,
    name: str,
    resources: ExactProofResources,
    /,
    *,
    positive: bool = False,
) -> _Vector:
    if values is None:
        value = resources.fraction(1 if positive else 0)
        return (value,) * n
    if isinstance(values, (Array, np.ndarray)):
        if values.shape != (n,):
            raise ValueError(f"{name} must have shape {(n,)}.")
        array = np.asarray(jax.device_get(values))
        result = tuple(_option_scalar(value, resources) for value in array)
    else:
        if len(values) != n:
            raise ValueError(f"{name} must have shape {(n,)}.")
        result = tuple(_option_scalar(value, resources) for value in values)
    if any(value < 0 or (positive and value == 0) for value in result):
        constraint = "strictly positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be {constraint}.")
    return result


def _proof_matrix(
    values: _MatrixInput | None, n: int, resources: ExactProofResources, /
) -> _Matrix:
    if values is None:
        return (_proof_vector(None, n, "matrix_radius", resources),) * n
    if isinstance(values, (Array, np.ndarray)):
        if values.shape != (n, n):
            raise ValueError(f"matrix_radius must have shape {(n, n)}.")
        rows = np.asarray(jax.device_get(values))
    else:
        if len(values) != n:
            raise ValueError(f"matrix_radius must have shape {(n, n)}.")
        rows = values
    return tuple(_proof_vector(row, n, "matrix_radius", resources) for row in rows)


def _decode_vector(values: np.ndarray, resources: ExactProofResources, /) -> _Vector:
    return tuple(_represented(float(value), resources) for value in values)


def _decode_matrix(values: np.ndarray, resources: ExactProofResources, /) -> _Matrix:
    return tuple(_decode_vector(row, resources) for row in values)


def _host_coordinates(
    space: AbstractVectorSpace,
    value: PyTree[ArrayLike],
    name: str,
    /,
) -> tuple[np.ndarray, _CoordinateIdentity]:
    specs, declared_tree = jax.tree.flatten(space.structure())
    leaves, actual_tree = jax.tree.flatten(value)
    if actual_tree != declared_tree:
        raise ValueError(f"{name} must match the declared coordinate structure.")
    # Refuse unrelated oversized inputs before transferring their storage.
    if any(
        np.shape(leaf) != spec.shape for leaf, spec in zip(leaves, specs, strict=True)
    ):
        raise ValueError(f"{name} must contain exactly one declared coordinate vector.")
    arrays = []
    for leaf, spec in zip(jax.device_get(leaves), specs, strict=True):
        array = np.asarray(leaf)
        if array.dtype != np.dtype(spec.dtype):
            raise TypeError(
                f"{name} coordinates must have dtype {spec.dtype}; got {array.dtype}."
            )
        arrays.append(array.reshape((-1,)))
    coordinates = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    return coordinates, _coordinate_identity(space, specs, declared_tree)


def _coordinate_identity(
    space: AbstractVectorSpace,
    specs: Sequence[jax.ShapeDtypeStruct],
    tree: jax.tree_util.PyTreeDef,
    /,
) -> _CoordinateIdentity:
    return (
        space.space_id,
        str(tree),
        tuple((tuple(spec.shape), np.dtype(spec.dtype).str) for spec in specs),
    )


def _has_axis_array_node(tree: jax.tree_util.PyTreeDef, /) -> bool:
    data = tree.node_data()
    return (data is not None and data[0] is AxisArray) or any(
        _has_axis_array_node(child) for child in tree.children()
    )


def _require_native_route(
    prepared: PreparedLinearSolve, with_seed: bool, /
) -> tuple[DenseLinearOperator, LinearSolvePlan]:
    if not isinstance(prepared, PreparedLinearSolve):
        raise TypeError("Solve enclosure requires a PreparedLinearSolve.")
    problem = prepared.problem
    if not isinstance(problem, LinearSystem) or not isinstance(
        problem.operator, DenseLinearOperator
    ):
        raise LinearCapabilityError(
            "Solve enclosure requires an explicitly dense LinearSystem."
        )
    operator = problem.operator
    if problem.nullspace_policy is not None or operator.batch_shape:
        raise LinearCapabilityError(
            "Solve enclosure does not support batch axes or a nullspace gauge."
        )
    n = operator.source.size
    if n == 0 or operator.matrix.shape != (n, n) or operator.target.size != n:
        raise ValueError("Solve enclosure requires a nonempty square operator.")
    dtype = np.dtype(operator.matrix.dtype)
    if dtype not in _REAL_DTYPES or any(
        _coordinate_dtype(space) != dtype for space in (operator.source, operator.target)
    ):
        raise TypeError(
            "Solve enclosure requires matching real binary32 or binary64 coordinates."
        )
    # AxisArray owns its rank-dependent layout; native solve_many requires a
    # target container whose PyTree metadata survives adding trailing axes.
    if _has_axis_array_node(jax.tree.structure(operator.target.structure())):
        raise LinearCapabilityError(
            "Target coordinate layout cannot carry native RHS columns."
        )
    plan = prepared.template.plan
    if (plan.backend, plan.method) != ("jax-dense", "dense-lu") or not isinstance(
        prepared.state, DenseLUState
    ):
        raise LinearCapabilityError(
            "Solve enclosure requires prepared native dense LU factors."
        )
    if plan.policy.failure.mode != "status":
        raise LinearCapabilityError(
            "Solve enclosure requires a status-returning native failure policy."
        )
    if not plan.candidates:
        raise LinearCapabilityError(
            "Solve enclosure requires a resource-planned native route."
        )
    if with_seed and not _prepared_transform_supported(prepared):
        raise LinearCapabilityError(
            "Solve enclosure requires a transpose that reuses the prepared LU."
        )
    layout = plan.rhs_layout
    if layout is not None and (layout.shape != (n + 1,) or with_seed):
        raise LinearCapabilityError(
            "Solve enclosure requires a layout-free plan for a pullback, or a compatible "
            "(dimension + 1,) native layout for a primal-only call."
        )
    return operator, plan


def _require_budgets(
    operator: DenseLinearOperator,
    plan: LinearSolvePlan,
    with_seed: bool,
    resources: ExactProofResources,
    /,
) -> None:
    n = operator.source.size
    entries = n * n
    resources.require_dimension(n)
    # Includes normalized inputs, inverse witness, product scratch and exact
    # endpoint pairs for the optional matrix cotangent.
    resources.require_workspace(
        (10 * entries + 22 * n) if with_seed else (6 * entries + 12 * n)
    )
    try:
        materialization = plan.policy.materialization
        materialization.require(entries, operator.matrix.dtype)
        materialization.require_workspace(
            2 * n * (n + 1) * operator.matrix.dtype.itemsize
        )
        _require_rhs_resources(plan, n + 1)
    except ValueError as error:
        raise ExactProofResourceError(str(error)) from error


def _rational_payload(values: Iterable[Fraction], /) -> LazyCanonicalSequence:
    # Hex pairs preserve exact integer identity without Python's decimal
    # integer-to-text length limit. Denominators are canonical and positive.
    return LazyCanonicalSequence(
        lambda: ((hex(v.numerator), hex(v.denominator)) for v in values)
    )


def _matrix_payload(matrix: _Matrix, /) -> LazyCanonicalSequence:
    return LazyCanonicalSequence(lambda: (_rational_payload(row) for row in matrix))


def _admit_source(
    prepared: PreparedLinearSolve,
    rhs: PyTree[ArrayLike],
    /,
    *,
    matrix_radius: _MatrixInput | None = None,
    rhs_radius: _VectorInput | None = None,
    primal_weights: _VectorInput | None = None,
    seed: PyTree[ArrayLike] | None = None,
    seed_radius: _VectorInput | None = None,
    transpose_weights: _VectorInput | None = None,
    resources: ExactProofResources = _DEFAULT_RESOURCES,
) -> _SolveSource:
    if not isinstance(resources, ExactProofResources):
        raise TypeError("resources must be ExactProofResources.")
    if seed is None and (seed_radius is not None or transpose_weights is not None):
        raise ValueError("Seed radii and transpose weights require a seed.")
    operator, plan = _require_native_route(prepared, seed is not None)
    _require_budgets(operator, plan, seed is not None, resources)
    matrix, version = jax.device_get((operator.matrix, prepared.numeric_version))
    matrix = np.asarray(matrix)
    n = matrix.shape[0]
    rhs_coordinates, target_identity = _host_coordinates(operator.target, rhs, "rhs")
    if seed is None:
        seed_coordinates = None
        # Bind source axes even when no source covector is requested.
        source_specs, source_tree = jax.tree.flatten(operator.source.structure())
        source_identity = _coordinate_identity(operator.source, source_specs, source_tree)
    else:
        seed_coordinates, source_identity = _host_coordinates(
            operator.source, seed, "seed"
        )
    matrix_exact = _decode_matrix(matrix, resources)
    rhs_exact = _decode_vector(rhs_coordinates, resources)
    seed_exact = (
        None if seed_coordinates is None else _decode_vector(seed_coordinates, resources)
    )
    delta_a = _proof_matrix(matrix_radius, n, resources)
    delta_b = _proof_vector(rhs_radius, n, "rhs_radius", resources)
    weights = _proof_vector(primal_weights, n, "primal_weights", resources, positive=True)
    delta_s = (
        None if seed is None else _proof_vector(seed_radius, n, "seed_radius", resources)
    )
    dual_weights = (
        None
        if seed is None
        else _proof_vector(
            transpose_weights, n, "transpose_weights", resources, positive=True
        )
    )
    identity = canonical_fingerprint(
        (
            "linear-solve-family",
            plan.plan_id,
            prepared.template.template_id,
            operator.operator_id,
            source_identity,
            target_identity,
            int(np.asarray(version).item()),
            matrix,
            rhs_coordinates,
            seed_coordinates,
            _matrix_payload(delta_a),
            _rational_payload(delta_b),
            _rational_payload(weights),
            None if delta_s is None else _rational_payload(delta_s),
            None if dual_weights is None else _rational_payload(dual_weights),
        )
    )
    return _SolveSource(
        identity,
        matrix_exact,
        rhs_exact,
        seed_exact,
        delta_a,
        delta_b,
        weights,
        delta_s,
        dual_weights,
        rhs_coordinates,
    )


def _run_primal_candidate(
    prepared: PreparedLinearSolve, source: _SolveSource, /
) -> LinearSolveResult:
    n = len(source.rhs)
    rhs = jnp.asarray(source.rhs_coordinates)
    columns = jnp.concatenate((rhs.reshape((n, 1)), jnp.eye(n, dtype=rhs.dtype)), axis=1)
    layout = _PackedRHSLayout((n + 1,), (), True)
    return solve_many(
        prepared, _unpack_value(prepared.problem.operator.target, columns, layout)
    )


def _receive_candidate(
    result: LinearSolveResult, /
) -> tuple[LinearSolveEnclosureCandidate, np.ndarray | None]:
    leaves = jax.tree.leaves(result.value)
    raw_status, raw_finite, arrays = jax.device_get(
        (result.status, result.diagnostics.finite, leaves)
    )
    statuses = tuple(
        LinearSolveStatus(int(code)) for code in np.asarray(raw_status).reshape((-1,))
    )
    evidence = LinearSolveEnclosureCandidate(
        statuses, result.diagnostics, result.provenance
    )
    if any(code is not LinearSolveStatus.SUCCESS for code in statuses) or not np.all(
        raw_finite
    ):
        return evidence, None
    columns = [np.asarray(array).reshape((-1, len(statuses))) for array in arrays]
    values = columns[0] if len(columns) == 1 else np.concatenate(columns, axis=0)
    return evidence, values if np.all(np.isfinite(values)) else None


def _negative_product_box(a: _Box, b: _Box, resources: ExactProofResources, /) -> _Box:
    products = tuple(resources.multiply(left, right) for left in a for right in b)
    return -max(products), -min(products)


def _prove_primal(
    source: _SolveSource,
    received: _Vector,
    inverse: _Matrix,
    resources: ExactProofResources,
    /,
) -> FamilyEnclosure:
    return enclose_family(
        source.matrix,
        source.rhs,
        received,
        inverse,
        source.primal_weights,
        source.matrix_radius,
        source.rhs_radius,
        resources,
    )


def _prove_transpose(
    source: _SolveSource,
    received: _Vector,
    inverse: _Matrix,
    resources: ExactProofResources,
    /,
) -> FamilyEnclosure:
    if (
        source.seed is None
        or source.seed_radius is None
        or source.transpose_weights is None
    ):
        raise ValueError("The transpose theorem requires a declared seed and weights.")
    return enclose_family(
        _transpose(source.matrix),
        source.seed,
        received,
        _transpose(inverse),
        source.transpose_weights,
        _transpose(source.matrix_radius),
        source.seed_radius,
        resources,
    )


def _family_payload(
    proof: FamilyEnclosure | None, /
) -> tuple[LazyCanonicalSequence, LazyCanonicalSequence | None] | None:
    if proof is None:
        return None
    boxes = None if proof.boxes is None else _matrix_payload(proof.boxes)
    return _rational_payload((proof.theta,)), boxes


def _matrix_boxes_payload(matrix: _MatrixBoxes, /) -> LazyCanonicalSequence:
    return LazyCanonicalSequence(lambda: (_matrix_payload(row) for row in matrix))


def _seal(
    receipt: LinearSolveEnclosure,
    source: _SolveSource,
    resources: ExactProofResources,
    /,
) -> LinearSolveEnclosure:
    primal = receipt.primal
    transpose = receipt.transpose
    inverse = receipt.inverse
    primal_center = receipt.primal_center
    if primal is None or inverse is None or primal_center is None:
        raise ValueError(
            "The exact receipt requires a primal calculation and its witness."
        )
    status = LinearSolveEnclosureStatus.INCONCLUSIVE
    rhs_cotangent = None
    matrix_cotangent = None
    primal_boxes = primal.boxes
    if primal_boxes is not None:
        if source.seed is None:
            status = LinearSolveEnclosureStatus.PROVED
        elif transpose is None or transpose.boxes is None:
            status = LinearSolveEnclosureStatus.PRIMAL_ONLY
        else:
            status = LinearSolveEnclosureStatus.PROVED
            rhs_cotangent = transpose.boxes
            matrix_cotangent = tuple(
                tuple(_negative_product_box(lam, x, resources) for x in primal_boxes)
                for lam in rhs_cotangent
            )
    certificate_id = canonical_fingerprint(
        (
            "linear-solve-enclosure",
            source.source_id,
            status.value,
            _matrix_payload(inverse),
            _rational_payload(primal_center),
            None
            if receipt.transpose_center is None
            else _rational_payload(receipt.transpose_center),
            _family_payload(primal),
            _family_payload(transpose),
            None if rhs_cotangent is None else _matrix_payload(rhs_cotangent),
            None if matrix_cotangent is None else _matrix_boxes_payload(matrix_cotangent),
        )
    )
    return replace(
        receipt,
        status=status,
        rhs_cotangent=rhs_cotangent,
        matrix_cotangent=matrix_cotangent,
        certificate_id=certificate_id,
    )


def certify_linear_solve_enclosure(
    prepared: PreparedLinearSolve,
    rhs: PyTree[ArrayLike],
    /,
    *,
    matrix_radius: _MatrixInput | None = None,
    rhs_radius: _VectorInput | None = None,
    primal_weights: _VectorInput | None = None,
    seed: PyTree[ArrayLike] | None = None,
    seed_radius: _VectorInput | None = None,
    transpose_weights: _VectorInput | None = None,
    resources: ExactProofResources = _DEFAULT_RESOURCES,
) -> LinearSolveEnclosure:
    """Qualify the represented system and, optionally, a linear objective.

    RHS and seed use the declared target and source coordinate structures,
    respectively. Radii and weights use flattened coordinate order, with zero
    radii and unit weights by default. Radii must include any error between the
    represented inputs and the intended physical data. The seed is a coordinate
    covector, not a metric gradient. Exact rational endpoints require no float
    conversion. An unproved interval does not authorize a derivative.
    """
    receipt = LinearSolveEnclosure(LinearSolveEnclosureStatus.INCONCLUSIVE)
    try:
        source = _admit_source(
            prepared,
            rhs,
            matrix_radius=matrix_radius,
            rhs_radius=rhs_radius,
            primal_weights=primal_weights,
            seed=seed,
            seed_radius=seed_radius,
            transpose_weights=transpose_weights,
            resources=resources,
        )
        receipt = replace(receipt, source_id=source.source_id)
        primal_candidate, columns = _receive_candidate(
            _run_primal_candidate(prepared, source)
        )
        receipt = replace(receipt, primal_candidate=primal_candidate)
        if columns is None:
            return replace(
                receipt,
                status=LinearSolveEnclosureStatus.NATIVE_CANDIDATE_FAILED,
                reason="The primal or an inverse witness column failed the native solve.",
            )
        primal_center = _decode_vector(columns[:, 0], resources)
        inverse = _decode_matrix(columns[:, 1:], resources)
        del columns
        primal = _prove_primal(source, primal_center, inverse, resources)
        receipt = replace(
            receipt, primal=primal, inverse=inverse, primal_center=primal_center
        )
        if seed is not None:
            transpose_candidate, column = _receive_candidate(
                solve_transpose(prepared, seed)
            )
            receipt = replace(receipt, transpose_candidate=transpose_candidate)
            if column is None:
                return replace(
                    receipt,
                    status=LinearSolveEnclosureStatus.NATIVE_CANDIDATE_FAILED,
                    reason="The transpose witness column failed the native solve.",
                )
            transpose_center = _decode_vector(column[:, 0], resources)
            transpose = _prove_transpose(source, transpose_center, inverse, resources)
            receipt = replace(
                receipt, transpose=transpose, transpose_center=transpose_center
            )
        return _seal(receipt, source, resources)
    except ExactProofResourceError as error:
        return replace(
            receipt, status=LinearSolveEnclosureStatus.RESOURCE_REFUSED, reason=str(error)
        )


def _is_vector(vector: _Vector, n: int, /) -> bool:
    return (
        type(vector) is tuple
        and len(vector) == n
        and all(type(value) is Fraction for value in vector)
    )


def _are_boxes(boxes: _Boxes | None, n: int, /) -> bool:
    return boxes is None or (
        type(boxes) is tuple
        and len(boxes) == n
        and all(_is_vector(box, 2) for box in boxes)
    )


def _is_family_enclosure(proof: FamilyEnclosure | None, n: int, /) -> bool:
    return proof is None or (
        type(proof) is FamilyEnclosure
        and type(proof.theta) is Fraction
        and _are_boxes(proof.boxes, n)
    )


def _matches_replay(
    actual: LinearSolveEnclosure, expected: LinearSolveEnclosure, n: int, /
) -> bool:
    matrix = actual.matrix_cotangent
    return (
        actual.status is expected.status
        and _is_family_enclosure(actual.primal, n)
        and actual.primal == expected.primal
        and _is_family_enclosure(actual.transpose, n)
        and actual.transpose == expected.transpose
        and _are_boxes(actual.rhs_cotangent, n)
        and actual.rhs_cotangent == expected.rhs_cotangent
        and (
            matrix is None
            or (
                type(matrix) is tuple
                and len(matrix) == n
                and all(_are_boxes(row, n) for row in matrix)
            )
        )
        and matrix == expected.matrix_cotangent
        and actual.certificate_id == expected.certificate_id
    )


def _replay(
    source: _SolveSource, receipt: LinearSolveEnclosure, resources: ExactProofResources, /
) -> LinearSolveEnclosure | None:
    n = len(source.rhs)
    primal_center = receipt.primal_center
    inverse = receipt.inverse
    transpose_center = receipt.transpose_center
    if (
        source.source_id != receipt.source_id
        or primal_center is None
        or not _is_vector(primal_center, n)
        or type(inverse) is not tuple
        or len(inverse) != n
        or not all(_is_vector(row, n) for row in inverse)
        or (source.seed is None) != (transpose_center is None)
    ):
        return None
    primal = _prove_primal(source, primal_center, inverse, resources)
    transpose = None
    if transpose_center is not None:
        if not _is_vector(transpose_center, n):
            return None
        transpose = _prove_transpose(source, transpose_center, inverse, resources)
    return _seal(replace(receipt, primal=primal, transpose=transpose), source, resources)


def verify_linear_solve_enclosure(
    prepared: PreparedLinearSolve,
    rhs: PyTree[ArrayLike],
    receipt: LinearSolveEnclosure,
    /,
    *,
    matrix_radius: _MatrixInput | None = None,
    rhs_radius: _VectorInput | None = None,
    primal_weights: _VectorInput | None = None,
    seed: PyTree[ArrayLike] | None = None,
    seed_radius: _VectorInput | None = None,
    transpose_weights: _VectorInput | None = None,
    resources: ExactProofResources = _DEFAULT_RESOURCES,
) -> bool:
    """Rebind the original inputs and replay the exact claim without running LU.

    True means that the recorded exact outcome was reproduced, not necessarily
    that contraction succeeded. Work refusals and native failures are not
    exact claims; advisory native diagnostics are not authenticated here.
    """
    if (
        not isinstance(receipt, LinearSolveEnclosure)
        or type(receipt.certificate_id) is not str
        or type(receipt.source_id) is not str
        or receipt.reason is not None
    ):
        return False
    try:
        source = _admit_source(
            prepared,
            rhs,
            matrix_radius=matrix_radius,
            rhs_radius=rhs_radius,
            primal_weights=primal_weights,
            seed=seed,
            seed_radius=seed_radius,
            transpose_weights=transpose_weights,
            resources=resources,
        )
        replayed = _replay(source, receipt, resources)
    except ExactProofResourceError:
        raise
    except (ValueError, TypeError):
        return False
    return replayed is not None and _matches_replay(receipt, replayed, len(source.rhs))


__all__ = [
    "FamilyEnclosure",
    "LinearSolveEnclosure",
    "LinearSolveEnclosureCandidate",
    "LinearSolveEnclosureStatus",
    "certify_linear_solve_enclosure",
    "verify_linear_solve_enclosure",
]
