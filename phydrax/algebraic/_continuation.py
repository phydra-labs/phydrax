#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Replayable whole-segment proofs for one regular real polynomial branch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array

from .._fingerprint import canonical_fingerprint
from .._jax_config import x64_enabled
from .._meshcore._algebraic_cert import algebraic_continuation_tube, CERT_FALSE
from ..linalg._exact_proof_resources import ExactProofResourceError, ExactProofResources
from ..linalg._results import LinearSolveStatus
from ..linalg._solve_enclosure import enclose_family, family_majorant
from ..linalg.backends._jax_dense import _prepare_lu, _solve_lu
from ..typing import checked
from ._certification import (
    _interval_terms,
    _IntervalTerm,
    _outward_float,
    _polynomial_ranges,
    _Range,
    _range_add,
    _range_product,
    _ZERO_RANGE,
)
from ._exact import ExactSparsePolynomialSystem
from ._system import SparsePolynomialSystem


type _ExactScalar = int | Fraction | str | Decimal
type _Vector = tuple[Fraction, ...]
type _Matrix = tuple[_Vector, ...]
type _Box = tuple[_Range, ...]
type _FloatArray = npt.NDArray[np.float32 | np.float64]

_ZERO = Fraction(0)
_ONE = Fraction(1)
_TWO = Fraction(2)
_DEFAULT_RESOURCES = ExactProofResources()


class PolynomialBranchStop(StrEnum):
    """Why tracking stopped; an unproved step is not a singularity claim."""

    TARGET_REACHED = "target_reached"
    ATTEMPT_LIMIT = "attempt_limit"
    PROOF_RESOURCE_LIMIT = "proof_resource_limit"
    INITIAL_ROOT_UNPROVED = "initial_root_unproved"
    INITIAL_CANDIDATE_FAILED = "initial_candidate_failed"


@final
@dataclass(frozen=True, slots=True)
class PolynomialBranchEndpoint:
    """A point-parameter contraction witness and its exact root enclosure."""

    isolating_box: _Box
    preconditioner: _Matrix
    enclosure: _Box
    contraction: Fraction


@final
@dataclass(frozen=True, slots=True)
class PolynomialBranchSegment:
    """One directed segment; boxes and matrices respect the declared unknown order."""

    start: Fraction
    end: Fraction
    tube: _Box
    preconditioner: _Matrix
    endpoint: PolynomialBranchEndpoint
    contraction: Fraction
    sensitivity: _Box
    taylor_enclosure: _Box


@final
@dataclass(frozen=True, slots=True)
class PolynomialBranchResult:
    """Source-bound evidence for a complete branch or its last proved prefix."""

    source_id: str
    parameter: str
    unknowns: tuple[str, ...]
    start: Fraction
    target: Fraction
    maximum_step: Fraction
    maximum_attempts: int
    start_endpoint: PolynomialBranchEndpoint | None
    segments: tuple[PolynomialBranchSegment, ...]
    attempts: int
    stop_reason: PolynomialBranchStop
    last_native_failure: LinearSolveStatus | None

    @property
    def proved_until(self) -> Fraction | None:
        """Last parameter with proved branch membership, if the start was proved."""
        if self.segments:
            return self.segments[-1].end
        return self.start if self.start_endpoint is not None else None

    @property
    def complete(self) -> bool:
        return self.proved_until == self.target


@dataclass(frozen=True, slots=True)
class _NativeTubeSupport:
    equation_indices: np.ndarray
    exponents: np.ndarray
    coeff_lower: np.ndarray
    coeff_upper: np.ndarray
    unknown_columns: np.ndarray


@dataclass(frozen=True, slots=True)
class _Binding:
    terms: tuple[_IntervalTerm, ...]
    coefficients: _Vector
    columns: tuple[int, ...]
    parameter_index: int
    source_order: tuple[int, ...]
    source_id: str
    workspace: int
    native_support: _NativeTubeSupport | None = None

    @property
    def dimension(self) -> int:
        return len(self.columns)

    def require_workspace(self, segments: int, resources: ExactProofResources, /) -> None:
        n = self.dimension
        retained = n * n + 4 * n + segments * (2 * n * n + 10 * n + 4)
        resources.require_workspace(self.workspace + retained)


def _bind(
    system: ExactSparsePolynomialSystem,
    parameter: str,
    unknowns: tuple[str, ...],
    resources: ExactProofResources,
    /,
) -> _Binding:
    support = system.support
    labels = support.variable_labels
    n = support.equation_count
    if system.domain.kind == "GF":
        raise ValueError(
            "Polynomial branch tracking requires integer or rational coefficients."
        )
    if n < 1 or len(labels) != n + 1 or len(unknowns) != n:
        raise ValueError("Specify one parameter and one distinct unknown per equation.")
    coordinates = (*unknowns, parameter)
    if not all(isinstance(label, str) for label in coordinates) or set(
        coordinates
    ) != set(labels):
        raise ValueError(
            "Parameter and ordered unknowns must bind all coordinates exactly once."
        )
    resources.require_dimension(n)
    # Include sparse power caches, dense interval-family scratch, native candidates,
    # and the stored start witness. Charge additional receipts as they accrue.
    workspace = 48 * n * n + 48 * (n + 1) + 12 * support.term_count * (n + 1)
    resources.require_workspace(workspace + n * n + 4 * n)
    if (
        support.equation_indices.shape != (support.term_count,)
        or support.exponents.shape != (support.term_count, n + 1)
        or support.equation_indices.dtype != np.dtype(np.int32)
        or support.exponents.dtype != np.dtype(np.int32)
        or len(system.coefficients) != support.term_count
        or len(support.equation_labels) != n
    ):
        raise ValueError("Malformed exact polynomial support.")
    equations = np.asarray(jax.device_get(support.equation_indices))
    exponents = np.asarray(jax.device_get(support.exponents))
    if np.any(equations < 0) or np.any(equations >= n) or np.any(exponents < 0):
        raise ValueError("Malformed exact polynomial support.")
    coefficients = tuple(resources.fraction(value) for value in system.coefficients)
    source_id = canonical_fingerprint(
        {
            "kind": "polynomial-branch-source",
            "variables": labels,
            "equations": support.equation_labels,
            "groups": tuple(
                (group.label, group.variable_indices, group.geometry)
                for group in support.groups
            ),
            "equation_indices": equations,
            "exponents": exponents,
            "domain": system.domain.kind,
            "coefficients": system.coefficients,
            "parameter": parameter,
            "unknowns": unknowns,
        }
    )
    coeff_lo = np.asarray(
        [_outward_float(value, upward=False) for value in coefficients],
        dtype=np.float64,
    )
    coeff_hi = np.asarray(
        [_outward_float(value, upward=True) for value in coefficients],
        dtype=np.float64,
    )
    columns = tuple(labels.index(label) for label in unknowns)
    native_support = (
        _NativeTubeSupport(
            equation_indices=np.ascontiguousarray(equations, dtype=np.int32),
            exponents=np.ascontiguousarray(exponents, dtype=np.int32),
            coeff_lower=coeff_lo,
            coeff_upper=coeff_hi,
            unknown_columns=np.asarray(columns, dtype=np.int32),
        )
        if np.all(np.isfinite(coeff_lo)) and np.all(np.isfinite(coeff_hi))
        else None
    )
    return _Binding(
        tuple(_interval_terms(equations, exponents, coefficients)),
        coefficients,
        columns,
        labels.index(parameter),
        tuple(coordinates.index(label) for label in labels),
        source_id,
        workspace,
        native_support,
    )


def _input_box(
    box: Sequence[tuple[_ExactScalar, _ExactScalar]],
    n: int,
    resources: ExactProofResources,
    /,
) -> _Box:
    if len(box) != n or any(len(interval) != 2 for interval in box):
        raise ValueError("Initial box must have one (lower, upper) interval per unknown.")
    exact = tuple((resources.fraction(lo), resources.fraction(hi)) for lo, hi in box)
    if any(lo > hi for lo, hi in exact):
        raise ValueError(
            "Initial box lower endpoints must not exceed their upper endpoints."
        )
    return exact


def _mid_radius(
    bounds: _Range, resources: ExactProofResources, /
) -> tuple[Fraction, Fraction]:
    lo, hi = bounds
    if lo == hi:
        return lo, _ZERO
    return (
        resources.divide(resources.add(lo, hi), _TWO),
        resources.divide(resources.subtract(hi, lo), _TWO),
    )


def _center(box: _Box, resources: ExactProofResources, /) -> _Vector:
    return tuple(_mid_radius(bounds, resources)[0] for bounds in box)


def _symmetric_box(
    center: _Vector, radius: _Vector, resources: ExactProofResources, /
) -> _Box:
    return tuple(
        (resources.subtract(c, r), resources.add(c, r))
        for c, r in zip(center, radius, strict=True)
    )


def _includes(outer: _Box, inner: _Box, /) -> bool:
    return all(
        lo <= inner_lo and inner_hi <= hi
        for (lo, hi), (inner_lo, inner_hi) in zip(outer, inner, strict=True)
    )


def _weighted_rows(
    matrix: _Matrix, weights: _Vector, resources: ExactProofResources, /
) -> _Vector:
    rows = []
    for row in matrix:
        total = _ZERO
        for entry, weight in zip(row, weights, strict=True):
            total = resources.add(total, resources.multiply(entry, weight))
        rows.append(total)
    return tuple(rows)


def _preconditioned_ranges(
    matrix: _Matrix, values: Sequence[_Range], resources: ExactProofResources, /
) -> _Box:
    rows = []
    for row in matrix:
        lower, upper = _ZERO_RANGE
        for entry, (lo, hi) in zip(row, values, strict=True):
            if entry < 0:
                lo, hi = hi, lo
            lower = resources.add(lower, resources.multiply(entry, lo))
            upper = resources.add(upper, resources.multiply(entry, hi))
        rows.append((lower, upper))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class _TubeProof:
    image: _Box
    contraction: Fraction
    jacobian: _Matrix
    jacobian_radius: _Matrix
    forcing: _Box
    weights: _Vector


def _screen_tube_native(
    binding: _Binding,
    interval: _Range,
    box: _Box,
    center: _Vector,
    radii: _Vector,
    weights: _Vector,
    inverse: _Matrix,
    /,
) -> bool:
    """Return True iff native directed-interval bounds prove the tube cannot contract."""
    support = binding.native_support
    if support is None:
        return False
    p_lo = _outward_float(interval[0], upward=False)
    p_hi = _outward_float(interval[1], upward=True)
    b_lo = np.asarray(
        [_outward_float(lo, upward=False) for lo, _ in box], dtype=np.float64
    )
    b_hi = np.asarray(
        [_outward_float(hi, upward=True) for _, hi in box], dtype=np.float64
    )
    c_lo = np.asarray(
        [_outward_float(val, upward=False) for val in center], dtype=np.float64
    )
    c_hi = np.asarray(
        [_outward_float(val, upward=True) for val in center], dtype=np.float64
    )
    rad_lo = np.asarray(
        [_outward_float(val, upward=False) for val in radii], dtype=np.float64
    )
    rad_hi = np.asarray(
        [_outward_float(val, upward=True) for val in radii], dtype=np.float64
    )
    w_lo = np.asarray(
        [_outward_float(val, upward=False) for val in weights], dtype=np.float64
    )
    w_hi = np.asarray(
        [_outward_float(val, upward=True) for val in weights], dtype=np.float64
    )
    r_lo = np.asarray(
        [[_outward_float(val, upward=False) for val in row] for row in inverse],
        dtype=np.float64,
    )
    r_hi = np.asarray(
        [[_outward_float(val, upward=True) for val in row] for row in inverse],
        dtype=np.float64,
    )
    if not (
        np.isfinite(p_lo)
        and np.isfinite(p_hi)
        and np.all(np.isfinite(b_lo))
        and np.all(np.isfinite(b_hi))
        and np.all(np.isfinite(c_lo))
        and np.all(np.isfinite(c_hi))
        and np.all(np.isfinite(rad_lo))
        and np.all(np.isfinite(rad_hi))
        and np.all(np.isfinite(w_lo))
        and np.all(np.isfinite(w_hi))
        and np.all(rad_lo >= 0.0)
        and np.all(w_lo >= 0.0)
        and np.all(w_hi > 0.0)
        and np.all(np.isfinite(r_lo))
        and np.all(np.isfinite(r_hi))
    ):
        return False
    screened = algebraic_continuation_tube(
        binding.dimension,
        support.equation_indices,
        support.exponents,
        support.coeff_lower,
        support.coeff_upper,
        support.unknown_columns,
        binding.parameter_index,
        p_lo,
        p_hi,
        b_lo,
        b_hi,
        r_lo,
        r_hi,
        center_lower=c_lo,
        center_upper=c_hi,
        radius_lower=rad_lo,
        radius_upper=rad_hi,
        weight_lower=w_lo,
        weight_upper=w_hi,
    )
    return screened is not None and screened[0] == CERT_FALSE


def _prove_tube(
    binding: _Binding,
    interval: _Range,
    box: _Box,
    inverse: _Matrix,
    resources: ExactProofResources,
    /,
) -> _TubeProof | None:
    midpoint_radii = tuple(_mid_radius(bounds, resources) for bounds in box)
    center = tuple(midpoint for midpoint, _ in midpoint_radii)
    radii = tuple(radius for _, radius in midpoint_radii)
    weights = tuple(radius or _ONE for radius in radii)
    if resources.max_bits >= 64 and _screen_tube_native(
        binding, interval, box, center, radii, weights, inverse
    ):
        return None
    center_box = (*((value, value) for value in center), interval)
    state_box = (*box, interval)
    values, derivatives = _polynomial_ranges(
        binding.terms,
        binding.dimension,
        tuple(center_box[index] for index in binding.source_order),
        tuple(state_box[index] for index in binding.source_order),
        resources,
    )
    matrix_bounds = tuple(
        tuple(
            _mid_radius(derivatives.get((row, col), _ZERO_RANGE), resources)
            for col in binding.columns
        )
        for row in range(binding.dimension)
    )
    matrix = tuple(tuple(mid for mid, _ in row) for row in matrix_bounds)
    matrix_radius = tuple(tuple(rad for _, rad in row) for row in matrix_bounds)
    majorant = family_majorant(matrix, matrix_radius, inverse, resources)
    weighted = _weighted_rows(majorant, weights, resources)
    theta = max(
        resources.divide(norm, w) for norm, w in zip(weighted, weights, strict=True)
    )
    if theta >= _ONE:
        return None
    spread = weighted if weights == radii else _weighted_rows(majorant, radii, resources)
    shift = _preconditioned_ranges(inverse, values, resources)
    if any(
        resources.add(max(abs(lo), abs(hi)), width) > radius
        for (lo, hi), width, radius in zip(shift, spread, radii, strict=True)
    ):
        return None
    # The fixed-point image encloses the unique zero. Strict contraction also
    # proves that both R and every F_x in the tube are nonsingular.
    image = tuple(
        (
            resources.subtract(resources.subtract(c, hi), width),
            resources.add(resources.subtract(c, lo), width),
        )
        for c, (lo, hi), width in zip(center, shift, spread, strict=True)
    )
    forcing = tuple(
        (-hi, -lo)
        for lo, hi in (
            derivatives.get((row, binding.parameter_index), _ZERO_RANGE)
            for row in range(binding.dimension)
        )
    )
    return _TubeProof(image, theta, matrix, matrix_radius, forcing, weights)


def _prove_endpoint(
    binding: _Binding,
    parameter: Fraction,
    box: _Box,
    inverse: _Matrix,
    resources: ExactProofResources,
    /,
) -> PolynomialBranchEndpoint | None:
    proof = _prove_tube(binding, (parameter, parameter), box, inverse, resources)
    if proof is None:
        return None
    return PolynomialBranchEndpoint(box, inverse, proof.image, proof.contraction)


def _prove_segment(
    binding: _Binding,
    start: Fraction,
    end: Fraction,
    previous: PolynomialBranchEndpoint,
    endpoint: PolynomialBranchEndpoint,
    tube: _Box,
    inverse: _Matrix,
    resources: ExactProofResources,
    /,
) -> PolynomialBranchSegment | None:
    if not _includes(tube, previous.enclosure) or not _includes(tube, endpoint.enclosure):
        return None
    proof = _prove_tube(
        binding, (min(start, end), max(start, end)), tube, inverse, resources
    )
    if proof is None:
        return None
    forcing = tuple(_mid_radius(bounds, resources) for bounds in proof.forcing)
    rhs = tuple(mid for mid, _ in forcing)
    rhs_radius = tuple(radius for _, radius in forcing)
    candidate = tuple(
        row[0] for row in resources.matmul(inverse, tuple((b,) for b in rhs))
    )
    sensitivity = enclose_family(
        proof.jacobian,
        rhs,
        candidate,
        inverse,
        proof.weights,
        proof.jacobian_radius,
        rhs_radius,
        resources,
    ).boxes
    if sensitivity is None:
        return None
    delta = resources.subtract(end, start)
    elapsed = min(_ZERO, delta), max(_ZERO, delta)
    taylor = tuple(
        _range_add(bounds, _range_product(elapsed, derivative, resources), resources)
        for bounds, derivative in zip(previous.enclosure, sensitivity, strict=True)
    )
    refined = tuple(
        (max(lo, t_lo), min(hi, t_hi))
        for (lo, hi), (t_lo, t_hi) in zip(tube, taylor, strict=True)
    )
    return PolynomialBranchSegment(
        start, end, tube, inverse, endpoint, proof.contraction, sensitivity, refined
    )


def _numeric_system(
    system: ExactSparsePolynomialSystem, coefficients: _Vector, /
) -> SparsePolynomialSystem | None:
    try:
        with np.errstate(over="ignore"):
            values = np.asarray(
                [float(value) for value in coefficients],
                dtype=np.float64 if x64_enabled() else np.float32,
            )
    except OverflowError:
        return None
    return (
        SparsePolynomialSystem(system.support, values)
        if np.all(np.isfinite(values))
        else None
    )


def _numeric_inputs(
    system: SparsePolynomialSystem, state: _Vector, parameters: _Vector, /
) -> tuple[Array, Array] | None:
    try:
        with np.errstate(over="ignore"):
            center = np.asarray(
                [float(value) for value in state], dtype=system.coefficients.dtype
            )
            times = np.asarray(
                [float(value) for value in parameters], dtype=system.coefficients.dtype
            )
    except OverflowError:
        return None
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(times)):
        return None
    return jnp.asarray(center), jnp.asarray(times)


def _numeric_point(
    states: Array, parameters: Array, source_order: tuple[int, ...], /
) -> Array:
    return jnp.take(
        jnp.concatenate((states, parameters[..., None]), axis=-1),
        jnp.asarray(source_order, dtype=jnp.int32),
        axis=-1,
    )


def _first_native_status(statuses: Array, /) -> Array:
    flat = statuses.reshape(-1)
    return flat[jnp.argmax(flat != int(LinearSolveStatus.SUCCESS))]


@eqx.filter_jit
def _native_start_inverse(
    system: SparsePolynomialSystem,
    center: Array,
    parameters: Array,
    source_order: tuple[int, ...],
    columns: tuple[int, ...],
    /,
) -> tuple[Array, Array]:
    point = _numeric_point(center, parameters[0], source_order)
    jacobian = jnp.take(
        system.jacobian(point), jnp.asarray(columns, dtype=jnp.int32), axis=-1
    )
    result = _solve_lu(
        _prepare_lu(jacobian, ()), jnp.eye(len(columns), dtype=jacobian.dtype)
    )
    return result.value, _first_native_status(result.status)


@eqx.filter_jit
def _native_trial(
    system: SparsePolynomialSystem,
    previous: Array,
    parameters: Array,
    source_order: tuple[int, ...],
    columns: tuple[int, ...],
    parameter_index: int,
    /,
) -> tuple[Array, Array, Array]:
    n = len(columns)
    success = int(LinearSolveStatus.SUCCESS)
    state_columns = jnp.asarray(columns, dtype=jnp.int32)
    left = _numeric_point(previous, parameters[0], source_order)
    initial = system.jacobian(left)
    predict = _solve_lu(
        _prepare_lu(jnp.take(initial, state_columns, axis=-1), ()),
        -initial[:, parameter_index, None],
    )
    states = previous + (parameters[1:] - parameters[0])[:, None] * predict.value[:, 0]

    def evaluate(current: Array) -> tuple[Array, Array]:
        points = _numeric_point(current, parameters[1:], source_order)
        return (
            jnp.take(system.jacobian(points), state_columns, axis=-1),
            -system.evaluate(points)[..., None],
        )

    def correction(current: Array) -> tuple[Array, Array]:
        jacobians, residual = evaluate(current)
        result = _solve_lu(_prepare_lu(jacobians, current.shape[:-1]), residual)
        return current + result.value[..., 0], _first_native_status(result.status)

    def correct(_: int | Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        current, status = carry
        return jax.lax.cond(status == success, correction, lambda _: carry, current)

    states, status = jax.lax.fori_loop(
        0, 2, correct, (states, _first_native_status(predict.status))
    )

    def finish(current: Array) -> tuple[Array, Array, Array]:
        jacobians, residual = evaluate(current)
        identity = jnp.broadcast_to(jnp.eye(n, dtype=current.dtype), jacobians.shape)
        # One factorization for the final Newton correction and all witness
        # columns. The exact proof rechecks R at the corrected center.
        result = _solve_lu(
            _prepare_lu(jacobians, current.shape[:-1]),
            jnp.concatenate((residual, identity), axis=-1),
        )
        return (
            current + result.value[..., 0],
            result.value[..., 1:],
            _first_native_status(result.status),
        )

    def refused(current: Array) -> tuple[Array, Array, Array]:
        return current, jnp.zeros(current.shape + (n,), dtype=current.dtype), status

    return jax.lax.cond(status == success, finish, refused, states)


def _dyadic_vector(values: _FloatArray, resources: ExactProofResources, /) -> _Vector:
    return tuple(resources.fraction(Fraction(float(value))) for value in values)


def _dyadic_matrix(values: _FloatArray, resources: ExactProofResources, /) -> _Matrix:
    return tuple(_dyadic_vector(row, resources) for row in values)


def _start_endpoint(
    binding: _Binding,
    numerical: SparsePolynomialSystem,
    start: Fraction,
    initial: _Box,
    resources: ExactProofResources,
    /,
) -> tuple[
    PolynomialBranchEndpoint | None, PolynomialBranchStop, LinearSolveStatus | None
]:
    inputs = _numeric_inputs(numerical, _center(initial, resources), (start,))
    if inputs is None:
        return None, PolynomialBranchStop.INITIAL_CANDIDATE_FAILED, None
    inverse, status = jax.device_get(
        _native_start_inverse(numerical, *inputs, binding.source_order, binding.columns)
    )
    native = LinearSolveStatus(int(np.asarray(status)))
    if native is not LinearSolveStatus.SUCCESS:
        return None, PolynomialBranchStop.INITIAL_CANDIDATE_FAILED, native
    inverse = np.asarray(inverse)
    exact_inverse = _dyadic_matrix(inverse, resources)
    endpoint = _prove_endpoint(binding, start, initial, exact_inverse, resources)
    return endpoint, PolynomialBranchStop.INITIAL_ROOT_UNPROVED, None


def _try_segment(
    binding: _Binding,
    numerical: SparsePolynomialSystem,
    start: Fraction,
    end: Fraction,
    previous: PolynomialBranchEndpoint,
    resources: ExactProofResources,
    /,
) -> tuple[PolynomialBranchSegment | None, LinearSolveStatus | None]:
    width = abs(resources.subtract(end, start))
    middle, _ = _mid_radius((min(start, end), max(start, end)), resources)
    inputs = _numeric_inputs(
        numerical, _center(previous.enclosure, resources), (start, middle, end)
    )
    if inputs is None:
        return None, None
    centers_host, inverses_host, status = jax.device_get(
        _native_trial(
            numerical,
            *inputs,
            binding.source_order,
            binding.columns,
            binding.parameter_index,
        )
    )
    native = LinearSolveStatus(int(np.asarray(status)))
    if native is not LinearSolveStatus.SUCCESS:
        return None, native
    centers, inverses = np.asarray(centers_host), np.asarray(inverses_host)
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(inverses)):
        return None, None
    center = _dyadic_vector(centers[0], resources)
    successor = _dyadic_vector(centers[1], resources)
    relative_pad, absolute_pad = (
        (Fraction(1, 2**30), Fraction(1, 2**48))
        if centers.dtype == np.dtype(np.float64)
        else (Fraction(1, 2**16), Fraction(1, 2**22))
    )
    endpoint_radius = tuple(
        max(resources.multiply(max(abs(c), min(width, _ONE)), relative_pad), absolute_pad)
        for c in successor
    )
    endpoint = _prove_endpoint(
        binding,
        end,
        _symmetric_box(successor, endpoint_radius, resources),
        _dyadic_matrix(inverses[1], resources),
        resources,
    )
    if endpoint is None:
        return None, None
    # A common positive padding also allows coordinates with zero first-order
    # motion to vary quadratically within the tube.
    hull_radius = max(
        abs(resources.subtract(limit, c))
        for enclosure in (previous.enclosure, endpoint.enclosure)
        for c, pair in zip(center, enclosure, strict=True)
        for limit in pair
    )
    radius = resources.multiply(max(hull_radius, max(endpoint_radius)), Fraction(3, 2))
    tube = _symmetric_box(center, (radius,) * binding.dimension, resources)
    return (
        _prove_segment(
            binding,
            start,
            end,
            previous,
            endpoint,
            tube,
            _dyadic_matrix(inverses[0], resources),
            resources,
        ),
        None,
    )


@dataclass(frozen=True, slots=True)
class _Advance:
    segments: tuple[PolynomialBranchSegment, ...]
    attempts: int
    reason: PolynomialBranchStop
    native_failure: LinearSolveStatus | None = None


def _advance(
    binding: _Binding,
    numerical: SparsePolynomialSystem,
    start: Fraction,
    target: Fraction,
    maximum_step: Fraction,
    maximum_attempts: int,
    previous: PolynomialBranchEndpoint,
    resources: ExactProofResources,
    /,
) -> _Advance:
    current = start
    direction = _ONE if target >= start else -_ONE
    step = maximum_step
    attempts = 0
    native_failure = None
    segments: list[PolynomialBranchSegment] = []
    try:
        while current != target and attempts < maximum_attempts:
            binding.require_workspace(len(segments) + 1, resources)
            distance = min(step, abs(resources.subtract(target, current)))
            end = resources.add(current, resources.multiply(direction, distance))
            attempts += 1
            trial, failure = _try_segment(
                binding, numerical, current, end, previous, resources
            )
            if failure is not None:
                native_failure = failure
            if trial is None:
                if attempts < maximum_attempts:
                    step = resources.divide(distance, _TWO)
                continue
            segments.append(trial)
            current, previous = end, trial.endpoint
            if current != target and attempts < maximum_attempts:
                step = (
                    maximum_step
                    if distance >= resources.divide(maximum_step, _TWO)
                    else resources.add(distance, distance)
                )
    except ExactProofResourceError:
        return _Advance(
            tuple(segments),
            attempts,
            PolynomialBranchStop.PROOF_RESOURCE_LIMIT,
            native_failure,
        )
    reason = (
        PolynomialBranchStop.TARGET_REACHED
        if current == target
        else PolynomialBranchStop.ATTEMPT_LIMIT
    )
    return _Advance(tuple(segments), attempts, reason, native_failure)


@checked
def track_polynomial_branch(
    system: ExactSparsePolynomialSystem,
    /,
    *,
    parameter: str,
    unknowns: Sequence[str],
    start: _ExactScalar,
    target: _ExactScalar,
    initial_box: Sequence[tuple[_ExactScalar, _ExactScalar]],
    maximum_step: _ExactScalar,
    maximum_attempts: int = 64,
    resources: ExactProofResources = _DEFAULT_RESOURCES,
) -> PolynomialBranchResult:
    """Certify a selected regular root over a finite directed parameter interval.

    The initial isolating box and each segment are proved against the original
    integer or rational polynomial, not the numerical predictor's coefficients.
    Bisection never modifies an accepted endpoint. An attempt budget counts only
    nonzero trial segments, not initial certification. Resource refusal during
    proof returns the last proved prefix; inadmissible inputs raise before work.
    """
    if isinstance(unknowns, (str, bytes)):
        raise ValueError("Unknowns must be a sequence of coordinate labels, not a label.")
    if (
        isinstance(maximum_attempts, bool)
        or not isinstance(maximum_attempts, int)
        or maximum_attempts < 0
    ):
        raise ValueError("Maximum attempts must be a nonnegative integer.")
    start_ = resources.fraction(start)
    target_ = resources.fraction(target)
    maximum_step_ = resources.fraction(maximum_step)
    if maximum_step_ <= 0:
        raise ValueError("Maximum step must be positive.")
    unknowns_ = tuple(unknowns)
    binding = _bind(system, parameter, unknowns_, resources)
    initial = _input_box(initial_box, binding.dimension, resources)
    initial_endpoint = None
    advance = _Advance((), 0, PolynomialBranchStop.INITIAL_CANDIDATE_FAILED)
    numerical = _numeric_system(system, binding.coefficients)
    if numerical is not None:
        try:
            initial_endpoint, reason, failure = _start_endpoint(
                binding, numerical, start_, initial, resources
            )
        except ExactProofResourceError:
            reason = PolynomialBranchStop.PROOF_RESOURCE_LIMIT
            failure = None
        advance = (
            _Advance((), 0, reason, failure)
            if initial_endpoint is None
            else _advance(
                binding,
                numerical,
                start_,
                target_,
                maximum_step_,
                maximum_attempts,
                initial_endpoint,
                resources,
            )
        )
    return PolynomialBranchResult(
        binding.source_id,
        parameter,
        unknowns_,
        start_,
        target_,
        maximum_step_,
        maximum_attempts,
        initial_endpoint,
        advance.segments,
        advance.attempts,
        advance.reason,
        advance.native_failure,
    )


def _valid_box(box: _Box, n: int, resources: ExactProofResources, /) -> bool:
    if not isinstance(box, tuple) or len(box) != n:
        return False
    for pair in box:
        if not isinstance(pair, tuple) or len(pair) != 2:
            return False
        lo, hi = pair
        if not isinstance(lo, Fraction) or not isinstance(hi, Fraction):
            return False
        if resources.fraction(lo) > resources.fraction(hi):
            return False
    return True


def _valid_matrix(matrix: _Matrix, n: int, resources: ExactProofResources, /) -> bool:
    if not isinstance(matrix, tuple) or len(matrix) != n:
        return False
    for row in matrix:
        if not isinstance(row, tuple) or len(row) != n:
            return False
        for value in row:
            if not isinstance(value, Fraction):
                return False
            resources.fraction(value)
    return True


def _valid_contraction(value: Fraction, resources: ExactProofResources, /) -> bool:
    return isinstance(value, Fraction) and _ZERO <= resources.fraction(value) < _ONE


def _replay_endpoint(
    binding: _Binding,
    parameter: Fraction,
    endpoint: PolynomialBranchEndpoint,
    resources: ExactProofResources,
    /,
) -> bool:
    n = binding.dimension
    return (
        _valid_box(endpoint.isolating_box, n, resources)
        and _valid_box(endpoint.enclosure, n, resources)
        and _valid_matrix(endpoint.preconditioner, n, resources)
        and _valid_contraction(endpoint.contraction, resources)
        and _prove_endpoint(
            binding, parameter, endpoint.isolating_box, endpoint.preconditioner, resources
        )
        == endpoint
    )


def _replay_segments(
    binding: _Binding,
    result: PolynomialBranchResult,
    previous: PolynomialBranchEndpoint,
    resources: ExactProofResources,
    /,
) -> bool:
    n = binding.dimension
    current = result.start
    forward = result.target >= current
    for segment in result.segments:
        if not isinstance(segment, PolynomialBranchSegment) or not isinstance(
            segment.end, Fraction
        ):
            return False
        end = resources.fraction(segment.end)
        if (
            not isinstance(segment.start, Fraction)
            or resources.fraction(segment.start) != current
        ):
            return False
        if not (
            current < end <= result.target if forward else result.target <= end < current
        ):
            return False
        if abs(resources.subtract(end, current)) > result.maximum_step:
            return False
        if not (
            _valid_box(segment.tube, n, resources)
            and _valid_box(segment.sensitivity, n, resources)
            and _valid_box(segment.taylor_enclosure, n, resources)
            and _valid_matrix(segment.preconditioner, n, resources)
            and _valid_contraction(segment.contraction, resources)
            and isinstance(segment.endpoint, PolynomialBranchEndpoint)
            and _replay_endpoint(binding, end, segment.endpoint, resources)
        ):
            return False
        if (
            _prove_segment(
                binding,
                current,
                end,
                previous,
                segment.endpoint,
                segment.tube,
                segment.preconditioner,
                resources,
            )
            != segment
        ):
            return False
        current, previous = end, segment.endpoint
    if current == result.target:
        return result.stop_reason is PolynomialBranchStop.TARGET_REACHED
    return result.stop_reason is PolynomialBranchStop.PROOF_RESOURCE_LIMIT or (
        result.stop_reason is PolynomialBranchStop.ATTEMPT_LIMIT
        and result.attempts == result.maximum_attempts
    )


def _replay_branch(
    system: ExactSparsePolynomialSystem,
    result: PolynomialBranchResult,
    resources: ExactProofResources,
    /,
) -> _Binding | None:
    if not isinstance(result.start_endpoint, PolynomialBranchEndpoint):
        return None
    if not isinstance(result.unknowns, tuple) or not isinstance(result.segments, tuple):
        return None
    if (
        type(result.attempts) is not int
        or type(result.maximum_attempts) is not int
        or not len(result.segments) <= result.attempts <= result.maximum_attempts
    ):
        return None
    for value in (result.start, result.target, result.maximum_step):
        if not isinstance(value, Fraction):
            return None
        resources.fraction(value)
    if result.maximum_step <= 0:
        return None
    binding = _bind(system, result.parameter, result.unknowns, resources)
    binding.require_workspace(len(result.segments), resources)
    if binding.source_id != result.source_id:
        return None
    if not _replay_endpoint(binding, result.start, result.start_endpoint, resources):
        return None
    return (
        binding
        if _replay_segments(binding, result, result.start_endpoint, resources)
        else None
    )


@checked
def verify_polynomial_branch(
    system: ExactSparsePolynomialSystem,
    result: PolynomialBranchResult,
    /,
    *,
    resources: ExactProofResources = _DEFAULT_RESOURCES,
) -> bool:
    """Replay the proved start and all accepted receipts without numerical proposals.

    An empty proved prefix can certify the start alone. A result with no proved
    start, stale inputs, malformed receipts, or insufficient replay budget fails.
    """
    try:
        return _replay_branch(system, result, resources) is not None
    except (TypeError, ValueError):
        return False


@checked
def verify_polynomial_branch_membership(
    system: ExactSparsePolynomialSystem,
    result: PolynomialBranchResult,
    parameter: _ExactScalar,
    point: Sequence[_ExactScalar],
    /,
    *,
    resources: ExactProofResources = _DEFAULT_RESOURCES,
) -> bool:
    """Check that an exact point is the selected root at a proved parameter.

    Replay binds the point to the selected branch, rather than merely deciding
    whether the point solves the equations. Approximate candidates do not pass.
    """
    try:
        binding = _replay_branch(system, result, resources)
        if (
            binding is None
            or result.start_endpoint is None
            or len(point) != binding.dimension
        ):
            return False
        time = resources.fraction(parameter)
        box = result.start_endpoint.enclosure if time == result.start else None
        if box is None:
            for segment in result.segments:
                if (
                    min(segment.start, segment.end)
                    <= time
                    <= max(segment.start, segment.end)
                ):
                    box = segment.taylor_enclosure
                    break
        if box is None:
            return False
        candidate = tuple((value, value) for value in map(resources.fraction, point))
        if not _includes(box, candidate):
            return False
        coordinates = (*candidate, (time, time))
        values, _ = _polynomial_ranges(
            binding.terms,
            binding.dimension,
            tuple(coordinates[index] for index in binding.source_order),
            None,
            resources,
        )
        return all(value == _ZERO_RANGE for value in values)
    except (TypeError, ValueError):
        return False


__all__ = [
    "PolynomialBranchEndpoint",
    "PolynomialBranchResult",
    "PolynomialBranchSegment",
    "PolynomialBranchStop",
    "track_polynomial_branch",
    "verify_polynomial_branch",
    "verify_polynomial_branch_membership",
]
