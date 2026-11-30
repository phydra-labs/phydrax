#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Factorized interpolatory moments for high-frequency oscillatory test functions.

When test functions ``φ_k(x) = ∑_{t=1}^T ∏_{d=1}^D f_{k,t,d}(x_d)`` oscillate
much faster than a tensor collocation grid ``∏_d {x_{d,i}}``, pointwise tensor
quadrature suffers catastrophic aliasing. Replacing a smooth integrand ``q`` by
its tensor Lagrange interpolant ``I_N q(x) = ∑_i q(x_i) ∏_d L_{i_d}(x_d)`` and
precomputing the 1D moments

    Q_{k,t,d,i} = ∫_{a_d}^{b_d} f_{k,t,d}(x_d) L_i(x_d) dx_d

in host binary64 integrates ``φ_k · I_N q`` to machine precision while keeping
online evaluation axis-by-axis without materializing the dense Kronecker matrix.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from types import FunctionType
from typing import Any, assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .. import ein
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._host_table_cache import host_table_cache
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier, finite_real_scalar, positive_integer
from ..typing import (
    as_host_array,
    checked,
    ConvertibleToArray,
    Dim,
    HostFloat64,
    parse,
    Scope,
    Size,
)


class TestDim(Dim, minimum=1):
    """Number of oscillatory test functions in an interpolatory moment plan."""


class AxisNodeDim(Dim, minimum=2):
    """Number of collocation/interpolation nodes along a single tensor axis."""


type NodeRuleKind = Literal[
    "gauss-legendre",
    "chebyshev-lobatto",
    "uniform",
    "custom",
]
type FactorEvaluator = Callable[[np.ndarray], np.ndarray]

_EXACT_NODE_TOLERANCE = 1e-300
_BESSEL_TARGET_EPS = 1e-15


class _PreparedAxisHostData(NamedTuple):
    nodes_phys: np.ndarray
    nodes_ref: np.ndarray
    bary_weights: np.ndarray
    fine_x: np.ndarray
    fine_weighted_basis: np.ndarray
    refined_x: np.ndarray
    refined_weighted_basis: np.ndarray
    lebesgue_estimate: float


@host_table_cache(max_entries=64, max_bytes=1 << 20)
def _gauss_legendre_host(order: int, /) -> tuple[np.ndarray, np.ndarray]:
    """Cached host binary64 Gauss--Legendre rule on ``[-1, 1]``."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes = np.asarray(nodes, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _map_reference_to_interval(
    reference_nodes: np.ndarray, lower: float, upper: float, /
) -> np.ndarray:
    """Affine map ``[-1, 1] -> [lower, upper]`` preserving exact endpoints."""
    unit = 0.5 * (reference_nodes + 1.0)
    return (1.0 - unit) * lower + unit * upper


def _uniform_barycentric_weights(count: int, /) -> np.ndarray:
    """Normalized alternating binomial barycentric weights in log space."""
    degree = count - 1
    log_abs = np.array(
        [
            math.lgamma(degree + 1)
            - math.lgamma(index + 1)
            - math.lgamma(degree - index + 1)
            for index in range(count)
        ],
        dtype=np.float64,
    )
    log_abs -= np.max(log_abs)
    signs = (-1.0) ** np.arange(count, dtype=np.float64)
    weights = signs * np.exp(log_abs)
    if not np.all(np.isfinite(weights)) or np.any(weights == 0.0):
        raise ValueError(
            f"Uniform barycentric weights underflowed for num_nodes={count}."
        )
    return weights


def _general_barycentric_weights(nodes_ref: np.ndarray, /) -> np.ndarray:
    """Overflow-safe normalized barycentric weights for ascending nodes."""
    count = nodes_ref.shape[0]
    differences = np.abs(nodes_ref[:, None] - nodes_ref[None, :])
    differences[np.diag_indices(count)] = 1.0
    if np.any(differences <= 0.0):
        raise ValueError("Interpolation nodes must be strictly distinct.")
    log_abs = -np.sum(np.log(differences), axis=1)
    log_abs -= np.max(log_abs)
    signs = (-1.0) ** np.arange(count, dtype=np.float64)
    weights = signs * np.exp(log_abs)
    if not np.all(np.isfinite(weights)) or np.any(weights == 0.0):
        raise ValueError(
            "Custom node barycentric weights underflowed or became non-finite."
        )
    return weights


def _chebyshev_lobatto_reference(count: int, /) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric ascending Chebyshev--Lobatto nodes and exact barycentric weights."""
    indices = np.arange(count, dtype=np.float64)
    nodes_ref = np.sin(np.pi * (indices - 0.5 * (count - 1)) / float(count - 1))
    nodes_ref[0] = -1.0
    nodes_ref[-1] = 1.0
    bary_weights = (-1.0) ** indices
    bary_weights[0] *= 0.5
    bary_weights[-1] *= 0.5
    return nodes_ref, bary_weights


def _validate_custom_nodes(
    custom_nodes: ConvertibleToArray,
    lower: float,
    upper: float,
    num_nodes: int,
    /,
) -> np.ndarray:
    scope = Scope()
    parse(num_nodes, Size[AxisNodeDim], "num_nodes", scope=scope)
    nodes = as_host_array(
        custom_nodes, HostFloat64[AxisNodeDim], "custom_nodes", scope=scope
    )
    copied = np.array(nodes, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(copied)):
        raise ValueError("custom_nodes must contain only finite values.")
    if np.any(np.diff(copied) <= 0.0):
        raise ValueError("custom_nodes must be strictly increasing and distinct.")
    if copied[0] < lower or copied[-1] > upper:
        raise ValueError("custom_nodes must lie inside [lower, upper].")
    copied.setflags(write=False)
    return copied


def _barycentric_basis_matrix(
    eval_ref: np.ndarray,
    nodes_ref: np.ndarray,
    bary_weights: np.ndarray,
    /,
) -> np.ndarray:
    """Evaluate all Lagrange cardinal functions ``L_i(x_m)`` in ``[-1, 1]``."""
    differences = eval_ref[:, None] - nodes_ref[None, :]
    exact_mask = np.abs(differences) <= _EXACT_NODE_TOLERANCE
    has_exact = np.any(exact_mask, axis=1)
    safe_differences = np.where(exact_mask, 1.0, differences)
    terms = bary_weights[None, :] / safe_differences
    denominator = np.sum(terms, axis=1, keepdims=True)
    safe_denominator = np.where(has_exact[:, None], 1.0, denominator)
    basis = terms / safe_denominator
    if np.any(has_exact):
        basis = np.where(has_exact[:, None], exact_mask.astype(np.float64), basis)
    return basis


def _composite_gauss_legendre(
    lower: float,
    upper: float,
    subintervals: int,
    order: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return reference nodes, physical nodes, and physical weights on ``[lower, upper]``."""
    ref_t, ref_w = _gauss_legendre_host(order)
    half_step = 1.0 / float(subintervals)
    centers = -1.0 + (2.0 * np.arange(subintervals, dtype=np.float64) + 1.0) * half_step
    tau = (centers[:, None] + half_step * ref_t[None, :]).reshape((-1,))
    weights_ref = np.broadcast_to(
        half_step * ref_w[None, :], (subintervals, order)
    ).reshape((-1,))
    x_phys = _map_reference_to_interval(tau, lower, upper)
    w_phys = 0.5 * (upper - lower) * weights_ref
    return tau, x_phys, w_phys


def _estimate_lebesgue_constant(
    nodes_ref: np.ndarray,
    bary_weights: np.ndarray,
    extra_basis: np.ndarray,
    /,
) -> float:
    """Estimate ``max_{x in [a, b]} sum_i |L_i(x)|`` including endpoints."""
    probe_count = max(129, 4 * nodes_ref.shape[0] + 1)
    probe_ref, _ = _chebyshev_lobatto_reference(probe_count)
    probe_basis = _barycentric_basis_matrix(probe_ref, nodes_ref, bary_weights)
    probe_max = float(np.max(np.sum(np.abs(probe_basis), axis=1)))
    extra_max = float(np.max(np.sum(np.abs(extra_basis), axis=1)))
    return max(1.0, probe_max, extra_max)


def _evaluator_identity(evaluator: FactorEvaluator, /) -> str:
    if isinstance(evaluator, FunctionType):
        return f"{evaluator.__module__}.{evaluator.__qualname__}"
    return f"{type(evaluator).__module__}.{type(evaluator).__qualname__}"


def _common_inexact_dtype(*dtypes: np.dtype[Any]) -> np.dtype[Any]:
    combined = np.result_type(*dtypes)
    if not np.issubdtype(combined, np.inexact):
        combined = np.result_type(combined, np.float64)
    return jax.dtypes.canonicalize_dtype(combined)


@final
class InterpolatoryAxisSpec(StrictModule, NonTrainableState):
    """One-dimensional collocation grid and composite fine quadrature contract."""

    __strict_contract__ = True

    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)
    num_nodes: Size[AxisNodeDim] = eqx.field(static=True)
    node_rule: NodeRuleKind = eqx.field(static=True)
    custom_nodes: HostFloat64[AxisNodeDim] | None
    fine_subintervals: int = eqx.field(static=True)
    fine_quadrature_order: int = eqx.field(static=True)

    def __init__(
        self,
        lower: float,
        upper: float,
        num_nodes: int,
        node_rule: NodeRuleKind = "gauss-legendre",
        custom_nodes: ConvertibleToArray | None = None,
        fine_subintervals: int = 1,
        fine_quadrature_order: int = 32,
    ) -> None:
        lower_ = finite_real_scalar(lower, "lower")
        upper_ = finite_real_scalar(upper, "upper")
        if lower_ >= upper_:
            raise ValueError(
                f"lower ({lower_}) must be strictly less than upper ({upper_})."
            )
        num_nodes_ = positive_integer(num_nodes, "num_nodes")
        if num_nodes_ < 2:
            raise ValueError("num_nodes must be at least 2.")
        rule_ = parse(node_rule, NodeRuleKind, "node_rule")
        subintervals_ = positive_integer(fine_subintervals, "fine_subintervals")
        order_ = positive_integer(fine_quadrature_order, "fine_quadrature_order")
        validated_custom: np.ndarray | None
        if rule_ == "custom":
            if custom_nodes is None:
                raise ValueError("custom_nodes is required when node_rule='custom'.")
            validated_custom = _validate_custom_nodes(
                custom_nodes, lower_, upper_, num_nodes_
            )
        else:
            if custom_nodes is not None:
                raise ValueError(
                    "custom_nodes may only be provided when node_rule='custom'."
                )
            validated_custom = None
        self.lower = lower_
        self.upper = upper_
        self.num_nodes = num_nodes_
        self.node_rule = rule_
        self.custom_nodes = validated_custom
        self.fine_subintervals = subintervals_
        self.fine_quadrature_order = order_

    def auto_fine_subintervals(self, max_frequency: float) -> int:
        """Recommend composite Gauss--Legendre subintervals for ``max_frequency``.

        Uses the asymptotic Bessel accuracy threshold of order-``P`` Gauss--Legendre
        quadrature for oscillatory factors up to frequency ``max_frequency`` (cycles
        per unit length, conservatively covering ``sin(ν π x)`` at ``max_frequency=ν``
        and ``sin(2 π f x)`` at ``max_frequency=f``) multiplied by degree-``(N-1)``
        Lagrange basis polynomials.
        """
        freq = finite_real_scalar(max_frequency, "max_frequency")
        if freq < 0.0:
            raise ValueError("max_frequency must be nonnegative.")
        if freq == 0.0 and 2 * self.fine_quadrature_order - 1 >= self.num_nodes - 1:
            return 1
        order = self.fine_quadrature_order
        k_max = (4.0 * order / math.e) * (_BESSEL_TARGET_EPS ** (1.0 / (2.0 * order)))
        half_phase = math.pi * freq * (self.upper - self.lower)
        basis_phase = 0.5 * math.pi * (self.num_nodes - 1)
        return max(1, math.ceil((half_phase + basis_phase) / max(k_max, 1e-12)))


def _axis_nodes_and_barycentric_weights(
    axis: InterpolatoryAxisSpec, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return physical nodes, reference nodes in ``[-1, 1]``, and barycentric weights."""
    match axis.node_rule:
        case "gauss-legendre":
            nodes_ref, quad_weights = _gauss_legendre_host(axis.num_nodes)
            signs = (-1.0) ** np.arange(axis.num_nodes, dtype=np.float64)
            # Wang--Huybrechs--Vandewalle (2014) exact O(N) formula for GL weights.
            bary_weights = signs * np.sqrt((1.0 - nodes_ref * nodes_ref) * quad_weights)
            bary_weights = bary_weights / np.max(np.abs(bary_weights))
            nodes_phys = _map_reference_to_interval(nodes_ref, axis.lower, axis.upper)
            return nodes_phys, nodes_ref, bary_weights
        case "chebyshev-lobatto":
            nodes_ref, bary_weights = _chebyshev_lobatto_reference(axis.num_nodes)
            nodes_phys = _map_reference_to_interval(nodes_ref, axis.lower, axis.upper)
            return nodes_phys, nodes_ref, bary_weights
        case "uniform":
            nodes_ref = np.linspace(-1.0, 1.0, axis.num_nodes, dtype=np.float64)
            bary_weights = _uniform_barycentric_weights(axis.num_nodes)
            nodes_phys = np.linspace(
                axis.lower, axis.upper, axis.num_nodes, dtype=np.float64
            )
            return nodes_phys, nodes_ref, bary_weights
        case "custom":
            if axis.custom_nodes is None:
                raise RuntimeError("Custom InterpolatoryAxisSpec has no custom_nodes.")
            nodes_phys = np.asarray(axis.custom_nodes, dtype=np.float64)
            nodes_ref = (2.0 * nodes_phys - (axis.lower + axis.upper)) / (
                axis.upper - axis.lower
            )
            bary_weights = _general_barycentric_weights(nodes_ref)
            return nodes_phys, nodes_ref, bary_weights
        case _:
            assert_never(axis.node_rule)


def _validate_axes_sequence(
    axes: Sequence[InterpolatoryAxisSpec], /
) -> tuple[InterpolatoryAxisSpec, ...]:
    if isinstance(axes, (str, bytes)) or not isinstance(axes, Sequence):
        raise TypeError("axes must be a sequence of InterpolatoryAxisSpec values.")
    axes_tuple = tuple(axes)
    if not axes_tuple:
        raise ValueError("axes must contain at least one InterpolatoryAxisSpec.")
    for position, axis in enumerate(axes_tuple):
        if not isinstance(axis, InterpolatoryAxisSpec):
            raise TypeError(
                f"axes[{position}] must be an InterpolatoryAxisSpec; "
                f"got {type(axis).__name__}."
            )
    return axes_tuple


def _validate_factor_evaluators(
    factor_evaluators: Sequence[Sequence[FactorEvaluator]],
    ndim: int,
    /,
) -> tuple[tuple[FactorEvaluator, ...], ...]:
    if isinstance(factor_evaluators, (str, bytes)) or not isinstance(
        factor_evaluators, Sequence
    ):
        raise TypeError("factor_evaluators must be a sequence of per-term sequences.")
    terms = tuple(factor_evaluators)
    if not terms:
        raise ValueError("factor_evaluators must contain at least one product term.")
    validated: list[tuple[FactorEvaluator, ...]] = []
    for term_index, term in enumerate(terms):
        if isinstance(term, (str, bytes)) or not isinstance(term, Sequence):
            raise TypeError(
                f"factor_evaluators[{term_index}] must be a sequence of callables."
            )
        term_tuple = tuple(term)
        if len(term_tuple) != ndim:
            raise ValueError(
                f"factor_evaluators[{term_index}] has length {len(term_tuple)}, "
                f"expected {ndim} to match axes."
            )
        for axis_index, evaluator in enumerate(term_tuple):
            if not callable(evaluator):
                raise TypeError(
                    f"factor_evaluators[{term_index}][{axis_index}] must be callable."
                )
        validated.append(term_tuple)
    return tuple(validated)


def _axis_fingerprint_payload(axis: InterpolatoryAxisSpec, /) -> dict[str, Any]:
    return {
        "lower": axis.lower,
        "upper": axis.upper,
        "num_nodes": axis.num_nodes,
        "node_rule": axis.node_rule,
        "fine_subintervals": axis.fine_subintervals,
        "fine_quadrature_order": axis.fine_quadrature_order,
        "custom_nodes": (
            None
            if axis.custom_nodes is None
            else array_tree_fingerprint(axis.custom_nodes)
        ),
    }


def _resolve_evaluator_ids(
    evaluators_tuple: tuple[tuple[FactorEvaluator, ...], ...],
    evaluator_ids: Sequence[Sequence[str]] | None,
    ndim: int,
    /,
) -> tuple[tuple[str, ...], ...]:
    if evaluator_ids is None:
        return tuple(
            tuple(_evaluator_identity(fn) for fn in term) for term in evaluators_tuple
        )
    if isinstance(evaluator_ids, (str, bytes)) or not isinstance(evaluator_ids, Sequence):
        raise TypeError(
            "evaluator_ids must be a sequence of per-term identifier sequences."
        )
    id_terms = tuple(evaluator_ids)
    if len(id_terms) != len(evaluators_tuple):
        raise ValueError(
            f"evaluator_ids has {len(id_terms)} terms, expected {len(evaluators_tuple)}."
        )
    resolved: list[tuple[str, ...]] = []
    for term_index, term_ids in enumerate(id_terms):
        if isinstance(term_ids, (str, bytes)) or not isinstance(term_ids, Sequence):
            raise TypeError(
                f"evaluator_ids[{term_index}] must be a sequence of non-empty strings."
            )
        if len(term_ids) != ndim:
            raise ValueError(
                f"evaluator_ids[{term_index}] has length {len(term_ids)}, expected {ndim}."
            )
        resolved.append(
            tuple(
                canonical_identifier(entry, f"evaluator_ids[{term_index}][{axis_index}]")
                for axis_index, entry in enumerate(term_ids)
            )
        )
    return tuple(resolved)


@final
class InterpolatoryMomentPlan(StrictModule, NonTrainableState):
    """Factorized sum-of-products test-function interpolatory moment plan."""

    __strict_contract__ = True

    axes: tuple[InterpolatoryAxisSpec, ...]
    factor_evaluators: tuple[tuple[FactorEvaluator, ...], ...]
    evaluator_ids: tuple[tuple[str, ...], ...] = eqx.field(static=True)
    num_tests: Size[TestDim] = eqx.field(static=True)
    max_dense_elements: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        axes: Sequence[InterpolatoryAxisSpec],
        factor_evaluators: Sequence[Sequence[FactorEvaluator]],
        num_tests: int,
        max_dense_elements: int = 16_000_000,
        *,
        evaluator_ids: Sequence[Sequence[str]] | None = None,
    ) -> None:
        axes_tuple = _validate_axes_sequence(axes)
        evaluators_tuple = _validate_factor_evaluators(factor_evaluators, len(axes_tuple))
        resolved_eval_ids = _resolve_evaluator_ids(
            evaluators_tuple, evaluator_ids, len(axes_tuple)
        )
        num_tests_ = positive_integer(num_tests, "num_tests")
        max_dense_ = positive_integer(max_dense_elements, "max_dense_elements")
        plan_id = canonical_fingerprint(
            {
                "kind": "interpolatory-moment-plan",
                "axes": [_axis_fingerprint_payload(axis) for axis in axes_tuple],
                "num_tests": num_tests_,
                "num_terms": len(evaluators_tuple),
                "max_dense_elements": max_dense_,
                "evaluators": [list(term) for term in resolved_eval_ids],
            }
        )
        self.axes = axes_tuple
        self.factor_evaluators = evaluators_tuple
        self.evaluator_ids = resolved_eval_ids
        self.num_tests = num_tests_
        self.max_dense_elements = max_dense_
        self.plan_id = plan_id

    @classmethod
    def from_separable_factors(
        cls,
        axes: Sequence[InterpolatoryAxisSpec],
        factors_per_axis: Sequence[FactorEvaluator],
        num_tests: int | None = None,
        *,
        max_dense_elements: int = 16_000_000,
        evaluator_ids: Sequence[str] | None = None,
    ) -> InterpolatoryMomentPlan:
        """Construct a single-term plan for ``φ_k(x) = ∏_d f_{k,d}(x_d)``."""
        axes_tuple = _validate_axes_sequence(axes)
        if isinstance(factors_per_axis, (str, bytes)) or not isinstance(
            factors_per_axis, Sequence
        ):
            raise TypeError(
                "factors_per_axis must be a sequence of per-axis factor evaluators."
            )
        factors_tuple = tuple(factors_per_axis)
        if len(factors_tuple) != len(axes_tuple):
            raise ValueError(
                f"factors_per_axis has length {len(factors_tuple)}, "
                f"expected {len(axes_tuple)} to match axes."
            )
        for axis_index, evaluator in enumerate(factors_tuple):
            if not callable(evaluator):
                raise TypeError(f"factors_per_axis[{axis_index}] must be callable.")
        if num_tests is None:
            midpoint = np.asarray(
                [0.5 * (axes_tuple[0].lower + axes_tuple[0].upper)],
                dtype=np.float64,
            )
            probe = np.asarray(factors_tuple[0](midpoint))
            if probe.ndim != 2 or probe.shape[1] != 1 or probe.shape[0] < 1:
                raise ValueError(
                    "Unable to infer num_tests: factors_per_axis[0] must return "
                    "shape (num_tests, len(x_1d)) with num_tests >= 1."
                )
            resolved_tests = probe.shape[0]
        else:
            resolved_tests = positive_integer(num_tests, "num_tests")
        if evaluator_ids is not None and (
            isinstance(evaluator_ids, (str, bytes))
            or not isinstance(evaluator_ids, Sequence)
        ):
            raise TypeError(
                "evaluator_ids must be a sequence of per-axis non-empty strings."
            )
        wrapped_ids: tuple[Sequence[str], ...] | None = (
            None if evaluator_ids is None else (evaluator_ids,)
        )
        return cls(
            axes_tuple,
            (factors_tuple,),
            resolved_tests,
            max_dense_elements=max_dense_elements,
            evaluator_ids=wrapped_ids,
        )

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def num_terms(self) -> int:
        return len(self.factor_evaluators)

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple(axis.num_nodes for axis in self.axes)


@final
class InterpolatoryAliasingAudit(StrictModule, NonTrainableState):
    """Host-certified 1D quadrature convergence, Lebesgue, and factor-variation audit."""

    interpolation_grid_shape: tuple[int, ...] = eqx.field(static=True)
    fine_points_per_axis: tuple[int, ...] = eqx.field(static=True)
    polynomial_exactness_degrees: tuple[int, ...] = eqx.field(static=True)
    max_lebesgue_estimate: float = eqx.field(static=True)
    max_factor_variation: float = eqx.field(static=True)
    fine_convergence_defect: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        interpolation_grid_shape: Sequence[int],
        fine_points_per_axis: Sequence[int],
        polynomial_exactness_degrees: Sequence[int],
        max_lebesgue_estimate: float,
        max_factor_variation: float,
        fine_convergence_defect: float,
    ) -> None:
        grid = tuple(
            positive_integer(count, "interpolation_grid_shape")
            for count in interpolation_grid_shape
        )
        if not grid or any(count < 2 for count in grid):
            raise ValueError(
                "interpolation_grid_shape must be nonempty with each extent >= 2."
            )
        fine = tuple(
            positive_integer(count, "fine_points_per_axis")
            for count in fine_points_per_axis
        )
        degrees = tuple(
            positive_integer(degree, "polynomial_exactness_degrees")
            for degree in polynomial_exactness_degrees
        )
        if len(fine) != len(grid) or len(degrees) != len(grid):
            raise ValueError(
                "Audit per-axis tuples must match len(interpolation_grid_shape)."
            )
        lebesgue = finite_real_scalar(max_lebesgue_estimate, "max_lebesgue_estimate")
        variation = finite_real_scalar(max_factor_variation, "max_factor_variation")
        defect = finite_real_scalar(fine_convergence_defect, "fine_convergence_defect")
        if lebesgue < 1.0:
            raise ValueError("max_lebesgue_estimate must be at least 1.0.")
        if variation < 0.0:
            raise ValueError("max_factor_variation must be nonnegative.")
        if defect < 0.0:
            raise ValueError("fine_convergence_defect must be nonnegative.")
        self.interpolation_grid_shape = grid
        self.fine_points_per_axis = fine
        self.polynomial_exactness_degrees = degrees
        self.max_lebesgue_estimate = lebesgue
        self.max_factor_variation = variation
        self.fine_convergence_defect = defect


def _resolve_values_tensor(
    values: ArrayLike, grid_shape: tuple[int, ...], /
) -> tuple[Array, tuple[int, ...]]:
    """Validate and reshape ``(..., *grid_shape)`` or ``(..., ∏ N_d)`` inputs."""
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be a numeric array.")
    arr = jnp.asarray(values)
    if jnp.issubdtype(arr.dtype, jnp.bool_) or not jnp.issubdtype(arr.dtype, jnp.number):
        raise TypeError(
            f"values must have a real or complex numeric dtype; got {arr.dtype}."
        )
    ndim = len(grid_shape)
    total_nodes = math.prod(grid_shape)
    if arr.ndim >= ndim and arr.shape[-ndim:] == grid_shape:
        return arr, arr.shape[:-ndim]
    if ndim > 1 and arr.ndim >= 1 and arr.shape[-1] == total_nodes:
        batch_shape = arr.shape[:-1]
        return arr.reshape((*batch_shape, *grid_shape)), batch_shape
    expected = (
        f"(..., *{grid_shape}) or (..., {total_nodes})"
        if ndim > 1
        else f"(..., {grid_shape[0]})"
    )
    raise ValueError(
        f"values shape {arr.shape} is incompatible with expected {expected}."
    )


def _contract_term_moments(
    values_batched: Array,
    term_matrices: tuple[Array, ...],
    order: tuple[int, ...],
    target_dtype: np.dtype[Any],
    /,
) -> Array:
    """Contract one separable term axis-by-axis without Kronecker materialization."""
    batch_label = 0
    test_label = 1
    active_axes = list(range(len(term_matrices)))
    current = values_batched
    current_labels = [batch_label] + [2 + axis for axis in active_axes]
    for axis in order:
        axis_label = 2 + axis
        factor = term_matrices[axis].astype(target_dtype)
        active_axes.remove(axis)
        next_labels = [batch_label, test_label] + [2 + rem for rem in active_axes]
        current = ein.contract(
            current,
            tuple(current_labels),
            factor,
            (test_label, axis_label),
            tuple(next_labels),
        )
        current_labels = next_labels
    return current


def _validate_prepared_nodes(
    nodes_per_axis: Sequence[Array], grid_shape: tuple[int, ...], /
) -> tuple[Array, ...]:
    nodes = tuple(nodes_per_axis)
    if len(nodes) != len(grid_shape):
        raise ValueError("nodes_per_axis length must match len(grid_shape).")
    for axis_index, node_array in enumerate(nodes):
        if not isinstance(node_array, Array):
            raise TypeError(f"nodes_per_axis[{axis_index}] must be a jax.Array.")
        if node_array.shape != (grid_shape[axis_index],):
            raise ValueError(
                f"nodes_per_axis[{axis_index}] shape {node_array.shape} "
                f"does not match {(grid_shape[axis_index],)}."
            )
        if not jnp.issubdtype(node_array.dtype, jnp.floating):
            raise TypeError(
                f"nodes_per_axis[{axis_index}] must have real floating dtype."
            )
    return nodes


def _validate_prepared_factor_matrices(
    factor_matrices: Sequence[Sequence[Array]],
    grid_shape: tuple[int, ...],
    num_tests: int,
    /,
) -> tuple[tuple[Array, ...], ...]:
    terms = tuple(tuple(term) for term in factor_matrices)
    if not terms:
        raise ValueError("factor_matrices must contain at least one term.")
    for term_index, term in enumerate(terms):
        if len(term) != len(grid_shape):
            raise ValueError(
                f"factor_matrices[{term_index}] length must match len(grid_shape)."
            )
        for axis_index, matrix in enumerate(term):
            if not isinstance(matrix, Array):
                raise TypeError(
                    f"factor_matrices[{term_index}][{axis_index}] must be a jax.Array."
                )
            expected_shape = (num_tests, grid_shape[axis_index])
            if matrix.shape != expected_shape:
                raise ValueError(
                    f"factor_matrices[{term_index}][{axis_index}] shape "
                    f"{matrix.shape} does not match {expected_shape}."
                )
            if not jnp.issubdtype(matrix.dtype, jnp.inexact):
                raise TypeError(
                    f"factor_matrices[{term_index}][{axis_index}] must have "
                    "real or complex floating dtype."
                )
    return terms


@final
class PreparedInterpolatoryMoments(StrictModule, NonTrainableState):
    """Prepared 1D interpolatory moment factors with axis-by-axis online contraction."""

    __strict_contract__ = True

    nodes_per_axis: tuple[Array, ...]
    factor_matrices: tuple[tuple[Array, ...], ...]
    grid_shape: tuple[int, ...] = eqx.field(static=True)
    num_tests: Size[TestDim] = eqx.field(static=True)
    max_dense_elements: int = eqx.field(static=True)
    audit: InterpolatoryAliasingAudit
    plan_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        nodes_per_axis: Sequence[Array],
        factor_matrices: Sequence[Sequence[Array]],
        grid_shape: Sequence[int],
        num_tests: int,
        max_dense_elements: int,
        audit: InterpolatoryAliasingAudit,
        plan_id: str,
    ) -> None:
        grid = tuple(positive_integer(count, "grid_shape") for count in grid_shape)
        if not grid or any(count < 2 for count in grid):
            raise ValueError("grid_shape must be nonempty with each extent >= 2.")
        num_tests_ = positive_integer(num_tests, "num_tests")
        max_dense_ = positive_integer(max_dense_elements, "max_dense_elements")
        if audit.interpolation_grid_shape != grid:
            raise ValueError("audit.interpolation_grid_shape does not match grid_shape.")
        plan_id_ = canonical_identifier(plan_id, "plan_id")
        nodes = _validate_prepared_nodes(nodes_per_axis, grid)
        terms = _validate_prepared_factor_matrices(factor_matrices, grid, num_tests_)
        prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-interpolatory-moments",
                "plan_id": plan_id_,
                "nodes_per_axis": array_tree_fingerprint(nodes),
                "factor_matrices": array_tree_fingerprint(terms),
            }
        )
        self.nodes_per_axis = nodes
        self.factor_matrices = terms
        self.grid_shape = grid
        self.num_tests = num_tests_
        self.max_dense_elements = max_dense_
        self.audit = audit
        self.plan_id = plan_id_
        self.prepared_id = prepared_id

    @property
    def ndim(self) -> int:
        return len(self.grid_shape)

    @property
    def num_terms(self) -> int:
        return len(self.factor_matrices)

    @property
    def total_nodes(self) -> int:
        return math.prod(self.grid_shape)

    def coordinates(self) -> Array:
        """Return C-order flattened tensor collocation grid of shape ``(∏ N_d, D)``."""
        grids = jnp.meshgrid(*self.nodes_per_axis, indexing="ij")
        stacked = jnp.stack(grids, axis=-1)
        return stacked.reshape((self.total_nodes, self.ndim))

    def moments(self, values: ArrayLike, /) -> Array:
        """Contract grid values against prepared 1D moments to return ``(..., num_tests)``."""
        tensor, batch_shape = _resolve_values_tensor(values, self.grid_shape)
        target_dtype = _common_inexact_dtype(
            tensor.dtype,
            *(matrix.dtype for term in self.factor_matrices for matrix in term),
        )
        batch_size = math.prod(batch_shape)
        batched = tensor.reshape((batch_size, *self.grid_shape)).astype(target_dtype)
        # Contract the largest grid axes first to minimize peak intermediate storage.
        contraction_order = tuple(
            sorted(range(self.ndim), key=lambda axis: (-self.grid_shape[axis], axis))
        )
        accumulated: Array | None = None
        for term in self.factor_matrices:
            term_result = _contract_term_moments(
                batched, term, contraction_order, target_dtype
            )
            accumulated = (
                term_result if accumulated is None else accumulated + term_result
            )
        if accumulated is None:
            raise RuntimeError("PreparedInterpolatoryMoments contained no terms.")
        return accumulated.reshape((*batch_shape, self.num_tests))

    def dense_weight_matrix(self) -> Array:
        """Materialize ``(num_tests, ∏ N_d)`` weights when within ``max_dense_elements``."""
        total_nodes = self.total_nodes
        dense_elements = self.num_tests * total_nodes
        if dense_elements > self.max_dense_elements:
            raise ValueError(
                f"Dense weight matrix requires {dense_elements} elements "
                f"(num_tests={self.num_tests}, total_nodes={total_nodes}), "
                f"exceeding max_dense_elements={self.max_dense_elements}."
            )
        target_dtype = _common_inexact_dtype(
            *(matrix.dtype for term in self.factor_matrices for matrix in term)
        )
        accumulated: Array | None = None
        for term in self.factor_matrices:
            dense_term = term[0].astype(target_dtype)
            for matrix in term[1:]:
                dense_term = ein.contract(
                    "km,kn->kmn", dense_term, matrix.astype(target_dtype)
                ).reshape((self.num_tests, -1))
            accumulated = dense_term if accumulated is None else accumulated + dense_term
        if accumulated is None:
            raise RuntimeError("PreparedInterpolatoryMoments contained no terms.")
        return accumulated


def _evaluate_factor(
    evaluator: FactorEvaluator,
    x_points: np.ndarray,
    num_tests: int,
    term_index: int,
    axis_index: int,
    /,
) -> np.ndarray:
    raw = evaluator(x_points)
    if isinstance(raw, jax.core.Tracer):
        raise TypeError(
            f"Factor evaluator for term {term_index}, axis {axis_index} "
            "must evaluate on host arrays, not JAX tracers."
        )
    array = np.asarray(raw)
    expected = (num_tests, x_points.shape[0])
    if array.ndim != 2 or array.shape != expected:
        raise ValueError(
            f"Factor evaluator for term {term_index}, axis {axis_index} must "
            f"return shape {expected}; got {array.shape}."
        )
    if array.dtype.kind in "fiu":
        host = array.astype(np.float64, copy=False)
        if not np.all(np.isfinite(host)):
            raise ValueError(
                f"Factor evaluator for term {term_index}, axis {axis_index} "
                "returned non-finite values."
            )
        return host
    if array.dtype.kind == "c":
        host = array.astype(np.complex128, copy=False)
        if not (np.all(np.isfinite(host.real)) and np.all(np.isfinite(host.imag))):
            raise ValueError(
                f"Factor evaluator for term {term_index}, axis {axis_index} "
                "returned non-finite complex values."
            )
        return host
    raise TypeError(
        f"Factor evaluator for term {term_index}, axis {axis_index} must "
        f"return real or complex numeric values; got dtype {array.dtype}."
    )


def _integrate_factor_matrix(
    factor_values: np.ndarray, weighted_basis: np.ndarray, /
) -> np.ndarray:
    if factor_values.dtype.kind == "c":
        real_part = factor_values.real @ weighted_basis
        imag_part = factor_values.imag @ weighted_basis
        return real_part + 1j * imag_part
    return factor_values @ weighted_basis


def _factor_total_variation(factor_values: np.ndarray, /) -> float:
    if factor_values.shape[1] < 2:
        return 0.0
    variations = np.sum(np.abs(np.diff(factor_values, axis=1)), axis=1)
    return float(np.max(variations))


def _relative_moment_defect(coarse: np.ndarray, refined: np.ndarray, /) -> float:
    row_diff = np.max(np.abs(coarse - refined), axis=1)
    row_scale = np.maximum(1e-12, np.max(np.abs(refined), axis=1))
    return float(np.max(row_diff / row_scale))


def _prepare_axis_host_data(axis: InterpolatoryAxisSpec, /) -> _PreparedAxisHostData:
    nodes_phys, nodes_ref, bary_weights = _axis_nodes_and_barycentric_weights(axis)
    fine_tau, fine_x, fine_w = _composite_gauss_legendre(
        axis.lower, axis.upper, axis.fine_subintervals, axis.fine_quadrature_order
    )
    fine_basis = _barycentric_basis_matrix(fine_tau, nodes_ref, bary_weights)
    fine_weighted_basis = fine_w[:, None] * fine_basis

    ref_tau, ref_x, ref_w = _composite_gauss_legendre(
        axis.lower, axis.upper, 2 * axis.fine_subintervals, axis.fine_quadrature_order
    )
    ref_basis = _barycentric_basis_matrix(ref_tau, nodes_ref, bary_weights)
    ref_weighted_basis = ref_w[:, None] * ref_basis
    lebesgue = _estimate_lebesgue_constant(nodes_ref, bary_weights, ref_basis)
    return _PreparedAxisHostData(
        nodes_phys=nodes_phys,
        nodes_ref=nodes_ref,
        bary_weights=bary_weights,
        fine_x=fine_x,
        fine_weighted_basis=fine_weighted_basis,
        refined_x=ref_x,
        refined_weighted_basis=ref_weighted_basis,
        lebesgue_estimate=lebesgue,
    )


@checked
def prepare_interpolatory_moments(
    plan: InterpolatoryMomentPlan, /
) -> PreparedInterpolatoryMoments:
    """Precompute 1D interpolatory moment matrices on host in binary64 with audit."""
    axis_data = tuple(_prepare_axis_host_data(axis) for axis in plan.axes)
    max_lebesgue = max(data.lebesgue_estimate for data in axis_data)
    max_variation = 0.0
    max_defect = 0.0

    prepared_terms: list[tuple[Array, ...]] = []
    for term_index, term_evaluators in enumerate(plan.factor_evaluators):
        term_arrays: list[Array] = []
        for axis_index, (evaluator, data) in enumerate(
            zip(term_evaluators, axis_data, strict=True)
        ):
            fine_values = _evaluate_factor(
                evaluator, data.fine_x, plan.num_tests, term_index, axis_index
            )
            refined_values = _evaluate_factor(
                evaluator, data.refined_x, plan.num_tests, term_index, axis_index
            )
            moments_coarse = _integrate_factor_matrix(
                fine_values, data.fine_weighted_basis
            )
            moments_refined = _integrate_factor_matrix(
                refined_values, data.refined_weighted_basis
            )
            if not (
                np.all(np.isfinite(moments_coarse.real))
                and np.all(np.isfinite(moments_coarse.imag))
            ):
                raise ValueError(
                    f"Prepared 1D moment matrix for term {term_index}, axis "
                    f"{axis_index} is non-finite."
                )
            max_variation = max(max_variation, _factor_total_variation(refined_values))
            max_defect = max(
                max_defect, _relative_moment_defect(moments_coarse, moments_refined)
            )
            target_dtype = jax.dtypes.canonicalize_dtype(moments_coarse.dtype)
            term_arrays.append(jnp.asarray(moments_coarse, dtype=target_dtype))
        prepared_terms.append(tuple(term_arrays))

    node_dtype = jax.dtypes.canonicalize_dtype(np.dtype(np.float64))
    nodes_per_axis = tuple(
        jnp.asarray(data.nodes_phys, dtype=node_dtype) for data in axis_data
    )
    grid_shape = tuple(axis.num_nodes for axis in plan.axes)
    audit = InterpolatoryAliasingAudit(
        interpolation_grid_shape=grid_shape,
        fine_points_per_axis=tuple(
            axis.fine_subintervals * axis.fine_quadrature_order for axis in plan.axes
        ),
        polynomial_exactness_degrees=tuple(axis.num_nodes - 1 for axis in plan.axes),
        max_lebesgue_estimate=max_lebesgue,
        max_factor_variation=max_variation,
        fine_convergence_defect=max_defect,
    )
    return PreparedInterpolatoryMoments(
        nodes_per_axis=nodes_per_axis,
        factor_matrices=tuple(prepared_terms),
        grid_shape=grid_shape,
        num_tests=plan.num_tests,
        max_dense_elements=plan.max_dense_elements,
        audit=audit,
        plan_id=plan.plan_id,
    )


__all__ = [
    "AxisNodeDim",
    "FactorEvaluator",
    "InterpolatoryAliasingAudit",
    "InterpolatoryAxisSpec",
    "InterpolatoryMomentPlan",
    "NodeRuleKind",
    "PreparedInterpolatoryMoments",
    "TestDim",
    "prepare_interpolatory_moments",
]
