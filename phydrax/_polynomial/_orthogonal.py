#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Integral
from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike
from scipy.special import eval_legendre, roots_jacobi

from phydrax import ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._host_table_cache import host_table_cache
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse


OrthogonalFamily: TypeAlias = Literal[
    "chebyshev",
    "legendre",
    "hermite",
    "hermite_e",
    "laguerre",
]
LegendreRuleKind: TypeAlias = Literal["gauss", "radau", "lobatto"]


def _validated_rule_arrays(
    nodes: ArrayLike, weights: ArrayLike, measure_mass: float, /
) -> tuple[np.ndarray, np.ndarray, float]:
    nodes_host = np.asarray(nodes)
    weights_host = np.asarray(weights)
    if (
        nodes_host.ndim != 1
        or weights_host.shape != nodes_host.shape
        or not nodes_host.size
    ):
        raise ValueError("Orthogonal rule nodes and weights must be nonempty vectors.")
    if (
        np.any(~np.isfinite(nodes_host))
        or np.any(~np.isfinite(weights_host))
        or np.any(weights_host <= 0.0)
        or np.any(np.diff(nodes_host) <= 0.0)
    ):
        raise ValueError(
            "Orthogonal rule nodes must increase and weights must be finite and positive."
        )
    mass = float(measure_mass)
    tolerance = 64.0 * np.finfo(weights_host.dtype).eps * max(1, weights_host.size)
    if not np.isclose(np.sum(weights_host), mass, rtol=tolerance, atol=tolerance):
        raise ValueError("Orthogonal rule weights do not have their declared mass.")
    return nodes_host, weights_host, mass


class OrthogonalRuleData(StrictModule, NonTrainableState):
    """Prepared one-dimensional rule with explicit family and measure semantics."""

    nodes: Array
    weights: Array
    exact_degree: int = eqx.field(static=True)
    family: str = eqx.field(static=True)
    node_rule: str = eqx.field(static=True)
    reference_domain: str = eqx.field(static=True)
    basis_measure: str = eqx.field(static=True)
    integration_measure: str = eqx.field(static=True)
    measure_mass: float = eqx.field(static=True)
    endpoint_policy: str = eqx.field(static=True)
    backend: str = eqx.field(static=True)
    rule_id: str = eqx.field(static=True)

    def __init__(
        self,
        nodes: ArrayLike,
        weights: ArrayLike,
        /,
        *,
        exact_degree: int,
        family: str,
        node_rule: str,
        reference_domain: str,
        basis_measure: str,
        integration_measure: str,
        measure_mass: float,
        endpoint_policy: str,
        backend: str,
    ) -> None:
        nodes_host, weights_host, mass = _validated_rule_arrays(
            nodes, weights, measure_mass
        )
        self.nodes = jnp.asarray(nodes_host)
        self.weights = jnp.asarray(weights_host)
        self.exact_degree = int(exact_degree)
        self.family = family
        self.node_rule = str(node_rule)
        self.reference_domain = str(reference_domain)
        self.basis_measure = str(basis_measure)
        self.integration_measure = str(integration_measure)
        self.measure_mass = mass
        self.endpoint_policy = str(endpoint_policy)
        self.backend = str(backend)
        self.rule_id = canonical_fingerprint(
            {
                "kind": "orthogonal-rule",
                "family": family,
                "node_rule": self.node_rule,
                "reference_domain": self.reference_domain,
                "basis_measure": self.basis_measure,
                "integration_measure": self.integration_measure,
                "measure_mass": mass,
                "endpoint_policy": self.endpoint_policy,
                "exact_degree": self.exact_degree,
                "backend": self.backend,
                "data": array_tree_fingerprint((nodes_host, weights_host)),
            }
        )


def _vandermonde_recurrence(
    family: OrthogonalFamily,
    nodes: Array,
    degree: int,
    /,
) -> Array:
    values = [jnp.ones_like(nodes)]
    if degree == 0:
        return jnp.stack(values, axis=-1)
    match family:
        case "chebyshev":
            values.append(nodes)
            for index in range(1, degree):
                values.append(2.0 * nodes * values[-1] - values[-2])
        case "legendre":
            values.append(nodes)
            for index in range(1, degree):
                values.append(
                    ((2 * index + 1) * nodes * values[-1] - index * values[-2])
                    / (index + 1)
                )
        case "hermite":
            values.append(2.0 * nodes)
            for index in range(1, degree):
                values.append(2.0 * nodes * values[-1] - 2.0 * index * values[-2])
        case "hermite_e":
            values.append(nodes)
            for index in range(1, degree):
                values.append(nodes * values[-1] - index * values[-2])
        case "laguerre":
            values.append(1.0 - nodes)
            for index in range(1, degree):
                values.append(
                    ((2 * index + 1 - nodes) * values[-1] - index * values[-2])
                    / (index + 1)
                )
        case _:
            raise ValueError(f"Unsupported orthogonal polynomial family: {family!r}.")
    return jnp.stack(values, axis=-1)


def standard_series_value(
    family: OrthogonalFamily,
    coefficients: ArrayLike,
    x: ArrayLike,
    /,
) -> Array:
    """Evaluate one fixed-shape series in a classical standard normalization."""
    coefficients_ = jnp.asarray(coefficients)
    x_ = jnp.asarray(x)
    if coefficients_.ndim != 1:
        raise ValueError("Orthogonal series coefficients must be a rank-one array.")
    if x_.shape != ():
        raise ValueError("Orthogonal series scalar evaluation requires a scalar point.")
    basis = _vandermonde_recurrence(
        family,
        x_.reshape((1,)),
        coefficients_.shape[0] - 1,
    )[0]
    return ein.contract("i,i->", basis, coefficients_)


def standard_vandermonde(
    family: OrthogonalFamily,
    nodes: ArrayLike,
    degree: int,
    /,
) -> Array:
    """Evaluate all standard-family modes through one declared degree."""
    nodes_ = jnp.asarray(nodes)
    degree_ = int(degree)
    if nodes_.ndim != 1 or degree_ < 0:
        raise ValueError(
            "Orthogonal Vandermonde nodes must be rank one and degree non-negative."
        )
    return _vandermonde_recurrence(family, nodes_, degree_)


@host_table_cache(max_entries=256, max_bytes=16777216)
def _derivative_operator(
    family: OrthogonalFamily,
    count: int,
    order: int,
    /,
) -> np.ndarray:
    if order == 0:
        return np.eye(count)
    if order >= count:
        return np.zeros((count, count))
    coefficients = np.eye(count)
    derivative_functions = {
        "chebyshev": np.polynomial.chebyshev.chebder,
        "legendre": np.polynomial.legendre.legder,
        "hermite": np.polynomial.hermite.hermder,
        "hermite_e": np.polynomial.hermite_e.hermeder,
        "laguerre": np.polynomial.laguerre.lagder,
    }
    if family not in derivative_functions:
        raise ValueError(f"Unsupported orthogonal polynomial family: {family!r}.")
    derivative = derivative_functions[family](
        coefficients,
        m=order,
        axis=0,
    )
    return np.pad(derivative, ((0, count - derivative.shape[0]), (0, 0)))


def standard_series_derivative_coefficients(
    family: OrthogonalFamily,
    coefficients: ArrayLike,
    order: int = 1,
    /,
    *,
    scale: ArrayLike = 1.0,
) -> Array:
    """Differentiate a fixed-capacity standard series without changing shape."""
    coefficients_ = jnp.asarray(coefficients)
    order_ = int(order)
    if coefficients_.ndim < 1 or order_ < 0:
        raise ValueError(
            "Orthogonal derivative coefficients need a leading mode axis and non-negative order."
        )
    if order_ == 0:
        return coefficients_
    operator = jnp.asarray(
        _derivative_operator(
            family,
            coefficients_.shape[0],
            order_,
        ),
        dtype=coefficients_.dtype,
    )
    derivative = ein.contract("ij,j...->i...", operator, coefficients_)
    return derivative * jnp.asarray(scale, dtype=coefficients_.dtype) ** order_


def standard_derivative_matrix(
    family: OrthogonalFamily,
    count: int,
    order: int = 1,
    /,
    *,
    scale: ArrayLike = 1.0,
    dtype: Any = jnp.float64,
) -> Array:
    """Return the fixed-capacity coefficient derivative matrix."""
    count_ = _node_count(count)
    return standard_series_derivative_coefficients(
        family,
        jnp.eye(count_, dtype=dtype),
        order,
        scale=scale,
    )


def standard_affine_coefficients(
    family: OrthogonalFamily,
    intercept: ArrayLike,
    slope: ArrayLike,
    /,
) -> Array:
    """Return standard-family coefficients for ``intercept + slope * x``."""
    intercept_, slope_ = jnp.broadcast_arrays(
        jnp.asarray(intercept),
        jnp.asarray(slope),
    )
    if family in ("chebyshev", "legendre", "hermite_e"):
        return jnp.stack((intercept_, slope_), axis=-1)
    if family == "hermite":
        return jnp.stack((intercept_, 0.5 * slope_), axis=-1)
    if family == "laguerre":
        return jnp.stack((intercept_ + slope_, -slope_), axis=-1)
    raise ValueError(f"Unsupported orthogonal polynomial family: {family!r}.")


def _node_count(value: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Orthogonal rule node count must be an integer.")
    count = int(value)
    if count < 1:
        raise ValueError("Orthogonal rule node count must be positive.")
    return count


def _canonical_arrays(
    nodes: ArrayLike, weights: ArrayLike, dtype: DTypeLike, /
) -> tuple[np.ndarray, np.ndarray]:
    nodes_host = np.asarray(nodes, dtype=np.float64).reshape((-1,))
    weights_host = np.asarray(weights, dtype=np.float64).reshape((-1,))
    order = np.argsort(nodes_host)
    dtype_ = np.dtype(dtype)
    return (
        np.asarray(nodes_host[order], dtype=dtype_),
        np.asarray(weights_host[order], dtype=dtype_),
    )


def _legendre_coefficients(order: int, /) -> tuple[Fraction, ...]:
    """Monomial coefficients in ascending order, computed by the exact recurrence."""
    previous, current = (Fraction(1),), (Fraction(0), Fraction(1))
    for degree in range(2, order + 1):
        shifted = (Fraction(0), *(Fraction(2 * degree - 1, degree) * c for c in current))
        padded = previous + (Fraction(0),) * (len(shifted) - len(previous))
        previous, current = (
            current,
            tuple(
                a - Fraction(degree - 1, degree) * b
                for a, b in zip(shifted, padded, strict=True)
            ),
        )
    return current


def _polynomial_interval(
    coefficients: tuple[Fraction, ...], lower: Fraction, upper: Fraction, /
) -> tuple[Fraction, Fraction]:
    """Exact rational interval Horner evaluation, without floating point rounding."""
    lo = hi = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        products = (lo * lower, lo * upper, hi * lower, hi * upper)
        lo, hi = min(products) + coefficient, max(products) + coefficient
    return lo, hi


def _rounding_boundary(lower: Fraction, upper: Fraction, /) -> Fraction | None:
    """Return the unique binary64 midpoint between adjacent rounded endpoints."""
    low, high = float(lower), float(upper)
    if low == high or math.nextafter(low, math.inf) != high:
        return None
    return (Fraction(low) + Fraction(high)) / 2


def _common_root_in_interval(
    first: tuple[Fraction, ...],
    second: tuple[Fraction, ...],
    lower: Fraction,
    upper: Fraction,
    /,
) -> bool:
    """Decide equality at a uniquely isolated root using an exact polynomial GCD."""
    from ..algebraic._exact_univariate import _gcd, RealRootIsolator

    common = _gcd(first, second)
    if len(common) == 1:
        return False
    if lower == upper:
        return _polynomial_interval(common, lower, lower)[0] == 0
    # A derivative isolator's nonsingleton endpoints are not roots. Therefore
    # each common-root interval eventually lies wholly inside or outside them.
    isolator = RealRootIsolator(common)
    tolerance = (upper - lower) / 2
    while True:
        intervals = isolator.isolate(tolerance=tolerance, recognize_rational_roots=False)
        if any(lower < a and b < upper for a, b, _ in intervals):
            return True
        if all(b < lower or upper < a for a, b, _ in intervals):
            return False
        tolerance /= 2


def _round_root(
    derivative: tuple[Fraction, ...], lower: Fraction, upper: Fraction, /
) -> float | None:
    if float(lower) == float(upper):
        return float(lower)
    boundary = _rounding_boundary(lower, upper)
    if (
        boundary is not None
        and _polynomial_interval(derivative, boundary, boundary)[0] == 0
    ):
        return float(boundary)
    return None


def _round_weight(
    coefficients: tuple[Fraction, ...],
    derivative: tuple[Fraction, ...],
    lower: Fraction,
    upper: Fraction,
    numerator: Fraction,
    /,
) -> float | None:
    p_lo, p_hi = _polynomial_interval(coefficients, lower, upper)
    if p_lo <= 0 <= p_hi:
        return None
    minimum, maximum = sorted((p_lo * p_lo, p_hi * p_hi))
    weight_lower, weight_upper = numerator / maximum, numerator / minimum
    if float(weight_lower) == float(weight_upper):
        return float(weight_lower)
    boundary = _rounding_boundary(weight_lower, weight_upper)
    if boundary is None or boundary <= 0:
        return None
    # w = numerator / P(x)^2 equals the midpoint iff the isolated
    # derivative root is also a root of boundary * P(x)^2 - numerator.
    square = [Fraction(0)] * (2 * len(coefficients) - 1)
    for i, left in enumerate(coefficients):
        for j, right in enumerate(coefficients):
            square[i + j] += boundary * left * right
    square[0] -= numerator
    if _common_root_in_interval(derivative, tuple(square), lower, upper):
        return float(boundary)
    return None


@host_table_cache(max_entries=256, max_bytes=16777216)
def _lobatto_host_table(count: int, /) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Round exact Lobatto roots and weights to binary64 with interval certificates."""
    from ..algebraic._exact_univariate import _derivative, RealRootIsolator

    order = count - 1
    coefficients = _legendre_coefficients(order)
    derivative = _derivative(coefficients)
    isolator = RealRootIsolator(derivative)
    endpoint_weight = float(Fraction(2, count * order))
    # Enclosures contract to each simple root and its nonzero Legendre value.
    # Midpoint equalities are decided exactly, so refinement cannot stall there.
    numerator = Fraction(2, count * order)
    bits = 96
    while True:
        roots = isolator.isolate(
            tolerance=Fraction(1, 1 << bits), recognize_rational_roots=False
        )
        if len(roots) != count - 2 or any(
            multiplicity != 1 for _, _, multiplicity in roots
        ):
            raise ArithmeticError(
                "Legendre derivative root isolation lost an interior root."
            )
        nodes: list[float] = [-1.0]
        weights: list[float] = [endpoint_weight]
        for lower, upper, _ in roots:
            node = _round_root(derivative, lower, upper)
            weight = _round_weight(coefficients, derivative, lower, upper, numerator)
            if node is None or weight is None:
                break
            nodes.append(node)
            weights.append(weight)
        else:
            return (*nodes, 1.0), (*weights, endpoint_weight)
        bits *= 2


@host_table_cache(max_entries=32, max_bytes=1 << 20)
def _gauss_legendre_host_table(count: int, /) -> tuple[np.ndarray, np.ndarray]:
    """Keep the raw binary64 Lebesgue rule on the host, never a traced array."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def legendre_rule_data(
    num_nodes: int,
    kind: LegendreRuleKind = "gauss",
    /,
    *,
    dtype: DTypeLike = jnp.float64,
) -> OrthogonalRuleData:
    """Return a canonical raw-Lebesgue Legendre Gauss, Radau, or Lobatto rule."""
    count = _node_count(num_nodes)
    kind = parse(kind, LegendreRuleKind, "kind")
    if kind == "lobatto" and count < 2:
        raise ValueError("Legendre Lobatto rules require at least two nodes.")

    if kind == "gauss":
        nodes, weights = _gauss_legendre_host_table(count)
        backend = "numpy"
        endpoint_policy = "none"
        exact_degree = 2 * count - 1
    elif count == 1:
        nodes, weights = np.asarray([-1.0]), np.asarray([2.0])
        backend = "analytic"
        endpoint_policy = "left"
        exact_degree = 0
    elif kind == "radau":
        interior, _ = roots_jacobi(count - 1, 0.0, 1.0)
        values = eval_legendre(count - 1, interior)
        nodes = np.concatenate((np.asarray([-1.0]), interior))
        weights = np.concatenate(
            (
                np.asarray([2.0 / count**2]),
                (1.0 - interior) / (count**2 * values**2),
            )
        )
        backend = "scipy"
        endpoint_policy = "left"
        exact_degree = 2 * count - 2
    elif count == 2:
        nodes, weights = np.asarray([-1.0, 1.0]), np.asarray([1.0, 1.0])
        backend = "analytic"
        endpoint_policy = "both"
        exact_degree = 1
    else:
        nodes, weights = _lobatto_host_table(count)
        backend = "exact-rational-isolation"
        endpoint_policy = "both"
        exact_degree = 2 * count - 3

    nodes_, weights_ = _canonical_arrays(nodes, weights, dtype)
    if endpoint_policy in ("left", "both"):
        nodes_[0] = -1.0
    if endpoint_policy == "both":
        nodes_[-1] = 1.0
    return OrthogonalRuleData(
        nodes_,
        weights_,
        exact_degree=exact_degree,
        family="legendre",
        node_rule=kind,
        reference_domain="minus-one-one",
        basis_measure="lebesgue",
        integration_measure="lebesgue",
        measure_mass=2.0,
        endpoint_policy=endpoint_policy,
        backend=backend,
    )


def standard_normal_hermite_host_arrays(
    num_nodes: int, /, *, dtype: DTypeLike = np.float64
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare validated standard-normal quadrature without device allocation."""
    count = _node_count(num_nodes)
    nodes, raw_weights = np.polynomial.hermite_e.hermegauss(count)
    nodes_, weights_ = _canonical_arrays(nodes, raw_weights / np.sqrt(2.0 * np.pi), dtype)
    _validated_rule_arrays(nodes_, weights_, 1.0)
    return nodes_, weights_


def standard_normal_hermite_rule_data(
    num_nodes: int,
    /,
    *,
    dtype: DTypeLike = jnp.float64,
) -> OrthogonalRuleData:
    """Return a probabilists' Hermite rule normalized as a standard-normal expectation."""
    count = _node_count(num_nodes)
    nodes_, weights_ = standard_normal_hermite_host_arrays(count, dtype=dtype)
    return OrthogonalRuleData(
        nodes_,
        weights_,
        exact_degree=2 * count - 1,
        family="hermite_e",
        node_rule="gauss",
        reference_domain="real-line",
        basis_measure="exp-minus-x-squared-over-two",
        integration_measure="standard-normal",
        measure_mass=1.0,
        endpoint_policy="none",
        backend="numpy",
    )


__all__ = [
    "LegendreRuleKind",
    "OrthogonalFamily",
    "OrthogonalRuleData",
    "legendre_rule_data",
    "standard_derivative_matrix",
    "standard_affine_coefficients",
    "standard_normal_hermite_host_arrays",
    "standard_normal_hermite_rule_data",
    "standard_series_derivative_coefficients",
    "standard_series_value",
    "standard_vandermonde",
]
