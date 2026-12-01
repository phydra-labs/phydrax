#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact adjoint test families and trace evaluators for global-relation methods."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import final, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._frozendict import frozendict
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
    real_number_array,
)
from ...special import ive, RealCartesianHarmonics
from ...typing import checked, ConvertibleToArray
from .._green_identity import (
    _laplacian_at_point,
    _normalize_shift,
    _parse_derivative_order,
    _shift_fingerprint,
)
from ._core import (
    AbstractTrefftzBasis,
    SimilarityNormalization,
    TrefftzResourceBudget,
    TrefftzResourceEvidence,
    TrialEquationFamily,
    TrialEquationParameterValue,
    TrialSpaceCertificate,
)


@runtime_checkable
class SupportsTraceEvaluation(Protocol):
    """Protocol for Trefftz bases exposing closed-form boundary trace evaluation."""

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]: ...


def _normalize_bounds(bounds: tuple[float, float], name: str, /) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a (lower, upper) pair.")
    lower = finite_real_scalar(bounds[0], f"{name}[0]")
    upper = finite_real_scalar(bounds[1], f"{name}[1]")
    if upper <= lower:
        raise ValueError(f"{name} must satisfy lower < upper; got ({lower}, {upper}).")
    return lower, upper


def _normalize_complex_sequence(
    values: Sequence[float | complex],
    name: str,
    /,
) -> list[complex]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of finite real or complex scalars.")
    result: list[complex] = []
    for item in values:
        if isinstance(item, bool):
            raise TypeError(f"{name} entries must be numeric scalars, not bool.")
        z = complex(item)
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise ValueError(f"All {name} entries must be finite.")
        result.append(z)
    if not result:
        raise ValueError(f"{name} must be non-empty.")
    return result


def _validate_trace_inputs(
    coords: ArrayLike,
    normals: ArrayLike,
    trace_kinds: Sequence[str],
    *,
    coord_dim: int,
    normal_dim: int,
) -> tuple[Array, Array, tuple[str, ...]]:
    coords_arr = jnp.asarray(coords, dtype=jnp.float64)
    normals_arr = jnp.asarray(normals, dtype=jnp.float64)
    if coords_arr.ndim < 1 or coords_arr.shape[-1] != coord_dim:
        raise ValueError(
            f"coords must end in dimension {coord_dim}; got shape {coords_arr.shape}."
        )
    if normals_arr.ndim < 1 or normals_arr.shape[-1] != normal_dim:
        raise ValueError(
            f"normals must end in dimension {normal_dim}; got shape {normals_arr.shape}."
        )
    if coords_arr.shape[:-1] != normals_arr.shape[:-1]:
        raise ValueError(
            f"coords batch shape {coords_arr.shape[:-1]} must match normals batch shape "
            f"{normals_arr.shape[:-1]}."
        )
    if isinstance(trace_kinds, (str, bytes)):
        raise TypeError("trace_kinds must be a sequence of canonical trace identifiers.")
    kinds = tuple(canonical_identifier(kind, "trace_kinds") for kind in trace_kinds)
    if not kinds:
        raise ValueError("trace_kinds must be non-empty.")
    return coords_arr, normals_arr, kinds


def _validate_budget(resources: TrefftzResourceBudget | None, /) -> TrefftzResourceBudget:
    if resources is None:
        return TrefftzResourceBudget()
    if not isinstance(resources, TrefftzResourceBudget):
        raise TypeError("resources must be a TrefftzResourceBudget or None.")
    return resources


def _sinh_ratio_pos(
    coord: Array,
    lower: float,
    upper: float,
    alpha: Array,
) -> tuple[Array, Array]:
    """Stable ``sinh(alpha * (z - a)) / sinh(alpha * L)`` and its ``z``-derivative."""
    length = upper - lower
    denom = -jnp.expm1(-2.0 * alpha * length)
    e1 = jnp.exp(-alpha * (upper - coord))
    e2 = jnp.exp(-alpha * (length + (coord - lower)))
    val = (e1 - e2) / denom
    deriv = alpha * (e1 + e2) / denom
    return val, deriv


def _sinh_ratio_neg(
    coord: Array,
    lower: float,
    upper: float,
    alpha: Array,
) -> tuple[Array, Array]:
    """Stable ``sinh(alpha * (b - z)) / sinh(alpha * L)`` and its ``z``-derivative."""
    length = upper - lower
    denom = -jnp.expm1(-2.0 * alpha * length)
    e1 = jnp.exp(-alpha * (coord - lower))
    e2 = jnp.exp(-alpha * (length + (upper - coord)))
    val = (e1 - e2) / denom
    deriv = -alpha * (e1 + e2) / denom
    return val, deriv


def _make_sin_factor(lower: float, alpha: float) -> Callable[[Array], Array]:
    def _factor(coord: Array) -> Array:
        return jnp.sin(
            jnp.asarray(alpha, dtype=coord.dtype)
            * (coord - jnp.asarray(lower, dtype=coord.dtype))
        )

    return _factor


def _make_sinh_pos_factor(
    lower: float,
    upper: float,
    alpha: float,
) -> Callable[[Array], Array]:
    def _factor(coord: Array) -> Array:
        alpha_arr = jnp.asarray(alpha, dtype=coord.dtype)
        val, _ = _sinh_ratio_pos(coord, lower, upper, alpha_arr)
        return val

    return _factor


def _make_sinh_neg_factor(
    lower: float,
    upper: float,
    alpha: float,
) -> Callable[[Array], Array]:
    def _factor(coord: Array) -> Array:
        alpha_arr = jnp.asarray(alpha, dtype=coord.dtype)
        val, _ = _sinh_ratio_neg(coord, lower, upper, alpha_arr)
        return val

    return _factor


@final
class SeparatedHarmonicTestBasis(AbstractTrefftzBasis):
    """Overflow-safe separable harmonic test family on a 2D box ``[x_0, x_1] x [y_0, y_1]``.

    Evaluates boundary-peaked combinations of ``sin(nu pi (x - x_0) / L_x)``
    with exponentially stabilized ``sinh`` ratios along ``y`` (and ``x <-> y``
    swapped), ensuring ``max |phi| <= 1`` across the box at arbitrary frequencies.
    """

    x_bounds: tuple[float, float] = eqx.field(static=True)
    y_bounds: tuple[float, float] = eqx.field(static=True)
    max_frequency_x: int = eqx.field(static=True)
    max_frequency_y: int = eqx.field(static=True)
    alphas_x: Array
    betas_y: Array
    _basis_id: str = eqx.field(static=True)
    _certificate: TrialSpaceCertificate
    _resource_evidence: TrefftzResourceEvidence

    def __init__(
        self,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        max_frequency: int,
        *,
        max_frequency_y: int | None = None,
        resources: TrefftzResourceBudget | None = None,
    ) -> None:
        xb = _normalize_bounds(x_bounds, "x_bounds")
        yb = _normalize_bounds(y_bounds, "y_bounds")
        nx = positive_integer(max_frequency, "max_frequency")
        ny = (
            nx
            if max_frequency_y is None
            else positive_integer(max_frequency_y, "max_frequency_y")
        )
        budget = _validate_budget(resources)

        rank = 2 * (nx + ny)
        evidence = budget.check(
            rank=rank,
            monomials=nx + ny,
            basis_entries=rank,
            basis_bytes=rank * np.dtype(np.float64).itemsize,
        )

        lx = xb[1] - xb[0]
        ly = yb[1] - yb[0]
        alphas_host = np.arange(1, nx + 1, dtype=np.float64) * (math.pi / lx)
        betas_host = np.arange(1, ny + 1, dtype=np.float64) * (math.pi / ly)
        alphas = jnp.asarray(alphas_host, dtype=jnp.float64)
        betas = jnp.asarray(betas_host, dtype=jnp.float64)

        norm_id = canonical_fingerprint(
            {
                "kind": "box-separable-normalization",
                "x_bounds": list(xb),
                "y_bounds": list(yb),
            }
        )
        basis_id = canonical_fingerprint(
            {
                "kind": "separated-harmonic-test-basis",
                "x_bounds": list(xb),
                "y_bounds": list(yb),
                "max_frequency_x": nx,
                "max_frequency_y": ny,
            }
        )
        certificate = TrialSpaceCertificate(
            equation_family="laplace",
            ambient_dimension=2,
            construction="separated-box-harmonic-test-basis",
            equation_parameters={"max_frequency_x": nx, "max_frequency_y": ny},
            normalization_id=norm_id,
            basis_id=basis_id,
            rank=rank,
            assumptions=(
                "Euclidean 2D Laplacian",
                "rectangular domain [x_0, x_1] x [y_0, y_1]",
                "exponentially stabilized separated harmonic basis",
            ),
            construction_residual=0.0,
            construction_tolerance=float(256.0 * np.finfo(np.float64).eps),
        )
        self.x_bounds = xb
        self.y_bounds = yb
        self.max_frequency_x = nx
        self.max_frequency_y = ny
        self.alphas_x = alphas
        self.betas_y = betas
        self._basis_id = basis_id
        self._certificate = certificate
        self._resource_evidence = evidence

    @property
    def dimension(self) -> int:
        return 2

    @property
    def rank(self) -> int:
        return self._resource_evidence.rank

    @property
    def dtype(self) -> jnp.dtype:
        return self.alphas_x.dtype

    @property
    def basis_id(self) -> str:
        return self._basis_id

    @property
    def certificate(self) -> TrialSpaceCertificate:
        return self._certificate

    @property
    def resource_evidence(self) -> TrefftzResourceEvidence:
        return self._resource_evidence

    def _eval_values_and_grad(self, coords: Array, /) -> tuple[Array, Array, Array]:
        batch_ndim = coords.ndim - 1
        x = coords[..., 0:1]
        y = coords[..., 1:2]
        lead_ones = (1,) * batch_ndim
        alphas = self.alphas_x.astype(coords.dtype).reshape(
            lead_ones + (self.max_frequency_x,)
        )
        betas = self.betas_y.astype(coords.dtype).reshape(
            lead_ones + (self.max_frequency_y,)
        )

        ax = alphas * (x - self.x_bounds[0])
        sin_x = jnp.sin(ax)
        dsin_x = alphas * jnp.cos(ax)
        gy_pos, dgy_pos = _sinh_ratio_pos(y, self.y_bounds[0], self.y_bounds[1], alphas)
        gy_neg, dgy_neg = _sinh_ratio_neg(y, self.y_bounds[0], self.y_bounds[1], alphas)

        by = betas * (y - self.y_bounds[0])
        sin_y = jnp.sin(by)
        dsin_y = betas * jnp.cos(by)
        fx_pos, dfx_pos = _sinh_ratio_pos(x, self.x_bounds[0], self.x_bounds[1], betas)
        fx_neg, dfx_neg = _sinh_ratio_neg(x, self.x_bounds[0], self.x_bounds[1], betas)

        vals = jnp.concatenate(
            (sin_x * gy_pos, sin_x * gy_neg, fx_pos * sin_y, fx_neg * sin_y),
            axis=-1,
        )
        dx = jnp.concatenate(
            (dsin_x * gy_pos, dsin_x * gy_neg, dfx_pos * sin_y, dfx_neg * sin_y),
            axis=-1,
        )
        dy = jnp.concatenate(
            (sin_x * dgy_pos, sin_x * dgy_neg, fx_pos * dsin_y, fx_neg * dsin_y),
            axis=-1,
        )
        return vals, dx, dy

    def evaluate(self, point: ArrayLike, /) -> Array:
        coords = jnp.asarray(point, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != 2:
            raise ValueError(
                f"SeparatedHarmonicTestBasis expected trailing dimension 2; got {coords.shape}."
            )
        vals, _, _ = self._eval_values_and_grad(coords)
        return vals

    def separable_factors(
        self,
    ) -> tuple[tuple[Callable[[Array], Array], Callable[[Array], Array]], ...]:
        """Return 1D factor pairs ``(f_x, f_y)`` matching each basis mode in order."""
        lx = self.x_bounds[1] - self.x_bounds[0]
        ly = self.y_bounds[1] - self.y_bounds[0]
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds

        factors: list[tuple[Callable[[Array], Array], Callable[[Array], Array]]] = []
        for nu in range(1, self.max_frequency_x + 1):
            alpha = nu * math.pi / lx
            factors.append(
                (_make_sin_factor(x0, alpha), _make_sinh_pos_factor(y0, y1, alpha))
            )
        for nu in range(1, self.max_frequency_x + 1):
            alpha = nu * math.pi / lx
            factors.append(
                (_make_sin_factor(x0, alpha), _make_sinh_neg_factor(y0, y1, alpha))
            )
        for mu in range(1, self.max_frequency_y + 1):
            beta = mu * math.pi / ly
            factors.append(
                (_make_sinh_pos_factor(x0, x1, beta), _make_sin_factor(y0, beta))
            )
        for mu in range(1, self.max_frequency_y + 1):
            beta = mu * math.pi / ly
            factors.append(
                (_make_sinh_neg_factor(x0, x1, beta), _make_sin_factor(y0, beta))
            )
        return tuple(factors)

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr, kinds = _validate_trace_inputs(
            coords, normals, trace_kinds, coord_dim=2, normal_dim=2
        )
        vals, dx, dy = self._eval_values_and_grad(coords_arr)
        result: dict[str, Array] = {}
        for kind in kinds:
            if kind in ("u", "d0_u"):
                result[kind] = vals
            elif kind == "grad_u":
                result[kind] = jnp.stack((dx, dy), axis=-2)
            elif kind == "dn_u":
                result[kind] = normals_arr[..., 0:1] * dx + normals_arr[..., 1:2] * dy
            elif kind in ("lap_u", "dn_lap_u"):
                result[kind] = jnp.zeros_like(vals)
            else:
                raise ValueError(
                    f"Unsupported trace kind {kind!r} for SeparatedHarmonicTestBasis."
                )
        return frozendict(result)


_BESSEL_UNDERFLOW_THRESHOLD = 1e-300


def _bessel_series_term_count(max_alpha: float, /) -> int:
    """Return static power-series term count covering ``u <= 4(a+1)`` and ``ive(a, z) <= 1e-300``."""
    alpha = max(float(max_alpha), 0.0)
    u_cap = 4.0 * (alpha + 1.0)
    if alpha > 300.0:
        # Debye exponent g(y) = sqrt(1+y^2) - y + log(y / (1 + sqrt(1+y^2))) < 0 is strictly
        # increasing in y = z / alpha > 0; margin -680 > log(1e-300) guarantees z_upper >= z_crit.
        target = -680.0 / alpha
        lo = 1e-12
        hi = 10.0
        while True:
            hyp = math.hypot(1.0, hi)
            if hyp - hi + math.log(hi / (1.0 + hyp)) >= target:
                break
            hi *= 2.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            hyp = math.hypot(1.0, mid)
            if hyp - mid + math.log(mid / (1.0 + hyp)) < target:
                lo = mid
            else:
                hi = mid
        z_upper = alpha * hi
        u_cap = max(u_cap, 0.25 * z_upper * z_upper)
    log_term = 0.0
    log_max = 0.0
    k = 1
    while True:
        log_term += math.log(u_cap / (k * (alpha + k)))
        if log_term > log_max:
            log_max = log_term
        elif log_term - log_max < -42.0:
            return max(36, k + 4)
        k += 1


def _bessel_power_series_s(
    alpha: Array,
    quarter_z2: Array,
    *,
    n_terms: int = 36,
) -> Array:
    """Evaluate ``S_alpha(u) = sum_{k>=0} u^k / (k! (alpha + 1)_k) >= 1``.

    For ``u <= 4 (alpha + 1)``, 36 terms achieve error ``< 1.3e-20`` uniformly
    for all ``alpha >= 0``; larger ``n_terms`` extends machine-precision coverage
    through the ``ive(alpha, z) <= 1e-300`` underflow region at high order.
    """
    ones = jnp.ones(
        jnp.broadcast_shapes(alpha.shape, quarter_z2.shape), dtype=quarter_z2.dtype
    )
    alpha_b = jnp.broadcast_to(alpha, ones.shape)
    u_b = jnp.broadcast_to(quarter_z2, ones.shape)

    def _body(k: int, state: tuple[Array, Array]) -> tuple[Array, Array]:
        term, total = state
        kf = jnp.asarray(k, dtype=u_b.dtype)
        next_term = term * u_b / (kf * (alpha_b + kf))
        return next_term, total + next_term

    _, total = jax.lax.fori_loop(1, n_terms, _body, (ones, ones))
    return total


def _build_bessel_boundary_scale(
    alphas_host: np.ndarray,
    orders_arr: Array,
    kappa: float,
    radius: float,
    /,
) -> tuple[Array, Array, bool]:
    """Return ``(boundary_scale, boundary_use_series, all_series)`` without underflow."""
    if kappa == 0.0:
        return (
            jnp.ones_like(orders_arr),
            jnp.ones(orders_arr.shape, dtype=jnp.bool_),
            True,
        )
    z_r = kappa * radius
    u_r_val = 0.25 * z_r * z_r
    thresh_host = u_r_val <= 4.0 * (alphas_host + 1.0)
    u_r = jnp.asarray(u_r_val, dtype=jnp.float64)
    n_terms = _bessel_series_term_count(float(np.max(alphas_host)))
    if bool(np.all(thresh_host)):
        s_boundary = _bessel_power_series_s(orders_arr, u_r, n_terms=n_terms)
        return s_boundary, jnp.ones(orders_arr.shape, dtype=jnp.bool_), True
    ive_r = ive(orders_arr, jnp.full_like(orders_arr, z_r))
    ive_host = np.asarray(ive_r, dtype=np.float64)
    use_series_host = thresh_host | (ive_host <= _BESSEL_UNDERFLOW_THRESHOLD)
    use_series = jnp.asarray(use_series_host, dtype=jnp.bool_)
    safe_u_r = jnp.where(use_series, u_r, jnp.zeros_like(orders_arr))
    s_boundary = _bessel_power_series_s(orders_arr, safe_u_r, n_terms=n_terms)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    safe_ive_r = jnp.where(use_series, one, ive_r)
    scale = jnp.where(use_series, s_boundary, jnp.log(safe_ive_r))
    return scale, use_series, bool(np.all(use_series_host))


def _radial_modified_bessel_f(
    alphas: Array,
    boundary_scale: Array,
    boundary_use_series: Array,
    all_series_boundary: bool,
    kappa: float,
    radius: float,
    r2: Array,
    *,
    n_series_terms: int = 36,
) -> Array:
    """Compute value-only singularity-free ``F_alpha(r) = [I_alpha(kr)/(r/R)^alpha]/I_alpha(kR)``."""
    out_shape = jnp.broadcast_shapes(r2.shape, alphas.shape)
    if kappa == 0.0:
        return jnp.ones(out_shape, dtype=r2.dtype)

    dtype = r2.dtype
    z_r = kappa * radius
    z_r_arr = jnp.asarray(z_r, dtype=dtype)
    zr2 = jnp.asarray(kappa * kappa, dtype=dtype) * r2
    u_pt = jnp.asarray(0.25, dtype=dtype) * zr2
    one = jnp.asarray(1.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)

    alphas_b = jnp.broadcast_to(alphas, out_shape)
    b_scale_b = jnp.broadcast_to(boundary_scale, out_shape)
    b_series_b = jnp.broadcast_to(boundary_use_series, out_shape)
    u_b = jnp.broadcast_to(u_pt, out_shape)

    if all_series_boundary:
        s_a = _bessel_power_series_s(alphas_b, u_b, n_terms=n_series_terms)
        return s_a / b_scale_b

    use_pt_series = u_b <= four * (alphas_b + one)
    safe_zr2_bessel = jnp.where(
        b_series_b | use_pt_series,
        jnp.asarray(16.0, dtype=dtype) * (alphas_b + one),
        jnp.broadcast_to(zr2, out_shape),
    )
    safe_zr_b = jnp.sqrt(safe_zr2_bessel)
    ive_a = ive(alphas_b, safe_zr_b)
    underflow_a = ive_a <= jnp.asarray(_BESSEL_UNDERFLOW_THRESHOLD, dtype=dtype)

    need_series = b_series_b | use_pt_series | underflow_a
    safe_u_series = jnp.where(need_series, u_b, jnp.zeros_like(u_b))
    s_a = _bessel_power_series_s(alphas_b, safe_u_series, n_terms=n_series_terms)
    safe_s_r = jnp.where(b_series_b, b_scale_b, one)
    f_pure_series = s_a / safe_s_r

    safe_rho_b = safe_zr_b / z_r_arr
    log_ive_r_b = jnp.where(b_series_b, jnp.zeros_like(b_scale_b), b_scale_b)
    log_ir = z_r_arr + log_ive_r_b
    log_pref = alphas_b * jnp.log(jnp.asarray(0.5, dtype=dtype) * z_r_arr) - jsp.gammaln(
        alphas_b + one
    )
    f_hybrid_series = jnp.exp(log_pref + jnp.log(s_a) - log_ir)

    safe_ive_a = jnp.where(underflow_a, one, ive_a)
    f_bessel = jnp.exp(
        safe_zr_b
        - z_r_arr
        + jnp.log(safe_ive_a)
        - log_ive_r_b
        - alphas_b * jnp.log(safe_rho_b)
    )
    f_non_boundary = jnp.where(use_pt_series | underflow_a, f_hybrid_series, f_bessel)
    return jnp.where(b_series_b, f_pure_series, f_non_boundary)


def _radial_modified_bessel_factors(
    alphas: Array,
    boundary_scale: Array,
    boundary_use_series: Array,
    all_series_boundary: bool,
    kappa: float,
    radius: float,
    r2: Array,
    *,
    n_series_terms: int = 36,
) -> tuple[Array, Array]:
    """Compute singularity-free ``F_alpha(r)`` and ``G_alpha(r)`` for ``(-Delta + kappa^2)``.

    ``F_alpha(r) = [I_alpha(kappa r) / (r/R)^alpha] / I_alpha(kappa R)`` and
    ``G_alpha(r) = [I_{alpha+1}(kappa r) / (r/R)^{alpha+1}] / I_alpha(kappa R)``
    satisfy ``grad_x F_alpha(r) = (kappa / R) G_alpha(r) (x - c)`` everywhere,
    including at ``r = 0``, without overflow or float64 underflow.
    """
    out_shape = jnp.broadcast_shapes(r2.shape, alphas.shape)
    if kappa == 0.0:
        return jnp.ones(out_shape, dtype=r2.dtype), jnp.zeros(out_shape, dtype=r2.dtype)

    dtype = r2.dtype
    z_r = kappa * radius
    z_r_arr = jnp.asarray(z_r, dtype=dtype)
    zr2 = jnp.asarray(kappa * kappa, dtype=dtype) * r2
    u_pt = jnp.asarray(0.25, dtype=dtype) * zr2
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)

    alphas_b = jnp.broadcast_to(alphas, out_shape)
    b_scale_b = jnp.broadcast_to(boundary_scale, out_shape)
    b_series_b = jnp.broadcast_to(boundary_use_series, out_shape)
    u_b = jnp.broadcast_to(u_pt, out_shape)
    g_ratio = half * z_r_arr / (alphas_b + one)

    if all_series_boundary:
        s_a = _bessel_power_series_s(alphas_b, u_b, n_terms=n_series_terms)
        s_ap1 = _bessel_power_series_s(alphas_b + one, u_b, n_terms=n_series_terms)
        return s_a / b_scale_b, g_ratio * s_ap1 / b_scale_b

    use_pt_series = u_b <= four * (alphas_b + one)
    safe_zr2_bessel = jnp.where(
        b_series_b | use_pt_series,
        jnp.asarray(16.0, dtype=dtype) * (alphas_b + one),
        jnp.broadcast_to(zr2, out_shape),
    )
    safe_zr_b = jnp.sqrt(safe_zr2_bessel)
    thresh = jnp.asarray(_BESSEL_UNDERFLOW_THRESHOLD, dtype=dtype)
    ive_a = ive(alphas_b, safe_zr_b)
    ive_ap1 = ive(alphas_b + one, safe_zr_b)
    underflow_a = ive_a <= thresh
    underflow_ap1 = ive_ap1 <= thresh

    need_series_a = b_series_b | use_pt_series | underflow_a
    need_series_ap1 = b_series_b | use_pt_series | underflow_ap1
    safe_u_a = jnp.where(need_series_a, u_b, jnp.zeros_like(u_b))
    safe_u_ap1 = jnp.where(need_series_ap1, u_b, jnp.zeros_like(u_b))
    s_a = _bessel_power_series_s(alphas_b, safe_u_a, n_terms=n_series_terms)
    s_ap1 = _bessel_power_series_s(alphas_b + one, safe_u_ap1, n_terms=n_series_terms)
    safe_s_r = jnp.where(b_series_b, b_scale_b, one)
    f_pure_series = s_a / safe_s_r
    g_pure_series = g_ratio * s_ap1 / safe_s_r

    safe_rho_b = safe_zr_b / z_r_arr
    log_ive_r_b = jnp.where(b_series_b, jnp.zeros_like(b_scale_b), b_scale_b)
    log_ir = z_r_arr + log_ive_r_b
    log_pref = alphas_b * jnp.log(half * z_r_arr) - jsp.gammaln(alphas_b + one)
    f_hybrid_series = jnp.exp(log_pref + jnp.log(s_a) - log_ir)
    g_hybrid_series = jnp.exp(log_pref + jnp.log(g_ratio) + jnp.log(s_ap1) - log_ir)

    safe_ive_a = jnp.where(underflow_a, one, ive_a)
    safe_ive_ap1 = jnp.where(underflow_ap1, one, ive_ap1)

    f_bessel = jnp.exp(
        safe_zr_b
        - z_r_arr
        + jnp.log(safe_ive_a)
        - log_ive_r_b
        - alphas_b * jnp.log(safe_rho_b)
    )
    g_bessel = jnp.exp(
        safe_zr_b
        - z_r_arr
        + jnp.log(safe_ive_ap1)
        - log_ive_r_b
        - (alphas_b + one) * jnp.log(safe_rho_b)
    )
    f_non_boundary = jnp.where(use_pt_series | underflow_a, f_hybrid_series, f_bessel)
    g_non_boundary = jnp.where(use_pt_series | underflow_ap1, g_hybrid_series, g_bessel)
    return (
        jnp.where(b_series_b, f_pure_series, f_non_boundary),
        jnp.where(b_series_b, g_pure_series, g_non_boundary),
    )


def _disk_harmonics_values(scaled_p: Array, max_order: int) -> Array:
    """Evaluate 2D regular solid harmonics ``(r/R)^nu {cos, sin}``."""
    u = scaled_p[..., 0]
    v = scaled_p[..., 1]
    one = jnp.ones_like(u)
    zero = jnp.zeros_like(u)
    vals = [one]
    c_prev = one
    s_prev = zero
    for _ in range(1, max_order + 1):
        c_curr = c_prev * u - s_prev * v
        s_curr = c_prev * v + s_prev * u
        vals.extend((c_curr, s_curr))
        c_prev, s_prev = c_curr, s_curr
    return jnp.stack(vals, axis=-1)


def _disk_harmonics_and_grad(
    scaled_p: Array,
    max_order: int,
    radius: float,
) -> tuple[Array, Array, Array]:
    """Evaluate 2D regular solid harmonics ``(r/R)^nu {cos, sin}`` and exact gradients."""
    u = scaled_p[..., 0]
    v = scaled_p[..., 1]
    inv_r = jnp.asarray(1.0 / radius, dtype=scaled_p.dtype)
    zero = jnp.zeros_like(u)
    one = jnp.ones_like(u)

    vals = [one]
    gx = [zero]
    gy = [zero]
    c_prev = one
    s_prev = zero
    for nu in range(1, max_order + 1):
        c_curr = c_prev * u - s_prev * v
        s_curr = c_prev * v + s_prev * u
        factor = jnp.asarray(nu, dtype=scaled_p.dtype) * inv_r
        vals.extend((c_curr, s_curr))
        gx.extend((factor * c_prev, factor * s_prev))
        gy.extend((-factor * s_prev, factor * c_prev))
        c_prev, s_prev = c_curr, s_curr
    return jnp.stack(vals, axis=-1), jnp.stack(gx, axis=-1), jnp.stack(gy, axis=-1)


@final
class ModifiedHelmholtzRadialBasis(AbstractTrefftzBasis):
    """Exact ``(-Delta + kappa^2) phi = 0`` radial basis on a 2D disk or 3D ball.

    Uses ``(I_nu(kappa r) / I_nu(kappa R)) {cos(nu theta), sin(nu theta)}`` in 2D
    and ``(i_l(kappa r) / i_l(kappa R)) S_{l,m}(theta, phi)`` (Schmidt-normalized
    real spherical harmonics) in 3D, with smooth origin factorization and exact
    harmonic ``r^nu`` limit at ``kappa = 0``.
    """

    normalization: SimilarityNormalization
    spatial_dim: int = eqx.field(static=True)
    radius: float = eqx.field(static=True)
    kappa: float = eqx.field(static=True)
    max_order: int = eqx.field(static=True)
    orders: Array
    boundary_scale: Array
    boundary_use_series: Array
    all_series_boundary: bool = eqx.field(static=True)
    mode_order_index: tuple[int, ...] = eqx.field(static=True)
    _harmonics_3d: RealCartesianHarmonics | None
    _basis_id: str = eqx.field(static=True)
    _certificate: TrialSpaceCertificate
    _resource_evidence: TrefftzResourceEvidence

    def __init__(
        self,
        center: ConvertibleToArray,
        radius: float,
        kappa: float,
        max_order: int,
        *,
        resources: TrefftzResourceBudget | None = None,
    ) -> None:
        center_host = real_number_array(center, "center")
        if center_host.ndim != 1 or center_host.size not in (2, 3):
            raise ValueError(
                "ModifiedHelmholtzRadialBasis requires a 2D or 3D center vector."
            )
        if not np.all(np.isfinite(center_host)):
            raise ValueError("center must be finite.")
        dim = center_host.size
        radius_ = positive_finite_float(radius, "radius")
        kappa_ = finite_real_scalar(kappa, "kappa")
        if kappa_ < 0.0:
            raise ValueError("kappa must be nonnegative.")
        order_ = nonnegative_integer(max_order, "max_order")
        budget = _validate_budget(resources)

        if dim == 2:
            rank = 1 + 2 * order_
            alphas_host = np.arange(0, order_ + 1, dtype=np.float64)
            mode_index = (0,) + tuple(nu for nu in range(1, order_ + 1) for _ in range(2))
            harmonics_3d: RealCartesianHarmonics | None = None
        else:
            rank = (order_ + 1) ** 2
            alphas_host = np.arange(0, order_ + 1, dtype=np.float64) + 0.5
            mode_index = tuple(
                degree for degree in range(order_ + 1) for _ in range(2 * degree + 1)
            )
            harmonics_3d = RealCartesianHarmonics(
                order_, normalization="schmidt", argument="regular_solid"
            )

        evidence = budget.check(
            rank=rank,
            monomials=order_ + 1,
            basis_entries=rank,
            basis_bytes=rank * np.dtype(np.float64).itemsize,
        )
        normalization = SimilarityNormalization(center_host, radius_)
        orders_arr = jnp.asarray(alphas_host, dtype=jnp.float64)
        boundary_scale, boundary_use_series, all_series_boundary = (
            _build_bessel_boundary_scale(alphas_host, orders_arr, kappa_, radius_)
        )

        basis_id = canonical_fingerprint(
            {
                "kind": "modified-helmholtz-radial-basis",
                "spatial_dim": dim,
                "normalization_id": normalization.normalization_id,
                "kappa": kappa_,
                "max_order": order_,
            }
        )
        eq_family: TrialEquationFamily = (
            "laplace" if kappa_ == 0.0 else "modified-helmholtz"
        )
        eq_params: dict[str, TrialEquationParameterValue] = (
            {"max_order": order_}
            if kappa_ == 0.0
            else {"kappa": kappa_, "shift": kappa_ * kappa_, "max_order": order_}
        )
        certificate = TrialSpaceCertificate(
            equation_family=eq_family,
            ambient_dimension=dim,
            construction="modified-helmholtz-radial-basis",
            equation_parameters=eq_params,
            normalization_id=normalization.normalization_id,
            basis_id=basis_id,
            rank=rank,
            assumptions=(
                "Euclidean (-Delta + kappa^2) radial basis on disk/ball",
                "overflow- and underflow-safe modified Bessel factorization",
                "regular Cartesian solid harmonic basis free of polar singularities",
            ),
            construction_residual=0.0,
            construction_tolerance=float(256.0 * np.finfo(np.float64).eps),
        )
        self.normalization = normalization
        self.spatial_dim = dim
        self.radius = radius_
        self.kappa = kappa_
        self.max_order = order_
        self.orders = orders_arr
        self.boundary_scale = boundary_scale
        self.boundary_use_series = boundary_use_series
        self.all_series_boundary = all_series_boundary
        self.mode_order_index = mode_index
        self._harmonics_3d = harmonics_3d
        self._basis_id = basis_id
        self._certificate = certificate
        self._resource_evidence = evidence

    @property
    def dimension(self) -> int:
        return self.spatial_dim

    @property
    def rank(self) -> int:
        return self._resource_evidence.rank

    @property
    def dtype(self) -> jnp.dtype:
        return self.orders.dtype

    @property
    def basis_id(self) -> str:
        return self._basis_id

    @property
    def certificate(self) -> TrialSpaceCertificate:
        return self._certificate

    @property
    def resource_evidence(self) -> TrefftzResourceEvidence:
        return self._resource_evidence

    def _eval_values_only(self, coords: Array, /) -> Array:
        batch_ndim = coords.ndim - 1
        radius = self.radius
        center = self.normalization.center.astype(coords.dtype).reshape(
            (1,) * batch_ndim + (self.spatial_dim,)
        )
        p = coords - center
        scaled_p = p / jnp.asarray(radius, dtype=coords.dtype)
        r2 = jnp.sum(p * p, axis=-1, keepdims=True)
        lead_ones = (1,) * batch_ndim
        alphas = self.orders.astype(coords.dtype).reshape(
            lead_ones + (self.max_order + 1,)
        )
        b_scale = self.boundary_scale.astype(coords.dtype).reshape(
            lead_ones + (self.max_order + 1,)
        )
        b_series = self.boundary_use_series.reshape(lead_ones + (self.max_order + 1,))
        max_alpha = float(self.max_order) + (0.5 if self.spatial_dim == 3 else 0.0)
        f_ord = _radial_modified_bessel_f(
            alphas,
            b_scale,
            b_series,
            self.all_series_boundary,
            self.kappa,
            radius,
            r2,
            n_series_terms=_bessel_series_term_count(max_alpha),
        )
        idx = jnp.asarray(self.mode_order_index, dtype=jnp.int32)
        f_modes = jnp.take(f_ord, idx, axis=-1)
        if self.spatial_dim == 2:
            h_vals = _disk_harmonics_values(scaled_p, self.max_order)
        else:
            harmonics = self._harmonics_3d
            if harmonics is None:
                raise RuntimeError("3D ModifiedHelmholtzRadialBasis missing harmonics.")
            h_vals = harmonics(scaled_p)
        return f_modes * h_vals

    def _eval_values_and_grad(self, coords: Array, /) -> tuple[Array, Array]:
        batch_shape = coords.shape[:-1]
        batch_ndim = len(batch_shape)
        radius = self.radius
        center = self.normalization.center.astype(coords.dtype).reshape(
            (1,) * batch_ndim + (self.spatial_dim,)
        )
        p = coords - center
        scaled_p = p / jnp.asarray(radius, dtype=coords.dtype)
        r2 = jnp.sum(p * p, axis=-1, keepdims=True)
        lead_ones = (1,) * batch_ndim
        alphas = self.orders.astype(coords.dtype).reshape(
            lead_ones + (self.max_order + 1,)
        )
        b_scale = self.boundary_scale.astype(coords.dtype).reshape(
            lead_ones + (self.max_order + 1,)
        )
        b_series = self.boundary_use_series.reshape(lead_ones + (self.max_order + 1,))
        max_alpha = float(self.max_order) + (0.5 if self.spatial_dim == 3 else 0.0)
        f_ord, g_ord = _radial_modified_bessel_factors(
            alphas,
            b_scale,
            b_series,
            self.all_series_boundary,
            self.kappa,
            radius,
            r2,
            n_series_terms=_bessel_series_term_count(max_alpha + 1.0),
        )
        idx = jnp.asarray(self.mode_order_index, dtype=jnp.int32)
        f_modes = jnp.take(f_ord, idx, axis=-1)
        g_modes = jnp.take(g_ord, idx, axis=-1)

        if self.spatial_dim == 2:
            h_vals, h_gx, h_gy = _disk_harmonics_and_grad(
                scaled_p, self.max_order, radius
            )
            grad_h = jnp.stack((h_gx, h_gy), axis=-2)
        else:
            harmonics = self._harmonics_3d
            if harmonics is None:
                raise RuntimeError("3D ModifiedHelmholtzRadialBasis missing harmonics.")
            h_vals = harmonics(scaled_p)
            flat_p = scaled_p.reshape((-1, 3))
            inv_r = jnp.asarray(1.0 / radius, dtype=coords.dtype)

            def _h_jac(pt: Array) -> Array:
                return jnp.moveaxis(jax.jacfwd(harmonics)(pt), -1, 0) * inv_r

            grad_h = jax.vmap(_h_jac)(flat_p).reshape(batch_shape + (3, self.rank))

        vals = f_modes * h_vals
        radial_coeff = jnp.asarray(self.kappa / radius, dtype=coords.dtype)
        grad_f = radial_coeff * p[..., :, None] * g_modes[..., None, :]
        grad_vals = grad_f * h_vals[..., None, :] + f_modes[..., None, :] * grad_h
        return vals, grad_vals

    def evaluate(self, point: ArrayLike, /) -> Array:
        coords = jnp.asarray(point, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"ModifiedHelmholtzRadialBasis expected trailing dimension {self.spatial_dim}; "
                f"got {coords.shape}."
            )
        return self._eval_values_only(coords)

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr, kinds = _validate_trace_inputs(
            coords,
            normals,
            trace_kinds,
            coord_dim=self.spatial_dim,
            normal_dim=self.spatial_dim,
        )
        needs_grad = any(kind in ("grad_u", "dn_u", "dn_lap_u") for kind in kinds)
        if needs_grad:
            vals, grad_vals = self._eval_values_and_grad(coords_arr)
            dn_vals: Array | None = ein.contract(
                "...d,...dm->...m", normals_arr, grad_vals
            )
        else:
            vals = self._eval_values_only(coords_arr)
            grad_vals = None
            dn_vals = None
        kappa2 = jnp.asarray(self.kappa * self.kappa, dtype=vals.dtype)

        result: dict[str, Array] = {}
        for kind in kinds:
            match kind:
                case "u" | "d0_u":
                    result[kind] = vals
                case "lap_u":
                    result[kind] = kappa2 * vals
                case "grad_u":
                    if grad_vals is None:
                        raise RuntimeError("Gradient trace unexpectedly unavailable.")
                    result[kind] = grad_vals
                case "dn_u":
                    if dn_vals is None:
                        raise RuntimeError(
                            "Normal derivative trace unexpectedly unavailable."
                        )
                    result[kind] = dn_vals
                case "dn_lap_u":
                    if dn_vals is None:
                        raise RuntimeError(
                            "Normal derivative trace unexpectedly unavailable."
                        )
                    result[kind] = kappa2 * dn_vals
                case _:
                    raise ValueError(
                        f"Unsupported trace kind {kind!r} for ModifiedHelmholtzRadialBasis."
                    )
        return frozendict(result)


def _split_real_imag_modes(
    complex_values: Array,
    imag_indices: tuple[int, ...],
    *,
    real_output: bool,
) -> Array:
    if not real_output:
        return complex_values
    re_part = jnp.real(complex_values)
    if not imag_indices:
        return re_part
    idx = jnp.asarray(imag_indices, dtype=jnp.int32)
    im_part = jnp.take(jnp.imag(complex_values), idx, axis=-1)
    return jnp.concatenate((re_part, im_part), axis=-1)


def _validate_convex_polygon(verts: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Validate strictly convex CCW 2D polygon and return unit tangents and outward normals."""
    if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
        raise ValueError("vertices must have shape (num_vertices >= 3, 2).")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices must be finite.")
    next_verts = np.roll(verts, -1, axis=0)
    edges = next_verts - verts
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 0.0):
        raise ValueError("Polygon edges must have positive length.")
    signed_area = 0.5 * float(
        np.sum(verts[:, 0] * next_verts[:, 1] - verts[:, 1] * next_verts[:, 0])
    )
    area_scale = float(np.sum(lengths * lengths))
    if signed_area <= 1e-14 * max(1.0, area_scale):
        raise ValueError(
            "Polygon vertices must have strictly positive counter-clockwise signed area."
        )
    next_edges = np.roll(edges, -1, axis=0)
    next_lengths = np.roll(lengths, -1)
    crosses = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if np.any(crosses <= 1e-12 * lengths * next_lengths):
        raise ValueError(
            "Polygon vertices must form a strictly convex counter-clockwise polygon."
        )
    dots = np.sum(edges * next_edges, axis=1)
    total_turn = float(np.sum(np.arctan2(crosses, dots)))
    if abs(total_turn - 2.0 * math.pi) > 1e-6:
        raise ValueError(
            "Polygon vertices must form a simple strictly convex polygon without self-intersection."
        )
    tangents = edges / lengths[:, None]
    normals = np.stack((tangents[:, 1], -tangents[:, 0]), axis=-1)
    return tangents, normals


def _default_polygon_frequencies(
    shift: float | complex,
    frequencies: Sequence[float] | None,
    num_frequencies: int,
    /,
) -> tuple[float, ...]:
    if frequencies is not None:
        freqs = tuple(finite_real_scalar(f, "frequencies") for f in frequencies)
        if not freqs:
            raise ValueError("frequencies must be non-empty.")
        return freqs
    count = positive_integer(num_frequencies, "num_frequencies")
    if not isinstance(shift, complex) and shift == 0.0:
        return tuple(float(i) for i in range(1, count + 1))
    if not isinstance(shift, complex) and shift < 0.0:
        return tuple(0.5 * float(i) for i in range(count))
    return tuple(float(i) for i in range(count))


def _edge_wavevector(
    tangent: np.ndarray,
    normal: np.ndarray,
    freq: float,
    shift: float | complex,
    /,
) -> np.ndarray:
    if not isinstance(shift, complex) and shift < 0.0:
        a_val = complex(abs(freq), 0.0)
        b_val = complex(math.sqrt(freq * freq - shift), 0.0)
    else:
        b_val = complex(freq, 0.0)
        a_val = complex(np.sqrt(b_val * b_val + complex(shift)))
        if a_val.real < 0.0:
            a_val = -a_val
    return a_val * normal + 1j * b_val * tangent


def _polygon_certificate_spec(
    shift: float | complex, /
) -> tuple[TrialEquationFamily, dict[str, TrialEquationParameterValue]]:
    if not isinstance(shift, complex) and shift == 0.0:
        return "laplace", {}
    if not isinstance(shift, complex) and shift < 0.0:
        return "helmholtz", {"wavenumber": math.sqrt(-shift)}
    if not isinstance(shift, complex) and shift > 0.0:
        return "modified-helmholtz", {"kappa": math.sqrt(shift), "shift": shift}
    shift_c = complex(shift)
    return "shifted-laplace", {
        "shift_real": float(shift_c.real),
        "shift_imag": float(shift_c.imag),
    }


def _validate_polygon_wavevectors(
    wavevectors: ConvertibleToArray,
    shift: float | complex,
    /,
) -> tuple[np.ndarray, float, float]:
    k_host = np.asarray(wavevectors, dtype=np.complex128)
    if k_host.ndim != 2 or k_host.shape[1] != 2 or k_host.shape[0] == 0:
        raise ValueError("wavevectors must have shape (num_wavevectors >= 1, 2).")
    if not np.all(np.isfinite(k_host)):
        raise ValueError("wavevectors must be finite.")
    dispersion_res = np.abs(k_host[:, 0] ** 2 + k_host[:, 1] ** 2 - shift)
    max_res = float(np.max(dispersion_res))
    k_scale = max(float(np.max(np.abs(k_host) ** 2)), abs(shift), 1.0)
    tol = float(1024.0 * np.finfo(np.float64).eps * k_scale)
    if max_res > tol:
        raise ValueError(
            f"PolygonExponentialTestBasis wavevectors violate k_1^2 + k_2^2 = shift "
            f"(residual={max_res:.3e} > tolerance={tol:.3e})."
        )
    return k_host, max_res, tol


@final
class PolygonExponentialTestBasis(AbstractTrefftzBasis):
    """Anchored complex-exponential test basis for ``(-Delta + sigma) phi = 0`` on a convex polygon.

    Each wavevector ``k in C^2`` satisfies ``k_1^2 + k_2^2 = sigma`` and is
    anchored at the polygon vertex maximizing ``Re(k . v)``, guaranteeing
    ``Re(k . (x - x_ref)) <= 0`` and ``|exp(k . (x - x_ref))| <= 1`` across the
    convex hull of the vertices.
    """

    vertices: Array
    wavevectors: Array
    anchors: Array
    shift: float | complex = eqx.field(static=True)
    real_output: bool = eqx.field(static=True)
    imag_indices: tuple[int, ...] = eqx.field(static=True)
    _basis_id: str = eqx.field(static=True)
    _certificate: TrialSpaceCertificate
    _resource_evidence: TrefftzResourceEvidence

    def __init__(
        self,
        vertices: ConvertibleToArray,
        wavevectors: ConvertibleToArray,
        *,
        shift: float | complex = 0.0,
        resources: TrefftzResourceBudget | None = None,
    ) -> None:
        verts_host = real_number_array(vertices, "vertices")
        if verts_host.ndim != 2 or verts_host.shape[1] != 2 or verts_host.shape[0] < 3:
            raise ValueError("vertices must have shape (num_vertices >= 3, 2).")
        if not np.all(np.isfinite(verts_host)):
            raise ValueError("vertices must be finite.")

        shift_ = _normalize_shift(shift, "shift")
        budget = _validate_budget(resources)
        k_host, max_res, tol = _validate_polygon_wavevectors(wavevectors, shift_)

        dots = np.real(k_host) @ verts_host.T
        anchors_host = verts_host[np.argmax(dots, axis=1)]

        real_output = not isinstance(shift_, complex)
        im_k = np.imag(k_host)
        imag_indices = (
            tuple(
                idx
                for idx in range(k_host.shape[0])
                if float(np.linalg.norm(im_k[idx])) > 0.0
            )
            if real_output
            else ()
        )
        rank = k_host.shape[0] + len(imag_indices)
        evidence = budget.check(
            rank=rank,
            monomials=k_host.shape[0],
            basis_entries=k_host.size,
            basis_bytes=k_host.nbytes,
        )
        verts_arr = jnp.asarray(verts_host, dtype=jnp.float64)
        k_arr = jnp.asarray(k_host, dtype=jnp.complex128)
        anchors_arr = jnp.asarray(anchors_host, dtype=jnp.float64)

        norm_id = canonical_fingerprint(
            {
                "kind": "polygon-vertex-anchor-normalization",
                "vertices": array_tree_fingerprint(verts_arr),
            }
        )
        basis_id = canonical_fingerprint(
            {
                "kind": "polygon-exponential-test-basis",
                "vertices": array_tree_fingerprint(verts_arr),
                "wavevectors": array_tree_fingerprint(k_arr),
                "shift": _shift_fingerprint(shift_),
            }
        )
        eq_family, eq_params = _polygon_certificate_spec(shift_)
        certificate = TrialSpaceCertificate(
            equation_family=eq_family,
            ambient_dimension=2,
            construction="polygon-anchored-exponential-test-basis",
            equation_parameters=eq_params,
            normalization_id=norm_id,
            basis_id=basis_id,
            rank=rank,
            assumptions=(
                "Euclidean 2D (-Delta + shift) operator",
                "convex polygon vertex anchoring guaranteeing Re(k . (x - x_ref)) <= 0",
            ),
            construction_residual=max_res,
            construction_tolerance=tol,
        )
        self.vertices = verts_arr
        self.wavevectors = k_arr
        self.anchors = anchors_arr
        self.shift = shift_
        self.real_output = real_output
        self.imag_indices = imag_indices
        self._basis_id = basis_id
        self._certificate = certificate
        self._resource_evidence = evidence

    @classmethod
    def from_polygon(
        cls,
        vertices: ConvertibleToArray,
        *,
        shift: float | complex = 0.0,
        frequencies: Sequence[float] | None = None,
        num_frequencies: int = 4,
        resources: TrefftzResourceBudget | None = None,
    ) -> PolygonExponentialTestBasis:
        """Build Fokas edge-normal exponential test modes for a strictly convex 2D polygon."""
        verts = real_number_array(vertices, "vertices")
        tangents, normals = _validate_convex_polygon(verts)
        shift_ = _normalize_shift(shift, "shift")
        freqs = _default_polygon_frequencies(shift_, frequencies, num_frequencies)
        k_rows = [
            _edge_wavevector(tangents[idx], normals[idx], freq, shift_)
            for idx in range(verts.shape[0])
            for freq in freqs
        ]
        return cls(verts, np.stack(k_rows, axis=0), shift=shift_, resources=resources)

    @property
    def dimension(self) -> int:
        return 2

    @property
    def rank(self) -> int:
        return self._resource_evidence.rank

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.dtype(jnp.float64 if self.real_output else jnp.complex128)

    @property
    def basis_id(self) -> str:
        return self._basis_id

    @property
    def certificate(self) -> TrialSpaceCertificate:
        return self._certificate

    @property
    def resource_evidence(self) -> TrefftzResourceEvidence:
        return self._resource_evidence

    def _eval_complex(self, coords: Array, /) -> Array:
        coords_c = coords.astype(jnp.complex128)
        k_dot_x = ein.contract("...d,md->...m", coords_c, self.wavevectors)
        k_dot_anchor = ein.contract(
            "md,md->m", self.wavevectors, self.anchors.astype(jnp.complex128)
        )
        lead_ones = (1,) * (coords.ndim - 1)
        z = k_dot_x - k_dot_anchor.reshape(lead_ones + (self.wavevectors.shape[0],))
        return jnp.exp(z)

    def evaluate(self, point: ArrayLike, /) -> Array:
        coords = jnp.asarray(point, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != 2:
            raise ValueError(
                f"PolygonExponentialTestBasis expected trailing dimension 2; got {coords.shape}."
            )
        return _split_real_imag_modes(
            self._eval_complex(coords),
            self.imag_indices,
            real_output=self.real_output,
        )

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr, kinds = _validate_trace_inputs(
            coords, normals, trace_kinds, coord_dim=2, normal_dim=2
        )
        exp_c = self._eval_complex(coords_arr)
        lead_ones = (1,) * (coords_arr.ndim - 1)
        k_t = jnp.swapaxes(self.wavevectors, 0, 1).reshape(
            lead_ones + (2, self.wavevectors.shape[0])
        )
        grad_c = k_t * exp_c[..., None, :]
        dn_c = ein.contract(
            "...d,...dm->...m", normals_arr.astype(jnp.complex128), grad_c
        )
        shift_c = jnp.asarray(self.shift, dtype=jnp.complex128)

        vals = _split_real_imag_modes(
            exp_c, self.imag_indices, real_output=self.real_output
        )
        grad_vals = _split_real_imag_modes(
            grad_c, self.imag_indices, real_output=self.real_output
        )
        dn_vals = _split_real_imag_modes(
            dn_c, self.imag_indices, real_output=self.real_output
        )
        lap_vals = _split_real_imag_modes(
            shift_c * exp_c, self.imag_indices, real_output=self.real_output
        )
        dn_lap_vals = _split_real_imag_modes(
            shift_c * dn_c, self.imag_indices, real_output=self.real_output
        )

        result: dict[str, Array] = {}
        for kind in kinds:
            match kind:
                case "u" | "d0_u":
                    result[kind] = vals
                case "grad_u":
                    result[kind] = grad_vals
                case "dn_u":
                    result[kind] = dn_vals
                case "lap_u":
                    result[kind] = lap_vals
                case "dn_lap_u":
                    result[kind] = dn_lap_vals
                case _:
                    raise ValueError(
                        f"Unsupported trace kind {kind!r} for PolygonExponentialTestBasis."
                    )
        return frozendict(result)


def _adjoint_poly_desc(
    coefficients: tuple[float, ...],
    shift: float | complex,
    /,
) -> np.ndarray:
    """Descending polynomial coefficients of ``P*(lam) = sum_j c_j (-lam)^j + shift``."""
    order = len(coefficients) - 1
    if not isinstance(shift, complex):
        poly_real = np.zeros((order + 1,), dtype=np.float64)
        for j, coeff in enumerate(coefficients):
            poly_real[order - j] = ((-1.0) ** j) * coeff
        poly_real[order] += shift
        return poly_real
    poly_c = np.zeros((order + 1,), dtype=np.complex128)
    for j, coeff in enumerate(coefficients):
        poly_c[order - j] = ((-1.0) ** j) * coeff
    poly_c[order] += shift
    return poly_c


def _normalize_dispersion_poly_scale(
    coefficients: tuple[float, ...],
    shift: float | complex,
    /,
) -> tuple[tuple[float, ...], float | complex]:
    """Scale ``(coefficients, shift)`` by their max magnitude for scale-invariant root finding."""
    coeff_scale = max(max(abs(c) for c in coefficients), abs(complex(shift)))
    if not math.isfinite(coeff_scale) or coeff_scale <= 0.0:
        raise ValueError(
            "DispersionExponentialTestBasis coefficients and shift must have positive "
            "finite scale."
        )
    scaled_coeffs = tuple(c / coeff_scale for c in coefficients)
    if scaled_coeffs[-1] == 0.0 or not all(math.isfinite(c) for c in scaled_coeffs):
        raise ValueError(
            "DispersionExponentialTestBasis leading coefficient c_r underflowed or "
            "coefficients overflowed during scale normalization."
        )
    if isinstance(shift, complex):
        scaled_shift: float | complex = complex(
            shift.real / coeff_scale, shift.imag / coeff_scale
        )
        if not (math.isfinite(scaled_shift.real) and math.isfinite(scaled_shift.imag)):
            raise ValueError(
                "DispersionExponentialTestBasis shift overflowed during scale normalization."
            )
    else:
        scaled_shift = shift / coeff_scale
        if not math.isfinite(scaled_shift):
            raise ValueError(
                "DispersionExponentialTestBasis shift overflowed during scale normalization."
            )
    return scaled_coeffs, scaled_shift


def _eval_adjoint_poly_deriv(
    coefficients: tuple[float, ...],
    shift: float | complex,
    lam: complex,
    deriv_order: int,
    /,
) -> tuple[complex, float]:
    """Return ``(P*^(deriv_order)(lam), scale)`` for ``P*(lam) = sum_j c_j (-lam)^j + shift``."""
    val = 0j
    scale = 0.0
    abs_lam = abs(lam)
    for j, coeff in enumerate(coefficients):
        if j < deriv_order:
            continue
        term_coeff: complex = ((-1.0) ** j) * coeff
        if j == 0:
            term_coeff = term_coeff + complex(shift)
            term_mag = abs(coeff) + abs(complex(shift))
        else:
            term_mag = abs(coeff)
        perm_factor = float(math.perm(j, deriv_order))
        weight = perm_factor * term_coeff
        power = j - deriv_order
        val += weight * (lam**power)
        scale += perm_factor * term_mag * (abs_lam**power)
    return val, max(scale, float(np.finfo(np.float64).tiny))


def _newton_polish_root(
    coefficients: tuple[float, ...],
    shift: float | complex,
    start: complex,
    multiplicity: int,
    /,
) -> complex:
    """Polish a multiplicity-``m`` root via quadratic Newton steps on ``P*^(m-1)(z) = 0``."""
    eps = float(np.finfo(np.float64).eps)
    z = complex(start)
    for _ in range(12):
        val, val_scale = _eval_adjoint_poly_deriv(
            coefficients, shift, z, multiplicity - 1
        )
        if abs(val) <= 16.0 * eps * val_scale:
            break
        deriv, deriv_scale = _eval_adjoint_poly_deriv(
            coefficients, shift, z, multiplicity
        )
        if abs(deriv) <= 1e-300 * deriv_scale:
            break
        nxt = z - val / deriv
        if not (math.isfinite(nxt.real) and math.isfinite(nxt.imag)):
            break
        z = nxt
    return z


def _is_certified_multiplicity(
    coefficients: tuple[float, ...],
    shift: float | complex,
    root: complex,
    multiplicity: int,
    /,
    *,
    tol_factor: float = 4096.0,
) -> bool:
    eps = float(np.finfo(np.float64).eps)
    for deriv_order in range(multiplicity):
        val, scale = _eval_adjoint_poly_deriv(coefficients, shift, root, deriv_order)
        if abs(val) > tol_factor * eps * scale:
            return False
    return True


def _snap_certified_real(
    coefficients: tuple[float, ...],
    shift: float | complex,
    root: complex,
    multiplicity: int,
    /,
    *,
    real_operator: bool,
    imag_tol: float,
) -> complex:
    if not real_operator or abs(root.imag) > imag_tol * max(1.0, abs(root.real)):
        return root
    snapped = _newton_polish_root(
        coefficients, shift, complex(root.real, 0.0), multiplicity
    )
    snapped_real = complex(snapped.real, 0.0)
    if _is_certified_multiplicity(coefficients, shift, snapped_real, multiplicity):
        return snapped_real
    return root


def _solve_adjoint_roots(
    coefficients: tuple[float, ...],
    shift: float | complex,
) -> list[complex]:
    poly_desc = _adjoint_poly_desc(coefficients, shift)
    return [complex(root) for root in np.roots(poly_desc)]


def _find_certified_cluster(
    raw_roots: Sequence[complex],
    remaining: list[int],
    coefficients: tuple[float, ...],
    shift: float | complex,
    /,
    *,
    real_operator: bool,
) -> tuple[list[int], complex]:
    eps = float(np.finfo(np.float64).eps)
    seed_idx = remaining[0]
    seed = raw_roots[seed_idx]
    ordered = sorted(remaining, key=lambda idx: abs(raw_roots[idx] - seed))
    for mult in range(len(ordered), 1, -1):
        cand = ordered[:mult]
        pts = [raw_roots[i] for i in cand]
        max_spread = max(abs(z - seed) for z in pts)
        radius_limit = min(0.5, 500.0 * (eps ** (1.0 / mult))) * max(1.0, abs(seed))
        if max_spread > radius_limit:
            continue
        centroid = sum(pts) / mult
        polished = _newton_polish_root(coefficients, shift, centroid, mult)
        jump_limit = max(1e-3, 10.0 * max_spread) * max(1.0, abs(polished))
        if abs(polished - centroid) > jump_limit:
            continue
        polished = _snap_certified_real(
            coefficients,
            shift,
            polished,
            mult,
            real_operator=real_operator,
            imag_tol=1e-10,
        )
        if _is_certified_multiplicity(coefficients, shift, polished, mult):
            return cand, polished
    polished_simple = _newton_polish_root(coefficients, shift, seed, 1)
    polished_simple = _snap_certified_real(
        coefficients,
        shift,
        polished_simple,
        1,
        real_operator=real_operator,
        imag_tol=1e-12,
    )
    return [seed_idx], polished_simple


def _group_user_roots(
    roots: Sequence[complex],
    /,
    *,
    cluster_tol: float = 1e-6,
) -> list[tuple[complex, int]]:
    sorted_roots = sorted(roots, key=lambda z: (round(z.real, 9), round(z.imag, 9)))
    clusters: list[list[complex]] = []
    for z in sorted_roots:
        placed = False
        for cluster in clusters:
            if abs(z - cluster[0]) <= cluster_tol * max(1.0, abs(cluster[0])):
                cluster.append(z)
                placed = True
                break
        if not placed:
            clusters.append([z])
    return [(sum(cluster) / len(cluster), len(cluster)) for cluster in clusters]


def _pair_real_operator_clusters(
    clusters: Sequence[tuple[complex, int]],
    /,
    *,
    real_operator: bool,
    pair_tol: float = 1e-6,
) -> tuple[list[complex], list[int]]:
    ordered = sorted(
        clusters,
        key=lambda item: (
            round(item[0].real, 9),
            round(abs(item[0].imag), 9),
            round(item[0].imag, 9),
        ),
    )
    out_roots: list[complex] = []
    out_powers: list[int] = []
    used = [False] * len(ordered)
    for i, (center, mult) in enumerate(ordered):
        if used[i]:
            continue
        used[i] = True
        if not real_operator:
            emitted_root, emitted_mult = center, mult
        elif abs(center.imag) <= 1e-12 * max(1.0, abs(center.real)):
            emitted_root, emitted_mult = complex(center.real, 0.0), mult
        else:
            emitted_root = complex(center.real, abs(center.imag))
            emitted_mult = mult
            partner_tol = pair_tol * max(1.0, abs(center))
            for j in range(i + 1, len(ordered)):
                if not used[j] and abs(ordered[j][0] - center.conjugate()) <= partner_tol:
                    used[j] = True
                    emitted_mult = max(emitted_mult, ordered[j][1])
                    break
        for power in range(emitted_mult):
            out_roots.append(emitted_root)
            out_powers.append(power)
    return out_roots, out_powers


def _cluster_roots_with_multiplicities(
    roots: Sequence[complex],
    *,
    real_operator: bool,
    coefficients: tuple[float, ...] | None = None,
    shift: float | complex = 0.0,
    cluster_tol: float = 1e-6,
) -> tuple[list[complex], list[int]]:
    if coefficients is None:
        raw_clusters = _group_user_roots(roots, cluster_tol=cluster_tol)
    else:
        remaining = list(range(len(roots)))
        raw_clusters = []
        while remaining:
            indices, center = _find_certified_cluster(
                roots, remaining, coefficients, shift, real_operator=real_operator
            )
            picked = set(indices)
            remaining = [idx for idx in remaining if idx not in picked]
            raw_clusters.append((center, len(indices)))
    return _pair_real_operator_clusters(
        raw_clusters, real_operator=real_operator, pair_tol=cluster_tol
    )


def _validate_dispersion_mode_roots(
    coefficients: tuple[float, ...],
    shift: float | complex,
    mode_roots: Sequence[complex],
    powers: Sequence[int],
    /,
) -> tuple[float, float]:
    max_res = 0.0
    max_tol = 0.0
    for z, power in zip(mode_roots, powers, strict=True):
        for deriv_order in range(power + 1):
            val, scale = _eval_adjoint_poly_deriv(coefficients, shift, z, deriv_order)
            res = abs(val)
            tol = float(1e-6 * scale)
            if res > tol:
                raise ValueError(
                    f"Adjoint root {z!r} (power {power}) violates "
                    f"P*^({deriv_order})(lambda)=0 "
                    f"(residual={res:.3e} > tolerance={tol:.3e})."
                )
            max_res = max(max_res, res)
            max_tol = max(max_tol, tol)
    return max_res, max(max_tol, float(1e-6))


def _resolve_dispersion_roots(
    coefficients: tuple[float, ...],
    shift: float | complex,
    roots: Sequence[complex] | None,
    *,
    real_output: bool,
) -> tuple[list[complex], list[int], float, float]:
    order = len(coefficients) - 1
    scaled_coeffs, scaled_shift = _normalize_dispersion_poly_scale(coefficients, shift)
    if roots is None:
        raw_roots = _solve_adjoint_roots(scaled_coeffs, scaled_shift)
        mode_roots, powers = _cluster_roots_with_multiplicities(
            raw_roots,
            real_operator=real_output,
            coefficients=scaled_coeffs,
            shift=scaled_shift,
        )
    else:
        user_roots = _normalize_complex_sequence(roots, "roots")
        mode_roots, powers = _cluster_roots_with_multiplicities(
            user_roots, real_operator=real_output
        )
    max_res, tol = _validate_dispersion_mode_roots(
        scaled_coeffs, scaled_shift, mode_roots, powers
    )
    if roots is None:
        real_rank = (
            len(mode_roots) + sum(1 for z in mode_roots if z.imag != 0.0)
            if real_output
            else len(mode_roots)
        )
        if real_rank != order:
            raise RuntimeError(
                f"Auto-solved DispersionExponentialTestBasis rank {real_rank} "
                f"does not match differential order {order}."
            )
    return mode_roots, powers, max_res, tol


@final
class DispersionExponentialTestBasis(AbstractTrefftzBasis):
    """Exact 1D adjoint exponential basis solving ``sum_j c_j (-lambda)^j + sigma = 0``.

    Every exponential factor ``exp(lambda (x - x_ref))`` is anchored at the
    endpoint of ``[a, b]`` keeping ``Re(lambda (x - x_ref)) <= 0``, ensuring
    ``|phi(x)| <= 1`` across ``[a, b]``.
    """

    bounds: tuple[float, float] = eqx.field(static=True)
    coefficients: tuple[float, ...] = eqx.field(static=True)
    shift: float | complex = eqx.field(static=True)
    roots: Array
    anchors: Array
    poly_powers: tuple[int, ...] = eqx.field(static=True)
    real_output: bool = eqx.field(static=True)
    imag_indices: tuple[int, ...] = eqx.field(static=True)
    _basis_id: str = eqx.field(static=True)
    _certificate: TrialSpaceCertificate
    _resource_evidence: TrefftzResourceEvidence

    def __init__(
        self,
        bounds: tuple[float, float],
        coefficients: Sequence[float],
        *,
        shift: float | complex = 0.0,
        roots: Sequence[complex] | None = None,
        resources: TrefftzResourceBudget | None = None,
    ) -> None:
        a, b = _normalize_bounds(bounds, "bounds")
        if isinstance(coefficients, (str, bytes)):
            raise TypeError("coefficients must be a sequence of finite real scalars.")
        coeffs = tuple(finite_real_scalar(v, "coefficients") for v in coefficients)
        if len(coeffs) < 2 or coeffs[-1] == 0.0:
            raise ValueError(
                "DispersionExponentialTestBasis requires order r >= 1 with c_r != 0."
            )
        shift_ = _normalize_shift(shift, "shift")
        budget = _validate_budget(resources)
        real_output = not isinstance(shift_, complex)
        mode_roots, powers, max_res, tol = _resolve_dispersion_roots(
            coeffs, shift_, roots, real_output=real_output
        )

        roots_host = np.asarray(mode_roots, dtype=np.complex128)
        anchors_host = np.where(np.real(roots_host) >= 0.0, b, a).astype(np.float64)
        imag_indices = (
            tuple(
                idx
                for idx in range(roots_host.shape[0])
                if float(np.imag(roots_host[idx])) != 0.0
            )
            if real_output
            else ()
        )
        rank = roots_host.shape[0] + len(imag_indices)
        evidence = budget.check(
            rank=rank,
            monomials=roots_host.shape[0],
            basis_entries=rank,
            basis_bytes=rank * np.dtype(np.complex128).itemsize,
        )
        roots_arr = jnp.asarray(roots_host, dtype=jnp.complex128)
        anchors_arr = jnp.asarray(anchors_host, dtype=jnp.float64)
        norm_id = canonical_fingerprint(
            {"kind": "interval-endpoint-anchoring", "bounds": [a, b]}
        )
        basis_id = canonical_fingerprint(
            {
                "kind": "dispersion-exponential-test-basis",
                "bounds": [a, b],
                "coefficients": list(coeffs),
                "shift": _shift_fingerprint(shift_),
                "roots": array_tree_fingerprint(roots_arr),
                "poly_powers": list(powers),
            }
        )
        adjoint_coeffs = tuple(((-1.0) ** j) * c for j, c in enumerate(coeffs))
        certificate = TrialSpaceCertificate(
            equation_family="constant-coefficient-ode-1d",
            ambient_dimension=1,
            construction="1d-dispersion-exponential-adjoint-basis",
            equation_parameters={
                "coefficients": adjoint_coeffs,
                "order": len(coeffs) - 1,
                "shift_real": float(np.real(shift_)),
                "shift_imag": float(np.imag(shift_)),
            },
            normalization_id=norm_id,
            basis_id=basis_id,
            rank=rank,
            assumptions=(
                "1D constant-coefficient adjoint ODE sum_j (-1)^j c_j d_x^j phi + shift phi = 0",
                "endpoint-anchored exponential modes bounded by 1 on [a, b]",
            ),
            construction_residual=max_res,
            construction_tolerance=tol,
        )
        self.bounds = (a, b)
        self.coefficients = coeffs
        self.shift = shift_
        self.roots = roots_arr
        self.anchors = anchors_arr
        self.poly_powers = tuple(powers)
        self.real_output = real_output
        self.imag_indices = imag_indices
        self._basis_id = basis_id
        self._certificate = certificate
        self._resource_evidence = evidence

    @property
    def dimension(self) -> int:
        return 1

    @property
    def rank(self) -> int:
        return self._resource_evidence.rank

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.dtype(jnp.float64 if self.real_output else jnp.complex128)

    @property
    def basis_id(self) -> str:
        return self._basis_id

    @property
    def certificate(self) -> TrialSpaceCertificate:
        return self._certificate

    @property
    def resource_evidence(self) -> TrefftzResourceEvidence:
        return self._resource_evidence

    def _eval_complex_derivative(self, coords: Array, deriv_order: int, /) -> Array:
        batch_ndim = coords.ndim - 1
        x = coords[..., 0:1].astype(jnp.complex128)
        lead_ones = (1,) * batch_ndim
        n_modes = self.roots.shape[0]
        lam = self.roots.reshape(lead_ones + (n_modes,))
        anchors = self.anchors.astype(jnp.complex128).reshape(lead_ones + (n_modes,))
        exp_val = jnp.exp(lam * (x - anchors))

        if all(p == 0 for p in self.poly_powers):
            return (lam**deriv_order) * exp_val

        a, b = self.bounds
        mid = 0.5 * (a + b)
        inv_h = 2.0 / (b - a)
        q = (x - mid) * inv_h
        cols: list[Array] = []
        for idx, power in enumerate(self.poly_powers):
            lam_i = self.roots[idx]
            exp_i = exp_val[..., idx : idx + 1]
            accum = jnp.zeros_like(exp_i)
            for j in range(min(deriv_order, power) + 1):
                comb = math.comb(deriv_order, j)
                falling = math.perm(power, j)
                scale = comb * falling * (inv_h**j)
                accum = accum + (
                    jnp.asarray(scale, dtype=jnp.complex128)
                    * (q ** (power - j))
                    * (lam_i ** (deriv_order - j))
                    * exp_i
                )
            cols.append(accum)
        return jnp.concatenate(tuple(cols), axis=-1)

    def evaluate(self, point: ArrayLike, /) -> Array:
        coords = jnp.asarray(point, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != 1:
            raise ValueError(
                f"DispersionExponentialTestBasis expected trailing dimension 1; got {coords.shape}."
            )
        return _split_real_imag_modes(
            self._eval_complex_derivative(coords, 0),
            self.imag_indices,
            real_output=self.real_output,
        )

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr, kinds = _validate_trace_inputs(
            coords, normals, trace_kinds, coord_dim=1, normal_dim=1
        )
        cache: dict[int, Array] = {}

        def _get_deriv(order: int) -> Array:
            if order not in cache:
                raw = self._eval_complex_derivative(coords_arr, order)
                cache[order] = _split_real_imag_modes(
                    raw, self.imag_indices, real_output=self.real_output
                )
            return cache[order]

        result: dict[str, Array] = {}
        for kind in kinds:
            match kind:
                case "u":
                    result[kind] = _get_deriv(0)
                case "dn_u":
                    d1 = _get_deriv(1)
                    result[kind] = normals_arr[..., 0:1].astype(d1.dtype) * d1
                case "grad_u":
                    result[kind] = _get_deriv(1)[..., None, :]
                case "lap_u":
                    result[kind] = _get_deriv(2)
                case "dn_lap_u":
                    d3 = _get_deriv(3)
                    result[kind] = normals_arr[..., 0:1].astype(d3.dtype) * d3
                case _:
                    deriv_order = _parse_derivative_order(kind)
                    if deriv_order is None:
                        raise ValueError(
                            f"Unsupported trace kind {kind!r} for DispersionExponentialTestBasis."
                        )
                    result[kind] = _get_deriv(deriv_order)
        return frozendict(result)


@final
class SpaceTimeHeatRadialBasis(AbstractTrefftzBasis):
    """Exact space-time adjoint heat tests ``(-d_t - alpha Delta) phi = 0`` on disk/ball.

    Evaluates ``exp(-alpha kappa_i^2 (t - t_0)) * radial_i(x)`` where each
    ``radial_i`` is a `ModifiedHelmholtzRadialBasis` solving
    ``(-Delta + kappa_i^2) radial_i = 0``, guaranteeing ``|phi(x, t)| <= 1`` on
    ``B(c, R) x [t_0, tau]``.
    """

    spatial_dim: int = eqx.field(static=True)
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    diffusivity: float = eqx.field(static=True)
    kappas: tuple[float, ...] = eqx.field(static=True)
    radial_bases: tuple[ModifiedHelmholtzRadialBasis, ...]
    _basis_id: str = eqx.field(static=True)
    _certificate: TrialSpaceCertificate
    _resource_evidence: TrefftzResourceEvidence

    def __init__(
        self,
        center: ConvertibleToArray,
        radius: float,
        kappas: Sequence[float],
        max_order: int,
        *,
        t_start: float = 0.0,
        t_end: float = 1.0,
        diffusivity: float = 1.0,
        resources: TrefftzResourceBudget | None = None,
    ) -> None:
        if isinstance(kappas, (str, bytes)):
            raise TypeError("kappas must be a sequence of finite nonnegative floats.")
        kappa_vals = tuple(finite_real_scalar(k, "kappas") for k in kappas)
        if not kappa_vals:
            raise ValueError("SpaceTimeHeatRadialBasis requires at least one kappa.")
        if any(k < 0.0 for k in kappa_vals):
            raise ValueError("All kappas must be nonnegative.")
        t0, t1 = _normalize_bounds((t_start, t_end), "(t_start, t_end)")
        diff = positive_finite_float(diffusivity, "diffusivity")
        budget = _validate_budget(resources)

        radial_bases = tuple(
            ModifiedHelmholtzRadialBasis(center, radius, k, max_order, resources=budget)
            for k in kappa_vals
        )
        spatial_dim = radial_bases[0].spatial_dim
        per_kappa_rank = radial_bases[0].rank
        rank = len(radial_bases) * per_kappa_rank
        evidence = budget.check(
            rank=rank,
            monomials=len(radial_bases) * (max_order + 1),
            basis_entries=rank,
            basis_bytes=rank * np.dtype(np.float64).itemsize,
        )
        norm_id = canonical_fingerprint(
            {
                "kind": "spacetime-disk-ball-normalization",
                "spatial_normalization_id": radial_bases[
                    0
                ].normalization.normalization_id,
                "t_start": t0,
                "t_end": t1,
            }
        )
        basis_id = canonical_fingerprint(
            {
                "kind": "spacetime-heat-radial-basis",
                "radial_basis_ids": [basis.basis_id for basis in radial_bases],
                "t_start": t0,
                "t_end": t1,
                "diffusivity": diff,
            }
        )
        certificate = TrialSpaceCertificate(
            equation_family="adjoint-heat",
            ambient_dimension=spatial_dim + 1,
            construction="spacetime-adjoint-heat-radial-basis",
            equation_parameters={
                "spatial_dimension": spatial_dim,
                "diffusivity": diff,
                "num_kappas": len(kappa_vals),
                "max_order": max_order,
            },
            normalization_id=norm_id,
            basis_id=basis_id,
            rank=rank,
            assumptions=(
                "Euclidean space-time adjoint heat operator (-d_t - diffusivity * Delta)",
                "bounded modified Bessel modes on B(c, R) x [t_start, t_end]",
            ),
            construction_residual=0.0,
            construction_tolerance=float(256.0 * np.finfo(np.float64).eps),
        )
        self.spatial_dim = spatial_dim
        self.t_start = t0
        self.t_end = t1
        self.diffusivity = diff
        self.kappas = kappa_vals
        self.radial_bases = radial_bases
        self._basis_id = basis_id
        self._certificate = certificate
        self._resource_evidence = evidence

    @property
    def dimension(self) -> int:
        return self.spatial_dim + 1

    @property
    def rank(self) -> int:
        return self._resource_evidence.rank

    @property
    def dtype(self) -> jnp.dtype:
        return self.radial_bases[0].dtype

    @property
    def basis_id(self) -> str:
        return self._basis_id

    @property
    def certificate(self) -> TrialSpaceCertificate:
        return self._certificate

    @property
    def resource_evidence(self) -> TrefftzResourceEvidence:
        return self._resource_evidence

    def evaluate(self, point: ArrayLike, /) -> Array:
        coords = jnp.asarray(point, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != self.spatial_dim + 1:
            raise ValueError(
                f"SpaceTimeHeatRadialBasis expected trailing dimension {self.spatial_dim + 1}; "
                f"got {coords.shape}."
            )
        x = coords[..., : self.spatial_dim]
        t = coords[..., self.spatial_dim : self.spatial_dim + 1]
        dt = t - jnp.asarray(self.t_start, dtype=coords.dtype)
        blocks = tuple(
            jnp.exp(jnp.asarray(-self.diffusivity * k * k, dtype=coords.dtype) * dt)
            * basis.evaluate(x)
            for k, basis in zip(self.kappas, self.radial_bases, strict=True)
        )
        return jnp.concatenate(blocks, axis=-1)

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr, kinds = _validate_trace_inputs(
            coords,
            normals,
            trace_kinds,
            coord_dim=self.spatial_dim + 1,
            normal_dim=self.spatial_dim,
        )
        x = coords_arr[..., : self.spatial_dim]
        t = coords_arr[..., self.spatial_dim : self.spatial_dim + 1]
        dt = t - jnp.asarray(self.t_start, dtype=coords_arr.dtype)

        spatial_kinds = tuple(
            dict.fromkeys("u" if kind == "dt_u" else kind for kind in kinds)
        )
        per_basis_traces = tuple(
            basis.evaluate_traces(x, normals_arr, spatial_kinds)
            for basis in self.radial_bases
        )
        time_factors = tuple(
            jnp.exp(jnp.asarray(-self.diffusivity * k * k, dtype=coords_arr.dtype) * dt)
            for k in self.kappas
        )

        result: dict[str, Array] = {}
        for kind in kinds:
            if kind == "dt_u":
                blocks = tuple(
                    jnp.asarray(-self.diffusivity * k * k, dtype=coords_arr.dtype)
                    * tf
                    * traces["u"]
                    for k, tf, traces in zip(
                        self.kappas, time_factors, per_basis_traces, strict=True
                    )
                )
            elif kind == "grad_u":
                blocks = tuple(
                    tf[..., None, :] * traces["grad_u"]
                    for tf, traces in zip(time_factors, per_basis_traces, strict=True)
                )
            else:
                blocks = tuple(
                    tf * traces[kind]
                    for tf, traces in zip(time_factors, per_basis_traces, strict=True)
                )
            result[kind] = jnp.concatenate(blocks, axis=-1)
        return frozendict(result)


def _dispersion_omega(
    coefficients: tuple[float, ...],
    shift: float | complex,
    k: complex,
) -> complex:
    """Exact ``omega(k) = -(sum_j c_j (i k)^j + shift)`` solving ``(-d_t + L_x*) phi = 0``."""
    ik = 1j * k
    total = complex(shift)
    for j, coeff in enumerate(coefficients):
        total += coeff * (ik**j)
    return -total


@final
class SpaceTimeDispersionBasis(AbstractTrefftzBasis):
    """Exact 1D space-time adjoint tests solving ``(-d_t + L_x*) phi = 0``.

    Evaluates anchored real/imaginary parts of
    ``exp(-i k (x - x_ref) + omega(k) (t_ref - t))`` where
    ``omega(k) = -(sum_j c_j (i k)^j + shift)``. For KdV ``L_x = d_x^3``,
    ``L_x* = -d_x^3`` and ``omega(k) = +i k^3``.
    """

    bounds: tuple[float, float] = eqx.field(static=True)
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    coefficients: tuple[float, ...] = eqx.field(static=True)
    shift: float | complex = eqx.field(static=True)
    wavenumbers: Array
    omegas: Array
    x_anchors: Array
    t_anchors: Array
    real_output: bool = eqx.field(static=True)
    imag_indices: tuple[int, ...] = eqx.field(static=True)
    _basis_id: str = eqx.field(static=True)
    _certificate: TrialSpaceCertificate
    _resource_evidence: TrefftzResourceEvidence

    def __init__(
        self,
        bounds: tuple[float, float],
        coefficients: Sequence[float],
        wavenumbers: Sequence[float | complex],
        *,
        t_start: float = 0.0,
        t_end: float = 1.0,
        shift: float | complex = 0.0,
        resources: TrefftzResourceBudget | None = None,
    ) -> None:
        a, b = _normalize_bounds(bounds, "bounds")
        t0, t1 = _normalize_bounds((t_start, t_end), "(t_start, t_end)")
        if isinstance(coefficients, (str, bytes)):
            raise TypeError("coefficients must be a sequence of finite real scalars.")
        coeffs = tuple(finite_real_scalar(v, "coefficients") for v in coefficients)
        if len(coeffs) < 2 or coeffs[-1] == 0.0:
            raise ValueError(
                "SpaceTimeDispersionBasis requires order r >= 1 with c_r != 0."
            )
        k_list = _normalize_complex_sequence(wavenumbers, "wavenumbers")
        shift_ = _normalize_shift(shift, "shift")
        budget = _validate_budget(resources)
        real_output = not isinstance(shift_, complex)

        k_host = np.asarray(k_list, dtype=np.complex128)
        omega_host = np.asarray(
            [_dispersion_omega(coeffs, shift_, k) for k in k_list],
            dtype=np.complex128,
        )
        # Re(-i k (x - x_ref)) = Im(k) (x - x_ref) <= 0 on [a, b]
        x_anchors_host = np.where(np.imag(k_host) >= 0.0, b, a).astype(np.float64)
        # Re(omega (t_ref - t)) <= 0 on [t0, t1]
        t_anchors_host = np.where(np.real(omega_host) <= 0.0, t1, t0).astype(np.float64)

        imag_indices = (
            tuple(
                idx
                for idx in range(k_host.shape[0])
                if float(np.real(k_host[idx])) != 0.0
                or float(np.imag(omega_host[idx])) != 0.0
            )
            if real_output
            else ()
        )
        rank = k_host.shape[0] + len(imag_indices)
        evidence = budget.check(
            rank=rank,
            monomials=k_host.shape[0],
            basis_entries=rank,
            basis_bytes=rank * np.dtype(np.complex128).itemsize,
        )
        k_arr = jnp.asarray(k_host, dtype=jnp.complex128)
        omega_arr = jnp.asarray(omega_host, dtype=jnp.complex128)
        x_anc_arr = jnp.asarray(x_anchors_host, dtype=jnp.float64)
        t_anc_arr = jnp.asarray(t_anchors_host, dtype=jnp.float64)

        norm_id = canonical_fingerprint(
            {
                "kind": "spacetime-1d-interval-anchoring",
                "bounds": [a, b],
                "t_start": t0,
                "t_end": t1,
            }
        )
        basis_id = canonical_fingerprint(
            {
                "kind": "spacetime-dispersion-basis",
                "bounds": [a, b],
                "t_start": t0,
                "t_end": t1,
                "coefficients": list(coeffs),
                "shift": _shift_fingerprint(shift_),
                "wavenumbers": array_tree_fingerprint(k_arr),
            }
        )
        certificate = TrialSpaceCertificate(
            equation_family="adjoint-dispersion-1d",
            ambient_dimension=2,
            construction="spacetime-1d-dispersion-adjoint-basis",
            equation_parameters={
                "coefficients": coeffs,
                "spatial_dimension": 1,
                "order": len(coeffs) - 1,
                "num_wavenumbers": len(k_list),
                "shift_real": float(np.real(shift_)),
                "shift_imag": float(np.imag(shift_)),
            },
            normalization_id=norm_id,
            basis_id=basis_id,
            rank=rank,
            assumptions=(
                "1D space-time adjoint dispersion operator (-d_t + L_x*)",
                "anchored exponential plane-wave modes bounded by 1 on [a, b] x [t_start, t_end]",
            ),
            construction_residual=0.0,
            construction_tolerance=float(256.0 * np.finfo(np.float64).eps),
        )
        self.bounds = (a, b)
        self.t_start = t0
        self.t_end = t1
        self.coefficients = coeffs
        self.shift = shift_
        self.wavenumbers = k_arr
        self.omegas = omega_arr
        self.x_anchors = x_anc_arr
        self.t_anchors = t_anc_arr
        self.real_output = real_output
        self.imag_indices = imag_indices
        self._basis_id = basis_id
        self._certificate = certificate
        self._resource_evidence = evidence

    @property
    def dimension(self) -> int:
        return 2

    @property
    def rank(self) -> int:
        return self._resource_evidence.rank

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.dtype(jnp.float64 if self.real_output else jnp.complex128)

    @property
    def basis_id(self) -> str:
        return self._basis_id

    @property
    def certificate(self) -> TrialSpaceCertificate:
        return self._certificate

    @property
    def resource_evidence(self) -> TrefftzResourceEvidence:
        return self._resource_evidence

    def _eval_complex(self, coords: Array, /) -> Array:
        batch_ndim = coords.ndim - 1
        lead_ones = (1,) * batch_ndim
        n_modes = self.wavenumbers.shape[0]
        x = coords[..., 0:1].astype(jnp.complex128)
        t = coords[..., 1:2].astype(jnp.complex128)
        k = self.wavenumbers.reshape(lead_ones + (n_modes,))
        omega = self.omegas.reshape(lead_ones + (n_modes,))
        x_ref = self.x_anchors.astype(jnp.complex128).reshape(lead_ones + (n_modes,))
        t_ref = self.t_anchors.astype(jnp.complex128).reshape(lead_ones + (n_modes,))
        phase = -1j * k * (x - x_ref) + omega * (t_ref - t)
        return jnp.exp(phase)

    def evaluate(self, point: ArrayLike, /) -> Array:
        coords = jnp.asarray(point, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != 2:
            raise ValueError(
                f"SpaceTimeDispersionBasis expected trailing dimension 2; got {coords.shape}."
            )
        return _split_real_imag_modes(
            self._eval_complex(coords),
            self.imag_indices,
            real_output=self.real_output,
        )

    def evaluate_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr, kinds = _validate_trace_inputs(
            coords, normals, trace_kinds, coord_dim=2, normal_dim=1
        )
        exp_c = self._eval_complex(coords_arr)
        lead_ones = (1,) * (coords_arr.ndim - 1)
        n_modes = self.wavenumbers.shape[0]
        neg_ik = (-1j * self.wavenumbers).reshape(lead_ones + (n_modes,))
        omega = self.omegas.reshape(lead_ones + (n_modes,))

        def _spatial_deriv(order: int) -> Array:
            raw = (neg_ik**order) * exp_c
            return _split_real_imag_modes(
                raw, self.imag_indices, real_output=self.real_output
            )

        result: dict[str, Array] = {}
        for kind in kinds:
            match kind:
                case "u":
                    result[kind] = _spatial_deriv(0)
                case "dn_u":
                    d1 = _spatial_deriv(1)
                    result[kind] = normals_arr[..., 0:1].astype(d1.dtype) * d1
                case "grad_u":
                    result[kind] = _spatial_deriv(1)[..., None, :]
                case "lap_u":
                    result[kind] = _spatial_deriv(2)
                case "dn_lap_u":
                    d3 = _spatial_deriv(3)
                    result[kind] = normals_arr[..., 0:1].astype(d3.dtype) * d3
                case "dt_u":
                    result[kind] = _split_real_imag_modes(
                        -omega * exp_c, self.imag_indices, real_output=self.real_output
                    )
                case _:
                    deriv_order = _parse_derivative_order(kind)
                    if deriv_order is None:
                        raise ValueError(
                            f"Unsupported trace kind {kind!r} for SpaceTimeDispersionBasis."
                        )
                    result[kind] = _spatial_deriv(deriv_order)
        return frozendict(result)


def _ad_nth_1d_basis_deriv(
    basis: AbstractTrefftzBasis,
    order: int,
    /,
) -> Callable[[Array], Array]:
    current: Callable[[Array], Array] = basis.evaluate
    for _ in range(order):
        prev = current

        def _next(x: Array, _prev: Callable[[Array], Array] = prev) -> Array:
            return jax.jvp(_prev, (x,), (jnp.ones((1,), dtype=x.dtype),))[1]

        current = _next
    return current


def _ad_evaluate_trefftz_traces(
    basis: AbstractTrefftzBasis,
    coords: Array,
    normals: Array,
    kinds: tuple[str, ...],
) -> frozendict[str, Array]:
    dim = basis.dimension
    coords_arr, normals_arr, kinds_ = _validate_trace_inputs(
        coords, normals, kinds, coord_dim=dim, normal_dim=dim
    )
    batch_shape = coords_arr.shape[:-1]
    flat_coords = coords_arr.reshape((-1, dim))
    flat_normals = normals_arr.reshape((-1, dim))
    rank = basis.rank
    needs_full_grad = "grad_u" in kinds_

    def _lap_point(x: Array) -> Array:
        return _laplacian_at_point(basis.evaluate, x)

    def _grad_point(x: Array) -> Array:
        return jnp.moveaxis(jax.jacfwd(basis.evaluate)(x), -1, 0)

    def _dn_point(x: Array, n: Array) -> Array:
        return jax.jvp(basis.evaluate, (x,), (n.astype(x.dtype),))[1]

    def _dn_lap_point(x: Array, n: Array) -> Array:
        return jax.jvp(_lap_point, (x,), (n.astype(x.dtype),))[1]

    grad_cache: Array | None = None
    result: dict[str, Array] = {}
    for kind in kinds_:
        match kind:
            case "u" | "d0_u":
                result[kind] = jax.vmap(basis.evaluate)(flat_coords).reshape(
                    batch_shape + (rank,)
                )
            case "grad_u":
                if grad_cache is None:
                    grad_cache = jax.vmap(_grad_point)(flat_coords).reshape(
                        batch_shape + (dim, rank)
                    )
                result[kind] = grad_cache
            case "dn_u":
                if needs_full_grad:
                    if grad_cache is None:
                        grad_cache = jax.vmap(_grad_point)(flat_coords).reshape(
                            batch_shape + (dim, rank)
                        )
                    result[kind] = ein.contract(
                        "...d,...dm->...m",
                        normals_arr.astype(grad_cache.dtype),
                        grad_cache,
                    )
                else:
                    result[kind] = jax.vmap(_dn_point)(flat_coords, flat_normals).reshape(
                        batch_shape + (rank,)
                    )
            case "lap_u":
                result[kind] = jax.vmap(_lap_point)(flat_coords).reshape(
                    batch_shape + (rank,)
                )
            case "dn_lap_u":
                result[kind] = jax.vmap(_dn_lap_point)(flat_coords, flat_normals).reshape(
                    batch_shape + (rank,)
                )
            case _:
                deriv_order = _parse_derivative_order(kind)
                if deriv_order is None or dim != 1:
                    raise ValueError(
                        f"Unsupported trace kind {kind!r} for {type(basis).__name__}."
                    )
                deriv_fn = _ad_nth_1d_basis_deriv(basis, deriv_order)
                result[kind] = jax.vmap(deriv_fn)(flat_coords).reshape(
                    batch_shape + (rank,)
                )
    return frozendict(result)


@checked
def evaluate_trefftz_traces(
    basis: AbstractTrefftzBasis,
    coords: ArrayLike,
    normals: ArrayLike,
    trace_kinds: Sequence[str],
    /,
) -> frozendict[str, Array]:
    """Evaluate boundary traces of any `AbstractTrefftzBasis` via closed form or JAX AD."""
    coords_arr = jnp.asarray(coords, dtype=jnp.float64)
    normals_arr = jnp.asarray(normals, dtype=jnp.float64)
    if isinstance(trace_kinds, (str, bytes)):
        raise TypeError("trace_kinds must be a sequence of canonical trace identifiers.")
    kinds = tuple(canonical_identifier(kind, "trace_kinds") for kind in trace_kinds)
    if not kinds:
        raise ValueError("trace_kinds must be non-empty.")
    if isinstance(basis, SupportsTraceEvaluation):
        return basis.evaluate_traces(coords_arr, normals_arr, kinds)
    return _ad_evaluate_trefftz_traces(basis, coords_arr, normals_arr, kinds)


__all__ = [
    "DispersionExponentialTestBasis",
    "ModifiedHelmholtzRadialBasis",
    "PolygonExponentialTestBasis",
    "SeparatedHarmonicTestBasis",
    "SpaceTimeDispersionBasis",
    "SpaceTimeHeatRadialBasis",
    "SupportsTraceEvaluation",
    "evaluate_trefftz_traces",
]
