#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Parameterized affine trace lifts for global-relation completion."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType, MethodType
from typing import (
    Any,
    assert_never,
    final,
    get_args,
    Literal,
    NamedTuple,
    Protocol,
    runtime_checkable,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ..ein import contract
from ..linalg import (
    DenseLinearOperator,
    DenseLU,
    LinearSolvePolicy,
    LinearSolveStatus,
    LinearSystem,
    RHSLayout,
    solve as linalg_solve,
)
from ..typing import (
    Bool,
    checked,
    Dim,
    Float64,
    Identifier,
    parse,
    Scalar,
    Size,
)


class SpatialDim(Dim, minimum=1):
    """Ambient coordinate dimension of an affine trace lift."""


class UnknownDim(Dim, minimum=0):
    """Number of unknown boundary trace degrees of freedom."""


class PointDim(Dim, minimum=0):
    """Number of boundary or evaluation points."""


class _HermitePolyDim(Dim, minimum=1):
    """Polynomial degree-plus-one dimension for endpoint Hermite interpolation."""


type _FieldSpec = Callable[[Array], Array] | ArrayLike | None
type _Jet4 = tuple[Array, Array, Array, Array]


class _AffineTraceMetrics(NamedTuple):
    alpha: Array
    gamma: Array
    gu_gu: Array
    gu_gv: Array
    gv_gv: Array


type TraceKind = Literal[
    "dirichlet",
    "neumann",
    "laplacian",
    "normal_laplacian",
    "derivative_1",
    "derivative_2",
    "derivative_3",
]
type GateOrder = Literal[1, 2]
type CoonsEdge = Literal["west", "east", "south", "north"]
type CoonsEdgeBasisKind = Literal["legendre", "chebyshev"]
type HermiteOrder = Literal[2, 3, 4]
type EndpointSide = Literal["left", "right"]


_COONS_EDGES: tuple[CoonsEdge, ...] = get_args(CoonsEdge.__value__)
_COONS_CORNER_EDGES: tuple[tuple[str, CoonsEdge, CoonsEdge], ...] = (
    ("sw", "west", "south"),
    ("se", "east", "south"),
    ("nw", "west", "north"),
    ("ne", "east", "north"),
)


def _validate_coords(coords: ArrayLike, spatial_dim: int, /) -> Array:
    array = jnp.asarray(coords)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError(f"coords must have a floating dtype; got {array.dtype}.")
    if array.ndim < 1 or array.shape[-1] != spatial_dim:
        raise ValueError(
            f"coords must have shape (..., {spatial_dim}); got {array.shape}."
        )
    return array


def _validate_coords_and_normals(
    coords: ArrayLike,
    normals: ArrayLike,
    spatial_dim: int,
    /,
) -> tuple[Array, Array]:
    coords_arr = _validate_coords(coords, spatial_dim)
    normals_arr = jnp.asarray(normals)
    if not jnp.issubdtype(normals_arr.dtype, jnp.floating):
        raise TypeError(f"normals must have a floating dtype; got {normals_arr.dtype}.")
    if normals_arr.shape != coords_arr.shape:
        raise ValueError(
            f"normals shape {normals_arr.shape} must match coords shape {coords_arr.shape}."
        )
    if normals_arr.dtype != coords_arr.dtype:
        raise TypeError(
            f"normals dtype {normals_arr.dtype} must match coords dtype {coords_arr.dtype}."
        )
    return coords_arr, normals_arr


def _parse_trace_kinds(trace_kinds: Sequence[str], /) -> tuple[TraceKind, ...]:
    if isinstance(trace_kinds, (str, bytes)):
        raise TypeError("trace_kinds must be a sequence of trace-kind names.")
    parsed: list[TraceKind] = []
    seen: set[TraceKind] = set()
    for kind in trace_kinds:
        item = parse(kind, TraceKind, "trace_kinds")
        if item not in seen:
            seen.add(item)
            parsed.append(item)
    return tuple(parsed)


def _align_leading_batch(
    lhs: Array,
    rhs: Array,
    point_shape: tuple[int, ...],
    /,
) -> tuple[Array, Array]:
    p_ndim = len(point_shape)
    if p_ndim > 0:
        if lhs.ndim < p_ndim or lhs.shape[-p_ndim:] != point_shape:
            raise ValueError(
                f"Expected trailing point shape {point_shape}, got {lhs.shape}."
            )
        if rhs.ndim < p_ndim or rhs.shape[-p_ndim:] != point_shape:
            raise ValueError(
                f"Expected trailing point shape {point_shape}, got {rhs.shape}."
            )
        lhs_batch = lhs.shape[:-p_ndim]
        rhs_batch = rhs.shape[:-p_ndim]
    else:
        lhs_batch = lhs.shape
        rhs_batch = rhs.shape
    out_batch = jnp.broadcast_shapes(lhs_batch, rhs_batch)
    lhs_aligned = lhs.reshape((1,) * (len(out_batch) - len(lhs_batch)) + lhs.shape)
    rhs_aligned = rhs.reshape((1,) * (len(out_batch) - len(rhs_batch)) + rhs.shape)
    return lhs_aligned, rhs_aligned


def _single_point_trace_values(
    fn: Callable[[Array], Array],
    point: Array,
    normal: Array,
    kinds: tuple[TraceKind, ...],
    spatial_dim: int,
    /,
) -> tuple[Array, ...]:
    dtype = point.dtype
    unit_basis = tuple(
        jnp.zeros((spatial_dim,), dtype=dtype).at[axis].set(jnp.asarray(1.0, dtype=dtype))
        for axis in range(spatial_dim)
    )
    deriv_dir = unit_basis[0] if spatial_dim == 1 else normal

    def _laplacian(y: Array, /) -> Array:
        total: Array | None = None
        for axis_vec in unit_basis:

            def _d1_axis(z: Array, /, *, _v: Array = axis_vec) -> Array:
                return jax.jvp(fn, (z,), (_v,))[1]

            d2_axis = jax.jvp(_d1_axis, (y,), (axis_vec,))[1]
            total = d2_axis if total is None else total + d2_axis
        if total is None:
            raise RuntimeError("Spatial dimension must be at least 1.")
        return total

    def _d1_dir(y: Array, /) -> Array:
        return jax.jvp(fn, (y,), (deriv_dir,))[1]

    def _d2_dir(y: Array, /) -> Array:
        return jax.jvp(_d1_dir, (y,), (deriv_dir,))[1]

    outputs: list[Array] = []
    for kind in kinds:
        match kind:
            case "dirichlet":
                outputs.append(fn(point))
            case "neumann":
                outputs.append(jax.jvp(fn, (point,), (normal,))[1])
            case "laplacian":
                outputs.append(_laplacian(point))
            case "normal_laplacian":
                outputs.append(jax.jvp(_laplacian, (point,), (normal,))[1])
            case "derivative_1":
                outputs.append(_d1_dir(point))
            case "derivative_2":
                outputs.append(_d2_dir(point))
            case "derivative_3":
                outputs.append(jax.jvp(_d2_dir, (point,), (deriv_dir,))[1])
            case _:
                assert_never(kind)
    return tuple(outputs)


def _ad_traces_for_fn(
    fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    kinds: tuple[TraceKind, ...],
    spatial_dim: int,
    /,
    *,
    has_trailing_mode_axis: bool,
) -> frozendict[str, Array]:
    point_shape = coords.shape[:-1]
    flat_coords = coords.reshape((-1, spatial_dim))
    flat_normals = normals.reshape((-1, spatial_dim))

    def _eval_one(point: Array, normal: Array, /) -> tuple[Array, ...]:
        return _single_point_trace_values(fn, point, normal, kinds, spatial_dim)

    raw = jax.vmap(_eval_one)(flat_coords, flat_normals)
    result: dict[str, Array] = {}
    for kind, values in zip(kinds, raw, strict=True):
        if has_trailing_mode_axis:
            result[kind] = values.reshape((*point_shape, values.shape[-1]))
        elif values.ndim == 1:
            result[kind] = values.reshape(point_shape)
        else:
            batch_shape = values.shape[1:]
            moved = jnp.moveaxis(values, 0, -1)
            result[kind] = moved.reshape((*batch_shape, *point_shape))
    return frozendict(result)


def _solve_dense_identity_float64(matrix: np.ndarray, context: str, /) -> Array:
    """Solve ``matrix @ X = I`` via ``phydrax.linalg.solve`` in float64."""
    n = matrix.shape[0]
    mat_jnp = jnp.asarray(matrix, dtype=jnp.float64)
    rhs = jnp.eye(n, dtype=jnp.float64)
    result = linalg_solve(
        LinearSystem(DenseLinearOperator(mat_jnp)),
        rhs,
        policy=LinearSolvePolicy(DenseLU()),
        rhs_layout=RHSLayout((n,)),
    )
    success = jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=result.status.dtype)
    if not bool(jnp.all(result.status == success)):
        raise ValueError(f"{context}: linear solve did not converge ({result.status}).")
    return jnp.asarray(result.value, dtype=jnp.float64)


def _mode_selector_index(
    selected_modes: tuple[int, ...],
    total_modes: int,
    /,
) -> Array | None:
    if len(selected_modes) == total_modes and selected_modes == tuple(range(total_modes)):
        return None
    return jnp.asarray(selected_modes, dtype=jnp.int32)


def _select_trailing_modes(full_arr: Array, sel_idx: Array | None, /) -> Array:
    return full_arr if sel_idx is None else jnp.take(full_arr, sel_idx, axis=-1)


def _validate_selected_modes(
    selected_modes: Sequence[int] | None,
    total_modes: int,
    /,
) -> tuple[int, ...]:
    if selected_modes is None:
        return tuple(range(total_modes))
    indices: list[int] = []
    seen: set[int] = set()
    for raw in selected_modes:
        idx = nonnegative_integer(raw, "selected_modes entry")
        if idx >= total_modes:
            raise ValueError(
                f"Mode index {idx} is out of range for {total_modes} total modes."
            )
        if idx in seen:
            raise ValueError(f"Duplicate mode index {idx} in selected_modes.")
        seen.add(idx)
        indices.append(idx)
    return tuple(indices)


class AbstractAffineTraceLift(StrictModule, NonTrainableState):
    """Abstract parameterized affine trace lift ``L(z; d)(x) = L_0(d)(x) + ℓ(x) @ z``.

    A concrete lift pairs:
    - a particular lift ``L_0(d)(x)`` encoding prescribed boundary/initial data ``d``,
    - a finite trace-lift basis ``ℓ(x)`` of ``m >= 0`` modes for unknown trace DOFs ``z``,
    - a boundary-vanishing gate ``β(x)`` so the completed field
      ``u(x) = L_0(d)(x) + ℓ(x) @ z + β(x) v(x)`` preserves all encoded traces.
    """

    __strict_abstract__ = True

    lift_id: eqx.AbstractVar[str]
    spatial_dim: eqx.AbstractVar[int]
    num_unknowns: eqx.AbstractVar[int]
    gate_vanishing_order: eqx.AbstractVar[int]

    @abstractmethod
    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        """Evaluate the particular lift ``L_0(d)(x)`` at ``coords``."""

    @abstractmethod
    def basis(self, coords: Array, /) -> Array:
        """Evaluate the ``m`` unknown-trace lift basis functions ``ℓ(x)``."""

    @abstractmethod
    def gate(self, coords: Array, /) -> Array:
        """Evaluate the boundary-vanishing gate ``β(x)``."""

    def evaluate(
        self,
        coords: Array,
        z: Array,
        boundary_data: Mapping[str, Any],
        /,
    ) -> Array:
        """Evaluate ``L_0(d)(x) + ℓ(x) @ z`` with clean ``m == 0`` and batch support."""
        coords_arr = _validate_coords(coords, self.spatial_dim)
        z_arr = jnp.asarray(z)
        if not jnp.issubdtype(z_arr.dtype, jnp.floating):
            raise TypeError(f"z must have a floating dtype; got {z_arr.dtype}.")
        if z_arr.ndim < 1 or z_arr.shape[-1] != self.num_unknowns:
            raise ValueError(
                f"z must have shape (..., {self.num_unknowns}); got {z_arr.shape}."
            )
        point_shape = coords_arr.shape[:-1]
        z_batch = z_arr.shape[:-1]
        part = self.particular(coords_arr, boundary_data)
        if self.num_unknowns == 0:
            linear = jnp.zeros((*z_batch, *point_shape), dtype=coords_arr.dtype)
        else:
            basis_vals = self.basis(coords_arr)
            basis_flat = basis_vals.reshape((-1, self.num_unknowns))
            if not z_batch:
                linear = contract("pm,m->p", basis_flat, z_arr).reshape(point_shape)
            else:
                z_flat = z_arr.reshape((-1, self.num_unknowns))
                linear = contract("bm,pm->bp", z_flat, basis_flat).reshape(
                    (*z_batch, *point_shape)
                )
        part_aligned, linear_aligned = _align_leading_batch(part, linear, point_shape)
        return part_aligned + linear_aligned

    def completed_value(
        self,
        coords: Array,
        z: Array,
        v_values: Array,
        boundary_data: Mapping[str, Any],
        /,
    ) -> Array:
        """Evaluate the completed trial field ``L(z; d)(x) + β(x) v(x)``."""
        coords_arr = _validate_coords(coords, self.spatial_dim)
        point_shape = coords_arr.shape[:-1]
        lift_val = self.evaluate(coords_arr, z, boundary_data)
        beta = self.gate(coords_arr)
        v_arr = jnp.asarray(v_values)
        if not jnp.issubdtype(v_arr.dtype, jnp.floating):
            raise TypeError(f"v_values must have a floating dtype; got {v_arr.dtype}.")
        beta_aligned, v_aligned = _align_leading_batch(beta, v_arr, point_shape)
        gated_v = beta_aligned * v_aligned
        lift_aligned, gated_aligned = _align_leading_batch(lift_val, gated_v, point_shape)
        return lift_aligned + gated_aligned

    def basis_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        """Evaluate boundary traces of ``self.basis`` via exact JAX AD.

        Trace semantics:
        - ``"dirichlet"``: ``ℓ(x)``.
        - ``"neumann"``: ``n · ∇ℓ(x)``.
        - ``"laplacian"``: ``Δℓ(x) = ∑_i ∂²ℓ/∂x_i²``.
        - ``"normal_laplacian"``: ``n · ∇(Δℓ)(x)``.
        - ``"derivative_k"`` (``k = 1, 2, 3``): ``∂_x^k ℓ`` in 1D and directional
          normal derivative ``(d^k/ds^k) ℓ(x + s n)|_{s=0}`` for ``spatial_dim > 1``.
        """
        coords_arr, normals_arr = _validate_coords_and_normals(
            coords, normals, self.spatial_dim
        )
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()
        if self.num_unknowns == 0:
            point_shape = coords_arr.shape[:-1]
            return frozendict(
                {
                    kind: jnp.zeros((*point_shape, 0), dtype=coords_arr.dtype)
                    for kind in kinds
                }
            )
        return _ad_traces_for_fn(
            self.basis,
            coords_arr,
            normals_arr,
            kinds,
            self.spatial_dim,
            has_trailing_mode_axis=True,
        )

    def particular_traces(
        self,
        coords: Array,
        normals: Array,
        boundary_data: Mapping[str, Any],
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        """Evaluate boundary traces of ``self.particular`` at ``coords``."""
        coords_arr, normals_arr = _validate_coords_and_normals(
            coords, normals, self.spatial_dim
        )
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()

        def _particular_fn(point: Array, /) -> Array:
            return self.particular(point, boundary_data)

        return _ad_traces_for_fn(
            _particular_fn,
            coords_arr,
            normals_arr,
            kinds,
            self.spatial_dim,
            has_trailing_mode_axis=False,
        )


# ---------------------------------------------------------------------------
# 1. HarmonicDiskLift
# ---------------------------------------------------------------------------


def _disk_harmonic_powers(
    xi: Array,
    eta: Array,
    max_mode: int,
    /,
) -> tuple[list[Array], list[Array]]:
    """Return polynomial ``C_k = Re((ξ + iη)^k)`` and ``S_k = Im((ξ + iη)^k)``."""
    cos_terms = [jnp.ones_like(xi)]
    sin_terms = [jnp.zeros_like(xi)]
    for _ in range(max_mode):
        c_prev = cos_terms[-1]
        s_prev = sin_terms[-1]
        cos_terms.append(xi * c_prev - eta * s_prev)
        sin_terms.append(eta * c_prev + xi * s_prev)
    return cos_terms, sin_terms


def _disk_pack_modes(
    cos_terms: Sequence[Array],
    sin_terms: Sequence[Array],
    max_mode: int,
    /,
) -> Array:
    columns: list[Array] = [cos_terms[0]]
    for k in range(1, max_mode + 1):
        columns.append(cos_terms[k])
        columns.append(sin_terms[k])
    return jnp.stack(columns, axis=-1)


def _disk_directional_deriv_modes(
    cos_terms: Sequence[Array],
    sin_terms: Sequence[Array],
    w_r: Array,
    w_i: Array,
    max_mode: int,
    order: int,
    /,
) -> Array:
    """Exact ``D_n^order`` of all ``1 + 2 * max_mode`` disk harmonic modes."""
    dtype = cos_terms[0].dtype
    zeros = jnp.zeros_like(cos_terms[0])
    if order == 1:
        wp_r, wp_i = w_r, w_i
    elif order == 2:
        wp_r = w_r * w_r - w_i * w_i
        wp_i = 2.0 * w_r * w_i
    elif order == 3:
        w2_r = w_r * w_r - w_i * w_i
        w2_i = 2.0 * w_r * w_i
        wp_r = w_r * w2_r - w_i * w2_i
        wp_i = w_r * w2_i + w_i * w2_r
    else:
        raise ValueError(f"Unsupported directional derivative order {order}.")

    columns: list[Array] = [zeros]
    for k in range(1, max_mode + 1):
        if k < order:
            columns.append(zeros)
            columns.append(zeros)
        else:
            factor = jnp.asarray(
                float(math.perm(k, order)),
                dtype=dtype,
            )
            c_sub = cos_terms[k - order]
            s_sub = sin_terms[k - order]
            columns.append(factor * (wp_r * c_sub - wp_i * s_sub))
            columns.append(factor * (wp_r * s_sub + wp_i * c_sub))
    return jnp.stack(columns, axis=-1)


def _rfft_to_real_fourier_coeffs(values: Array, /) -> Array:
    """Convert uniform angular samples ``(*B, N)`` into real Fourier coefficients."""
    n_angles = values.shape[-1]
    if n_angles < 1:
        raise ValueError("dirichlet_values must contain at least one angular sample.")
    dtype = values.dtype
    scale = jnp.asarray(1.0 / n_angles, dtype=dtype)
    spectrum = jnp.fft.rfft(values, axis=-1)
    a0 = jnp.real(spectrum[..., 0:1]) * scale
    if n_angles == 1:
        return a0
    is_even = (n_angles % 2) == 0
    full_end = n_angles // 2 if is_even else (n_angles // 2) + 1
    two_scale = jnp.asarray(2.0 / n_angles, dtype=dtype)
    parts: list[Array] = [a0]
    if full_end > 1:
        mid = spectrum[..., 1:full_end]
        cos_coeffs = jnp.real(mid) * two_scale
        sin_coeffs = -jnp.imag(mid) * two_scale
        interleaved = jnp.stack((cos_coeffs, sin_coeffs), axis=-1).reshape(
            (*values.shape[:-1], 2 * (full_end - 1))
        )
        parts.append(interleaved)
    if is_even:
        nyq = spectrum[..., n_angles // 2 : (n_angles // 2) + 1]
        parts.append(jnp.real(nyq) * scale)
        parts.append(jnp.zeros_like(a0))
    return jnp.concatenate(parts, axis=-1)


def _eval_disk_fourier_expansion(
    xi: Array,
    eta: Array,
    coeffs: Array,
    /,
) -> Array:
    """Evaluate exact Poisson-kernel harmonic expansion from real Fourier coefficients."""
    n_coeff = coeffs.shape[-1]
    if n_coeff < 1 or (n_coeff % 2) != 1:
        raise ValueError(
            "dirichlet_fourier must have odd trailing length 2*K + 1 >= 1; "
            f"got {coeffs.shape}."
        )
    max_k = (n_coeff - 1) // 2
    cos_terms, sin_terms = _disk_harmonic_powers(xi, eta, max_k)
    modes = _disk_pack_modes(cos_terms, sin_terms, max_k)
    point_shape = xi.shape
    batch_shape = coeffs.shape[:-1]
    modes_flat = modes.reshape((-1, n_coeff))
    if not batch_shape:
        return contract("pm,m->p", modes_flat, coeffs).reshape(point_shape)
    coeffs_flat = coeffs.reshape((-1, n_coeff))
    return contract("bm,pm->bp", coeffs_flat, modes_flat).reshape(
        (*batch_shape, *point_shape)
    )


@final
class HarmonicDiskLift(AbstractAffineTraceLift):
    """Exact harmonic Fourier-polynomial trace lift on a 2D disk ``B_R(c)``."""

    __strict_contract__ = True

    center: tuple[float, float] = eqx.field(static=True)
    radius: float = eqx.field(static=True)
    max_mode: int = eqx.field(static=True)
    selected_modes: tuple[int, ...] = eqx.field(static=True)
    gate_order: GateOrder = eqx.field(static=True)
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        center: tuple[float, float] = (0.0, 0.0),
        radius: float = 1.0,
        max_mode: int = 4,
        selected_modes: Sequence[int] | None = None,
        gate_order: GateOrder = 1,
        lift_id: str | None = None,
    ) -> None:
        if len(center) != 2:
            raise ValueError("HarmonicDiskLift center must have length 2.")
        center_tuple = (
            finite_real_scalar(center[0], "center[0]"),
            finite_real_scalar(center[1], "center[1]"),
        )
        radius_val = positive_finite_float(radius, "radius")
        max_mode_val = nonnegative_integer(max_mode, "max_mode")
        total_modes = 2 * max_mode_val + 1
        selected = _validate_selected_modes(selected_modes, total_modes)
        gate_order_val = parse(gate_order, GateOrder, "gate_order")
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "harmonic-disk-lift",
                    "center": center_tuple,
                    "radius": radius_val,
                    "max_mode": max_mode_val,
                    "selected_modes": selected,
                    "gate_order": gate_order_val,
                }
            )
        )
        self.center = center_tuple
        self.radius = radius_val
        self.max_mode = max_mode_val
        self.selected_modes = selected
        self.gate_order = gate_order_val
        self.spatial_dim = 2
        self.num_unknowns = len(selected)
        self.gate_vanishing_order = gate_order_val
        self.lift_id = resolved_id

    def _normalized_xy(self, coords: Array, /) -> tuple[Array, Array]:
        dtype = coords.dtype
        inv_r = jnp.asarray(1.0 / self.radius, dtype=dtype)
        xi = (coords[..., 0] - jnp.asarray(self.center[0], dtype=dtype)) * inv_r
        eta = (coords[..., 1] - jnp.asarray(self.center[1], dtype=dtype)) * inv_r
        return xi, eta

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, 2)
        dtype = coords_arr.dtype
        active_keys = [
            key
            for key in (
                "dirichlet_fourier",
                "dirichlet_values",
                "dirichlet_fn",
                "particular_fn",
            )
            if key in boundary_data and boundary_data[key] is not None
        ]
        if len(active_keys) > 1:
            raise ValueError(
                f"HarmonicDiskLift received conflicting boundary_data keys: {active_keys}."
            )
        if not active_keys:
            return jnp.zeros(coords_arr.shape[:-1], dtype=dtype)
        key = active_keys[0]
        if key == "dirichlet_fourier":
            xi, eta = self._normalized_xy(coords_arr)
            coeffs = jnp.asarray(boundary_data[key], dtype=dtype)
            return _eval_disk_fourier_expansion(xi, eta, coeffs)
        if key == "dirichlet_values":
            xi, eta = self._normalized_xy(coords_arr)
            values = jnp.asarray(boundary_data[key], dtype=dtype)
            coeffs = _rfft_to_real_fourier_coeffs(values)
            return _eval_disk_fourier_expansion(xi, eta, coeffs)
        fn = boundary_data[key]
        if not callable(fn):
            raise TypeError(f"boundary_data[{key!r}] must be callable.")
        return jnp.asarray(fn(coords_arr), dtype=dtype)

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 2)
        if self.num_unknowns == 0:
            return jnp.zeros((*coords_arr.shape[:-1], 0), dtype=coords_arr.dtype)
        xi, eta = self._normalized_xy(coords_arr)
        cos_terms, sin_terms = _disk_harmonic_powers(xi, eta, self.max_mode)
        full = _disk_pack_modes(cos_terms, sin_terms, self.max_mode)
        if self.num_unknowns == 2 * self.max_mode + 1 and self.selected_modes == tuple(
            range(self.num_unknowns)
        ):
            return full
        idx = jnp.asarray(self.selected_modes, dtype=jnp.int32)
        return jnp.take(full, idx, axis=-1)

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 2)
        xi, eta = self._normalized_xy(coords_arr)
        rho_sq = xi * xi + eta * eta
        one_minus = jnp.asarray(1.0, dtype=coords_arr.dtype) - rho_sq
        match self.gate_order:
            case 1:
                return one_minus
            case 2:
                return one_minus * one_minus
            case _:
                assert_never(self.gate_order)

    def basis_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr = _validate_coords_and_normals(coords, normals, 2)
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return frozendict(
                {kind: jnp.zeros((*point_shape, 0), dtype=dtype) for kind in kinds}
            )
        xi, eta = self._normalized_xy(coords_arr)
        cos_terms, sin_terms = _disk_harmonic_powers(xi, eta, self.max_mode)
        inv_r = jnp.asarray(1.0 / self.radius, dtype=dtype)
        w_r = normals_arr[..., 0] * inv_r
        w_i = normals_arr[..., 1] * inv_r
        full_count = 2 * self.max_mode + 1
        sel_idx = _mode_selector_index(self.selected_modes, full_count)
        zero_out = jnp.zeros((*point_shape, self.num_unknowns), dtype=dtype)
        d1_cache: Array | None = None
        result: dict[str, Array] = {}
        for kind in kinds:
            match kind:
                case "dirichlet":
                    result[kind] = _select_trailing_modes(
                        _disk_pack_modes(cos_terms, sin_terms, self.max_mode), sel_idx
                    )
                case "neumann" | "derivative_1":
                    if d1_cache is None:
                        d1_cache = _select_trailing_modes(
                            _disk_directional_deriv_modes(
                                cos_terms, sin_terms, w_r, w_i, self.max_mode, 1
                            ),
                            sel_idx,
                        )
                    result[kind] = d1_cache
                case "laplacian" | "normal_laplacian":
                    result[kind] = zero_out
                case "derivative_2":
                    result[kind] = _select_trailing_modes(
                        _disk_directional_deriv_modes(
                            cos_terms, sin_terms, w_r, w_i, self.max_mode, 2
                        ),
                        sel_idx,
                    )
                case "derivative_3":
                    result[kind] = _select_trailing_modes(
                        _disk_directional_deriv_modes(
                            cos_terms, sin_terms, w_r, w_i, self.max_mode, 3
                        ),
                        sel_idx,
                    )
                case _:
                    assert_never(kind)
        return frozendict(result)


# ---------------------------------------------------------------------------
# 2. HarmonicBallLift
# ---------------------------------------------------------------------------


def _schmidt_solid_harmonics(
    xi: Array,
    eta: Array,
    zeta: Array,
    max_degree: int,
    /,
) -> tuple[dict[tuple[int, int], Array], dict[tuple[int, int], Array]]:
    """Schmidt semi-normalized regular solid harmonics ``C_l^m, S_l^m`` (``0 <= m <= l``).

    Retained alongside ``phydrax.special.RealCartesianHarmonics`` because
    ``_ball_schmidt_grad`` and ``_ball_neumann_modes`` evaluate values and exact
    Cartesian gradients simultaneously from the intermediate ``(ell - 1, m ± 1)``
    table produced in one recurrence pass without differentiating through AD.
    """
    dtype = xi.dtype
    rho_sq = xi * xi + eta * eta + zeta * zeta
    cos_map: dict[tuple[int, int], Array] = {(0, 0): jnp.ones_like(xi)}
    sin_map: dict[tuple[int, int], Array] = {(0, 0): jnp.zeros_like(xi)}

    for ell in range(1, max_degree + 1):
        # Sectoral m = ell.
        sec_scale = jnp.asarray(
            math.sqrt((2 * ell - 1) / (2 * ell)),
            dtype=dtype,
        )
        c_prev = cos_map[(ell - 1, ell - 1)]
        s_prev = sin_map[(ell - 1, ell - 1)]
        cos_map[(ell, ell)] = sec_scale * (xi * c_prev - eta * s_prev)
        sin_map[(ell, ell)] = sec_scale * (eta * c_prev + xi * s_prev)

        # Sub-sectoral m = ell - 1.
        sub_scale = jnp.asarray(math.sqrt(2 * ell - 1), dtype=dtype)
        cos_map[(ell, ell - 1)] = sub_scale * zeta * c_prev
        sin_map[(ell, ell - 1)] = sub_scale * zeta * s_prev

        # Vertical recurrence 0 <= m <= ell - 2.
        for m in range(ell - 1):
            denom = math.sqrt(ell * ell - m * m)
            a_coeff = jnp.asarray((2 * ell - 1) / denom, dtype=dtype)
            b_coeff = jnp.asarray(
                math.sqrt((ell - 1) * (ell - 1) - m * m) / denom,
                dtype=dtype,
            )
            cos_map[(ell, m)] = (
                a_coeff * zeta * cos_map[(ell - 1, m)]
                - b_coeff * rho_sq * cos_map[(ell - 2, m)]
            )
            sin_map[(ell, m)] = (
                a_coeff * zeta * sin_map[(ell - 1, m)]
                - b_coeff * rho_sq * sin_map[(ell - 2, m)]
            )
    return cos_map, sin_map


def _pack_orthonormal_ball_harmonics(
    cos_map: Mapping[tuple[int, int], Array],
    sin_map: Mapping[tuple[int, int], Array],
    max_degree: int,
    /,
) -> Array:
    """Pack ``L^2(S^2)``-orthonormal real solid harmonics in ``(ell, m=-ell..ell)`` order."""
    dtype = cos_map[(0, 0)].dtype
    columns: list[Array] = []
    for ell in range(max_degree + 1):
        norm_m0 = jnp.asarray(math.sqrt((2 * ell + 1) / (4.0 * math.pi)), dtype=dtype)
        norm_mp = jnp.asarray(math.sqrt((2 * ell + 1) / (2.0 * math.pi)), dtype=dtype)
        for m in range(-ell, 0):
            columns.append(norm_mp * sin_map[(ell, -m)])
        columns.append(norm_m0 * cos_map[(ell, 0)])
        for m in range(1, ell + 1):
            columns.append(norm_mp * cos_map[(ell, m)])
    return jnp.stack(columns, axis=-1)


def _ball_schmidt_grad(
    cos_map: Mapping[tuple[int, int], Array],
    sin_map: Mapping[tuple[int, int], Array],
    ell: int,
    m: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Return ``(dC_dxi, dC_deta, dC_dzeta, dS_dxi, dS_deta, dS_dzeta)`` for ``0 <= m <= ell``."""
    zeros = jnp.zeros_like(cos_map[(0, 0)])
    dtype = zeros.dtype
    if ell == 0:
        return zeros, zeros, zeros, zeros, zeros, zeros

    # ∂_ζ Ψ_l^m = sqrt(l^2 - m^2) Ψ_{l-1}^m
    if m <= ell - 1:
        z_coeff = jnp.asarray(math.sqrt(ell * ell - m * m), dtype=dtype)
        dc_dz = z_coeff * cos_map[(ell - 1, m)]
        ds_dz = z_coeff * sin_map[(ell - 1, m)]
    else:
        dc_dz = zeros
        ds_dz = zeros

    if m == 0:
        if ell >= 2:
            b_coeff = jnp.asarray(math.sqrt(ell * (ell - 1)), dtype=dtype)
            dc_dx = -b_coeff * cos_map[(ell - 1, 1)]
            dc_dy = -b_coeff * sin_map[(ell - 1, 1)]
        else:
            dc_dx = zeros
            dc_dy = zeros
        return dc_dx, dc_dy, dc_dz, zeros, zeros, zeros

    # m >= 1: U = A Ψ_{l-1}^{m-1}, V = -B Ψ_{l-1}^{m+1}
    a_coeff = jnp.asarray(math.sqrt((ell + m) * (ell + m - 1)), dtype=dtype)
    u_r = a_coeff * cos_map[(ell - 1, m - 1)]
    u_i = a_coeff * sin_map[(ell - 1, m - 1)]
    if m <= ell - 2:
        b_coeff = jnp.asarray(math.sqrt((ell - m) * (ell - m - 1)), dtype=dtype)
        v_r = -b_coeff * cos_map[(ell - 1, m + 1)]
        v_i = -b_coeff * sin_map[(ell - 1, m + 1)]
    else:
        v_r = zeros
        v_i = zeros

    half = jnp.asarray(0.5, dtype=dtype)
    dc_dx = half * (u_r + v_r)
    ds_dx = half * (u_i + v_i)
    # ∂_η Ψ = (i / 2) (U - V) = (-(u_i - v_i)/2) + i ((u_r - v_r)/2)
    dc_dy = -half * (u_i - v_i)
    ds_dy = half * (u_r - v_r)
    return dc_dx, dc_dy, dc_dz, ds_dx, ds_dy, ds_dz


def _ball_neumann_modes(
    cos_map: Mapping[tuple[int, int], Array],
    sin_map: Mapping[tuple[int, int], Array],
    normals: Array,
    radius: float,
    max_degree: int,
    /,
) -> Array:
    """Closed-form ``n · ∇_x`` for all ``(max_degree + 1)^2`` orthonormal solid harmonics."""
    dtype = cos_map[(0, 0)].dtype
    inv_r = jnp.asarray(1.0 / radius, dtype=dtype)
    nx = normals[..., 0] * inv_r
    ny = normals[..., 1] * inv_r
    nz = normals[..., 2] * inv_r

    columns: list[Array] = []
    for ell in range(max_degree + 1):
        norm_m0 = jnp.asarray(math.sqrt((2 * ell + 1) / (4.0 * math.pi)), dtype=dtype)
        norm_mp = jnp.asarray(math.sqrt((2 * ell + 1) / (2.0 * math.pi)), dtype=dtype)
        grad_cache = {
            m: _ball_schmidt_grad(cos_map, sin_map, ell, m) for m in range(ell + 1)
        }
        for m in range(-ell, 0):
            _, _, _, ds_dx, ds_dy, ds_dz = grad_cache[-m]
            columns.append(norm_mp * (nx * ds_dx + ny * ds_dy + nz * ds_dz))
        dc_dx0, dc_dy0, dc_dz0, _, _, _ = grad_cache[0]
        columns.append(norm_m0 * (nx * dc_dx0 + ny * dc_dy0 + nz * dc_dz0))
        for m in range(1, ell + 1):
            dc_dx, dc_dy, dc_dz, _, _, _ = grad_cache[m]
            columns.append(norm_mp * (nx * dc_dx + ny * dc_dy + nz * dc_dz))
    return jnp.stack(columns, axis=-1)


@final
class HarmonicBallLift(AbstractAffineTraceLift):
    """Exact real orthonormal solid-harmonic trace lift on a 3D ball ``B_R(c)``."""

    __strict_contract__ = True

    center: tuple[float, float, float] = eqx.field(static=True)
    radius: float = eqx.field(static=True)
    max_degree: int = eqx.field(static=True)
    selected_modes: tuple[int, ...] = eqx.field(static=True)
    gate_order: GateOrder = eqx.field(static=True)
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        radius: float = 1.0,
        max_degree: int = 3,
        selected_modes: Sequence[int] | None = None,
        gate_order: GateOrder = 1,
        lift_id: str | None = None,
    ) -> None:
        if len(center) != 3:
            raise ValueError("HarmonicBallLift center must have length 3.")
        center_tuple = (
            finite_real_scalar(center[0], "center[0]"),
            finite_real_scalar(center[1], "center[1]"),
            finite_real_scalar(center[2], "center[2]"),
        )
        radius_val = positive_finite_float(radius, "radius")
        max_deg_val = nonnegative_integer(max_degree, "max_degree")
        total_modes = (max_deg_val + 1) * (max_deg_val + 1)
        selected = _validate_selected_modes(selected_modes, total_modes)
        gate_order_val = parse(gate_order, GateOrder, "gate_order")
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "harmonic-ball-lift",
                    "center": center_tuple,
                    "radius": radius_val,
                    "max_degree": max_deg_val,
                    "selected_modes": selected,
                    "gate_order": gate_order_val,
                }
            )
        )
        self.center = center_tuple
        self.radius = radius_val
        self.max_degree = max_deg_val
        self.selected_modes = selected
        self.gate_order = gate_order_val
        self.spatial_dim = 3
        self.num_unknowns = len(selected)
        self.gate_vanishing_order = gate_order_val
        self.lift_id = resolved_id

    def _normalized_xyz(self, coords: Array, /) -> tuple[Array, Array, Array]:
        dtype = coords.dtype
        inv_r = jnp.asarray(1.0 / self.radius, dtype=dtype)
        xi = (coords[..., 0] - jnp.asarray(self.center[0], dtype=dtype)) * inv_r
        eta = (coords[..., 1] - jnp.asarray(self.center[1], dtype=dtype)) * inv_r
        zeta = (coords[..., 2] - jnp.asarray(self.center[2], dtype=dtype)) * inv_r
        return xi, eta, zeta

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, 3)
        dtype = coords_arr.dtype
        active_keys = [
            key
            for key in ("dirichlet_harmonics", "dirichlet_fn", "particular_fn")
            if key in boundary_data and boundary_data[key] is not None
        ]
        if len(active_keys) > 1:
            raise ValueError(
                f"HarmonicBallLift received conflicting boundary_data keys: {active_keys}."
            )
        if not active_keys:
            return jnp.zeros(coords_arr.shape[:-1], dtype=dtype)
        key = active_keys[0]
        if key == "dirichlet_harmonics":
            coeffs = jnp.asarray(boundary_data[key], dtype=dtype)
            n_coeff = coeffs.shape[-1]
            root = math.isqrt(n_coeff)
            if n_coeff < 1 or root * root != n_coeff:
                raise ValueError(
                    "dirichlet_harmonics must have trailing square length (L + 1)^2; "
                    f"got {coeffs.shape}."
                )
            degree = root - 1
            xi, eta, zeta = self._normalized_xyz(coords_arr)
            cos_map, sin_map = _schmidt_solid_harmonics(xi, eta, zeta, degree)
            modes = _pack_orthonormal_ball_harmonics(cos_map, sin_map, degree)
            point_shape = coords_arr.shape[:-1]
            batch_shape = coeffs.shape[:-1]
            modes_flat = modes.reshape((-1, n_coeff))
            if not batch_shape:
                return contract("pm,m->p", modes_flat, coeffs).reshape(point_shape)
            coeffs_flat = coeffs.reshape((-1, n_coeff))
            return contract("bm,pm->bp", coeffs_flat, modes_flat).reshape(
                (*batch_shape, *point_shape)
            )
        fn = boundary_data[key]
        if not callable(fn):
            raise TypeError(f"boundary_data[{key!r}] must be callable.")
        return jnp.asarray(fn(coords_arr), dtype=dtype)

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 3)
        if self.num_unknowns == 0:
            return jnp.zeros((*coords_arr.shape[:-1], 0), dtype=coords_arr.dtype)
        xi, eta, zeta = self._normalized_xyz(coords_arr)
        cos_map, sin_map = _schmidt_solid_harmonics(xi, eta, zeta, self.max_degree)
        full = _pack_orthonormal_ball_harmonics(cos_map, sin_map, self.max_degree)
        total = (self.max_degree + 1) * (self.max_degree + 1)
        if self.num_unknowns == total and self.selected_modes == tuple(range(total)):
            return full
        idx = jnp.asarray(self.selected_modes, dtype=jnp.int32)
        return jnp.take(full, idx, axis=-1)

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 3)
        xi, eta, zeta = self._normalized_xyz(coords_arr)
        rho_sq = xi * xi + eta * eta + zeta * zeta
        one_minus = jnp.asarray(1.0, dtype=coords_arr.dtype) - rho_sq
        match self.gate_order:
            case 1:
                return one_minus
            case 2:
                return one_minus * one_minus
            case _:
                assert_never(self.gate_order)

    def basis_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr = _validate_coords_and_normals(coords, normals, 3)
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return frozendict(
                {kind: jnp.zeros((*point_shape, 0), dtype=dtype) for kind in kinds}
            )
        xi, eta, zeta = self._normalized_xyz(coords_arr)
        cos_map, sin_map = _schmidt_solid_harmonics(xi, eta, zeta, self.max_degree)
        total = (self.max_degree + 1) * (self.max_degree + 1)
        sel_idx = _mode_selector_index(self.selected_modes, total)
        zero_out = jnp.zeros((*point_shape, self.num_unknowns), dtype=dtype)
        result: dict[str, Array] = {}
        d1_cache: Array | None = None
        higher_kinds: list[TraceKind] = []
        for kind in kinds:
            match kind:
                case "dirichlet":
                    result[kind] = _select_trailing_modes(
                        _pack_orthonormal_ball_harmonics(
                            cos_map, sin_map, self.max_degree
                        ),
                        sel_idx,
                    )
                case "neumann" | "derivative_1":
                    if d1_cache is None:
                        d1_cache = _select_trailing_modes(
                            _ball_neumann_modes(
                                cos_map,
                                sin_map,
                                normals_arr,
                                self.radius,
                                self.max_degree,
                            ),
                            sel_idx,
                        )
                    result[kind] = d1_cache
                case "laplacian" | "normal_laplacian":
                    result[kind] = zero_out
                case "derivative_2" | "derivative_3":
                    higher_kinds.append(kind)
                case _:
                    assert_never(kind)
        if higher_kinds:
            ad_higher = _ad_traces_for_fn(
                self.basis,
                coords_arr,
                normals_arr,
                tuple(higher_kinds),
                3,
                has_trailing_mode_axis=True,
            )
            result.update(ad_higher)
        return frozendict(result)


# ---------------------------------------------------------------------------
# 3. TransfiniteCoonsLift & CornerCompatibilityReport
# ---------------------------------------------------------------------------


def _legendre_jet_tau(tau: Array, count: int, /) -> tuple[Array, Array, Array, Array]:
    """Return ``(P, P', P'', P''')`` on ``[-1, 1]`` for ``k = 0..count - 1``."""
    dtype = tau.dtype
    zeros = jnp.zeros_like(tau)
    ones = jnp.ones_like(tau)
    if count == 0:
        empty = jnp.zeros((*tau.shape, 0), dtype=dtype)
        return empty, empty, empty, empty

    p0 = [ones]
    p1 = [zeros]
    p2 = [zeros]
    p3 = [zeros]
    if count >= 2:
        p0.append(tau)
        p1.append(ones)
        p2.append(zeros)
        p3.append(zeros)
    for k in range(1, count - 1):
        c1 = jnp.asarray((2 * k + 1) / (k + 1), dtype=dtype)
        c2 = jnp.asarray(k / (k + 1), dtype=dtype)
        p0.append(c1 * tau * p0[k] - c2 * p0[k - 1])
        p1.append(c1 * (p0[k] + tau * p1[k]) - c2 * p1[k - 1])
        p2.append(c1 * (2.0 * p1[k] + tau * p2[k]) - c2 * p2[k - 1])
        p3.append(c1 * (3.0 * p2[k] + tau * p3[k]) - c2 * p3[k - 1])
    return (
        jnp.stack(p0, axis=-1),
        jnp.stack(p1, axis=-1),
        jnp.stack(p2, axis=-1),
        jnp.stack(p3, axis=-1),
    )


def _chebyshev_jet_tau(tau: Array, count: int, /) -> tuple[Array, Array, Array, Array]:
    """Return ``(T, T', T'', T''')`` on ``[-1, 1]`` for ``k = 0..count - 1``."""
    dtype = tau.dtype
    zeros = jnp.zeros_like(tau)
    ones = jnp.ones_like(tau)
    if count == 0:
        empty = jnp.zeros((*tau.shape, 0), dtype=dtype)
        return empty, empty, empty, empty

    t0 = [ones]
    t1 = [zeros]
    t2 = [zeros]
    t3 = [zeros]
    if count >= 2:
        t0.append(tau)
        t1.append(ones)
        t2.append(zeros)
        t3.append(zeros)
    two = jnp.asarray(2.0, dtype=dtype)
    for k in range(1, count - 1):
        t0.append(two * tau * t0[k] - t0[k - 1])
        t1.append(two * (t0[k] + tau * t1[k]) - t1[k - 1])
        t2.append(two * (two * t1[k] + tau * t2[k]) - t2[k - 1])
        t3.append(two * (3.0 * t2[k] + tau * t3[k]) - t3[k - 1])
    return (
        jnp.stack(t0, axis=-1),
        jnp.stack(t1, axis=-1),
        jnp.stack(t2, axis=-1),
        jnp.stack(t3, axis=-1),
    )


def _edge_bubble_jet(
    s: Array,
    count: int,
    basis_kind: CoonsEdgeBasisKind,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Evaluate ``φ_k(s) = 4 s (1 - s) Q_k(2s - 1)`` and its ``s``-derivatives up to 3."""
    dtype = s.dtype
    tau = jnp.asarray(2.0, dtype=dtype) * s - jnp.asarray(1.0, dtype=dtype)
    match basis_kind:
        case "legendre":
            q0, q1, q2, q3 = _legendre_jet_tau(tau, count)
        case "chebyshev":
            q0, q1, q2, q3 = _chebyshev_jet_tau(tau, count)
        case _:
            assert_never(basis_kind)
    # Chain rule d/ds = 2 d/dtau on Q_k(2s - 1).
    g0 = q0
    g1 = jnp.asarray(2.0, dtype=dtype) * q1
    g2 = jnp.asarray(4.0, dtype=dtype) * q2
    g3 = jnp.asarray(8.0, dtype=dtype) * q3
    # w(s) = 4 s (1 - s), w'(s) = 4 - 8 s, w''(s) = -8, w'''(s) = 0.
    s_col = s[..., None]
    w0 = jnp.asarray(4.0, dtype=dtype) * s_col * (jnp.asarray(1.0, dtype=dtype) - s_col)
    w1 = jnp.asarray(4.0, dtype=dtype) - jnp.asarray(8.0, dtype=dtype) * s_col
    w2 = jnp.asarray(-8.0, dtype=dtype)
    phi0 = w0 * g0
    phi1 = w1 * g0 + w0 * g1
    phi2 = w2 * g0 + jnp.asarray(2.0, dtype=dtype) * w1 * g1 + w0 * g2
    phi3 = (
        jnp.asarray(3.0, dtype=dtype) * w2 * g1
        + jnp.asarray(3.0, dtype=dtype) * w1 * g2
        + w0 * g3
    )
    return phi0, phi1, phi2, phi3


def _eval_coons_edge_spec(
    spec: _FieldSpec,
    s: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    if spec is None:
        return jnp.zeros_like(s, dtype=dtype)
    if callable(spec):
        val = jnp.asarray(spec(s), dtype=dtype)
        if val.ndim == 0 and s.ndim > 0:
            return jnp.broadcast_to(val, s.shape)
        return val
    arr = jnp.asarray(spec, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, s.shape)
    return jnp.broadcast_to(
        arr.reshape((*arr.shape, *(1 for _ in range(s.ndim)))),
        (*arr.shape, *s.shape),
    )


def _eval_coons_edge_at_endpoint(
    spec: _FieldSpec,
    endpoint: float,
    dtype: jnp.dtype,
    /,
) -> Array:
    s_scalar = jnp.asarray(endpoint, dtype=dtype)
    if spec is None:
        return jnp.asarray(0.0, dtype=dtype)
    if callable(spec):
        return jnp.asarray(spec(s_scalar), dtype=dtype)
    return jnp.asarray(spec, dtype=dtype)


def _validate_coons_edge_subset(
    edges: Sequence[CoonsEdge],
    name: str,
    /,
    *,
    require_nonempty: bool = False,
) -> tuple[CoonsEdge, ...]:
    if isinstance(edges, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of edge names.")
    result: list[CoonsEdge] = []
    seen: set[CoonsEdge] = set()
    for edge in edges:
        parsed = parse(edge, CoonsEdge, name)
        if parsed in seen:
            raise ValueError(f"Duplicate edge {parsed!r} in {name}.")
        seen.add(parsed)
        result.append(parsed)
    if require_nonempty and not result:
        raise ValueError(f"{name} must contain at least one edge.")
    return tuple(result)


def _validate_pair_2d(pair: tuple[float, float], name: str, /) -> tuple[float, float]:
    if len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple.")
    return (
        finite_real_scalar(pair[0], f"{name}[0]"),
        finite_real_scalar(pair[1], f"{name}[1]"),
    )


def _resolve_coons_bounds(
    x_bounds: tuple[float, float] | None,
    y_bounds: tuple[float, float] | None,
    /,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    if x_bounds is None or y_bounds is None:
        raise ValueError("Both x_bounds and y_bounds must be provided together.")
    x0, x1 = _validate_pair_2d(x_bounds, "x_bounds")
    y0, y1 = _validate_pair_2d(y_bounds, "y_bounds")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("x_bounds and y_bounds must have strictly positive width.")
    return (x0, y0), (x1 - x0, 0.0), (0.0, y1 - y0)


def _resolve_coons_affine_frame(
    origin: tuple[float, float] | None,
    edge_u: tuple[float, float] | None,
    edge_v: tuple[float, float] | None,
    /,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    if origin is None or edge_u is None or edge_v is None:
        raise ValueError("origin, edge_u, and edge_v must all be provided together.")
    return (
        _validate_pair_2d(origin, "origin"),
        _validate_pair_2d(edge_u, "edge_u"),
        _validate_pair_2d(edge_v, "edge_v"),
    )


def _resolve_coons_geometry(
    x_bounds: tuple[float, float] | None,
    y_bounds: tuple[float, float] | None,
    origin: tuple[float, float] | None,
    edge_u: tuple[float, float] | None,
    edge_v: tuple[float, float] | None,
    /,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    has_bounds = x_bounds is not None or y_bounds is not None
    has_affine = origin is not None or edge_u is not None or edge_v is not None
    if has_bounds and has_affine:
        raise ValueError(
            "Specify either (x_bounds, y_bounds) or (origin, edge_u, edge_v), not both."
        )
    if has_bounds:
        return _resolve_coons_bounds(x_bounds, y_bounds)
    if has_affine:
        return _resolve_coons_affine_frame(origin, edge_u, edge_v)
    return (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)


@final
class CornerCompatibilityReport(StrictModule, NonTrainableState):
    """Exact corner compatibility audit for Coons-Gordon transfinite boundary data."""

    __strict_contract__ = True

    sw_jump: Float64[Scalar]
    se_jump: Float64[Scalar]
    nw_jump: Float64[Scalar]
    ne_jump: Float64[Scalar]
    corner_jump_defect: Float64[Scalar]
    compatible: Bool[Scalar]
    tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        sw_jump: Array,
        se_jump: Array,
        nw_jump: Array,
        ne_jump: Array,
        corner_jump_defect: Array,
        compatible: Array,
        tolerance: float,
    ) -> None:
        tol = finite_real_scalar(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be non-negative.")
        self.sw_jump = jnp.asarray(sw_jump, dtype=jnp.float64).reshape(())
        self.se_jump = jnp.asarray(se_jump, dtype=jnp.float64).reshape(())
        self.nw_jump = jnp.asarray(nw_jump, dtype=jnp.float64).reshape(())
        self.ne_jump = jnp.asarray(ne_jump, dtype=jnp.float64).reshape(())
        self.corner_jump_defect = jnp.asarray(
            corner_jump_defect, dtype=jnp.float64
        ).reshape(())
        self.compatible = jnp.asarray(compatible, dtype=jnp.bool_).reshape(())
        self.tolerance = tol

    @property
    def corner_jumps(self) -> frozendict[str, Array]:
        return frozendict(
            {
                "sw": self.sw_jump,
                "se": self.se_jump,
                "nw": self.nw_jump,
                "ne": self.ne_jump,
            }
        )


def _separable_affine_trace(
    a_jet: _Jet4,
    b_jet: _Jet4,
    metrics: _AffineTraceMetrics,
    kind: TraceKind,
    /,
) -> Array:
    """Exact affine-mapped trace of separable modes ``a(ξ) * b(η)``."""
    a0, a1, a2, a3 = a_jet
    b0, b1, b2, b3 = b_jet
    alpha, gamma, gu_gu, gu_gv, gv_gv = metrics
    two = jnp.asarray(2.0, dtype=a0.dtype)
    three = jnp.asarray(3.0, dtype=a0.dtype)
    match kind:
        case "dirichlet":
            return a0 * b0
        case "neumann" | "derivative_1":
            return alpha * a1 * b0 + gamma * a0 * b1
        case "laplacian":
            return gu_gu * a2 * b0 + two * gu_gv * a1 * b1 + gv_gv * a0 * b2
        case "normal_laplacian":
            d_xi_lap = gu_gu * a3 * b0 + two * gu_gv * a2 * b1 + gv_gv * a1 * b2
            d_eta_lap = gu_gu * a2 * b1 + two * gu_gv * a1 * b2 + gv_gv * a0 * b3
            return alpha * d_xi_lap + gamma * d_eta_lap
        case "derivative_2":
            return (
                (alpha * alpha) * a2 * b0
                + two * (alpha * gamma) * a1 * b1
                + (gamma * gamma) * a0 * b2
            )
        case "derivative_3":
            return (
                (alpha * alpha * alpha) * a3 * b0
                + three * (alpha * alpha * gamma) * a2 * b1
                + three * (alpha * gamma * gamma) * a1 * b2
                + (gamma * gamma * gamma) * a0 * b3
            )
        case _:
            assert_never(kind)


def _make_omitted_edge_chord(
    edge: CoonsEdge,
    raw: Mapping[CoonsEdge, _FieldSpec],
    dtype: jnp.dtype,
    /,
) -> Callable[[Array], Array]:
    """Chord connecting adjacent prescribed endpoints for an omitted unknown edge."""
    match edge:
        case "west":
            c0 = _eval_coons_edge_at_endpoint(raw["south"], 0.0, dtype)
            c1 = _eval_coons_edge_at_endpoint(raw["north"], 0.0, dtype)
        case "east":
            c0 = _eval_coons_edge_at_endpoint(raw["south"], 1.0, dtype)
            c1 = _eval_coons_edge_at_endpoint(raw["north"], 1.0, dtype)
        case "south":
            c0 = _eval_coons_edge_at_endpoint(raw["west"], 0.0, dtype)
            c1 = _eval_coons_edge_at_endpoint(raw["east"], 0.0, dtype)
        case "north":
            c0 = _eval_coons_edge_at_endpoint(raw["west"], 1.0, dtype)
            c1 = _eval_coons_edge_at_endpoint(raw["east"], 1.0, dtype)
        case _:
            assert_never(edge)

    def _chord(s: Array, /) -> Array:
        one = jnp.asarray(1.0, dtype=s.dtype)
        c0_exp = jnp.broadcast_to(
            c0.reshape((*c0.shape, *(1 for _ in range(s.ndim)))),
            (*c0.shape, *s.shape),
        )
        c1_exp = jnp.broadcast_to(
            c1.reshape((*c1.shape, *(1 for _ in range(s.ndim)))),
            (*c1.shape, *s.shape),
        )
        c0_b, one_m_s = _align_leading_batch(c0_exp, one - s, s.shape)
        c1_b, s_b = _align_leading_batch(c1_exp, s, s.shape)
        term0, term1 = _align_leading_batch(c0_b * one_m_s, c1_b * s_b, s.shape)
        return term0 + term1

    return _chord


def _resolve_coons_particular_fn(
    boundary_data: Mapping[str, Any], /
) -> Callable[[Array], Array] | None:
    fn = boundary_data.get("particular_fn")
    if fn is None:
        return None
    if any(
        key in boundary_data and boundary_data[key] is not None
        for key in (*_COONS_EDGES, "dirichlet_fn")
    ):
        raise ValueError(
            "TransfiniteCoonsLift received both particular_fn and edge/dirichlet data."
        )
    if not callable(fn):
        raise TypeError("boundary_data['particular_fn'] must be callable.")
    return fn


def _coons_separable_jet_pairs(
    xi: Array,
    eta: Array,
    phi_xi: _Jet4,
    phi_eta: _Jet4,
    unknown_edges: tuple[CoonsEdge, ...],
    unknown_corners: tuple[str, ...],
    edge_modes: int,
    /,
) -> tuple[tuple[_Jet4, _Jet4], ...]:
    """Assemble ``(a_jet, b_jet)`` pairs for all unknown edge and corner basis blocks."""
    dtype = xi.dtype
    point_shape = xi.shape
    one = jnp.asarray(1.0, dtype=dtype)
    neg_one = jnp.asarray(-1.0, dtype=dtype)
    zeros_1 = jnp.zeros((*point_shape, 1), dtype=dtype)
    ones_1 = jnp.ones((*point_shape, 1), dtype=dtype)
    xi_1 = xi[..., None]
    eta_1 = eta[..., None]

    west_u: _Jet4 = (one - xi_1, neg_one * ones_1, zeros_1, zeros_1)
    east_u: _Jet4 = (xi_1, ones_1, zeros_1, zeros_1)
    south_v: _Jet4 = (one - eta_1, neg_one * ones_1, zeros_1, zeros_1)
    north_v: _Jet4 = (eta_1, ones_1, zeros_1, zeros_1)

    edge_map: dict[CoonsEdge, tuple[_Jet4, _Jet4]] = {
        "west": (west_u, phi_eta),
        "east": (east_u, phi_eta),
        "south": (phi_xi, south_v),
        "north": (phi_xi, north_v),
    }
    corner_map: dict[str, tuple[_Jet4, _Jet4]] = {
        "sw": (west_u, south_v),
        "se": (east_u, south_v),
        "nw": (west_u, north_v),
        "ne": (east_u, north_v),
    }
    pairs: list[tuple[_Jet4, _Jet4]] = []
    if edge_modes > 0:
        pairs.extend(edge_map[edge] for edge in unknown_edges)
    pairs.extend(corner_map[corner] for corner in unknown_corners)
    return tuple(pairs)


@final
class TransfiniteCoonsLift(AbstractAffineTraceLift):
    """Exact Coons-Gordon transfinite trace lift on rectangles and affine parallelograms."""

    __strict_contract__ = True

    inv_jacobian: Float64[Literal[2], Literal[2]]
    origin: tuple[float, float] = eqx.field(static=True)
    edge_u: tuple[float, float] = eqx.field(static=True)
    edge_v: tuple[float, float] = eqx.field(static=True)
    jacobian_det: float = eqx.field(static=True)
    unknown_edges: tuple[CoonsEdge, ...] = eqx.field(static=True)
    unknown_corners: tuple[str, ...] = eqx.field(static=True)
    edge_modes: int = eqx.field(static=True)
    edge_basis: CoonsEdgeBasisKind = eqx.field(static=True)
    include_corners: bool = eqx.field(static=True)
    gated_edges: tuple[CoonsEdge, ...] = eqx.field(static=True)
    gate_order: GateOrder = eqx.field(static=True)
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        x_bounds: tuple[float, float] | None = None,
        y_bounds: tuple[float, float] | None = None,
        origin: tuple[float, float] | None = None,
        edge_u: tuple[float, float] | None = None,
        edge_v: tuple[float, float] | None = None,
        unknown_edges: Sequence[CoonsEdge] = (),
        edge_modes: int = 0,
        edge_basis: CoonsEdgeBasisKind = "legendre",
        include_corners: bool = False,
        gated_edges: Sequence[CoonsEdge] | None = None,
        gate_order: GateOrder = 1,
        lift_id: str | None = None,
    ) -> None:
        orig, eu, ev = _resolve_coons_geometry(x_bounds, y_bounds, origin, edge_u, edge_v)
        det = eu[0] * ev[1] - eu[1] * ev[0]
        if not math.isfinite(det) or det <= 0.0:
            raise ValueError(
                "TransfiniteCoonsLift requires a strictly positive Jacobian determinant; "
                f"got {det!r}."
            )
        jacobian = np.asarray([[eu[0], ev[0]], [eu[1], ev[1]]], dtype=np.float64)
        inv_jac = _solve_dense_identity_float64(jacobian, "TransfiniteCoonsLift")

        unk_edges = _validate_coons_edge_subset(unknown_edges, "unknown_edges")
        modes_val = nonnegative_integer(edge_modes, "edge_modes")
        basis_val = parse(edge_basis, CoonsEdgeBasisKind, "edge_basis")
        if not isinstance(include_corners, bool):
            raise TypeError("include_corners must be a bool.")
        unk_set = set(unk_edges)
        active_corners = (
            tuple(
                name
                for name, e1, e2 in _COONS_CORNER_EDGES
                if e1 in unk_set and e2 in unk_set
            )
            if include_corners
            else ()
        )
        g_edges = (
            _COONS_EDGES
            if gated_edges is None
            else _validate_coons_edge_subset(
                gated_edges, "gated_edges", require_nonempty=True
            )
        )
        gate_order_val = parse(gate_order, GateOrder, "gate_order")
        m_total = len(unk_edges) * modes_val + len(active_corners)
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "transfinite-coons-lift",
                    "origin": orig,
                    "edge_u": eu,
                    "edge_v": ev,
                    "unknown_edges": unk_edges,
                    "unknown_corners": active_corners,
                    "edge_modes": modes_val,
                    "edge_basis": basis_val,
                    "gated_edges": g_edges,
                    "gate_order": gate_order_val,
                }
            )
        )
        self.inv_jacobian = inv_jac
        self.origin = orig
        self.edge_u = eu
        self.edge_v = ev
        self.jacobian_det = det
        self.unknown_edges = unk_edges
        self.unknown_corners = active_corners
        self.edge_modes = modes_val
        self.edge_basis = basis_val
        self.include_corners = include_corners
        self.gated_edges = g_edges
        self.gate_order = gate_order_val
        self.spatial_dim = 2
        self.num_unknowns = m_total
        self.gate_vanishing_order = gate_order_val
        self.lift_id = resolved_id

    def reference_coords(self, coords: Array, /) -> tuple[Array, Array]:
        """Pull physical 2D points back to reference coordinates ``(ξ, η) ∈ [0, 1]^2``."""
        coords_arr = _validate_coords(coords, 2)
        dtype = coords_arr.dtype
        dx = coords_arr[..., 0] - jnp.asarray(self.origin[0], dtype=dtype)
        dy = coords_arr[..., 1] - jnp.asarray(self.origin[1], dtype=dtype)
        inv_j = self.inv_jacobian.astype(dtype)
        xi = inv_j[0, 0] * dx + inv_j[0, 1] * dy
        eta = inv_j[1, 0] * dx + inv_j[1, 1] * dy
        return xi, eta

    def physical_coords(self, xi: Array, eta: Array, /) -> Array:
        """Push reference coordinates ``(ξ, η)`` forward to physical 2D points."""
        dtype = xi.dtype
        x = (
            jnp.asarray(self.origin[0], dtype=dtype)
            + xi * jnp.asarray(self.edge_u[0], dtype=dtype)
            + eta * jnp.asarray(self.edge_v[0], dtype=dtype)
        )
        y = (
            jnp.asarray(self.origin[1], dtype=dtype)
            + xi * jnp.asarray(self.edge_u[1], dtype=dtype)
            + eta * jnp.asarray(self.edge_v[1], dtype=dtype)
        )
        return jnp.stack((x, y), axis=-1)

    def _edge_specs_from_dirichlet_fn(
        self,
        fn: Callable[[Array], Array],
        /,
    ) -> dict[CoonsEdge, Callable[[Array], Array]]:
        def _west(eta: Array, /) -> Array:
            return fn(self.physical_coords(jnp.zeros_like(eta), eta))

        def _east(eta: Array, /) -> Array:
            return fn(self.physical_coords(jnp.ones_like(eta), eta))

        def _south(xi: Array, /) -> Array:
            return fn(self.physical_coords(xi, jnp.zeros_like(xi)))

        def _north(xi: Array, /) -> Array:
            return fn(self.physical_coords(xi, jnp.ones_like(xi)))

        return {"west": _west, "east": _east, "south": _south, "north": _north}

    def _resolve_edge_specs(
        self,
        boundary_data: Mapping[str, Any],
        dtype: jnp.dtype,
        /,
    ) -> dict[CoonsEdge, _FieldSpec]:
        has_edges = any(
            edge in boundary_data and boundary_data[edge] is not None
            for edge in _COONS_EDGES
        )
        has_dirichlet = (
            "dirichlet_fn" in boundary_data and boundary_data["dirichlet_fn"] is not None
        )
        if has_edges and has_dirichlet:
            raise ValueError(
                "TransfiniteCoonsLift received both edge keys and dirichlet_fn."
            )
        if has_dirichlet:
            fn = boundary_data["dirichlet_fn"]
            if not callable(fn):
                raise TypeError("boundary_data['dirichlet_fn'] must be callable.")
            return dict(self._edge_specs_from_dirichlet_fn(fn))

        raw: dict[CoonsEdge, _FieldSpec] = {
            edge: boundary_data.get(edge) for edge in _COONS_EDGES
        }
        unk_set = set(self.unknown_edges)
        return {
            edge: (
                _make_omitted_edge_chord(edge, raw, dtype)
                if raw[edge] is None and edge in unk_set
                else raw[edge]
            )
            for edge in _COONS_EDGES
        }

    def audit_corner_compatibility(
        self,
        boundary_data: Mapping[str, Any],
        /,
        *,
        tolerance: float = 1e-12,
    ) -> CornerCompatibilityReport:
        """Compute exact corner jumps ``|g_W(0) - g_S(0)|``, etc., at all four corners."""
        dtype = jnp.dtype(jnp.float64)
        if _resolve_coons_particular_fn(boundary_data) is not None:
            zero = jnp.asarray(0.0, dtype=dtype)
            return CornerCompatibilityReport(
                sw_jump=zero,
                se_jump=zero,
                nw_jump=zero,
                ne_jump=zero,
                corner_jump_defect=zero,
                compatible=jnp.asarray(True, dtype=jnp.bool_),
                tolerance=tolerance,
            )
        specs = self._resolve_edge_specs(boundary_data, dtype)
        g_w0 = _eval_coons_edge_at_endpoint(specs["west"], 0.0, dtype)
        g_w1 = _eval_coons_edge_at_endpoint(specs["west"], 1.0, dtype)
        g_e0 = _eval_coons_edge_at_endpoint(specs["east"], 0.0, dtype)
        g_e1 = _eval_coons_edge_at_endpoint(specs["east"], 1.0, dtype)
        g_s0 = _eval_coons_edge_at_endpoint(specs["south"], 0.0, dtype)
        g_s1 = _eval_coons_edge_at_endpoint(specs["south"], 1.0, dtype)
        g_n0 = _eval_coons_edge_at_endpoint(specs["north"], 0.0, dtype)
        g_n1 = _eval_coons_edge_at_endpoint(specs["north"], 1.0, dtype)

        def _jump(a: Array, b: Array, /) -> Array:
            a_al, b_al = _align_leading_batch(a, b, ())
            return jnp.max(jnp.abs(a_al - b_al))

        sw = _jump(g_w0, g_s0)
        se = _jump(g_e0, g_s1)
        nw = _jump(g_w1, g_n0)
        ne = _jump(g_e1, g_n1)
        defect = jnp.max(jnp.stack((sw, se, nw, ne)))
        compatible = defect <= jnp.asarray(tolerance, dtype=dtype)
        return CornerCompatibilityReport(
            sw_jump=sw,
            se_jump=se,
            nw_jump=nw,
            ne_jump=ne,
            corner_jump_defect=defect,
            compatible=compatible,
            tolerance=tolerance,
        )

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, 2)
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        particular_fn = _resolve_coons_particular_fn(boundary_data)
        if particular_fn is not None:
            return jnp.asarray(particular_fn(coords_arr), dtype=dtype)

        xi, eta = self.reference_coords(coords_arr)
        specs = self._resolve_edge_specs(boundary_data, dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        om_xi = one - xi
        om_eta = one - eta

        g_w = _eval_coons_edge_spec(specs["west"], eta, dtype)
        g_e = _eval_coons_edge_spec(specs["east"], eta, dtype)
        g_s = _eval_coons_edge_spec(specs["south"], xi, dtype)
        g_n = _eval_coons_edge_spec(specs["north"], xi, dtype)

        def _scale_field(weight: Array, field: Array, /) -> Array:
            w_al, f_al = _align_leading_batch(weight, field, point_shape)
            return w_al * f_al

        def _add_fields(a: Array, b: Array, /) -> Array:
            a_al, b_al = _align_leading_batch(a, b, point_shape)
            return a_al + b_al

        edge_sum = _add_fields(
            _add_fields(_scale_field(om_xi, g_w), _scale_field(xi, g_e)),
            _add_fields(_scale_field(om_eta, g_s), _scale_field(eta, g_n)),
        )

        def _corner(
            edge_a: CoonsEdge, pt_a: float, edge_b: CoonsEdge, pt_b: float
        ) -> Array:
            va = _eval_coons_edge_at_endpoint(specs[edge_a], pt_a, dtype)
            vb = _eval_coons_edge_at_endpoint(specs[edge_b], pt_b, dtype)
            va_al, vb_al = _align_leading_batch(va, vb, ())
            val = half * (va_al + vb_al)
            return val.reshape((*val.shape, *(1 for _ in range(len(point_shape)))))

        c_sw = _corner("west", 0.0, "south", 0.0)
        c_se = _corner("east", 0.0, "south", 1.0)
        c_nw = _corner("west", 1.0, "north", 0.0)
        c_ne = _corner("east", 1.0, "north", 1.0)

        def _scale_corner(weight: Array, corner_val: Array, /) -> Array:
            corner_b = jnp.broadcast_to(
                corner_val,
                (*corner_val.shape[: corner_val.ndim - len(point_shape)], *point_shape),
            )
            return _scale_field(weight, corner_b)

        corners = _add_fields(
            _add_fields(
                _scale_corner(om_xi * om_eta, c_sw),
                _scale_corner(xi * om_eta, c_se),
            ),
            _add_fields(
                _scale_corner(om_xi * eta, c_nw),
                _scale_corner(xi * eta, c_ne),
            ),
        )
        edge_al, corner_al = _align_leading_batch(edge_sum, corners, point_shape)
        return edge_al - corner_al

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 2)
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return jnp.zeros((*point_shape, 0), dtype=dtype)
        xi, eta = self.reference_coords(coords_arr)
        one = jnp.asarray(1.0, dtype=dtype)
        om_xi = one - xi
        om_eta = one - eta
        blocks: list[Array] = []
        if self.edge_modes > 0:
            phi_xi, _, _, _ = _edge_bubble_jet(xi, self.edge_modes, self.edge_basis)
            phi_eta, _, _, _ = _edge_bubble_jet(eta, self.edge_modes, self.edge_basis)
            for edge in self.unknown_edges:
                match edge:
                    case "west":
                        blocks.append(om_xi[..., None] * phi_eta)
                    case "east":
                        blocks.append(xi[..., None] * phi_eta)
                    case "south":
                        blocks.append(om_eta[..., None] * phi_xi)
                    case "north":
                        blocks.append(eta[..., None] * phi_xi)
                    case _:
                        assert_never(edge)
        for corner in self.unknown_corners:
            if corner == "sw":
                blocks.append((om_xi * om_eta)[..., None])
            elif corner == "se":
                blocks.append((xi * om_eta)[..., None])
            elif corner == "nw":
                blocks.append((om_xi * eta)[..., None])
            else:
                blocks.append((xi * eta)[..., None])
        return jnp.concatenate(blocks, axis=-1)

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 2)
        dtype = coords_arr.dtype
        xi, eta = self.reference_coords(coords_arr)
        one = jnp.asarray(1.0, dtype=dtype)
        four = jnp.asarray(4.0, dtype=dtype)
        g_set = set(self.gated_edges)
        val = jnp.ones_like(xi)
        if "west" in g_set and "east" in g_set:
            val = val * (four * xi * (one - xi))
        elif "west" in g_set:
            val = val * xi
        elif "east" in g_set:
            val = val * (one - xi)
        if "south" in g_set and "north" in g_set:
            val = val * (four * eta * (one - eta))
        elif "south" in g_set:
            val = val * eta
        elif "north" in g_set:
            val = val * (one - eta)
        match self.gate_order:
            case 1:
                return val
            case 2:
                return val * val
            case _:
                assert_never(self.gate_order)

    def basis_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr = _validate_coords_and_normals(coords, normals, 2)
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return frozendict(
                {kind: jnp.zeros((*point_shape, 0), dtype=dtype) for kind in kinds}
            )
        xi, eta = self.reference_coords(coords_arr)
        inv_j = self.inv_jacobian.astype(dtype)
        g_u = inv_j[0]
        g_v = inv_j[1]
        metrics = _AffineTraceMetrics(
            alpha=(normals_arr[..., 0] * g_u[0] + normals_arr[..., 1] * g_u[1])[
                ..., None
            ],
            gamma=(normals_arr[..., 0] * g_v[0] + normals_arr[..., 1] * g_v[1])[
                ..., None
            ],
            gu_gu=jnp.sum(g_u * g_u),
            gu_gv=jnp.sum(g_u * g_v),
            gv_gv=jnp.sum(g_v * g_v),
        )
        phi_xi = _edge_bubble_jet(xi, self.edge_modes, self.edge_basis)
        phi_eta = _edge_bubble_jet(eta, self.edge_modes, self.edge_basis)
        jet_pairs = _coons_separable_jet_pairs(
            xi,
            eta,
            phi_xi,
            phi_eta,
            self.unknown_edges,
            self.unknown_corners,
            self.edge_modes,
        )
        result: dict[str, Array] = {
            kind: jnp.concatenate(
                [
                    _separable_affine_trace(a_jet, b_jet, metrics, kind)
                    for a_jet, b_jet in jet_pairs
                ],
                axis=-1,
            )
            for kind in kinds
        }
        return frozendict(result)


# ---------------------------------------------------------------------------
# 4. EndpointHermiteLift
# ---------------------------------------------------------------------------


def _build_hermite_polynomial_coeffs(
    left_order: int,
    right_order: int,
    length: float,
    /,
) -> Array:
    """Solve the normalized Hermite Vandermonde system on ``τ ∈ [-1, 1]`` in float64.

    Column ``k`` holds monomial coefficients ``c_{j, k}`` in ``τ = 2(x - a)/L - 1``
    such that ``h_k(x) = ∑_j c_{j, k} τ(x)^j`` satisfies the exact physical cardinal
    jet conditions at ``x = a`` and ``x = b``.
    """
    n_jets = left_order + right_order
    v_norm = np.zeros((n_jets, n_jets), dtype=np.float64)
    jet_orders: list[int] = []
    row = 0
    for side_sign, count in ((-1.0, left_order), (1.0, right_order)):
        for deriv in range(count):
            jet_orders.append(deriv)
            for power in range(deriv, n_jets):
                v_norm[row, power] = float(math.perm(power, deriv)) * (
                    side_sign ** (power - deriv)
                )
            row += 1
    c_norm = _solve_dense_identity_float64(v_norm, "EndpointHermiteLift")
    half_len = 0.5 * length
    col_scales = jnp.asarray([half_len**deriv for deriv in jet_orders], dtype=jnp.float64)
    return c_norm * col_scales[None, :]


def _eval_tau_polynomial_deriv(
    tau: Array,
    coeffs: Array,
    length: float,
    deriv_order: int,
    /,
) -> Array:
    """Evaluate ``d^{deriv_order}/dx^{deriv_order} (∑_j coeffs[j, k] τ(x)^j)``."""
    dtype = tau.dtype
    n_poly = coeffs.shape[0]
    n_cols = coeffs.shape[1]
    if n_cols == 0:
        return jnp.zeros((*tau.shape, 0), dtype=dtype)
    if deriv_order >= n_poly:
        return jnp.zeros((*tau.shape, n_cols), dtype=dtype)
    scale = jnp.asarray((2.0 / length) ** deriv_order, dtype=dtype)
    coeffs_typed = coeffs.astype(dtype)
    # Build powers τ^0, ..., τ^{n_poly - 1 - deriv_order} and apply exact derivative weights.
    powers: list[Array] = [jnp.ones_like(tau)]
    for _ in range(n_poly - 1 - deriv_order):
        powers.append(powers[-1] * tau)
    weights = jnp.asarray(
        [float(math.perm(j, deriv_order)) for j in range(deriv_order, n_poly)],
        dtype=dtype,
    )
    monomials = jnp.stack(powers, axis=-1)
    weighted_coeffs = coeffs_typed[deriv_order:, :] * weights[:, None]
    flat_mono = monomials.reshape((-1, n_poly - deriv_order))
    out = contract("pj,jk->pk", flat_mono, weighted_coeffs) * scale
    return out.reshape((*tau.shape, n_cols))


def _default_hermite_endpoint_orders(order: HermiteOrder, /) -> tuple[int, int]:
    match order:
        case 2:
            return (1, 1)
        case 3:
            return (1, 2)
        case 4:
            return (2, 2)
        case _:
            assert_never(order)


def _validate_unknown_jets(
    unknown_jets: Sequence[tuple[EndpointSide, int]],
    all_jets: tuple[tuple[EndpointSide, int], ...],
    /,
) -> tuple[tuple[EndpointSide, int], ...]:
    allowed = set(all_jets)
    seen: set[tuple[EndpointSide, int]] = set()
    parsed: list[tuple[EndpointSide, int]] = []
    for item in unknown_jets:
        if len(item) != 2:
            raise ValueError(
                "Each unknown_jets entry must be a (side, deriv_order) pair."
            )
        side = parse(item[0], EndpointSide, "unknown_jets side")
        deriv = nonnegative_integer(item[1], "unknown_jets deriv_order")
        jet = (side, deriv)
        if jet not in allowed:
            raise ValueError(
                f"Unknown jet {jet!r} is not among encoded endpoint jets {all_jets}."
            )
        if jet in seen:
            raise ValueError(f"Duplicate jet {jet!r} in unknown_jets.")
        seen.add(jet)
        parsed.append(jet)
    return tuple(parsed)


def _resolve_hermite_orders(
    order: HermiteOrder,
    left_order: int | None,
    right_order: int | None,
    /,
) -> tuple[HermiteOrder, int, int]:
    order_val = parse(order, HermiteOrder, "order")
    default_left, default_right = _default_hermite_endpoint_orders(order_val)
    p_a = (
        default_left
        if left_order is None
        else nonnegative_integer(left_order, "left_order")
    )
    p_b = (
        default_right
        if right_order is None
        else nonnegative_integer(right_order, "right_order")
    )
    if p_a > order_val or p_b > order_val:
        raise ValueError(
            f"left_order ({p_a}) and right_order ({p_b}) cannot exceed order ({order_val})."
        )
    if p_a + p_b < 1:
        raise ValueError("EndpointHermiteLift requires at least one encoded jet.")
    return order_val, p_a, p_b


@final
class EndpointHermiteLift(AbstractAffineTraceLift):
    """1D endpoint Hermite polynomial trace lift on ``[a, b]`` for order ``r ∈ {2, 3, 4}``."""

    __strict_contract__ = True

    all_coeffs: Float64[_HermitePolyDim, _HermitePolyDim]
    unknown_coeffs: Float64[_HermitePolyDim, UnknownDim]
    a: float = eqx.field(static=True)
    b: float = eqx.field(static=True)
    length: float = eqx.field(static=True)
    order: HermiteOrder = eqx.field(static=True)
    left_order: int = eqx.field(static=True)
    right_order: int = eqx.field(static=True)
    all_jets: tuple[tuple[EndpointSide, int], ...] = eqx.field(static=True)
    unknown_jets: tuple[tuple[EndpointSide, int], ...] = eqx.field(static=True)
    prescribed_jets: tuple[tuple[EndpointSide, int], ...] = eqx.field(static=True)
    prescribed_indices: tuple[int, ...] = eqx.field(static=True)
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        a: float = 0.0,
        b: float = 1.0,
        /,
        *,
        order: HermiteOrder = 2,
        left_order: int | None = None,
        right_order: int | None = None,
        unknown_jets: Sequence[tuple[EndpointSide, int]] = (),
        lift_id: str | None = None,
    ) -> None:
        a_val = finite_real_scalar(a, "a")
        b_val = finite_real_scalar(b, "b")
        if b_val <= a_val:
            raise ValueError(
                f"EndpointHermiteLift requires b > a; got [{a_val}, {b_val}]."
            )
        length_val = b_val - a_val
        order_val, p_a, p_b = _resolve_hermite_orders(order, left_order, right_order)

        all_jets: tuple[tuple[EndpointSide, int], ...] = tuple(
            ("left", q) for q in range(p_a)
        ) + tuple(("right", q) for q in range(p_b))
        unk_jets = _validate_unknown_jets(unknown_jets, all_jets)
        jet_to_col = {jet: idx for idx, jet in enumerate(all_jets)}
        unk_set = set(unk_jets)
        pres_jets = tuple(jet for jet in all_jets if jet not in unk_set)
        pres_idx = tuple(jet_to_col[jet] for jet in pres_jets)
        unk_idx = [jet_to_col[jet] for jet in unk_jets]

        all_coeffs = _build_hermite_polynomial_coeffs(p_a, p_b, length_val)
        unknown_coeffs = (
            all_coeffs[:, jnp.asarray(unk_idx, dtype=jnp.int32)]
            if unk_idx
            else jnp.zeros((p_a + p_b, 0), dtype=jnp.float64)
        )
        gate_vanish = min(p for p in (p_a, p_b) if p > 0)
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "endpoint-hermite-lift",
                    "a": a_val,
                    "b": b_val,
                    "order": order_val,
                    "left_order": p_a,
                    "right_order": p_b,
                    "unknown_jets": unk_jets,
                }
            )
        )
        self.all_coeffs = all_coeffs
        self.unknown_coeffs = unknown_coeffs
        self.a = a_val
        self.b = b_val
        self.length = length_val
        self.order = order_val
        self.left_order = p_a
        self.right_order = p_b
        self.all_jets = all_jets
        self.unknown_jets = unk_jets
        self.prescribed_jets = pres_jets
        self.prescribed_indices = pres_idx
        self.spatial_dim = 1
        self.num_unknowns = len(unk_jets)
        self.gate_vanishing_order = gate_vanish
        self.lift_id = resolved_id

    def _tau(self, coords: Array, /) -> Array:
        dtype = coords.dtype
        s = (coords[..., 0] - jnp.asarray(self.a, dtype=dtype)) / jnp.asarray(
            self.length, dtype=dtype
        )
        return jnp.asarray(2.0, dtype=dtype) * s - jnp.asarray(1.0, dtype=dtype)

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, 1)
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        particular_fn = boundary_data.get("particular_fn")
        if particular_fn is not None:
            jet_keys = [
                f"{side}_{q}"
                for side, q in self.all_jets
                if boundary_data.get(f"{side}_{q}") is not None
            ]
            if jet_keys:
                raise ValueError(
                    "EndpointHermiteLift received both particular_fn and explicit jet keys: "
                    f"{jet_keys}."
                )
            if not callable(particular_fn):
                raise TypeError("boundary_data['particular_fn'] must be callable.")
            return jnp.asarray(particular_fn(coords_arr), dtype=dtype)
        if not self.prescribed_jets:
            return jnp.zeros(point_shape, dtype=dtype)

        tau = self._tau(coords_arr)
        pres_cols = self.all_coeffs[
            :, jnp.asarray(self.prescribed_indices, dtype=jnp.int32)
        ]
        basis_pres = _eval_tau_polynomial_deriv(tau, pres_cols, self.length, 0)
        values: list[Array] = []
        batch_shapes: list[tuple[int, ...]] = []
        for side, q in self.prescribed_jets:
            raw = boundary_data.get(f"{side}_{q}")
            val = (
                jnp.asarray(0.0, dtype=dtype)
                if raw is None
                else jnp.asarray(raw, dtype=dtype)
            )
            values.append(val)
            batch_shapes.append(val.shape)
        out_batch = jnp.broadcast_shapes(*batch_shapes) if batch_shapes else ()
        aligned = [
            jnp.broadcast_to(
                v.reshape((1,) * (len(out_batch) - v.ndim) + v.shape), out_batch
            )
            for v in values
        ]
        coeff_vec = jnp.stack(aligned, axis=-1)
        flat_pres = basis_pres.reshape((-1, len(self.prescribed_jets)))
        if not out_batch:
            return contract("pj,j->p", flat_pres, coeff_vec).reshape(point_shape)
        flat_coeff = coeff_vec.reshape((-1, len(self.prescribed_jets)))
        return contract("bj,pj->bp", flat_coeff, flat_pres).reshape(
            (*out_batch, *point_shape)
        )

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 1)
        if self.num_unknowns == 0:
            return jnp.zeros((*coords_arr.shape[:-1], 0), dtype=coords_arr.dtype)
        tau = self._tau(coords_arr)
        return _eval_tau_polynomial_deriv(tau, self.unknown_coeffs, self.length, 0)

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, 1)
        dtype = coords_arr.dtype
        inv_l = jnp.asarray(1.0 / self.length, dtype=dtype)
        left_s = (coords_arr[..., 0] - jnp.asarray(self.a, dtype=dtype)) * inv_l
        right_s = (jnp.asarray(self.b, dtype=dtype) - coords_arr[..., 0]) * inv_l
        val = jnp.ones_like(left_s)
        for _ in range(self.left_order):
            val = val * left_s
        for _ in range(self.right_order):
            val = val * right_s
        return val

    def basis_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr = _validate_coords_and_normals(coords, normals, 1)
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return frozendict(
                {kind: jnp.zeros((*point_shape, 0), dtype=dtype) for kind in kinds}
            )
        tau = self._tau(coords_arr)
        n0 = normals_arr[..., 0:1]
        cache: dict[int, Array] = {}

        def _deriv(q: int, /) -> Array:
            if q not in cache:
                cache[q] = _eval_tau_polynomial_deriv(
                    tau, self.unknown_coeffs, self.length, q
                )
            return cache[q]

        result: dict[str, Array] = {}
        for kind in kinds:
            match kind:
                case "dirichlet":
                    result[kind] = _deriv(0)
                case "neumann":
                    result[kind] = n0 * _deriv(1)
                case "laplacian" | "derivative_2":
                    result[kind] = _deriv(2)
                case "normal_laplacian":
                    result[kind] = n0 * _deriv(3)
                case "derivative_1":
                    result[kind] = _deriv(1)
                case "derivative_3":
                    result[kind] = _deriv(3)
                case _:
                    assert_never(kind)
        return frozendict(result)


# ---------------------------------------------------------------------------
# 5. CauchyTraceLift
# ---------------------------------------------------------------------------


def _eval_cauchy_field(
    spec: _FieldSpec,
    coords: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    point_shape = coords.shape[:-1]
    if spec is None:
        return jnp.zeros(point_shape, dtype=dtype)
    if callable(spec):
        val = jnp.asarray(spec(coords), dtype=dtype)
        if val.ndim == 0 and len(point_shape) > 0:
            return jnp.broadcast_to(val, point_shape)
        return val
    arr = jnp.asarray(spec, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, point_shape)
    return jnp.broadcast_to(
        arr.reshape((*arr.shape, *(1 for _ in range(len(point_shape))))),
        (*arr.shape, *point_shape),
    )


@runtime_checkable
class _BoundMethodLike(Protocol):
    __self__: Any
    __func__: Any


def _callable_identity(fn: Callable[..., Any], /) -> str:
    if isinstance(fn, AbstractAffineTraceLift):
        return f"lift:{fn.lift_id}"
    if isinstance(fn, FunctionType):
        return f"{fn.__module__}.{fn.__qualname__}"
    if isinstance(fn, (MethodType, _BoundMethodLike)) and isinstance(
        fn.__func__, FunctionType
    ):
        owner_obj = fn.__self__
        if isinstance(owner_obj, AbstractAffineTraceLift):
            return f"lift:{owner_obj.lift_id}.{fn.__func__.__name__}"
        owner = type(owner_obj)
        return f"{owner.__module__}.{owner.__qualname__}.{fn.__func__.__qualname__}"
    owner = type(fn)
    return f"{owner.__module__}.{owner.__qualname__}"


@final
class CauchyTraceLift(AbstractAffineTraceLift):
    """Smooth Cauchy (Dirichlet + Neumann) trace lift using a unit-jet factor ``ψ(x)``.

    Requires ``ψ|_{∂Ω} = 0`` and ``∂_n ψ|_{∂Ω} = 1`` (for example
    ``ψ(x) = (‖x - c‖^2 - R^2) / (2 R)`` on a ball or ``geometry.boundary_ansatz_factor``).
    With ``compensate_dirichlet_normal_derivative=True`` (the default), the lift uses
    ``ν(x) = ∇ψ(x)`` so ``u|_{∂Ω} = g_0 + ∑ z_j^D ℓ_j^D`` and
    ``∂_n u|_{∂Ω} = w_0 + ∑ z_k^N ℓ_k^N`` decouple identically.
    """

    __strict_contract__ = True

    psi_fn: Callable[[Array], Array]
    dirichlet_basis_fn: Callable[[Array], Array] | None
    neumann_basis_fn: Callable[[Array], Array] | None
    num_dirichlet_unknowns: int = eqx.field(static=True)
    num_neumann_unknowns: int = eqx.field(static=True)
    compensate_dirichlet_normal_derivative: bool = eqx.field(static=True)
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spatial_dim: int,
        psi_fn: Callable[[Array], Array],
        /,
        *,
        dirichlet_basis_fn: Callable[[Array], Array] | None = None,
        num_dirichlet_unknowns: int = 0,
        neumann_basis_fn: Callable[[Array], Array] | None = None,
        num_neumann_unknowns: int = 0,
        compensate_dirichlet_normal_derivative: bool = True,
        lift_id: str | None = None,
    ) -> None:
        dim_val = positive_integer(spatial_dim, "spatial_dim")
        m_d = nonnegative_integer(num_dirichlet_unknowns, "num_dirichlet_unknowns")
        m_n = nonnegative_integer(num_neumann_unknowns, "num_neumann_unknowns")
        if m_d > 0 and dirichlet_basis_fn is None:
            raise ValueError(
                "dirichlet_basis_fn is required when num_dirichlet_unknowns > 0."
            )
        if m_n > 0 and neumann_basis_fn is None:
            raise ValueError(
                "neumann_basis_fn is required when num_neumann_unknowns > 0."
            )
        if not isinstance(compensate_dirichlet_normal_derivative, bool):
            raise TypeError("compensate_dirichlet_normal_derivative must be a bool.")
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "cauchy-trace-lift",
                    "spatial_dim": dim_val,
                    "num_dirichlet_unknowns": m_d,
                    "num_neumann_unknowns": m_n,
                    "compensate": compensate_dirichlet_normal_derivative,
                    "psi_identity": _callable_identity(psi_fn),
                    "dirichlet_basis_identity": (
                        None
                        if dirichlet_basis_fn is None
                        else _callable_identity(dirichlet_basis_fn)
                    ),
                    "neumann_basis_identity": (
                        None
                        if neumann_basis_fn is None
                        else _callable_identity(neumann_basis_fn)
                    ),
                }
            )
        )
        self.psi_fn = psi_fn
        self.dirichlet_basis_fn = dirichlet_basis_fn
        self.neumann_basis_fn = neumann_basis_fn
        self.num_dirichlet_unknowns = m_d
        self.num_neumann_unknowns = m_n
        self.compensate_dirichlet_normal_derivative = (
            compensate_dirichlet_normal_derivative
        )
        self.spatial_dim = dim_val
        self.num_unknowns = m_d + m_n
        self.gate_vanishing_order = 2
        self.lift_id = resolved_id

    def _psi_and_normal_ext(self, coords: Array, /) -> tuple[Array, Array]:
        point_shape = coords.shape[:-1]
        flat = coords.reshape((-1, self.spatial_dim))

        def _psi_one(point: Array, /) -> Array:
            return jnp.asarray(self.psi_fn(point), dtype=point.dtype).reshape(())

        psi_vals, nu_vals = jax.vmap(jax.value_and_grad(_psi_one))(flat)
        return (
            psi_vals.reshape(point_shape),
            nu_vals.reshape((*point_shape, self.spatial_dim)),
        )

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        g_spec = boundary_data.get("dirichlet_fn")
        w_spec = boundary_data.get("neumann_fn")

        g0 = _eval_cauchy_field(g_spec, coords_arr, dtype)
        w0 = _eval_cauchy_field(w_spec, coords_arr, dtype)
        if not self.compensate_dirichlet_normal_derivative or not callable(g_spec):
            psi = jnp.asarray(self.psi_fn(coords_arr), dtype=dtype)
            psi_al, w0_al = _align_leading_batch(psi, w0, point_shape)
            g0_al, pw_al = _align_leading_batch(g0, psi_al * w0_al, point_shape)
            return g0_al + pw_al

        psi, nu = self._psi_and_normal_ext(coords_arr)
        flat_x = coords_arr.reshape((-1, self.spatial_dim))
        flat_nu = nu.reshape((-1, self.spatial_dim))

        def _dg_dnu_one(point: Array, tangent: Array, /) -> Array:
            def _g_one(x: Array, /) -> Array:
                return _eval_cauchy_field(g_spec, x, dtype)

            return jax.jvp(_g_one, (point,), (tangent,))[1]

        dg_flat = jax.vmap(_dg_dnu_one)(flat_x, flat_nu)
        if dg_flat.ndim == 1:
            dg_dnu = dg_flat.reshape(point_shape)
        else:
            batch_shape = dg_flat.shape[1:]
            dg_dnu = jnp.moveaxis(dg_flat, 0, -1).reshape((*batch_shape, *point_shape))

        w0_al, dg_al = _align_leading_batch(w0, dg_dnu, point_shape)
        w_comp = w0_al - dg_al
        psi_al, w_comp_al = _align_leading_batch(psi, w_comp, point_shape)
        g0_al, corr_al = _align_leading_batch(g0, psi_al * w_comp_al, point_shape)
        return g0_al + corr_al

    def _eval_dirichlet_basis_block(
        self,
        coords_arr: Array,
        /,
    ) -> tuple[Array, Array | None]:
        d_fn = self.dirichlet_basis_fn
        if d_fn is None:
            raise RuntimeError("dirichlet_basis_fn unexpectedly missing.")
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        expected_d = (*point_shape, self.num_dirichlet_unknowns)
        if not self.compensate_dirichlet_normal_derivative:
            l_d = jnp.asarray(d_fn(coords_arr), dtype=dtype)
            if l_d.shape != expected_d:
                raise ValueError(
                    f"dirichlet_basis_fn must return shape {expected_d}; got {l_d.shape}."
                )
            return l_d, None

        psi_val, nu = self._psi_and_normal_ext(coords_arr)
        flat_x = coords_arr.reshape((-1, self.spatial_dim))
        flat_nu = nu.reshape((-1, self.spatial_dim))

        def _d_one(x: Array, /) -> Array:
            out = jnp.asarray(d_fn(x), dtype=dtype)
            if out.shape != (self.num_dirichlet_unknowns,):
                raise ValueError(
                    f"dirichlet_basis_fn must return shape {expected_d}; "
                    f"got {(*point_shape, *out.shape)}."
                )
            return out

        def _d_comp_one(point: Array, tangent: Array, /) -> tuple[Array, Array]:
            return jax.jvp(_d_one, (point,), (tangent,))

        val_flat, deriv_flat = jax.vmap(_d_comp_one)(flat_x, flat_nu)
        l_d = val_flat.reshape(expected_d)
        dl_d = deriv_flat.reshape(expected_d)
        return l_d - psi_val[..., None] * dl_d, psi_val

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        if self.num_unknowns == 0:
            return jnp.zeros((*point_shape, 0), dtype=dtype)

        blocks: list[Array] = []
        psi_cached: Array | None = None
        if self.num_dirichlet_unknowns > 0:
            d_block, psi_cached = self._eval_dirichlet_basis_block(coords_arr)
            blocks.append(d_block)

        if self.num_neumann_unknowns > 0:
            n_fn = self.neumann_basis_fn
            if n_fn is None:
                raise RuntimeError("neumann_basis_fn unexpectedly missing.")
            expected_n = (*point_shape, self.num_neumann_unknowns)
            l_n = jnp.asarray(n_fn(coords_arr), dtype=dtype)
            if l_n.shape != expected_n:
                raise ValueError(
                    f"neumann_basis_fn must return shape {expected_n}; got {l_n.shape}."
                )
            psi_val = (
                psi_cached
                if psi_cached is not None
                else jnp.asarray(self.psi_fn(coords_arr), dtype=dtype)
            )
            blocks.append(psi_val[..., None] * l_n)

        return jnp.concatenate(blocks, axis=-1)

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        psi = jnp.asarray(self.psi_fn(coords_arr), dtype=coords_arr.dtype)
        return psi * psi


__all__ = [
    "AbstractAffineTraceLift",
    "CauchyTraceLift",
    "CoonsEdge",
    "CoonsEdgeBasisKind",
    "CornerCompatibilityReport",
    "EndpointHermiteLift",
    "EndpointSide",
    "GateOrder",
    "HarmonicBallLift",
    "HarmonicDiskLift",
    "HermiteOrder",
    "PointDim",
    "SpatialDim",
    "TraceKind",
    "TransfiniteCoonsLift",
    "UnknownDim",
]
