#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Space-time incremental affine trace lift composing spatial lifts with Legendre time modes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._validation import canonical_identifier, finite_real_scalar, positive_integer
from ..typing import checked, Dim, Identifier, Size
from ._affine_trace_lift import (
    _align_leading_batch,
    _FieldSpec,
    _legendre_jet_tau,
    _parse_trace_kinds,
    _validate_coords,
    _validate_coords_and_normals,
    AbstractAffineTraceLift,
    SpatialDim,
    TraceKind,
    UnknownDim,
)


class TimeModeDim(Dim, minimum=1):
    """Number of shifted Legendre temporal trace modes."""


def _temporal_legendre_jet(
    t: Array,
    t0: float,
    duration: float,
    num_time_modes: int,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Return ``(ψ, ψ', ψ'', ψ''')`` with respect to ``t`` for ``ψ_p(t) = s P_{p-1}(2s - 1)``."""
    dtype = t.dtype
    inv_dt = jnp.asarray(1.0 / duration, dtype=dtype)
    s = (t - jnp.asarray(t0, dtype=dtype)) * inv_dt
    two = jnp.asarray(2.0, dtype=dtype)
    tau = two * s - jnp.asarray(1.0, dtype=dtype)
    p0, p1, p2, p3 = _legendre_jet_tau(tau, num_time_modes)

    s_col = s[..., None]
    inv_dt2 = inv_dt * inv_dt
    inv_dt3 = inv_dt2 * inv_dt
    four = jnp.asarray(4.0, dtype=dtype)
    eight = jnp.asarray(8.0, dtype=dtype)
    twelve = jnp.asarray(12.0, dtype=dtype)

    psi0 = s_col * p0
    psi1 = inv_dt * (p0 + two * s_col * p1)
    psi2 = inv_dt2 * (four * p1 + four * s_col * p2)
    psi3 = inv_dt3 * (twelve * p2 + eight * s_col * p3)
    return psi0, psi1, psi2, psi3


def _validate_time_array(t: ArrayLike, /) -> Array:
    t_arr = jnp.asarray(t)
    if not jnp.issubdtype(t_arr.dtype, jnp.floating):
        raise TypeError(f"t must have a floating dtype; got {t_arr.dtype}.")
    return t_arr


def _eval_initial_spec(
    spec: _FieldSpec,
    x: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    point_shape = x.shape[:-1]
    if spec is None:
        return jnp.zeros(point_shape, dtype=dtype)
    if callable(spec):
        val = jnp.asarray(spec(x), dtype=dtype)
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


def _kron_last_axes(spatial: Array, temporal: Array, /) -> Array:
    point_shape = spatial.shape[:-1]
    m_space = spatial.shape[-1]
    p_time = temporal.shape[-1]
    return (spatial[..., :, None] * temporal[..., None, :]).reshape(
        (*point_shape, m_space * p_time)
    )


def _required_spatial_traces(kinds: tuple[TraceKind, ...], /) -> tuple[TraceKind, ...]:
    needed: set[TraceKind] = {"dirichlet"}
    for kind in kinds:
        match kind:
            case "dirichlet":
                pass
            case "neumann" | "derivative_1":
                needed.add("neumann")
            case "laplacian":
                needed.add("laplacian")
            case "normal_laplacian":
                needed.update(("neumann", "laplacian", "normal_laplacian"))
            case "derivative_2":
                needed.update(("neumann", "derivative_2"))
            case "derivative_3":
                needed.update(("neumann", "derivative_2", "derivative_3"))
            case _:
                assert_never(kind)
    return tuple(sorted(needed))


def _spatial_directional_deriv(
    sp: Mapping[str, Array],
    n_x: Array,
    space_dim: int,
    order: int,
    /,
) -> Array:
    """Return ``D_{n_x}^order ℓ`` from spatial traces (accounting for 1D ``∂_x^k``)."""
    if order == 1:
        return sp["neumann"]
    if order == 2:
        if space_dim == 1:
            nx0 = n_x[..., 0:1]
            return (nx0 * nx0) * sp["derivative_2"]
        return sp["derivative_2"]
    if space_dim == 1:
        nx0 = n_x[..., 0:1]
        return (nx0 * nx0 * nx0) * sp["derivative_3"]
    return sp["derivative_3"]


def _combine_spacetime_trace(
    kind: TraceKind,
    sp: Mapping[str, Array],
    n_x: Array,
    n_t: Array,
    space_dim: int,
    psi_jet: tuple[Array, Array, Array, Array],
    /,
) -> Array:
    psi0, psi1, psi2, psi3 = psi_jet
    d0_x = sp["dirichlet"]
    dtype = d0_x.dtype
    nt1_psi1 = n_t * psi1
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    match kind:
        case "dirichlet":
            return _kron_last_axes(d0_x, psi0)
        case "neumann" | "derivative_1":
            d1_x = _spatial_directional_deriv(sp, n_x, space_dim, 1)
            return _kron_last_axes(d1_x, psi0) + _kron_last_axes(d0_x, nt1_psi1)
        case "laplacian":
            return _kron_last_axes(sp["laplacian"], psi0) + _kron_last_axes(d0_x, psi2)
        case "normal_laplacian":
            d1_x = _spatial_directional_deriv(sp, n_x, space_dim, 1)
            return (
                _kron_last_axes(sp["normal_laplacian"], psi0)
                + _kron_last_axes(sp["laplacian"], nt1_psi1)
                + _kron_last_axes(d1_x, psi2)
                + _kron_last_axes(d0_x, n_t * psi3)
            )
        case "derivative_2":
            d1_x = _spatial_directional_deriv(sp, n_x, space_dim, 1)
            d2_x = _spatial_directional_deriv(sp, n_x, space_dim, 2)
            return (
                _kron_last_axes(d2_x, psi0)
                + two * _kron_last_axes(d1_x, nt1_psi1)
                + _kron_last_axes(d0_x, (n_t * n_t) * psi2)
            )
        case "derivative_3":
            d1_x = _spatial_directional_deriv(sp, n_x, space_dim, 1)
            d2_x = _spatial_directional_deriv(sp, n_x, space_dim, 2)
            d3_x = _spatial_directional_deriv(sp, n_x, space_dim, 3)
            return (
                _kron_last_axes(d3_x, psi0)
                + three * _kron_last_axes(d2_x, nt1_psi1)
                + three * _kron_last_axes(d1_x, (n_t * n_t) * psi2)
                + _kron_last_axes(d0_x, (n_t * n_t * n_t) * psi3)
            )
        case _:
            assert_never(kind)


@final
class SpaceTimeIncrementalLift(AbstractAffineTraceLift):
    """Incremental space-time lift composing any spatial lift with shifted Legendre time modes.

    Coordinates have shape ``(..., space_dim + 1)`` with time in the trailing entry
    ``t = coords[..., -1]`` and space in ``x = coords[..., :-1]``.

    - Temporal coordinate ``s(t) = (t - t0) / (t1 - t0) ∈ [0, 1]``
    - Temporal gate ``β_t(t) = s(t)`` (vanishes identically at ``t = t0``)
    - Temporal basis ``ψ_p(t) = s(t) P_{p-1}(2 s(t) - 1)`` for ``p = 1..P_t``
    - Unknown basis ``ℓ_{(j, p)}(x, t) = ℓ_j(x) ψ_p(t)`` (``m = m_space * P_t``)
    - Gate ``β(x, t) = β_x(x) β_t(t)``
    - Particular lift ``L_0(d)(x, t) = u_0(x) + ΔL_0(d)(x, t)`` with ``ΔL_0(x, t0) = 0``
    """

    __strict_contract__ = True

    spatial_lift: AbstractAffineTraceLift
    t0: float = eqx.field(static=True)
    t1: float = eqx.field(static=True)
    duration: float = eqx.field(static=True)
    num_time_modes: Size[TimeModeDim] = eqx.field(static=True)
    space_dim: int = eqx.field(static=True)
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spatial_lift: AbstractAffineTraceLift,
        /,
        *,
        t0: float = 0.0,
        t1: float = 1.0,
        num_time_modes: int = 4,
        lift_id: str | None = None,
    ) -> None:
        t0_val = finite_real_scalar(t0, "t0")
        t1_val = finite_real_scalar(t1, "t1")
        if t1_val <= t0_val:
            raise ValueError(
                f"SpaceTimeIncrementalLift requires t1 > t0; got [{t0_val}, {t1_val}]."
            )
        p_t = positive_integer(num_time_modes, "num_time_modes")
        duration_val = t1_val - t0_val
        space_dim_val = spatial_lift.spatial_dim
        m_total = spatial_lift.num_unknowns * p_t
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "spacetime-incremental-lift",
                    "spatial_lift_id": spatial_lift.lift_id,
                    "t0": t0_val,
                    "t1": t1_val,
                    "num_time_modes": p_t,
                }
            )
        )
        self.spatial_lift = spatial_lift
        self.t0 = t0_val
        self.t1 = t1_val
        self.duration = duration_val
        self.num_time_modes = p_t
        self.space_dim = space_dim_val
        self.spatial_dim = space_dim_val + 1
        self.num_unknowns = m_total
        self.gate_vanishing_order = 1
        self.lift_id = resolved_id

    def temporal_coord(self, t: ArrayLike, /) -> Array:
        """Normalized temporal coordinate ``s(t) = (t - t0) / (t1 - t0)``."""
        t_arr = _validate_time_array(t)
        dtype = t_arr.dtype
        return (t_arr - jnp.asarray(self.t0, dtype=dtype)) / jnp.asarray(
            self.duration, dtype=dtype
        )

    def temporal_gate(self, t: ArrayLike, /) -> Array:
        """Temporal gate ``β_t(t) = s(t)``, vanishing identically at ``t = t0``."""
        return self.temporal_coord(t)

    def temporal_basis(self, t: ArrayLike, /) -> Array:
        """Evaluate ``ψ_p(t) = s(t) P_{p-1}(2 s(t) - 1)`` for ``p = 1..P_t``."""
        t_arr = _validate_time_array(t)
        psi0, _, _, _ = _temporal_legendre_jet(
            t_arr, self.t0, self.duration, self.num_time_modes
        )
        return psi0

    def _evaluate_increment(
        self,
        coords: Array,
        x: Array,
        t: Array,
        boundary_data: Mapping[str, Any],
        has_initial: bool,
        /,
    ) -> tuple[Array, bool]:
        dtype = coords.dtype
        point_shape = coords.shape[:-1]
        inc_keys = [
            key
            for key in (
                "boundary_data_fn",
                "delta_particular_fn",
                "spatial_boundary_data",
                "particular_fn",
            )
            if key in boundary_data and boundary_data[key] is not None
        ]
        if len(inc_keys) > 1:
            raise ValueError(
                "SpaceTimeIncrementalLift received conflicting boundary_data keys: "
                f"{inc_keys}."
            )
        if not inc_keys:
            return jnp.zeros(point_shape, dtype=dtype), False

        key = inc_keys[0]
        if key == "spatial_boundary_data":
            sp_data = boundary_data[key]
            if not isinstance(sp_data, Mapping):
                raise TypeError(
                    "boundary_data['spatial_boundary_data'] must be a Mapping."
                )
            sp_val = self.spatial_lift.particular(x, sp_data)
            s_t = self.temporal_coord(t)
            s_al, sp_al = _align_leading_batch(s_t, sp_val, point_shape)
            return s_al * sp_al, False

        if key == "boundary_data_fn":
            fn = boundary_data[key]
            if not callable(fn):
                raise TypeError("boundary_data['boundary_data_fn'] must be callable.")
            t0_val = jnp.asarray(self.t0, dtype=dtype)
            base_t0 = self.spatial_lift.particular(x, fn(t0_val))
            flat_x = x.reshape((-1, self.space_dim))
            flat_t = t.reshape((-1,))

            def _eval_one(xi: Array, ti: Array, /) -> Array:
                return self.spatial_lift.particular(xi, fn(ti))

            raw = jax.vmap(_eval_one)(flat_x, flat_t)
            if raw.ndim == 1:
                current = raw.reshape(point_shape)
            else:
                batch_shape = raw.shape[1:]
                current = jnp.moveaxis(raw, 0, -1).reshape((*batch_shape, *point_shape))
            curr_al, base_al = _align_leading_batch(current, base_t0, point_shape)
            return curr_al - base_al, False

        fn = boundary_data[key]
        if not callable(fn):
            raise TypeError(f"boundary_data[{key!r}] must be callable.")
        val = jnp.asarray(fn(coords), dtype=dtype)
        if key == "particular_fn" and not has_initial:
            return val, True
        t0_col = jnp.full((*point_shape, 1), self.t0, dtype=dtype)
        coords_t0 = jnp.concatenate((x, t0_col), axis=-1)
        val_t0 = jnp.asarray(fn(coords_t0), dtype=dtype)
        v_al, v0_al = _align_leading_batch(val, val_t0, point_shape)
        return v_al - v0_al, False

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        x = coords_arr[..., :-1]
        t = coords_arr[..., -1]

        initial_spec = boundary_data.get("initial_fn")
        has_initial = initial_spec is not None
        delta, replaces_total = self._evaluate_increment(
            coords_arr, x, t, boundary_data, has_initial
        )
        if replaces_total:
            return delta
        u0 = _eval_initial_spec(initial_spec, x, dtype)
        u0_al, delta_al = _align_leading_batch(u0, delta, point_shape)
        return u0_al + delta_al

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return jnp.zeros((*point_shape, 0), dtype=dtype)
        x = coords_arr[..., :-1]
        t = coords_arr[..., -1]
        l_space = self.spatial_lift.basis(x)
        psi_t = self.temporal_basis(t)
        return _kron_last_axes(l_space, psi_t)

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        x = coords_arr[..., :-1]
        t = coords_arr[..., -1]
        return self.spatial_lift.gate(x) * self.temporal_gate(t)

    def basis_traces(
        self,
        coords: Array,
        normals: Array,
        trace_kinds: Sequence[str],
        /,
    ) -> frozendict[str, Array]:
        coords_arr, normals_arr = _validate_coords_and_normals(
            coords, normals, self.spatial_dim
        )
        kinds = _parse_trace_kinds(trace_kinds)
        if not kinds:
            return frozendict()
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return frozendict(
                {kind: jnp.zeros((*point_shape, 0), dtype=dtype) for kind in kinds}
            )
        x = coords_arr[..., :-1]
        t = coords_arr[..., -1]
        n_x = normals_arr[..., :-1]
        n_t = normals_arr[..., -1:]

        psi_jet = _temporal_legendre_jet(t, self.t0, self.duration, self.num_time_modes)
        sp_needed = _required_spatial_traces(kinds)
        sp = self.spatial_lift.basis_traces(x, n_x, sp_needed)
        result: dict[str, Array] = {
            kind: _combine_spacetime_trace(kind, sp, n_x, n_t, self.space_dim, psi_jet)
            for kind in kinds
        }
        return frozendict(result)


__all__ = [
    "SpaceTimeIncrementalLift",
    "TimeModeDim",
]
