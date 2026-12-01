#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Space-time Green identities for evolution PDEs on nested time horizons."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import final, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier, finite_real_scalar, integer
from ..typing import Bool, checked, Float64, Scalar
from ._green_identity import (
    _eval_batched_point_fn,
    _extract_ad_trace_for_label,
    _green_audit_defect_metrics,
    _GreenQuadrature,
    _promote_pair,
    _validate_normals,
    _validate_quadrature_arrays,
    AbstractGreenIdentity,
    NonlinearFluxIBP,
    TraceComponent,
)


def _spatial_slice(coords: ArrayLike, spatial_dim: int, name: str, /) -> Array:
    arr = jnp.asarray(coords, dtype=jnp.float64)
    if arr.ndim < 1 or arr.shape[-1] not in (spatial_dim, spatial_dim + 1):
        raise ValueError(
            f"{name} must have trailing dimension {spatial_dim} or {spatial_dim + 1}; "
            f"got shape {arr.shape}."
        )
    return arr[..., :spatial_dim]


def _validate_spacetime_coords(
    coords: ArrayLike,
    spatial_dim: int,
    name: str,
    /,
) -> Array:
    arr = jnp.asarray(coords, dtype=jnp.float64)
    if arr.ndim < 1 or arr.shape[-1] != spatial_dim + 1:
        raise ValueError(
            f"{name} must have trailing space-time dimension {spatial_dim + 1}; "
            f"got shape {arr.shape}."
        )
    return arr


def _expand_time_slice(
    spatial_array: Array,
    num_times: int,
    name: str,
    /,
) -> Array:
    if spatial_array.ndim == 2:
        return jnp.broadcast_to(
            spatial_array[None, :, :],
            (num_times, spatial_array.shape[0], spatial_array.shape[1]),
        )
    if spatial_array.ndim == 3 and spatial_array.shape[0] == num_times:
        return spatial_array
    raise ValueError(
        f"{name} must have shape (num_boundary, dim) or "
        f"({num_times}, num_boundary, dim); got {spatial_array.shape}."
    )


def _as_3d_test_values(
    values: Array,
    num_times: int,
    num_points: int,
    name: str,
    /,
) -> Array:
    if values.ndim == 2 and values.shape == (num_times, num_points):
        return values[:, :, None]
    if values.ndim == 3 and values.shape[:2] == (num_times, num_points):
        return values
    raise ValueError(
        f"{name} must have shape ({num_times}, {num_points}) or "
        f"({num_times}, {num_points}, num_tests); got {values.shape}."
    )


def _as_2d_spatial_test_values(values: Array, num_points: int, name: str, /) -> Array:
    if values.ndim == 1 and values.shape == (num_points,):
        return values[:, None]
    if values.ndim == 2 and values.shape[0] == num_points:
        return values
    raise ValueError(
        f"{name} must have shape ({num_points},) or ({num_points}, num_tests); "
        f"got {values.shape}."
    )


@final
class EvolutionGreenIdentity(AbstractGreenIdentity):
    """Space-time Green identity for ``d_t u + L_x u + N[u] = F`` on ``Omega x [t_0, t_1]``.

    Wraps a spatial `AbstractGreenIdentity` over nested time horizons
    ``t_0 < tau_1 < ... < tau_L = t_1`` and provides exact temporal, spatial,
    and optional conservative-flux boundary concomitants.
    """

    spatial_identity: AbstractGreenIdentity
    t_start: float = eqx.field(static=True)
    window_ends: tuple[float, ...] = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    cauchy_traces: tuple[TraceComponent, ...] = eqx.field(static=True)
    required_test_traces: tuple[str, ...] = eqx.field(static=True)
    identity_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spatial_identity: AbstractGreenIdentity,
        window_ends: Sequence[float],
        *,
        t_start: float = 0.0,
    ) -> None:
        if isinstance(spatial_identity, EvolutionGreenIdentity):
            raise ValueError(
                "EvolutionGreenIdentity cannot wrap another EvolutionGreenIdentity."
            )
        if isinstance(window_ends, (str, bytes)):
            raise TypeError("window_ends must be a sequence of finite real scalars.")
        t0 = finite_real_scalar(t_start, "t_start")
        ends = tuple(finite_real_scalar(value, "window_ends") for value in window_ends)
        if not ends:
            raise ValueError("EvolutionGreenIdentity requires at least one window end.")
        previous = t0
        for end in ends:
            if end <= previous:
                raise ValueError(
                    "EvolutionGreenIdentity requires strictly increasing horizons "
                    "t_start < window_ends[0] < ... < window_ends[-1]."
                )
            previous = end

        self.spatial_identity = spatial_identity
        self.t_start = t0
        self.window_ends = ends
        self.t_end = ends[-1]
        self.spatial_dim = spatial_identity.spatial_dim
        self.order = spatial_identity.order
        self.cauchy_traces = spatial_identity.cauchy_traces
        self.required_test_traces = spatial_identity.required_test_traces
        self.identity_id = canonical_fingerprint(
            {
                "kind": "evolution-green-identity",
                "spatial_identity_id": spatial_identity.identity_id,
                "t_start": t0,
                "window_ends": list(ends),
            }
        )

    @property
    def is_spacetime(self) -> bool:
        return True

    @property
    def has_conservative_flux(self) -> bool:
        return self.spatial_identity.has_conservative_flux

    def _extract_spacetime_traces(
        self,
        fn: Callable[[Array], Array],
        coords: ArrayLike,
        normals: ArrayLike,
        *,
        test_traces: bool,
    ) -> frozendict[str, Array]:
        xt = _validate_spacetime_coords(coords, self.spatial_dim, "coords")
        batch_shape = xt.shape[:-1]
        normals_arr = _validate_normals(normals, batch_shape, self.spatial_dim)
        d = self.spatial_dim
        spatial_id = self.spatial_identity

        def _at_point(point: Array, normal: Array) -> frozendict[str, Array]:
            x = point[:d]
            t = point[d]

            def _space_slice(x_vec: Array) -> Array:
                return fn(jnp.concatenate((x_vec, t[None]), axis=0))

            if test_traces:
                return spatial_id.extract_test_traces(_space_slice, x, normal)
            return spatial_id.extract_cauchy_traces(_space_slice, x, normal)

        if not batch_shape:
            return _at_point(xt, normals_arr)
        flat_xt = xt.reshape((-1, d + 1))
        flat_n = normals_arr.reshape((-1, d))
        raw = jax.vmap(_at_point)(flat_xt, flat_n)
        return frozendict(
            {
                label: value.reshape(batch_shape + value.shape[1:])
                for label, value in raw.items()
            }
        )

    @checked
    def extract_cauchy_traces(
        self,
        fn: Callable[[Array], Array],
        coords: ArrayLike,
        normals: ArrayLike,
        /,
    ) -> frozendict[str, Array]:
        """Extract spatial Cauchy traces of ``fn(x, t)`` at fixed ``t`` via ``spatial_identity``."""
        return self._extract_spacetime_traces(fn, coords, normals, test_traces=False)

    @checked
    def extract_test_traces(
        self,
        fn: Callable[[Array], Array],
        coords: ArrayLike,
        normals: ArrayLike,
        /,
    ) -> frozendict[str, Array]:
        """Extract spatial test traces of ``fn(x, t)`` at fixed ``t`` via ``spatial_identity``."""
        return self._extract_spacetime_traces(fn, coords, normals, test_traces=True)

    def concomitant_weights(
        self,
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> frozendict[str, Array]:
        spatial_coords = _spatial_slice(coords, self.spatial_dim, "coords")
        return self.spatial_identity.concomitant_weights(
            phi_traces, normals, spatial_coords
        )

    def temporal_boundary_concomitant(
        self,
        *,
        u_final: ArrayLike,
        phi_final: ArrayLike,
        u_initial: ArrayLike,
        phi_initial: ArrayLike,
        volume_weights: ArrayLike,
    ) -> Array:
        """Evaluate ``int_Omega [phi(x, tau) u(x, tau) - phi(x, t_0) u(x, t_0)] dx``."""
        weights = jnp.asarray(volume_weights, dtype=jnp.float64)
        if weights.ndim != 1 or weights.shape[0] == 0:
            raise ValueError("volume_weights must be a non-empty 1D array.")
        qv = weights.shape[0]
        u_f = jnp.asarray(u_final)
        u_0 = jnp.asarray(u_initial)
        if u_f.shape != (qv,) or u_0.shape != (qv,):
            raise ValueError(
                f"u_final and u_initial must have shape ({qv},); "
                f"got {u_f.shape} and {u_0.shape}."
            )
        phi_f = _as_2d_spatial_test_values(jnp.asarray(phi_final), qv, "phi_final")
        phi_0 = _as_2d_spatial_test_values(jnp.asarray(phi_initial), qv, "phi_initial")
        if phi_f.shape != phi_0.shape:
            raise ValueError(
                f"phi_final shape {phi_f.shape} must match phi_initial shape {phi_0.shape}."
            )
        dtype = jnp.result_type(
            weights.dtype, u_f.dtype, u_0.dtype, phi_f.dtype, phi_0.dtype
        )
        diff = (
            phi_f.astype(dtype) * u_f.astype(dtype)[:, None]
            - phi_0.astype(dtype) * u_0.astype(dtype)[:, None]
        )
        return ein.contract("q,qm->m", weights.astype(dtype), diff)

    def spatial_boundary_concomitant(
        self,
        *,
        u_traces: Mapping[str, Array],
        phi_traces: Mapping[str, Array],
        normals: ArrayLike,
        coords: ArrayLike,
        boundary_weights: ArrayLike,
        time_weights: ArrayLike,
    ) -> Array:
        """Evaluate ``int_{t_0}^{tau} int_{dOmega} J_x[u, phi] . n ds dt``."""
        t_weights = jnp.asarray(time_weights, dtype=jnp.float64)
        b_weights = jnp.asarray(boundary_weights, dtype=jnp.float64)
        if t_weights.ndim != 1 or t_weights.shape[0] == 0:
            raise ValueError("time_weights must be a non-empty 1D array.")
        if b_weights.ndim != 1 or b_weights.shape[0] == 0:
            raise ValueError("boundary_weights must be a non-empty 1D array.")
        qt = t_weights.shape[0]
        qb = b_weights.shape[0]

        normals_3d = _expand_time_slice(
            jnp.asarray(normals, dtype=jnp.float64), qt, "normals"
        )
        coords_3d = _expand_time_slice(
            _spatial_slice(coords, self.spatial_dim, "coords"), qt, "coords"
        )
        if normals_3d.shape != (qt, qb, self.spatial_dim):
            raise ValueError(
                f"normals must broadcast to ({qt}, {qb}, {self.spatial_dim}); "
                f"got {normals_3d.shape}."
            )
        if coords_3d.shape != (qt, qb, self.spatial_dim):
            raise ValueError(
                f"coords must broadcast to ({qt}, {qb}, {self.spatial_dim}); "
                f"got {coords_3d.shape}."
            )
        bilinear = self.spatial_identity.boundary_bilinear(
            u_traces, phi_traces, normals_3d, coords_3d
        )
        if bilinear.ndim == 2:
            bilinear = bilinear[:, :, None]
        dtype = jnp.result_type(t_weights.dtype, b_weights.dtype, bilinear.dtype)
        return ein.contract(
            "t,b,tbm->m",
            t_weights.astype(dtype),
            b_weights.astype(dtype),
            bilinear.astype(dtype),
        )

    def nonlinear_flux_ibp(
        self,
        *,
        u_boundary: Array,
        phi_boundary: Array,
        boundary_normals: Array,
        u_volume: Array,
        phi_grad_volume: Array,
    ) -> NonlinearFluxIBP | None:
        return self.spatial_identity.nonlinear_flux_ibp(
            u_boundary=u_boundary,
            phi_boundary=phi_boundary,
            boundary_normals=boundary_normals,
            u_volume=u_volume,
            phi_grad_volume=phi_grad_volume,
        )

    def nonlinear_flux_concomitant(
        self,
        *,
        u_boundary: ArrayLike,
        phi_boundary: ArrayLike,
        boundary_normals: ArrayLike,
        boundary_weights: ArrayLike,
        u_volume: ArrayLike,
        phi_grad_volume: ArrayLike,
        volume_weights: ArrayLike,
        time_weights: ArrayLike,
    ) -> Array | None:
        """Evaluate space-time conservative flux IBP integral when present."""
        t_weights = jnp.asarray(time_weights, dtype=jnp.float64)
        b_weights = jnp.asarray(boundary_weights, dtype=jnp.float64)
        v_weights = jnp.asarray(volume_weights, dtype=jnp.float64)
        if t_weights.ndim != 1 or t_weights.shape[0] == 0:
            raise ValueError("time_weights must be a non-empty 1D array.")
        if b_weights.ndim != 1 or b_weights.shape[0] == 0:
            raise ValueError("boundary_weights must be a non-empty 1D array.")
        if v_weights.ndim != 1 or v_weights.shape[0] == 0:
            raise ValueError("volume_weights must be a non-empty 1D array.")
        qt = t_weights.shape[0]
        normals_3d = _expand_time_slice(
            jnp.asarray(boundary_normals, dtype=jnp.float64), qt, "boundary_normals"
        )
        ibp = self.nonlinear_flux_ibp(
            u_boundary=jnp.asarray(u_boundary),
            phi_boundary=jnp.asarray(phi_boundary),
            boundary_normals=normals_3d,
            u_volume=jnp.asarray(u_volume),
            phi_grad_volume=jnp.asarray(phi_grad_volume),
        )
        if ibp is None:
            return None
        b_int = ibp.boundary_integrand
        v_int = ibp.volume_integrand
        if b_int.ndim == 2:
            b_int = b_int[:, :, None]
        if v_int.ndim == 2:
            v_int = v_int[:, :, None]
        dtype = jnp.result_type(
            t_weights.dtype, b_weights.dtype, v_weights.dtype, b_int.dtype, v_int.dtype
        )
        boundary_part = ein.contract(
            "t,b,tbm->m",
            t_weights.astype(dtype),
            b_weights.astype(dtype),
            b_int.astype(dtype),
        )
        volume_part = ein.contract(
            "t,q,tqm->m",
            t_weights.astype(dtype),
            v_weights.astype(dtype),
            v_int.astype(dtype),
        )
        return boundary_part + volume_part

    def _apply_spacetime_operator(
        self,
        fn: Callable[[Array], Array],
        coords: Array,
        *,
        adjoint: bool,
    ) -> Array:
        xt = _validate_spacetime_coords(coords, self.spatial_dim, "coords")
        d = self.spatial_dim
        spatial_id = self.spatial_identity

        def _point_op(point: Array) -> Array:
            x = point[:d]
            t = point[d]

            def _time_slice(t_scalar: Array) -> Array:
                return fn(jnp.concatenate((x, t_scalar[None]), axis=0))

            def _space_slice(x_vec: Array) -> Array:
                return fn(jnp.concatenate((x_vec, t[None]), axis=0))

            dt_val = jax.jacfwd(_time_slice)(t)
            if adjoint:
                spatial_val = spatial_id.apply_adjoint_operator(_space_slice, x)
                dt_term = -dt_val
            else:
                spatial_val = spatial_id.apply_linear_operator(_space_slice, x)
                dt_term = dt_val
            dt_term, spatial_val = _promote_pair(dt_term, spatial_val)
            return dt_term + spatial_val

        return _eval_batched_point_fn(_point_op, xt)

    @checked
    def apply_linear_operator(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        """Evaluate ``(d_t + L_x) u(x, t)`` at space-time ``coords``."""
        return self._apply_spacetime_operator(u_fn, coords, adjoint=False)

    @checked
    def apply_adjoint_operator(
        self,
        phi_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        """Evaluate ``(-d_t + L_x*) phi(x, t)`` at space-time ``coords``."""
        return self._apply_spacetime_operator(phi_fn, coords, adjoint=True)

    @checked
    def apply_conservative_flux_divergence(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array | None:
        xt = _validate_spacetime_coords(coords, self.spatial_dim, "coords")
        if not self.has_conservative_flux:
            return None
        d = self.spatial_dim
        spatial_id = self.spatial_identity

        def _point_flux_div(point: Array) -> Array:
            x = point[:d]
            t = point[d]

            def _space_slice(x_vec: Array) -> Array:
                return u_fn(jnp.concatenate((x_vec, t[None]), axis=0))

            result = spatial_id.apply_conservative_flux_divergence(_space_slice, x)
            if result is None:
                raise RuntimeError(
                    "Spatial conservative flux divergence unexpectedly None."
                )
            return result

        return _eval_batched_point_fn(_point_flux_div, xt)


@final
class EvolutionGreenIdentityCertificate(StrictModule, NonTrainableState):
    """Numerical verification certificate for one space-time Green identity."""

    __strict_contract__ = True

    identity_id: str = eqx.field(static=True)
    window_index: int = eqx.field(static=True)
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    defect: Float64[Scalar]
    relative_defect: Float64[Scalar]
    adjoint_residual_norm: Float64[Scalar]
    tolerance: float = eqx.field(static=True)
    certified: Bool[Scalar]
    certificate_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        identity_id: str,
        window_index: int,
        t_start: float,
        t_end: float,
        defect: Float64[Scalar],
        relative_defect: Float64[Scalar],
        adjoint_residual_norm: Float64[Scalar],
        tolerance: float,
        certified: Bool[Scalar],
        quadrature_fingerprint: str,
    ) -> None:
        ident = canonical_identifier(identity_id, "identity_id")
        quad_fp = canonical_identifier(quadrature_fingerprint, "quadrature_fingerprint")
        idx = integer(window_index, "window_index")
        t0 = finite_real_scalar(t_start, "t_start")
        t1 = finite_real_scalar(t_end, "t_end")
        tol = finite_real_scalar(tolerance, "tolerance")
        if t1 <= t0:
            raise ValueError("t_end must exceed t_start.")
        if tol < 0.0:
            raise ValueError("tolerance must be nonnegative.")
        self.identity_id = ident
        self.window_index = idx
        self.t_start = t0
        self.t_end = t1
        self.defect = defect
        self.relative_defect = relative_defect
        self.adjoint_residual_norm = adjoint_residual_norm
        self.tolerance = tol
        self.certified = certified
        self.certificate_id = canonical_fingerprint(
            {
                "kind": "evolution-green-identity-certificate",
                "identity_id": ident,
                "window_index": idx,
                "t_start": t0,
                "t_end": t1,
                "tolerance": tol,
                "quadrature_fingerprint": quad_fp,
            }
        )


def _spacetime_product_grid(space_coords: Array, time_nodes: Array, /) -> Array:
    qt = time_nodes.shape[0]
    qs = space_coords.shape[0]
    d = space_coords.shape[1]
    x_grid = jnp.broadcast_to(space_coords[None, :, :], (qt, qs, d))
    t_grid = jnp.broadcast_to(time_nodes[:, None, None], (qt, qs, 1))
    return jnp.concatenate((x_grid, t_grid), axis=-1)


def _spacetime_constant_time_coords(space_coords: Array, time_value: float, /) -> Array:
    qs = space_coords.shape[0]
    t_col = jnp.full((qs, 1), time_value, dtype=jnp.float64)
    return jnp.concatenate((space_coords, t_col), axis=-1)


def _extract_spacetime_boundary_traces(
    identity: AbstractGreenIdentity,
    fn: Callable[[Array], Array],
    boundary_coords: Array,
    boundary_normals: Array,
    time_nodes: Array,
    *,
    test_traces: bool,
) -> frozendict[str, Array]:
    def _at_time(t_scalar: Array) -> frozendict[str, Array]:
        def _slice(x_vec: Array) -> Array:
            return fn(jnp.concatenate((x_vec, t_scalar[None]), axis=0))

        if test_traces:
            return identity.extract_test_traces(_slice, boundary_coords, boundary_normals)
        return identity.extract_cauchy_traces(_slice, boundary_coords, boundary_normals)

    return jax.vmap(_at_time)(time_nodes)


def _extract_spacetime_spatial_grad(
    fn: Callable[[Array], Array],
    volume_coords: Array,
    time_nodes: Array,
) -> Array:
    zeros_n = jnp.zeros_like(volume_coords)

    def _at_time(t_scalar: Array) -> Array:
        def _slice(x_vec: Array) -> Array:
            return fn(jnp.concatenate((x_vec, t_scalar[None]), axis=0))

        grad_val = _extract_ad_trace_for_label(_slice, volume_coords, zeros_n, "grad_u")
        if grad_val.ndim == 2:
            return grad_val[:, :, None]
        return grad_val

    return jax.vmap(_at_time)(time_nodes)


def _resolve_window(
    identity: EvolutionGreenIdentity,
    window_index: int,
    /,
) -> tuple[int, float]:
    idx = integer(window_index, "window_index")
    count = len(identity.window_ends)
    resolved = idx + count if idx < 0 else idx
    if resolved < 0 or resolved >= count:
        raise ValueError(
            f"window_index {idx} is out of range for {count} evolution windows."
        )
    return resolved, identity.window_ends[resolved]


class _EvolutionQuadrature(NamedTuple):
    spatial: _GreenQuadrature
    t_nodes: Array
    t_weights: Array


def _validate_time_quadrature(
    time_nodes: ArrayLike,
    time_weights: ArrayLike,
    /,
) -> tuple[Array, Array]:
    t_nodes = jnp.asarray(time_nodes, dtype=jnp.float64)
    t_weights = jnp.asarray(time_weights, dtype=jnp.float64)
    if t_nodes.ndim != 1 or t_nodes.shape[0] == 0:
        raise ValueError("time_nodes must be a non-empty 1D array.")
    if t_weights.shape != t_nodes.shape:
        raise ValueError(
            f"time_weights shape {t_weights.shape} must match time_nodes shape {t_nodes.shape}."
        )
    return t_nodes, t_weights


def _evolution_linear_integrals(
    identity: EvolutionGreenIdentity,
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    quad: _EvolutionQuadrature,
    tau: float,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    frozendict[str, Array],
    frozendict[str, Array],
]:
    v_coords, v_weights, b_coords, b_normals, b_weights = quad.spatial
    t_nodes, t_weights = quad.t_nodes, quad.t_weights
    qt = t_nodes.shape[0]
    qv = v_coords.shape[0]

    vol_xt = _spacetime_product_grid(v_coords, t_nodes)
    u_vol = _eval_batched_point_fn(u_fn, vol_xt)
    if u_vol.shape != (qt, qv):
        raise ValueError(f"u_fn must return scalar values; got shape {u_vol.shape}.")
    phi_vol = _as_3d_test_values(_eval_batched_point_fn(phi_fn, vol_xt), qt, qv, "phi_fn")
    lu_vol = identity.apply_linear_operator(u_fn, vol_xt)
    lstar_phi_vol = _as_3d_test_values(
        identity.apply_adjoint_operator(phi_fn, vol_xt), qt, qv, "(-d_t + L_x*) phi"
    )
    lhs_dtype = jnp.result_type(
        t_weights.dtype,
        v_weights.dtype,
        phi_vol.dtype,
        lu_vol.dtype,
        u_vol.dtype,
        lstar_phi_vol.dtype,
    )
    vol_integrand = phi_vol.astype(lhs_dtype) * lu_vol.astype(lhs_dtype)[:, :, None] - (
        u_vol.astype(lhs_dtype)[:, :, None] * lstar_phi_vol.astype(lhs_dtype)
    )
    lhs = ein.contract(
        "t,q,tqm->m",
        t_weights.astype(lhs_dtype),
        v_weights.astype(lhs_dtype),
        vol_integrand,
    )

    xt_start = _spacetime_constant_time_coords(v_coords, identity.t_start)
    xt_end = _spacetime_constant_time_coords(v_coords, tau)
    rhs_temporal = identity.temporal_boundary_concomitant(
        u_final=_eval_batched_point_fn(u_fn, xt_end),
        phi_final=_eval_batched_point_fn(phi_fn, xt_end),
        u_initial=_eval_batched_point_fn(u_fn, xt_start),
        phi_initial=_eval_batched_point_fn(phi_fn, xt_start),
        volume_weights=v_weights,
    )
    u_traces = _extract_spacetime_boundary_traces(
        identity.spatial_identity, u_fn, b_coords, b_normals, t_nodes, test_traces=False
    )
    phi_traces = _extract_spacetime_boundary_traces(
        identity.spatial_identity, phi_fn, b_coords, b_normals, t_nodes, test_traces=True
    )
    rhs_spatial = identity.spatial_boundary_concomitant(
        u_traces=u_traces,
        phi_traces=phi_traces,
        normals=b_normals,
        coords=b_coords,
        boundary_weights=b_weights,
        time_weights=t_weights,
    )
    rhs_temporal, rhs_spatial = _promote_pair(rhs_temporal, rhs_spatial)
    rhs = rhs_temporal + rhs_spatial
    return lhs, rhs, vol_xt, u_vol, phi_vol, lstar_phi_vol, u_traces, phi_traces


def _evolution_flux_integrals(
    identity: EvolutionGreenIdentity,
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    quad: _EvolutionQuadrature,
    vol_xt: Array,
    u_vol: Array,
    phi_vol: Array,
    u_traces: frozendict[str, Array],
    phi_traces: frozendict[str, Array],
    lhs: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array]:
    flux_div = identity.apply_conservative_flux_divergence(u_fn, vol_xt)
    if flux_div is None:
        return lhs, rhs
    v_coords, v_weights, _, b_normals, b_weights = quad.spatial
    t_nodes, t_weights = quad.t_nodes, quad.t_weights
    flux_lhs_dtype = jnp.result_type(
        lhs.dtype, t_weights.dtype, v_weights.dtype, phi_vol.dtype, flux_div.dtype
    )
    lhs_out = lhs.astype(flux_lhs_dtype) + ein.contract(
        "t,q,tqm->m",
        t_weights.astype(flux_lhs_dtype),
        v_weights.astype(flux_lhs_dtype),
        phi_vol.astype(flux_lhs_dtype) * flux_div.astype(flux_lhs_dtype)[:, :, None],
    )
    phi_grad_vol = _extract_spacetime_spatial_grad(phi_fn, v_coords, t_nodes)
    phi_b = phi_traces["u"]
    if phi_b.ndim == 2:
        phi_b = phi_b[:, :, None]
    rhs_flux = identity.nonlinear_flux_concomitant(
        u_boundary=u_traces["u"],
        phi_boundary=phi_b,
        boundary_normals=b_normals,
        boundary_weights=b_weights,
        u_volume=u_vol,
        phi_grad_volume=phi_grad_vol,
        volume_weights=v_weights,
        time_weights=t_weights,
    )
    if rhs_flux is None:
        raise RuntimeError(
            "Evolution identity reported conservative flux divergence without IBP terms."
        )
    rhs_p, rhs_flux_p = _promote_pair(rhs, rhs_flux)
    return lhs_out, rhs_p + rhs_flux_p


@checked
def audit_evolution_green_identity(
    identity: EvolutionGreenIdentity,
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    *,
    volume_coords: ArrayLike,
    volume_weights: ArrayLike,
    boundary_coords: ArrayLike,
    boundary_normals: ArrayLike,
    boundary_weights: ArrayLike,
    time_nodes: ArrayLike,
    time_weights: ArrayLike,
    window_index: int = -1,
    tolerance: float = 1e-10,
) -> EvolutionGreenIdentityCertificate:
    """Verify the space-time Green identity over ``Omega x [t_0, tau]``."""
    tol = finite_real_scalar(tolerance, "tolerance")
    if tol < 0.0:
        raise ValueError("tolerance must be nonnegative.")
    resolved_index, tau = _resolve_window(identity, window_index)

    spatial_quad = _GreenQuadrature(
        *_validate_quadrature_arrays(
            identity.spatial_dim,
            volume_coords,
            volume_weights,
            boundary_coords,
            boundary_normals,
            boundary_weights,
        )
    )
    t_nodes, t_weights = _validate_time_quadrature(time_nodes, time_weights)
    quad = _EvolutionQuadrature(spatial_quad, t_nodes, t_weights)

    lhs, rhs, vol_xt, u_vol, phi_vol, lstar_phi_vol, u_traces, phi_traces = (
        _evolution_linear_integrals(identity, u_fn, phi_fn, quad, tau)
    )
    lhs, rhs = _evolution_flux_integrals(
        identity,
        u_fn,
        phi_fn,
        quad,
        vol_xt,
        u_vol,
        phi_vol,
        u_traces,
        phi_traces,
        lhs,
        rhs,
    )
    adjoint_l2 = jnp.sqrt(
        ein.contract(
            "t,q,tqm->m",
            jnp.abs(t_weights),
            jnp.abs(spatial_quad.v_weights),
            jnp.abs(lstar_phi_vol) ** 2,
        )
    )
    adjoint_residual_norm = jnp.max(adjoint_l2).astype(jnp.float64).reshape(())
    defect, relative_defect, certified = _green_audit_defect_metrics(
        lhs, rhs, adjoint_residual_norm, tol
    )
    quad_fp = canonical_fingerprint(
        {
            "volume": array_tree_fingerprint(
                (spatial_quad.v_coords, spatial_quad.v_weights)
            ),
            "boundary": array_tree_fingerprint(
                (
                    spatial_quad.b_coords,
                    spatial_quad.b_normals,
                    spatial_quad.b_weights,
                )
            ),
            "time": array_tree_fingerprint((t_nodes, t_weights)),
        }
    )
    return EvolutionGreenIdentityCertificate(
        identity_id=identity.identity_id,
        window_index=resolved_index,
        t_start=identity.t_start,
        t_end=tau,
        defect=defect,
        relative_defect=relative_defect,
        adjoint_residual_norm=adjoint_residual_norm,
        tolerance=tol,
        certified=certified,
        quadrature_fingerprint=quad_fp,
    )


__all__ = [
    "EvolutionGreenIdentity",
    "EvolutionGreenIdentityCertificate",
    "audit_evolution_green_identity",
]
