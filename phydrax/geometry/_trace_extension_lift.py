#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Adapter wrapping ``PreparedTraceExtension`` as an ``AbstractAffineTraceLift``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._validation import canonical_identifier, positive_integer
from ..ein import contract
from ..typing import as_array, checked, Dim, Float64, Identifier, Size
from ._affine_trace_lift import (
    _callable_identity,
    _validate_coords,
    AbstractAffineTraceLift,
    SpatialDim,
    UnknownDim,
)
from ._trace_extension import PreparedTraceExtension


class _BoundaryTraceDim(Dim, minimum=1):
    """Boundary trace DOF count of a wrapped PreparedTraceExtension."""


class _FieldDofDim(Dim, minimum=1):
    """Interior field DOF count of a wrapped PreparedTraceExtension."""


@final
class TraceExtensionLiftAdapter(AbstractAffineTraceLift):
    """Adapter turning any ``PreparedTraceExtension`` into an ``AbstractAffineTraceLift``."""

    __strict_contract__ = True

    prepared_extension: PreparedTraceExtension
    boundary_basis: Float64[_BoundaryTraceDim, UnknownDim]
    lifted_field_basis: Float64[_FieldDofDim, UnknownDim]
    field_basis_fn: Callable[[Array], Array]
    gate_fn: Callable[[Array], Array]
    spatial_dim: Size[SpatialDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        prepared_extension: PreparedTraceExtension,
        boundary_basis: ArrayLike,
        *,
        field_basis_fn: Callable[[Array], Array],
        gate_fn: Callable[[Array], Array],
        spatial_dim: int,
        gate_vanishing_order: int = 1,
        lift_id: str | None = None,
    ) -> None:
        dim_val = positive_integer(spatial_dim, "spatial_dim")
        vanish_val = positive_integer(gate_vanishing_order, "gate_vanishing_order")
        e_basis = as_array(
            boundary_basis,
            Float64[_BoundaryTraceDim, UnknownDim],
            "boundary_basis",
        )
        if not bool(jnp.all(jnp.isfinite(e_basis))):
            raise ValueError("boundary_basis must contain only finite entries.")
        n_boundary, m_unknowns = e_basis.shape
        zero_trace = jnp.zeros((n_boundary,), dtype=jnp.float64)
        sample_lifted = jnp.asarray(
            prepared_extension.lift(zero_trace), dtype=jnp.float64
        )
        if sample_lifted.ndim != 1 or sample_lifted.shape[0] < 1:
            raise ValueError(
                "TraceExtensionLiftAdapter requires a 1D non-empty field space; "
                f"got lifted shape {sample_lifted.shape}."
            )
        n_field = sample_lifted.shape[0]
        if m_unknowns == 0:
            lifted_basis = jnp.zeros((n_field, 0), dtype=jnp.float64)
        else:
            lifted_basis = jnp.asarray(
                jax.vmap(prepared_extension.lift, in_axes=1, out_axes=1)(e_basis),
                dtype=jnp.float64,
            )
        resolved_id = (
            canonical_identifier(lift_id, "lift_id")
            if lift_id is not None
            else canonical_fingerprint(
                {
                    "kind": "trace-extension-lift-adapter",
                    "prepared_extension_id": prepared_extension.prepared_id,
                    "spatial_dim": dim_val,
                    "gate_vanishing_order": vanish_val,
                    "boundary_basis": array_tree_fingerprint(e_basis),
                    "field_basis_identity": _callable_identity(field_basis_fn),
                    "gate_identity": _callable_identity(gate_fn),
                }
            )
        )
        self.prepared_extension = prepared_extension
        self.boundary_basis = e_basis
        self.lifted_field_basis = lifted_basis
        self.field_basis_fn = field_basis_fn
        self.gate_fn = gate_fn
        self.spatial_dim = dim_val
        self.num_unknowns = m_unknowns
        self.gate_vanishing_order = vanish_val
        self.lift_id = resolved_id

    def _eval_field_basis(self, coords: Array, /) -> Array:
        phi = jnp.asarray(self.field_basis_fn(coords), dtype=coords.dtype)
        expected_shape = (*coords.shape[:-1], self.lifted_field_basis.shape[0])
        if phi.shape != expected_shape:
            raise ValueError(
                f"field_basis_fn must return shape {expected_shape}; got {phi.shape}."
            )
        return phi

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        dtype = coords_arr.dtype
        point_shape = coords_arr.shape[:-1]
        has_trace = (
            "trace_data" in boundary_data and boundary_data["trace_data"] is not None
        )
        has_fn = (
            "particular_fn" in boundary_data
            and boundary_data["particular_fn"] is not None
        )
        if has_trace and has_fn:
            raise ValueError(
                "TraceExtensionLiftAdapter received both trace_data and particular_fn."
            )
        if not has_trace and not has_fn:
            return jnp.zeros(point_shape, dtype=dtype)
        if has_fn:
            fn = boundary_data["particular_fn"]
            if not callable(fn):
                raise TypeError("boundary_data['particular_fn'] must be callable.")
            return jnp.asarray(fn(coords_arr), dtype=dtype)

        n_boundary = self.boundary_basis.shape[0]
        trace_data = jnp.asarray(boundary_data["trace_data"], dtype=dtype)
        if trace_data.ndim < 1 or trace_data.shape[-1] != n_boundary:
            raise ValueError(
                f"trace_data must have shape (..., {n_boundary}); got {trace_data.shape}."
            )
        phi = self._eval_field_basis(coords_arr)
        n_field = self.lifted_field_basis.shape[0]
        phi_flat = phi.reshape((-1, n_field))
        batch_shape = trace_data.shape[:-1]
        if not batch_shape:
            u0 = jnp.asarray(self.prepared_extension.lift(trace_data), dtype=dtype)
            return contract("pn,n->p", phi_flat, u0).reshape(point_shape)
        flat_traces = trace_data.reshape((-1, n_boundary))
        u0_flat = jax.vmap(
            lambda row: jnp.asarray(self.prepared_extension.lift(row), dtype=dtype)
        )(flat_traces)
        return contract("bn,pn->bp", u0_flat, phi_flat).reshape(
            (*batch_shape, *point_shape)
        )

    def basis(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        point_shape = coords_arr.shape[:-1]
        dtype = coords_arr.dtype
        if self.num_unknowns == 0:
            return jnp.zeros((*point_shape, 0), dtype=dtype)
        phi = self._eval_field_basis(coords_arr)
        n_field = self.lifted_field_basis.shape[0]
        phi_flat = phi.reshape((-1, n_field))
        lifted = self.lifted_field_basis.astype(dtype)
        return contract("pn,nm->pm", phi_flat, lifted).reshape(
            (*point_shape, self.num_unknowns)
        )

    def gate(self, coords: Array, /) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim)
        out = jnp.asarray(self.gate_fn(coords_arr), dtype=coords_arr.dtype)
        if out.shape != coords_arr.shape[:-1]:
            raise ValueError(
                f"gate_fn must return shape {coords_arr.shape[:-1]}; got {out.shape}."
            )
        return out


__all__ = ["TraceExtensionLiftAdapter"]
