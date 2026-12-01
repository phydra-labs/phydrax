#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Flat Robin/mixed collocated finite-volume boundary conditions."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import (
    AnyDim,
    AnyShape,
    Bool,
    checked,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    VariadicDim,
)
from ._unstructured import UnstructuredFiniteVolumeDiscretization
from ._unstructured_incompressible import PreparedUnstructuredCollocatedOperators


class BoundaryFaceDim(Dim):
    """Flat boundary-face axis of one collocated finite-volume boundary evaluation."""


class _CellDim(Dim):
    """Cell axis of one collocated finite-volume field."""


class _SpatialDim(Dim, minimum=1):
    """Spatial coordinate axis of one collocated finite-volume vector field."""


class _FieldTailDims(VariadicDim):
    """Optional trailing component axes of one evaluated boundary field."""


SlipDampingMode: TypeAlias = Literal["implicit", "deferred"]


def _as_finite_floating_array(value: ArrayLike, name: str, /) -> Array:
    """Convert one boundary datum to a real floating JAX array without tracer sync."""
    if isinstance(value, (bool, str, bytes, Mapping)):
        raise TypeError(
            f"{name} must be a real numeric scalar or array; got {type(value).__name__}."
        )
    array = jnp.asarray(value)
    if (
        array.dtype == jnp.bool_
        or jnp.issubdtype(array.dtype, jnp.complexfloating)
        or not jnp.issubdtype(array.dtype, jnp.number)
    ):
        raise TypeError(
            f"{name} must have a real numeric dtype; got dtype {array.dtype}."
        )
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(inexact_result_type(array))
    if not isinstance(array, jax.core.Tracer):
        if not np.all(np.isfinite(np.asarray(array))):
            raise ValueError(f"{name} must contain only finite values.")
    return array


def _broadcast_patch_array(
    value: Array, target_shape: tuple[int, ...], dtype: np.dtype, name: str, /
) -> Array:
    """Broadcast a boundary datum to ``target_shape`` with explicit shape validation."""
    if value.ndim > len(target_shape):
        raise ValueError(
            f"{name} with shape {value.shape} cannot broadcast to {target_shape}."
        )
    padded = (1,) * (len(target_shape) - value.ndim) + value.shape
    for source_extent, target_extent in zip(padded, target_shape, strict=True):
        if source_extent not in (1, target_extent):
            raise ValueError(
                f"{name} with shape {value.shape} cannot broadcast to {target_shape}."
            )
    return jnp.broadcast_to(value.astype(dtype), target_shape)


def _safe_divide_by_delta(numerator: Array, delta_coeffs: Array, /) -> Array:
    """Compute ``numerator / delta_coeffs`` using an AD-safe positive denominator."""
    dtype = numerator.dtype
    delta = delta_coeffs.astype(dtype)
    delta_shape = (delta.shape[0],) + (1,) * (numerator.ndim - 1)
    delta_b = delta.reshape(delta_shape)
    positive = delta_b > 0.0
    safe_delta = jnp.where(positive, delta_b, jnp.ones_like(delta_b))
    return jnp.where(positive, numerator / safe_delta, jnp.zeros_like(numerator))


def _slice_face_context(
    array: Array,
    patch_face_indices: Array,
    patch_boundary_slots: Array,
    n_faces: int,
    n_boundary: int,
    /,
    *,
    name: str = "context field",
) -> Array:
    """Extract patch-local slices from an all-face or boundary-only context array."""
    if array.ndim < 1:
        raise ValueError(f"{name} must have at least one axis; got shape {array.shape}.")
    if array.shape[0] == n_faces:
        return array[patch_face_indices]
    if array.shape[0] == n_boundary:
        return array[patch_boundary_slots]
    raise ValueError(
        f"{name} leading dimension {array.shape[0]} must equal "
        f"n_faces ({n_faces}) or n_boundary ({n_boundary})."
    )


@final
class EvaluatedFVBoundaryData(StrictModule):
    """Flat boundary-face evaluation bundle for collocated finite-volume assembly."""

    __strict_contract__ = True

    value: Float[BoundaryFaceDim, _FieldTailDims]
    value_fraction: Float[BoundaryFaceDim]
    ref_value: Float[BoundaryFaceDim, _FieldTailDims]
    ref_grad: Float[BoundaryFaceDim, _FieldTailDims]
    implicit_normal_damping: Bool[BoundaryFaceDim]
    fixes_value: Bool[BoundaryFaceDim]
    empty_face: Bool[BoundaryFaceDim]

    @checked
    def __init__(
        self,
        value: Float[BoundaryFaceDim, _FieldTailDims],
        value_fraction: Float[BoundaryFaceDim],
        ref_value: Float[BoundaryFaceDim, _FieldTailDims],
        ref_grad: Float[BoundaryFaceDim, _FieldTailDims],
        implicit_normal_damping: Bool[BoundaryFaceDim],
        fixes_value: Bool[BoundaryFaceDim],
        empty_face: Bool[BoundaryFaceDim],
    ) -> None:
        if not (value.dtype == value_fraction.dtype == ref_value.dtype == ref_grad.dtype):
            raise TypeError(
                "EvaluatedFVBoundaryData value, value_fraction, ref_value, and "
                "ref_grad must share one floating dtype."
            )
        self.value = value
        self.value_fraction = value_fraction
        self.ref_value = ref_value
        self.ref_grad = ref_grad
        self.implicit_normal_damping = implicit_normal_damping
        self.fixes_value = fixes_value
        self.empty_face = empty_face


@final
class FVBoundaryContext(StrictModule):
    """Optional dynamic flow context supplied to collocated boundary evaluation."""

    __strict_contract__ = True

    face_flux: Float[AnyDim] | None = None
    velocity: Float[_CellDim, _SpatialDim] | None = None
    pressure: Float[_CellDim] | None = None
    diffusivity: Float[AnyDim] | None = None
    prescribed_normal_gradient: Float[AnyDim, _FieldTailDims] | None = None


class AbstractCollocatedFVBoundary(StrictModule):
    """Abstract collocated finite-volume boundary condition for one mesh patch."""

    @property
    @abstractmethod
    def may_fix_value(self) -> bool:
        """Whether this boundary can impose a Dirichlet value datum."""

    @property
    def unconditionally_fixes_value(self) -> bool:
        """Whether every face of this boundary unconditionally imposes a Dirichlet value."""
        return False

    @property
    def may_use_implicit_normal_damping(self) -> bool:
        """Whether this boundary may activate implicit oblique-wall normal damping."""
        return False

    @abstractmethod
    def _fingerprint_payload(self) -> dict[str, object]:
        """Static metadata payload for deterministic boundary-set fingerprinting."""

    @abstractmethod
    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        """Evaluate flat Robin/mixed boundary coefficients on one mesh patch."""


@final
class FixedValueFVBoundary(AbstractCollocatedFVBoundary):
    """Dirichlet boundary prescribing the boundary face value ``phi_b``."""

    __strict_contract__ = True

    value: Float[AnyShape]

    def __init__(self, value: ArrayLike) -> None:
        self.value = _as_finite_floating_array(value, "value")

    @property
    def may_fix_value(self) -> bool:
        return True

    @property
    def unconditionally_fixes_value(self) -> bool:
        return True

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "fixed-value"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            unit_normals,
            delta_coeffs,
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        val = _broadcast_patch_array(
            self.value, owner_values.shape, dtype, "FixedValueFVBoundary.value"
        )
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=val,
            value_fraction=jnp.ones((n_patch,), dtype=dtype),
            ref_value=val,
            ref_grad=jnp.zeros_like(owner_values),
            implicit_normal_damping=false_mask,
            fixes_value=jnp.ones((n_patch,), dtype=jnp.bool_),
            empty_face=false_mask,
        )


@final
class FixedGradientFVBoundary(AbstractCollocatedFVBoundary):
    """Neumann boundary prescribing the outward normal gradient ``d(phi)/dn``."""

    __strict_contract__ = True

    gradient: Float[AnyShape]

    def __init__(self, gradient: ArrayLike) -> None:
        self.gradient = _as_finite_floating_array(gradient, "gradient")

    @property
    def may_fix_value(self) -> bool:
        return False

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "fixed-gradient"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            unit_normals,
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        grad_val = _broadcast_patch_array(
            self.gradient, owner_values.shape, dtype, "FixedGradientFVBoundary.gradient"
        )
        face_val = owner_values + _safe_divide_by_delta(grad_val, delta_coeffs)
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=face_val,
            value_fraction=jnp.zeros((n_patch,), dtype=dtype),
            ref_value=jnp.zeros_like(owner_values),
            ref_grad=grad_val,
            implicit_normal_damping=false_mask,
            fixes_value=false_mask,
            empty_face=false_mask,
        )


@final
class ZeroGradientFVBoundary(AbstractCollocatedFVBoundary):
    """Homogeneous Neumann boundary with zero outward normal gradient."""

    @property
    def may_fix_value(self) -> bool:
        return False

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "zero-gradient"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            unit_normals,
            delta_coeffs,
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        zeros_field = jnp.zeros_like(owner_values)
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=owner_values,
            value_fraction=jnp.zeros((n_patch,), dtype=dtype),
            ref_value=zeros_field,
            ref_grad=zeros_field,
            implicit_normal_damping=false_mask,
            fixes_value=false_mask,
            empty_face=false_mask,
        )


@final
class RobinFVBoundary(AbstractCollocatedFVBoundary):
    """General mixed Robin boundary combining reference value and normal gradient."""

    __strict_contract__ = True

    value_fraction: Float[AnyShape]
    ref_value: Float[AnyShape]
    ref_grad: Float[AnyShape]

    def __init__(
        self,
        value_fraction: ArrayLike,
        ref_value: ArrayLike,
        ref_grad: ArrayLike,
    ) -> None:
        fraction = _as_finite_floating_array(value_fraction, "value_fraction")
        if fraction.ndim > 1:
            raise ValueError(
                "RobinFVBoundary value_fraction must be a scalar or 1D patch array; "
                f"got shape {fraction.shape}."
            )
        if not isinstance(fraction, jax.core.Tracer):
            host_fraction = np.asarray(fraction)
            if np.any((host_fraction < 0.0) | (host_fraction > 1.0)):
                raise ValueError("RobinFVBoundary value_fraction must lie in [0, 1].")
        self.value_fraction = fraction
        self.ref_value = _as_finite_floating_array(ref_value, "ref_value")
        self.ref_grad = _as_finite_floating_array(ref_grad, "ref_grad")

    @property
    def may_fix_value(self) -> bool:
        return True

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "robin"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            unit_normals,
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        f_d = _broadcast_patch_array(
            self.value_fraction, (n_patch,), dtype, "RobinFVBoundary.value_fraction"
        )
        f_d = eqx.error_if(
            f_d,
            jnp.any(~jnp.isfinite(f_d) | (f_d < 0.0) | (f_d > 1.0)),
            "RobinFVBoundary value_fraction must be finite and lie in [0, 1].",
        )
        r_val = _broadcast_patch_array(
            self.ref_value, owner_values.shape, dtype, "RobinFVBoundary.ref_value"
        )
        r_grad = _broadcast_patch_array(
            self.ref_grad, owner_values.shape, dtype, "RobinFVBoundary.ref_grad"
        )
        f_d_b = f_d.reshape((n_patch,) + (1,) * (owner_values.ndim - 1))
        neumann_val = owner_values + _safe_divide_by_delta(r_grad, delta_coeffs)
        face_val = f_d_b * r_val + (1.0 - f_d_b) * neumann_val
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=face_val,
            value_fraction=f_d,
            ref_value=r_val,
            ref_grad=r_grad,
            implicit_normal_damping=false_mask,
            fixes_value=f_d > 0.0,
            empty_face=false_mask,
        )


@final
class InletOutletFVBoundary(AbstractCollocatedFVBoundary):
    """Flux-switching boundary: fixed value on inflow, zero gradient on outflow."""

    __strict_contract__ = True

    inlet_value: Float[AnyShape]

    def __init__(self, inlet_value: ArrayLike) -> None:
        self.inlet_value = _as_finite_floating_array(inlet_value, "inlet_value")

    @property
    def may_fix_value(self) -> bool:
        return True

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "inlet-outlet"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del unit_normals, delta_coeffs, patch_owners
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        inlet_val = _broadcast_patch_array(
            self.inlet_value,
            owner_values.shape,
            dtype,
            "InletOutletFVBoundary.inlet_value",
        )
        zeros_field = jnp.zeros_like(owner_values)
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        if context is not None and context.face_flux is not None:
            phi_f = _slice_face_context(
                context.face_flux,
                patch_face_indices,
                patch_boundary_slots,
                n_faces,
                n_boundary,
                name="context.face_flux",
            )
            inflow = phi_f < 0.0
            inflow_b = inflow.reshape((n_patch,) + (1,) * (owner_values.ndim - 1))
            f_d = jnp.where(
                inflow,
                jnp.ones((n_patch,), dtype=dtype),
                jnp.zeros((n_patch,), dtype=dtype),
            )
            face_val = jnp.where(inflow_b, inlet_val, owner_values)
            fixes = inflow
        else:
            f_d = jnp.zeros((n_patch,), dtype=dtype)
            face_val = owner_values
            fixes = false_mask
        return EvaluatedFVBoundaryData(
            value=face_val,
            value_fraction=f_d,
            ref_value=inlet_val,
            ref_grad=zeros_field,
            implicit_normal_damping=false_mask,
            fixes_value=fixes,
            empty_face=false_mask,
        )


@final
class TotalPressureFVBoundary(AbstractCollocatedFVBoundary):
    """Scalar pressure boundary imposing Bernoulli dynamic drop on inflow faces."""

    __strict_contract__ = True

    total_pressure: Float[AnyShape]
    density: Float[AnyShape]

    def __init__(self, total_pressure: ArrayLike, *, density: ArrayLike = 1.0) -> None:
        p0 = _as_finite_floating_array(total_pressure, "total_pressure")
        if p0.ndim > 1:
            raise ValueError(
                "TotalPressureFVBoundary total_pressure must be a scalar or 1D patch "
                f"array; got shape {p0.shape}."
            )
        rho = _as_finite_floating_array(density, "density")
        if rho.ndim > 1:
            raise ValueError(
                "TotalPressureFVBoundary density must be a scalar or 1D patch array; "
                f"got shape {rho.shape}."
            )
        if not isinstance(rho, jax.core.Tracer):
            if np.any(np.asarray(rho) <= 0.0):
                raise ValueError(
                    "TotalPressureFVBoundary density must be strictly positive."
                )
        self.total_pressure = p0
        self.density = rho

    @property
    def may_fix_value(self) -> bool:
        return True

    @property
    def unconditionally_fixes_value(self) -> bool:
        return True

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "total-pressure"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del delta_coeffs
        if owner_values.ndim != 1:
            raise ValueError(
                "TotalPressureFVBoundary applies only to scalar fields (rank 1); "
                f"got shape {owner_values.shape}."
            )
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        p0 = _broadcast_patch_array(
            self.total_pressure,
            (n_patch,),
            dtype,
            "TotalPressureFVBoundary.total_pressure",
        )
        rho = _broadcast_patch_array(
            self.density, (n_patch,), dtype, "TotalPressureFVBoundary.density"
        )
        rho = eqx.error_if(
            rho,
            jnp.any(~jnp.isfinite(rho) | (rho <= 0.0)),
            "TotalPressureFVBoundary density must be positive and finite.",
        )
        if (
            context is not None
            and context.face_flux is not None
            and context.velocity is not None
        ):
            if context.velocity.shape[1] != unit_normals.shape[1]:
                raise ValueError(
                    f"context.velocity spatial dimension {context.velocity.shape[1]} "
                    f"must match unit_normals dimension {unit_normals.shape[1]}."
                )
            phi_f = _slice_face_context(
                context.face_flux,
                patch_face_indices,
                patch_boundary_slots,
                n_faces,
                n_boundary,
                name="context.face_flux",
            )
            u_b = context.velocity[patch_owners].astype(dtype)
            dynamic_pressure = 0.5 * rho * jnp.sum(u_b * u_b, axis=-1)
            p_b = jnp.where(phi_f < 0.0, p0 - dynamic_pressure, p0)
        else:
            p_b = p0
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=p_b,
            value_fraction=jnp.ones((n_patch,), dtype=dtype),
            ref_value=p_b,
            ref_grad=jnp.zeros((n_patch,), dtype=dtype),
            implicit_normal_damping=false_mask,
            fixes_value=jnp.ones((n_patch,), dtype=jnp.bool_),
            empty_face=false_mask,
        )


@final
class FixedFluxPressureFVBoundary(AbstractCollocatedFVBoundary):
    """Pressure Neumann boundary consuming a prescribed normal gradient from context."""

    @property
    def may_fix_value(self) -> bool:
        return False

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "fixed-flux-pressure"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del unit_normals, patch_owners
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        if context is not None and context.prescribed_normal_gradient is not None:
            grad_raw = _slice_face_context(
                context.prescribed_normal_gradient,
                patch_face_indices,
                patch_boundary_slots,
                n_faces,
                n_boundary,
                name="context.prescribed_normal_gradient",
            )
            if grad_raw.shape != owner_values.shape:
                raise ValueError(
                    "context.prescribed_normal_gradient patch slice shape "
                    f"{grad_raw.shape} must match owner field patch shape "
                    f"{owner_values.shape}."
                )
            grad_val = grad_raw.astype(dtype)
        else:
            grad_val = jnp.zeros_like(owner_values)
        face_val = owner_values + _safe_divide_by_delta(grad_val, delta_coeffs)
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=face_val,
            value_fraction=jnp.zeros((n_patch,), dtype=dtype),
            ref_value=jnp.zeros_like(owner_values),
            ref_grad=grad_val,
            implicit_normal_damping=false_mask,
            fixes_value=false_mask,
            empty_face=false_mask,
        )


def _evaluate_slip_like_patch(
    mode: SlipDampingMode,
    owner_values: Array,
    unit_normals: Array,
    delta_coeffs: Array,
    /,
) -> EvaluatedFVBoundaryData:
    """Evaluate slip/symmetry for scalars (zero gradient) or vectors (tangential)."""
    n_patch = owner_values.shape[0]
    dtype = owner_values.dtype
    f_d = jnp.zeros((n_patch,), dtype=dtype)
    zeros_field = jnp.zeros_like(owner_values)
    false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
    if owner_values.ndim == 1:
        return EvaluatedFVBoundaryData(
            value=owner_values,
            value_fraction=f_d,
            ref_value=zeros_field,
            ref_grad=zeros_field,
            implicit_normal_damping=false_mask,
            fixes_value=false_mask,
            empty_face=false_mask,
        )
    if owner_values.ndim != 2:
        raise ValueError(
            "Slip/symmetry boundary supports rank-1 scalar or rank-2 vector fields; "
            f"got shape {owner_values.shape}."
        )
    if owner_values.shape[1] != unit_normals.shape[1]:
        raise ValueError(
            f"Slip/symmetry vector field component count {owner_values.shape[1]} "
            f"must match spatial dimension {unit_normals.shape[1]}."
        )
    normals = unit_normals.astype(dtype)
    normal_component = jnp.sum(owner_values * normals, axis=-1, keepdims=True) * normals
    tangential_value = owner_values - normal_component
    match mode:
        case "deferred":
            ref_grad = -delta_coeffs.astype(dtype)[:, None] * normal_component
            implicit_mask = false_mask
        case "implicit":
            ref_grad = zeros_field
            implicit_mask = jnp.ones((n_patch,), dtype=jnp.bool_)
        case _ as unreachable:
            assert_never(unreachable)
    return EvaluatedFVBoundaryData(
        value=tangential_value,
        value_fraction=f_d,
        ref_value=zeros_field,
        ref_grad=ref_grad,
        implicit_normal_damping=implicit_mask,
        fixes_value=false_mask,
        empty_face=false_mask,
    )


@final
class SlipFVBoundary(AbstractCollocatedFVBoundary):
    """Free-slip wall: zero gradient for scalars, zero normal component for vectors."""

    __strict_contract__ = True

    mode: SlipDampingMode = eqx.field(static=True)

    def __init__(self, mode: SlipDampingMode = "implicit") -> None:
        self.mode = parse(mode, SlipDampingMode, "mode")

    @property
    def may_fix_value(self) -> bool:
        return False

    @property
    def may_use_implicit_normal_damping(self) -> bool:
        return self.mode == "implicit"

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "slip", "mode": self.mode}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        return _evaluate_slip_like_patch(
            self.mode, owner_values, unit_normals, delta_coeffs
        )


@final
class SymmetryFVBoundary(AbstractCollocatedFVBoundary):
    """Symmetry plane: zero gradient for scalars, tangential reflection for vectors."""

    __strict_contract__ = True

    mode: SlipDampingMode = eqx.field(static=True)

    def __init__(self, mode: SlipDampingMode = "implicit") -> None:
        self.mode = parse(mode, SlipDampingMode, "mode")

    @property
    def may_fix_value(self) -> bool:
        return False

    @property
    def may_use_implicit_normal_damping(self) -> bool:
        return self.mode == "implicit"

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "symmetry", "mode": self.mode}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        return _evaluate_slip_like_patch(
            self.mode, owner_values, unit_normals, delta_coeffs
        )


@final
class EmptyFVBoundary(AbstractCollocatedFVBoundary):
    """Inactive quasi-2D empty patch contributing zero flux and zero matrix entries."""

    @property
    def may_fix_value(self) -> bool:
        return False

    def _fingerprint_payload(self) -> dict[str, object]:
        return {"kind": "empty"}

    def evaluate_patch(
        self,
        *,
        owner_values: Array,
        unit_normals: Array,
        delta_coeffs: Array,
        patch_owners: Array,
        patch_face_indices: Array,
        patch_boundary_slots: Array,
        n_faces: int,
        n_boundary: int,
        context: FVBoundaryContext | None,
    ) -> EvaluatedFVBoundaryData:
        del (
            unit_normals,
            delta_coeffs,
            patch_owners,
            patch_face_indices,
            patch_boundary_slots,
            n_faces,
            n_boundary,
            context,
        )
        n_patch = owner_values.shape[0]
        dtype = owner_values.dtype
        zeros_field = jnp.zeros_like(owner_values)
        false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
        return EvaluatedFVBoundaryData(
            value=owner_values,
            value_fraction=jnp.zeros((n_patch,), dtype=dtype),
            ref_value=zeros_field,
            ref_grad=zeros_field,
            implicit_normal_damping=false_mask,
            fixes_value=false_mask,
            empty_face=jnp.ones((n_patch,), dtype=jnp.bool_),
        )


def _validate_patch_mapping(
    expected_names: tuple[str, ...],
    patches: Mapping[str, AbstractCollocatedFVBoundary],
    /,
) -> tuple[AbstractCollocatedFVBoundary, ...]:
    """Validate 1-to-1 boundary patch coverage and return patches in canonical order."""
    if not isinstance(patches, Mapping):
        raise TypeError(
            "patches must be a mapping from patch name to AbstractCollocatedFVBoundary."
        )
    if any(not isinstance(name, str) for name in patches):
        raise TypeError("Boundary patch names must be strings.")
    supplied_set = set(patches)
    expected_set = set(expected_names)
    missing = sorted(expected_set - supplied_set)
    unknown = sorted(supplied_set - expected_set)
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append(f"missing patches {missing!r}")
        if unknown:
            details.append(f"unknown patches {unknown!r}")
        raise ValueError(
            "CollocatedFVBoundarySet must cover discretization.boundary_patch_names "
            f"exactly ({', '.join(details)})."
        )
    ordered = tuple(patches[name] for name in expected_names)
    for name, patch in zip(expected_names, ordered, strict=True):
        if not isinstance(patch, AbstractCollocatedFVBoundary):
            raise TypeError(
                f"Boundary patch {name!r} must be an AbstractCollocatedFVBoundary; "
                f"got {type(patch).__name__}."
            )
    return ordered


def _precompute_boundary_indices(
    discretization: UnstructuredFiniteVolumeDiscretization,
    ordered_patches: tuple[AbstractCollocatedFVBoundary, ...],
    /,
) -> tuple[Array, Array, tuple[Array, ...], tuple[Array, ...], tuple[Array, ...], Array]:
    """Precompute canonical flat boundary indices, patch slots, and static masks."""
    patch_count = len(ordered_patches)
    neighbor_host = np.asarray(discretization.neighbor_cells, dtype=np.int32)
    owner_host = np.asarray(discretization.owner_cells, dtype=np.int32)
    patch_ids_host = np.asarray(discretization.boundary_patch_ids, dtype=np.int32)
    n_faces = owner_host.shape[0]
    boundary_mask = neighbor_host < 0
    boundary_faces_host = np.flatnonzero(boundary_mask).astype(np.int32)
    n_boundary = boundary_faces_host.shape[0]
    if n_boundary > 0:
        assigned = patch_ids_host[boundary_faces_host]
        if np.any((assigned < 0) | (assigned >= patch_count)):
            raise ValueError(
                "Every boundary face in discretization must belong to a declared patch."
            )
    face_to_slot = np.full((n_faces,), -1, dtype=np.int32)
    face_to_slot[boundary_faces_host] = np.arange(n_boundary, dtype=np.int32)
    fixed_flux_mask_host = np.zeros((n_boundary,), dtype=np.bool_)
    patch_faces_list: list[Array] = []
    patch_slots_list: list[Array] = []
    patch_owners_list: list[Array] = []
    for patch_id, patch in enumerate(ordered_patches):
        patch_faces = np.flatnonzero(boundary_mask & (patch_ids_host == patch_id)).astype(
            np.int32
        )
        patch_slots = face_to_slot[patch_faces].astype(np.int32)
        patch_owners = owner_host[patch_faces].astype(np.int32)
        if isinstance(patch, FixedFluxPressureFVBoundary) and patch_slots.size > 0:
            fixed_flux_mask_host[patch_slots] = True
        patch_faces_list.append(jnp.asarray(patch_faces, dtype=jnp.int32))
        patch_slots_list.append(jnp.asarray(patch_slots, dtype=jnp.int32))
        patch_owners_list.append(jnp.asarray(patch_owners, dtype=jnp.int32))
    boundary_owners_host = owner_host[boundary_faces_host].astype(np.int32)
    return (
        jnp.asarray(boundary_faces_host, dtype=jnp.int32),
        jnp.asarray(boundary_owners_host, dtype=jnp.int32),
        tuple(patch_faces_list),
        tuple(patch_slots_list),
        tuple(patch_owners_list),
        jnp.asarray(fixed_flux_mask_host, dtype=jnp.bool_),
    )


def _validate_evaluation_context(
    context: FVBoundaryContext | None,
    *,
    n_cells: int,
    spatial_dim: int,
    n_faces: int,
    n_boundary: int,
) -> None:
    """Check static context tensor extents against mesh counts before patch evaluation."""
    if context is None:
        return
    if context.velocity is not None and context.velocity.shape != (
        n_cells,
        spatial_dim,
    ):
        raise ValueError(
            f"context.velocity must have shape {(n_cells, spatial_dim)}; "
            f"got {context.velocity.shape}."
        )
    if context.pressure is not None and context.pressure.shape != (n_cells,):
        raise ValueError(
            f"context.pressure must have shape {(n_cells,)}; "
            f"got {context.pressure.shape}."
        )
    for field_name, array in (
        ("context.face_flux", context.face_flux),
        ("context.diffusivity", context.diffusivity),
        ("context.prescribed_normal_gradient", context.prescribed_normal_gradient),
    ):
        if array is not None and array.shape[0] not in (n_faces, n_boundary):
            raise ValueError(
                f"{field_name} leading dimension {array.shape[0]} must equal "
                f"n_faces ({n_faces}) or n_boundary ({n_boundary})."
            )


@final
class CollocatedFVBoundarySet(StrictModule, NonTrainableState):
    """Complete named boundary-condition set aligned with an unstructured FV mesh."""

    __strict_contract__ = True

    discretization_id: Identifier = eqx.field(static=True)
    patch_names: tuple[str, ...] = eqx.field(static=True)
    patches: tuple[AbstractCollocatedFVBoundary, ...]
    boundary_face_indices: Int32[BoundaryFaceDim]
    boundary_owners: Int32[BoundaryFaceDim]
    patch_face_indices: tuple[Array, ...]
    patch_boundary_slots: tuple[Array, ...]
    patch_owners: tuple[Array, ...]
    fixed_flux_pressure_mask: Bool[BoundaryFaceDim]
    has_fixed_value: bool = eqx.field(static=True)
    has_unconditional_fixed_value: bool = eqx.field(static=True)
    has_implicit_normal_damping: bool = eqx.field(static=True)
    boundary_set_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        discretization: UnstructuredFiniteVolumeDiscretization,
        patches: Mapping[str, AbstractCollocatedFVBoundary],
    ) -> None:
        expected_names = tuple(discretization.boundary_patch_names)
        ordered_patches = _validate_patch_mapping(expected_names, patches)
        (
            boundary_face_indices,
            boundary_owners,
            patch_face_indices,
            patch_boundary_slots,
            patch_owners,
            fixed_flux_pressure_mask,
        ) = _precompute_boundary_indices(discretization, ordered_patches)
        self.discretization_id = discretization.prepared_id
        self.patch_names = expected_names
        self.patches = ordered_patches
        self.boundary_face_indices = boundary_face_indices
        self.boundary_owners = boundary_owners
        self.patch_face_indices = patch_face_indices
        self.patch_boundary_slots = patch_boundary_slots
        self.patch_owners = patch_owners
        self.fixed_flux_pressure_mask = fixed_flux_pressure_mask
        self.has_fixed_value = any(
            patch.may_fix_value and faces.size > 0
            for patch, faces in zip(ordered_patches, patch_face_indices, strict=True)
        )
        self.has_unconditional_fixed_value = any(
            patch.unconditionally_fixes_value and faces.size > 0
            for patch, faces in zip(ordered_patches, patch_face_indices, strict=True)
        )
        self.has_implicit_normal_damping = any(
            patch.may_use_implicit_normal_damping and faces.size > 0
            for patch, faces in zip(ordered_patches, patch_face_indices, strict=True)
        )
        self.boundary_set_id = canonical_fingerprint(
            {
                "kind": "collocated-fv-boundary-set",
                "discretization": discretization.prepared_id,
                "patches": [
                    {
                        "name": name,
                        "boundary": patch._fingerprint_payload(),
                    }
                    for name, patch in zip(expected_names, ordered_patches, strict=True)
                ],
            }
        )

    @checked
    def evaluate(
        self,
        field: Float[_CellDim, _FieldTailDims],
        operators: PreparedUnstructuredCollocatedOperators,
        *,
        context: FVBoundaryContext | None = None,
    ) -> EvaluatedFVBoundaryData:
        """Evaluate all patches into one flat device-resident boundary tensor bundle."""
        discretization = operators.discretization
        if discretization.prepared_id != self.discretization_id:
            raise ValueError(
                "CollocatedFVBoundarySet belongs to a different discretization than "
                "operators."
            )
        if field.ndim not in (1, 2):
            raise ValueError(
                f"field must be rank-1 scalar or rank-2 vector; got shape {field.shape}."
            )
        n_cells = discretization.cell_count
        if field.shape[0] != n_cells:
            raise ValueError(
                f"field leading dimension {field.shape[0]} must match "
                f"discretization.cell_count ({n_cells})."
            )
        n_faces = discretization.face_measures.size
        n_boundary = self.boundary_face_indices.shape[0]
        _validate_evaluation_context(
            context,
            n_cells=n_cells,
            spatial_dim=discretization.cell_dimension,
            n_faces=n_faces,
            n_boundary=n_boundary,
        )
        dtype = field.dtype
        boundary_field_shape = (n_boundary, *field.shape[1:])
        value = jnp.zeros(boundary_field_shape, dtype=dtype)
        value_fraction = jnp.zeros((n_boundary,), dtype=dtype)
        ref_value = jnp.zeros(boundary_field_shape, dtype=dtype)
        ref_grad = jnp.zeros(boundary_field_shape, dtype=dtype)
        implicit_normal_damping = jnp.zeros((n_boundary,), dtype=jnp.bool_)
        fixes_value = jnp.zeros((n_boundary,), dtype=jnp.bool_)
        empty_face = jnp.zeros((n_boundary,), dtype=jnp.bool_)
        if n_boundary == 0 and not self.patches:
            return EvaluatedFVBoundaryData(
                value=value,
                value_fraction=value_fraction,
                ref_value=ref_value,
                ref_grad=ref_grad,
                implicit_normal_damping=implicit_normal_damping,
                fixes_value=fixes_value,
                empty_face=empty_face,
            )
        unit_normals_all = operators.unit_normals
        delta_coeffs_all = operators.orthogonal_delta_coeffs
        for patch, patch_faces, patch_slots, patch_owners in zip(
            self.patches,
            self.patch_face_indices,
            self.patch_boundary_slots,
            self.patch_owners,
            strict=True,
        ):
            patch_data = patch.evaluate_patch(
                owner_values=field[patch_owners],
                unit_normals=unit_normals_all[patch_faces],
                delta_coeffs=delta_coeffs_all[patch_faces],
                patch_owners=patch_owners,
                patch_face_indices=patch_faces,
                patch_boundary_slots=patch_slots,
                n_faces=n_faces,
                n_boundary=n_boundary,
                context=context,
            )
            value = value.at[patch_slots].set(
                patch_data.value, indices_are_sorted=True, unique_indices=True
            )
            value_fraction = value_fraction.at[patch_slots].set(
                patch_data.value_fraction, indices_are_sorted=True, unique_indices=True
            )
            ref_value = ref_value.at[patch_slots].set(
                patch_data.ref_value, indices_are_sorted=True, unique_indices=True
            )
            ref_grad = ref_grad.at[patch_slots].set(
                patch_data.ref_grad, indices_are_sorted=True, unique_indices=True
            )
            implicit_normal_damping = implicit_normal_damping.at[patch_slots].set(
                patch_data.implicit_normal_damping,
                indices_are_sorted=True,
                unique_indices=True,
            )
            fixes_value = fixes_value.at[patch_slots].set(
                patch_data.fixes_value, indices_are_sorted=True, unique_indices=True
            )
            empty_face = empty_face.at[patch_slots].set(
                patch_data.empty_face, indices_are_sorted=True, unique_indices=True
            )
        return EvaluatedFVBoundaryData(
            value=value,
            value_fraction=value_fraction,
            ref_value=ref_value,
            ref_grad=ref_grad,
            implicit_normal_damping=implicit_normal_damping,
            fixes_value=fixes_value,
            empty_face=empty_face,
        )


__all__ = [
    "AbstractCollocatedFVBoundary",
    "BoundaryFaceDim",
    "CollocatedFVBoundarySet",
    "EmptyFVBoundary",
    "EvaluatedFVBoundaryData",
    "FVBoundaryContext",
    "FixedFluxPressureFVBoundary",
    "FixedGradientFVBoundary",
    "FixedValueFVBoundary",
    "InletOutletFVBoundary",
    "RobinFVBoundary",
    "SlipDampingMode",
    "SlipFVBoundary",
    "SymmetryFVBoundary",
    "TotalPressureFVBoundary",
    "ZeroGradientFVBoundary",
]
