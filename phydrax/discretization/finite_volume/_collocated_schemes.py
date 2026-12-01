#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from typing import assert_never, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._dtype_names import inexact_result_type
from ...typing import checked, parse
from ._unstructured import UnstructuredFiniteVolumeDiscretization


if TYPE_CHECKING:
    from ._unstructured_incompressible import PreparedUnstructuredCollocatedOperators


FaceNormalGradientKind: TypeAlias = Literal[
    "uncorrected", "corrected", "limited-corrected"
]
ConvectionSchemeKind: TypeAlias = Literal[
    "upwind", "linear", "linear-upwind", "linear-upwind-v", "limited-linear"
]
GradientSchemeKind: TypeAlias = Literal["wlsq", "gauss-green"]
GradientLimiterKind: TypeAlias = Literal["none", "barth-jespersen", "venkatakrishnan"]
TemporalSchemeKind: TypeAlias = Literal["steady-state", "bdf1", "bdf2", "crank-nicolson"]

_HOST_METRIC_FLOOR = 1.0e-30


def _floor_for_dtype(dtype: jnp.dtype, /) -> Array:
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    return eps * eps


def _require_operators(
    operators: PreparedUnstructuredCollocatedOperators, /
) -> PreparedUnstructuredCollocatedOperators:
    """Fail closed with ``TypeError`` if ``operators`` is not prepared collocated operators."""
    from ._unstructured_incompressible import PreparedUnstructuredCollocatedOperators

    if not isinstance(operators, PreparedUnstructuredCollocatedOperators):
        raise TypeError(
            "operators must be a PreparedUnstructuredCollocatedOperators; "
            f"got {type(operators).__name__}."
        )
    return operators


def _require_real_float(value: float, name: str, /) -> float:
    """Convert a real numeric scalar knob to Python ``float``, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real float, not bool.")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    raise TypeError(f"{name} must be a real float; got {type(value).__name__}.")


def _as_real_scalar(value: ArrayLike, dtype: jnp.dtype, name: str, /) -> Array:
    """Convert a scalar numeric input to a 0-d floating JAX array, rejecting booleans."""
    if isinstance(value, (bool, np.bool_, str, bytes, Mapping)):
        raise TypeError(
            f"{name} must be a real numeric scalar; got {type(value).__name__}."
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
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar; got shape {array.shape}.")
    return array.astype(dtype)


def _parse_history_depth(history_depth: int | ArrayLike, /) -> tuple[int | None, Array]:
    """Validate scalar integer ``history_depth`` without synchronizing tracers."""
    if isinstance(history_depth, (bool, np.bool_, float, complex, str, bytes, Mapping)):
        raise TypeError(
            f"history_depth must be a scalar integer; got {type(history_depth).__name__}."
        )
    if isinstance(history_depth, int):
        if history_depth < 0:
            raise ValueError("history_depth must be nonnegative.")
        return history_depth, jnp.asarray(history_depth, dtype=jnp.int32)
    array = jnp.asarray(history_depth)
    if array.dtype == jnp.bool_ or not jnp.issubdtype(array.dtype, jnp.integer):
        raise TypeError(
            f"history_depth must have an integer dtype; got dtype {array.dtype}."
        )
    if array.ndim != 0:
        raise ValueError(
            f"history_depth must be a scalar integer; got shape {array.shape}."
        )
    if not isinstance(array, jax.core.Tracer):
        concrete = int(np.asarray(array).item())
        if concrete < 0:
            raise ValueError("history_depth must be nonnegative.")
        return concrete, array.astype(jnp.int32)
    return None, array


def _as_inexact_cell_field(
    operators: PreparedUnstructuredCollocatedOperators,
    field: ArrayLike,
    name: str,
    /,
) -> Array:
    array = operators.validate_cell_field(field, name)
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        return array.astype(inexact_result_type(array))
    return array


def _validate_face_values(
    operators: PreparedUnstructuredCollocatedOperators,
    values: ArrayLike,
    tail: tuple[int, ...],
    dtype: jnp.dtype,
    name: str,
    /,
) -> Array:
    array = jnp.asarray(values, dtype=dtype)
    expected = (operators.discretization.face_measures.size,) + tail
    if array.shape != expected:
        raise ValueError(f"{name} must have shape {expected}.")
    return array


@checked
def compute_collocated_face_metrics(
    discretization: UnstructuredFiniteVolumeDiscretization,
    *,
    nonorthogonality_clamp: float = 0.05,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Prepare periodic-aware geometric face metrics for collocated FV schemes.

    Returns ``(interpolation_weights, orthogonal_delta_coeffs,
    nonorthogonal_correction_vectors, skewness_vectors, owner_to_face,
    neighbor_to_face)`` in the discretization coordinate dtype.
    """
    clamp = _require_real_float(nonorthogonality_clamp, "nonorthogonality_clamp")
    if not np.isfinite(clamp) or clamp <= 0.0 or clamp > 1.0:
        raise ValueError("nonorthogonality_clamp must be finite and in (0, 1].")
    dtype = discretization.cell_centers.dtype
    cell_centers = np.asarray(discretization.cell_centers, dtype=np.float64)
    face_centers = np.asarray(discretization.face_centers, dtype=np.float64)
    area_vectors = np.asarray(discretization.area_vectors, dtype=np.float64)
    face_measures = np.asarray(discretization.face_measures, dtype=np.float64)
    owner = np.asarray(discretization.owner_cells, dtype=np.int32)
    neighbor = np.asarray(discretization.neighbor_cells, dtype=np.int32)
    face_count = owner.size
    spatial_dim = cell_centers.shape[1]
    if face_count == 0:
        empty_scalar = jnp.empty((0,), dtype=dtype)
        empty_vector = jnp.empty((0, spatial_dim), dtype=dtype)
        return (
            empty_scalar,
            empty_scalar,
            empty_vector,
            empty_vector,
            empty_vector,
            empty_vector,
        )
    interior = neighbor >= 0
    safe_neighbor = np.maximum(neighbor, 0)
    unit_normals = area_vectors / face_measures[:, None]
    owner_centers = cell_centers[owner]
    neighbor_centers = cell_centers[safe_neighbor]
    if discretization.periodic_face_translations is not None:
        periodic_shift = np.asarray(
            discretization.periodic_face_translations, dtype=np.float64
        )
        neighbor_centers = neighbor_centers - periodic_shift
    owner_to_face = face_centers - owner_centers
    neighbor_to_face = np.where(interior[:, None], face_centers - neighbor_centers, 0.0)
    connector = np.where(
        interior[:, None], neighbor_centers - owner_centers, owner_to_face
    )
    d_owner = np.abs(np.sum(unit_normals * owner_to_face, axis=-1))
    d_neighbor = np.abs(np.sum(unit_normals * (neighbor_centers - face_centers), axis=-1))
    d_sum = d_owner + d_neighbor
    valid_sum = d_sum > _HOST_METRIC_FLOOR
    safe_sum = np.where(valid_sum, d_sum, 1.0)
    interior_weights = np.where(valid_sum, d_neighbor / safe_sum, 0.5)
    weights = np.where(interior, interior_weights, 1.0)
    n_dot_d = np.sum(unit_normals * connector, axis=-1)
    d_mag = np.linalg.norm(connector, axis=-1)
    denom = np.maximum(np.maximum(n_dot_d, clamp * d_mag), _HOST_METRIC_FLOOR)
    delta = 1.0 / denom
    nonortho = np.where(
        interior[:, None],
        unit_normals - delta[:, None] * connector,
        0.0,
    )
    interpolated_point = (
        weights[:, None] * owner_centers + (1.0 - weights[:, None]) * neighbor_centers
    )
    skewness = np.where(interior[:, None], face_centers - interpolated_point, 0.0)
    return (
        jnp.asarray(weights, dtype=dtype),
        jnp.asarray(delta, dtype=dtype),
        jnp.asarray(nonortho, dtype=dtype),
        jnp.asarray(skewness, dtype=dtype),
        jnp.asarray(owner_to_face, dtype=dtype),
        jnp.asarray(neighbor_to_face, dtype=dtype),
    )


@checked
def prepare_cell_face_gather_table(
    discretization: UnstructuredFiniteVolumeDiscretization,
) -> tuple[Array, Array, Array]:
    """Build padded `(n_cells, max_deg)` cell-to-face gather tables on host."""
    cell_count = discretization.cell_count
    owner = np.asarray(discretization.owner_cells, dtype=np.int32)
    neighbor = np.asarray(discretization.neighbor_cells, dtype=np.int32)
    face_count = owner.size
    if cell_count == 0 or face_count == 0:
        return (
            jnp.empty((cell_count, 0), dtype=jnp.int32),
            jnp.empty((cell_count, 0), dtype=jnp.bool_),
            jnp.empty((cell_count, 0), dtype=jnp.bool_),
        )
    face_ids = np.arange(face_count, dtype=np.int32)
    interior = neighbor >= 0
    interior_count = int(np.sum(interior))
    all_cells = np.concatenate((owner, neighbor[interior]))
    all_faces = np.concatenate((face_ids, face_ids[interior]))
    all_is_owner = np.concatenate(
        (
            np.ones((face_count,), dtype=np.bool_),
            np.zeros((interior_count,), dtype=np.bool_),
        )
    )
    order = np.lexsort((~all_is_owner, all_faces, all_cells))
    sorted_cells = all_cells[order]
    sorted_faces = all_faces[order]
    sorted_is_owner = all_is_owner[order]
    counts = np.bincount(sorted_cells, minlength=cell_count)
    max_deg = int(np.max(counts)) if counts.size else 0
    indices = np.zeros((cell_count, max_deg), dtype=np.int32)
    is_owner = np.zeros((cell_count, max_deg), dtype=np.bool_)
    valid = np.zeros((cell_count, max_deg), dtype=np.bool_)
    if sorted_cells.size:
        offsets = np.cumsum(counts) - counts
        local_positions = (
            np.arange(sorted_cells.size, dtype=np.int32) - offsets[sorted_cells]
        )
        indices[sorted_cells, local_positions] = sorted_faces
        is_owner[sorted_cells, local_positions] = sorted_is_owner
        valid[sorted_cells, local_positions] = True
    return (
        jnp.asarray(indices, dtype=jnp.int32),
        jnp.asarray(is_owner, dtype=jnp.bool_),
        jnp.asarray(valid, dtype=jnp.bool_),
    )


@checked
def prepare_reconstruct_gram_factors(
    discretization: UnstructuredFiniteVolumeDiscretization,
    *,
    regularization_tolerance: float = 1e-9,
    active_faces: ArrayLike | None = None,
) -> Array:
    """Compute regularized symmetric pseudoinverse of per-cell face Gram tensors."""
    tol = _require_real_float(regularization_tolerance, "regularization_tolerance")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("regularization_tolerance must be finite and nonnegative.")
    cell_count = discretization.cell_count
    dtype = discretization.cell_centers.dtype
    spatial_dim = discretization.area_vectors.shape[-1]
    if cell_count == 0:
        return jnp.empty((0, spatial_dim, spatial_dim), dtype=dtype)
    area_vectors = np.asarray(discretization.area_vectors, dtype=np.float64)
    face_measures = np.asarray(discretization.face_measures, dtype=np.float64)
    owner = np.asarray(discretization.owner_cells, dtype=np.int32)
    neighbor = np.asarray(discretization.neighbor_cells, dtype=np.int32)
    gram = np.zeros((cell_count, spatial_dim, spatial_dim), dtype=np.float64)
    if owner.size > 0:
        unit_normals = area_vectors / face_measures[:, None]
        if active_faces is None:
            weights = face_measures
        else:
            mask = np.asarray(active_faces, dtype=np.bool_)
            if mask.shape != (owner.size,):
                raise ValueError(
                    f"active_faces must have shape {(owner.size,)}; got {mask.shape}."
                )
            weights = np.where(mask, face_measures, 0.0)
        face_gram = weights[:, None, None] * (
            unit_normals[:, :, None] * unit_normals[:, None, :]
        )
        np.add.at(gram, owner, face_gram)
        interior = neighbor >= 0
        if np.any(interior):
            np.add.at(gram, neighbor[interior], face_gram[interior])
    gram = 0.5 * (gram + np.swapaxes(gram, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(gram)
    max_eig = np.max(eigvals, axis=-1, keepdims=True)
    threshold = tol * np.maximum(max_eig, 0.0)
    keep = (max_eig > 0.0) & (eigvals > threshold)
    safe_eigvals = np.where(keep, eigvals, 1.0)
    inv_eigvals = np.where(keep, 1.0 / safe_eigvals, 0.0)
    gram_inv = (eigvecs * inv_eigvals[:, None, :]) @ np.swapaxes(eigvecs, -1, -2)
    gram_inv = 0.5 * (gram_inv + np.swapaxes(gram_inv, -1, -2))
    return jnp.asarray(gram_inv, dtype=dtype)


def interpolate_cell_to_face(
    operators: PreparedUnstructuredCollocatedOperators,
    field: ArrayLike,
    *,
    boundary_values: ArrayLike | None = None,
) -> Array:
    """Interpolate a cell scalar or tensor field to faces with geometric weights."""
    _require_operators(operators)
    array = _as_inexact_cell_field(operators, field, "Field")
    dtype = array.dtype
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail = array.shape[1:]
    tail_ones = (1,) * len(tail)
    weight = operators.interpolation_weights.astype(dtype).reshape(
        (owner.size,) + tail_ones
    )
    one = jnp.asarray(1.0, dtype=dtype)
    owner_values = array[owner]
    interior_values = weight * owner_values + (one - weight) * array[safe_neighbor]
    boundary = (
        owner_values
        if boundary_values is None
        else _validate_face_values(
            operators, boundary_values, tail, dtype, "Boundary values"
        )
    )
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    return jnp.where(interior_mask, interior_values, boundary)


def _gauss_green_gather(
    operators: PreparedUnstructuredCollocatedOperators,
    face_values: Array,
    /,
) -> Array:
    dtype = face_values.dtype
    indices = operators.cell_face_indices
    is_owner = operators.cell_face_is_owner
    valid = operators.cell_face_valid
    cell_count, max_deg = indices.shape
    tail = face_values.shape[1:]
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    if max_deg == 0:
        return jnp.zeros((cell_count,) + tail + (spatial_dim,), dtype=dtype)
    area_vectors = operators.discretization.area_vectors.astype(dtype)
    volumes = operators.discretization.cell_volumes.astype(dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    sign = jnp.where(is_owner, one, -one)
    signed_valid = jnp.where(valid, sign, zero)
    signed_area = signed_valid[:, :, None] * area_vectors[indices]
    gathered = face_values[indices]
    grad_sum = jnp.sum(
        gathered[..., None]
        * signed_area.reshape((cell_count, max_deg) + tail_ones + (spatial_dim,)),
        axis=1,
    )
    return grad_sum / volumes.reshape((cell_count,) + tail_ones + (1,))


def gauss_green_gradient(
    operators: PreparedUnstructuredCollocatedOperators,
    field: ArrayLike,
    *,
    boundary_values: ArrayLike | None = None,
    skewness_corrected: bool = False,
) -> Array:
    """Compute atomic-free Gauss--Green cell gradient with optional skew correction."""
    _require_operators(operators)
    array = _as_inexact_cell_field(operators, field, "Field")
    dtype = array.dtype
    face_values = interpolate_cell_to_face(
        operators, array, boundary_values=boundary_values
    )
    gradient = _gauss_green_gather(operators, face_values)
    if not skewness_corrected:
        return gradient
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail = array.shape[1:]
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    weight = operators.interpolation_weights.astype(dtype).reshape(
        (owner.size,) + tail_ones + (1,)
    )
    one = jnp.asarray(1.0, dtype=dtype)
    face_grad = weight * gradient[owner] + (one - weight) * gradient[safe_neighbor]
    skewness = operators.skewness_vectors.astype(dtype).reshape(
        (owner.size,) + tail_ones + (spatial_dim,)
    )
    skew_correction = jnp.sum(face_grad * skewness, axis=-1)
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    corrected_face_values = face_values + jnp.where(
        interior_mask, skew_correction, jnp.zeros_like(skew_correction)
    )
    return _gauss_green_gather(operators, corrected_face_values)


def _base_cell_gradient(
    operators: PreparedUnstructuredCollocatedOperators,
    field: Array,
    scheme: GradientSchemeKind,
    boundary_values: ArrayLike | None,
    /,
) -> Array:
    match scheme:
        case "wlsq":
            return operators.cell_field_gradient(field, "Field")
        case "gauss-green":
            return gauss_green_gradient(operators, field, boundary_values=boundary_values)
        case _:
            assert_never(scheme)


def _barth_jespersen_face_alpha(
    extrap: Array, min_delta: Array, max_delta: Array, dtype: jnp.dtype, /
) -> Array:
    floor = _floor_for_dtype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    pos = (extrap > floor) & (extrap > max_delta)
    neg = (extrap < -floor) & (extrap < min_delta)
    active = pos | neg
    bound = jnp.where(pos, max_delta, min_delta)
    safe_extrap = jnp.where(active, extrap, jnp.ones_like(extrap))
    ratio = jnp.where(active, bound / safe_extrap, jnp.ones_like(extrap))
    return jnp.clip(ratio, zero, one)


def _venkatakrishnan_face_alpha(
    extrap: Array,
    min_delta: Array,
    max_delta: Array,
    volumes: Array,
    cell_dimension: int,
    venkat_k: float,
    tail_ones: tuple[int, ...],
    dtype: jnp.dtype,
    /,
) -> Array:
    floor = _floor_for_dtype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    h_cell = volumes ** (1.0 / cell_dimension)
    eps_sq = (jnp.asarray(venkat_k, dtype=dtype) * h_cell) ** 3
    eps_sq_bc = eps_sq.reshape((volumes.size, 1) + tail_ones)
    bound = jnp.where(extrap >= zero, max_delta, min_delta)
    bound_sq = bound * bound
    bound_extrap = bound * extrap
    numerator = bound_sq + eps_sq_bc + 2.0 * bound_extrap
    denominator = bound_sq + 2.0 * extrap * extrap + bound_extrap + eps_sq_bc
    active = denominator > floor
    safe_denom = jnp.where(active, denominator, jnp.ones_like(denominator))
    raw = jnp.where(active, numerator / safe_denom, jnp.ones_like(denominator))
    return jnp.clip(raw, zero, one)


def cell_limited_gradient(
    operators: PreparedUnstructuredCollocatedOperators,
    field: ArrayLike,
    *,
    base_scheme: GradientSchemeKind = "wlsq",
    limiter: GradientLimiterKind = "barth-jespersen",
    relaxation: float = 1.0,
    venkatakrishnan_k: float = 1.0,
    boundary_values: ArrayLike | None = None,
) -> Array:
    """Compute a monotone cell-limited gradient without scatter atomics."""
    _require_operators(operators)
    base_scheme_ = parse(base_scheme, GradientSchemeKind, "base_scheme")
    limiter_ = parse(limiter, GradientLimiterKind, "limiter")
    relax = _require_real_float(relaxation, "relaxation")
    if not np.isfinite(relax) or relax <= 0.0 or relax > 1.0:
        raise ValueError("relaxation must be finite and in (0, 1].")
    venkat_k = _require_real_float(venkatakrishnan_k, "venkatakrishnan_k")
    if not np.isfinite(venkat_k) or venkat_k < 0.0:
        raise ValueError("venkatakrishnan_k must be finite and nonnegative.")
    array = _as_inexact_cell_field(operators, field, "Field")
    dtype = array.dtype
    tail = array.shape[1:]
    validated_bv = (
        None
        if boundary_values is None
        else _validate_face_values(
            operators, boundary_values, tail, dtype, "Boundary values"
        )
    )
    base_grad = _base_cell_gradient(operators, array, base_scheme_, validated_bv)
    match limiter_:
        case "none":
            return base_grad
        case "barth-jespersen" | "venkatakrishnan":
            pass
        case _:
            assert_never(limiter_)
    indices = operators.cell_face_indices
    cell_count, max_deg = indices.shape
    if max_deg == 0:
        return base_grad
    is_owner = operators.cell_face_is_owner
    valid = operators.cell_face_valid
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    slot_interior = operators.interior_faces[indices].reshape(
        (cell_count, max_deg) + tail_ones
    )
    other_cell = jnp.where(is_owner, safe_neighbor[indices], owner[indices])
    phi_cell = array[:, None, ...]
    phi_other = array[other_cell]
    valid_bc = valid.reshape((cell_count, max_deg) + tail_ones)
    if validated_bv is None:
        phi_boundary = jnp.broadcast_to(phi_cell, phi_other.shape)
        limit_mask = valid_bc & slot_interior
    else:
        phi_boundary = validated_bv[indices]
        limit_mask = valid_bc
    phi_neighbor = jnp.where(slot_interior, phi_other, phi_boundary)
    delta_neighbor = jnp.where(
        limit_mask, phi_neighbor - phi_cell, jnp.zeros_like(phi_other)
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    min_delta = jnp.minimum(jnp.min(delta_neighbor, axis=1), zero)
    max_delta = jnp.maximum(jnp.max(delta_neighbor, axis=1), zero)
    if relax < 1.0:
        widen = jnp.asarray(1.0 / relax - 1.0, dtype=dtype) * (max_delta - min_delta)
        max_delta = max_delta + widen
        min_delta = min_delta - widen
    r_owner = operators.owner_to_face.astype(dtype)[indices]
    r_neighbor = operators.neighbor_to_face.astype(dtype)[indices]
    r_cf = jnp.where(is_owner[:, :, None], r_owner, r_neighbor)
    extrap = jnp.sum(
        base_grad[:, None, ...]
        * r_cf.reshape((cell_count, max_deg) + tail_ones + (spatial_dim,)),
        axis=-1,
    )
    min_d = min_delta[:, None, ...]
    max_d = max_delta[:, None, ...]
    match limiter_:
        case "barth-jespersen":
            face_alpha = _barth_jespersen_face_alpha(extrap, min_d, max_d, dtype)
        case "venkatakrishnan":
            face_alpha = _venkatakrishnan_face_alpha(
                extrap,
                min_d,
                max_d,
                operators.discretization.cell_volumes.astype(dtype),
                operators.discretization.cell_dimension,
                venkat_k,
                tail_ones,
                dtype,
            )
        case _:
            assert_never(limiter_)
    face_alpha = jnp.where(limit_mask, face_alpha, jnp.ones_like(face_alpha))
    cell_alpha = jnp.min(face_alpha, axis=1)
    return cell_alpha[..., None] * base_grad


def _limited_nonorthogonal_correction(
    ortho: Array, raw_nonortho: Array, psi: float, dtype: jnp.dtype, /
) -> Array:
    if psi == 0.0:
        return jnp.zeros_like(raw_nonortho)
    if psi == 1.0:
        return raw_nonortho
    floor = _floor_for_dtype(dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    denom = jnp.asarray(1.0 - psi, dtype=dtype) * jnp.abs(raw_nonortho)
    active = denom > floor
    safe_denom = jnp.where(active, denom, jnp.ones_like(denom))
    ratio = jnp.where(
        active,
        jnp.asarray(psi, dtype=dtype) * jnp.abs(ortho) / safe_denom,
        jnp.ones_like(denom),
    )
    limiter = jnp.minimum(ratio, one)
    return limiter * raw_nonortho


def evaluate_face_normal_gradient(
    operators: PreparedUnstructuredCollocatedOperators,
    field: ArrayLike,
    *,
    scheme: FaceNormalGradientKind = "corrected",
    limit_coeff: float = 0.5,
    gradient_scheme: GradientSchemeKind = "gauss-green",
    boundary_values: ArrayLike | None = None,
    boundary_normal_gradients: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Evaluate face-normal gradient split into full value and explicit correction."""
    _require_operators(operators)
    scheme_ = parse(scheme, FaceNormalGradientKind, "scheme")
    grad_scheme_ = parse(gradient_scheme, GradientSchemeKind, "gradient_scheme")
    psi = _require_real_float(limit_coeff, "limit_coeff")
    if not np.isfinite(psi) or psi < 0.0 or psi > 1.0:
        raise ValueError("limit_coeff must be finite and in [0, 1].")
    array = _as_inexact_cell_field(operators, field, "Field")
    dtype = array.dtype
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail = array.shape[1:]
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    delta = operators.orthogonal_delta_coeffs.astype(dtype).reshape(
        (owner.size,) + tail_ones
    )
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    ortho_interior = delta * (array[safe_neighbor] - array[owner])
    match scheme_:
        case "uncorrected":
            nonortho = jnp.zeros_like(ortho_interior)
        case "corrected" | "limited-corrected":
            cell_grad = _base_cell_gradient(
                operators, array, grad_scheme_, boundary_values
            )
            weight = operators.interpolation_weights.astype(dtype).reshape(
                (owner.size,) + tail_ones + (1,)
            )
            one = jnp.asarray(1.0, dtype=dtype)
            grad_f = weight * cell_grad[owner] + (one - weight) * cell_grad[safe_neighbor]
            k_f = operators.nonorthogonal_correction_vectors.astype(dtype).reshape(
                (owner.size,) + tail_ones + (spatial_dim,)
            )
            raw_nonortho = jnp.where(
                interior_mask,
                jnp.sum(grad_f * k_f, axis=-1),
                jnp.zeros_like(ortho_interior),
            )
            if scheme_ == "corrected":
                nonortho = raw_nonortho
            else:
                nonortho = _limited_nonorthogonal_correction(
                    ortho_interior, raw_nonortho, psi, dtype
                )
        case _:
            assert_never(scheme_)
    if boundary_normal_gradients is not None:
        boundary_sn = _validate_face_values(
            operators,
            boundary_normal_gradients,
            tail,
            dtype,
            "Boundary normal gradients",
        )
    elif boundary_values is not None:
        bv = _validate_face_values(
            operators, boundary_values, tail, dtype, "Boundary values"
        )
        boundary_sn = delta * (bv - array[owner])
    else:
        boundary_sn = jnp.zeros_like(ortho_interior)
    full_sn_grad = jnp.where(interior_mask, ortho_interior + nonortho, boundary_sn)
    return full_sn_grad, nonortho


def _convection_linear_correction(
    operators: PreparedUnstructuredCollocatedOperators,
    array: Array,
    w_lin: Array,
    skewness_corrected: bool,
    grad_scheme: GradientSchemeKind,
    boundary_values: ArrayLike | None,
    /,
) -> Array:
    dtype = array.dtype
    owner = operators.discretization.owner_cells
    tail = array.shape[1:]
    zero_corr = jnp.zeros((owner.size,) + tail, dtype=dtype)
    if not skewness_corrected:
        return zero_corr
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    cell_grad = _base_cell_gradient(operators, array, grad_scheme, boundary_values)
    weight = w_lin.reshape((owner.size,) + tail_ones + (1,))
    one = jnp.asarray(1.0, dtype=dtype)
    grad_f = weight * cell_grad[owner] + (one - weight) * cell_grad[safe_neighbor]
    skewness = operators.skewness_vectors.astype(dtype).reshape(
        (owner.size,) + tail_ones + (spatial_dim,)
    )
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    return jnp.where(interior_mask, jnp.sum(grad_f * skewness, axis=-1), zero_corr)


def _convection_linear_upwind_correction(
    operators: PreparedUnstructuredCollocatedOperators,
    array: Array,
    is_pos: Array,
    grad_scheme: GradientSchemeKind,
    grad_limiter: GradientLimiterKind,
    boundary_values: ArrayLike | None,
    /,
) -> Array:
    dtype = array.dtype
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail = array.shape[1:]
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    grad = cell_limited_gradient(
        operators,
        array,
        base_scheme=grad_scheme,
        limiter=grad_limiter,
        boundary_values=boundary_values,
    )
    is_pos_grad = is_pos.reshape((owner.size,) + tail_ones + (1,))
    grad_up = jnp.where(is_pos_grad, grad[owner], grad[safe_neighbor])
    r_up = jnp.where(
        is_pos[:, None],
        operators.owner_to_face.astype(dtype),
        operators.neighbor_to_face.astype(dtype),
    )
    raw = jnp.sum(
        grad_up * r_up.reshape((owner.size,) + tail_ones + (spatial_dim,)), axis=-1
    )
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    return jnp.where(interior_mask, raw, jnp.zeros_like(raw))


def _convection_linear_upwind_v_correction(
    operators: PreparedUnstructuredCollocatedOperators,
    array: Array,
    is_pos: Array,
    grad_scheme: GradientSchemeKind,
    grad_limiter: GradientLimiterKind,
    boundary_values: ArrayLike | None,
    /,
) -> Array:
    raw = _convection_linear_upwind_correction(
        operators, array, is_pos, grad_scheme, grad_limiter, boundary_values
    )
    if array.ndim == 1:
        return raw
    dtype = array.dtype
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail = array.shape[1:]
    tail_ones = (1,) * len(tail)
    is_pos_tail = is_pos.reshape((owner.size,) + tail_ones)
    phi_up = jnp.where(is_pos_tail, array[owner], array[safe_neighbor])
    phi_down = jnp.where(is_pos_tail, array[safe_neighbor], array[owner])
    d_vec = phi_down - phi_up
    reduce_axes = tuple(range(1, array.ndim))
    d_sq = jnp.sum(d_vec * d_vec, axis=reduce_axes)
    dot = jnp.sum(raw * d_vec, axis=reduce_axes)
    floor = _floor_for_dtype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    has_step = d_sq > floor
    safe_d_sq = jnp.where(has_step, d_sq, jnp.ones_like(d_sq))
    proj = jnp.where(has_step, dot / safe_d_sq, jnp.zeros_like(d_sq))
    overshoot = proj > one
    safe_proj = jnp.where(overshoot, proj, jnp.ones_like(proj))
    scale = jnp.where(
        has_step & (proj > zero),
        jnp.where(overshoot, one / safe_proj, one),
        zero,
    )
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    return jnp.where(
        interior_mask,
        scale.reshape((owner.size,) + tail_ones) * raw,
        jnp.zeros_like(raw),
    )


def _convection_limited_linear_correction(
    operators: PreparedUnstructuredCollocatedOperators,
    array: Array,
    is_pos: Array,
    w_lin: Array,
    lim_c: float,
    grad_scheme: GradientSchemeKind,
    skewness_corrected: bool,
    boundary_values: ArrayLike | None,
    /,
) -> Array:
    dtype = array.dtype
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail = array.shape[1:]
    tail_ones = (1,) * len(tail)
    spatial_dim = operators.discretization.area_vectors.shape[-1]
    cell_grad = _base_cell_gradient(operators, array, grad_scheme, boundary_values)
    is_pos_tail = is_pos.reshape((owner.size,) + tail_ones)
    is_pos_grad = is_pos.reshape((owner.size,) + tail_ones + (1,))
    phi_up = jnp.where(is_pos_tail, array[owner], array[safe_neighbor])
    phi_down = jnp.where(is_pos_tail, array[safe_neighbor], array[owner])
    grad_f_diff = phi_down - phi_up
    grad_up = jnp.where(is_pos_grad, cell_grad[owner], cell_grad[safe_neighbor])
    connector = (operators.owner_to_face - operators.neighbor_to_face).astype(dtype)
    d_ud = jnp.where(is_pos[:, None], connector, -connector)
    grad_dot_d = jnp.sum(
        grad_up * d_ud.reshape((owner.size,) + tail_ones + (spatial_dim,)),
        axis=-1,
    )
    floor = _floor_for_dtype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active = jnp.abs(grad_f_diff) > floor
    safe_diff = jnp.where(active, grad_f_diff, jnp.ones_like(grad_f_diff))
    r_f = jnp.where(
        active, 2.0 * grad_dot_d / safe_diff - one, jnp.zeros_like(grad_f_diff)
    )
    psi_comp = jnp.clip(jnp.asarray(2.0 / lim_c, dtype=dtype) * r_f, zero, one)
    if tail:
        reduce_axes = tuple(range(1, psi_comp.ndim))
        any_active = jnp.any(active, axis=reduce_axes)
        psi_min = jnp.min(jnp.where(active, psi_comp, one), axis=reduce_axes)
        psi_bc = jnp.where(any_active, psi_min, zero).reshape((owner.size,) + tail_ones)
    else:
        psi_bc = psi_comp
    w_down = jnp.where(is_pos, one - w_lin, w_lin).reshape((owner.size,) + tail_ones)
    corr = psi_bc * w_down * grad_f_diff
    if skewness_corrected:
        weight = w_lin.reshape((owner.size,) + tail_ones + (1,))
        grad_f = weight * cell_grad[owner] + (one - weight) * cell_grad[safe_neighbor]
        skewness = operators.skewness_vectors.astype(dtype).reshape(
            (owner.size,) + tail_ones + (spatial_dim,)
        )
        corr = corr + psi_bc * jnp.sum(grad_f * skewness, axis=-1)
    interior_mask = operators.interior_faces.reshape((owner.size,) + tail_ones)
    return jnp.where(interior_mask, corr, jnp.zeros_like(corr))


def evaluate_convection_face_weights(
    operators: PreparedUnstructuredCollocatedOperators,
    field: ArrayLike,
    face_flux: ArrayLike,
    *,
    scheme: ConvectionSchemeKind = "upwind",
    limiter_coeff: float = 1.0,
    gradient_scheme: GradientSchemeKind = "gauss-green",
    gradient_limiter: GradientLimiterKind = "barth-jespersen",
    skewness_corrected: bool = False,
    boundary_values: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Return `(implicit_owner_weight, deferred_face_correction)` for convection."""
    _require_operators(operators)
    scheme_ = parse(scheme, ConvectionSchemeKind, "scheme")
    grad_scheme_ = parse(gradient_scheme, GradientSchemeKind, "gradient_scheme")
    grad_limiter_ = parse(gradient_limiter, GradientLimiterKind, "gradient_limiter")
    lim_c = _require_real_float(limiter_coeff, "limiter_coeff")
    if not np.isfinite(lim_c) or lim_c <= 0.0:
        raise ValueError("limiter_coeff must be positive and finite.")
    array = _as_inexact_cell_field(operators, field, "Field")
    dtype = array.dtype
    flux = operators.validate_face_scalar(face_flux, "Face flux").astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    is_pos = flux >= zero
    w_up = jnp.where(operators.interior_faces, jnp.where(is_pos, one, zero), one)
    w_lin = operators.interpolation_weights.astype(dtype)
    match scheme_:
        case "upwind":
            return w_up, jnp.zeros((flux.size,) + array.shape[1:], dtype=dtype)
        case "linear":
            corr = _convection_linear_correction(
                operators, array, w_lin, skewness_corrected, grad_scheme_, boundary_values
            )
            return w_lin, corr
        case "linear-upwind":
            corr = _convection_linear_upwind_correction(
                operators, array, is_pos, grad_scheme_, grad_limiter_, boundary_values
            )
            return w_up, corr
        case "linear-upwind-v":
            corr = _convection_linear_upwind_v_correction(
                operators, array, is_pos, grad_scheme_, grad_limiter_, boundary_values
            )
            return w_up, corr
        case "limited-linear":
            corr = _convection_limited_linear_correction(
                operators,
                array,
                is_pos,
                w_lin,
                lim_c,
                grad_scheme_,
                skewness_corrected,
                boundary_values,
            )
            return w_up, corr
        case _:
            assert_never(scheme_)


def reconstruct_cell_vector(
    operators: PreparedUnstructuredCollocatedOperators,
    face_flux: ArrayLike,
) -> Array:
    """Reconstruct cell-centered vectors from surface area-integrated fluxes."""
    _require_operators(operators)
    flux = operators.validate_face_scalar(face_flux, "Face flux")
    if not jnp.issubdtype(flux.dtype, jnp.inexact):
        flux = flux.astype(inexact_result_type(flux))
    dtype = flux.dtype
    indices = operators.cell_face_indices
    valid = operators.cell_face_valid
    cell_count, max_deg = indices.shape
    spatial_dim = operators.unit_normals.shape[-1]
    if max_deg == 0:
        return jnp.zeros((cell_count, spatial_dim), dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    # Outward normal times outward flux cancels sign_cf^2 = +1 on owner & neighbor.
    face_rhs = jnp.where(valid, flux[indices], zero)
    rhs = jnp.sum(
        face_rhs[:, :, None] * operators.unit_normals.astype(dtype)[indices], axis=1
    )
    gram_inv = operators.reconstruct_gram_inverse.astype(dtype)
    return ein.contract("cij,cj->ci", gram_inv, rhs)


def _bdf2_ddt_flux_correction(
    operators: PreparedUnstructuredCollocatedOperators,
    area_vectors: Array,
    alpha_f: Array,
    dt: Array,
    mismatch_1: Array,
    velocity_old2: ArrayLike | None,
    face_flux_old2: ArrayLike | None,
    concrete_depth: int | None,
    depth_arr: Array,
    /,
) -> Array:
    """Compute BDF2 transient flux-mismatch correction with traced-depth fallback."""
    if (velocity_old2 is None) != (face_flux_old2 is None):
        raise ValueError(
            "BDF2 ddt_flux_correction requires both velocity_old2 and "
            "face_flux_old2 when either is provided."
        )
    dtype = mismatch_1.dtype
    bdf1_corr = (alpha_f / dt) * mismatch_1
    two_i = jnp.asarray(2, dtype=depth_arr.dtype)
    if velocity_old2 is None or face_flux_old2 is None:
        if concrete_depth is not None and concrete_depth >= 2:
            raise ValueError(
                "BDF2 ddt_flux_correction with history_depth >= 2 requires "
                "velocity_old2 and face_flux_old2."
            )
        return eqx.error_if(
            bdf1_corr,
            depth_arr >= two_i,
            "BDF2 ddt_flux_correction with history_depth >= 2 requires "
            "velocity_old2 and face_flux_old2.",
        )
    if concrete_depth is not None and concrete_depth < 2:
        return bdf1_corr
    u_old2 = operators.validate_cell_velocity(velocity_old2).astype(dtype)
    phi_old2 = operators.validate_face_scalar(face_flux_old2, "Old2 face flux").astype(
        dtype
    )
    u_f_old2 = interpolate_cell_to_face(operators, u_old2)
    mismatch_2 = phi_old2 - jnp.sum(area_vectors * u_f_old2, axis=-1)
    bdf2_corr = (alpha_f / dt) * (2.0 * mismatch_1 - 0.5 * mismatch_2)
    if concrete_depth is not None:
        return bdf2_corr
    return jnp.where(depth_arr >= two_i, bdf2_corr, bdf1_corr)


def ddt_flux_correction(
    operators: PreparedUnstructuredCollocatedOperators,
    velocity_old: ArrayLike,
    face_flux_old: ArrayLike,
    dt: ArrayLike,
    *,
    scheme: TemporalSchemeKind = "bdf1",
    velocity_old2: ArrayLike | None = None,
    face_flux_old2: ArrayLike | None = None,
    history_depth: int | ArrayLike = 1,
    zero_boundary_mask: ArrayLike | None = None,
) -> Array:
    """Compute bounded Rhie--Chow transient face-flux mismatch correction.

    Scheme semantics:

    - ``"steady-state"``: identically zero correction.
    - ``"bdf1"``: two-level backward-Euler mismatch rate ``(alpha_f / dt) m_1``
      with ``m_1 = phi^0 - S_f . u_f^0``.
    - ``"crank-nicolson"``: uses the same two-level ``(alpha_f / dt) m_1``
      temporal storage mismatch rate corresponding to the two-level storage
      discretization of ``FVTemporalTerm(scheme="crank-nicolson")``.
    - ``"bdf2"``: three-level BDF2 mismatch rate ``(alpha_f / dt) (2 m_1 - 0.5 m_2)``
      when ``history_depth >= 2`` (requiring both ``velocity_old2`` and
      ``face_flux_old2``), falling back to BDF1 when ``history_depth < 2`` without
      host synchronization for traced ``history_depth``.
    """
    _require_operators(operators)
    scheme_ = parse(scheme, TemporalSchemeKind, "scheme")
    concrete_depth, depth_arr = _parse_history_depth(history_depth)
    u_old = operators.validate_cell_velocity(velocity_old)
    if not jnp.issubdtype(u_old.dtype, jnp.inexact):
        u_old = u_old.astype(inexact_result_type(u_old))
    dtype = u_old.dtype
    phi_old = operators.validate_face_scalar(face_flux_old, "Old face flux").astype(dtype)
    dt_ = _as_real_scalar(dt, dtype, "dt")
    dt_ = eqx.error_if(
        dt_,
        ~jnp.isfinite(dt_) | (dt_ <= 0.0),
        "Time step dt must be positive and finite.",
    )
    area_vectors = operators.discretization.area_vectors.astype(dtype)
    u_f_old = interpolate_cell_to_face(operators, u_old)
    mismatch_1 = phi_old - jnp.sum(area_vectors * u_f_old, axis=-1)
    floor = _floor_for_dtype(dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    abs_phi = jnp.abs(phi_old)
    nonzero_flux = abs_phi > floor
    safe_abs_phi = jnp.where(nonzero_flux, abs_phi, jnp.ones_like(abs_phi))
    damping_ratio = jnp.where(
        nonzero_flux, jnp.minimum(jnp.abs(mismatch_1) / safe_abs_phi, one), one
    )
    alpha_f = one - damping_ratio
    match scheme_:
        case "steady-state":
            correction = jnp.zeros_like(phi_old)
        case "bdf1" | "crank-nicolson":
            correction = (alpha_f / dt_) * mismatch_1
        case "bdf2":
            correction = _bdf2_ddt_flux_correction(
                operators,
                area_vectors,
                alpha_f,
                dt_,
                mismatch_1,
                velocity_old2,
                face_flux_old2,
                concrete_depth,
                depth_arr,
            )
        case _:
            assert_never(scheme_)
    if concrete_depth is None:
        correction = eqx.error_if(
            correction,
            depth_arr < jnp.asarray(0, dtype=depth_arr.dtype),
            "history_depth must be nonnegative.",
        )
    if zero_boundary_mask is None:
        return jnp.where(operators.interior_faces, correction, zero)
    mask = jnp.asarray(zero_boundary_mask, dtype=jnp.bool_)
    expected = (operators.discretization.face_measures.size,)
    if mask.shape != expected:
        raise ValueError(f"zero_boundary_mask must have shape {expected}.")
    return jnp.where((~operators.interior_faces) & mask, zero, correction)


def face_flux_courant_number(
    operators: PreparedUnstructuredCollocatedOperators,
    face_flux: ArrayLike,
    dt: ArrayLike,
) -> tuple[Array, Array, Array]:
    """Compute per-cell, maximum, and volume-weighted mean face-flux Courant numbers."""
    _require_operators(operators)
    flux = operators.validate_face_scalar(face_flux, "Face flux")
    if not jnp.issubdtype(flux.dtype, jnp.inexact):
        flux = flux.astype(inexact_result_type(flux))
    dtype = flux.dtype
    dt_ = _as_real_scalar(dt, dtype, "dt")
    dt_ = eqx.error_if(
        dt_,
        ~jnp.isfinite(dt_) | (dt_ < 0.0),
        "Time step dt must be nonnegative and finite.",
    )
    indices = operators.cell_face_indices
    valid = operators.cell_face_valid
    volumes = operators.discretization.cell_volumes.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    if indices.shape[0] == 0:
        return jnp.empty((0,), dtype=dtype), zero, zero
    if indices.shape[1] == 0:
        cell_co = jnp.zeros((indices.shape[0],), dtype=dtype)
        return cell_co, zero, zero
    abs_flux = jnp.where(valid, jnp.abs(flux[indices]), zero)
    cell_co = jnp.asarray(0.5, dtype=dtype) * dt_ * jnp.sum(abs_flux, axis=1) / volumes
    max_co = jnp.max(cell_co)
    mean_co = jnp.sum(cell_co * volumes) / jnp.sum(volumes)
    return cell_co, max_co, mean_co


__all__ = [
    "ConvectionSchemeKind",
    "FaceNormalGradientKind",
    "GradientLimiterKind",
    "GradientSchemeKind",
    "TemporalSchemeKind",
    "cell_limited_gradient",
    "compute_collocated_face_metrics",
    "ddt_flux_correction",
    "evaluate_convection_face_weights",
    "evaluate_face_normal_gradient",
    "face_flux_courant_number",
    "gauss_green_gradient",
    "interpolate_cell_to_face",
    "prepare_cell_face_gather_table",
    "prepare_reconstruct_gram_factors",
    "reconstruct_cell_vector",
]
