#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pure-gather face-to-CSR assembly and functional FV system algebra."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from ..._trainable import fixed_field, NonTrainableState
from ...linalg import AbstractVectorSpace, ArraySpace, OperatorProperties
from ...sparse import EdgeRelation, SparseCoordinateOperator
from ...sparse._linear import _SparseStoragePlan
from ...typing import (
    AnyShape,
    Bool,
    checked,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    Scalar,
    VariadicDim,
)
from ._collocated_boundaries import (
    CollocatedFVBoundarySet,
    EvaluatedFVBoundaryData,
    FVBoundaryContext,
)
from ._collocated_schemes import (
    _parse_history_depth,
    _require_real_float,
    ConvectionSchemeKind,
    evaluate_convection_face_weights,
    evaluate_face_normal_gradient,
    FaceNormalGradientKind,
    GradientLimiterKind,
    GradientSchemeKind,
    TemporalSchemeKind,
)
from ._unstructured import UnstructuredFiniteVolumeDiscretization
from ._unstructured_incompressible import PreparedUnstructuredCollocatedOperators


class _CellDim(Dim):
    """Cell axis of one collocated finite-volume system."""


class _FaceDim(Dim):
    """All-face axis of one collocated finite-volume mesh."""


class _InteriorFaceDim(Dim):
    """Interior-face axis of one collocated finite-volume system."""


class _BoundaryFaceDim(Dim):
    """Boundary-face axis of one collocated finite-volume system."""


class _InteriorDegreeDim(Dim):
    """Padded per-cell interior-face gather width."""


class _BoundaryDegreeDim(Dim):
    """Padded per-cell boundary-face gather width."""


class _CSRRouteDim(Dim):
    """Canonical CSR entry axis of a simple-graph collocated FV mesh."""


class _SpatialDim(Dim, minimum=1):
    """Vector-component axis of one collocated finite-volume vector field."""


class _FieldTailDims(VariadicDim):
    """Optional trailing component axes of one collocated finite-volume field."""


LinearSourceMode: TypeAlias = Literal["implicit", "sign-split", "explicit"]


def _floor_for_dtype(dtype: jnp.dtype, /) -> Array:
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    return eps * eps


def _as_real_floating_array(value: ArrayLike, name: str, /) -> Array:
    """Convert a numeric term datum to a real floating JAX array without tracer sync."""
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


def _as_real_scalar(value: ArrayLike, name: str, /) -> Array:
    array = _as_real_floating_array(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar; got shape {array.shape}.")
    return array


def _validate_bool_flag(value: bool, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def _broadcast_cell_scalar(
    value: Array | None, cell_count: int, dtype: jnp.dtype, name: str, /
) -> Array:
    if value is None:
        return jnp.ones((cell_count,), dtype=dtype)
    casted = value.astype(dtype)
    if casted.ndim == 0:
        return jnp.broadcast_to(casted, (cell_count,))
    if casted.shape != (cell_count,):
        raise ValueError(
            f"{name} must be a scalar or have shape {(cell_count,)}; got {casted.shape}."
        )
    return casted


def _broadcast_face_scalar(
    value: Array, face_count: int, dtype: jnp.dtype, name: str, /
) -> Array:
    casted = value.astype(dtype)
    if casted.ndim == 0:
        return jnp.broadcast_to(casted, (face_count,))
    if casted.shape != (face_count,):
        raise ValueError(
            f"{name} must be a scalar or have shape {(face_count,)}; got {casted.shape}."
        )
    return casted


def _properties_fingerprint_payload(
    properties: OperatorProperties, /
) -> dict[str, object]:
    return {
        "diagonal": properties.diagonal,
        "triangular": properties.triangular,
        "self_adjoint": properties.self_adjoint,
        "positive_definite": properties.positive_definite,
        "positive_semidefinite": properties.positive_semidefinite,
        "block_diagonal": properties.block_diagonal,
        "rank": properties.rank,
        "evidence": properties.evidence,
    }


def _prepare_interior_gather_tables(
    cell_count: int,
    interior_owners: np.ndarray,
    interior_neighbors: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build padded `(n_cells, max_int_deg)` cell-to-interior-face tables on host."""
    n_int = interior_owners.shape[0]
    if cell_count == 0 or n_int == 0:
        return (
            np.empty((cell_count, 0), dtype=np.int32),
            np.empty((cell_count, 0), dtype=np.bool_),
            np.empty((cell_count, 0), dtype=np.bool_),
        )
    int_ids = np.arange(n_int, dtype=np.int32)
    all_cells = np.concatenate((interior_owners, interior_neighbors))
    all_faces = np.concatenate((int_ids, int_ids))
    all_is_owner = np.concatenate(
        (np.ones((n_int,), dtype=np.bool_), np.zeros((n_int,), dtype=np.bool_))
    )
    order = np.lexsort((~all_is_owner, all_faces, all_cells))
    sorted_cells = all_cells[order]
    sorted_faces = all_faces[order]
    sorted_is_owner = all_is_owner[order]
    counts = np.bincount(sorted_cells, minlength=cell_count)
    max_deg = int(counts.max(initial=0))
    faces = np.zeros((cell_count, max_deg), dtype=np.int32)
    is_owner = np.zeros((cell_count, max_deg), dtype=np.bool_)
    valid = np.zeros((cell_count, max_deg), dtype=np.bool_)
    if sorted_cells.size:
        offsets = np.cumsum(counts) - counts
        local_positions = (
            np.arange(sorted_cells.size, dtype=np.int32) - offsets[sorted_cells]
        )
        faces[sorted_cells, local_positions] = sorted_faces
        is_owner[sorted_cells, local_positions] = sorted_is_owner
        valid[sorted_cells, local_positions] = True
    return faces, is_owner, valid


def _prepare_boundary_gather_tables(
    cell_count: int,
    boundary_owners: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded `(n_cells, max_b_deg)` cell-to-boundary-face tables on host."""
    n_boundary = boundary_owners.shape[0]
    if cell_count == 0 or n_boundary == 0:
        return (
            np.empty((cell_count, 0), dtype=np.int32),
            np.empty((cell_count, 0), dtype=np.bool_),
        )
    bnd_ids = np.arange(n_boundary, dtype=np.int32)
    order = np.lexsort((bnd_ids, boundary_owners))
    sorted_cells = boundary_owners[order]
    sorted_faces = bnd_ids[order]
    counts = np.bincount(sorted_cells, minlength=cell_count)
    max_deg = int(counts.max(initial=0))
    faces = np.zeros((cell_count, max_deg), dtype=np.int32)
    valid = np.zeros((cell_count, max_deg), dtype=np.bool_)
    if sorted_cells.size:
        offsets = np.cumsum(counts) - counts
        local_positions = (
            np.arange(sorted_cells.size, dtype=np.int32) - offsets[sorted_cells]
        )
        faces[sorted_cells, local_positions] = sorted_faces
        valid[sorted_cells, local_positions] = True
    return faces, valid


def _prepare_csr_template(
    cell_count: int,
    interior_owners: np.ndarray,
    interior_neighbors: np.ndarray,
    dtype: np.dtype,
    plan_id: str,
    /,
) -> tuple[bool, np.ndarray | None, np.ndarray, SparseCoordinateOperator]:
    """Build canonical CSR source map and reusable template SparseCoordinateOperator."""
    diag_idx = np.arange(cell_count, dtype=np.int32)
    raw_rows = np.concatenate((diag_idx, interior_owners, interior_neighbors))
    raw_cols = np.concatenate((diag_idx, interior_neighbors, interior_owners))
    order = np.lexsort((raw_cols, raw_rows))
    sorted_rows = raw_rows[order]
    sorted_cols = raw_cols[order]
    is_simple = order.size <= 1 or bool(
        np.all(
            (sorted_rows[1:] != sorted_rows[:-1]) | (sorted_cols[1:] != sorted_cols[:-1])
        )
    )
    if is_simple:
        csr_source_index: np.ndarray | None = order.astype(np.int32)
        inv_order = np.empty((order.size,), dtype=np.int32)
        inv_order[order] = np.arange(order.size, dtype=np.int32)
        diag_csr_slots = inv_order[:cell_count].astype(np.int32)
        relation = EdgeRelation(
            sorted_cols, sorted_rows, source_size=cell_count, target_size=cell_count
        )
        storage_plan = _SparseStoragePlan(relation)
    else:
        csr_source_index = None
        relation = EdgeRelation(
            raw_cols, raw_rows, source_size=cell_count, target_size=cell_count
        )
        storage_plan = _SparseStoragePlan(relation)
        pos_host = np.asarray(storage_plan.positions, dtype=np.int64)
        grp_host = np.asarray(storage_plan.groups, dtype=np.int32)
        diag_csr_slots = np.empty((cell_count,), dtype=np.int32)
        is_diag_pos = pos_host < cell_count
        diag_csr_slots[pos_host[is_diag_pos]] = grp_host[is_diag_pos]
    space = ArraySpace((cell_count,), dtype=dtype, space_id=f"{plan_id}:cell-space")
    template_operator = SparseCoordinateOperator(
        relation,
        jnp.ones((relation.capacity,), dtype=dtype),
        source=space,
        target=space,
        operator_id=f"{plan_id}:operator",
        accumulation_dtype=dtype,
        storage_plan=storage_plan,
    )
    return is_simple, csr_source_index, diag_csr_slots, template_operator


def _validate_sparse_operator_inputs(
    cell_count: int,
    interior_face_count: int,
    diag: Array,
    upper: Array,
    lower: Array,
    operator_id: str | None,
    /,
) -> None:
    if diag.shape != (cell_count,):
        raise ValueError(f"diag must have shape {(cell_count,)}; got {diag.shape}.")
    if upper.shape != (interior_face_count,) or lower.shape != (interior_face_count,):
        raise ValueError(
            "upper and lower must have shape "
            f"{(interior_face_count,)}; got {upper.shape} and {lower.shape}."
        )
    if not (diag.dtype == upper.dtype == lower.dtype):
        raise TypeError("diag, upper, and lower must share one floating dtype.")
    if operator_id is not None and not operator_id:
        raise ValueError("operator_id must be non-empty.")


def _resolve_sparse_operator_id(
    plan_id: str,
    operator: SparseCoordinateOperator,
    dtype_np: np.dtype,
    same_dtype: bool,
    properties: OperatorProperties | None,
    resolved_properties: OperatorProperties,
    operator_id: str | None,
    /,
) -> str:
    if operator_id is not None:
        return operator_id
    if same_dtype and properties is None:
        return operator.operator_id
    return canonical_fingerprint(
        {
            "kind": "collocated-fv-sparse-operator",
            "plan_id": plan_id,
            "dtype": dtype_np.str,
            "properties": _properties_fingerprint_payload(resolved_properties),
        }
    )


def _bind_sparse_operator(
    operator: SparseCoordinateOperator,
    coeffs: Array,
    space: AbstractVectorSpace,
    dtype_np: np.dtype,
    properties: OperatorProperties,
    operator_id: str,
    /,
    *,
    same_dtype: bool,
) -> SparseCoordinateOperator:
    """Rebind coefficients, properties, and ID while reusing prepared gather layouts."""
    del same_dtype
    return operator.with_coefficients(
        coeffs,
        source=space,
        target=space,
        properties=properties,
        operator_id=operator_id,
        accumulation_dtype=dtype_np,
    )


@final
class PreparedFaceCSRAssemblyPlan(StrictModule, NonTrainableState):
    """Host-prepared pure-gather topology plan mapping FV face data to CSR."""

    __strict_contract__ = True

    interior_face_indices: Int32[_InteriorFaceDim]
    boundary_face_indices: Int32[_BoundaryFaceDim]
    interior_owners: Int32[_InteriorFaceDim]
    interior_neighbors: Int32[_InteriorFaceDim]
    boundary_owners: Int32[_BoundaryFaceDim]
    cell_interior_faces: Int32[_CellDim, _InteriorDegreeDim]
    cell_interior_is_owner: Bool[_CellDim, _InteriorDegreeDim]
    cell_interior_valid: Bool[_CellDim, _InteriorDegreeDim]
    cell_boundary_faces: Int32[_CellDim, _BoundaryDegreeDim]
    cell_boundary_valid: Bool[_CellDim, _BoundaryDegreeDim]
    csr_source_index: Int32[_CSRRouteDim] | None
    diag_csr_slots: Int32[_CellDim]
    template_operator: SparseCoordinateOperator
    is_simple_graph: bool = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    face_count: int = eqx.field(static=True)
    interior_face_count: int = eqx.field(static=True)
    boundary_face_count: int = eqx.field(static=True)
    discretization_id: Identifier = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(self, discretization: UnstructuredFiniteVolumeDiscretization) -> None:
        cell_count = discretization.cell_count
        owner_host = np.asarray(discretization.owner_cells, dtype=np.int32)
        neighbor_host = np.asarray(discretization.neighbor_cells, dtype=np.int32)
        face_count = owner_host.shape[0]
        interior_mask = neighbor_host >= 0
        int_faces_host = np.flatnonzero(interior_mask).astype(np.int32)
        bnd_faces_host = np.flatnonzero(~interior_mask).astype(np.int32)
        int_owners_host = owner_host[int_faces_host].astype(np.int32)
        int_neighbors_host = neighbor_host[int_faces_host].astype(np.int32)
        bnd_owners_host = owner_host[bnd_faces_host].astype(np.int32)
        cell_int_faces, cell_int_is_owner, cell_int_valid = (
            _prepare_interior_gather_tables(
                cell_count, int_owners_host, int_neighbors_host
            )
        )
        cell_bnd_faces, cell_bnd_valid = _prepare_boundary_gather_tables(
            cell_count, bnd_owners_host
        )
        coord_dtype = np.dtype(discretization.cell_centers.dtype)
        if not np.issubdtype(coord_dtype, np.floating):
            coord_dtype = np.dtype(np.float64)
        plan_id = canonical_fingerprint(
            {
                "kind": "prepared-face-csr-assembly-plan",
                "discretization": discretization.prepared_id,
                "dtype": coord_dtype.str,
            }
        )
        is_simple, csr_src_host, diag_slots_host, template_op = _prepare_csr_template(
            cell_count, int_owners_host, int_neighbors_host, coord_dtype, plan_id
        )
        self.interior_face_indices = jnp.asarray(int_faces_host, dtype=jnp.int32)
        self.boundary_face_indices = jnp.asarray(bnd_faces_host, dtype=jnp.int32)
        self.interior_owners = jnp.asarray(int_owners_host, dtype=jnp.int32)
        self.interior_neighbors = jnp.asarray(int_neighbors_host, dtype=jnp.int32)
        self.boundary_owners = jnp.asarray(bnd_owners_host, dtype=jnp.int32)
        self.cell_interior_faces = jnp.asarray(cell_int_faces, dtype=jnp.int32)
        self.cell_interior_is_owner = jnp.asarray(cell_int_is_owner, dtype=jnp.bool_)
        self.cell_interior_valid = jnp.asarray(cell_int_valid, dtype=jnp.bool_)
        self.cell_boundary_faces = jnp.asarray(cell_bnd_faces, dtype=jnp.int32)
        self.cell_boundary_valid = jnp.asarray(cell_bnd_valid, dtype=jnp.bool_)
        self.csr_source_index = (
            None if csr_src_host is None else jnp.asarray(csr_src_host, dtype=jnp.int32)
        )
        self.diag_csr_slots = jnp.asarray(diag_slots_host, dtype=jnp.int32)
        self.template_operator = template_op
        self.is_simple_graph = is_simple
        self.cell_count = cell_count
        self.face_count = face_count
        self.interior_face_count = int_faces_host.shape[0]
        self.boundary_face_count = bnd_faces_host.shape[0]
        self.discretization_id = discretization.prepared_id
        self.plan_id = plan_id

    @classmethod
    @checked
    def from_discretization(
        cls, discretization: UnstructuredFiniteVolumeDiscretization
    ) -> PreparedFaceCSRAssemblyPlan:
        """Prepare a face-to-CSR assembly plan from one unstructured FV mesh."""
        return cls(discretization)

    @classmethod
    @checked
    def from_operators(
        cls, operators: PreparedUnstructuredCollocatedOperators
    ) -> PreparedFaceCSRAssemblyPlan:
        """Prepare a face-to-CSR assembly plan from prepared collocated operators."""
        return cls(operators.discretization)

    @checked
    def build_sparse_operator(
        self,
        diag: Float[_CellDim],
        upper: Float[_InteriorFaceDim],
        lower: Float[_InteriorFaceDim],
        *,
        properties: OperatorProperties | None = None,
        operator_id: str | None = None,
    ) -> SparseCoordinateOperator:
        """Bind `(diag, upper, lower)` onto the reusable CSR template operator."""
        _validate_sparse_operator_inputs(
            self.cell_count,
            self.interior_face_count,
            diag,
            upper,
            lower,
            operator_id,
        )
        raw = jnp.concatenate((diag, upper, lower))
        coeffs = (
            raw[self.csr_source_index]
            if self.is_simple_graph and self.csr_source_index is not None
            else raw
        )
        operator = self.template_operator
        dtype_np = np.dtype(coeffs.dtype)
        same_dtype = dtype_np == np.dtype(operator.coefficients.dtype)
        if same_dtype and properties is None and operator_id is None:
            return eqx.tree_at(lambda op: op.coefficients, operator, coeffs)
        properties_ = operator.properties if properties is None else properties
        operator_id_ = _resolve_sparse_operator_id(
            self.plan_id,
            operator,
            dtype_np,
            same_dtype,
            properties,
            properties_,
            operator_id,
        )
        space: AbstractVectorSpace = (
            operator.source
            if same_dtype
            else ArraySpace(
                (self.cell_count,),
                dtype=dtype_np,
                space_id=f"{self.plan_id}:cell-space:{dtype_np.name}",
            )
        )
        return _bind_sparse_operator(
            operator,
            coeffs,
            space,
            dtype_np,
            properties_,
            operator_id_,
            same_dtype=same_dtype,
        )


@final
class MomentumCouplingData(StrictModule):
    """Collocated Rhie--Chow momentum diagonal and explicit off-diagonal split."""

    __strict_contract__ = True

    a_diag: Float[_CellDim]
    r_au: Float[_CellDim]
    h_field: Float[_CellDim, _SpatialDim]
    h_by_a: Float[_CellDim, _SpatialDim]


@final
class AssembledFVSystem(StrictModule):
    """Immutable face-indexed finite-volume linear system ``A phi = b``."""

    __strict_contract__ = True

    diag: Float[_CellDim]
    upper: Float[_InteriorFaceDim]
    lower: Float[_InteriorFaceDim]
    rhs: Float[_CellDim, _FieldTailDims]
    diag_component_offset: Float[_CellDim, _SpatialDim] | None
    face_flux_correction: Float[_InteriorFaceDim, _FieldTailDims] | None
    boundary_diag: Float[_BoundaryFaceDim]
    boundary_rhs: Float[_BoundaryFaceDim, _FieldTailDims]
    plan: PreparedFaceCSRAssemblyPlan = fixed_field()

    @checked
    def __init__(
        self,
        diag: Float[_CellDim],
        upper: Float[_InteriorFaceDim],
        lower: Float[_InteriorFaceDim],
        rhs: Float[_CellDim, _FieldTailDims],
        diag_component_offset: Float[_CellDim, _SpatialDim] | None,
        face_flux_correction: Float[_InteriorFaceDim, _FieldTailDims] | None,
        boundary_diag: Float[_BoundaryFaceDim],
        boundary_rhs: Float[_BoundaryFaceDim, _FieldTailDims],
        plan: PreparedFaceCSRAssemblyPlan,
    ) -> None:
        if rhs.ndim not in (1, 2):
            raise ValueError(
                f"rhs must be rank-1 scalar or rank-2 vector; got shape {rhs.shape}."
            )
        n_cells = plan.cell_count
        n_int = plan.interior_face_count
        n_bnd = plan.boundary_face_count
        tail = rhs.shape[1:]
        if diag.shape != (n_cells,) or rhs.shape[0] != n_cells:
            raise ValueError(
                f"diag and rhs leading dimension must equal cell_count ({n_cells})."
            )
        if upper.shape != (n_int,) or lower.shape != (n_int,):
            raise ValueError(
                f"upper and lower must have shape {(n_int,)}; "
                f"got {upper.shape} and {lower.shape}."
            )
        if boundary_diag.shape != (n_bnd,) or boundary_rhs.shape != (n_bnd, *tail):
            raise ValueError(
                "boundary_diag and boundary_rhs must match plan boundary face count "
                f"{n_bnd} and field tail {tail}."
            )
        dtype = diag.dtype
        if not (
            upper.dtype == dtype
            and lower.dtype == dtype
            and rhs.dtype == dtype
            and boundary_diag.dtype == dtype
            and boundary_rhs.dtype == dtype
        ):
            raise TypeError("All AssembledFVSystem arrays must share one floating dtype.")
        if diag_component_offset is not None:
            if rhs.ndim != 2 or diag_component_offset.shape != rhs.shape:
                raise ValueError(
                    "diag_component_offset requires a rank-2 vector rhs with matching "
                    f"shape; got {diag_component_offset.shape} vs {rhs.shape}."
                )
            if diag_component_offset.dtype != dtype:
                raise TypeError(
                    "diag_component_offset must share the system floating dtype."
                )
        if face_flux_correction is not None:
            if face_flux_correction.shape != (n_int, *tail):
                raise ValueError(
                    f"face_flux_correction must have shape {(n_int, *tail)}; "
                    f"got {face_flux_correction.shape}."
                )
            if face_flux_correction.dtype != dtype:
                raise TypeError(
                    "face_flux_correction must share the system floating dtype."
                )
        self.diag = diag
        self.upper = upper
        self.lower = lower
        self.rhs = rhs
        self.diag_component_offset = diag_component_offset
        self.face_flux_correction = face_flux_correction
        self.boundary_diag = boundary_diag
        self.boundary_rhs = boundary_rhs
        self.plan = plan


# ---------------------------------------------------------------------------
# Atomic-free cell-centric gather helpers
# ---------------------------------------------------------------------------


def _gather_cell_interior_sum(
    plan: PreparedFaceCSRAssemblyPlan,
    owner_values: Array,
    neighbor_values: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Sum interior-face owner/neighbor contributions onto cells without atomics."""
    indices = plan.cell_interior_faces
    cell_count, max_deg = indices.shape
    tail = owner_values.shape[1:]
    if max_deg == 0:
        return jnp.zeros((cell_count, *tail), dtype=dtype)
    tail_ones = (1,) * len(tail)
    is_owner = plan.cell_interior_is_owner.reshape((cell_count, max_deg, *tail_ones))
    valid = plan.cell_interior_valid.reshape((cell_count, max_deg, *tail_ones))
    gathered = jnp.where(is_owner, owner_values[indices], neighbor_values[indices])
    masked = jnp.where(valid, gathered, jnp.zeros((), dtype=dtype))
    return jnp.sum(masked, axis=1)


def _gather_cell_boundary_sum(
    plan: PreparedFaceCSRAssemblyPlan,
    boundary_values: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Sum boundary-face contributions onto owner cells without atomics."""
    indices = plan.cell_boundary_faces
    cell_count, max_deg = indices.shape
    tail = boundary_values.shape[1:]
    if max_deg == 0:
        return jnp.zeros((cell_count, *tail), dtype=dtype)
    tail_ones = (1,) * len(tail)
    valid = plan.cell_boundary_valid.reshape((cell_count, max_deg, *tail_ones))
    masked = jnp.where(valid, boundary_values[indices], jnp.zeros((), dtype=dtype))
    return jnp.sum(masked, axis=1)


def _all_face_boundary_values(
    plan: PreparedFaceCSRAssemblyPlan,
    bdata: EvaluatedFVBoundaryData,
    tail: tuple[int, ...],
    dtype: jnp.dtype,
    /,
) -> Array:
    """Place evaluated boundary values into an all-face `(n_faces, *tail)` tensor."""
    out = jnp.zeros((plan.face_count, *tail), dtype=dtype)
    if plan.boundary_face_count == 0:
        return out
    return out.at[plan.boundary_face_indices].set(
        bdata.value.astype(dtype), indices_are_sorted=True, unique_indices=True
    )


# ---------------------------------------------------------------------------
# Pure algebraic operations on AssembledFVSystem
# ---------------------------------------------------------------------------


@checked
def to_sparse_operator(
    system: AssembledFVSystem,
    *,
    properties: OperatorProperties | None = None,
    operator_id: str | None = None,
) -> SparseCoordinateOperator:
    """Materialize the scalar ``SparseCoordinateOperator`` sharing CSR topology."""
    return system.plan.build_sparse_operator(
        system.diag,
        system.upper,
        system.lower,
        properties=properties,
        operator_id=operator_id,
    )


@checked
def to_component_sparse_operator(
    system: AssembledFVSystem,
    component_index: int,
    *,
    properties: OperatorProperties | None = None,
    operator_id: str | None = None,
) -> SparseCoordinateOperator:
    """Materialize one vector-component operator including any slip diagonal offset."""
    if isinstance(component_index, bool):
        raise TypeError("component_index must be an int, not bool.")
    n_components = 1 if system.rhs.ndim == 1 else system.rhs.shape[1]
    if component_index < 0 or component_index >= n_components:
        raise ValueError(
            f"component_index {component_index} out of range [0, {n_components})."
        )
    if system.diag_component_offset is not None:
        diag = system.diag + system.diag_component_offset[:, component_index]
    else:
        diag = system.diag
    return system.plan.build_sparse_operator(
        diag,
        system.upper,
        system.lower,
        properties=properties,
        operator_id=operator_id,
    )


@checked
def relax_matrix(
    system: AssembledFVSystem,
    previous_field: ArrayLike,
    alpha: ArrayLike,
) -> AssembledFVSystem:
    """Apply Patankar/OpenFOAM diagonal-dominance-preserving matrix under-relaxation."""
    dtype = system.diag.dtype
    prev = jnp.asarray(previous_field, dtype=dtype)
    if prev.shape != system.rhs.shape:
        raise ValueError(
            f"previous_field must have shape {system.rhs.shape}; got {prev.shape}."
        )
    alpha_arr = _as_real_scalar(alpha, "alpha").astype(dtype)
    if not isinstance(alpha_arr, jax.core.Tracer):
        alpha_val = float(np.asarray(alpha_arr))
        if alpha_val > 1.0:
            raise ValueError("Relaxation factor alpha must lie in (0, 1] or be <= 0.")
        if alpha_val <= 0.0 or alpha_val == 1.0:
            return system
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    alpha_arr = eqx.error_if(
        alpha_arr,
        ~jnp.isfinite(alpha_arr) | (alpha_arr > one),
        "Relaxation factor alpha must be finite and <= 1.",
    )
    active = (alpha_arr > zero) & (alpha_arr < one)
    safe_alpha = jnp.where(active, alpha_arr, one)
    sum_off = _gather_cell_interior_sum(
        system.plan, jnp.abs(system.upper), jnp.abs(system.lower), dtype
    )
    d_dom = jnp.maximum(jnp.abs(system.diag), sum_off)
    conv = jnp.where(jnp.sum(system.diag) >= zero, one, -one)
    d_rel = conv * (d_dom / safe_alpha)
    delta_d = d_rel - system.diag
    delta_rhs = delta_d[:, None] if system.rhs.ndim == 2 else delta_d
    rhs_rel = system.rhs + delta_rhs * prev
    diag_out = jnp.where(active, d_rel, system.diag)
    rhs_out = jnp.where(active, rhs_rel, system.rhs)
    return eqx.tree_at(lambda s: (s.diag, s.rhs), system, (diag_out, rhs_out))


def relax_field(
    current: ArrayLike,
    previous: ArrayLike,
    alpha: ArrayLike,
) -> Array:
    """Apply explicit field under-relaxation with exact no-op at ``alpha <= 0`` or ``1``."""
    curr = jnp.asarray(current)
    if not jnp.issubdtype(curr.dtype, jnp.inexact):
        curr = curr.astype(inexact_result_type(curr))
    dtype = curr.dtype
    prev = jnp.asarray(previous, dtype=dtype)
    if prev.shape != curr.shape:
        raise ValueError(f"previous must have shape {curr.shape}; got {prev.shape}.")
    alpha_arr = _as_real_scalar(alpha, "alpha").astype(dtype)
    if not isinstance(alpha_arr, jax.core.Tracer):
        alpha_val = float(np.asarray(alpha_arr))
        if alpha_val <= 0.0 or alpha_val == 1.0:
            return curr
        return prev + alpha_arr * (curr - prev)
    alpha_arr = eqx.error_if(
        alpha_arr,
        ~jnp.isfinite(alpha_arr),
        "Relaxation factor alpha must be finite.",
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active = (alpha_arr > zero) & (alpha_arr != one)
    return jnp.where(active, prev + alpha_arr * (curr - prev), curr)


@checked
def pin_reference_cell(
    system: AssembledFVSystem,
    cell_index: int,
    reference_value: ArrayLike,
) -> AssembledFVSystem:
    """Apply a symmetric soft reference-cell gauge pin preserving SPD structure."""
    if isinstance(cell_index, bool):
        raise TypeError("cell_index must be an int, not bool.")
    if cell_index < 0 or cell_index >= system.plan.cell_count:
        raise ValueError(
            f"cell_index {cell_index} out of range [0, {system.plan.cell_count})."
        )
    dtype = system.diag.dtype
    ref = _as_real_floating_array(reference_value, "reference_value").astype(dtype)
    target_shape = system.rhs.shape[1:]
    if ref.ndim == 0:
        ref_val = jnp.broadcast_to(ref, target_shape)
    elif ref.shape == target_shape:
        ref_val = ref
    else:
        raise ValueError(
            f"reference_value must be scalar or have shape {target_shape}; "
            f"got {ref.shape}."
        )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    diag_c = system.diag[cell_index]
    pin_weight = jnp.where(diag_c != zero, diag_c, one)
    new_rhs = system.rhs.at[cell_index].add(pin_weight * ref_val)
    new_diag = system.diag.at[cell_index].add(pin_weight)
    return eqx.tree_at(lambda s: (s.diag, s.rhs), system, (new_diag, new_rhs))


@checked
def pin_cells(
    system: AssembledFVSystem,
    mask: ArrayLike,
    values: ArrayLike,
) -> AssembledFVSystem:
    """Enforce cell Dirichlet values via exact symmetric row+column elimination."""
    plan = system.plan
    dtype = system.diag.dtype
    if isinstance(mask, (str, bytes, Mapping)):
        raise TypeError(f"mask must be a boolean array; got {type(mask).__name__}.")
    mask_arr = jnp.asarray(mask)
    if not jnp.issubdtype(mask_arr.dtype, jnp.bool_):
        raise TypeError(f"mask must have boolean dtype; got dtype {mask_arr.dtype}.")
    if mask_arr.shape != (plan.cell_count,):
        raise ValueError(
            f"mask must have shape {(plan.cell_count,)}; got {mask_arr.shape}."
        )
    val_arr = _as_real_floating_array(values, "values").astype(dtype)
    if val_arr.ndim == 0:
        val_arr = jnp.broadcast_to(val_arr, system.rhs.shape)
    elif val_arr.shape != system.rhs.shape:
        raise ValueError(
            f"values must be scalar or have shape {system.rhs.shape}; "
            f"got {val_arr.shape}."
        )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tail_ones = (1,) * (system.rhs.ndim - 1)
    if plan.interior_face_count > 0:
        own = plan.interior_owners
        nei = plan.interior_neighbors
        mask_own = mask_arr[own]
        mask_nei = mask_arr[nei]
        upper_bc = system.upper.reshape((plan.interior_face_count, *tail_ones))
        lower_bc = system.lower.reshape((plan.interior_face_count, *tail_ones))
        own_reloc = jnp.where(
            mask_nei.reshape((plan.interior_face_count, *tail_ones)),
            upper_bc * val_arr[nei],
            zero,
        )
        nei_reloc = jnp.where(
            mask_own.reshape((plan.interior_face_count, *tail_ones)),
            lower_bc * val_arr[own],
            zero,
        )
        reloc = _gather_cell_interior_sum(plan, own_reloc, nei_reloc, dtype)
        touches_pinned = mask_own | mask_nei
        new_upper = jnp.where(touches_pinned, zero, system.upper)
        new_lower = jnp.where(touches_pinned, zero, system.lower)
    else:
        reloc = jnp.zeros_like(system.rhs)
        new_upper = system.upper
        new_lower = system.lower
    rhs_unpinned = system.rhs - reloc
    pinned_diag = jnp.where(system.diag != zero, system.diag, one)
    new_diag = jnp.where(mask_arr, pinned_diag, system.diag)
    mask_rhs = mask_arr.reshape((plan.cell_count, *tail_ones))
    diag_rhs = new_diag.reshape((plan.cell_count, *tail_ones))
    new_rhs = jnp.where(mask_rhs, diag_rhs * val_arr, rhs_unpinned)
    if system.diag_component_offset is not None:
        new_offset: Array | None = jnp.where(
            mask_arr[:, None], zero, system.diag_component_offset
        )
        return eqx.tree_at(
            lambda s: (s.diag, s.upper, s.lower, s.rhs, s.diag_component_offset),
            system,
            (new_diag, new_upper, new_lower, new_rhs, new_offset),
        )
    return eqx.tree_at(
        lambda s: (s.diag, s.upper, s.lower, s.rhs),
        system,
        (new_diag, new_upper, new_lower, new_rhs),
    )


@checked
def extract_momentum_coupling(
    system: AssembledFVSystem,
    velocity: ArrayLike,
    volumes: ArrayLike,
) -> MomentumCouplingData:
    """Extract collocated Rhie--Chow ``(A, 1/A, H, H/A)`` fields without atomics."""
    if system.rhs.ndim != 2:
        raise ValueError(
            "extract_momentum_coupling requires a rank-2 vector momentum system; "
            f"got rhs shape {system.rhs.shape}."
        )
    plan = system.plan
    dtype = system.diag.dtype
    vel = _as_real_floating_array(velocity, "velocity").astype(dtype)
    if vel.shape != system.rhs.shape:
        raise ValueError(f"velocity must have shape {system.rhs.shape}; got {vel.shape}.")
    vol = _as_real_floating_array(volumes, "volumes").astype(dtype)
    if vol.shape != (plan.cell_count,):
        raise ValueError(
            f"volumes must have shape {(plan.cell_count,)}; got {vol.shape}."
        )
    vol = eqx.error_if(
        vol,
        jnp.any(~jnp.isfinite(vol) | (vol <= jnp.asarray(0.0, dtype=dtype))),
        "Cell volumes must be positive and finite.",
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    floor = _floor_for_dtype(dtype)
    if plan.interior_face_count > 0:
        own_contrib = system.upper[:, None] * vel[plan.interior_neighbors]
        nei_contrib = system.lower[:, None] * vel[plan.interior_owners]
        offdiag_u = _gather_cell_interior_sum(plan, own_contrib, nei_contrib, dtype)
    else:
        offdiag_u = jnp.zeros_like(vel)
    if system.diag_component_offset is not None:
        offset_u = system.diag_component_offset * vel
    else:
        offset_u = jnp.zeros_like(vel)
    a_diag = system.diag / vol
    nonzero = jnp.abs(system.diag) > floor
    safe_diag = jnp.where(nonzero, system.diag, one)
    r_au = jnp.where(nonzero, vol / safe_diag, zero)
    h_field = (system.rhs - offdiag_u - offset_u) / vol[:, None]
    h_by_a = h_field * r_au[:, None]
    return MomentumCouplingData(a_diag=a_diag, r_au=r_au, h_field=h_field, h_by_a=h_by_a)


@checked
def reconstruct_pressure_face_flux(
    system: AssembledFVSystem,
    pressure: ArrayLike,
    operators: PreparedUnstructuredCollocatedOperators,
) -> Array:
    """Reconstruct conservative all-face pressure flux ``phi_p`` matching ``A p``."""
    plan = system.plan
    if operators.discretization.prepared_id != plan.discretization_id:
        raise ValueError(
            "operators belongs to a different discretization than system.plan."
        )
    if system.rhs.ndim != 1:
        raise ValueError(
            "reconstruct_pressure_face_flux requires a scalar pressure system; "
            f"got rhs shape {system.rhs.shape}."
        )
    dtype = system.diag.dtype
    p = operators.validate_cell_scalar(pressure, "Pressure").astype(dtype)
    phi_p = jnp.zeros((plan.face_count,), dtype=dtype)
    if plan.interior_face_count > 0:
        phi_int = -(
            system.upper * p[plan.interior_neighbors]
            - system.lower * p[plan.interior_owners]
        )
        if system.face_flux_correction is not None:
            phi_int = phi_int + system.face_flux_correction
        phi_p = phi_p.at[plan.interior_face_indices].set(
            phi_int, indices_are_sorted=True, unique_indices=True
        )
    if plan.boundary_face_count > 0:
        phi_bnd = system.boundary_rhs - system.boundary_diag * p[plan.boundary_owners]
        phi_p = phi_p.at[plan.boundary_face_indices].set(
            phi_bnd, indices_are_sorted=True, unique_indices=True
        )
    return phi_p


# ---------------------------------------------------------------------------
# Declarative FVM term descriptors
# ---------------------------------------------------------------------------


def _parse_optional_positive_dt(dt: ArrayLike | None, /) -> Array | None:
    if dt is None:
        return None
    dt_arr = _as_real_scalar(dt, "dt")
    if not isinstance(dt_arr, jax.core.Tracer) and float(np.asarray(dt_arr)) <= 0.0:
        raise ValueError("dt must be strictly positive.")
    return dt_arr


def _parse_optional_temporal_field(value: ArrayLike | None, name: str, /) -> Array | None:
    if value is None:
        return None
    arr = _as_real_floating_array(value, name)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be rank-1 or rank-2; got shape {arr.shape}.")
    return arr


def _parse_optional_temporal_density(
    value: ArrayLike | None, name: str, /
) -> Array | None:
    if value is None:
        return None
    arr = _as_real_floating_array(value, name)
    if arr.ndim not in (0, 1):
        raise ValueError(f"{name} must be scalar or rank-1; got shape {arr.shape}.")
    return arr


@final
class FVTemporalTerm(StrictModule):
    """Temporal derivative term ``d(rho phi)/dt`` integrated over cell volumes.

    Supported schemes:

    - ``"steady-state"``: contributes zero to diagonal and RHS.
    - ``"bdf1"``: two-level backward Euler storage
      ``(V / dt) (rho phi - rho^0 phi^0)``.
    - ``"bdf2"``: three-level BDF2 storage
      ``(V / dt) (1.5 rho phi - 2 rho^0 phi^0 + 0.5 rho^{00} phi^{00})`` when
      ``history_depth >= 2`` (requiring ``previous2``), automatically falling back
      to BDF1 during startup (``history_depth < 2``) without host synchronization
      when ``history_depth`` is traced.
    - ``"crank-nicolson"``: uses the two-level storage split
      ``(V / dt) (rho phi - rho^0 phi^0)``; callers building full Crank--Nicolson
      time integration scale implicit spatial terms by ``0.5`` and supply the
      old-time ``0.5`` spatial residual via ``FVExplicitSourceTerm``.
    """

    __strict_contract__ = True

    scheme: TemporalSchemeKind = eqx.field(static=True)
    dt: Float[Scalar] | None
    previous: Float[_CellDim, _FieldTailDims] | None
    previous2: Float[_CellDim, _FieldTailDims] | None
    history_depth: Int32[Scalar]
    density: Float[AnyShape] | None
    previous_density: Float[AnyShape] | None
    previous2_density: Float[AnyShape] | None
    scale: Float[Scalar]

    def __init__(
        self,
        scheme: TemporalSchemeKind = "bdf1",
        dt: ArrayLike | None = None,
        previous: ArrayLike | None = None,
        previous2: ArrayLike | None = None,
        history_depth: int | ArrayLike = 1,
        density: ArrayLike | None = None,
        previous_density: ArrayLike | None = None,
        previous2_density: ArrayLike | None = None,
        scale: ArrayLike = 1.0,
    ) -> None:
        scheme_ = parse(scheme, TemporalSchemeKind, "scheme")
        concrete_depth, depth_raw = _parse_history_depth(history_depth)
        if concrete_depth is None:
            depth_raw = eqx.error_if(
                depth_raw,
                depth_raw < jnp.asarray(0, dtype=depth_raw.dtype),
                "history_depth must be nonnegative.",
            )
            depth_arr = depth_raw.astype(jnp.int32)
        else:
            depth_arr = depth_raw
        dt_arr = _parse_optional_positive_dt(dt)
        prev_arr = _parse_optional_temporal_field(previous, "previous")
        prev2_arr = _parse_optional_temporal_field(previous2, "previous2")
        if scheme_ != "steady-state" and (dt_arr is None or prev_arr is None):
            raise ValueError(
                f"FVTemporalTerm with scheme={scheme_!r} requires dt and previous."
            )
        if (
            scheme_ == "bdf2"
            and concrete_depth is not None
            and concrete_depth >= 2
            and prev2_arr is None
        ):
            raise ValueError(
                "BDF2 FVTemporalTerm with history_depth >= 2 requires previous2."
            )
        self.scheme = scheme_
        self.dt = dt_arr
        self.previous = prev_arr
        self.previous2 = prev2_arr
        self.history_depth = depth_arr
        self.density = _parse_optional_temporal_density(density, "density")
        self.previous_density = _parse_optional_temporal_density(
            previous_density, "previous_density"
        )
        self.previous2_density = _parse_optional_temporal_density(
            previous2_density, "previous2_density"
        )
        self.scale = _as_real_scalar(scale, "scale")


@final
class FVConvectionTerm(StrictModule):
    """Conservative convection term ``div(F phi)`` with deferred high-order splits.

    Boundary faces use the evaluated Robin representation
    ``phi_b = f_D * ref_value + (1 - f_D) * (phi_P + ref_grad / delta_b)``.
    On impermeable ``SlipFVBoundary`` and ``SymmetryFVBoundary`` walls (where
    ``f_D == 0``), physical zero-penetration requires zero normal ``face_flux``;
    if a nonzero ``face_flux`` is supplied on such a patch, the face convects the
    owner value (plus any deferred ``ref_grad / delta_b`` in ``"deferred"`` mode)
    rather than projecting ``phi_P`` onto the wall tangent.
    """

    __strict_contract__ = True

    face_flux: Float[_FaceDim]
    scheme: ConvectionSchemeKind = eqx.field(static=True)
    bounded: bool = eqx.field(static=True)
    limiter_coeff: float = eqx.field(static=True)
    gradient_scheme: GradientSchemeKind = eqx.field(static=True)
    gradient_limiter: GradientLimiterKind = eqx.field(static=True)
    skewness_corrected: bool = eqx.field(static=True)
    scale: Float[Scalar]

    def __init__(
        self,
        face_flux: ArrayLike,
        scheme: ConvectionSchemeKind = "upwind",
        bounded: bool = False,
        limiter_coeff: float = 1.0,
        gradient_scheme: GradientSchemeKind = "gauss-green",
        gradient_limiter: GradientLimiterKind = "barth-jespersen",
        skewness_corrected: bool = False,
        scale: ArrayLike = 1.0,
    ) -> None:
        flux = _as_real_floating_array(face_flux, "face_flux")
        if flux.ndim != 1:
            raise ValueError(
                f"face_flux must be a rank-1 face array; got shape {flux.shape}."
            )
        lim = _require_real_float(limiter_coeff, "limiter_coeff")
        if not np.isfinite(lim) or lim <= 0.0:
            raise ValueError("limiter_coeff must be positive and finite.")
        self.face_flux = flux
        self.scheme = parse(scheme, ConvectionSchemeKind, "scheme")
        self.bounded = _validate_bool_flag(bounded, "bounded")
        self.limiter_coeff = lim
        self.gradient_scheme = parse(
            gradient_scheme, GradientSchemeKind, "gradient_scheme"
        )
        self.gradient_limiter = parse(
            gradient_limiter, GradientLimiterKind, "gradient_limiter"
        )
        self.skewness_corrected = _validate_bool_flag(
            skewness_corrected, "skewness_corrected"
        )
        self.scale = _as_real_scalar(scale, "scale")


@final
class FVDiffusionTerm(StrictModule):
    """Positive-definite diffusion term ``-div(gamma grad(phi))``."""

    __strict_contract__ = True

    face_diffusivity: Float[AnyShape]
    sn_grad: FaceNormalGradientKind = eqx.field(static=True)
    limit_coeff: float = eqx.field(static=True)
    gradient_scheme: GradientSchemeKind = eqx.field(static=True)
    keep_face_flux_correction: bool = eqx.field(static=True)
    scale: Float[Scalar]

    def __init__(
        self,
        face_diffusivity: ArrayLike,
        sn_grad: FaceNormalGradientKind = "corrected",
        limit_coeff: float = 0.5,
        gradient_scheme: GradientSchemeKind = "gauss-green",
        keep_face_flux_correction: bool = False,
        scale: ArrayLike = 1.0,
    ) -> None:
        diff = _as_real_floating_array(face_diffusivity, "face_diffusivity")
        if diff.ndim not in (0, 1):
            raise ValueError(
                f"face_diffusivity must be scalar or rank-1; got shape {diff.shape}."
            )
        psi = _require_real_float(limit_coeff, "limit_coeff")
        if not np.isfinite(psi) or psi < 0.0 or psi > 1.0:
            raise ValueError("limit_coeff must be finite and lie in [0, 1].")
        self.face_diffusivity = diff
        self.sn_grad = parse(sn_grad, FaceNormalGradientKind, "sn_grad")
        self.limit_coeff = psi
        self.gradient_scheme = parse(
            gradient_scheme, GradientSchemeKind, "gradient_scheme"
        )
        self.keep_face_flux_correction = _validate_bool_flag(
            keep_face_flux_correction, "keep_face_flux_correction"
        )
        self.scale = _as_real_scalar(scale, "scale")


@final
class FVLinearSourceTerm(StrictModule):
    """Volume-integrated linear source ``+c V phi`` with implicit/explicit/SuSp split."""

    __strict_contract__ = True

    coeff: Float[AnyShape]
    mode: LinearSourceMode = eqx.field(static=True)
    scale: Float[Scalar]

    def __init__(
        self,
        coeff: ArrayLike,
        mode: LinearSourceMode = "implicit",
        scale: ArrayLike = 1.0,
    ) -> None:
        coeff_arr = _as_real_floating_array(coeff, "coeff")
        if coeff_arr.ndim not in (0, 1):
            raise ValueError(
                f"coeff must be scalar or rank-1; got shape {coeff_arr.shape}."
            )
        self.coeff = coeff_arr
        self.mode = parse(mode, LinearSourceMode, "mode")
        self.scale = _as_real_scalar(scale, "scale")


@final
class FVExplicitSourceTerm(StrictModule):
    """Explicit RHS source term, optionally already integrated over cell volumes."""

    __strict_contract__ = True

    source: Float[AnyShape]
    integrated: bool = eqx.field(static=True)
    scale: Float[Scalar]

    def __init__(
        self,
        source: ArrayLike,
        integrated: bool = False,
        scale: ArrayLike = 1.0,
    ) -> None:
        src = _as_real_floating_array(source, "source")
        if src.ndim not in (0, 1, 2):
            raise ValueError(
                f"source must be scalar, rank-1, or rank-2; got shape {src.shape}."
            )
        self.source = src
        self.integrated = _validate_bool_flag(integrated, "integrated")
        self.scale = _as_real_scalar(scale, "scale")


type UnstructuredFVTerm = (
    FVTemporalTerm
    | FVConvectionTerm
    | FVDiffusionTerm
    | FVLinearSourceTerm
    | FVExplicitSourceTerm
)

_FV_TERM_TYPES = (
    FVTemporalTerm,
    FVConvectionTerm,
    FVDiffusionTerm,
    FVLinearSourceTerm,
    FVExplicitSourceTerm,
)


# ---------------------------------------------------------------------------
# Term accumulation kernels (atomic-free, JIT/AD-safe)
# ---------------------------------------------------------------------------


def _accumulate_bdf2_temporal_term(
    term: FVTemporalTerm,
    field_shape: tuple[int, ...],
    vol_over_dt: Array,
    rho: Array,
    rho0: Array,
    prev: Array,
    diag: Array,
    rhs: Array,
    diag_bdf1: Array,
    rhs_bdf1: Array,
    /,
) -> tuple[Array, Array]:
    """Blend BDF2 vs BDF1 temporal contributions without synchronizing traced depth."""
    two_i = jnp.asarray(2, dtype=jnp.int32)
    if term.previous2 is None:
        if (
            not isinstance(term.history_depth, jax.core.Tracer)
            and int(np.asarray(term.history_depth).item()) >= 2
        ):
            raise ValueError(
                "BDF2 FVTemporalTerm with history_depth >= 2 requires previous2."
            )
        diag_checked = eqx.error_if(
            diag_bdf1,
            term.history_depth >= two_i,
            "BDF2 FVTemporalTerm with history_depth >= 2 requires previous2.",
        )
        return diag_checked, rhs_bdf1
    dtype = diag.dtype
    cell_count = field_shape[0]
    tail_ones = (1,) * (len(field_shape) - 1)
    prev2 = term.previous2.astype(dtype)
    if prev2.shape != field_shape:
        raise ValueError(
            f"FVTemporalTerm.previous2 shape {prev2.shape} must match field "
            f"shape {field_shape}."
        )
    rho00 = (
        rho0
        if term.previous2_density is None
        else _broadcast_cell_scalar(
            term.previous2_density, cell_count, dtype, "previous2_density"
        )
    )
    c_curr = jnp.asarray(1.5, dtype=dtype)
    c_old = jnp.asarray(2.0, dtype=dtype)
    c_old2 = jnp.asarray(0.5, dtype=dtype)
    diag_bdf2 = diag + c_curr * vol_over_dt * rho
    rhs_factor = vol_over_dt.reshape((cell_count, *tail_ones))
    rho0_bc = rho0.reshape((cell_count, *tail_ones))
    rho00_bc = rho00.reshape((cell_count, *tail_ones))
    rhs_bdf2 = rhs + rhs_factor * (c_old * rho0_bc * prev - c_old2 * rho00_bc * prev2)
    use_bdf2 = term.history_depth >= two_i
    return jnp.where(use_bdf2, diag_bdf2, diag_bdf1), jnp.where(
        use_bdf2, rhs_bdf2, rhs_bdf1
    )


def _accumulate_temporal_term(
    term: FVTemporalTerm,
    volumes: Array,
    field_shape: tuple[int, ...],
    diag: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array]:
    dtype = diag.dtype
    diag = eqx.error_if(
        diag,
        term.history_depth < jnp.asarray(0, dtype=jnp.int32),
        "history_depth must be nonnegative.",
    )
    match term.scheme:
        case "steady-state":
            return diag, rhs
        case "bdf1" | "crank-nicolson" | "bdf2":
            pass
        case _ as unreachable:
            assert_never(unreachable)
    if term.dt is None or term.previous is None:
        raise ValueError(f"Temporal scheme {term.scheme!r} requires dt and previous.")
    cell_count = volumes.shape[0]
    dt = term.dt.astype(dtype)
    dt = eqx.error_if(
        dt,
        ~jnp.isfinite(dt) | (dt <= jnp.asarray(0.0, dtype=dtype)),
        "Time step dt must be positive and finite.",
    )
    prev = term.previous.astype(dtype)
    if prev.shape != field_shape:
        raise ValueError(
            f"FVTemporalTerm.previous shape {prev.shape} must match field shape "
            f"{field_shape}."
        )
    scale = term.scale.astype(dtype)
    rho = _broadcast_cell_scalar(term.density, cell_count, dtype, "density")
    rho0 = (
        rho
        if term.previous_density is None
        else _broadcast_cell_scalar(
            term.previous_density, cell_count, dtype, "previous_density"
        )
    )
    vol_over_dt = scale * volumes / dt
    tail_ones = (1,) * (len(field_shape) - 1)
    diag_bdf1 = diag + vol_over_dt * rho
    rhs_bdf1 = rhs + (vol_over_dt * rho0).reshape((cell_count, *tail_ones)) * prev
    if term.scheme == "bdf2":
        return _accumulate_bdf2_temporal_term(
            term,
            field_shape,
            vol_over_dt,
            rho,
            rho0,
            prev,
            diag,
            rhs,
            diag_bdf1,
            rhs_bdf1,
        )
    return diag_bdf1, rhs_bdf1


def _accumulate_convection_term(
    term: FVConvectionTerm,
    plan: PreparedFaceCSRAssemblyPlan,
    operators: PreparedUnstructuredCollocatedOperators,
    field: Array,
    bdata: EvaluatedFVBoundaryData,
    all_face_bvals: Array,
    diag: Array,
    upper: Array,
    lower: Array,
    rhs: Array,
    boundary_diag: Array,
    boundary_rhs: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    dtype = diag.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    scale = term.scale.astype(dtype)
    flux = operators.validate_face_scalar(term.face_flux, "Face flux").astype(dtype)
    w_imp, deferred = evaluate_convection_face_weights(
        operators,
        field,
        flux,
        scheme=term.scheme,
        limiter_coeff=term.limiter_coeff,
        gradient_scheme=term.gradient_scheme,
        gradient_limiter=term.gradient_limiter,
        skewness_corrected=term.skewness_corrected,
        boundary_values=all_face_bvals,
    )
    tail_ones = (1,) * (field.ndim - 1)
    if plan.interior_face_count > 0:
        f_int = flux[plan.interior_face_indices]
        w_int = w_imp[plan.interior_face_indices]
        def_int = deferred[plan.interior_face_indices]
        sf_int = scale * f_int
        upper_add = sf_int * (one - w_int)
        lower_add = -sf_int * w_int
        upper = upper + upper_add
        lower = lower + lower_add
        diag = diag + _gather_cell_interior_sum(plan, -lower_add, -upper_add, dtype)
        def_flux = sf_int.reshape((plan.interior_face_count, *tail_ones)) * def_int
        rhs = rhs + _gather_cell_interior_sum(plan, -def_flux, def_flux, dtype)
    if plan.boundary_face_count > 0:
        f_bnd = flux[plan.boundary_face_indices]
        sf_bnd = scale * f_bnd
        active_bnd = ~bdata.empty_face
        f_d = bdata.value_fraction.astype(dtype)
        delta_b = operators.orthogonal_delta_coeffs.astype(dtype)[
            plan.boundary_face_indices
        ]
        pos_delta = delta_b > zero
        safe_delta = jnp.where(pos_delta, delta_b, one)
        inv_delta = jnp.where(pos_delta, one / safe_delta, zero)
        b_diag = jnp.where(active_bnd, sf_bnd * (one - f_d), zero)
        f_d_bc = f_d.reshape((plan.boundary_face_count, *tail_ones))
        sf_bc = sf_bnd.reshape((plan.boundary_face_count, *tail_ones))
        inv_delta_bc = inv_delta.reshape((plan.boundary_face_count, *tail_ones))
        active_bc = active_bnd.reshape((plan.boundary_face_count, *tail_ones))
        b_rhs = jnp.where(
            active_bc,
            -sf_bc
            * (
                f_d_bc * bdata.ref_value.astype(dtype)
                + (one - f_d_bc) * bdata.ref_grad.astype(dtype) * inv_delta_bc
            ),
            zero,
        )
        boundary_diag = boundary_diag + b_diag
        boundary_rhs = boundary_rhs + b_rhs
        diag = diag + _gather_cell_boundary_sum(plan, b_diag, dtype)
        rhs = rhs + _gather_cell_boundary_sum(plan, b_rhs, dtype)
    if term.bounded:
        active_flux = flux
        if plan.boundary_face_count > 0:
            active_flux = active_flux.at[plan.boundary_face_indices].set(
                jnp.where(bdata.empty_face, zero, flux[plan.boundary_face_indices]),
                indices_are_sorted=True,
                unique_indices=True,
            )
        indices = operators.cell_face_indices
        if indices.shape[1] > 0:
            sign = jnp.where(operators.cell_face_is_owner, one, -one)
            signed_valid = jnp.where(operators.cell_face_valid, sign, zero)
            div_f = jnp.sum(signed_valid * active_flux[indices], axis=1)
        else:
            div_f = jnp.zeros((plan.cell_count,), dtype=dtype)
        diag = diag + scale * jnp.maximum(-div_f, zero)
        pos_div = jnp.maximum(div_f, zero).reshape((plan.cell_count, *tail_ones))
        rhs = rhs + scale * pos_div * field
    return diag, upper, lower, rhs, boundary_diag, boundary_rhs


def _accumulate_diffusion_boundary(
    plan: PreparedFaceCSRAssemblyPlan,
    operators: PreparedUnstructuredCollocatedOperators,
    field: Array,
    bdata: EvaluatedFVBoundaryData,
    gamma_face: Array,
    scale: Array,
    diag: Array,
    rhs: Array,
    boundary_diag: Array,
    boundary_rhs: Array,
    diag_component_offset: Array | None,
    /,
) -> tuple[Array, Array, Array, Array, Array | None]:
    if plan.boundary_face_count == 0:
        return diag, rhs, boundary_diag, boundary_rhs, diag_component_offset
    dtype = diag.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tail_ones = (1,) * (field.ndim - 1)
    bnd_idx = plan.boundary_face_indices
    area_b = operators.discretization.face_measures.astype(dtype)[bnd_idx]
    delta_b = operators.orthogonal_delta_coeffs.astype(dtype)[bnd_idx]
    sgamma_area = scale * gamma_face[bnd_idx] * area_b
    active_bnd = ~bdata.empty_face
    f_d = bdata.value_fraction.astype(dtype)
    b_diag = jnp.where(active_bnd, sgamma_area * f_d * delta_b, zero)
    sg_bc = sgamma_area.reshape((plan.boundary_face_count, *tail_ones))
    f_d_bc = f_d.reshape((plan.boundary_face_count, *tail_ones))
    delta_bc = delta_b.reshape((plan.boundary_face_count, *tail_ones))
    active_bc = active_bnd.reshape((plan.boundary_face_count, *tail_ones))
    b_rhs = jnp.where(
        active_bc,
        sg_bc
        * (
            f_d_bc * delta_bc * bdata.ref_value.astype(dtype)
            + (one - f_d_bc) * bdata.ref_grad.astype(dtype)
        ),
        zero,
    )
    if diag_component_offset is not None:
        slip_mask = (bdata.implicit_normal_damping & active_bnd)[:, None]
        g_b = (sgamma_area * delta_b)[:, None]
        n_b = operators.unit_normals.astype(dtype)[bnd_idx]
        n_sq = n_b * n_b
        u_own = field[plan.boundary_owners]
        u_dot_n = jnp.sum(u_own * n_b, axis=-1, keepdims=True)
        slip_diag_off = jnp.where(slip_mask, g_b * n_sq, zero)
        slip_rhs = jnp.where(slip_mask, -g_b * (u_dot_n * n_b - n_sq * u_own), zero)
        diag_component_offset = diag_component_offset + _gather_cell_boundary_sum(
            plan, slip_diag_off, dtype
        )
        b_rhs = b_rhs + slip_rhs
    boundary_diag = boundary_diag + b_diag
    boundary_rhs = boundary_rhs + b_rhs
    diag = diag + _gather_cell_boundary_sum(plan, b_diag, dtype)
    rhs = rhs + _gather_cell_boundary_sum(plan, b_rhs, dtype)
    return diag, rhs, boundary_diag, boundary_rhs, diag_component_offset


def _accumulate_diffusion_term(
    term: FVDiffusionTerm,
    plan: PreparedFaceCSRAssemblyPlan,
    operators: PreparedUnstructuredCollocatedOperators,
    field: Array,
    bdata: EvaluatedFVBoundaryData,
    all_face_bvals: Array,
    diag: Array,
    upper: Array,
    lower: Array,
    rhs: Array,
    boundary_diag: Array,
    boundary_rhs: Array,
    diag_component_offset: Array | None,
    face_flux_correction: Array | None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None, Array | None]:
    dtype = diag.dtype
    scale = term.scale.astype(dtype)
    gamma_face = _broadcast_face_scalar(
        term.face_diffusivity, plan.face_count, dtype, "face_diffusivity"
    )
    _, nonortho_all = evaluate_face_normal_gradient(
        operators,
        field,
        scheme=term.sn_grad,
        limit_coeff=term.limit_coeff,
        gradient_scheme=term.gradient_scheme,
        boundary_values=all_face_bvals,
    )
    tail_ones = (1,) * (field.ndim - 1)
    if plan.interior_face_count > 0:
        int_idx = plan.interior_face_indices
        area_int = operators.discretization.face_measures.astype(dtype)[int_idx]
        delta_int = operators.orthogonal_delta_coeffs.astype(dtype)[int_idx]
        sgamma_area_int = scale * gamma_face[int_idx] * area_int
        g_int = sgamma_area_int * delta_int
        upper = upper - g_int
        lower = lower - g_int
        diag = diag + _gather_cell_interior_sum(plan, g_int, g_int, dtype)
        corr_flux = (
            sgamma_area_int.reshape((plan.interior_face_count, *tail_ones))
            * nonortho_all[int_idx]
        )
        rhs = rhs + _gather_cell_interior_sum(plan, corr_flux, -corr_flux, dtype)
        if term.keep_face_flux_correction:
            face_flux_correction = (
                corr_flux
                if face_flux_correction is None
                else face_flux_correction + corr_flux
            )
    elif term.keep_face_flux_correction and face_flux_correction is None:
        face_flux_correction = jnp.zeros((0, *field.shape[1:]), dtype=dtype)
    diag, rhs, boundary_diag, boundary_rhs, diag_component_offset = (
        _accumulate_diffusion_boundary(
            plan,
            operators,
            field,
            bdata,
            gamma_face,
            scale,
            diag,
            rhs,
            boundary_diag,
            boundary_rhs,
            diag_component_offset,
        )
    )
    return (
        diag,
        upper,
        lower,
        rhs,
        boundary_diag,
        boundary_rhs,
        diag_component_offset,
        face_flux_correction,
    )


def _accumulate_linear_source_term(
    term: FVLinearSourceTerm,
    volumes: Array,
    field: Array,
    diag: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array]:
    dtype = diag.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    scale = term.scale.astype(dtype)
    coeff = _broadcast_cell_scalar(term.coeff, volumes.shape[0], dtype, "coeff")
    tail_ones = (1,) * (field.ndim - 1)
    match term.mode:
        case "implicit":
            return diag + scale * coeff * volumes, rhs
        case "explicit":
            factor = (-scale * coeff * volumes).reshape((volumes.shape[0], *tail_ones))
            return diag, rhs + factor * field
        case "sign-split":
            c_pos = jnp.maximum(coeff, zero)
            c_neg = jnp.minimum(coeff, zero)
            diag_out = diag + scale * c_pos * volumes
            rhs_factor = (-scale * c_neg * volumes).reshape(
                (volumes.shape[0], *tail_ones)
            )
            return diag_out, rhs + rhs_factor * field
        case _ as unreachable:
            assert_never(unreachable)


def _accumulate_explicit_source_term(
    term: FVExplicitSourceTerm,
    volumes: Array,
    field_shape: tuple[int, ...],
    rhs: Array,
    /,
) -> Array:
    dtype = rhs.dtype
    scale = term.scale.astype(dtype)
    src = term.source.astype(dtype)
    if src.ndim == 0:
        src = jnp.broadcast_to(src, field_shape)
    elif src.shape != field_shape:
        raise ValueError(
            f"FVExplicitSourceTerm.source shape {src.shape} must match field "
            f"shape {field_shape}."
        )
    if term.integrated:
        return rhs + scale * src
    tail_ones = (1,) * (len(field_shape) - 1)
    return rhs + scale * src * volumes.reshape((volumes.shape[0], *tail_ones))


def _needs_component_diagonal_offset(
    field_shape: tuple[int, ...],
    spatial_dim: int,
    boundary_set: CollocatedFVBoundarySet,
    terms: Sequence[UnstructuredFVTerm],
    /,
) -> bool:
    """Statically detect whether any diffusion term may trigger implicit slip damping."""
    if len(field_shape) != 2 or not any(
        isinstance(term, FVDiffusionTerm) for term in terms
    ):
        return False
    if not boundary_set.has_implicit_normal_damping:
        return False
    if field_shape[1] != spatial_dim:
        raise ValueError(
            "Implicit normal-damping boundaries require a rank-2 vector field "
            f"with {spatial_dim} components matching spatial dimension; "
            f"got shape {field_shape}."
        )
    return True


@checked
def assemble_fv_system(
    plan: PreparedFaceCSRAssemblyPlan,
    operators: PreparedUnstructuredCollocatedOperators,
    field: Float[_CellDim, _FieldTailDims],
    boundary_set: CollocatedFVBoundarySet,
    terms: Sequence[UnstructuredFVTerm],
    /,
    *,
    boundary_context: FVBoundaryContext | None = None,
) -> AssembledFVSystem:
    """Assemble declarative FVM terms into an immutable face-indexed linear system."""
    if operators.discretization.prepared_id != plan.discretization_id:
        raise ValueError("operators belongs to a different discretization than plan.")
    if boundary_set.discretization_id != plan.discretization_id:
        raise ValueError("boundary_set belongs to a different discretization than plan.")
    if field.ndim not in (1, 2):
        raise ValueError(
            f"field must be rank-1 scalar or rank-2 vector; got shape {field.shape}."
        )
    if field.shape[0] != plan.cell_count:
        raise ValueError(
            f"field leading dimension {field.shape[0]} must match "
            f"plan.cell_count ({plan.cell_count})."
        )
    if isinstance(terms, (str, bytes)) or not isinstance(terms, Sequence):
        raise TypeError("terms must be a sequence of UnstructuredFVTerm descriptors.")
    term_tuple = tuple(terms)
    for term in term_tuple:
        if not isinstance(term, _FV_TERM_TYPES):
            raise TypeError(
                f"Expected an UnstructuredFVTerm descriptor; got {type(term).__name__}."
            )
    dtype = field.dtype
    tail = field.shape[1:]
    bdata = boundary_set.evaluate(field, operators, context=boundary_context)
    all_face_bvals = _all_face_boundary_values(plan, bdata, tail, dtype)
    volumes = operators.discretization.cell_volumes.astype(dtype)
    diag = jnp.zeros((plan.cell_count,), dtype=dtype)
    upper = jnp.zeros((plan.interior_face_count,), dtype=dtype)
    lower = jnp.zeros((plan.interior_face_count,), dtype=dtype)
    rhs = jnp.zeros(field.shape, dtype=dtype)
    boundary_diag = jnp.zeros((plan.boundary_face_count,), dtype=dtype)
    boundary_rhs = jnp.zeros((plan.boundary_face_count, *tail), dtype=dtype)
    diag_component_offset: Array | None = (
        jnp.zeros(field.shape, dtype=dtype)
        if _needs_component_diagonal_offset(
            field.shape, operators.unit_normals.shape[1], boundary_set, term_tuple
        )
        else None
    )
    face_flux_correction: Array | None = None
    for term in term_tuple:
        match term:
            case FVTemporalTerm():
                diag, rhs = _accumulate_temporal_term(
                    term, volumes, field.shape, diag, rhs
                )
            case FVConvectionTerm():
                diag, upper, lower, rhs, boundary_diag, boundary_rhs = (
                    _accumulate_convection_term(
                        term,
                        plan,
                        operators,
                        field,
                        bdata,
                        all_face_bvals,
                        diag,
                        upper,
                        lower,
                        rhs,
                        boundary_diag,
                        boundary_rhs,
                    )
                )
            case FVDiffusionTerm():
                (
                    diag,
                    upper,
                    lower,
                    rhs,
                    boundary_diag,
                    boundary_rhs,
                    diag_component_offset,
                    face_flux_correction,
                ) = _accumulate_diffusion_term(
                    term,
                    plan,
                    operators,
                    field,
                    bdata,
                    all_face_bvals,
                    diag,
                    upper,
                    lower,
                    rhs,
                    boundary_diag,
                    boundary_rhs,
                    diag_component_offset,
                    face_flux_correction,
                )
            case FVLinearSourceTerm():
                diag, rhs = _accumulate_linear_source_term(
                    term, volumes, field, diag, rhs
                )
            case FVExplicitSourceTerm():
                rhs = _accumulate_explicit_source_term(term, volumes, field.shape, rhs)
            case _ as unreachable:
                assert_never(unreachable)
    return AssembledFVSystem(
        diag=diag,
        upper=upper,
        lower=lower,
        rhs=rhs,
        diag_component_offset=diag_component_offset,
        face_flux_correction=face_flux_correction,
        boundary_diag=boundary_diag,
        boundary_rhs=boundary_rhs,
        plan=plan,
    )


__all__ = [
    "AssembledFVSystem",
    "FVConvectionTerm",
    "FVDiffusionTerm",
    "FVExplicitSourceTerm",
    "FVLinearSourceTerm",
    "FVTemporalTerm",
    "LinearSourceMode",
    "MomentumCouplingData",
    "PreparedFaceCSRAssemblyPlan",
    "UnstructuredFVTerm",
    "assemble_fv_system",
    "extract_momentum_coupling",
    "pin_cells",
    "pin_reference_cell",
    "reconstruct_pressure_face_flux",
    "relax_field",
    "relax_matrix",
    "to_component_sparse_operator",
    "to_sparse_operator",
]
