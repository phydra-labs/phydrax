#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field
from typing import Any, cast, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike, DTypeLike

from ..._dtype_names import real_precision_dtype_name, RealPrecisionDType
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._frozendict import frozendict
from ..._model import register_artifact_value
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier, positive_integer
from ...graph._operator_topology import (
    broadcast_operator_topology,
    operator_topology_fingerprint,
    OperatorTopology,
    pad_operator_topology,
    slice_operator_topology,
    stack_operator_topologies,
)
from ...typing import (
    Bool,
    checked,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    Size,
    VariadicDim,
)


@dataclass(frozen=True)
class OperatorCaseProvenance:
    """Leakage-relevant identities and ordering coordinates for one case."""

    case_id: str
    identities: Mapping[str, str] = dataclass_field(default_factory=dict)
    order: Mapping[str, float] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        case_id = str(self.case_id)
        if not case_id:
            raise ValueError("Operator case IDs must be non-empty.")
        identities = frozendict(
            {str(name): str(value) for name, value in dict(self.identities).items()}
        )
        if any(not name or not value for name, value in identities.items()):
            raise ValueError("Provenance identity names and values must be non-empty.")
        order = frozendict(
            {str(name): float(value) for name, value in dict(self.order).items()}
        )
        if any(not name or not np.isfinite(value) for name, value in order.items()):
            raise ValueError("Provenance order coordinates must be named and finite.")
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "identities", identities)
        object.__setattr__(self, "order", order)


OperatorBasis = Literal[
    "uniform",
    "fourier",
    "sine",
    "cosine",
    "legendre",
    "nested",
    "point_cloud",
    "sphere",
]


@final
class OperatorAxis(StrictModule, NonTrainableState):
    """One named coordinate axis with its integration and basis metadata.

    `dtype` selects the real floating dtype of the nodes and quadrature
    weights; `None` keeps the canonical float64 geometry.
    """

    name: str
    nodes: Array
    quadrature_weights: Array | None
    basis: OperatorBasis
    periodic: bool

    def __init__(
        self,
        name: str,
        nodes: Array,
        /,
        *,
        quadrature_weights: Array | None = None,
        basis: OperatorBasis = "uniform",
        periodic: bool = False,
        dtype: DTypeLike | None = None,
    ) -> None:
        geometry_dtype = (
            jnp.float64 if dtype is None else real_precision_dtype_name(dtype)
        )
        nodes_ = jnp.asarray(nodes, dtype=geometry_dtype).reshape((-1,))
        if nodes_.size == 0:
            raise ValueError("OperatorAxis nodes must be non-empty.")
        if quadrature_weights is None:
            weights = None
        else:
            weights = jnp.asarray(quadrature_weights, dtype=geometry_dtype).reshape((-1,))
            if weights.shape != nodes_.shape:
                raise ValueError(
                    "OperatorAxis quadrature weights must match the node shape."
                )
        self.name = str(name)
        self.nodes = nodes_
        self.quadrature_weights = weights
        self.basis = basis
        self.periodic = bool(periodic)

    @property
    def size(self) -> int:
        return self.nodes.shape[0]

    @classmethod
    def from_discretization(
        cls,
        name: str,
        discretization: Any,
        /,
    ) -> "OperatorAxis":
        return cls(
            name,
            discretization.nodes,
            quadrature_weights=discretization.quad_weights,
            basis=discretization.basis,
            periodic=discretization.periodic,
        )


@final
class FunctionSamples(StrictModule, NonTrainableState):
    """A discretized function or query set used by a neural operator.

    Tensor-product grids use shared ``axes`` and leave ``coordinates`` as
    ``None``. Point clouds use coordinates with shape
    ``case_shape + (num_points, coord_dim)``; a rank-2 coordinate array is
    shared by every case. Quadrature weights and masks may likewise have either
    ``sample_shape`` or ``case_shape + sample_shape``. Optional native topology
    aligns these sample sites with nodes of a canonical graph.

    `dtype` selects the real floating dtype of the coordinate and quadrature
    geometry; it is an explicit construction choice and requires geometry.
    `None` keeps tensor-axis node precision, or canonical float64 for point
    clouds. Tensor axes must already use the selected dtype. Values are stored
    as given.
    """

    values: Array | None
    axes: tuple[OperatorAxis, ...]
    coordinates: Array | None
    quadrature_weights: Array | None
    mask: Array | None
    topology: OperatorTopology | None
    support_id: str = eqx.field(static=True)
    measure_id: str | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        values: Array | None,
        axes: Sequence[OperatorAxis] = (),
        coordinates: Array | None = None,
        quadrature_weights: Array | None = None,
        mask: Array | None = None,
        topology: OperatorTopology | None = None,
        support_id: str | None = None,
        measure_id: str | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        axes_ = tuple(axes)
        if len({axis.name for axis in axes_}) != len(axes_):
            raise ValueError("FunctionSamples axis names must be unique.")
        if axes_ and coordinates is not None:
            raise ValueError(
                "FunctionSamples accepts tensor-product axes or point coordinates, not both."
            )
        if not axes_ and coordinates is None and values is None:
            raise ValueError("FunctionSamples requires values or coordinates.")
        if isinstance(values, Mapping):
            raise TypeError(
                "FunctionSamples values must be one array or None; use named OperatorBatch inputs for multiple fields."
            )
        values_ = None if values is None else jnp.asarray(values)

        if dtype is not None and not axes_ and coordinates is None:
            raise ValueError(
                "FunctionSamples dtype selects geometry precision and requires "
                "axes or coordinates."
            )
        axis_dtypes = {axis.nodes.dtype for axis in axes_}
        if len(axis_dtypes) > 1:
            raise ValueError("FunctionSamples axes must share one geometry dtype.")
        geometry_dtype = (
            real_precision_dtype_name(dtype)
            if dtype is not None
            else real_precision_dtype_name(next(iter(axis_dtypes)))
            if axis_dtypes
            else jnp.float64
        )
        if axis_dtypes and next(iter(axis_dtypes)) != jnp.dtype(geometry_dtype):
            raise ValueError(
                "FunctionSamples axes must use the selected geometry dtype; "
                "construct OperatorAxis with the same dtype."
            )

        coordinates_: Array | None
        sample_shape: tuple[int, ...]
        geometry_case_shapes: list[tuple[int, ...]] = []
        if coordinates is None:
            coordinates_ = None
            sample_shape = tuple(axis.size for axis in axes_)
        else:
            coordinates_ = jnp.asarray(coordinates, dtype=geometry_dtype)
            if coordinates_.ndim < 2:
                raise ValueError(
                    "Point-cloud coordinates must have shape case_shape + (num_points, coord_dim)."
                )
            if coordinates_.shape[-2] <= 0:
                raise ValueError("Point clouds must contain at least one padded point.")
            if coordinates_.shape[-1] <= 0:
                raise ValueError("Point-cloud coordinate dimension must be positive.")
            sample_shape = (coordinates_.shape[-2],)
            geometry_case_shapes.append(tuple(coordinates_.shape[:-2]))

        def prepare_geometry_array(
            value: Array | None,
            *,
            dtype: Any,
            name: str,
        ) -> Array | None:
            if value is None:
                return None
            if not sample_shape:
                raise ValueError(f"{name} requires a non-empty sample geometry.")
            array = jnp.asarray(value, dtype=dtype)
            sample_ndim = len(sample_shape)
            if (
                array.ndim < sample_ndim
                or tuple(array.shape[-sample_ndim:]) != sample_shape
            ):
                raise ValueError(
                    f"FunctionSamples {name} must end in sample shape {sample_shape}; got {array.shape}."
                )
            geometry_case_shapes.append(tuple(array.shape[:-sample_ndim]))
            return array

        weights_ = prepare_geometry_array(
            quadrature_weights,
            dtype=geometry_dtype,
            name="quadrature weights",
        )
        mask_ = prepare_geometry_array(mask, dtype=jnp.bool_, name="mask")
        if topology is not None:
            if not isinstance(topology, OperatorTopology):
                raise TypeError("FunctionSamples topology must be an OperatorTopology.")
            if topology.sample_shape != sample_shape:
                raise ValueError(
                    "FunctionSamples topology sample shape must match its geometry; "
                    f"got {topology.sample_shape} and {sample_shape}."
                )
            geometry_case_shapes.append(topology.case_shape)
        nonshared = [shape for shape in geometry_case_shapes if shape]
        if nonshared and any(shape != nonshared[0] for shape in nonshared[1:]):
            raise ValueError(
                "Per-case coordinates, quadrature weights, masks, and topology must "
                f"have one case shape; got {tuple(nonshared)}."
            )

        self.values = values_
        self.axes = axes_
        self.coordinates = coordinates_
        self.quadrature_weights = weights_
        self.mask = mask_
        self.topology = topology
        derived_support_id = (
            topology.support_id
            if topology is not None
            else canonical_fingerprint(
                {
                    "kind": "operator-function-sample-support",
                    "axes": [
                        {
                            "name": axis.name,
                            "discretization": canonical_fingerprint(
                                {
                                    "name": axis.name,
                                    "nodes": array_tree_fingerprint(axis.nodes),
                                    "weights": None
                                    if axis.quadrature_weights is None
                                    else array_tree_fingerprint(axis.quadrature_weights),
                                    "basis": axis.basis,
                                    "periodic": axis.periodic,
                                }
                            ),
                        }
                        for axis in axes_
                    ],
                    "coordinates": None
                    if coordinates_ is None
                    else array_tree_fingerprint(coordinates_),
                    "mask": None if mask_ is None else array_tree_fingerprint(mask_),
                }
            )
        )
        resolved_support_id = (
            derived_support_id if support_id is None else str(support_id)
        )
        if not resolved_support_id:
            raise ValueError("FunctionSamples support_id must be non-empty.")
        if topology is not None and resolved_support_id != topology.support_id:
            raise ValueError("FunctionSamples support_id must match topology.support_id.")
        resolved_measure_id = (
            None
            if weights_ is None
            else canonical_fingerprint(
                {
                    "kind": "operator-function-sample-measure",
                    "support": resolved_support_id,
                    "weights": array_tree_fingerprint(weights_),
                    "mask": None if mask_ is None else array_tree_fingerprint(mask_),
                }
            )
            if measure_id is None
            else str(measure_id)
        )
        if resolved_measure_id is not None and not resolved_measure_id:
            raise ValueError("FunctionSamples measure_id must be non-empty or None.")
        if weights_ is None and measure_id is not None:
            raise ValueError("FunctionSamples measure_id requires quadrature_weights.")
        self.support_id = resolved_support_id
        self.measure_id = resolved_measure_id

    @property
    def geometry_dtype(self) -> RealPrecisionDType | None:
        """Real floating dtype of the sample geometry, or `None` without geometry."""
        if self.coordinates is not None:
            return real_precision_dtype_name(self.coordinates.dtype)
        if self.axes:
            return real_precision_dtype_name(self.axes[0].nodes.dtype)
        return None

    @property
    def sample_shape(self) -> tuple[int, ...]:
        if self.axes:
            return tuple(axis.size for axis in self.axes)
        if self.coordinates is not None:
            return (self.coordinates.shape[-2],)
        return ()

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(axis.name for axis in self.axes)

    @property
    def geometry_case_shape(self) -> tuple[int, ...]:
        """Return the explicit geometry case shape, or ``()`` when shared."""
        shapes: list[tuple[int, ...]] = []
        if self.coordinates is not None:
            shapes.append(tuple(self.coordinates.shape[:-2]))
        sample_ndim = len(self.sample_shape)
        for array in (self.quadrature_weights, self.mask):
            if array is not None:
                shapes.append(tuple(array.shape[:-sample_ndim]))
        if self.topology is not None:
            shapes.append(self.topology.case_shape)
        return next((shape for shape in shapes if shape), ())

    def _target_case_shape(
        self,
        case_shape: Sequence[int] | None,
        /,
    ) -> tuple[int, ...]:
        explicit = self.geometry_case_shape
        target = explicit if case_shape is None else tuple(case_shape)
        if explicit and explicit != target:
            raise ValueError(
                f"Geometry case shape {explicit} cannot broadcast to requested {target}."
            )
        return target

    def coordinates_array(
        self,
        /,
        *,
        case_shape: Sequence[int] | None = None,
        flatten: bool = False,
    ) -> Array:
        """Return coordinates broadcast over cases, optionally flattening samples."""
        target_cases = self._target_case_shape(case_shape)
        if self.axes:
            grid = jnp.meshgrid(*(axis.nodes for axis in self.axes), indexing="ij")
            coordinates = jnp.stack(grid, axis=-1)
        elif self.coordinates is not None:
            coordinates = self.coordinates
        else:
            raise ValueError("FunctionSamples has no coordinate geometry.")
        target = target_cases + self.sample_shape + (coordinates.shape[-1],)
        coordinates = jnp.broadcast_to(coordinates, target)
        if flatten:
            count = 1
            for size in self.sample_shape:
                count *= int(size)
            return coordinates.reshape(target_cases + (count, target[-1]))
        return coordinates

    @property
    def has_physical_quadrature(self) -> bool:
        """Whether every sample dimension carries an explicit physical measure."""
        if self.quadrature_weights is not None:
            return True
        return bool(self.axes) and all(
            axis.quadrature_weights is not None for axis in self.axes
        )

    def geometry_fingerprint(self) -> str:
        """Return a host-side digest of physical geometry and measure metadata."""
        digest = hashlib.sha256()

        def update_array(label: str, value: Array | None) -> None:
            digest.update(label.encode("utf-8"))
            if value is None:
                digest.update(b"none")
                return
            array = np.ascontiguousarray(np.asarray(value))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))

        digest.update(repr(self.sample_shape).encode("ascii"))
        for axis in self.axes:
            digest.update(repr((axis.name, axis.basis, axis.periodic)).encode("utf-8"))
            update_array(f"axis:{axis.name}:nodes", axis.nodes)
            update_array(
                f"axis:{axis.name}:quadrature",
                axis.quadrature_weights,
            )
        update_array("coordinates", self.coordinates)
        update_array("quadrature", self.quadrature_weights)
        update_array("mask", self.mask)
        if self.topology is None:
            digest.update(b"topology:none")
        else:
            digest.update(operator_topology_fingerprint(self.topology).encode("ascii"))
        return digest.hexdigest()

    def quadrature(
        self,
        /,
        *,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return unmasked quadrature weights broadcast over cases."""
        target_cases = self._target_case_shape(case_shape)
        if self.quadrature_weights is not None:
            weights = self.quadrature_weights
        elif self.axes:
            factors = []
            for axis in self.axes:
                factor = (
                    jnp.ones_like(axis.nodes)
                    if axis.quadrature_weights is None
                    else axis.quadrature_weights
                )
                factors.append(factor)
            weights = tensor_product(factors)
        elif self.coordinates is not None:
            weights = jnp.ones(self.sample_shape, dtype=self.coordinates.dtype)
        else:
            weights = jnp.asarray(1.0, dtype=jnp.float64)
        return jnp.broadcast_to(weights, target_cases + self.sample_shape)

    def mask_array(
        self,
        /,
        *,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return a Boolean mask broadcast over cases."""
        target_cases = self._target_case_shape(case_shape)
        if self.mask is None:
            mask = jnp.ones(self.sample_shape, dtype=jnp.bool_)
        else:
            mask = self.mask
        mask = jnp.broadcast_to(mask, target_cases + self.sample_shape)
        if self.topology is not None:
            mapped = jnp.broadcast_to(
                self.topology.sample_entities >= 0,
                target_cases + self.sample_shape,
            )
            mask = mask & mapped
        return mask

    def weights(
        self,
        /,
        *,
        normalized: bool = False,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return quadrature times mask, normalized independently per case."""
        target_cases = self._target_case_shape(case_shape)
        weights = self.quadrature(case_shape=target_cases)
        weights = weights * self.mask_array(case_shape=target_cases).astype(weights.dtype)
        if normalized:
            sample_ndim = len(self.sample_shape)
            axes = tuple(range(len(target_cases), len(target_cases) + sample_ndim))
            total = jnp.sum(weights, axis=axes, keepdims=True)
            weights = jnp.where(
                total > 0.0,
                weights / total,
                jnp.zeros_like(weights),
            )
        return weights


def function_samples_with_values(
    samples: FunctionSamples,
    values: Any,
    /,
) -> FunctionSamples:
    """Replace values while preserving the exact physical sample support."""
    return FunctionSamples(
        values=values,
        axes=samples.axes,
        coordinates=samples.coordinates,
        quadrature_weights=samples.quadrature_weights,
        mask=samples.mask,
        topology=samples.topology,
        support_id=samples.support_id,
        measure_id=samples.measure_id,
        dtype=samples.geometry_dtype,
    )


class NURBSCaseDims(VariadicDim):
    """Leading case dimensions of a NURBS patch batch."""


class NURBSPatchDim(Dim):
    """Number of padded NURBS patches per case."""


class NURBSControlDim(Dim):
    """Maximum padded control points per NURBS patch."""


class NURBSCoordDim(Dim):
    """Ambient spatial coordinate dimension of NURBS control points."""


class NURBSParamDim(Dim):
    """Intrinsic parametric dimension of each NURBS patch (1, 2, or 3)."""


class NURBSFeatureDim(Dim):
    """Optional per-patch feature channel count."""


def _has_tracer(*values: object) -> bool:
    return any(
        isinstance(leaf, jax_core.Tracer) for leaf in jax.tree_util.tree_leaves(values)
    )


def _nurbs_support_id(
    *,
    control_points: Array,
    control_weights: Array,
    control_param_coords: Array,
    control_mask: Array,
    knot_vectors: tuple[Array, ...],
    knot_masks: tuple[Array, ...],
    degrees: Array,
    patch_mask: Array,
    patch_centroids: Array | None,
    case_shape: tuple[int, ...],
    param_dim: int,
    coord_dim: int,
    traced: bool,
) -> str:
    if traced:
        return canonical_fingerprint(
            {
                "kind": "operator-nurbs-patch-support-traced",
                "case_shape": list(case_shape),
                "num_patches": control_points.shape[-3],
                "max_ctrl": control_points.shape[-2],
                "param_dim": param_dim,
                "coord_dim": coord_dim,
                "knot_lengths": [kv.shape[-1] for kv in knot_vectors],
                "has_centroids": patch_centroids is not None,
                "dtype": str(control_points.dtype),
            }
        )
    return canonical_fingerprint(
        {
            "kind": "operator-nurbs-patch-support",
            "control_points": array_tree_fingerprint(control_points),
            "control_weights": array_tree_fingerprint(control_weights),
            "control_param_coords": array_tree_fingerprint(control_param_coords),
            "control_mask": array_tree_fingerprint(control_mask),
            "knot_vectors": [array_tree_fingerprint(kv) for kv in knot_vectors],
            "knot_masks": [array_tree_fingerprint(km) for km in knot_masks],
            "degrees": array_tree_fingerprint(degrees),
            "patch_mask": array_tree_fingerprint(patch_mask),
            "patch_centroids": (
                None
                if patch_centroids is None
                else array_tree_fingerprint(patch_centroids)
            ),
        }
    )


def _nurbs_measure_id(
    patch_measure: Array | None,
    patch_mask: Array,
    *,
    support_id: str,
    measure_id: str | None,
    traced: bool,
) -> str | None:
    if patch_measure is None:
        if measure_id is not None:
            raise ValueError("NURBSPatchSamples measure_id requires patch_measure.")
        return None
    if measure_id is not None:
        return canonical_identifier(measure_id, "measure_id")
    if traced:
        return canonical_fingerprint(
            {
                "kind": "operator-nurbs-patch-measure-traced",
                "support": support_id,
                "shape": list(patch_measure.shape),
                "dtype": str(patch_measure.dtype),
            }
        )
    return canonical_fingerprint(
        {
            "kind": "operator-nurbs-patch-measure",
            "support": support_id,
            "patch_measure": array_tree_fingerprint(patch_measure),
            "patch_mask": array_tree_fingerprint(patch_mask),
        }
    )


def _validate_nurbs_concrete_values(
    *,
    control_weights: Array,
    degrees: Array,
    patch_mask: Array,
    patch_measure: Array | None,
) -> None:
    cw_host = np.asarray(control_weights)
    if np.any(~np.isfinite(cw_host) | (cw_host <= 0.0)):
        raise ValueError(
            "NURBS control_weights must be finite and strictly positive "
            "(positive on active control points, 1.0 on padded slots)."
        )
    deg_host = np.asarray(degrees)
    pmask_host = np.asarray(patch_mask, dtype=np.bool_)
    if np.any(deg_host < 0) or np.any(pmask_host[..., None] & (deg_host < 1)):
        raise ValueError(
            "NURBS patch degrees must be non-negative (and positive on active patches)."
        )
    if patch_measure is not None:
        measure_host = np.asarray(patch_measure)
        if np.any(pmask_host & (~np.isfinite(measure_host) | (measure_host < 0.0))):
            raise ValueError(
                "Active NURBS patch_measure entries must be finite and non-negative."
            )


def _validate_nurbs_control_arrays(
    *,
    control_points: ArrayLike,
    control_weights: ArrayLike,
    control_param_coords: ArrayLike,
    control_mask: ArrayLike,
    geometry_dtype: DTypeLike,
) -> tuple[Array, Array, Array, Array, tuple[int, ...], tuple[int, ...], int, int]:
    cp = jnp.asarray(control_points, dtype=geometry_dtype)
    if cp.ndim < 3:
        raise ValueError(
            "NURBSPatchSamples control_points must have shape "
            "case_shape + (num_patches, max_ctrl, coord_dim)."
        )
    case_shape = tuple(cp.shape[:-3])
    num_patches = cp.shape[-3]
    max_ctrl = cp.shape[-2]
    coord_dim = cp.shape[-1]
    if min(num_patches, max_ctrl, coord_dim) <= 0:
        raise ValueError(
            "NURBSPatchSamples patch, control, and coordinate dimensions must be positive."
        )
    patch_prefix = case_shape + (num_patches,)
    ctrl_prefix = patch_prefix + (max_ctrl,)

    cw = jnp.asarray(control_weights, dtype=geometry_dtype)
    if tuple(cw.shape) != ctrl_prefix:
        raise ValueError(
            f"NURBSPatchSamples control_weights must have shape {ctrl_prefix}; got {cw.shape}."
        )
    cpc = jnp.asarray(control_param_coords, dtype=geometry_dtype)
    if cpc.ndim != len(ctrl_prefix) + 1 or tuple(cpc.shape[:-1]) != ctrl_prefix:
        raise ValueError(
            f"NURBSPatchSamples control_param_coords must have shape "
            f"{ctrl_prefix} + (param_dim,); got {cpc.shape}."
        )
    param_dim = cpc.shape[-1]
    if param_dim not in (1, 2, 3):
        raise ValueError(
            f"NURBSPatchSamples param_dim must be 1, 2, or 3; got {param_dim}."
        )
    cmask = jnp.asarray(control_mask, dtype=jnp.bool_)
    if tuple(cmask.shape) != ctrl_prefix:
        raise ValueError(
            f"NURBSPatchSamples control_mask must have shape {ctrl_prefix}; got {cmask.shape}."
        )
    return cp, cw, cpc, cmask, case_shape, patch_prefix, param_dim, coord_dim


def _validate_nurbs_knots_and_metadata(
    *,
    knot_vectors: Sequence[ArrayLike],
    knot_masks: Sequence[ArrayLike],
    degrees: ArrayLike,
    patch_mask: ArrayLike,
    patch_prefix: tuple[int, ...],
    param_dim: int,
    geometry_dtype: DTypeLike,
) -> tuple[tuple[Array, ...], tuple[Array, ...], Array, Array]:
    kv_tuple = tuple(jnp.asarray(kv, dtype=geometry_dtype) for kv in knot_vectors)
    km_tuple = tuple(jnp.asarray(km, dtype=jnp.bool_) for km in knot_masks)
    if len(kv_tuple) != param_dim or len(km_tuple) != param_dim:
        raise ValueError(
            f"NURBSPatchSamples knot_vectors and knot_masks must have length "
            f"param_dim={param_dim}; got {len(kv_tuple)} and {len(km_tuple)}."
        )
    for axis_idx, (kv, km) in enumerate(zip(kv_tuple, km_tuple, strict=True)):
        if (
            kv.ndim != len(patch_prefix) + 1
            or tuple(kv.shape[:-1]) != patch_prefix
            or kv.shape[-1] <= 0
        ):
            raise ValueError(
                f"NURBSPatchSamples knot_vectors[{axis_idx}] must have shape "
                f"{patch_prefix} + (max_knots,); got {kv.shape}."
            )
        if tuple(km.shape) != tuple(kv.shape):
            raise ValueError(
                f"NURBSPatchSamples knot_masks[{axis_idx}] must match "
                f"knot_vectors[{axis_idx}] shape {kv.shape}; got {km.shape}."
            )
    deg = jnp.asarray(degrees, dtype=jnp.int32)
    if tuple(deg.shape) != patch_prefix + (param_dim,):
        raise ValueError(
            f"NURBSPatchSamples degrees must have shape {patch_prefix + (param_dim,)}; "
            f"got {deg.shape}."
        )
    pmask = jnp.asarray(patch_mask, dtype=jnp.bool_)
    if tuple(pmask.shape) != patch_prefix:
        raise ValueError(
            f"NURBSPatchSamples patch_mask must have shape {patch_prefix}; got {pmask.shape}."
        )
    return kv_tuple, km_tuple, deg, pmask


def _validate_nurbs_optional_arrays(
    *,
    patch_measure: ArrayLike | None,
    patch_centroids: ArrayLike | None,
    patch_features: ArrayLike | None,
    patch_prefix: tuple[int, ...],
    coord_dim: int,
    geometry_dtype: DTypeLike,
) -> tuple[Array | None, Array | None, Array | None]:
    pmeasure: Array | None = None
    if patch_measure is not None:
        pmeasure = jnp.asarray(patch_measure, dtype=geometry_dtype)
        if tuple(pmeasure.shape) != patch_prefix:
            raise ValueError(
                f"NURBSPatchSamples patch_measure must have shape {patch_prefix}; "
                f"got {pmeasure.shape}."
            )

    pcentroids: Array | None = None
    if patch_centroids is not None:
        pcentroids = jnp.asarray(patch_centroids, dtype=geometry_dtype)
        if tuple(pcentroids.shape) != patch_prefix + (coord_dim,):
            raise ValueError(
                f"NURBSPatchSamples patch_centroids must have shape "
                f"{patch_prefix + (coord_dim,)}; got {pcentroids.shape}."
            )

    pfeatures: Array | None = None
    if patch_features is not None:
        pfeatures = jnp.asarray(patch_features)
        if not jnp.issubdtype(pfeatures.dtype, jnp.floating):
            raise TypeError(
                "NURBSPatchSamples patch_features must have a floating dtype."
            )
        if (
            pfeatures.ndim != len(patch_prefix) + 1
            or tuple(pfeatures.shape[:-1]) != patch_prefix
            or pfeatures.shape[-1] <= 0
        ):
            raise ValueError(
                f"NURBSPatchSamples patch_features must have shape "
                f"{patch_prefix} + (feature_channels,); got {pfeatures.shape}."
            )
    return pmeasure, pcentroids, pfeatures


@final
class NURBSPatchSamples(StrictModule, NonTrainableState):
    """Padded multi-patch rational NURBS CAD geometry for neural operators.

    Each patch carries control points ``(case..., P, C, D)``, positive rational
    control weights ``(case..., P, C)`` (1.0 on padded slots), Greville
    parametric coordinates ``(case..., P, C, d_p)`` in ``[0, 1]``, per-axis knot
    vectors and masks, integer degrees ``(case..., P, d_p)``, and optional patch
    physical measure (arc length / surface area / volume), centroids, and
    per-patch features.

    ``dtype`` selects the real floating dtype of all geometry arrays; ``None``
    keeps canonical float64 geometry. ``patch_features`` retains its given
    floating dtype.
    """

    __strict_contract__ = True

    control_points: Float[NURBSCaseDims, NURBSPatchDim, NURBSControlDim, NURBSCoordDim]
    control_weights: Float[NURBSCaseDims, NURBSPatchDim, NURBSControlDim]
    control_param_coords: Float[
        NURBSCaseDims, NURBSPatchDim, NURBSControlDim, NURBSParamDim
    ]
    control_mask: Bool[NURBSCaseDims, NURBSPatchDim, NURBSControlDim]
    knot_vectors: tuple[Array, ...]
    knot_masks: tuple[Array, ...]
    degrees: Int32[NURBSCaseDims, NURBSPatchDim, NURBSParamDim]
    patch_mask: Bool[NURBSCaseDims, NURBSPatchDim]
    patch_measure: Float[NURBSCaseDims, NURBSPatchDim] | None
    patch_centroids: Float[NURBSCaseDims, NURBSPatchDim, NURBSCoordDim] | None
    patch_features: Float[NURBSCaseDims, NURBSPatchDim, NURBSFeatureDim] | None
    param_dim: Size[NURBSParamDim] = eqx.field(static=True)
    coord_dim: Size[NURBSCoordDim] = eqx.field(static=True)
    support_id: Identifier = eqx.field(static=True)
    measure_id: Identifier | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        control_points: ArrayLike,
        control_weights: ArrayLike,
        control_param_coords: ArrayLike,
        control_mask: ArrayLike,
        knot_vectors: Sequence[ArrayLike],
        knot_masks: Sequence[ArrayLike],
        degrees: ArrayLike,
        patch_mask: ArrayLike,
        patch_measure: ArrayLike | None = None,
        patch_centroids: ArrayLike | None = None,
        patch_features: ArrayLike | None = None,
        support_id: str | None = None,
        measure_id: str | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        geometry_dtype = (
            jnp.float64 if dtype is None else real_precision_dtype_name(dtype)
        )
        cp, cw, cpc, cmask, case_shape, patch_prefix, param_dim, coord_dim = (
            _validate_nurbs_control_arrays(
                control_points=control_points,
                control_weights=control_weights,
                control_param_coords=control_param_coords,
                control_mask=control_mask,
                geometry_dtype=geometry_dtype,
            )
        )
        kv_tuple, km_tuple, deg, pmask = _validate_nurbs_knots_and_metadata(
            knot_vectors=knot_vectors,
            knot_masks=knot_masks,
            degrees=degrees,
            patch_mask=patch_mask,
            patch_prefix=patch_prefix,
            param_dim=param_dim,
            geometry_dtype=geometry_dtype,
        )
        pmeasure, pcentroids, pfeatures = _validate_nurbs_optional_arrays(
            patch_measure=patch_measure,
            patch_centroids=patch_centroids,
            patch_features=patch_features,
            patch_prefix=patch_prefix,
            coord_dim=coord_dim,
            geometry_dtype=geometry_dtype,
        )
        traced = _has_tracer(
            cp,
            cw,
            cpc,
            cmask,
            kv_tuple,
            km_tuple,
            deg,
            pmask,
            pmeasure,
            pcentroids,
            pfeatures,
        )
        if not traced:
            _validate_nurbs_concrete_values(
                control_weights=cw,
                degrees=deg,
                patch_mask=pmask,
                patch_measure=pmeasure,
            )

        resolved_support_id = (
            _nurbs_support_id(
                control_points=cp,
                control_weights=cw,
                control_param_coords=cpc,
                control_mask=cmask,
                knot_vectors=kv_tuple,
                knot_masks=km_tuple,
                degrees=deg,
                patch_mask=pmask,
                patch_centroids=pcentroids,
                case_shape=case_shape,
                param_dim=param_dim,
                coord_dim=coord_dim,
                traced=traced,
            )
            if support_id is None
            else canonical_identifier(support_id, "support_id")
        )
        resolved_measure_id = _nurbs_measure_id(
            pmeasure,
            pmask,
            support_id=resolved_support_id,
            measure_id=measure_id,
            traced=traced,
        )

        self.control_points = cp
        self.control_weights = cw
        self.control_param_coords = cpc
        self.control_mask = cmask
        self.knot_vectors = kv_tuple
        self.knot_masks = km_tuple
        self.degrees = deg
        self.patch_mask = pmask
        self.patch_measure = pmeasure
        self.patch_centroids = pcentroids
        self.patch_features = pfeatures
        self.param_dim = param_dim
        self.coord_dim = coord_dim
        self.support_id = resolved_support_id
        self.measure_id = resolved_measure_id

    @property
    def geometry_dtype(self) -> RealPrecisionDType:
        """Real floating dtype of the NURBS geometry tensors."""
        return real_precision_dtype_name(self.control_points.dtype)

    @property
    def sample_shape(self) -> tuple[int, ...]:
        """Patch-axis sample shape ``(num_patches,)``."""
        return (self.control_points.shape[-3],)

    @property
    def geometry_case_shape(self) -> tuple[int, ...]:
        """Explicit leading case shape, or ``()`` when shared across cases."""
        return tuple(self.control_points.shape[:-3])

    @property
    def has_physical_quadrature(self) -> bool:
        """Whether explicit physical patch measure (length/area/volume) is present."""
        return self.patch_measure is not None

    def _target_case_shape(
        self,
        case_shape: Sequence[int] | None,
        /,
    ) -> tuple[int, ...]:
        explicit = self.geometry_case_shape
        target = explicit if case_shape is None else tuple(case_shape)
        if explicit and explicit != target:
            raise ValueError(
                f"Geometry case shape {explicit} cannot broadcast to requested {target}."
            )
        return target

    def mask_array(
        self,
        /,
        *,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return Boolean patch validity mask broadcast over cases."""
        target_cases = self._target_case_shape(case_shape)
        return jnp.broadcast_to(self.patch_mask, target_cases + self.sample_shape)

    def quadrature(
        self,
        /,
        *,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return unmasked patch measure broadcast over cases."""
        target_cases = self._target_case_shape(case_shape)
        measure = (
            jnp.ones(self.sample_shape, dtype=self.control_points.dtype)
            if self.patch_measure is None
            else self.patch_measure
        )
        return jnp.broadcast_to(measure, target_cases + self.sample_shape)

    def weights(
        self,
        /,
        *,
        normalized: bool = False,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return patch quadrature times patch mask, optionally normalized per case."""
        target_cases = self._target_case_shape(case_shape)
        patch_weights = self.quadrature(case_shape=target_cases)
        mask = self.mask_array(case_shape=target_cases)
        patch_weights = jnp.where(
            mask, patch_weights, jnp.asarray(0.0, dtype=patch_weights.dtype)
        )
        if normalized:
            total = jnp.sum(patch_weights, axis=-1, keepdims=True)
            patch_weights = jnp.where(
                total > 0.0,
                patch_weights
                / jnp.where(
                    total > 0.0, total, jnp.asarray(1.0, dtype=patch_weights.dtype)
                ),
                jnp.zeros_like(patch_weights),
            )
        return patch_weights

    def centroids(
        self,
        /,
        *,
        case_shape: Sequence[int] | None = None,
    ) -> Array:
        """Return physical patch centroids, falling back to weighted control centroids."""
        target_cases = self._target_case_shape(case_shape)
        dtype = self.control_points.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        if self.patch_centroids is not None:
            values = jnp.where(self.patch_mask[..., None], self.patch_centroids, zero)
        else:
            active = self.control_mask & self.patch_mask[..., None]
            eff_w = jnp.where(active, self.control_weights, zero)
            safe_cp = jnp.where(active[..., None], self.control_points, zero)
            total_w = jnp.sum(eff_w, axis=-1, keepdims=True)
            positive = total_w > 0.0
            denom = jnp.where(positive, total_w, jnp.asarray(1.0, dtype=dtype))
            weighted_sum = jnp.sum(safe_cp * eff_w[..., None], axis=-2)
            values = jnp.where(positive, weighted_sum / denom, zero)
        return jnp.broadcast_to(
            values, target_cases + self.sample_shape + (self.coord_dim,)
        )

    def geometry_fingerprint(self) -> str:
        """Return a host-side digest of physical NURBS patch geometry and measure."""
        digest = hashlib.sha256()

        def update_array(label: str, value: Array | None) -> None:
            digest.update(label.encode("utf-8"))
            if value is None:
                digest.update(b"none")
                return
            array = np.ascontiguousarray(np.asarray(value))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))

        digest.update(b"nurbs_patches")
        digest.update(repr((self.param_dim, self.coord_dim)).encode("ascii"))
        update_array("control_points", self.control_points)
        update_array("control_weights", self.control_weights)
        update_array("control_param_coords", self.control_param_coords)
        update_array("control_mask", self.control_mask)
        for idx, (kv, km) in enumerate(
            zip(self.knot_vectors, self.knot_masks, strict=True)
        ):
            update_array(f"knot_vectors:{idx}", kv)
            update_array(f"knot_masks:{idx}", km)
        update_array("degrees", self.degrees)
        update_array("patch_mask", self.patch_mask)
        update_array("patch_measure", self.patch_measure)
        update_array("patch_centroids", self.patch_centroids)
        return digest.hexdigest()


type OperatorInputSamples = FunctionSamples | NURBSPatchSamples


def _validate_sample_values(
    samples: OperatorInputSamples,
    /,
    *,
    case_ndim: int,
) -> tuple[tuple[int, ...], ...]:
    if isinstance(samples, NURBSPatchSamples):
        return ()
    if samples.values is None:
        return ()
    sample_shape = samples.sample_shape
    sample_ndim = len(sample_shape)
    array = samples.values
    if array.ndim < case_ndim + sample_ndim:
        raise ValueError(
            "FunctionSamples value rank is smaller than its case and sample rank."
        )
    if (
        sample_shape
        and tuple(array.shape[case_ndim : case_ndim + sample_ndim]) != sample_shape
    ):
        raise ValueError(
            "FunctionSamples values do not contain sample shape "
            f"{sample_shape} after {case_ndim} case axes; got {array.shape}."
        )
    return (tuple(array.shape[:case_ndim]),)


@final
class OperatorBatch(StrictModule, NonTrainableState):
    """Canonical named source/query representation for neural-operator evaluation."""

    inputs: frozendict[str, OperatorInputSamples]
    queries: frozendict[str, FunctionSamples]
    case_axes: tuple[str, ...]
    case_shape: tuple[int, ...]

    def __init__(
        self,
        *,
        inputs: Mapping[str, OperatorInputSamples],
        queries: Mapping[str, FunctionSamples],
        case_axes: Sequence[str] = (),
        case_shape: Sequence[int] | None = None,
    ) -> None:
        if not inputs:
            raise ValueError("OperatorBatch requires at least one input function.")
        if not queries:
            raise ValueError("OperatorBatch requires at least one query branch.")
        for name, value in inputs.items():
            if not str(name):
                raise ValueError("OperatorBatch input names must not be empty.")
            if not isinstance(value, (FunctionSamples, NURBSPatchSamples)):
                raise TypeError(
                    f"OperatorBatch input {name!r} must be FunctionSamples or NURBSPatchSamples."
                )
        for name, value in queries.items():
            if not str(name):
                raise ValueError("OperatorBatch query names must not be empty.")
            if not isinstance(value, FunctionSamples):
                raise TypeError(
                    f"OperatorBatch query {name!r} must be a FunctionSamples value."
                )

        axes = tuple(str(axis) for axis in case_axes)
        if len(set(axes)) != len(axes):
            raise ValueError("OperatorBatch case axis names must be unique.")
        case_ndim = len(axes)
        candidates: list[tuple[int, ...]] = []
        if case_shape is not None:
            candidates.append(tuple(case_shape))
        for samples in (*inputs.values(), *queries.values()):
            geometry_shape = samples.geometry_case_shape
            if geometry_shape:
                candidates.append(geometry_shape)
            candidates.extend(_validate_sample_values(samples, case_ndim=case_ndim))

        if case_ndim == 0:
            if any(candidate for candidate in candidates):
                raise ValueError("Per-case arrays require named OperatorBatch case_axes.")
            resolved_shape: tuple[int, ...] = ()
        else:
            if not candidates:
                raise ValueError(
                    "OperatorBatch case shape cannot be inferred; supply case_shape."
                )
            resolved_shape = candidates[0]
            if len(resolved_shape) != case_ndim:
                raise ValueError(
                    f"case_axes has rank {case_ndim}, but case shape is {resolved_shape}."
                )
            if any(candidate != resolved_shape for candidate in candidates[1:]):
                raise ValueError(
                    f"OperatorBatch inputs and queries have inconsistent case shapes: {tuple(candidates)}."
                )
            if any(size <= 0 for size in resolved_shape):
                raise ValueError("OperatorBatch case dimensions must be positive.")

        self.inputs = frozendict({str(name): value for name, value in inputs.items()})
        self.queries = frozendict({str(name): value for name, value in queries.items()})
        self.case_axes = axes
        self.case_shape = resolved_shape

    def input(self, name: str, /) -> OperatorInputSamples:
        if name not in self.inputs:
            raise KeyError(
                f"Unknown operator input {name!r}; expected one of {tuple(self.inputs)}."
            )
        return self.inputs[name]

    def function_input(self, name: str, /) -> FunctionSamples:
        """Return one named input narrowed to `FunctionSamples`."""
        sample = self.input(name)
        if not isinstance(sample, FunctionSamples):
            raise TypeError(
                f"Operator input {name!r} must be a FunctionSamples value; "
                f"got {type(sample).__name__}."
            )
        return sample

    def nurbs_input(self, name: str, /) -> NURBSPatchSamples:
        """Return one named input narrowed to `NURBSPatchSamples`."""
        sample = self.input(name)
        if not isinstance(sample, NURBSPatchSamples):
            raise TypeError(
                f"Operator input {name!r} must be a NURBSPatchSamples value; "
                f"got {type(sample).__name__}."
            )
        return sample

    def query(self, name: str, /) -> FunctionSamples:
        if name not in self.queries:
            raise KeyError(
                f"Unknown operator query {name!r}; expected one of {tuple(self.queries)}."
            )
        return self.queries[name]

    def single_query_name(self, /) -> str:
        """Return the only query name or fail instead of silently selecting one."""
        if len(self.queries) != 1:
            raise ValueError(
                f"This operator requires exactly one query branch; got {tuple(self.queries)}."
            )
        return next(iter(self.queries))

    def require_single_query(self, /) -> FunctionSamples:
        """Return the only query or fail instead of silently selecting one."""
        if len(self.queries) != 1:
            raise ValueError(
                f"This operator requires exactly one query branch; got {tuple(self.queries)}."
            )
        return next(iter(self.queries.values()))

    def take(self, index: Any, /, *, axis: int | str = 0) -> "OperatorBatch":
        """Index one named case axis while preserving all sample metadata."""
        return slice_operator_batch(self, index, axis=axis)


OperatorClassificationKind: TypeAlias = Literal[
    "binary",
    "multiclass",
    "multilabel",
    "ordinal",
]
OperatorClassificationTarget: TypeAlias = Literal["hard", "soft"]
OperatorOrdinalCutpointPolicy: TypeAlias = Literal["fixed", "learned"]


@final
class OperatorClassificationSpec(StrictModule):
    """Portable classification semantics for one operator output.

    Class identities are deliberately restricted to ordered, non-empty strings.
    The specification is therefore JSON-safe and never captures a Python label
    object or an ML ``TargetSchema`` instance.
    """

    kind: OperatorClassificationKind
    classes: tuple[str, ...]
    target: OperatorClassificationTarget
    thresholds: tuple[float, ...]
    cutpoint_policy: OperatorOrdinalCutpointPolicy

    def __init__(
        self,
        kind: OperatorClassificationKind,
        classes: Sequence[str],
        /,
        *,
        target: OperatorClassificationTarget = "hard",
        thresholds: Sequence[float] = (),
        cutpoint_policy: OperatorOrdinalCutpointPolicy = "fixed",
    ) -> None:
        kind = parse(kind, OperatorClassificationKind, "kind")
        target = parse(target, OperatorClassificationTarget, "target")
        if any(not isinstance(label, str) for label in classes):
            raise TypeError("Operator classification classes must be strings.")
        ordered = tuple(classes)
        if any(not label for label in ordered) or len(set(ordered)) != len(ordered):
            raise ValueError(
                "Operator classification classes must be non-empty and unique."
            )
        minimum = 3 if kind == "ordinal" else (1 if kind == "multilabel" else 2)
        exact = 2 if kind == "binary" else None
        if (exact is not None and len(ordered) != exact) or len(ordered) < minimum:
            requirement = "exactly two" if exact is not None else f"at least {minimum}"
            raise ValueError(
                f"{kind} classification requires {requirement} ordered classes."
            )
        cutpoint_policy = parse(
            cutpoint_policy, OperatorOrdinalCutpointPolicy, "cutpoint_policy"
        )
        resolved_thresholds = tuple(float(value) for value in thresholds)
        if kind == "ordinal":
            if cutpoint_policy == "fixed":
                if len(resolved_thresholds) != len(ordered) - 1:
                    raise ValueError(
                        "Fixed ordinal classification requires one threshold between each adjacent pair of classes."
                    )
                if any(not math.isfinite(value) for value in resolved_thresholds) or any(
                    right <= left
                    for left, right in zip(
                        resolved_thresholds,
                        resolved_thresholds[1:],
                        strict=False,
                    )
                ):
                    raise ValueError(
                        "Ordinal thresholds must be finite and strictly increasing."
                    )
            elif resolved_thresholds:
                raise ValueError(
                    "Learned ordinal cutpoints live in the model head, not the spec."
                )
        elif resolved_thresholds or cutpoint_policy != "fixed":
            raise ValueError(
                "Only ordinal classification accepts cutpoint configuration."
            )
        self.kind = kind
        self.classes = ordered
        self.target = target
        self.thresholds = resolved_thresholds
        self.cutpoint_policy = cutpoint_policy

    @property
    def class_count(self) -> int:
        return len(self.classes)

    @property
    def prediction_channel_shape(self) -> tuple[int, ...]:
        if self.kind == "binary":
            return ()
        if self.kind == "ordinal":
            return () if self.cutpoint_policy == "fixed" else (self.class_count - 1,)
        return (self.class_count,)

    @property
    def target_channel_shape(self) -> tuple[int, ...]:
        if self.kind == "multilabel" or (
            self.target == "soft" and self.kind in ("multiclass", "ordinal")
        ):
            return (self.class_count,)
        return ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "classes": list(self.classes),
            "target": self.target,
            "thresholds": list(self.thresholds),
            "cutpoint_policy": self.cutpoint_policy,
        }

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        /,
    ) -> "OperatorClassificationSpec":
        expected = {
            "kind",
            "classes",
            "target",
            "thresholds",
            "cutpoint_policy",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "Operator classification spec must use canonical fields; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        return cls(
            value["kind"],
            value["classes"],
            target=value["target"],
            thresholds=value["thresholds"],
            cutpoint_policy=value["cutpoint_policy"],
        )


@final
class OperatorOutputSpec(StrictModule):
    """Explicit prediction and target contracts for one operator output."""

    channels: int | Literal["scalar"]
    component_names: tuple[str, ...]
    classification: OperatorClassificationSpec | None

    def __init__(
        self,
        channels: int | Literal["scalar"] = "scalar",
        /,
        *,
        component_names: Sequence[str] = (),
        classification: OperatorClassificationSpec | None = None,
    ) -> None:
        if channels == "scalar":
            count = 1
        else:
            count = int(channels)
            if count <= 0:
                raise ValueError("Operator output channels must be positive.")
        names = tuple(str(name) for name in component_names)
        if names and (channels == "scalar" or len(names) != count):
            raise ValueError(
                "component_names must be empty for scalar output or match channel count."
            )
        if len(set(names)) != len(names):
            raise ValueError("Operator output component names must be unique.")
        if classification is not None:
            if not isinstance(classification, OperatorClassificationSpec):
                raise TypeError(
                    "classification must be an OperatorClassificationSpec or None."
                )
            expected_channels: int | Literal["scalar"] = (
                "scalar"
                if not classification.prediction_channel_shape
                else classification.prediction_channel_shape[0]
            )
            if channels != expected_channels:
                raise ValueError(
                    f"{classification.kind} classification requires output channels "
                    f"{expected_channels!r}; got {channels!r}."
                )
            if names:
                raise ValueError(
                    "Classification class order belongs to classification.classes, not physical component_names."
                )
        self.channels = channels
        self.component_names = names
        self.classification = classification

    @property
    def channel_shape(self) -> tuple[int, ...]:
        return () if self.channels == "scalar" else (int(self.channels),)

    @property
    def target_channel_shape(self) -> tuple[int, ...]:
        classification = self.classification
        return (
            self.channel_shape
            if classification is None
            else classification.target_channel_shape
        )

    def prediction_shape(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str | None = None,
    ) -> tuple[int, ...]:
        query = (
            batch.require_single_query()
            if query_name is None
            else batch.query(query_name)
        )
        return batch.case_shape + query.sample_shape + self.channel_shape

    def target_shape(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str | None = None,
    ) -> tuple[int, ...]:
        query = (
            batch.require_single_query()
            if query_name is None
            else batch.query(query_name)
        )
        return batch.case_shape + query.sample_shape + self.target_channel_shape

    def expected_shape(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str | None = None,
    ) -> tuple[int, ...]:
        """Backward-compatible alias for the prediction shape."""
        return self.prediction_shape(batch, query_name=query_name)

    def validate_prediction(
        self,
        values: Array,
        batch: OperatorBatch,
        /,
        *,
        query_name: str | None = None,
    ) -> Array:
        array = jnp.asarray(values)
        expected = self.prediction_shape(batch, query_name=query_name)
        if tuple(array.shape) != expected:
            raise ValueError(
                f"Operator prediction shape must be {expected}; got {array.shape}."
            )
        classification = self.classification
        if classification is not None:
            if not jnp.issubdtype(array.dtype, jnp.inexact):
                raise TypeError(
                    "Operator classification predictions must be inexact logits."
                )
            query = (
                batch.require_single_query()
                if query_name is None
                else batch.query(query_name)
            )
            mask = query.mask_array(case_shape=batch.case_shape)
            finite = (
                jnp.all(jnp.isfinite(array), axis=-1)
                if self.channel_shape
                else jnp.isfinite(array)
            )
            array = eqx.error_if(
                array,
                jnp.any(mask & ~finite),
                "Active operator classification logits must be finite.",
            )
        return array

    def validate_target(
        self,
        values: Array,
        batch: OperatorBatch,
        /,
        *,
        query_name: str | None = None,
    ) -> Array:
        array = jnp.asarray(values)
        expected = self.target_shape(batch, query_name=query_name)
        if tuple(array.shape) != expected:
            raise ValueError(
                f"Operator target shape must be {expected}; got {array.shape}."
            )
        classification = self.classification
        if classification is not None:
            query = (
                batch.require_single_query()
                if query_name is None
                else batch.query(query_name)
            )
            mask = query.mask_array(case_shape=batch.case_shape)
            if classification.target == "hard":
                if not (
                    jnp.issubdtype(array.dtype, jnp.integer)
                    or jnp.issubdtype(array.dtype, jnp.bool_)
                ):
                    raise TypeError(
                        "Hard operator classification targets must retain an integer or Boolean dtype."
                    )
                if classification.kind in ("binary", "multilabel"):
                    valid = (array == 0) | (array == 1)
                else:
                    valid = (array >= 0) & (array < classification.class_count)
            else:
                if not jnp.issubdtype(array.dtype, jnp.inexact):
                    raise TypeError(
                        "Soft operator classification targets must be inexact."
                    )
                valid = jnp.isfinite(array) & (array >= 0.0) & (array <= 1.0)
                if classification.kind == "multiclass":
                    valid = jnp.all(valid, axis=-1) & (
                        jnp.abs(jnp.sum(array, axis=-1) - 1.0) <= 1e-6
                    )
            if valid.ndim > mask.ndim:
                mask = mask.reshape(mask.shape + (1,) * (valid.ndim - mask.ndim))
            array = eqx.error_if(
                array,
                jnp.any(mask & ~valid),
                "Active operator classification targets violate their declared semantics.",
            )
        return array

    def validate(
        self,
        values: Array,
        batch: OperatorBatch,
        /,
        *,
        query_name: str | None = None,
    ) -> Array:
        """Backward-compatible prediction validation."""
        return self.validate_prediction(values, batch, query_name=query_name)

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "channels": self.channels,
            "component_names": list(self.component_names),
        }
        if self.classification is not None:
            value["classification"] = self.classification.to_dict()
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> "OperatorOutputSpec":
        expected = {"channels", "component_names", "classification"}
        unknown = set(value) - expected
        if "channels" not in value or unknown:
            raise ValueError(
                "Operator output spec must use canonical fields; "
                f"missing={[] if 'channels' in value else ['channels']}, "
                f"unknown={sorted(unknown)}."
            )
        classification = value.get("classification")
        return cls(
            value["channels"],
            component_names=value.get("component_names", ()),
            classification=(
                None
                if classification is None
                else OperatorClassificationSpec.from_dict(classification)
            ),
        )


@final
class OperatorFieldBatch(StrictModule, NonTrainableState):
    """Values for one named output field bound to one named query branch."""

    values: Array
    query_name: str
    spec: OperatorOutputSpec

    @checked
    def __init__(
        self,
        values: Array,
        /,
        *,
        query_name: str,
        spec: OperatorOutputSpec,
    ) -> None:
        resolved_query = str(query_name)
        if not resolved_query:
            raise ValueError("Operator output fields require a query name.")
        self.values = jnp.asarray(values)
        self.query_name = resolved_query
        self.spec = spec


@final
class OperatorTargetBatch(StrictModule, NonTrainableState):
    """Named supervised fields bound to query branches and case axes."""

    fields: frozendict[str, OperatorFieldBatch]
    case_axes: tuple[str, ...]
    case_shape: tuple[int, ...]

    def __init__(
        self,
        fields: Mapping[str, OperatorFieldBatch],
        /,
        *,
        case_axes: Sequence[str] = (),
        case_shape: Sequence[int] = (),
    ) -> None:
        field_map = frozendict({str(name): field for name, field in fields.items()})
        for name, field in field_map.items():
            if not name:
                raise ValueError("Operator target field names must be non-empty.")
            if not isinstance(field, OperatorFieldBatch):
                raise TypeError(
                    f"Operator target field {name!r} must be an OperatorFieldBatch."
                )
        axes = tuple(str(axis) for axis in case_axes)
        shape = tuple(case_shape)
        if len(axes) != len(shape):
            raise ValueError("case_axes and case_shape must have equal lengths.")
        if len(set(axes)) != len(axes) or any(not axis for axis in axes):
            raise ValueError("case axis names must be unique and non-empty.")
        if any(size <= 0 for size in shape):
            raise ValueError("case_shape entries must be positive.")
        self.fields = field_map
        self.case_axes = axes
        self.case_shape = shape

    @classmethod
    def from_arrays(
        cls,
        values: Mapping[str, Array],
        batch: OperatorBatch,
        /,
        *,
        query_names: Mapping[str, str] | None = None,
        specs: Mapping[str, OperatorOutputSpec] | None = None,
    ) -> "OperatorTargetBatch":
        """Build and validate named target arrays against an operator batch."""
        if not values:
            return cls(
                {},
                case_axes=batch.case_axes,
                case_shape=batch.case_shape,
            )
        names = tuple(str(name) for name in values)
        if query_names is None:
            query = next(iter(batch.queries)) if len(batch.queries) == 1 else None
            if query is None:
                raise ValueError(
                    "query_names is required when a batch has multiple query branches."
                )
            resolved_queries = {name: query for name in names}
        else:
            if set(query_names) != set(names):
                raise ValueError("query_names must define every target field.")
            resolved_queries = {name: str(query_names[name]) for name in names}
        if specs is not None and set(specs) != set(names):
            raise ValueError("specs must define every target field.")
        fields: dict[str, OperatorFieldBatch] = {}
        for name, value in values.items():
            query_name = resolved_queries[name]
            if query_name not in batch.queries:
                raise KeyError(
                    f"Unknown target query {query_name!r}; expected one of {tuple(batch.queries)}."
                )
            array = jnp.asarray(value)
            if specs is None:
                prefix = batch.case_shape + batch.query(query_name).sample_shape
                if tuple(array.shape[: len(prefix)]) != prefix:
                    raise ValueError(
                        f"Target field {name!r} must start with shape {prefix}; got {array.shape}."
                    )
                trailing = tuple(array.shape[len(prefix) :])
                if not trailing:
                    spec = OperatorOutputSpec("scalar")
                elif len(trailing) == 1:
                    spec = OperatorOutputSpec(trailing[0])
                else:
                    raise ValueError(
                        f"Target field {name!r} may have at most one channel axis."
                    )
            else:
                spec = specs[name]
            fields[name] = OperatorFieldBatch(
                array,
                query_name=query_name,
                spec=spec,
            )
        target = cls(
            fields,
            case_axes=batch.case_axes,
            case_shape=batch.case_shape,
        )
        target.validate(batch)
        return target

    def field(self, name: str, /) -> OperatorFieldBatch:
        if name not in self.fields:
            raise KeyError(
                f"Unknown operator target field {name!r}; expected one of {tuple(self.fields)}."
            )
        return self.fields[name]

    def validate(self, batch: OperatorBatch, /) -> None:
        if self.case_axes != batch.case_axes or self.case_shape != batch.case_shape:
            raise ValueError(
                "Operator target case axes and shape must match the input batch."
            )
        for name, field in self.fields.items():
            if field.query_name not in batch.queries:
                raise KeyError(
                    f"Target field {name!r} references unknown query {field.query_name!r}."
                )
            field.spec.validate_target(
                field.values,
                batch,
                query_name=field.query_name,
            )

    def take(self, index: Any, /, *, axis: int | str = 0) -> "OperatorTargetBatch":
        if isinstance(axis, str):
            if axis not in self.case_axes:
                raise KeyError(f"Unknown case axis {axis!r}; expected {self.case_axes}.")
            position = self.case_axes.index(axis)
        else:
            position = int(axis)
            if position < 0:
                position += len(self.case_axes)
            if position < 0 or position >= len(self.case_axes):
                raise ValueError("Case axis index is out of range.")
        if isinstance(index, int):
            axes = self.case_axes[:position] + self.case_axes[position + 1 :]
            shape = self.case_shape[:position] + self.case_shape[position + 1 :]
        else:
            if isinstance(index, slice):
                size = len(range(*index.indices(self.case_shape[position])))
            else:
                size = jnp.asarray(index).size
            axes = self.case_axes
            shape_list = list(self.case_shape)
            shape_list[position] = size
            shape = tuple(shape_list)
        return OperatorTargetBatch(
            {
                name: OperatorFieldBatch(
                    _take_array(field.values, index, position),
                    query_name=field.query_name,
                    spec=field.spec,
                )
                for name, field in self.fields.items()
            },
            case_axes=axes,
            case_shape=shape,
        )

    def map_values(
        self,
        function: Callable[[Array], Array],
        /,
    ) -> "OperatorTargetBatch":
        """Transform every named target array while preserving its contract."""
        return OperatorTargetBatch(
            {
                name: OperatorFieldBatch(
                    function(field.values),
                    query_name=field.query_name,
                    spec=field.spec,
                )
                for name, field in self.fields.items()
            },
            case_axes=self.case_axes,
            case_shape=self.case_shape,
        )


@final
class OperatorPrediction(StrictModule, NonTrainableState):
    """Named output fields retaining query and case-axis semantics."""

    fields: frozendict[str, OperatorFieldBatch]
    queries: frozendict[str, FunctionSamples]
    case_axes: tuple[str, ...]
    case_shape: tuple[int, ...]

    def __init__(
        self,
        fields: Mapping[str, OperatorFieldBatch],
        queries: Mapping[str, FunctionSamples],
        /,
        *,
        case_axes: Sequence[str] = (),
        case_shape: Sequence[int] | None = None,
    ) -> None:
        if not fields:
            raise ValueError("OperatorPrediction requires at least one named field.")
        if not queries:
            raise ValueError("OperatorPrediction requires at least one named query.")
        axes = tuple(str(axis) for axis in case_axes)
        shape = () if case_shape is None else tuple(case_shape)
        if len(axes) != len(shape):
            raise ValueError("OperatorPrediction case_axes and case_shape ranks differ.")
        query_map = frozendict({str(name): value for name, value in queries.items()})
        for name, query in query_map.items():
            if not name or not isinstance(query, FunctionSamples):
                raise TypeError(
                    "OperatorPrediction queries must map non-empty names to FunctionSamples."
                )
            geometry_shape = query.geometry_case_shape
            if geometry_shape and geometry_shape != shape:
                raise ValueError(
                    f"Prediction query {name!r} has case shape {geometry_shape}; expected {shape}."
                )
        field_map = frozendict({str(name): value for name, value in fields.items()})
        for name, field in field_map.items():
            if not name or not isinstance(field, OperatorFieldBatch):
                raise TypeError(
                    "OperatorPrediction fields must map non-empty names to OperatorFieldBatch values."
                )
            if field.query_name not in query_map:
                raise ValueError(
                    f"Output field {name!r} references unknown query {field.query_name!r}."
                )
            expected = (
                shape
                + query_map[field.query_name].sample_shape
                + field.spec.channel_shape
            )
            if tuple(field.values.shape) != expected:
                raise ValueError(
                    f"Operator output field {name!r} must have shape {expected}; got {field.values.shape}."
                )
            if field.spec.classification is not None and not jnp.issubdtype(
                field.values.dtype, jnp.inexact
            ):
                raise TypeError(
                    f"Operator classification output field {name!r} must contain inexact logits."
                )
        self.fields = field_map
        self.queries = query_map
        self.case_axes = axes
        self.case_shape = shape

    @classmethod
    def from_field(
        cls,
        name: str,
        values: Array,
        query_name: str,
        query: FunctionSamples,
        /,
        *,
        spec: OperatorOutputSpec,
        case_axes: Sequence[str] = (),
        case_shape: Sequence[int] | None = None,
    ) -> "OperatorPrediction":
        """Construct the common one-field prediction without weakening its schema."""
        return cls(
            {
                str(name): OperatorFieldBatch(
                    values,
                    query_name=query_name,
                    spec=spec,
                )
            },
            {str(query_name): query},
            case_axes=case_axes,
            case_shape=case_shape,
        )

    def field(self, name: str, /) -> OperatorFieldBatch:
        if name not in self.fields:
            raise KeyError(
                f"Unknown operator output field {name!r}; expected one of {tuple(self.fields)}."
            )
        return self.fields[name]

    def query_geometry(self, name: str, /) -> FunctionSamples:
        if name not in self.queries:
            raise KeyError(
                f"Unknown prediction query {name!r}; expected one of {tuple(self.queries)}."
            )
        return self.queries[name]


def tensor_product(factors: Sequence[Array], /) -> Array:
    """Return the outer product of one-dimensional factors."""
    factors_ = tuple(jnp.asarray(factor) for factor in factors)
    if not factors_:
        return jnp.asarray(1.0, dtype=jnp.float64)
    result = factors_[0]
    for factor in factors_[1:]:
        result = jnp.multiply.outer(result, factor)
    return result


def _pad_axis(array: Array, size: int, axis: int, /, *, value: Any) -> Array:
    width = int(size) - array.shape[axis]
    if width < 0:
        raise ValueError(
            f"Cannot pad axis of size {array.shape[axis]} to smaller size {size}."
        )
    padding = [(0, 0)] * array.ndim
    padding[axis] = (0, width)
    return jnp.pad(array, padding, constant_values=value)


def pad_function_samples(
    samples: FunctionSamples,
    size: int,
    /,
    *,
    case_shape: Sequence[int] = (),
) -> FunctionSamples:
    """Pad one point-cloud sample axis and materialize a validity mask."""
    if samples.axes or samples.coordinates is None or len(samples.sample_shape) != 1:
        raise ValueError("Only point-cloud FunctionSamples can be padded.")
    target = int(size)
    current = samples.sample_shape[0]
    if target < current:
        raise ValueError(f"Cannot pad {current} points to {target}.")
    cases = tuple(case_shape)
    case_ndim = len(cases)
    coordinates = _pad_axis(
        samples.coordinates_array(case_shape=cases),
        target,
        case_ndim,
        value=0.0,
    )
    quadrature = _pad_axis(
        samples.quadrature(case_shape=cases),
        target,
        case_ndim,
        value=0.0,
    )
    mask = _pad_axis(
        samples.mask_array(case_shape=cases),
        target,
        case_ndim,
        value=False,
    )
    if samples.values is None:
        values = None
    else:
        values = _pad_axis(samples.values, target, case_ndim, value=0)
    return FunctionSamples(
        values=values,
        coordinates=coordinates,
        quadrature_weights=quadrature,
        mask=mask,
        topology=(
            None
            if samples.topology is None
            else pad_operator_topology(samples.topology, target)
        ),
        dtype=samples.geometry_dtype,
    )


def _pad_two_axes(
    array: Array,
    first_size: int,
    first_axis: int,
    second_size: int,
    second_axis: int,
    /,
    *,
    value: Any,
) -> Array:
    padded = _pad_axis(array, first_size, first_axis, value=value)
    return _pad_axis(padded, second_size, second_axis, value=value)


def _resolve_nurbs_pad_targets(
    samples: NURBSPatchSamples,
    *,
    num_patches: int | None,
    max_ctrl: int | None,
    max_knots: Sequence[int] | None,
) -> tuple[int, int, tuple[int, ...]]:
    current_patches = samples.control_points.shape[-3]
    current_ctrl = samples.control_points.shape[-2]
    current_knots = tuple(kv.shape[-1] for kv in samples.knot_vectors)
    target_patches = (
        current_patches
        if num_patches is None
        else positive_integer(num_patches, "num_patches")
    )
    target_ctrl = (
        current_ctrl if max_ctrl is None else positive_integer(max_ctrl, "max_ctrl")
    )
    if max_knots is None:
        target_knots = current_knots
    else:
        target_knots = tuple(positive_integer(size, "max_knots") for size in max_knots)
        if len(target_knots) != samples.param_dim:
            raise ValueError(
                f"max_knots must have length param_dim={samples.param_dim}; "
                f"got {len(target_knots)}."
            )
    if target_patches < current_patches:
        raise ValueError(f"Cannot pad {current_patches} patches to {target_patches}.")
    if target_ctrl < current_ctrl:
        raise ValueError(f"Cannot pad {current_ctrl} control points to {target_ctrl}.")
    for axis_idx, (curr, tgt) in enumerate(zip(current_knots, target_knots, strict=True)):
        if tgt < curr:
            raise ValueError(f"Cannot pad knot axis {axis_idx} from {curr} to {tgt}.")
    return target_patches, target_ctrl, target_knots


def _broadcast_nurbs_case(
    array: Array, cases: tuple[int, ...], trailing_ndim: int, /
) -> Array:
    return jnp.broadcast_to(array, cases + tuple(array.shape[-trailing_ndim:]))


def _pad_nurbs_optional_array(
    array: Array | None,
    trailing_ndim: int,
    *,
    cases: tuple[int, ...],
    target_patches: int,
    fill_value: Array,
) -> Array | None:
    if array is None:
        return None
    return _pad_axis(
        _broadcast_nurbs_case(array, cases, trailing_ndim),
        target_patches,
        len(cases),
        value=fill_value,
    )


def _pad_nurbs_control_and_knots(
    samples: NURBSPatchSamples,
    *,
    cases: tuple[int, ...],
    target_patches: int,
    target_ctrl: int,
    target_knots: tuple[int, ...],
) -> tuple[
    Array, Array, Array, Array, tuple[Array, ...], tuple[Array, ...], Array, Array
]:
    case_ndim = len(cases)
    dtype = samples.control_points.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    cp = _pad_two_axes(
        _broadcast_nurbs_case(samples.control_points, cases, 3),
        target_patches,
        case_ndim,
        target_ctrl,
        case_ndim + 1,
        value=zero,
    )
    cw = _pad_two_axes(
        _broadcast_nurbs_case(samples.control_weights, cases, 2),
        target_patches,
        case_ndim,
        target_ctrl,
        case_ndim + 1,
        value=one,
    )
    cpc = _pad_two_axes(
        _broadcast_nurbs_case(samples.control_param_coords, cases, 3),
        target_patches,
        case_ndim,
        target_ctrl,
        case_ndim + 1,
        value=zero,
    )
    cmask = _pad_two_axes(
        _broadcast_nurbs_case(samples.control_mask, cases, 2),
        target_patches,
        case_ndim,
        target_ctrl,
        case_ndim + 1,
        value=False,
    )
    kv_padded = tuple(
        _pad_two_axes(
            _broadcast_nurbs_case(kv, cases, 2),
            target_patches,
            case_ndim,
            tgt_k,
            case_ndim + 1,
            value=zero,
        )
        for kv, tgt_k in zip(samples.knot_vectors, target_knots, strict=True)
    )
    km_padded = tuple(
        _pad_two_axes(
            _broadcast_nurbs_case(km, cases, 2),
            target_patches,
            case_ndim,
            tgt_k,
            case_ndim + 1,
            value=False,
        )
        for km, tgt_k in zip(samples.knot_masks, target_knots, strict=True)
    )
    deg = _pad_axis(
        _broadcast_nurbs_case(samples.degrees, cases, 2),
        target_patches,
        case_ndim,
        value=jnp.asarray(0, dtype=jnp.int32),
    )
    pmask = _pad_axis(
        _broadcast_nurbs_case(samples.patch_mask, cases, 1),
        target_patches,
        case_ndim,
        value=False,
    )
    return cp, cw, cpc, cmask, kv_padded, km_padded, deg, pmask


@checked
def pad_nurbs_patch_samples(
    samples: NURBSPatchSamples,
    /,
    *,
    num_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: Sequence[int] | None = None,
    case_shape: Sequence[int] = (),
) -> NURBSPatchSamples:
    """Pad patch, control-point, and knot capacities of `NURBSPatchSamples`."""
    target_patches, target_ctrl, target_knots = _resolve_nurbs_pad_targets(
        samples,
        num_patches=num_patches,
        max_ctrl=max_ctrl,
        max_knots=max_knots,
    )
    cases = samples._target_case_shape(case_shape if case_shape else None)
    zero = jnp.asarray(0.0, dtype=samples.control_points.dtype)
    cp, cw, cpc, cmask, kv_padded, km_padded, deg, pmask = _pad_nurbs_control_and_knots(
        samples,
        cases=cases,
        target_patches=target_patches,
        target_ctrl=target_ctrl,
        target_knots=target_knots,
    )
    pmeasure = _pad_nurbs_optional_array(
        samples.patch_measure,
        1,
        cases=cases,
        target_patches=target_patches,
        fill_value=zero,
    )
    pcentroids = _pad_nurbs_optional_array(
        samples.patch_centroids,
        2,
        cases=cases,
        target_patches=target_patches,
        fill_value=zero,
    )
    pfeatures = (
        None
        if samples.patch_features is None
        else _pad_nurbs_optional_array(
            samples.patch_features,
            2,
            cases=cases,
            target_patches=target_patches,
            fill_value=jnp.asarray(0.0, dtype=samples.patch_features.dtype),
        )
    )
    return NURBSPatchSamples(
        control_points=cp,
        control_weights=cw,
        control_param_coords=cpc,
        control_mask=cmask,
        knot_vectors=kv_padded,
        knot_masks=km_padded,
        degrees=deg,
        patch_mask=pmask,
        patch_measure=pmeasure,
        patch_centroids=pcentroids,
        patch_features=pfeatures,
        dtype=samples.geometry_dtype,
    )


def _take_array(array: Array, index: Any, axis: int, /) -> Array:
    if isinstance(index, slice):
        selection = [slice(None)] * array.ndim
        selection[axis] = index
        return array[tuple(selection)]
    if isinstance(index, int):
        return jnp.take(array, index, axis=axis)
    indices = jnp.asarray(index, dtype=jnp.int32)
    if indices.ndim != 1:
        raise ValueError("Case index arrays must be one-dimensional.")
    return jnp.take(array, indices, axis=axis)


def _slice_function_samples(
    samples: FunctionSamples,
    index: Any,
    axis: int,
    /,
    *,
    case_ndim: int,
) -> FunctionSamples:
    if samples.values is None:
        values = None
    else:
        values = _take_array(samples.values, index, axis)

    def slice_geometry(array: Array | None, sample_ndim: int) -> Array | None:
        if array is None:
            return None
        if array.ndim == sample_ndim:
            return array
        return _take_array(array, index, axis)

    coordinates = slice_geometry(samples.coordinates, 2)
    quadrature = slice_geometry(
        samples.quadrature_weights,
        len(samples.sample_shape),
    )
    mask = slice_geometry(samples.mask, len(samples.sample_shape))
    del case_ndim
    topology = samples.topology
    if topology is not None and topology.case_shape:
        topology = slice_operator_topology(topology, index, axis)
    return FunctionSamples(
        values=values,
        axes=samples.axes,
        coordinates=coordinates,
        quadrature_weights=quadrature,
        mask=mask,
        topology=topology,
        dtype=samples.geometry_dtype,
    )


def _slice_nurbs_samples(
    samples: NURBSPatchSamples,
    index: Any,
    axis: int,
    /,
) -> NURBSPatchSamples:
    if not samples.geometry_case_shape:
        return samples
    return NURBSPatchSamples(
        control_points=_take_array(samples.control_points, index, axis),
        control_weights=_take_array(samples.control_weights, index, axis),
        control_param_coords=_take_array(samples.control_param_coords, index, axis),
        control_mask=_take_array(samples.control_mask, index, axis),
        knot_vectors=tuple(_take_array(kv, index, axis) for kv in samples.knot_vectors),
        knot_masks=tuple(_take_array(km, index, axis) for km in samples.knot_masks),
        degrees=_take_array(samples.degrees, index, axis),
        patch_mask=_take_array(samples.patch_mask, index, axis),
        patch_measure=(
            None
            if samples.patch_measure is None
            else _take_array(samples.patch_measure, index, axis)
        ),
        patch_centroids=(
            None
            if samples.patch_centroids is None
            else _take_array(samples.patch_centroids, index, axis)
        ),
        patch_features=(
            None
            if samples.patch_features is None
            else _take_array(samples.patch_features, index, axis)
        ),
        dtype=samples.geometry_dtype,
    )


def _slice_samples(
    samples: OperatorInputSamples,
    index: Any,
    axis: int,
    /,
    *,
    case_ndim: int,
) -> OperatorInputSamples:
    if isinstance(samples, NURBSPatchSamples):
        return _slice_nurbs_samples(samples, index, axis)
    return _slice_function_samples(samples, index, axis, case_ndim=case_ndim)


def slice_operator_batch(
    batch: OperatorBatch,
    index: Any,
    /,
    *,
    axis: int | str = 0,
) -> OperatorBatch:
    """Index an operator batch along one case axis."""
    if isinstance(axis, str):
        if axis not in batch.case_axes:
            raise KeyError(f"Unknown case axis {axis!r}; expected {batch.case_axes}.")
        position = batch.case_axes.index(axis)
    else:
        position = int(axis)
        if position < 0:
            position += len(batch.case_axes)
        if position < 0 or position >= len(batch.case_axes):
            raise ValueError("Case axis index is out of range.")
    inputs = {
        name: _slice_samples(
            samples,
            index,
            position,
            case_ndim=len(batch.case_axes),
        )
        for name, samples in batch.inputs.items()
    }
    queries = {
        name: _slice_function_samples(
            samples,
            index,
            position,
            case_ndim=len(batch.case_axes),
        )
        for name, samples in batch.queries.items()
    }
    if isinstance(index, int):
        axes = batch.case_axes[:position] + batch.case_axes[position + 1 :]
        shape = batch.case_shape[:position] + batch.case_shape[position + 1 :]
    else:
        if isinstance(index, slice):
            size = len(range(*index.indices(batch.case_shape[position])))
        else:
            size = jnp.asarray(index).size
        axes = batch.case_axes
        shape_list = list(batch.case_shape)
        shape_list[position] = size
        shape = tuple(shape_list)
    return OperatorBatch(
        inputs=inputs,
        queries=queries,
        case_axes=axes,
        case_shape=shape,
    )


def _axes_match(left: tuple[OperatorAxis, ...], right: tuple[OperatorAxis, ...]) -> bool:
    if len(left) != len(right):
        return False
    return all(
        a.name == b.name
        and a.basis == b.basis
        and a.periodic == b.periodic
        and bool(jnp.array_equal(a.nodes, b.nodes))
        and (
            (a.quadrature_weights is None and b.quadrature_weights is None)
            or (
                a.quadrature_weights is not None
                and b.quadrature_weights is not None
                and bool(jnp.array_equal(a.quadrature_weights, b.quadrature_weights))
            )
        )
        for a, b in zip(left, right, strict=True)
    )


def _stack_function_samples(
    samples: Sequence[FunctionSamples],
    case_shapes: Sequence[tuple[int, ...]],
    /,
) -> FunctionSamples:
    first = samples[0]
    if any(not _axes_match(first.axes, item.axes) for item in samples[1:]):
        raise ValueError("Tensor-grid axes must match when stacking operator batches.")
    if first.coordinates is None and any(
        item.coordinates is not None for item in samples[1:]
    ):
        raise ValueError("FunctionSamples geometry kinds must match when stacking.")
    # Preserve a genuinely shared geometry owner when collating cases. In
    # particular, do not materialize shared tensor-grid quadrature/masks into
    # case-dependent geometry, which violates fixed-query task contracts.
    # Ownership rather than equal array values matters: explicitly per-case
    # geometry must remain per-case, even when its current values coincide.
    shared_geometry = not first.geometry_case_shape and all(
        not item.geometry_case_shape
        and item.support_id == first.support_id
        and item.measure_id == first.measure_id
        and item.coordinates is first.coordinates
        and item.quadrature_weights is first.quadrature_weights
        and item.mask is first.mask
        and item.topology is first.topology
        and all(left is right for left, right in zip(first.axes, item.axes, strict=True))
        for item in samples[1:]
    )
    if shared_geometry:
        prepared = tuple(samples)
        coordinates = first.coordinates
        quadrature = first.quadrature_weights
        mask = first.mask
    elif first.coordinates is not None:
        target = max(item.sample_shape[0] for item in samples)
        prepared = tuple(
            pad_function_samples(item, target, case_shape=shape)
            for item, shape in zip(samples, case_shapes, strict=True)
        )
        coordinates = jnp.stack(
            tuple(cast(Array, item.coordinates) for item in prepared),
            axis=0,
        )
        quadrature = jnp.stack(
            tuple(cast(Array, item.quadrature_weights) for item in prepared),
            axis=0,
        )
        mask = jnp.stack(
            tuple(cast(Array, item.mask) for item in prepared),
            axis=0,
        )
    elif first.axes:
        prepared = tuple(samples)
        coordinates = None
        quadrature = jnp.stack(
            tuple(
                item.quadrature(case_shape=shape)
                for item, shape in zip(samples, case_shapes, strict=True)
            ),
            axis=0,
        )
        mask = jnp.stack(
            tuple(
                item.mask_array(case_shape=shape)
                for item, shape in zip(samples, case_shapes, strict=True)
            ),
            axis=0,
        )
    else:
        prepared = tuple(samples)
        coordinates = None
        quadrature = None
        mask = None

    topology_presence = tuple(item.topology is not None for item in prepared)
    if any(topology_presence) and not all(topology_presence):
        raise ValueError("FunctionSamples topology must all be present or all be absent.")
    if shared_geometry:
        topology = first.topology
    elif all(topology_presence):
        topologies = tuple(
            broadcast_operator_topology(
                cast(OperatorTopology, item.topology),
                case_shape,
            )
            for item, case_shape in zip(prepared, case_shapes, strict=True)
        )
        topology = stack_operator_topologies(topologies)
    else:
        topology = None
    if first.values is None:
        if any(item.values is not None for item in prepared[1:]):
            raise ValueError("FunctionSamples values must all be present or all be None.")
        values = None
    else:
        if any(item.values is None for item in prepared[1:]):
            raise ValueError("FunctionSamples values must all be present or all be None.")
        values = jnp.stack(
            tuple(cast(Array, item.values) for item in prepared),
            axis=0,
        )
    return FunctionSamples(
        values=values,
        axes=first.axes,
        coordinates=coordinates,
        quadrature_weights=quadrature,
        mask=mask,
        topology=topology,
        support_id=first.support_id if shared_geometry else None,
        measure_id=first.measure_id if shared_geometry else None,
        # Stacked point clouds keep their promoted coordinate precision.
        dtype=(
            first.geometry_dtype
            if coordinates is None
            else real_precision_dtype_name(coordinates.dtype)
        ),
    )


def _validate_nurbs_stack_compatibility(samples: Sequence[NURBSPatchSamples], /) -> None:
    first = samples[0]
    if any(
        item.param_dim != first.param_dim or item.coord_dim != first.coord_dim
        for item in samples[1:]
    ):
        raise ValueError(
            "NURBSPatchSamples param_dim and coord_dim must match when stacking."
        )
    for attr_name, present in (
        ("patch_measure", tuple(item.patch_measure is not None for item in samples)),
        ("patch_centroids", tuple(item.patch_centroids is not None for item in samples)),
        ("patch_features", tuple(item.patch_features is not None for item in samples)),
    ):
        if any(present) and not all(present):
            raise ValueError(
                f"NURBSPatchSamples {attr_name} must all be present or all be None when stacking."
            )
    if first.patch_features is not None:
        expected_channels = first.patch_features.shape[-1]
        if any(
            item.patch_features is None
            or item.patch_features.shape[-1] != expected_channels
            for item in samples[1:]
        ):
            raise ValueError(
                "NURBSPatchSamples patch_features channels must match when stacking."
            )


def _nurbs_same_owner(left: NURBSPatchSamples, right: NURBSPatchSamples, /) -> bool:
    if (
        right.geometry_case_shape
        or right.support_id != left.support_id
        or right.measure_id != left.measure_id
    ):
        return False
    if (
        right.control_points is not left.control_points
        or right.control_weights is not left.control_weights
        or right.control_param_coords is not left.control_param_coords
        or right.control_mask is not left.control_mask
        or right.degrees is not left.degrees
        or right.patch_mask is not left.patch_mask
        or right.patch_measure is not left.patch_measure
        or right.patch_centroids is not left.patch_centroids
        or right.patch_features is not left.patch_features
    ):
        return False
    return all(
        a is b for a, b in zip(left.knot_vectors, right.knot_vectors, strict=True)
    ) and all(a is b for a, b in zip(left.knot_masks, right.knot_masks, strict=True))


def _pad_nurbs_stack_inputs(
    samples: Sequence[NURBSPatchSamples],
    case_shapes: Sequence[tuple[int, ...]],
    /,
) -> tuple[NURBSPatchSamples, ...]:
    max_patches = max(item.control_points.shape[-3] for item in samples)
    max_ctrl = max(item.control_points.shape[-2] for item in samples)
    max_knots = tuple(
        max(item.knot_vectors[axis_idx].shape[-1] for item in samples)
        for axis_idx in range(samples[0].param_dim)
    )
    return tuple(
        pad_nurbs_patch_samples(
            item,
            num_patches=max_patches,
            max_ctrl=max_ctrl,
            max_knots=max_knots,
            case_shape=shape,
        )
        for item, shape in zip(samples, case_shapes, strict=True)
    )


def _stack_optional_nurbs_field(
    prepared: tuple[NURBSPatchSamples, ...],
    getter: Callable[[NURBSPatchSamples], Array | None],
    field_name: str,
    /,
) -> Array | None:
    arrays: list[Array] = []
    for item in prepared:
        value = getter(item)
        if value is not None:
            arrays.append(value)
    if not arrays:
        return None
    if len(arrays) != len(prepared):
        raise ValueError(
            f"NURBSPatchSamples {field_name} must all be present or all be None when stacking."
        )
    return jnp.stack(tuple(arrays), axis=0)


def _stack_nurbs_samples(
    samples: Sequence[NURBSPatchSamples],
    case_shapes: Sequence[tuple[int, ...]],
    /,
) -> NURBSPatchSamples:
    first = samples[0]
    _validate_nurbs_stack_compatibility(samples)
    if not first.geometry_case_shape and all(
        _nurbs_same_owner(first, item) for item in samples[1:]
    ):
        return first

    prepared = _pad_nurbs_stack_inputs(samples, case_shapes)
    control_points = jnp.stack(tuple(item.control_points for item in prepared), axis=0)
    return NURBSPatchSamples(
        control_points=control_points,
        control_weights=jnp.stack(
            tuple(item.control_weights for item in prepared), axis=0
        ),
        control_param_coords=jnp.stack(
            tuple(item.control_param_coords for item in prepared), axis=0
        ),
        control_mask=jnp.stack(tuple(item.control_mask for item in prepared), axis=0),
        knot_vectors=tuple(
            jnp.stack(tuple(item.knot_vectors[axis_idx] for item in prepared), axis=0)
            for axis_idx in range(first.param_dim)
        ),
        knot_masks=tuple(
            jnp.stack(tuple(item.knot_masks[axis_idx] for item in prepared), axis=0)
            for axis_idx in range(first.param_dim)
        ),
        degrees=jnp.stack(tuple(item.degrees for item in prepared), axis=0),
        patch_mask=jnp.stack(tuple(item.patch_mask for item in prepared), axis=0),
        patch_measure=_stack_optional_nurbs_field(
            prepared, lambda item: item.patch_measure, "patch_measure"
        ),
        patch_centroids=_stack_optional_nurbs_field(
            prepared, lambda item: item.patch_centroids, "patch_centroids"
        ),
        patch_features=_stack_optional_nurbs_field(
            prepared, lambda item: item.patch_features, "patch_features"
        ),
        dtype=real_precision_dtype_name(control_points.dtype),
    )


def _stack_samples(
    samples: Sequence[OperatorInputSamples],
    case_shapes: Sequence[tuple[int, ...]],
    /,
) -> OperatorInputSamples:
    first = samples[0]
    if isinstance(first, NURBSPatchSamples):
        nurbs_items: list[NURBSPatchSamples] = []
        for item in samples:
            if not isinstance(item, NURBSPatchSamples):
                raise ValueError("Operator input sample kinds must match when stacking.")
            nurbs_items.append(item)
        return _stack_nurbs_samples(tuple(nurbs_items), case_shapes)
    function_items: list[FunctionSamples] = []
    for item in samples:
        if not isinstance(item, FunctionSamples):
            raise ValueError("Operator input sample kinds must match when stacking.")
        function_items.append(item)
    return _stack_function_samples(tuple(function_items), case_shapes)


def stack_operator_batches(
    batches: Sequence[OperatorBatch],
    /,
    *,
    case_axis: str = "batch",
) -> OperatorBatch:
    """Stack compatible batches, padding point clouds and NURBS patches to one shape."""
    batches_ = tuple(batches)
    if not batches_:
        raise ValueError("stack_operator_batches requires at least one batch.")
    first = batches_[0]
    if case_axis in first.case_axes:
        raise ValueError(f"New case axis {case_axis!r} already exists.")
    if any(batch.case_axes != first.case_axes for batch in batches_[1:]):
        raise ValueError("Existing case axes must match when stacking batches.")
    if any(batch.case_shape != first.case_shape for batch in batches_[1:]):
        raise ValueError("Existing case shapes must match when stacking batches.")
    names = tuple(first.inputs)
    if any(set(batch.inputs) != set(names) for batch in batches_[1:]):
        raise ValueError("Operator input names must match when stacking.")
    query_names = tuple(first.queries)
    if any(set(batch.queries) != set(query_names) for batch in batches_[1:]):
        raise ValueError("Operator query names must match when stacking.")
    case_shapes = tuple(batch.case_shape for batch in batches_)
    inputs = {
        name: _stack_samples(
            tuple(batch.input(name) for batch in batches_),
            case_shapes,
        )
        for name in names
    }
    queries = {
        name: _stack_function_samples(
            tuple(batch.query(name) for batch in batches_),
            case_shapes,
        )
        for name in query_names
    }
    return OperatorBatch(
        inputs=inputs,
        queries=queries,
        case_axes=(str(case_axis),) + first.case_axes,
        case_shape=(len(batches_),) + first.case_shape,
    )


register_artifact_value(
    "phydrax.operator:OperatorClassificationSpec", OperatorClassificationSpec
)
register_artifact_value("phydrax.operator:OperatorOutputSpec", OperatorOutputSpec)


__all__ = [
    "FunctionSamples",
    "NURBSCaseDims",
    "NURBSControlDim",
    "NURBSCoordDim",
    "NURBSFeatureDim",
    "NURBSParamDim",
    "NURBSPatchDim",
    "NURBSPatchSamples",
    "function_samples_with_values",
    "OperatorAxis",
    "OperatorBasis",
    "OperatorBatch",
    "OperatorClassificationKind",
    "OperatorClassificationSpec",
    "OperatorClassificationTarget",
    "OperatorInputSamples",
    "OperatorOrdinalCutpointPolicy",
    "OperatorFieldBatch",
    "OperatorCaseProvenance",
    "OperatorOutputSpec",
    "OperatorPrediction",
    "OperatorTargetBatch",
    "pad_function_samples",
    "pad_nurbs_patch_samples",
    "slice_operator_batch",
    "stack_operator_batches",
    "tensor_product",
]
