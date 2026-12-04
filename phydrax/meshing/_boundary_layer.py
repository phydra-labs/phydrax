#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native advancing boundary layers grown from triangle and quadrilateral walls.

The front is a column complex. Every wall vertex carries one column per smooth
sector (sectors split at convex ridges under the FAN corner policy), fan columns
interpolate across convex ridges, and corner patches close vertices where three
or more ridges meet. Columns point along the visibility-optimal direction
``argmax_{|d|=1} min_i n_i.d`` over the sector's face normals: the normalized
minimum-norm point of their convex hull, found exactly by enumerating the hull
faces of at most three normals and certified by a closed weak-duality gap.
Column heights follow
the explicit schedule, scaled by smooth concave curvature and by BVH-nearest
medial-crossing probes. Every layer is certified by Bernstein validity and by
exact-predicate intersection of its cell faces against earlier layers, the wall,
and the obstacles before it is accepted; collisions resolve only through the
control's explicit collision policy, and every rejection carries the offending
wall vertices and locations.

NumPy's ``add.at``, weighted ``bincount``, and ``cumsum`` accumulations here
are relied on to add contributions sequentially in their input index order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, final, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .._bvh import bvh_nearest_items, bvh_overlap_pair_blocks, PackedBVH, prepare_bvh
from .._fingerprint import (
    array_tree_fingerprint,
    canonical_fingerprint,
    canonical_json,
    plain_json_fingerprint,
)
from .._geometry_predicates import orient3d, PredicateMode
from .._meshcore import (
    angle_arccosine,
    angle_cosine,
    angle_sine,
    load_meshcore,
    point_triangle_distances,
    point_triangle_nearest_distances,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar
from ..discretization import (
    CellBlock,
    CellMesh,
    CellValidityCertificate,
    CellValidityPolicy,
    CellValidityStatus,
    certify_cell_geometry_validity,
)
from ..discretization._periodic_exact import (
    apply_periodic,
    exact_periodic_element,
    identification_orders,
)
from ..discretization._periodic_topology import _entity_vertex_rows, PeriodicMeshTopology
from ..geometry._rational import (
    binary64_dot,
    binary64_least_squares,
    binary64_matmul,
    binary64_norm,
    binary64_sum,
)
from ..geometry._source_identity import source_entity_id, source_entity_ids
from ..typing import checked
from ._association import _incidence_pairs, GeometryAssociation
from ._audit_topology import _orient3d, _triangle_pairs_intersect
from ._contracts import MeshingFailure, MeshingFailureCategory
from ._controls import (
    BoundaryLayerCollisionPolicy,
    BoundaryLayerControl,
    BoundaryLayerCornerPolicy,
    BoundaryLayerRoute,
)
from ._scope import MeshingEntityKind
from ._trace import MeshingStageKind


_STAGE = MeshingStageKind.LAYER_GENERATION.value
_BLOCK_NAMES = {
    "tetrahedron": "tetrahedra",
    "pyramid": "pyramids",
    "prism": "prisms",
    "hexahedron": "hexahedra",
    "triangle": "triangles",
    "quadrilateral": "quadrilaterals",
}
_VOLUME_KINDS = ("tetrahedron", "pyramid", "prism", "hexahedron")
_CELL_ARITY = {"tetrahedron": 4, "pyramid": 5, "prism": 6, "hexahedron": 8}
_TETRAHEDRON_FACE_ROUTES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
# Outward face loops per cell kind (phydrax reference orientation).
_FACE_ROUTES: dict[str, tuple[tuple[int, ...], ...]] = {
    "tetrahedron": _TETRAHEDRON_FACE_ROUTES,
    "simplex:3": _TETRAHEDRON_FACE_ROUTES,
    "pyramid": ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    "prism": ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    "hexahedron": (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ),
}
_WALL, _STRIP, _CORNER = 0, 1, 2
_SECTOR, _FAN, _CENTER = 0, 1, 2


# ---------------------------------------------------------------- public records


@final
class BoundaryLayerPolicy(StrictModule, NonTrainableState):
    """Numerical controls of native advancing-layer generation.

    ``proximity_fraction`` and ``curvature_fraction`` bound column heights by the
    medial crossing found with ``proximity_samples`` BVH-nearest probes per
    column and by the smooth concave radius of curvature. A foreign surface
    crosses a probe when it is nearer than ``1 - medial_tolerance`` times the
    distance to the column's own wall. Collision resolution scales colliding
    columns by ``reduction_factor`` until certified, at the physical thickness
    floor, or unable to make representable progress.
    ``simplex_cap`` closes quadrilateral cap faces with transition pyramids so
    the cap is a triangle surface for simplex core fill.
    """

    proximity_samples: int = eqx.field(static=True)
    proximity_fraction: float = eqx.field(static=True)
    curvature_fraction: float = eqx.field(static=True)
    medial_tolerance: float = eqx.field(static=True)
    reduction_factor: float = eqx.field(static=True)
    simplex_cap: bool = eqx.field(static=True)
    validity: CellValidityPolicy
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        proximity_samples: int = 16,
        proximity_fraction: float = 0.8,
        curvature_fraction: float = 0.8,
        medial_tolerance: float = 0.05,
        reduction_factor: float = 0.7,
        simplex_cap: bool = True,
        validity: CellValidityPolicy | None = None,
    ) -> None:
        if isinstance(proximity_samples, bool) or not isinstance(proximity_samples, int):
            raise TypeError("proximity_samples must be an integer.")
        if proximity_samples < 1:
            raise ValueError("proximity_samples must be positive.")
        fractions = {
            name: finite_real_scalar(value, name)
            for name, value in (
                ("proximity_fraction", proximity_fraction),
                ("curvature_fraction", curvature_fraction),
                ("reduction_factor", reduction_factor),
            )
        }
        if any(not 0.0 < value < 1.0 for value in fractions.values()):
            raise ValueError(
                "proximity_fraction, curvature_fraction, and reduction_factor must lie in (0, 1)."
            )
        tolerance = finite_real_scalar(medial_tolerance, "medial_tolerance")
        if not 0.0 <= tolerance < 1.0:
            raise ValueError("medial_tolerance must lie in [0, 1).")
        if not isinstance(simplex_cap, bool):
            raise TypeError("simplex_cap must be a bool.")
        validity_ = CellValidityPolicy() if validity is None else validity
        if not isinstance(validity_, CellValidityPolicy):
            raise TypeError("validity must be CellValidityPolicy or None.")
        self.proximity_samples = proximity_samples
        self.proximity_fraction = fractions["proximity_fraction"]
        self.curvature_fraction = fractions["curvature_fraction"]
        self.medial_tolerance = tolerance
        self.reduction_factor = fractions["reduction_factor"]
        self.simplex_cap = simplex_cap
        self.validity = validity_
        self.policy_id = canonical_fingerprint(
            {
                "kind": "boundary-layer-policy",
                "proximity_samples": proximity_samples,
                **fractions,
                "medial_tolerance": tolerance,
                "simplex_cap": simplex_cap,
                "validity": validity_.policy_id,
            }
        )


@final
class BoundaryLayerEvidence(StrictModule, NonTrainableState):
    """Measured layer realization and collision-resolution evidence.

    Thicknesses are increments of the minimum specified point-triangle distance
    from each column's layer vertices to the wall surface. These binary64
    distances are approximations; per-layer statistics cover every column that
    carries the layer. ``maximum_level_deviations[k]`` is the largest
    ``|d - s h_(k+1)|`` over the columns carrying layer ``k``: ``d`` the distance
    of the column's level ``k + 1`` vertex to the wall triangles, ``h_(k+1)``
    the scheduled level height and ``s`` the column's thickness scale: small on
    the advancing-front route, whose probed column stretch measures levels
    from the wall triangles, and the departure of the triangles from the
    smooth surface the native route measures levels from: the source surface
    of a CAD wall's frames, else the surface fitted through the wall vertices.
    ``layer_active[k]`` is ``True`` iff at least one surviving column carries
    requested layer ``k``. A requested layer carried by no surviving column has
    ``layer_active[k] == False`` and NaN achieved, minimum, and maximum
    thickness; every growth rate touching it
    (``achieved_growth_rates[k] = achieved_thicknesses[k + 1] /
    achieved_thicknesses[k]``) is NaN. The explicit ``terminated_vertex_count``,
    ``reduced_vertex_count``, and ``merged_vertex_count`` record why columns
    stopped short of or shrank the requested schedule.
    """

    requested_thicknesses: tuple[float, ...] = eqx.field(static=True)
    achieved_thicknesses: Array
    minimum_thicknesses: Array
    maximum_thicknesses: Array
    maximum_level_deviations: Array
    achieved_growth_rates: Array
    layer_active: Array
    column_count: int = eqx.field(static=True)
    fan_column_count: int = eqx.field(static=True)
    corner_patch_count: int = eqx.field(static=True)
    convex_ridge_count: int = eqx.field(static=True)
    concave_ridge_count: int = eqx.field(static=True)
    rim_vertex_count: int = eqx.field(static=True)
    minimum_visibility: float = eqx.field(static=True)
    maximum_stretch: float = eqx.field(static=True)
    collision_policy: BoundaryLayerCollisionPolicy = eqx.field(static=True)
    predicted_collision_vertex_count: int = eqx.field(static=True)
    detected_collision_count: int = eqx.field(static=True)
    resolution_iterations: int = eqx.field(static=True)
    reduced_vertex_count: int = eqx.field(static=True)
    terminated_vertex_count: int = eqx.field(static=True)
    merged_vertex_count: int = eqx.field(static=True)
    minimum_scale: float = eqx.field(static=True)
    cell_counts: tuple[tuple[str, int], ...] = eqx.field(static=True)
    certified_valid_count: int = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(self, **values: Any) -> None:
        requested = tuple(float(value) for value in values["requested_thicknesses"])
        if (
            not requested
            or not np.all(np.isfinite(requested))
            or np.any(np.asarray(requested) <= 0.0)
        ):
            raise ValueError("requested_thicknesses must be finite and positive.")
        layer_active = np.asarray(values["layer_active"], dtype=np.bool_)
        if layer_active.shape != (len(requested),):
            raise ValueError("layer_active must hold one entry per requested layer.")
        arrays = {
            name: np.asarray(values[name], dtype=np.float64)
            for name in (
                "achieved_thicknesses",
                "minimum_thicknesses",
                "maximum_thicknesses",
                "maximum_level_deviations",
                "achieved_growth_rates",
            )
        }
        layer_shape = (len(requested),)
        layered = (
            "achieved_thicknesses",
            "minimum_thicknesses",
            "maximum_thicknesses",
            "maximum_level_deviations",
        )
        if any(arrays[name].shape != layer_shape for name in layered) or arrays[
            "achieved_growth_rates"
        ].shape != (len(requested) - 1,):
            raise ValueError(
                "Boundary-layer thickness and growth arrays have invalid shapes."
            )
        for name in layered:
            array = arrays[name]
            if np.any(~np.isfinite(array[layer_active])) or np.any(
                ~np.isnan(array[~layer_active])
            ):
                raise ValueError(
                    f"{name} must be finite on active layers and NaN otherwise."
                )
        growth_active = layer_active[:-1] & layer_active[1:]
        growth = arrays["achieved_growth_rates"]
        if np.any(~np.isfinite(growth[growth_active])) or np.any(
            ~np.isnan(growth[~growth_active])
        ):
            raise ValueError(
                "achieved_growth_rates must be finite between active layers and NaN otherwise."
            )
        for name, array in arrays.items():
            setattr(self, name, jnp.asarray(array))
        self.layer_active = jnp.asarray(layer_active)
        self.requested_thicknesses = requested
        integers = (
            "column_count",
            "fan_column_count",
            "corner_patch_count",
            "convex_ridge_count",
            "concave_ridge_count",
            "rim_vertex_count",
            "predicted_collision_vertex_count",
            "detected_collision_count",
            "resolution_iterations",
            "reduced_vertex_count",
            "terminated_vertex_count",
            "merged_vertex_count",
            "certified_valid_count",
        )
        for name in integers:
            setattr(self, name, int(values[name]))
        for name in ("minimum_visibility", "maximum_stretch", "minimum_scale"):
            setattr(self, name, float(values[name]))
        policy = values["collision_policy"]
        if not isinstance(policy, BoundaryLayerCollisionPolicy):
            raise TypeError("collision_policy must be BoundaryLayerCollisionPolicy.")
        self.collision_policy = policy
        self.cell_counts = tuple(
            (str(kind), int(count)) for kind, count in values["cell_counts"]
        )
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "boundary-layer-evidence",
                "requested": self.requested_thicknesses,
                "arrays": {
                    **{name: array_tree_fingerprint(arrays[name]) for name in arrays},
                    "layer_active": array_tree_fingerprint(layer_active),
                },
                **{name: int(values[name]) for name in integers},
                "minimum_visibility": self.minimum_visibility,
                "maximum_stretch": self.maximum_stretch,
                "minimum_scale": self.minimum_scale,
                "collision_policy": policy.value,
                "cell_counts": self.cell_counts,
            }
        )


class _RetainedLayerColumns(NamedTuple):
    column_sources: np.ndarray
    column_ids: np.ndarray
    stored_scale: np.ndarray
    stored_count: np.ndarray
    stored_stretch: np.ndarray
    stored_merge: np.ndarray
    stored_level_points: np.ndarray
    column_keys: tuple[str, ...]
    column_geometry_ids: tuple[tuple[str, ...], ...]
    column_occurrences: tuple[tuple[str, ...], ...]
    column_kinds: tuple[str, ...]
    face_offsets: np.ndarray
    face_ids: np.ndarray
    face_orientations: np.ndarray
    face_weights: np.ndarray
    face_roles: np.ndarray
    parent_offsets: np.ndarray
    parent_ids: np.ndarray
    parent_weights: np.ndarray


class _RetainedLayerFrontRows(NamedTuple):
    row_ids: np.ndarray
    row_identity: tuple[str, ...]
    row_pieces: np.ndarray
    row_columns: np.ndarray
    row_source_ids: tuple[str, ...]
    row_kinds: tuple[str, ...]
    row_global_ids: np.ndarray
    row_orientations: np.ndarray
    row_occurrences: tuple[tuple[tuple[str, ...], ...], ...]


class _RetainedLayerVertexRows(NamedTuple):
    vertex_sources: np.ndarray
    vertex_columns: np.ndarray
    vertex_entities: tuple[tuple[str, ...], ...]
    vertex_occurrences: tuple[tuple[tuple[str, ...], ...], ...]
    vertex_parent_offsets: np.ndarray
    vertex_parent_ids: np.ndarray
    vertex_parent_weights: np.ndarray
    wall_map: np.ndarray


def _admit_layer_source_meshes(
    mesh: CellMesh,
    cap: CellMesh | None,
    obstacles: CellMesh | None,
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    source_frames: Any,
    column_index: Any,
    /,
) -> tuple[np.ndarray | None, int, np.ndarray, np.ndarray]:
    """Admit wall, cap and obstacle carriers and preserve canonical layer cell order."""
    if not isinstance(mesh, CellMesh) or not isinstance(cap, (CellMesh, type(None))):
        raise TypeError("mesh must be CellMesh and cap CellMesh or None.")
    if obstacles is not None and (
        not isinstance(obstacles, CellMesh)
        or obstacles.topological_dimension != 2
        or obstacles.ambient_dimension != 3
    ):
        raise ValueError("obstacles must be a surface mesh in three dimensions or None.")
    if source_wall.topological_dimension != 2 or source_wall.ambient_dimension != 3:
        raise ValueError("source_wall must be an ambient-3 surface mesh.")
    frames = _wall_source_frames(source_frames, source_wall)
    cell_count = sum(block.cell_count for block in mesh.blocks)
    cell_global_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    if not np.array_equal(cell_global_ids, np.sort(cell_global_ids)):
        raise ValueError(
            "Boundary-layer cell banks must be stored in global-cell-ID order."
        )
    if wall_association is not None:
        if not isinstance(wall_association, GeometryAssociation):
            raise TypeError("wall_association must be GeometryAssociation or None.")
        vertex_set = source_wall.entity_set(0)
        if (
            wall_association.target_entity_set_id != vertex_set.entity_set_id
            or not np.array_equal(
                np.sort(np.asarray(wall_association.target_global_ids, dtype=np.int64)),
                np.sort(np.asarray(vertex_set.entity_ids, dtype=np.int64)),
            )
        ):
            raise ValueError("wall_association must bind the exact source wall vertices.")
    raw_columns = np.asarray(column_index)
    if (
        raw_columns.shape != (cell_count,)
        or not np.issubdtype(raw_columns.dtype, np.integer)
        or np.any(raw_columns < 0)
    ):
        raise ValueError(
            "column_index must give every layer cell a nonnegative column ID."
        )
    columns = raw_columns.astype(np.int64, copy=False)
    source_vertex_ids = np.asarray(source_wall.vertex_global_ids, dtype=np.int64)
    return frames, cell_count, columns, source_vertex_ids


def _admit_layer_column_rows(
    source_wall: CellMesh,
    source_vertex_ids: np.ndarray,
    evidence: BoundaryLayerEvidence,
    column_vertex_sources: Any,
    column_vertex_ids: Any,
    column_scale: Any,
    column_layer_count: Any,
    column_stretch: Any,
    column_merged_top: Any,
    column_level_coordinates: Any,
    column_vertex_identity: Any,
    column_source_geometry_entity_ids: Any,
    column_source_occurrence_paths: Any,
    column_construction_kinds: Any,
    column_source_face_offsets: Any,
    column_source_face_ids: Any,
    column_source_face_orientations: Any,
    column_source_face_weights: Any,
    column_source_face_roles: Any,
    column_parent_offsets: Any,
    column_parent_ids: Any,
    column_parent_weights: Any,
    /,
) -> _RetainedLayerColumns:
    """Bind source column descriptors, growth parameters and parent/face CSR before front replay."""
    column_sources = np.asarray(column_vertex_sources)
    column_ids = np.asarray(column_vertex_ids)
    if (
        column_sources.ndim != 1
        or not np.issubdtype(column_sources.dtype, np.integer)
        or column_ids.shape != column_sources.shape
        or not np.issubdtype(column_ids.dtype, np.integer)
        or np.any(column_ids < 0)
        or np.unique(column_ids).size != column_ids.size
        or np.any(~np.isin(column_sources, source_vertex_ids))
    ):
        raise ValueError(
            "Column roots and identities must name unique source-wall columns."
        )
    column_sources = column_sources.astype(np.int64, copy=False)
    column_ids = column_ids.astype(np.int64, copy=False)
    stored_scale = np.asarray(column_scale, dtype=np.float64)
    stored_count = np.asarray(column_layer_count)
    stored_stretch = np.asarray(column_stretch, dtype=np.float64)
    stored_merge = np.asarray(column_merged_top)
    stored_level_points = np.asarray(column_level_coordinates, dtype=np.float64)
    if (
        stored_scale.shape != source_vertex_ids.shape
        or not np.all(np.isfinite(stored_scale))
        or np.any((stored_scale <= 0) | (stored_scale > 1))
        or stored_count.shape != source_vertex_ids.shape
        or not np.issubdtype(stored_count.dtype, np.integer)
        or np.any(
            (stored_count < 1) | (stored_count > len(evidence.requested_thicknesses))
        )
        or stored_stretch.shape != column_ids.shape
        or not np.all(np.isfinite(stored_stretch))
        or np.any(stored_stretch <= 0)
        or stored_merge.shape != column_ids.shape
        or not np.issubdtype(stored_merge.dtype, np.integer)
        or np.any((stored_merge < -1) | (stored_merge >= column_ids.size))
        or stored_level_points.shape
        != (len(evidence.requested_thicknesses), column_ids.size, 3)
        or not np.all(np.isfinite(stored_level_points))
    ):
        raise ValueError("Retained final column parameters are invalid.")
    if not np.array_equal(np.sort(column_ids), np.arange(column_ids.size)):
        raise ValueError("Column IDs must be canonical dense ranks of source identities.")
    column_keys = tuple(column_vertex_identity)
    column_geometry_ids = tuple(
        tuple(str(value) for value in row) for row in column_source_geometry_entity_ids
    )
    column_occurrences = tuple(tuple(path) for path in column_source_occurrence_paths)
    column_kinds = tuple(str(value) for value in column_construction_kinds)
    if (
        len(column_keys) != column_ids.size
        or len(set(column_keys)) != len(column_keys)
        or any(not value for value in column_keys)
        or column_keys != tuple(sorted(column_keys))
        or len(column_geometry_ids) != column_ids.size
        or len(column_occurrences) != column_ids.size
        or len(column_kinds) != column_ids.size
        or any(value not in ("sector", "fan", "corner") for value in column_kinds)
    ):
        raise ValueError("Column source descriptors must align with the column ID bank.")
    face_offsets = np.asarray(column_source_face_offsets)
    face_ids = np.asarray(column_source_face_ids)
    face_orientations = np.asarray(column_source_face_orientations)
    face_weights = np.asarray(column_source_face_weights, dtype=np.float64)
    face_roles = np.asarray(column_source_face_roles)
    if (
        face_offsets.shape != (column_ids.size + 1,)
        or not np.issubdtype(face_offsets.dtype, np.integer)
        or face_offsets[0] != 0
        or face_offsets[-1] != face_ids.size
        or np.any(np.diff(face_offsets) < 0)
        or not np.issubdtype(face_ids.dtype, np.integer)
        or face_orientations.shape != face_ids.shape
        or not np.issubdtype(face_orientations.dtype, np.integer)
        or face_weights.shape != face_ids.shape
        or not np.all(np.isfinite(face_weights))
        or face_roles.shape != face_ids.shape
        or not np.issubdtype(face_roles.dtype, np.integer)
        or np.any(~np.isin(face_roles, (0, 1)))
        or np.any(~np.isin(face_orientations, (-1, 1)))
        or np.any(~np.isin(face_ids, np.asarray(source_wall.entity_set(2).entity_ids)))
        or np.any(np.diff(face_offsets) == 0)
    ):
        raise ValueError("Column incident source-face CSR is invalid or incomplete.")
    parent_offsets = np.asarray(column_parent_offsets)
    parent_ids = np.asarray(column_parent_ids)
    parent_weights = np.asarray(column_parent_weights, dtype=np.float64)
    if (
        parent_offsets.shape != (column_ids.size + 1,)
        or not np.issubdtype(parent_offsets.dtype, np.integer)
        or parent_offsets[0] != 0
        or parent_offsets[-1] != parent_ids.size
        or np.any(np.diff(parent_offsets) < 0)
        or parent_weights.shape != parent_ids.shape
        or not np.all(np.isfinite(parent_weights))
        or np.any(~np.isin(parent_ids, column_ids))
    ):
        raise ValueError("Column parent ancestry CSR is invalid.")
    has_parents = np.diff(parent_offsets) > 0
    parent_sums = _segment_sums(parent_weights, parent_offsets)
    if np.any(np.abs(parent_sums[has_parents] - 1.0) > 64.0 * np.finfo(np.float64).eps):
        raise ValueError("Column parent interpolation weights must sum to one.")
    return _RetainedLayerColumns(
        column_sources,
        column_ids,
        stored_scale,
        stored_count,
        stored_stretch,
        stored_merge,
        stored_level_points,
        column_keys,
        column_geometry_ids,
        column_occurrences,
        column_kinds,
        face_offsets,
        face_ids,
        face_orientations,
        face_weights,
        face_roles,
        parent_offsets,
        parent_ids,
        parent_weights,
    )


def _admit_layer_front_rows(
    source_wall: CellMesh,
    source_vertex_ids: np.ndarray,
    columns: np.ndarray,
    column_ids: np.ndarray,
    front_row_ids: Any,
    front_row_identity: Any,
    front_row_source_piece_indices: Any,
    front_row_column_ids: Any,
    front_row_source_entity_ids: Any,
    front_row_source_entity_kinds: Any,
    front_row_source_global_ids: Any,
    front_row_orientations: Any,
    front_row_source_occurrence_paths: Any,
    /,
) -> _RetainedLayerFrontRows:
    """Bind each oriented front row to its exact authored source entity and columns."""
    row_ids = np.asarray(front_row_ids)
    row_identity = tuple(front_row_identity)
    row_pieces = np.asarray(front_row_source_piece_indices)
    row_columns = np.asarray(front_row_column_ids)
    row_source_ids = tuple(str(value) for value in front_row_source_entity_ids)
    row_kinds = tuple(str(value) for value in front_row_source_entity_kinds)
    row_global_ids = np.asarray(front_row_source_global_ids)
    row_orientations = np.asarray(front_row_orientations)
    row_occurrences = tuple(
        tuple(tuple(path) for path in row) for row in front_row_source_occurrence_paths
    )
    row_count = row_ids.size
    if (
        row_ids.ndim != 1
        or not np.issubdtype(row_ids.dtype, np.integer)
        or np.any(row_ids < 0)
        or np.unique(row_ids).size != row_count
        or len(row_identity) != row_count
        or len(set(row_identity)) != row_count
        or any(not value for value in row_identity)
        or row_pieces.shape != (row_count,)
        or not np.issubdtype(row_pieces.dtype, np.integer)
        or np.any(row_pieces < 0)
        or row_columns.shape != (row_count, 4)
        or np.any(row_columns < -1)
        or np.any(~np.isin(row_columns[row_columns >= 0], column_ids))
        or np.any(np.sum(row_columns >= 0, axis=1) < 3)
        or len(row_source_ids) != row_count
        or any(not value for value in row_source_ids)
        or len(row_kinds) != row_count
        or any(value not in ("face", "edge", "vertex") for value in row_kinds)
        or row_global_ids.shape != (row_count,)
        or not np.issubdtype(row_global_ids.dtype, np.integer)
        or row_orientations.shape != (row_count,)
        or not np.issubdtype(row_orientations.dtype, np.integer)
        or np.any(~np.isin(row_orientations, (-1, 0, 1)))
        or len(row_occurrences) != row_count
    ):
        raise ValueError("Front-row ancestry must bind every oriented source row.")
    if not np.array_equal(np.sort(row_ids), np.arange(row_count)):
        raise ValueError(
            "Front-row IDs must be canonical dense ranks of source identities."
        )
    entity_ids_by_kind = {
        "face": np.asarray(source_wall.entity_set(2).entity_ids, dtype=np.int64),
        "edge": np.asarray(source_wall.entity_set(1).entity_ids, dtype=np.int64),
        "vertex": source_vertex_ids,
    }
    row_kind_array = np.asarray(row_kinds, dtype=object)
    for kind, known in entity_ids_by_kind.items():
        rows = np.flatnonzero(row_kind_array == kind)
        identifiers = row_global_ids[rows].astype(np.int64)
        if not np.all(np.isin(identifiers, known)):
            raise ValueError(
                "Front-row source IDs must resolve in the exact source-wall entity set."
            )
        expected_keys = source_entity_ids(
            source_wall.mesh_id,
            str(source_wall.numeric_version),
            f"mesh-{kind}",
            identifiers.tolist(),
        )
        if any(
            row_source_ids[row] != key
            for row, key in zip(rows.tolist(), expected_keys, strict=True)
        ):
            raise ValueError(
                "Front-row source entity IDs must bind the exact source-wall entity."
            )
    if np.any((row_kind_array == "vertex") != (row_orientations == 0)):
        raise ValueError(
            "Front-row orientations must be defined only for face/edge sources."
        )
    if any(
        any(not isinstance(part, str) or not part for part in path)
        for row in row_occurrences
        for path in row
    ):
        raise ValueError("Front-row occurrence paths must be exact identifier tuples.")
    if np.any(~np.isin(columns, row_ids)):
        raise ValueError("Every layer-cell column ID must name a front-row source.")
    return _RetainedLayerFrontRows(
        row_ids,
        row_identity,
        row_pieces,
        row_columns,
        row_source_ids,
        row_kinds,
        row_global_ids,
        row_orientations,
        row_occurrences,
    )


def _admit_layer_vertex_rows(
    mesh: CellMesh,
    source_wall: CellMesh,
    source_vertex_ids: np.ndarray,
    column_ids: np.ndarray,
    vertex_source_vertex_ids: Any,
    vertex_column_ids: Any,
    vertex_source_entity_ids: Any,
    vertex_source_occurrence_paths: Any,
    vertex_column_parent_offsets: Any,
    vertex_column_parent_ids: Any,
    vertex_column_parent_weights: Any,
    wall_vertices: Any,
    /,
) -> _RetainedLayerVertexRows:
    """Prove exact retained wall points and generated vertex-column stencil ownership."""
    vertex_sources = np.asarray(vertex_source_vertex_ids)
    vertex_columns = np.asarray(vertex_column_ids)
    vertex_entities = tuple(
        tuple(str(value) for value in row) for row in vertex_source_entity_ids
    )
    vertex_occurrences = tuple(
        tuple(tuple(path) for path in paths) for paths in vertex_source_occurrence_paths
    )
    vertex_parent_offsets = np.asarray(vertex_column_parent_offsets)
    vertex_parent_ids = np.asarray(vertex_column_parent_ids)
    vertex_parent_weights = np.asarray(vertex_column_parent_weights, dtype=np.float64)
    vertex_count = mesh.coordinates.shape[0]
    if (
        vertex_sources.shape != (vertex_count,)
        or not np.issubdtype(vertex_sources.dtype, np.integer)
        or np.any((vertex_sources < 0) & (vertex_sources != -1))
        or np.any(~np.isin(vertex_sources[vertex_sources >= 0], source_vertex_ids))
        or vertex_columns.shape != (vertex_count,)
        or not np.issubdtype(vertex_columns.dtype, np.integer)
        or np.any((vertex_columns < 0) & (vertex_columns != -1))
        or np.any(~np.isin(vertex_columns[vertex_columns >= 0], column_ids))
        or len(vertex_entities) != vertex_count
        or len(vertex_occurrences) != vertex_count
        or vertex_parent_offsets.shape != (vertex_count + 1,)
        or not np.issubdtype(vertex_parent_offsets.dtype, np.integer)
        or vertex_parent_offsets[0] != 0
        or vertex_parent_offsets[-1] != vertex_parent_ids.size
        or np.any(np.diff(vertex_parent_offsets) < 0)
        or vertex_parent_weights.shape != vertex_parent_ids.shape
        or not np.all(np.isfinite(vertex_parent_weights))
        or np.any(~np.isin(vertex_parent_ids, column_ids))
    ):
        raise ValueError("Layer-vertex source and column ancestry is invalid.")
    if np.any((vertex_columns < 0) & (vertex_sources < 0)):
        raise ValueError("Uncurved wall vertices must retain their source-wall identity.")
    wall_map = np.asarray(wall_vertices)
    if (
        wall_map.shape != (source_wall.coordinates.shape[0],)
        or not np.issubdtype(wall_map.dtype, np.integer)
        or np.any(wall_map < -1)
        or np.any(wall_map >= mesh.coordinates.shape[0])
        or np.unique(wall_map[wall_map >= 0]).size != np.count_nonzero(wall_map >= 0)
    ):
        raise ValueError("wall_vertices must preserve unique source-wall vertex rows.")
    retained_rows = np.flatnonzero(wall_map >= 0)
    retained_vertices = wall_map[retained_rows].astype(np.int64, copy=False)
    if not np.array_equal(
        np.asarray(mesh.coordinates, dtype=np.float64)[retained_vertices].view(np.uint64),
        np.asarray(source_wall.coordinates, dtype=np.float64)[retained_rows].view(
            np.uint64
        ),
    ):
        raise ValueError("Retained wall vertices must preserve exact source coordinates.")
    if (
        not np.array_equal(
            vertex_sources[retained_vertices], source_vertex_ids[retained_rows]
        )
        or np.any(vertex_columns[retained_vertices] != -1)
        or np.any(np.diff(vertex_parent_offsets)[retained_vertices] != 0)
    ):
        raise ValueError(
            "Retained wall vertices must preserve identity without a layer column."
        )
    retained_mask = np.zeros((vertex_count,), dtype=np.bool_)
    retained_mask[retained_vertices] = True
    if not np.array_equal(vertex_columns == -1, retained_mask):
        raise ValueError("Only unchanged retained wall vertices may omit a column ID.")
    vertex_parent_counts = np.diff(vertex_parent_offsets)
    if np.any((vertex_columns >= 0) & (vertex_parent_counts == 0)):
        raise ValueError("Every generated layer vertex must name its source columns.")
    vertex_parent_sums = _segment_sums(vertex_parent_weights, vertex_parent_offsets)
    if np.any(
        np.abs(vertex_parent_sums[vertex_parent_counts > 0] - 1.0)
        > 64.0 * np.finfo(np.float64).eps
    ):
        raise ValueError("Layer-vertex source-column weights must sum to one.")
    return _RetainedLayerVertexRows(
        vertex_sources,
        vertex_columns,
        vertex_entities,
        vertex_occurrences,
        vertex_parent_offsets,
        vertex_parent_ids,
        vertex_parent_weights,
        wall_map,
    )


def _boundary_layer_mesh_identity(
    result: BoundaryLayerMesh,
    layers: np.ndarray,
    columns: np.ndarray,
    frames: np.ndarray | None,
    column: _RetainedLayerColumns,
    front: _RetainedLayerFrontRows,
    vertex: _RetainedLayerVertexRows,
    /,
) -> str:
    """Hash exact validated host banks and immutable source/control receipts."""
    mesh, cap, source_wall = result.mesh, result.cap, result.source_wall
    obstacles, wall_association = result.obstacles, result.wall_association
    evidence, validity = result.evidence, result.validity
    return canonical_fingerprint(
        {
            "kind": "boundary-layer-mesh",
            "mesh": mesh.mesh_id,
            "cap": None if cap is None else cap.mesh_id,
            "layers": array_tree_fingerprint(layers),
            "columns": array_tree_fingerprint(columns),
            "column_scale": array_tree_fingerprint(column.stored_scale),
            "column_layer_count": array_tree_fingerprint(column.stored_count),
            "column_stretch": array_tree_fingerprint(column.stored_stretch),
            "column_merged_top": array_tree_fingerprint(column.stored_merge),
            "column_level_coordinates": array_tree_fingerprint(
                column.stored_level_points
            ),
            "source_wall": source_wall.mesh_id,
            "obstacles": None if obstacles is None else obstacles.mesh_id,
            "source_wall_revision": source_wall.numeric_version,
            "wall_association": (
                None if wall_association is None else wall_association.association_id
            ),
            "source_frames": (None if frames is None else array_tree_fingerprint(frames)),
            "column_vertex_sources": array_tree_fingerprint(column.column_sources),
            "column_vertex_ids": array_tree_fingerprint(column.column_ids),
            "column_vertex_identity": column.column_keys,
            "column_source_geometry_entities": column.column_geometry_ids,
            "column_source_occurrences": column.column_occurrences,
            "column_source_faces": {
                "offsets": array_tree_fingerprint(column.face_offsets),
                "ids": array_tree_fingerprint(column.face_ids),
                "orientations": array_tree_fingerprint(column.face_orientations),
                "weights": array_tree_fingerprint(column.face_weights),
                "roles": array_tree_fingerprint(column.face_roles),
            },
            "column_parents": {
                "offsets": array_tree_fingerprint(column.parent_offsets),
                "ids": array_tree_fingerprint(column.parent_ids),
                "weights": array_tree_fingerprint(column.parent_weights),
            },
            "front_rows": {
                "ids": array_tree_fingerprint(front.row_ids),
                "identity": front.row_identity,
                "source_pieces": array_tree_fingerprint(front.row_pieces),
                "columns": array_tree_fingerprint(front.row_columns),
                "source_entities": front.row_source_ids,
                "source_kinds": front.row_kinds,
                "source_global_ids": array_tree_fingerprint(front.row_global_ids),
                "orientations": array_tree_fingerprint(front.row_orientations),
                "occurrences": front.row_occurrences,
            },
            "vertex_sources": array_tree_fingerprint(vertex.vertex_sources),
            "vertex_source_entities": vertex.vertex_entities,
            "vertex_columns": array_tree_fingerprint(vertex.vertex_columns),
            "vertex_occurrences": vertex.vertex_occurrences,
            "vertex_column_parents": {
                "offsets": array_tree_fingerprint(vertex.vertex_parent_offsets),
                "ids": array_tree_fingerprint(vertex.vertex_parent_ids),
                "weights": array_tree_fingerprint(vertex.vertex_parent_weights),
            },
            "evidence": evidence.evidence_id,
            "validity": validity.certificate_id,
            "control": result.control_id,
            "policy": result.policy_id,
        }
    )


@final
class BoundaryLayerMesh(StrictModule, NonTrainableState):
    """Certified layer cells, the exact cap surface, and their evidence.

    ``cap`` is the outer front: a surface mesh whose vertex ``i`` is layer-mesh
    vertex ``cap_vertices[i]`` with bitwise-identical coordinates, oriented away
    from the layers, or ``None`` when merged fronts leave no free front. A core
    fill must keep it fixed. ``wall_vertices`` is exact row ancestry from the
    input wall; ``source_wall`` and ``wall_association`` retain its authoritative
    source binding, and ``source_frames`` the per-corner source-surface frames
    the native route measured the levels from (``None`` for a bare wall; see
    :func:`prepare_boundary_layers`). ``layer_index`` and ``column_index``
    identify every output cell's schedule interval and front-row column in
    global cell-ID order.
    """

    mesh: CellMesh
    cap: CellMesh | None
    wall_vertices: Array
    cap_vertices: Array
    layer_index: Array
    column_index: Array
    column_scale: Array
    column_layer_count: Array
    column_stretch: Array
    column_merged_top: Array
    column_level_coordinates: Array
    column_vertex_sources: Array
    column_vertex_ids: Array
    column_vertex_identity: tuple[str, ...] = eqx.field(static=True)
    column_source_geometry_entity_ids: tuple[tuple[str, ...], ...] = eqx.field(
        static=True
    )
    column_source_occurrence_paths: tuple[tuple[str, ...], ...] = eqx.field(static=True)
    column_source_face_offsets: Array
    column_source_face_ids: Array
    column_source_face_orientations: Array
    column_source_face_weights: Array
    column_source_face_roles: Array
    column_parent_offsets: Array
    column_parent_ids: Array
    column_parent_weights: Array
    column_construction_kinds: tuple[str, ...] = eqx.field(static=True)
    front_row_ids: Array
    front_row_identity: tuple[str, ...] = eqx.field(static=True)
    front_row_source_piece_indices: Array
    front_row_source_occurrence_paths: tuple[tuple[tuple[str, ...], ...], ...] = (
        eqx.field(static=True)
    )
    front_row_column_ids: Array
    front_row_source_entity_ids: tuple[str, ...] = eqx.field(static=True)
    front_row_source_entity_kinds: tuple[str, ...] = eqx.field(static=True)
    front_row_source_global_ids: Array
    front_row_orientations: Array
    vertex_source_vertex_ids: Array
    vertex_source_entity_ids: tuple[tuple[str, ...], ...] = eqx.field(static=True)
    vertex_column_parent_offsets: Array
    vertex_column_parent_ids: Array
    vertex_column_parent_weights: Array
    vertex_column_ids: Array
    vertex_source_occurrence_paths: tuple[tuple[tuple[str, ...], ...], ...] = eqx.field(
        static=True
    )
    source_wall: CellMesh
    obstacles: CellMesh | None
    wall_association: GeometryAssociation | None
    source_frames: Array | None
    validity: CellValidityCertificate
    evidence: BoundaryLayerEvidence
    control_id: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        mesh: CellMesh,
        cap: CellMesh | None,
        wall_vertices: Any,
        cap_vertices: Any,
        layer_index: Any,
        validity: CellValidityCertificate,
        evidence: BoundaryLayerEvidence,
        /,
        *,
        source_wall: CellMesh,
        wall_association: GeometryAssociation | None,
        source_frames: Any,
        obstacles: CellMesh | None,
        column_index: Any,
        column_scale: Any,
        column_layer_count: Any,
        column_stretch: Any,
        column_merged_top: Any,
        column_level_coordinates: Any,
        column_vertex_sources: Any,
        column_vertex_ids: Any,
        column_vertex_identity: tuple[str, ...],
        column_source_geometry_entity_ids: tuple[tuple[str, ...], ...],
        column_source_occurrence_paths: tuple[tuple[str, ...], ...],
        column_source_face_offsets: Any,
        column_source_face_ids: Any,
        column_source_face_orientations: Any,
        column_source_face_weights: Any,
        column_source_face_roles: Any,
        column_parent_offsets: Any,
        column_parent_ids: Any,
        column_parent_weights: Any,
        column_construction_kinds: tuple[str, ...],
        front_row_ids: Any,
        front_row_identity: tuple[str, ...],
        front_row_source_piece_indices: Any,
        front_row_column_ids: Any,
        front_row_source_entity_ids: tuple[str, ...],
        front_row_source_entity_kinds: tuple[str, ...],
        front_row_source_global_ids: Any,
        front_row_orientations: Any,
        front_row_source_occurrence_paths: tuple[tuple[tuple[str, ...], ...], ...],
        vertex_source_vertex_ids: Any,
        vertex_source_entity_ids: tuple[tuple[str, ...], ...],
        vertex_column_ids: Any,
        vertex_source_occurrence_paths: tuple[tuple[tuple[str, ...], ...], ...],
        vertex_column_parent_offsets: Any,
        vertex_column_parent_ids: Any,
        vertex_column_parent_weights: Any,
        control_id: str,
        policy_id: str,
    ) -> None:
        frames, cell_count, columns, source_vertex_ids = _admit_layer_source_meshes(
            mesh,
            cap,
            obstacles,
            source_wall,
            wall_association,
            source_frames,
            column_index,
        )
        column = _admit_layer_column_rows(
            source_wall,
            source_vertex_ids,
            evidence,
            column_vertex_sources,
            column_vertex_ids,
            column_scale,
            column_layer_count,
            column_stretch,
            column_merged_top,
            column_level_coordinates,
            column_vertex_identity,
            column_source_geometry_entity_ids,
            column_source_occurrence_paths,
            column_construction_kinds,
            column_source_face_offsets,
            column_source_face_ids,
            column_source_face_orientations,
            column_source_face_weights,
            column_source_face_roles,
            column_parent_offsets,
            column_parent_ids,
            column_parent_weights,
        )
        front = _admit_layer_front_rows(
            source_wall,
            source_vertex_ids,
            columns,
            column.column_ids,
            front_row_ids,
            front_row_identity,
            front_row_source_piece_indices,
            front_row_column_ids,
            front_row_source_entity_ids,
            front_row_source_entity_kinds,
            front_row_source_global_ids,
            front_row_orientations,
            front_row_source_occurrence_paths,
        )
        vertex = _admit_layer_vertex_rows(
            mesh,
            source_wall,
            source_vertex_ids,
            column.column_ids,
            vertex_source_vertex_ids,
            vertex_column_ids,
            vertex_source_entity_ids,
            vertex_source_occurrence_paths,
            vertex_column_parent_offsets,
            vertex_column_parent_ids,
            vertex_column_parent_weights,
            wall_vertices,
        )
        cap_ids = np.asarray(cap_vertices)
        if (
            cap_ids.ndim != 1
            or not np.issubdtype(cap_ids.dtype, np.integer)
            or np.any(cap_ids < 0)
            or np.any(cap_ids >= mesh.coordinates.shape[0])
        ):
            raise ValueError("cap_vertices must identify layer-mesh vertex rows.")
        cap_ids = cap_ids.astype(np.int64, copy=False)
        layers = np.asarray(layer_index, dtype=np.int32)
        if layers.shape != (cell_count,):
            raise ValueError("layer_index must hold one entry per layer cell.")
        cap_points = np.empty((0, 3)) if cap is None else np.asarray(cap.coordinates)
        if cap_ids.shape != (cap_points.shape[0],) or not np.array_equal(
            np.asarray(mesh.coordinates)[cap_ids], cap_points
        ):
            raise ValueError("Cap vertices must be bitwise layer-mesh vertices.")
        if validity.certified_valid_count != cell_count:
            raise ValueError("Every boundary-layer cell must be certified valid.")
        self.mesh = mesh
        self.cap = cap
        self.wall_vertices = jnp.asarray(vertex.wall_map, dtype=jnp.int64)
        self.cap_vertices = jnp.asarray(cap_ids)
        self.layer_index = jnp.asarray(layers)
        self.column_scale = jnp.asarray(column.stored_scale)
        self.column_layer_count = jnp.asarray(column.stored_count, dtype=jnp.int64)
        self.column_stretch = jnp.asarray(column.stored_stretch)
        self.column_merged_top = jnp.asarray(column.stored_merge, dtype=jnp.int64)
        self.column_level_coordinates = jnp.asarray(column.stored_level_points)
        self.column_vertex_sources = jnp.asarray(column.column_sources, dtype=jnp.int64)
        self.column_vertex_ids = jnp.asarray(column.column_ids, dtype=jnp.int64)
        self.column_vertex_identity = column.column_keys
        self.column_source_geometry_entity_ids = column.column_geometry_ids
        self.column_source_occurrence_paths = column.column_occurrences
        self.column_source_face_offsets = jnp.asarray(
            column.face_offsets, dtype=jnp.int64
        )
        self.column_source_face_ids = jnp.asarray(column.face_ids, dtype=jnp.int64)
        self.column_source_face_orientations = jnp.asarray(
            column.face_orientations, dtype=jnp.int8
        )
        self.column_source_face_weights = jnp.asarray(
            column.face_weights, dtype=jnp.float64
        )
        self.column_source_face_roles = jnp.asarray(column.face_roles, dtype=jnp.int8)
        self.column_parent_offsets = jnp.asarray(column.parent_offsets, dtype=jnp.int64)
        self.column_parent_ids = jnp.asarray(column.parent_ids, dtype=jnp.int64)
        self.column_parent_weights = jnp.asarray(column.parent_weights, dtype=jnp.float64)
        self.column_construction_kinds = column.column_kinds
        self.front_row_ids = jnp.asarray(front.row_ids, dtype=jnp.int64)
        self.front_row_identity = front.row_identity
        self.front_row_source_piece_indices = jnp.asarray(
            front.row_pieces, dtype=jnp.int64
        )
        self.front_row_column_ids = jnp.asarray(front.row_columns, dtype=jnp.int64)
        self.front_row_source_entity_ids = front.row_source_ids
        self.front_row_source_entity_kinds = front.row_kinds
        self.front_row_source_global_ids = jnp.asarray(
            front.row_global_ids, dtype=jnp.int64
        )
        self.front_row_orientations = jnp.asarray(front.row_orientations, dtype=jnp.int8)
        self.front_row_source_occurrence_paths = front.row_occurrences
        self.vertex_source_vertex_ids = jnp.asarray(
            vertex.vertex_sources, dtype=jnp.int64
        )
        self.vertex_source_entity_ids = vertex.vertex_entities
        self.vertex_column_ids = jnp.asarray(vertex.vertex_columns, dtype=jnp.int64)
        self.vertex_source_occurrence_paths = vertex.vertex_occurrences
        self.vertex_column_parent_offsets = jnp.asarray(
            vertex.vertex_parent_offsets, dtype=jnp.int64
        )
        self.vertex_column_parent_ids = jnp.asarray(
            vertex.vertex_parent_ids, dtype=jnp.int64
        )
        self.vertex_column_parent_weights = jnp.asarray(
            vertex.vertex_parent_weights, dtype=jnp.float64
        )
        self.column_index = jnp.asarray(columns)
        self.source_wall = source_wall
        self.obstacles = obstacles
        self.wall_association = wall_association
        self.source_frames = None if frames is None else jnp.asarray(frames)
        self.validity = validity
        self.evidence = evidence
        self.control_id = str(control_id)
        self.policy_id = str(policy_id)
        self.result_id = _boundary_layer_mesh_identity(
            self, layers, columns, frames, column, front, vertex
        )

    @property
    def closed_cap(self) -> bool:
        """Whether a cap exists and every cap edge is shared by exactly two faces."""
        if self.cap is None:
            return False
        faces, arity = _mesh_faces(self.cap)
        _, counts = _edge_table(faces, arity)[1:3]
        return bool(np.all(counts == 2))


# ---------------------------------------------------------------- source frames


def _wall_source_frames(frames: Any, wall: CellMesh, /) -> np.ndarray | None:
    """Validated per-corner source-surface frames of a triangle wall, or ``None``.

    Row ``t`` is the wall's ``t``-th cell in global-ID order, corner ``i`` its
    ``i``-th vertex: the unit source normal pointing into the layer domain,
    then the shape operator entries (xx, xy, xz, yy, yz, zz), whose normal
    curvature is positive where the surface bends toward that normal. A zero
    row is a singular chart point that carries no frame.
    """
    if frames is None:
        return None
    values = np.asarray(frames)
    if not np.issubdtype(values.dtype, np.floating):
        raise TypeError("source_frames must be a floating array or None.")
    values = values.astype(np.float64, copy=False)
    if any(block.cell_kind != "triangle" for block in wall.blocks):
        raise ValueError("source_frames require a triangle wall.")
    count = sum(block.cell_count for block in wall.blocks)
    if values.shape != (count, 3, 9) or not np.all(np.isfinite(values)):
        raise ValueError(
            "source_frames must hold finite (triangle_count, 3, 9) corner frames."
        )
    length = np.sum(values[..., :3] ** 2, axis=-1)
    framed = length > 0.0
    if np.any(framed & (np.abs(length - 1.0) > 2.0e-10)) or np.any(
        ~framed & np.any(values[..., 3:] != 0.0, axis=-1)
    ):
        raise ValueError(
            "source_frames normals must be unit, or zero with a zero shape operator."
        )
    return values


# ---------------------------------------------------------------- failures


def _segment_sums(values: np.ndarray, offsets: np.ndarray, /) -> np.ndarray:
    """Left-to-right binary64 sums of the CSR segments ``offsets`` of ``values``.

    Shorter segments are padded with trailing zeros, which leave every sum
    unchanged; an empty segment sums to zero.
    """
    counts = np.diff(offsets)
    rows = np.repeat(np.arange(counts.size), counts)
    table = np.zeros((counts.size, int(counts.max(initial=0))), dtype=np.float64)
    table[rows, np.arange(rows.size) - offsets[:-1][rows]] = values
    return binary64_sum(table, axis=1)


def _failure(
    category: MeshingFailureCategory,
    message: str,
    vertices: np.ndarray,
    points: np.ndarray,
    /,
) -> MeshingFailure:
    identifiers = np.unique(np.asarray(vertices, dtype=np.int64))
    return MeshingFailure(
        category,
        message,
        stage=_STAGE,
        entity_ids=tuple(int(value) for value in identifiers),
        locations=tuple(tuple(float(x) for x in points[value]) for value in identifiers),
    )


# ---------------------------------------------------------------- surface topology


def _mesh_faces(mesh: CellMesh, /) -> tuple[np.ndarray, np.ndarray]:
    """Faces of a triangle/quadrilateral surface mesh in global-ID order."""
    rows = []
    identifiers = []
    for block in mesh.blocks:
        match block.cell_kind:
            case "triangle":
                vertices = np.asarray(block.vertices, dtype=np.int64)
                rows.append(np.pad(vertices, ((0, 0), (0, 1)), constant_values=-1))
            case "quadrilateral":
                rows.append(np.asarray(block.vertices, dtype=np.int64))
            case kind:
                raise ValueError(
                    f"Boundary-layer surfaces admit triangles and quadrilaterals, not {kind!r}."
                )
        identifiers.append(np.asarray(block.global_ids, dtype=np.int64))
    faces = np.concatenate(rows)
    order = np.argsort(np.concatenate(identifiers), kind="stable")
    faces = faces[order]
    return faces, np.where(faces[:, 3] < 0, 3, 4).astype(np.int64)


def _half_edges(faces: np.ndarray, arity: np.ndarray, /) -> Any:
    local = np.arange(4)
    valid = local[None, :] < arity[:, None]
    following = np.where(local[None, :] + 1 < arity[:, None], local[None, :] + 1, 0)
    start = faces[valid]
    end = np.take_along_axis(faces, following, axis=1)[valid]
    owner = np.nonzero(valid)[0]
    return start, end, owner


def _edge_table(faces: np.ndarray, arity: np.ndarray, /) -> Any:
    start, end, owner = _half_edges(faces, arity)
    keys = np.sort(np.stack((start, end), axis=1), axis=1)
    edges, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    return (start, end, owner), edges, counts, inverse.reshape(-1)


def _canonical_quads(quads: np.ndarray, /) -> np.ndarray:
    """Rotate quads so their smallest vertex leads; splits then agree across cells."""
    shift = np.argmin(quads, axis=1)
    index = (shift[:, None] + np.arange(4)[None, :]) % 4
    return np.take_along_axis(quads, index, axis=1)


def _split_polygons(
    rows: np.ndarray, arity: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate triangles/quads along the diagonal through the smallest vertex."""
    triangles = rows[arity == 3, :3]
    quads = _canonical_quads(rows[arity == 4])
    owners = np.concatenate(
        (
            np.flatnonzero(arity == 3),
            np.repeat(np.flatnonzero(arity == 4), 2),
        )
    )
    split = np.stack((quads[:, (0, 1, 2)], quads[:, (0, 2, 3)]), axis=1).reshape(-1, 3)
    return np.concatenate((triangles, split)), owners


def _unit(vectors: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    norms = binary64_norm(vectors)
    safe = np.where(norms > 0.0, norms, 1.0)
    return vectors / safe[..., None], norms


def _newell_normals(points: np.ndarray, faces: np.ndarray, arity: np.ndarray, /) -> Any:
    local = np.arange(4)
    following = np.where(local[None, :] + 1 < arity[:, None], local[None, :] + 1, 0)
    valid = local[None, :] < arity[:, None]
    first = points[np.where(valid, faces, faces[:, :1])]
    second = points[
        np.take_along_axis(np.where(valid, faces, faces[:, :1]), following, 1)
    ]
    normal = np.sum(np.where(valid[..., None], np.cross(first, second), 0.0), axis=1)
    return _unit(normal)


# ---------------------------------------------------------------- visibility optimum


# Duality-gap tolerance of the certified visibility optimum (unit normals).
_VISIBILITY_GAP = 1.0e-9


def _minimum_norm_point(points: np.ndarray, /) -> tuple[list[int], np.ndarray]:
    """Wolfe's minimum-norm point of ``conv(points)``: support rows and weights.

    Each major cycle adds the point most opposed to the current iterate; each
    minor cycle moves to the affine minimum-norm point of the corral, or to the
    last convex point on the way and drops the points whose weight vanishes.
    Corrals stay affinely independent, so at most four points are active in
    R^3 and every cycle is a small dense solve. Termination is finite; the
    iteration bound only guards rounding, and the caller certifies the result.
    """
    support = [0]
    weights = np.ones((1,))
    for _ in range(8 * points.shape[0] + 8):
        current = binary64_matmul(weights, points[support])
        squared = float(binary64_dot(current, current))
        if squared <= 1.0e-24:
            break
        products = binary64_matmul(points, current)
        candidate = int(np.argmin(products))
        if products[candidate] >= squared - 1.0e-15 or candidate in support:
            break
        support.append(candidate)
        weights = np.append(weights, 0.0)
        while True:
            corral = points[support]
            size = len(support)
            # Exact least squares on the binary64 corral edges.
            edges = corral[1:] - corral[0]
            offsets = binary64_least_squares(edges.T, -corral[0])
            affine = np.concatenate(((1.0 - binary64_sum(offsets, axis=0),), offsets))
            if np.all(affine > 0.0):
                weights = affine
                break
            blocked = (affine <= 0.0) & (weights > affine)
            ratios = np.full((size,), np.inf)
            ratios[blocked] = weights[blocked] / (weights[blocked] - affine[blocked])
            # A non-positive affine weight at a zero convex weight blocks at once.
            ratios[(affine <= 0.0) & ~blocked] = 0.0
            exit_row = int(np.argmin(ratios))
            weights = weights + min(float(ratios[exit_row]), 1.0) * (affine - weights)
            keep = weights > 0.0
            keep[exit_row] = False
            if not np.any(keep):
                keep[int(np.argmax(weights))] = True
            support = [row for row, kept in zip(support, keep, strict=True) if kept]
            weights = weights[keep] / binary64_sum(weights[keep], axis=0)
            if len(support) <= 1:
                break
    return support, weights


def _visibility_optimum(
    normals: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Certified visibility-optimal direction of each column's padded unit normals.

    ``max_{|d|=1} min_i n_i.d`` equals the norm of the minimum-norm point ``p``
    of ``conv{n_i}`` and is attained at ``d = p / |p|`` whenever the origin lies
    outside the hull. Wolfe's algorithm finds ``p`` over each column's distinct
    normals, at a cost linear in their number per cycle. ``|p|`` bounds the
    optimum from above, and every tried direction ``d`` (``p / |p|`` and the
    normals themselves) bounds it from below by ``min_i n_i.d``. A column is
    certified when this duality gap closes to ``_VISIBILITY_GAP``. A
    non-positive lower bound with a vanishing ``p`` proves the origin lies in
    the hull: no visible direction exists.

    Returns per-slot convex weights, the best direction's visibility, and the
    duality gap of each column.
    """
    count, width, _ = normals.shape
    weights = np.zeros((count, width))
    lower = np.empty((count,))
    upper = np.empty((count,))
    for column in range(count):
        distinct, slots = np.unique(normals[column], axis=0, return_index=True)
        support, convex = _minimum_norm_point(distinct)
        point = binary64_matmul(convex, distinct[support])
        norm = float(binary64_norm(point))
        directions = distinct if norm == 0.0 else np.vstack((point / norm, distinct))
        lower[column] = float(
            np.max(np.min(binary64_matmul(directions, distinct.T), axis=1))
        )
        upper[column] = norm
        weights[column, slots[support]] = convex
    return weights, lower, np.maximum(upper - lower, 0.0)


def _padded_groups(groups: np.ndarray, members: np.ndarray, count: int, /) -> Any:
    """Pad per-group member lists (grouped rows) by repeating each group's first member."""
    order = np.argsort(groups, kind="stable")
    groups_ = groups[order]
    members_ = members[order]
    sizes = np.bincount(groups_, minlength=count)
    width = max(int(sizes.max(initial=1)), 1)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    position = np.arange(groups_.size) - starts[groups_]
    # Empty groups (never read) borrow the last member to keep the table rectangular.
    lead = members_[np.minimum(starts, max(members_.size - 1, 0))]
    padded = np.repeat(lead[:, None], width, axis=1)
    padded[groups_, position] = members_
    return padded, sizes


def _polygon_centroids(points: np.ndarray, faces: np.ndarray, /) -> np.ndarray:
    valid = faces >= 0
    total = np.sum(np.where(valid[..., None], points[np.maximum(faces, 0)], 0.0), axis=1)
    return total / np.sum(valid, axis=1)[:, None]


# ---------------------------------------------------------------- wall analysis


@dataclass(frozen=True, slots=True)
class _Wall:
    points: np.ndarray
    faces: np.ndarray
    arity: np.ndarray
    grow: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    edge_faces: np.ndarray
    interior: np.ndarray
    rim: np.ndarray
    attached: np.ndarray
    theta: np.ndarray
    bend: np.ndarray
    convex: np.ndarray
    concave: np.ndarray
    wall_vertices: np.ndarray
    rim_vertex: np.ndarray


def _analyze_wall(
    points: np.ndarray,
    faces: np.ndarray,
    arity: np.ndarray,
    grow: np.ndarray,
    feature_angle: float,
    /,
) -> _Wall:
    normals, areas = _newell_normals(points, faces, arity)
    if np.any(areas[grow] <= 0.0):
        raise _failure(
            MeshingFailureCategory.INVALID_SOURCE,
            "Boundary-layer walls contain degenerate faces.",
            faces[grow & (areas <= 0.0)][:, :3].reshape(-1),
            points,
        )
    (start, _, owner), edges, counts, inverse = _edge_table(faces, arity)
    if np.any(counts > 2):
        raise _failure(
            MeshingFailureCategory.INVALID_SOURCE,
            "Boundary-layer surfaces must be edge-manifold.",
            edges[counts > 2].reshape(-1),
            points,
        )
    order = np.lexsort((owner, inverse))
    sorted_edges = inverse[order]
    first = np.concatenate(([True], sorted_edges[1:] != sorted_edges[:-1]))
    slot = np.where(first, 0, 1)
    edge_faces = np.full((edges.shape[0], 2), -1, dtype=np.int64)
    edge_starts = np.full((edges.shape[0], 2), -1, dtype=np.int64)
    edge_faces[sorted_edges, slot] = owner[order]
    edge_starts[sorted_edges, slot] = start[order]
    present = edge_faces >= 0
    grown = present & grow[np.maximum(edge_faces, 0)]
    grow_count = np.sum(grown, axis=1)
    interior = grow_count == 2
    rim = grow_count == 1
    attached = rim & np.all(present, axis=1)
    inconsistent = interior & (edge_starts[:, 0] == edge_starts[:, 1])
    if np.any(inconsistent):
        raise _failure(
            MeshingFailureCategory.INVALID_SOURCE,
            "Boundary-layer wall faces must be consistently oriented.",
            edges[inconsistent].reshape(-1),
            points,
        )
    theta = np.zeros((edges.shape[0],), dtype=np.float64)
    bend = np.zeros((edges.shape[0],), dtype=np.float64)
    f, g = edge_faces[interior].T
    centroids = _polygon_centroids(points, faces)
    theta[interior] = angle_arccosine(
        np.clip(np.sum(normals[f] * normals[g], axis=1), -1.0, 1.0)
    )
    # Positive bend: the neighbor rises toward the growth side (fronts converge).
    bend[interior] = np.sum(normals[f] * (centroids[g] - centroids[f]), axis=1) + np.sum(
        normals[g] * (centroids[f] - centroids[g]), axis=1
    )
    feature = interior & (theta > feature_angle)
    wall_vertices = np.unique(faces[grow][faces[grow] >= 0])
    rim_vertex = np.zeros((points.shape[0],), dtype=np.bool_)
    rim_vertex[edges[rim].reshape(-1)] = True
    return _Wall(
        points,
        faces,
        arity,
        grow,
        normals,
        edges,
        edge_faces,
        interior,
        rim,
        attached,
        theta,
        bend,
        feature & (bend < 0.0),
        feature & (bend >= 0.0),
        wall_vertices,
        rim_vertex,
    )


def _split_ridges(wall: _Wall, corner: BoundaryLayerCornerPolicy, /) -> np.ndarray:
    feature = wall.convex | wall.concave
    match corner:
        case BoundaryLayerCornerPolicy.REJECT:
            if np.any(feature):
                raise _failure(
                    MeshingFailureCategory.UNSUPPORTED_COMBINATION,
                    "The REJECT corner policy refuses wall feature edges beyond the feature angle.",
                    wall.edges[feature].reshape(-1),
                    wall.points,
                )
            return np.zeros_like(feature)
        case BoundaryLayerCornerPolicy.SMOOTH:
            return np.zeros_like(feature)
        case BoundaryLayerCornerPolicy.FAN:
            split = wall.convex.copy()
            closed = ~wall.rim_vertex
            # Dangling ridge ends inside closed fans cannot separate sectors.
            for _ in range(int(np.count_nonzero(split)) + 1):
                degree = np.bincount(
                    wall.edges[split].reshape(-1), minlength=wall.points.shape[0]
                )
                dangling = (degree == 1) & closed
                remove = split & np.any(dangling[wall.edges], axis=1)
                if not np.any(remove):
                    break
                split &= ~remove
            return split
        case _:
            raise TypeError("corner must be BoundaryLayerCornerPolicy.")


@dataclass(frozen=True, slots=True)
class _Sectors:
    incidence_keys: np.ndarray
    incidence_sector: np.ndarray
    sector_vertex: np.ndarray
    face_count: int
    orbits: np.ndarray

    def at(self, vertices: np.ndarray, faces: np.ndarray, /) -> np.ndarray:
        """Sector of each (vertex, wall face) incidence; absent pairs return garbage."""
        keys = vertices * self.face_count + faces
        position = np.searchsorted(self.incidence_keys, keys)
        return self.incidence_sector[np.minimum(position, self.incidence_keys.size - 1)]


def _sectors(wall: _Wall, split: np.ndarray, /) -> _Sectors:
    local = np.arange(4)
    valid = (local[None, :] < wall.arity[:, None]) & wall.grow[:, None]
    vertices = wall.faces[valid]
    owners = np.nonzero(valid)[0]
    face_count = wall.faces.shape[0]
    keys = vertices * face_count + owners
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    vertices = vertices[order]
    joined = wall.interior & ~split
    first_face, second_face = wall.edge_faces[joined].T
    rows = []
    columns = []
    for endpoint in wall.edges[joined].T:
        rows.append(np.searchsorted(keys, endpoint * face_count + first_face))
        columns.append(np.searchsorted(keys, endpoint * face_count + second_face))
    rows_ = np.concatenate(rows)
    columns_ = np.concatenate(columns)
    graph = coo_matrix(
        (np.ones(rows_.size, dtype=np.int8), (rows_, columns_)),
        shape=(keys.size, keys.size),
    )
    _, labels = connected_components(graph, directed=False)
    # Canonical sector order: first incidence in (vertex, face) order.
    _, first, relabel = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty_like(first)
    rank[np.argsort(first, kind="stable")] = np.arange(first.size)
    sector = rank[relabel.reshape(-1)]
    sector_vertex = np.empty((first.size,), dtype=np.int64)
    sector_vertex[sector] = vertices
    return _Sectors(keys, sector, sector_vertex, face_count, np.arange(first.size))


def _periodic_sectors(
    source: CellMesh,
    wall: _Wall,
    sectors: _Sectors,
    split: np.ndarray,
    feature_angle: float,
    /,
) -> tuple[_Sectors, np.ndarray]:
    """Join sector incidences using the authored quotient edge orbits."""
    topology = source.periodic_topology
    if topology is None:
        raise RuntimeError(
            "Periodic boundary-layer sector join requires periodic topology."
        )
    start, stop = np.asarray(topology.lifted_offsets, dtype=np.int64)[1:3]
    orbit = np.asarray(topology.orbit_indices, dtype=np.int64)[start:stop]
    vertex_roots = np.asarray(topology.vertex_representatives, dtype=np.int64)
    shifts = np.asarray(topology.vertex_shifts, dtype=np.int64)
    rotations = np.asarray(
        [
            np.asarray(exact_periodic_element(topology.cell, shift), dtype=np.float64)[
                :3, :3
            ]
            for shift in shifts
        ]
    )
    edge_rows = {
        tuple(sorted(corners.tolist())): row
        for row, corners in enumerate(_entity_vertex_rows(source)[1])
    }
    roots = np.arange(sectors.sector_vertex.size, dtype=np.int64)

    def root(index: int) -> int:
        while index != roots[index]:
            roots[index] = roots[roots[index]]
            index = int(roots[index])
        return index

    groups: dict[int, list[int]] = {}
    for edge, corners in enumerate(wall.edges):
        groups.setdefault(int(orbit[edge_rows[tuple(corners.tolist())]]), []).append(edge)
    feature_cosine = angle_cosine(np.asarray([feature_angle], dtype=np.float64))[0]
    for edges in groups.values():
        if np.any(split[edges]):
            continue
        members: dict[int, list[tuple[int, np.ndarray]]] = {}
        for edge in edges:
            for face in wall.edge_faces[edge]:
                if face < 0 or not wall.grow[face]:
                    continue
                for vertex in wall.edges[edge]:
                    sector = int(sectors.at(np.asarray(vertex), np.asarray(face)))
                    normal = binary64_matmul(wall.normals[face], rotations[vertex])
                    members.setdefault(int(vertex_roots[vertex]), []).append(
                        (sector, normal)
                    )
        for incidences in members.values():
            normals = np.asarray([normal for _, normal in incidences])
            if np.any(binary64_matmul(normals, normals.T) < feature_cosine):
                continue
            old = np.asarray([root(sector) for sector, _ in incidences], dtype=np.int64)
            roots[old] = np.min(old)
    roots = np.asarray([root(index) for index in range(roots.size)], dtype=np.int64)
    return replace(sectors, orbits=roots), rotations[sectors.sector_vertex]


def _synchronize_periodic_directions(
    wall: _Wall, directions: _Directions, sectors: _Sectors, rotations: np.ndarray, /
) -> _Directions:
    canonical = binary64_matmul(directions.direction[:, None, :], rotations)[:, 0, :]
    total = np.zeros_like(canonical)
    np.add.at(total, sectors.orbits, canonical)
    canonical, _ = _unit(total[sectors.orbits])
    direction = binary64_matmul(rotations, canonical[..., None])[..., 0]
    visibility = np.min(
        np.sum(directions.normals * direction[:, None, :], axis=-1), axis=1
    )
    if np.any(visibility <= 0.0):
        raise _failure(
            MeshingFailureCategory.CONTROL_CONFLICT,
            "Periodic wall sectors have no shared visible growth direction.",
            sectors.sector_vertex[visibility <= 0.0],
            wall.points,
        )
    return replace(directions, direction=direction, visibility=visibility)


# ---------------------------------------------------------------- column directions


@dataclass(frozen=True, slots=True)
class _Directions:
    direction: np.ndarray
    visibility: np.ndarray
    normals: np.ndarray
    source_face_rows: np.ndarray
    source_face_counts: np.ndarray
    source_face_weights: np.ndarray
    constraint_face_offsets: np.ndarray
    constraint_face_rows: np.ndarray
    constraint_face_orientations: np.ndarray


@dataclass(frozen=True, slots=True)
class _Constraints:
    """Distinct adjacent-surface normals of attached rim sector columns (0-2 each)."""

    count: np.ndarray
    first: np.ndarray
    second: np.ndarray


def _constraint_normals(wall: _Wall, sectors: _Sectors, count: int, /) -> _Constraints:
    """Adjacent non-wall face normals constraining attached rim sector columns."""
    faces = wall.edge_faces[wall.attached]
    grow_first = wall.grow[faces[:, 0]]
    wall_face = np.where(grow_first, faces[:, 0], faces[:, 1])
    side_normal = wall.normals[np.where(grow_first, faces[:, 1], faces[:, 0])]
    ends = wall.edges[wall.attached]
    columns = np.concatenate([sectors.at(ends[:, side], wall_face) for side in (0, 1)])
    normals = np.concatenate((side_normal, side_normal))
    # Planes are sign-free: canonicalize the leading nonzero component positive.
    lead = np.argmax(np.abs(normals) > 1.0e-12, axis=1)
    sign = np.sign(normals[np.arange(normals.shape[0]), lead])
    canonical = normals * sign[:, None]
    keys = np.concatenate((columns[:, None], np.round(canonical * 1.0e9)), axis=1)
    _, unique = np.unique(keys, axis=0, return_index=True)
    columns, canonical = columns[unique], canonical[unique]
    order = np.argsort(columns, kind="stable")
    columns, canonical = columns[order], canonical[order]
    counts = np.bincount(columns, minlength=count)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    first = np.zeros((count, 3))
    second = np.zeros((count, 3))
    rank = np.arange(columns.size) - starts[columns]
    first[columns[rank == 0]] = canonical[rank == 0]
    second[columns[rank == 1]] = canonical[rank == 1]
    return _Constraints(counts, first, second)


def _constraint_face_ancestry(
    wall: _Wall, sectors: _Sectors, count: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR of attached source faces and their canonical plane orientations."""
    faces = wall.edge_faces[wall.attached]
    if not faces.size:
        return (
            np.zeros((count + 1,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int8),
        )
    grow_first = wall.grow[faces[:, 0]]
    wall_face = np.where(grow_first, faces[:, 0], faces[:, 1])
    side_face = np.where(grow_first, faces[:, 1], faces[:, 0])
    ends = wall.edges[wall.attached]
    columns = np.concatenate([sectors.at(ends[:, side], wall_face) for side in (0, 1)])
    source_faces = np.tile(side_face, 2)
    normals = wall.normals[source_faces]
    lead = np.argmax(np.abs(normals) > 0.0, axis=1)
    orientation = np.sign(normals[np.arange(normals.shape[0]), lead]).astype(np.int8)
    pairs = np.stack((columns, source_faces), axis=1)
    _, unique = np.unique(pairs, axis=0, return_index=True)
    pairs = pairs[unique]
    orientation = orientation[unique]
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs = pairs[order]
    orientation = orientation[order]
    counts = np.bincount(pairs[:, 0], minlength=count)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return offsets, pairs[:, 1].astype(np.int64), orientation


def _apply_constraints(direction: np.ndarray, constraints: _Constraints, /) -> np.ndarray:
    """Project columns onto one adjacent plane or the line shared by two."""
    plane = (
        direction
        - np.sum(direction * constraints.first, axis=1)[:, None] * constraints.first
    )
    line = np.cross(constraints.first, constraints.second)
    line = np.sign(np.sum(line * direction, axis=1))[:, None] * line
    value = np.where(
        (constraints.count == 0)[:, None],
        direction,
        np.where((constraints.count == 1)[:, None], plane, line),
    )
    value = np.where((constraints.count > 2)[:, None], 0.0, value)
    result, _ = _unit(value)
    return result


def _sector_directions(
    wall: _Wall,
    sectors: _Sectors,
    control: BoundaryLayerControl,
    /,
) -> _Directions:
    count = sectors.sector_vertex.size
    faces = sectors.incidence_keys % sectors.face_count
    padded, face_counts = _padded_groups(sectors.incidence_sector, faces, count)
    normals = wall.normals[padded]
    weights, optimum, gap = _visibility_optimum(normals)
    hidden = ~(optimum > 0.0)
    if np.any(hidden):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "No visible column direction exists: the incident face normals of "
            f"{int(np.count_nonzero(hidden))} column(s) enclose the origin "
            f"(best visibility {float(np.min(optimum)):.6g}).",
            sectors.sector_vertex[hidden],
            wall.points,
        )
    uncertified = gap > _VISIBILITY_GAP
    if np.any(uncertified):
        raise _failure(
            MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
            "The visibility optimum of "
            f"{int(np.count_nonzero(uncertified))} column(s) is not certified "
            f"(largest duality gap {float(np.max(gap)):.3g}).",
            sectors.sector_vertex[uncertified],
            wall.points,
        )
    hull = binary64_sum(weights[..., None] * normals, axis=1)
    direction, _ = _unit(hull)
    constraints = _constraint_normals(wall, sectors, count)
    if np.any(constraints.count > 2):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "Attached rim columns meet more than two adjacent surfaces.",
            sectors.sector_vertex[constraints.count > 2],
            wall.points,
        )
    direction = _apply_constraints(direction, constraints)
    visibility = np.min(np.sum(normals * direction[:, None, :], axis=-1), axis=1)
    if np.any(visibility <= 0.0):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "No visible column direction exists at concave corners or folds "
            f"(minimum visibility {float(np.min(visibility)):.6g}).",
            sectors.sector_vertex[visibility <= 0.0],
            wall.points,
        )
    direction = _smooth_directions(
        wall, sectors, direction, visibility, normals, constraints, control
    )
    visibility = np.min(np.sum(normals * direction[:, None, :], axis=-1), axis=1)
    constraint_offsets, constraint_faces, constraint_orientations = (
        _constraint_face_ancestry(wall, sectors, count)
    )
    return _Directions(
        direction,
        visibility,
        normals,
        padded,
        face_counts,
        weights,
        constraint_offsets,
        constraint_faces,
        constraint_orientations,
    )


def _sector_graph(wall: _Wall, sectors: _Sectors, /) -> tuple[np.ndarray, np.ndarray]:
    joined = wall.interior | wall.rim
    faces = wall.edge_faces[joined]
    face = np.where(wall.grow[faces[:, 0]], faces[:, 0], faces[:, 1])
    first = sectors.at(wall.edges[joined, 0], face)
    second = sectors.at(wall.edges[joined, 1], face)
    return first, second


def _smooth_directions(
    wall: Any,
    sectors: Any,
    direction: Any,
    reference: Any,
    normals: Any,
    constraints: Any,
    control: Any,
) -> Any:
    """Weighted Laplacian smoothing that never loses more than 5% visibility."""
    first, second = _sector_graph(wall, sectors)
    lengths = binary64_norm(
        wall.points[sectors.sector_vertex[first]]
        - wall.points[sectors.sector_vertex[second]]
    )
    weight = 1.0 / np.maximum(lengths, np.finfo(np.float64).tiny)
    count = direction.shape[0]
    total = np.bincount(first, weight, count) + np.bincount(second, weight, count)
    for _ in range(control.smoothing_iterations):
        accumulated = np.zeros_like(direction)
        np.add.at(accumulated, first, weight[:, None] * direction[second])
        np.add.at(accumulated, second, weight[:, None] * direction[first])
        average = np.where(
            total[:, None] > 0.0,
            accumulated / np.maximum(total, 1.0e-300)[:, None],
            direction,
        )
        candidate, _ = _unit(direction + 0.5 * (average - direction))
        candidate = _apply_constraints(candidate, constraints)
        visibility = np.min(np.sum(normals * candidate[:, None, :], axis=-1), axis=1)
        accept = visibility >= 0.95 * reference
        direction = np.where(accept[:, None], candidate, direction)
    return direction


def _slerp(first: np.ndarray, second: np.ndarray, fraction: np.ndarray, /) -> np.ndarray:
    cosine = np.clip(np.sum(first * second, axis=-1), -1.0, 1.0)
    angle = angle_arccosine(cosine)
    small = angle < 1.0e-9
    sine = np.where(small, 1.0, angle_sine(angle))
    left = np.where(small, 1.0 - fraction, angle_sine((1.0 - fraction) * angle) / sine)
    right = np.where(small, fraction, angle_sine(fraction * angle) / sine)
    value, _ = _unit(left[..., None] * first + right[..., None] * second)
    return value


def _slerp_weights(
    first: np.ndarray, second: np.ndarray, fraction: float, /
) -> tuple[float, float]:
    cosine = float(np.clip(binary64_dot(first, second), -1.0, 1.0))
    angle = float(angle_arccosine(np.asarray([cosine], dtype=np.float64))[0])
    if angle < 1.0e-9:
        left, right = 1.0 - fraction, fraction
    else:
        sine = angle_sine(np.asarray([angle], dtype=np.float64))[0]
        left = (
            angle_sine(np.asarray([(1.0 - fraction) * angle], dtype=np.float64))[0] / sine
        )
        right = angle_sine(np.asarray([fraction * angle], dtype=np.float64))[0] / sine
    total = left + right
    return float(left / total), float(right / total)


def _source_edge_global_id_map(source_wall: CellMesh, /) -> dict[tuple[int, int], int]:
    """Map stable source-wall endpoint IDs to their authored edge IDs."""
    incidences = np.asarray(_incidence_pairs(source_wall, 0, 1), dtype=np.int64)
    edge_count = source_wall.entity_set(1).count
    counts = np.bincount(incidences[:, 1], minlength=edge_count)
    if counts.shape != (edge_count,) or np.any(counts != 2):
        raise ValueError("Source-wall edge ancestry requires two endpoint incidences.")
    order = np.lexsort((incidences[:, 0], incidences[:, 1]))
    endpoints = np.asarray(source_wall.vertex_global_ids, dtype=np.int64)[
        incidences[order, 0]
    ].reshape(edge_count, 2)
    identifiers = np.asarray(source_wall.entity_set(1).entity_ids, dtype=np.int64)
    result: dict[tuple[int, int], int] = {}
    for pair, identifier in zip(endpoints, identifiers, strict=True):
        key = (int(min(pair[0], pair[1])), int(max(pair[0], pair[1])))
        if key in result:
            raise ValueError(
                "Source-wall edge endpoint IDs must identify unique authored edges."
            )
        result[key] = int(identifier)
    return result


# ---------------------------------------------------------------- front complex


@dataclass(frozen=True, slots=True)
class _Front:
    column_vertex: np.ndarray
    column_direction: np.ndarray
    column_kind: np.ndarray
    faces: np.ndarray
    arity: np.ndarray
    kind: np.ndarray
    wall_face: np.ndarray
    fan_column_count: int
    corner_patch_count: int
    column_orbits: np.ndarray
    ancestry: _FrontAncestry


@dataclass(frozen=True, slots=True)
class _FrontAncestry:
    column_vertex_sources: np.ndarray
    column_vertex_ids: np.ndarray
    column_ids_by_front_vertex: np.ndarray
    column_vertex_identity: tuple[str, ...]
    column_source_geometry_entity_ids: tuple[tuple[str, ...], ...]
    column_source_occurrence_paths: tuple[tuple[str, ...], ...]
    column_source_face_offsets: np.ndarray
    column_source_face_ids: np.ndarray
    column_source_face_orientations: np.ndarray
    column_source_face_weights: np.ndarray
    column_source_face_roles: np.ndarray
    column_parent_offsets: np.ndarray
    column_parent_ids: np.ndarray
    column_parent_weights: np.ndarray
    column_construction_kinds: tuple[str, ...]
    front_row_ids: np.ndarray
    front_row_identity: tuple[str, ...]
    front_row_source_piece_indices: np.ndarray
    front_row_column_ids: np.ndarray
    front_row_source_entity_ids: tuple[str, ...]
    front_row_source_entity_kinds: tuple[str, ...]
    front_row_source_global_ids: np.ndarray
    front_row_orientations: np.ndarray
    front_row_source_occurrence_paths: tuple[tuple[tuple[str, ...], ...], ...]


def _fan_lists(
    wall: _Wall,
    sectors: _Sectors,
    split: np.ndarray,
    direction: np.ndarray,
    feature_angle: float,
    /,
) -> Any:
    """Ordered fan column lists of every split ridge at both endpoints."""
    ridges = np.flatnonzero(split)
    ridge_faces = wall.edge_faces[ridges]
    ends = wall.edges[ridges]
    sector_a = np.stack(
        [sectors.at(ends[:, side], ridge_faces[:, 0]) for side in (0, 1)], axis=1
    )
    sector_b = np.stack(
        [sectors.at(ends[:, side], ridge_faces[:, 1]) for side in (0, 1)], axis=1
    )
    if np.any(sector_a == sector_b):
        raise _failure(
            MeshingFailureCategory.INVALID_SOURCE,
            "A convex ridge does not separate wall sectors.",
            ends[np.any(sector_a == sector_b, axis=1)].reshape(-1),
            wall.points,
        )
    angle = angle_arccosine(
        np.clip(np.sum(direction[sector_a] * direction[sector_b], axis=-1), -1.0, 1.0)
    )
    if np.any(angle >= np.pi - 1.0e-6):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "A convex ridge folds its sector directions back onto each other.",
            ends[np.any(angle >= np.pi - 1.0e-6, axis=1)].reshape(-1),
            wall.points,
        )
    need = np.maximum(np.ceil(angle / feature_angle).astype(np.int64) - 1, 0)
    # Ridge chains continue through closed-fan vertices with exactly two ridges.
    degree = np.bincount(ends.reshape(-1), minlength=wall.points.shape[0])
    chain_vertex = (degree == 2) & ~wall.rim_vertex
    incidence_vertex = ends.reshape(-1)
    incidence_ridge = np.repeat(np.arange(ridges.size), 2)
    continuing = chain_vertex[incidence_vertex]
    order = np.argsort(incidence_vertex[continuing], kind="stable")
    paired = incidence_ridge[continuing][order].reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(paired.shape[0], dtype=np.int8), (paired[:, 0], paired[:, 1])),
        shape=(ridges.size, ridges.size),
    )
    _, chain = connected_components(graph, directed=False)
    chain_need = np.zeros((chain.max(initial=-1) + 1,), dtype=np.int64)
    np.maximum.at(chain_need, chain, np.max(need, axis=1))
    subdivisions = chain_need[chain]
    return ridges, ends, sector_a, sector_b, subdivisions


def _build_front(
    wall: _Wall,
    sectors: _Sectors,
    split: np.ndarray,
    directions: _Directions,
    control: BoundaryLayerControl,
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    /,
) -> _Front:
    sector_count = sectors.sector_vertex.size
    column_vertex = [sectors.sector_vertex]
    column_direction = [directions.direction]
    column_kind = [np.full((sector_count,), _SECTOR, dtype=np.int64)]
    column_keys: list[tuple[int, ...]] = [(0, int(root)) for root in sectors.orbits]
    parent_local: list[tuple[int, ...]] = [() for _ in range(sector_count)]
    parent_weights: list[tuple[float, ...]] = [() for _ in range(sector_count)]
    fan_fractions: list[tuple[int, int] | None] = [None for _ in range(sector_count)]
    next_column = sector_count
    ridges, ends, sector_a, sector_b, subdivisions = _fan_lists(
        wall, sectors, split, directions.direction, control.feature_angle
    )
    fan_groups: dict[tuple[int, int, int], np.ndarray] = {}
    lists: dict[tuple[int, int], list[int]] = {}
    for index in range(ridges.size):
        for side in (0, 1):
            vertex = int(ends[index, side])
            first = int(sector_a[index, side])
            second = int(sector_b[index, side])
            low, high = min(first, second), max(first, second)
            key = (vertex, low, high)
            if key not in fan_groups:
                count = int(subdivisions[index])
                fractions = np.arange(1, count + 1, dtype=np.float64) / (count + 1)
                values = _slerp(
                    np.repeat(directions.direction[low][None], count, 0),
                    np.repeat(directions.direction[high][None], count, 0),
                    fractions,
                )
                fan_groups[key] = np.arange(next_column, next_column + count)
                column_vertex.append(np.full((count,), vertex, dtype=np.int64))
                column_direction.append(values)
                column_kind.append(np.full((count,), _FAN, dtype=np.int64))
                for position, fraction in enumerate(fractions):
                    parent_local.append((low, high))
                    parent_weights.append(
                        _slerp_weights(
                            directions.direction[low],
                            directions.direction[high],
                            float(fraction),
                        )
                    )
                    root_a, root_b = int(sectors.orbits[low]), int(sectors.orbits[high])
                    piece = position + 1 if root_a <= root_b else count - position
                    column_keys.append(
                        (1, min(root_a, root_b), max(root_a, root_b), piece, count + 1)
                    )
                    fan_fractions.append((position + 1, count + 1))
                next_column += count
            fans = fan_groups[key]
            ordered = fans if first == low else fans[::-1]
            lists[index, side] = [first, *(int(value) for value in ordered), second]
    column_direction_ = np.concatenate(column_direction)
    column_vertex_ = np.concatenate(column_vertex)
    strips = []
    strip_ridges = []
    strip_pieces = []
    for index in range(ridges.size):
        left = lists[index, 0]
        right = lists[index, 1]
        for position in range(len(left) - 1):
            strips.append(
                (left[position], left[position + 1], right[position + 1], right[position])
            )
            strip_ridges.append(int(ridges[index]))
            strip_pieces.append(position)
    strips_ = np.asarray(strips, dtype=np.int64).reshape(-1, 4)
    if strips_.size:
        # Orient strips like the wall faces: normal along the growth direction.
        tops = (
            wall.points[column_vertex_[strips_]] + column_direction_[strips_]
        ).reshape(-1, 3)
        normal, _ = _newell_normals(
            tops,
            np.arange(tops.shape[0]).reshape(-1, 4),
            np.full((strips_.shape[0],), 4),
        )
        reverse = (
            np.sum(normal * np.sum(column_direction_[strips_], axis=1), axis=1) < 0.0
        )
        strips_[reverse] = strips_[reverse][:, (1, 0, 3, 2)]
    corners = _corner_patches(wall, ends, sector_a, sector_b, lists)
    corner_rows = []
    corner_source_vertices = []
    corner_pieces = []
    extra_vertex = []
    extra_direction = []
    for vertex, cycle in corners:
        center = next_column
        next_column += 1
        value, _ = _unit(binary64_sum(column_direction_[cycle], axis=0))
        extra_vertex.append(vertex)
        extra_direction.append(value)
        parent_local.append(tuple(int(column) for column in cycle))
        parent_weights.append(tuple(1.0 / len(cycle) for _ in cycle))
        column_keys.append((2, *sorted(column_keys[column] for column in cycle)))
        fan_fractions.append(None)
        ring = np.asarray(cycle, dtype=np.int64)
        rows = np.stack((np.full(ring.shape, center), ring, np.roll(ring, -1)), axis=1)
        first = column_direction_[ring]
        second = column_direction_[np.roll(ring, -1)]
        # Corner fans face away from the vertex: normals along the center direction.
        if (
            binary64_sum(
                binary64_matmul(np.cross(first - value, second - value), value), axis=0
            )
            < 0.0
        ):
            rows = rows[:, (0, 2, 1)]
        corner_rows.append(rows)
        corner_source_vertices.extend((vertex,) * len(cycle))
        corner_pieces.extend(range(len(cycle)))
    if extra_vertex:
        column_vertex_ = np.concatenate(
            (column_vertex_, np.asarray(extra_vertex, dtype=np.int64))
        )
        column_direction_ = np.concatenate(
            (column_direction_, np.asarray(extra_direction))
        )
        column_kind.append(np.full((len(extra_vertex),), _CENTER, dtype=np.int64))
    wall_rows = np.flatnonzero(wall.grow)
    wall_faces = wall.faces[wall_rows]
    wall_columns = np.where(
        wall_faces >= 0,
        sectors.at(np.maximum(wall_faces, 0), np.repeat(wall_rows[:, None], 4, axis=1)),
        -1,
    )
    corner_faces = (
        np.concatenate(corner_rows) if corner_rows else np.empty((0, 3), dtype=np.int64)
    )
    faces = np.concatenate(
        (
            wall_columns,
            strips_,
            np.pad(corner_faces, ((0, 0), (0, 1)), constant_values=-1),
        )
    )
    arity = np.concatenate(
        (
            wall.arity[wall_rows],
            np.full((strips_.shape[0],), 4, dtype=np.int64),
            np.full((corner_faces.shape[0],), 3, dtype=np.int64),
        )
    )
    kind = np.concatenate(
        (
            np.full((wall_rows.size,), _WALL),
            np.full((strips_.shape[0],), _STRIP),
            np.full((corner_faces.shape[0],), _CORNER),
        )
    )
    wall_face = np.concatenate(
        (wall_rows, np.full((strips_.shape[0] + corner_faces.shape[0],), -1))
    )
    source_vertex_ids = np.asarray(source_wall.vertex_global_ids, dtype=np.int64)
    source_face_ids = np.concatenate(
        tuple(
            np.asarray(block.global_ids, dtype=np.int64) for block in source_wall.blocks
        )
    )
    source_face_ids = source_face_ids[np.argsort(source_face_ids, kind="stable")]
    edge_ids = _source_edge_global_id_map(source_wall)
    strip_global_edges = []
    strip_orientations = []
    for ridge in strip_ridges:
        endpoints = source_vertex_ids[wall.edges[ridge]]
        key = (int(min(endpoints[0], endpoints[1])), int(max(endpoints[0], endpoints[1])))
        strip_global_edges.append(edge_ids[key])
        strip_orientations.append(1 if endpoints[0] < endpoints[1] else -1)
    row_source_kinds = (
        ("face",) * wall_rows.size
        + ("edge",) * len(strip_ridges)
        + ("vertex",) * len(corner_source_vertices)
    )
    row_source_global_ids = np.concatenate(
        (
            source_face_ids[wall_rows],
            np.asarray(strip_global_edges, dtype=np.int64),
            source_vertex_ids[np.asarray(corner_source_vertices, dtype=np.int64)],
        )
    )
    row_orientations = np.concatenate(
        (
            np.ones((wall_rows.size,), dtype=np.int8),
            np.asarray(strip_orientations, dtype=np.int8),
            np.zeros((len(corner_source_vertices),), dtype=np.int8),
        )
    )
    row_pieces = np.concatenate(
        (
            np.zeros((wall_rows.size,), dtype=np.int64),
            np.asarray(strip_pieces, dtype=np.int64),
            np.asarray(corner_pieces, dtype=np.int64),
        )
    )
    column_kind_ = np.concatenate(column_kind)
    ancestry = _front_source_ancestry(
        source_wall,
        wall_association,
        directions,
        column_vertex_,
        column_kind_,
        tuple(parent_local),
        tuple(parent_weights),
        tuple(fan_fractions),
        faces,
        row_source_kinds,
        row_source_global_ids,
        row_orientations,
        row_pieces,
    )
    key_roots: dict[Any, int] = {}
    column_orbits = np.asarray(
        [key_roots.setdefault(key, row) for row, key in enumerate(column_keys)],
        dtype=np.int64,
    )
    return _Front(
        column_vertex_,
        column_direction_,
        column_kind_,
        faces,
        arity,
        kind,
        wall_face,
        int(np.count_nonzero(column_kind_ == _FAN)),
        len(corners),
        column_orbits,
        ancestry,
    )


def _corner_patches(
    wall: Any, ends: Any, sector_a: Any, sector_b: Any, lists: Any, /
) -> Any:
    """Cycles of fan and sector columns around closed vertices with three or more ridges."""
    degree = np.bincount(ends.reshape(-1), minlength=wall.points.shape[0])
    corners = []
    for vertex in np.flatnonzero((degree >= 3) & ~wall.rim_vertex):
        incident = [
            (index, side) for index, side in zip(*np.nonzero(ends == vertex), strict=True)
        ]
        by_sector: dict[int, list[tuple[int, int]]] = {}
        for index, side in incident:
            by_sector.setdefault(int(sector_a[index, side]), []).append((index, side))
            by_sector.setdefault(int(sector_b[index, side]), []).append((index, side))
        if any(len(values) != 2 for values in by_sector.values()):
            raise _failure(
                MeshingFailureCategory.UNSUPPORTED_COMBINATION,
                "A wall corner does not form one closed cycle of ridges and sectors.",
                np.asarray([vertex]),
                wall.points,
            )
        start = incident[0]
        current = start
        sector = int(sector_a[start])
        cycle: list[int] = []
        for _ in range(len(incident)):
            fan = lists[current]
            ordered = fan if fan[0] == sector else fan[::-1]
            cycle.extend(ordered[:-1])
            sector = ordered[-1]
            following = [value for value in by_sector[sector] if value != current]
            current = following[0]
        if current != start or len(cycle) < 3:
            raise _failure(
                MeshingFailureCategory.UNSUPPORTED_COMBINATION,
                "A wall corner does not form one closed cycle of ridges and sectors.",
                np.asarray([vertex]),
                wall.points,
            )
        corners.append((int(vertex), cycle))
    return corners


def _hex_json_array(values: list[str], /) -> str:
    """Canonical JSON text of hex digest strings (nothing to escape)."""
    return '["' + '","'.join(values) + '"]' if values else "[]"


def _rebuild_front_column_face_rows(
    source_face_ids: np.ndarray,
    column_count: int,
    column_kind: np.ndarray,
    directions: _Directions,
    parent_local: tuple[tuple[int, ...], ...],
    parent_weights: tuple[tuple[float, ...], ...],
    /,
) -> list[list[tuple[int, int, int, float]]]:
    """Propagate exact incident/constraint face roles and ordered weights through column parents."""
    face_records: list[list[tuple[int, int, int, float]]] = []
    # Plain lists: per-element numpy scalar access dominates this loop.
    face_ids = source_face_ids.tolist()
    kinds = column_kind.tolist()
    face_counts = directions.source_face_counts.tolist()
    face_rows = directions.source_face_rows.tolist()
    face_weights = directions.source_face_weights.tolist()
    constraint_offsets = directions.constraint_face_offsets.tolist()
    constraint_rows = directions.constraint_face_rows.tolist()
    constraint_orientations = directions.constraint_face_orientations.tolist()
    for column in range(column_count):
        records: dict[tuple[int, int, int], float] = {}
        if kinds[column] == _SECTOR:
            for slot in range(face_counts[column]):
                key = (face_ids[face_rows[column][slot]], 1, 0)
                records[key] = records.get(key, 0.0) + face_weights[column][slot]
            for index in range(
                constraint_offsets[column], constraint_offsets[column + 1]
            ):
                key = (
                    face_ids[constraint_rows[index]],
                    int(constraint_orientations[index]),
                    1,
                )
                records.setdefault(key, 0.0)
        else:
            for parent, fraction in zip(
                parent_local[column], parent_weights[column], strict=True
            ):
                for face_id, orientation, role, weight in face_records[parent]:
                    key = (face_id, orientation, role)
                    records[key] = records.get(key, 0.0) + float(fraction) * weight
        if not records:
            raise ValueError(
                "Every generated front column must retain incident source faces."
            )
        face_records.append([(*key, weight) for key, weight in sorted(records.items())])
    return face_records


def _resolve_front_column_source_ids(
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    root_ids: np.ndarray,
    column_count: int,
    column_kind: np.ndarray,
    face_records: list[list[tuple[int, int, int, float]]],
    parent_local: tuple[tuple[int, ...], ...],
    fan_fractions: tuple[tuple[int, int] | None, ...],
    /,
) -> tuple[list[str], list[tuple[str, ...]], list[tuple[str, ...]], str]:
    """Issue source occurrence and recipe IDs for sectors, fans and corners in dependency order."""
    association_rows: dict[int, int] = {}
    if wall_association is not None:
        association_rows = {
            int(identifier): row
            for row, identifier in enumerate(
                np.asarray(wall_association.target_global_ids, dtype=np.int64)
            )
        }
    column_geometry_entities: list[tuple[str, ...]] = []
    column_occurrences: list[tuple[str, ...]] = []
    column_identities: list[str] = []
    revision = str(source_wall.numeric_version)
    vertex_keys = source_entity_ids(
        source_wall.mesh_id, revision, "mesh-vertex", root_ids.tolist()
    )
    for column in range(column_count):
        association_row = association_rows.get(int(root_ids[column]))
        if association_row is None or wall_association is None:
            geometry_entities: tuple[str, ...] = ()
            occurrence: tuple[str, ...] = ()
        else:
            geometry_entities = (wall_association.source_entity_ids[association_row],)
            occurrence = wall_association.source_occurrence_paths[association_row]
        column_geometry_entities.append(geometry_entities)
        column_occurrences.append(occurrence)
        source_vertex = (
            source_entity_id(
                source_wall.mesh_id,
                revision,
                "mesh-vertex",
                int(root_ids[column]),
                occurrence_path=occurrence,
            )
            if occurrence
            else vertex_keys[column]
        )
        incident_faces = sorted({record[0] for record in face_records[column]})
        parents = parent_local[column]
        if column_kind[column] == _SECTOR:
            # plain_json_fingerprint of the sector column record: the source
            # vertex is a hex digest and the faces are integers, so only the
            # geometry entities need the encoder.
            column_identities.append(
                hashlib.sha256(
                    (
                        '{"geometry_entities":'
                        + (
                            canonical_json(geometry_entities)
                            if geometry_entities
                            else "[]"
                        )
                        + ',"kind":"boundary-layer-column","recipe":{"incident_faces":['
                        + ",".join(map(str, incident_faces))
                        + '],"kind":"sector"},"source_vertex":"'
                        + source_vertex
                        + '"}'
                    ).encode("ascii")
                ).hexdigest()
            )
            continue
        if column_kind[column] == _FAN:
            fan_fraction = fan_fractions[column]
            if fan_fraction is None:
                raise ValueError(
                    "Boundary-layer fan ancestry lost its exact rational fraction."
                )
            numerator, denominator = fan_fraction
            first, second = parents
            if column_identities[first] <= column_identities[second]:
                fraction = (numerator, denominator)
                ordered_parents = (column_identities[first], column_identities[second])
            else:
                fraction = (denominator - numerator, denominator)
                ordered_parents = (column_identities[second], column_identities[first])
            recipe = {
                "kind": "fan",
                "parents": ordered_parents,
                "fraction": fraction,
            }
        else:
            recipe = {
                "kind": "corner",
                "parents": tuple(sorted(column_identities[parent] for parent in parents)),
            }
        column_identities.append(
            plain_json_fingerprint(
                {
                    "kind": "boundary-layer-column",
                    "source_vertex": source_vertex,
                    "geometry_entities": geometry_entities,
                    "recipe": recipe,
                }
            )
        )
    return column_identities, column_geometry_entities, column_occurrences, revision


def _resolve_front_row_source_ids(
    source_wall: CellMesh,
    revision: str,
    front_faces: np.ndarray,
    row_source_kinds: tuple[str, ...],
    row_source_global_ids: np.ndarray,
    row_orientations: np.ndarray,
    row_pieces: np.ndarray,
    column_occurrences: list[tuple[str, ...]],
    column_identities: list[str],
    column_ids: np.ndarray,
    /,
) -> tuple[
    np.ndarray, list[str], np.ndarray, list[str], list[tuple[tuple[str, ...], ...]]
]:
    """Bind exact source occurrence, orientation and canonical column ranks to each front row."""
    row_count = front_faces.shape[0]
    row_source_entity_ids: list[str] = [""] * row_count
    for kind in sorted(set(row_source_kinds)):
        rows = [row for row in range(row_count) if row_source_kinds[row] == kind]
        for row, key in zip(
            rows,
            source_entity_ids(
                source_wall.mesh_id,
                revision,
                f"mesh-{kind}",
                (int(row_source_global_ids[row]) for row in rows),
            ),
            strict=True,
        ):
            row_source_entity_ids[row] = key
    row_occurrences: list[tuple[tuple[str, ...], ...]] = []
    row_digests: list[str] = []
    face_columns = front_faces.tolist()
    orientations = row_orientations.tolist()
    pieces = row_pieces.tolist()
    any_occurrence = any(column_occurrences)
    for row in range(row_count):
        row_columns_list = [column for column in face_columns[row] if column >= 0]
        paths = (
            tuple(
                sorted(
                    {
                        column_occurrences[column]
                        for column in row_columns_list
                        if column_occurrences[column]
                    }
                )
            )
            if any_occurrence
            else ()
        )
        row_occurrences.append(paths)
        path_keys = (
            [
                source_entity_id(
                    source_wall.mesh_id,
                    revision,
                    f"mesh-{row_source_kinds[row]}",
                    int(row_source_global_ids[row]),
                    occurrence_path=path,
                )
                for path in paths
            ]
            if paths
            else [row_source_entity_ids[row]]
        )
        # plain_json_fingerprint of {"source_entities", "columns", "orientation",
        # "piece"}: every string is a hex digest, so the canonical text (sorted
        # keys, no spaces) is written directly.
        row_digests.append(
            hashlib.sha256(
                (
                    '{"columns":'
                    + _hex_json_array(
                        [column_identities[column] for column in row_columns_list]
                    )
                    + f',"orientation":{int(orientations[row])},"piece":{int(pieces[row])}'
                    + ',"source_entities":'
                    + _hex_json_array(path_keys)
                    + "}"
                ).encode("ascii")
            ).hexdigest()
        )
    row_identity_ids = list(
        source_entity_ids(source_wall.mesh_id, revision, "layer-front-row", row_digests)
    )
    for row, paths in enumerate(row_occurrences):
        if len(paths) == 1:
            row_identity_ids[row] = source_entity_id(
                source_wall.mesh_id,
                revision,
                "layer-front-row",
                row_digests[row],
                occurrence_path=paths[0],
            )
    row_order = np.argsort(np.asarray(row_identity_ids), kind="stable")
    row_ids = np.empty((row_count,), dtype=np.int64)
    row_ids[row_order] = np.arange(row_count, dtype=np.int64)
    row_columns = np.where(front_faces >= 0, column_ids[np.maximum(front_faces, 0)], -1)
    return row_ids, row_identity_ids, row_columns, row_source_entity_ids, row_occurrences


def _front_source_ancestry(
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    directions: _Directions,
    column_vertex: np.ndarray,
    column_kind: np.ndarray,
    parent_local: tuple[tuple[int, ...], ...],
    parent_weights: tuple[tuple[float, ...], ...],
    fan_fractions: tuple[tuple[int, int] | None, ...],
    front_faces: np.ndarray,
    row_source_kinds: tuple[str, ...],
    row_source_global_ids: np.ndarray,
    row_orientations: np.ndarray,
    row_pieces: np.ndarray,
    /,
) -> _FrontAncestry:
    """Bind each front/column to exact source topology, not output coordinates."""
    source_vertex_ids = np.asarray(source_wall.vertex_global_ids, dtype=np.int64)
    source_face_ids = np.concatenate(
        tuple(
            np.asarray(block.global_ids, dtype=np.int64) for block in source_wall.blocks
        )
    )
    source_face_ids = source_face_ids[np.argsort(source_face_ids, kind="stable")]
    column_count = column_vertex.size
    root_ids = source_vertex_ids[column_vertex]
    face_records = _rebuild_front_column_face_rows(
        source_face_ids,
        column_count,
        column_kind,
        directions,
        parent_local,
        parent_weights,
    )
    column_identities, column_geometry_entities, column_occurrences, revision = (
        _resolve_front_column_source_ids(
            source_wall,
            wall_association,
            root_ids,
            column_count,
            column_kind,
            face_records,
            parent_local,
            fan_fractions,
        )
    )

    column_order = np.argsort(np.asarray(column_identities), kind="stable")
    column_ids = np.empty((column_count,), dtype=np.int64)
    column_ids[column_order] = np.arange(column_count, dtype=np.int64)
    face_offsets = [0]
    flat_face_ids: list[int] = []
    flat_face_orientations: list[int] = []
    flat_face_weights: list[float] = []
    flat_face_roles: list[int] = []
    parent_offsets = [0]
    flat_parent_ids: list[int] = []
    flat_parent_weights: list[float] = []
    for column in column_order:
        for face_id, orientation, role, weight in face_records[int(column)]:
            flat_face_ids.append(face_id)
            flat_face_orientations.append(orientation)
            flat_face_weights.append(weight)
            flat_face_roles.append(role)
        face_offsets.append(len(flat_face_ids))
        parent_pairs = sorted(
            (
                int(column_ids[parent]),
                float(weight),
            )
            for parent, weight in zip(
                parent_local[int(column)], parent_weights[int(column)], strict=True
            )
        )
        flat_parent_ids.extend(parent for parent, _ in parent_pairs)
        flat_parent_weights.extend(weight for _, weight in parent_pairs)
        parent_offsets.append(len(flat_parent_ids))

    row_ids, row_identity_ids, row_columns, row_source_entity_ids, row_occurrences = (
        _resolve_front_row_source_ids(
            source_wall,
            revision,
            front_faces,
            row_source_kinds,
            row_source_global_ids,
            row_orientations,
            row_pieces,
            column_occurrences,
            column_identities,
            column_ids,
        )
    )
    return _FrontAncestry(
        root_ids[column_order],
        np.arange(column_count, dtype=np.int64),
        column_ids,
        tuple(column_identities[column] for column in column_order),
        tuple(column_geometry_entities[column] for column in column_order),
        tuple(column_occurrences[column] for column in column_order),
        np.asarray(face_offsets, dtype=np.int64),
        np.asarray(flat_face_ids, dtype=np.int64),
        np.asarray(flat_face_orientations, dtype=np.int8),
        np.asarray(flat_face_weights, dtype=np.float64),
        np.asarray(flat_face_roles, dtype=np.int8),
        np.asarray(parent_offsets, dtype=np.int64),
        np.asarray(flat_parent_ids, dtype=np.int64),
        np.asarray(flat_parent_weights, dtype=np.float64),
        tuple(
            "sector"
            if column_kind[column] == _SECTOR
            else "fan"
            if column_kind[column] == _FAN
            else "corner"
            for column in column_order
        ),
        row_ids,
        tuple(row_identity_ids),
        np.asarray(row_pieces, dtype=np.int64),
        row_columns,
        tuple(row_source_entity_ids),
        tuple(row_source_kinds),
        np.asarray(row_source_global_ids, dtype=np.int64),
        np.asarray(row_orientations, dtype=np.int8),
        tuple(row_occurrences),
    )


def _incident_grown_triangles(
    wall: _Wall, vertices: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grown wall triangles and their ``(row, triangle)`` incidence on ``vertices``.

    Pairs are flat rather than padded to the widest vertex fan, so pole and
    cap-center fans cost their own size instead of widening every column.
    """
    grow_triangles, _ = _split_polygons(wall.faces[wall.grow], wall.arity[wall.grow])
    incidence = np.unique(
        np.stack(
            (
                grow_triangles.reshape(-1),
                np.repeat(np.arange(grow_triangles.shape[0]), 3),
            ),
            axis=1,
        ),
        axis=0,
    )
    starts = np.searchsorted(incidence[:, 0], vertices, side="left")
    counts = np.searchsorted(incidence[:, 0], vertices, side="right") - starts
    rows = np.repeat(np.arange(vertices.size), counts)
    within = np.arange(rows.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return grow_triangles, rows, incidence[np.repeat(starts, counts) + within, 1]


def _probe_stretch(wall: _Wall, front: _Front, /) -> np.ndarray:
    """Height factor that makes each column's local wall distance equal its level."""
    grow_triangles, rows, items = _incident_grown_triangles(wall, front.column_vertex)
    lengths = binary64_norm(wall.points[wall.edges[:, 0]] - wall.points[wall.edges[:, 1]])
    shortest = np.full((wall.points.shape[0],), np.inf)
    np.minimum.at(shortest, wall.edges.reshape(-1), np.repeat(lengths, 2))
    epsilon = 1.0e-3 * shortest[front.column_vertex]
    probe = wall.points[front.column_vertex] + epsilon[:, None] * front.column_direction
    corners = wall.points[grow_triangles[items]]
    pair_distance = point_triangle_distances(probe[rows], corners)
    nearest = np.full((front.column_vertex.size,), np.inf, dtype=np.float64)
    np.minimum.at(nearest, rows, pair_distance)
    return epsilon / np.maximum(nearest, np.finfo(np.float64).tiny)


# ---------------------------------------------------------------- height limits


def _curvature_limits(wall: _Wall, policy: BoundaryLayerPolicy, /) -> np.ndarray:
    """Admissible column height from the smooth concave radius of curvature."""
    smooth_concave = (
        wall.interior
        & ~(wall.convex | wall.concave)
        & (wall.theta > 1.0e-9)
        & (wall.bend > 0.0)
    )
    edges = wall.edges[smooth_concave]
    centroids = _polygon_centroids(wall.points, wall.faces)
    first, second = wall.edge_faces[smooth_concave].T
    spacing = binary64_norm(centroids[first] - centroids[second])
    # Circle through adjacent face centroids turning by theta: d / (2 sin(theta / 2)).
    radii = spacing / (2.0 * angle_sine(0.5 * wall.theta[smooth_concave]))
    radius = np.full((wall.points.shape[0],), np.inf)
    np.minimum.at(radius, edges.reshape(-1), np.repeat(radii, 2))
    return policy.curvature_fraction * radius


def _nearby_pairs(
    item_bvh: PackedBVH, queries: np.ndarray, radius: np.ndarray, /
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Enumerate a conservative closed box around every finite query radius.

    For nonnegative gaps, the rounded sum of squares is at least each rounded
    square; above 2**-510 a one-ulp radius expansion covers square-root
    rounding. Smaller gaps fit the 2**-510 floor. If a rounded gap is at most
    that radius, its exact coordinate difference is less than the next larger
    binary64 radius. An additional outward step after forming each box corner
    therefore contains the triangle box on that axis. Closed overlap includes
    every item whose computed box distance is at most the original radius.
    For example, at query -1 a box at 2**-54 has rounded gap 1, but forming
    -1 + 1 and expanding only that corner would still miss the box.
    """
    if not np.all(np.isfinite(radius)):
        raise ValueError("Boundary-layer query radii must be finite.")
    outward = np.nextafter(np.maximum(radius, 2.0**-510), np.inf)
    lower = np.nextafter(queries - outward[:, None], -np.inf)
    upper = np.nextafter(queries + outward[:, None], np.inf)
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Boundary-layer query boxes must be finite.")
    query_bvh = prepare_bvh(lower, upper, dtype=jnp.float64)
    return bvh_overlap_pair_blocks(query_bvh, item_bvh, include_touching=True)


def _distances_within(
    triangles: np.ndarray, queries: np.ndarray, radius: np.ndarray, bvh: PackedBVH, /
) -> np.ndarray:
    """Minimum specified triangle distance among the conservative box candidates."""
    minimum = np.full((queries.shape[0],), np.inf, dtype=np.float64)
    for rows, items in _nearby_pairs(bvh, queries, radius):
        values = point_triangle_distances(queries[rows], triangles[items])
        np.minimum.at(minimum, rows, values)
    if not np.all(np.isfinite(minimum)):
        raise ValueError("Boundary-layer distance search found no finite candidate.")
    return minimum


def _nearest_distances(triangles: np.ndarray, queries: np.ndarray, /) -> np.ndarray:
    """Minimum specified point-triangle distance over every triangle."""
    return point_triangle_nearest_distances(queries, triangles)


def _parallel_attached_wall_mask(
    wall: _Wall, front: _Front, triangles: np.ndarray, owners: np.ndarray, /
) -> np.ndarray:
    """Prove unselected wall planes cannot cross this translating front.

    The actual cell/wall intersection certification still checks every face,
    including these planes. This only excludes proved noncrossing planes from
    the conservative medial-distance predictor.
    """
    from ..geometry._planar_primitives import plane_key

    excluded = np.zeros((triangles.shape[0],), dtype=np.bool_)
    if not front.column_direction.size or not np.all(
        front.column_direction == front.column_direction[0]
    ):
        return excluded
    direction = front.column_direction[0]
    attached = _attached_vertex(wall)[front.column_vertex]
    active = ~attached
    if not np.any(active):
        return excluded
    vertices = wall.points[front.column_vertex]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    candidates = np.flatnonzero(
        ~wall.grow[owners] & (binary64_matmul(normals, direction) == 0.0)
    )
    groups: dict[tuple[int, int, int, int], list[int]] = {}
    exact_direction = tuple(Fraction.from_float(float(value)) for value in direction)
    for row in candidates:
        triangle = tuple(
            tuple(Fraction.from_float(float(value)) for value in point)
            for point in triangles[int(row)]
        )
        try:
            plane = plane_key(triangle)
        except ValueError:
            continue
        if sum((plane[axis] * exact_direction[axis] for axis in range(3)), Fraction(0)):
            continue
        groups.setdefault(plane, []).append(int(row))
    for rows in groups.values():
        triangle = triangles[rows[0]]
        shape = vertices.shape
        signs, certain = _orient3d(
            np.broadcast_to(triangle[0], shape),
            np.broadcast_to(triangle[1], shape),
            np.broadcast_to(triangle[2], shape),
            vertices,
        )
        if not np.all(certain):
            continue
        positive = np.all(signs[active] > 0) and np.all(signs >= 0)
        negative = np.all(signs[active] < 0) and np.all(signs <= 0)
        if positive or negative:
            excluded[rows] = True
    return excluded


def _proximity_limits(
    wall: _Wall,
    front: _Front,
    stretch: np.ndarray,
    total: float,
    obstacle_triangles: np.ndarray,
    policy: BoundaryLayerPolicy,
    /,
) -> np.ndarray:
    """Largest safe column height before a foreign surface crosses the medial surface."""
    columns = np.flatnonzero(~_attached_vertex(wall)[front.column_vertex])
    limits = np.full((front.column_vertex.size,), np.inf)
    if not columns.size:
        return limits
    all_triangles, owners = _split_polygons(wall.faces, wall.arity)
    wall_triangles = wall.points[all_triangles]
    parallel = _parallel_attached_wall_mask(wall, front, wall_triangles, owners)
    triangles = np.concatenate((wall_triangles[~parallel], obstacle_triangles))
    grow_triangles, rows, items = _incident_grown_triangles(
        wall, front.column_vertex[columns]
    )
    samples = policy.proximity_samples
    reach = stretch[columns] * total / policy.proximity_fraction
    fractions = np.arange(1, samples + 1, dtype=np.float64) / samples
    heights = reach[:, None] * fractions[None, :]
    origin = wall.points[front.column_vertex[columns]]
    probes = (
        origin[:, None, :]
        + heights[..., None] * front.column_direction[columns][:, None, :]
    )
    own_corners = wall.points[grow_triangles[items]]
    shape = (rows.size, samples, 3, 3)
    own = point_triangle_distances(
        probes[rows].reshape(-1, 3),
        np.broadcast_to(own_corners[:, None, :, :], shape).reshape(-1, 3, 3),
    ).reshape(rows.size, samples)
    own_distance = np.full((columns.size, samples), np.inf, dtype=np.float64)
    np.minimum.at(own_distance, rows, own)
    bvh = prepare_bvh(
        np.min(triangles, axis=1), np.max(triangles, axis=1), dtype=jnp.float64
    )
    nearest = _distances_within(
        triangles, probes.reshape(-1, 3), own_distance.reshape(-1), bvh
    ).reshape(columns.size, samples)
    crossed = nearest < (1.0 - policy.medial_tolerance) * own_distance
    first = np.where(np.any(crossed, axis=1), np.argmax(crossed, axis=1), samples)
    safe = np.where(
        first > 0, heights[np.arange(columns.size), np.maximum(first - 1, 0)], 0.0
    )
    limits[columns] = np.where(first < samples, policy.proximity_fraction * safe, np.inf)
    return limits


def _attached_vertex(wall: _Wall, /) -> np.ndarray:
    attached = np.zeros((wall.points.shape[0],), dtype=np.bool_)
    attached[wall.edges[wall.attached].reshape(-1)] = True
    return attached


# ---------------------------------------------------------------- vertex graph


def _vertex_graph(wall: _Wall, /) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = wall.edges[wall.interior | wall.rim]
    lengths = binary64_norm(wall.points[edges[:, 0]] - wall.points[edges[:, 1]])
    return edges[:, 0], edges[:, 1], 1.0 / np.maximum(lengths, np.finfo(np.float64).tiny)


def _smooth_scale(scale: np.ndarray, graph: Any, iterations: int, /) -> np.ndarray:
    """Monotone weighted Laplacian smoothing: scales only ever decrease."""
    first, second, weight = graph
    total = np.bincount(first, weight, scale.size) + np.bincount(
        second, weight, scale.size
    )
    active = total > 0.0
    for _ in range(iterations):
        accumulated = np.bincount(
            first, weight * scale[second], scale.size
        ) + np.bincount(second, weight * scale[first], scale.size)
        average = np.where(active, accumulated / np.where(active, total, 1.0), scale)
        scale = np.minimum(scale, 0.5 * (scale + average))
    return scale


def _smooth_counts(counts: np.ndarray, graph: Any, /) -> np.ndarray:
    """Neighboring layer counts differ by at most one layer."""
    first, second, _ = graph
    for _ in range(int(counts.max(initial=0)) + 1):
        bound = counts.copy()
        np.minimum.at(bound, first, counts[second] + 1)
        np.minimum.at(bound, second, counts[first] + 1)
        if np.array_equal(bound, counts):
            break
        counts = bound
    return counts


# ---------------------------------------------------------------- cells


@dataclass(frozen=True, slots=True)
class _Columns:
    """Per-column heights; vertex scale and count are shared by a vertex's columns."""

    levels: np.ndarray
    stretch: np.ndarray
    scale: np.ndarray
    count: np.ndarray
    merged_top: np.ndarray


def _level_ids(front: _Front, columns: _Columns, base: int, level: int, /) -> np.ndarray:
    total = front.column_vertex.size
    vertex_count = columns.count[front.column_vertex]
    effective = np.minimum(level, vertex_count)
    ids = np.where(
        effective == 0,
        front.column_vertex,
        base + (np.maximum(effective, 1) - 1) * total + np.arange(total),
    )
    layers = columns.levels.size - 1
    if level >= layers:
        ids = np.where(
            columns.merged_top >= 0, base + (layers - 1) * total + columns.merged_top, ids
        )
    return ids


def _positions(front: _Front, columns: _Columns, points: np.ndarray, /) -> np.ndarray:
    layers = columns.levels.size - 1
    origin = points[front.column_vertex]
    height = (
        columns.stretch[:, None]
        * columns.scale[front.column_vertex][:, None]
        * columns.levels[None, 1:]
    )
    level_points = (
        origin[:, None, :] + height[..., None] * front.column_direction[:, None, :]
    )
    merged = columns.merged_top >= 0
    if np.any(merged):
        partner = columns.merged_top[merged]
        middle = 0.5 * (origin[merged] + origin[partner])
        level_points[merged, layers - 1] = middle
        level_points[partner, layers - 1] = middle
    return np.concatenate((points, level_points.transpose(1, 0, 2).reshape(-1, 3)))


def _periodic_layer_vertices(
    source: CellMesh, front: _Front, columns: _Columns, point_count: int, /
) -> tuple[np.ndarray, np.ndarray]:
    topology = source.periodic_topology
    if topology is None:
        raise RuntimeError(
            "Periodic boundary-layer sector join requires periodic topology."
        )
    base = source.coordinates.shape[0]
    total = front.column_vertex.size
    roots = np.arange(point_count, dtype=np.int64)
    shifts = np.zeros(
        (point_count, len(identification_orders(topology.cell))), dtype=np.int64
    )
    roots[:base] = np.asarray(topology.vertex_representatives)
    shifts[:base] = np.asarray(topology.vertex_shifts)
    column_shifts = (
        shifts[front.column_vertex] - shifts[front.column_vertex[front.column_orbits]]
    )
    for level in range(1, columns.levels.size):
        rows = base + (level - 1) * total + np.arange(total)
        roots[rows] = base + (level - 1) * total + front.column_orbits
        shifts[rows] = column_shifts
    return roots, shifts


def _bind_layer_periodic_mesh(
    source: CellMesh,
    target: CellMesh,
    retained: np.ndarray,
    roots: np.ndarray,
    shifts: np.ndarray,
    /,
) -> CellMesh:
    topology = source.periodic_topology
    if topology is None:
        raise RuntimeError(
            "Periodic boundary-layer sector join requires periodic topology."
        )
    _, first, inverse = np.unique(roots[retained], return_index=True, return_inverse=True)
    representatives = first[inverse]
    exponents = shifts[retained] - shifts[retained[representatives]]
    descriptor = PeriodicMeshTopology(target, topology.cell, representatives, exponents)
    return CellMesh(
        target.coordinates,
        target.blocks,
        vertex_global_ids=target.vertex_global_ids,
        periodic_topology=descriptor,
    )


def _front_rows(
    front: _Front, columns: _Columns, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Front faces and their exact ancestry, splitting unevenly terminated quads."""
    counts = columns.count[front.column_vertex]
    face_counts = np.where(front.faces >= 0, counts[np.maximum(front.faces, 0)], -1)
    uniform = np.all((face_counts == face_counts[:, :1]) | (front.faces < 0), axis=1)
    split = (front.kind == _WALL) & (front.arity == 4) & ~uniform
    keep = ~split
    quads = front.faces[split]
    lead = np.argmin(front.column_vertex[quads], axis=1)
    rotated = np.take_along_axis(
        quads, (lead[:, None] + np.arange(4)[None, :]) % 4, axis=1
    )
    halves = np.stack((rotated[:, (0, 1, 2)], rotated[:, (0, 2, 3)]), axis=1).reshape(
        -1, 3
    )
    rows = np.concatenate(
        (front.faces[keep], np.pad(halves, ((0, 0), (0, 1)), constant_values=-1))
    )
    arity = np.concatenate((front.arity[keep], np.full((halves.shape[0],), 3)))
    source_columns = np.arange(front.faces.shape[0], dtype=np.int64)
    source_columns = np.concatenate(
        (source_columns[keep], np.repeat(source_columns[split], 2))
    )
    return rows, arity, source_columns


def _layer_cells(
    rows: np.ndarray,
    arity: np.ndarray,
    bottom_ids: np.ndarray,
    top_ids: np.ndarray,
    source_columns: np.ndarray,
    /,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Create mixed cells and carry each exact front-row column into its cells."""
    cell_rows: dict[str, list[np.ndarray]] = {name: [] for name in _VOLUME_KINDS}
    cell_columns: dict[str, list[np.ndarray]] = {name: [] for name in _VOLUME_KINDS}

    def append(
        name: str, values: np.ndarray, mask: np.ndarray, owners: np.ndarray, /
    ) -> None:
        cell_rows[name].append(values[mask])
        cell_columns[name].append(owners[mask])

    safe = np.maximum(rows, 0)
    bottom = bottom_ids[safe]
    top = top_ids[safe]
    vertical = bottom == top
    triangle = arity == 3
    b, t, v = bottom[triangle][:, :3], top[triangle][:, :3], vertical[triangle][:, :3]
    owners = source_columns[triangle]
    collapsed = np.sum(v, axis=1)
    pinched = (b[:, 0] == b[:, 1]) & (b[:, 1] == b[:, 2])
    append(
        "prism",
        np.concatenate((b, t), axis=1),
        (collapsed == 0) & ~pinched,
        owners,
    )
    corner = (collapsed == 0) & pinched
    append(
        "tetrahedron",
        np.stack((t[:, 0], t[:, 2], t[:, 1], b[:, 0]), axis=1),
        corner,
        owners,
    )
    for lead in range(3):
        i, j, k = lead, (lead + 1) % 3, (lead + 2) % 3
        one = (collapsed == 1) & v[:, i] & ~pinched
        append(
            "pyramid",
            np.stack((b[:, j], t[:, j], t[:, k], b[:, k], b[:, i]), axis=1),
            one,
            owners,
        )
        two = (collapsed == 2) & ~v[:, k] & ~pinched
        append(
            "tetrahedron",
            np.stack((b[:, i], b[:, j], b[:, k], t[:, k]), axis=1),
            two,
            owners,
        )
    quad = arity == 4
    b, t, v = bottom[quad], top[quad], vertical[quad]
    owners = source_columns[quad]
    pair_v = v[:, 0] & v[:, 1]
    pair_w = v[:, 2] & v[:, 3]
    none = ~np.any(v, axis=1)
    pinched = (b[:, 0] == b[:, 1]) & (b[:, 2] == b[:, 3])
    append(
        "hexahedron",
        np.concatenate((b, t), axis=1),
        none & ~pinched,
        owners,
    )
    append(
        "prism",
        np.stack((b[:, 0], t[:, 0], t[:, 1], b[:, 3], t[:, 3], t[:, 2]), axis=1),
        none & pinched,
        owners,
    )
    append(
        "tetrahedron",
        np.stack((b[:, 2], t[:, 2], t[:, 3], b[:, 0]), axis=1),
        pinched & pair_v & ~pair_w,
        owners,
    )
    append(
        "tetrahedron",
        np.stack((b[:, 0], t[:, 0], t[:, 1], b[:, 2]), axis=1),
        pinched & pair_w & ~pair_v,
        owners,
    )
    append(
        "prism",
        np.stack((b[:, 0], b[:, 3], t[:, 3], b[:, 1], b[:, 2], t[:, 2]), axis=1),
        ~pinched & pair_v & ~pair_w,
        owners,
    )
    append(
        "prism",
        np.stack((b[:, 2], b[:, 1], t[:, 1], b[:, 3], b[:, 0], t[:, 0]), axis=1),
        ~pinched & pair_w & ~pair_v,
        owners,
    )
    half = (b[:, 0] == b[:, 1]) ^ (b[:, 2] == b[:, 3])
    irregular = half | (
        ~none & ~(pair_v & pair_w) & ~((pair_v ^ pair_w) & (np.sum(v, axis=1) == 2))
    )
    if np.any(irregular):
        raise ValueError("Quadrilateral front faces admit only paired side collapses.")
    return (
        {
            name: np.concatenate(values).reshape(-1, _CELL_ARITY[name]).astype(np.int64)
            for name, values in cell_rows.items()
        },
        {
            name: np.concatenate(values).astype(np.int64, copy=False)
            for name, values in cell_columns.items()
        },
    )


def _cell_triangles(
    cells: dict[str, np.ndarray], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulated cell faces with owning (kind, row) pairs."""
    triangles = []
    kinds = []
    owners = []
    for kind_index, name in enumerate(_VOLUME_KINDS):
        rows = cells[name]
        if not rows.size:
            continue
        for route in _FACE_ROUTES[name]:
            face = rows[:, route]
            if len(route) == 4:
                face = _canonical_quads(face)
                split = np.stack(
                    (face[:, (0, 1, 2)], face[:, (0, 2, 3)]), axis=1
                ).reshape(-1, 3)
                owner = np.repeat(np.arange(rows.shape[0]), 2)
            else:
                split = face
                owner = np.arange(rows.shape[0])
            triangles.append(split)
            owners.append(owner)
            kinds.append(np.full(owner.shape, kind_index))
    if not triangles:
        empty = np.empty((0,), dtype=np.int64)
        return np.empty((0, 3), dtype=np.int64), empty, empty
    return np.concatenate(triangles), np.concatenate(kinds), np.concatenate(owners)


def _cell_mesh(
    points: np.ndarray, cells: dict[str, np.ndarray], /
) -> tuple[CellMesh, np.ndarray]:
    used = np.unique(np.concatenate([rows.reshape(-1) for rows in cells.values()]))
    remap = np.full((points.shape[0],), -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    blocks = []
    cursor = 0
    for name in _VOLUME_KINDS:
        rows = cells[name]
        if not rows.size:
            continue
        blocks.append(
            CellBlock(
                _BLOCK_NAMES[name],
                name,
                remap[rows],
                global_ids=np.arange(cursor, cursor + rows.shape[0], dtype=np.int64),
            )
        )
        cursor += rows.shape[0]
    return CellMesh(points[used], tuple(blocks)), used


# ---------------------------------------------------------------- certification


@dataclass(frozen=True, slots=True)
class _Environment:
    """Fixed triangles the layers must not cross.

    Wall triangles index the leading wall vertices of the layer points (so shared
    wall vertices are recognized as welded); obstacle triangles index
    ``obstacle_points``. ``side`` marks non-grown wall triangles on which rim
    sheets may lie.
    """

    wall_triangles: np.ndarray
    side: np.ndarray
    obstacle_points: np.ndarray
    obstacle_triangles: np.ndarray


def _certify_warped_wall_contacts(
    points: np.ndarray,
    cells: dict[str, np.ndarray],
    environment: _Environment,
    bad: dict[str, np.ndarray],
    /,
) -> None:
    """Prove actual bilinear-face contacts against the fixed wall triangles."""
    if not environment.wall_triangles.size:
        return
    from ..geometry._global_embedding import _bilinear_quad_triangle_contact_is_declared

    triangles = environment.wall_triangles
    wall_corners = points[triangles]
    wall_bvh = prepare_bvh(
        np.min(wall_corners, axis=1), np.max(wall_corners, axis=1), dtype=jnp.float64
    )
    for name in _VOLUME_KINDS:
        rows = cells[name][~bad[name]]
        if not rows.size:
            continue
        for route in _FACE_ROUTES[name]:
            if len(route) != 4:
                continue
            faces = rows[:, route]
            corners = points[faces]
            sign, known = _orient3d(
                corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3]
            )
            faces = faces[(sign != 0) | ~known]
            if not faces.size:
                continue
            corners = points[faces]
            face_bvh = prepare_bvh(
                np.min(corners, axis=1), np.max(corners, axis=1), dtype=jnp.float64
            )
            for face_rows, wall_rows in bvh_overlap_pair_blocks(
                face_bvh, wall_bvh, include_touching=True
            ):
                for face_row, wall_row in zip(face_rows, wall_rows, strict=True):
                    if not _bilinear_quad_triangle_contact_is_declared(
                        corners[face_row],
                        faces[face_row],
                        wall_corners[wall_row],
                        triangles[wall_row],
                        sliding_side=bool(environment.side[wall_row]),
                    ):
                        raise ValueError(
                            "Exact nonplanar layer-face contact with the wall is unresolved: "
                            f"face {tuple(map(int, faces[face_row]))}, "
                            f"wall triangle {tuple(map(int, triangles[wall_row]))}."
                        )


def _certify_obstacle_cell_containment(
    points: np.ndarray,
    cells: dict[str, np.ndarray],
    mesh: CellMesh,
    environment: _Environment,
    bad: dict[str, np.ndarray],
    /,
) -> int:
    """Mark cell images containing obstacle vertices; refuse unresolved contacts."""
    if not environment.obstacle_triangles.size:
        return 0
    obstacle_corners = environment.obstacle_points[environment.obstacle_triangles]
    obstacle_bvh = prepare_bvh(
        np.min(obstacle_corners, axis=1),
        np.max(obstacle_corners, axis=1),
        dtype=jnp.float64,
    )
    volume_charts: dict[str, tuple[Any, ...]] | None = None
    obstacle_charts: tuple[Any, ...] | None = None
    geometry = None
    for name in _VOLUME_KINDS:
        valid_rows = np.flatnonzero(~bad[name])
        rows = cells[name][valid_rows]
        if not rows.size:
            continue
        for route in _FACE_ROUTES[name]:
            if len(route) != 4:
                continue
            corners = points[rows[:, route]]
            face_bvh = prepare_bvh(
                np.min(corners, axis=1), np.max(corners, axis=1), dtype=jnp.float64
            )
            for face_rows, obstacle_rows in bvh_overlap_pair_blocks(
                face_bvh, obstacle_bvh, include_touching=True
            ):
                if not face_rows.size:
                    continue
                candidate = corners[face_rows]
                sign, known = _orient3d(
                    candidate[:, 0], candidate[:, 1], candidate[:, 2], candidate[:, 3]
                )
                warped = (sign != 0) | ~known
                if not np.any(warped):
                    continue
                from ..discretization import CellGeometrySpec
                from ..geometry._embedding_cells import prepare_embedding_cells
                from ..geometry._global_embedding import (
                    _root_reference_cell,
                    _strict_image_separation,
                )
                from ..geometry._restricted_embedding import _stratum_trace

                if volume_charts is None:
                    geometry = CellGeometrySpec.affine(mesh)
                    prepared = prepare_embedding_cells(mesh, geometry)
                    volume_charts = {}
                    offset = 0
                    for block in mesh.blocks:
                        volume_charts[block.cell_kind] = prepared[
                            offset : offset + block.cell_count
                        ]
                        offset += block.cell_count
                    obstacle_mesh = CellMesh(
                        environment.obstacle_points,
                        (
                            CellBlock(
                                "obstacles", "triangle", environment.obstacle_triangles
                            ),
                        ),
                    )
                    obstacle_charts = prepare_embedding_cells(
                        obstacle_mesh, CellGeometrySpec.affine(obstacle_mesh)
                    )
                if obstacle_charts is None:
                    raise RuntimeError(
                        "Periodic boundary-layer obstacle witness requires source charts."
                    )
                for face_row, obstacle_row in zip(
                    face_rows[warped], obstacle_rows[warped], strict=True
                ):
                    chart = volume_charts[name][int(valid_rows[face_row])]
                    trace = _stratum_trace(
                        chart, tuple(chart.vertex_ids[index] for index in route)
                    )
                    facet = (
                        None
                        if trace is None
                        else _root_reference_cell(
                            "quadrilateral", trace, -1 - int(valid_rows[face_row])
                        )
                    )
                    if facet is None or not _strict_image_separation(
                        facet, obstacle_charts[int(obstacle_row)], {}
                    ):
                        raise ValueError(
                            "Obstacle contact with a nonplanar layer face is unresolved."
                        )
    from ..discretization import (
        CellGeometrySpec,
        CellLocationStatus,
        PreparedMappedCellLocator,
    )

    if geometry is None:
        geometry = CellGeometrySpec.affine(mesh)
    vertices = environment.obstacle_points[np.unique(environment.obstacle_triangles)]
    hit_count = 0
    vertex_bvh = prepare_bvh(vertices, vertices, dtype=jnp.float64)
    mesh_points = np.asarray(mesh.coordinates, dtype=np.float64)
    for block_index, block in enumerate(mesh.blocks):
        if np.all(bad[block.cell_kind]):
            continue
        corners = mesh_points[np.asarray(block.vertices, dtype=np.int64)]
        cell_bvh = prepare_bvh(
            np.min(corners, axis=1), np.max(corners, axis=1), dtype=jnp.float64
        )
        pairs = tuple(
            bvh_overlap_pair_blocks(cell_bvh, vertex_bvh, include_touching=True)
        )
        if not pairs:
            continue
        cell_rows = np.concatenate([pair[0] for pair in pairs])
        vertex_rows = np.concatenate([pair[1] for pair in pairs])
        keep = ~bad[block.cell_kind][cell_rows]
        cell_rows, vertex_rows = cell_rows[keep], vertex_rows[keep]
        if not cell_rows.size:
            continue
        if block.cell_kind == "pyramid":
            # The generic inverse owner cannot enclose the rational pyramid
            # chart at its apex. A planar base has an exact two-tetrahedron
            # image; do not apply this decomposition to a warped base.
            candidates = corners[cell_rows]
            sign, known = _orient3d(
                candidates[:, 0], candidates[:, 1], candidates[:, 2], candidates[:, 3]
            )
            if np.any((sign != 0) | ~known):
                raise ValueError(
                    "Obstacle containment in a warped pyramid is unresolved."
                )
            pair_count = cell_rows.shape[0]
            tets = np.concatenate(
                (candidates[:, [0, 1, 2, 4]], candidates[:, [0, 2, 3, 4]]), axis=0
            )
            query_points = vertices[vertex_rows]
            pts = np.concatenate((query_points, query_points), axis=0)
            a, b, c, d = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
            orientation = orient3d(
                np.stack((a, pts, a, a, a), axis=0),
                np.stack((b, b, pts, b, b), axis=0),
                np.stack((c, c, c, pts, c), axis=0),
                np.stack((d, d, d, d, pts), axis=0),
                mode=PredicateMode.EXACT,
            )
            if not bool(np.all(np.asarray(orientation.certain))):
                raise ArithmeticError(
                    "Exact PLC grid classification returned an uncertain orientation."
                )
            signs = np.asarray(orientation.signs, dtype=np.int8)
            orient_first = signs[0, :pair_count]
            faces_first = signs[1:, :pair_count]
            orient_second = signs[0, pair_count:]
            faces_second = signs[1:, pair_count:]
            in_first = (orient_first != 0) & np.all(
                (faces_first == 0) | (faces_first == orient_first[None, :]), axis=0
            )
            if np.any(orient_first == 0) or np.any(~in_first & (orient_second == 0)):
                raise ValueError(
                    "Tetrahedral source classification encountered a degenerate cell."
                )
            in_second = np.all(
                (faces_second == 0) | (faces_second == orient_second[None, :]), axis=0
            )
            contained = in_first | in_second
            if np.any(contained):
                bad[block.cell_kind][cell_rows[contained]] = True
                hit_count += int(np.count_nonzero(contained))
            continue
        mask = np.zeros((block.cell_count,), dtype=np.bool_)
        mask[cell_rows] = True
        locator = PreparedMappedCellLocator.from_cell_geometry(
            mesh, geometry, block_index
        )
        location = locator.locate(vertices[np.unique(vertex_rows)], cell_mask=mask)
        status = np.asarray(location.status)
        if np.any(
            ~np.isin(
                status, (int(CellLocationStatus.OUTSIDE), int(CellLocationStatus.LOCATED))
            )
        ):
            raise ValueError("Obstacle-to-layer cell-image containment is unresolved.")
        hits = np.asarray(location.candidate_cells, dtype=np.int64)
        hits = hits[hits >= 0]
        if hits.size:
            bad[block.cell_kind][hits] = True
            hit_count += hits.size
    return hit_count


def _certify_cells(
    points: np.ndarray,
    cells: dict[str, np.ndarray],
    accepted: list[dict[str, np.ndarray]],
    environment: _Environment,
    policy: BoundaryLayerPolicy,
    /,
) -> tuple[dict[str, np.ndarray], int, CellValidityCertificate | None]:
    """Invalid or intersecting new cells (per kind masks), certified hit count and
    the validity certificate of the new cells (``None`` without new cells)."""
    bad = {
        name: np.zeros((rows.shape[0],), dtype=np.bool_) for name, rows in cells.items()
    }
    if not any(rows.size for rows in cells.values()):
        return bad, 0, None
    mesh, _ = _cell_mesh(points, cells)
    certificate = certify_cell_geometry_validity(mesh, policy=policy.validity)
    status = np.asarray(certificate.status)
    cursor = 0
    for name in _VOLUME_KINDS:
        count = cells[name].shape[0]
        bad[name] |= status[cursor : cursor + count] != int(
            CellValidityStatus.CERTIFIED_VALID
        )
        cursor += count
    new_triangles, new_kinds, new_owners = _cell_triangles(cells)
    warped_triangles: list[np.ndarray] = []
    for name in _VOLUME_KINDS:
        rows = cells[name]
        if not rows.size:
            continue
        for route in _FACE_ROUTES[name]:
            if len(route) == 4:
                face = points[rows[:, route]]
                sign, known = _orient3d(face[:, 0], face[:, 1], face[:, 2], face[:, 3])
                warped_triangles.append(np.repeat((sign != 0) | ~known, 2))
            else:
                warped_triangles.append(np.zeros(rows.shape[0], dtype=np.bool_))
    warped_mask = (
        np.concatenate(warped_triangles)
        if warped_triangles
        else np.zeros(new_triangles.shape[0], dtype=np.bool_)
    )
    _certify_warped_wall_contacts(points, cells, environment, bad)
    old = [_cell_triangles(values)[0] for values in accepted]
    offset = points.shape[0]
    fixed = np.concatenate(
        (environment.wall_triangles, environment.obstacle_triangles + offset)
    )
    combined_points = np.concatenate((points, environment.obstacle_points))
    triangles = np.concatenate((new_triangles, *old, fixed))
    new_count = new_triangles.shape[0]
    fixed_start = triangles.shape[0] - fixed.shape[0]
    side = np.zeros((triangles.shape[0],), dtype=np.bool_)
    side[fixed_start : fixed_start + environment.side.size] = environment.side
    count = 0
    from .._meshcore._wave2_meshing import prism_certify_tri_collisions

    native_cert = (
        prism_certify_tri_collisions(
            combined_points,
            new_count,
            fixed_start,
            triangles.astype(np.int32),
            warped_mask.astype(np.uint8),
            side.astype(np.uint8),
        )
        if new_count > 0
        else (np.zeros((0,), dtype=np.bool_), 0)
    )
    if native_cert is not None:
        tri_bad, count = native_cert
        colliding_indices = np.flatnonzero(tri_bad)
        if colliding_indices.size:
            for kind_index, name in enumerate(_VOLUME_KINDS):
                selected = new_owners[
                    colliding_indices[new_kinds[colliding_indices] == kind_index]
                ]
                bad[name][selected] = True
    else:
        corners = combined_points[triangles]
        lower, upper = np.min(corners, axis=1), np.max(corners, axis=1)
        # Only pairs with a new triangle are tested, so fixed and accepted fans
        # (e.g. pole fans) never pair among themselves; pairs stream in bounded
        # blocks instead of being materialized at once.
        for first, second in bvh_overlap_pair_blocks(
            prepare_bvh(lower[:new_count], upper[:new_count], dtype=jnp.float64),
            prepare_bvh(lower, upper, dtype=jnp.float64),
            include_touching=True,
        ):
            keep = first < second
            first, second = first[keep], second[keep]
            if not first.size:
                continue
            hit, certain = _triangle_pairs_intersect(
                combined_points, triangles[first], triangles[second]
            )
            sheet = side[second]
            if np.any(sheet & hit):
                rows = np.flatnonzero(sheet & hit)
                plane = triangles[second[rows]]
                above = np.zeros((rows.size,), dtype=np.bool_)
                below = np.zeros((rows.size,), dtype=np.bool_)
                known_all = np.ones((rows.size,), dtype=np.bool_)
                for corner in range(3):
                    sign, known = _orient3d(
                        combined_points[plane[:, 0]],
                        combined_points[plane[:, 1]],
                        combined_points[plane[:, 2]],
                        combined_points[triangles[first[rows], corner]],
                    )
                    above |= sign > 0
                    below |= sign < 0
                    known_all &= known
                # Rim sheets slide on the adjacent surface: an intersection that does
                # not strictly straddle the surface plane is contact on it, not
                # penetration.
                hit[rows[known_all & ~(above & below)]] = False
            # The exact wall-plane and obstacle-chart owners decide these pairs;
            # the corner-diagonal proxy is not the image of a warped face.
            warped_fixed = warped_mask[first] & (second >= fixed_start)
            hit[warped_fixed] = False
            certain[warped_fixed] = True
            colliding = hit | ~certain
            count += int(np.count_nonzero(hit & certain))
            for index in (first[colliding], second[colliding]):
                index = index[index < new_count]
                for kind_index, name in enumerate(_VOLUME_KINDS):
                    selected = new_owners[index[new_kinds[index] == kind_index]]
                    bad[name][selected] = True
    count += _certify_obstacle_cell_containment(points, cells, mesh, environment, bad)
    return bad, count, certificate


# ---------------------------------------------------------------- merge template


def _merge_pairs(
    wall: _Wall,
    front: _Front,
    candidates: np.ndarray,
    medial: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Mutually paired opposing sector columns and their gap lengths."""
    sector_of_vertex = np.full((wall.points.shape[0],), -1, dtype=np.int64)
    sectors = np.flatnonzero(front.column_kind == _SECTOR)
    counts = np.bincount(front.column_vertex[sectors], minlength=wall.points.shape[0])
    sector_of_vertex[front.column_vertex[sectors]] = sectors
    vertices = np.flatnonzero(candidates)
    unpaired = vertices[counts[vertices] != 1]
    if unpaired.size:
        raise _failure(
            MeshingFailureCategory.CONTROL_CONFLICT,
            "MERGE pairs smooth single-column fronts only; colliding feature vertices remain.",
            unpaired,
            wall.points,
        )
    columns = sector_of_vertex[vertices]
    origin = wall.points[vertices]
    direction = front.column_direction[columns]
    probe = origin + 2.0 * medial[vertices][:, None] * direction
    candidate_points = wall.points[vertices]
    bvh = prepare_bvh(candidate_points, candidate_points, dtype=jnp.float64)
    proposal = np.asarray(
        bvh_nearest_items(bvh, jnp.asarray(probe), k=1).items, dtype=np.int64
    )[:, 0]
    if np.any((proposal < 0) | (proposal >= candidate_points.shape[0])):
        raise ValueError("Boundary-layer merge search did not propose a vertex.")
    delta = candidate_points[proposal] - probe
    radius = np.sqrt(binary64_dot(delta, delta))
    minimum = np.full((probe.shape[0],), np.inf, dtype=np.float64)
    nearest = np.full((probe.shape[0],), candidate_points.shape[0], dtype=np.int64)
    for rows, items in _nearby_pairs(bvh, probe, radius):
        delta = candidate_points[items] - probe[rows]
        squared = binary64_dot(delta, delta)
        previous = minimum[rows]
        np.minimum.at(minimum, rows, squared)
        nearest[rows[minimum[rows] < previous]] = candidate_points.shape[0]
        equal = squared == minimum[rows]
        np.minimum.at(nearest, rows[equal], items[equal])
    if np.any(nearest == candidate_points.shape[0]) or not np.all(np.isfinite(minimum)):
        raise ValueError("Boundary-layer merge search found no finite candidate.")
    partner = vertices[nearest]
    back = np.full((wall.points.shape[0],), -1, dtype=np.int64)
    back[vertices] = partner
    offset = wall.points[partner] - origin
    gap = np.sum(offset * direction, axis=1)
    lateral = binary64_norm(offset - gap[:, None] * direction)
    opposing = np.sum(
        direction * front.column_direction[sector_of_vertex[partner]], axis=1
    )
    valid = (
        (back[partner] == vertices)
        & (gap > 0.0)
        & (lateral <= 1.0e-6 * np.maximum(gap, 1.0e-300))
        & (opposing <= -1.0 + 1.0e-6)
    )
    if not np.all(valid):
        raise _failure(
            MeshingFailureCategory.CONTROL_CONFLICT,
            "MERGE requires mutually paired, antiparallel, aligned opposing columns.",
            vertices[~valid],
            wall.points,
        )
    grow_rows = np.flatnonzero(wall.grow)
    faces = wall.faces[grow_rows]
    lookup = {
        tuple(sorted(int(value) for value in row if value >= 0)): int(index)
        for index, row in zip(grow_rows, faces, strict=True)
    }
    for row in faces:
        members = row[row >= 0]
        if np.all(candidates[members]):
            image = tuple(sorted(int(back[value]) for value in members))
            if image not in lookup:
                raise _failure(
                    MeshingFailureCategory.CONTROL_CONFLICT,
                    "MERGE requires face-to-face paired opposing fronts.",
                    members,
                    wall.points,
                )
    gaps = np.full((wall.points.shape[0],), np.nan)
    gaps[vertices] = gap
    return back, gaps


# ---------------------------------------------------------------- growth driver


@dataclass(frozen=True, slots=True)
class _Resolution:
    columns: _Columns
    cells: list[dict[str, np.ndarray]]
    cell_columns: list[dict[str, np.ndarray]]
    points: np.ndarray
    detected: int
    iterations: int
    # Validity proofs of the accepted layers' cells, reused by assembly.
    validity: tuple[CellValidityCertificate, ...]


def _initial_columns(
    wall: _Wall,
    front: _Front,
    stretch: np.ndarray,
    limits: np.ndarray,
    medial: np.ndarray,
    curvature_limited: np.ndarray,
    control: BoundaryLayerControl,
    graph: Any,
    /,
) -> tuple[_Columns, int]:
    thicknesses = np.asarray(control.schedule.thicknesses, dtype=np.float64)
    levels = np.concatenate(([0.0], np.cumsum(thicknesses)))
    total = float(levels[-1])
    layers = thicknesses.size
    vertex_count = wall.points.shape[0]
    column_height = stretch * total
    ratio = np.full((vertex_count,), np.inf)
    np.minimum.at(ratio, front.column_vertex, limits / column_height)
    predicted = ratio < 1.0
    scale = np.ones((vertex_count,))
    count = np.full((vertex_count,), layers, dtype=np.int64)
    merged_top = np.full((front.column_vertex.size,), -1, dtype=np.int64)
    fraction = control.minimum_thickness_fraction
    match control.collision:
        case BoundaryLayerCollisionPolicy.FAIL:
            if np.any(predicted):
                raise _failure(
                    MeshingFailureCategory.CONTROL_CONFLICT,
                    "Boundary-layer fronts collide with other walls or themselves "
                    f"(minimum admissible scale {float(np.min(ratio)):.6g}).",
                    np.flatnonzero(predicted),
                    wall.points,
                )
        case BoundaryLayerCollisionPolicy.REDUCE_THICKNESS:
            scale = _smooth_scale(
                np.minimum(1.0, ratio), graph, control.smoothing_iterations
            )
            if np.any(scale[wall.wall_vertices] < fraction):
                raise _failure(
                    MeshingFailureCategory.CONTROL_CONFLICT,
                    "Thickness reduction below the minimum thickness fraction "
                    f"(required scale {float(np.min(scale[wall.wall_vertices])):.6g} < {fraction:.6g}).",
                    wall.wall_vertices[scale[wall.wall_vertices] < fraction],
                    wall.points,
                )
        case BoundaryLayerCollisionPolicy.TERMINATE_LOCALLY:
            allowed = np.sum(
                levels[None, 1:] <= ratio[:, None] * total * (1.0 + 1.0e-12), axis=1
            )
            count = _smooth_counts(np.minimum(count, allowed), graph)
            _require_first_layer(wall, count)
        case BoundaryLayerCollisionPolicy.MERGE:
            limited = predicted & curvature_limited
            if np.any(limited):
                raise _failure(
                    MeshingFailureCategory.CONTROL_CONFLICT,
                    "MERGE joins opposing fronts only; curvature-limited fronts collide.",
                    np.flatnonzero(limited),
                    wall.points,
                )
            if np.any(predicted):
                _merge_template(
                    wall,
                    front,
                    predicted,
                    medial,
                    stretch * total,
                    fraction,
                    scale,
                    merged_top,
                )
        case _:
            raise TypeError("collision must be BoundaryLayerCollisionPolicy.")
    return (
        _Columns(levels, stretch, scale, count, merged_top),
        int(np.count_nonzero(predicted)),
    )


def _merge_template(
    wall: Any,
    front: Any,
    predicted: Any,
    medial: Any,
    column_height: Any,
    fraction: Any,
    scale: Any,
    merged_top: Any,
) -> None:
    """Scale paired opposing columns to meet at their midpoint and share its vertex."""
    partner, gap = _merge_pairs(wall, front, predicted, medial)
    sectors = np.flatnonzero(front.column_kind == _SECTOR)
    column_of = np.full((wall.points.shape[0],), -1, dtype=np.int64)
    column_of[front.column_vertex[sectors]] = sectors
    vertices = np.flatnonzero(predicted)
    scale[vertices] = 0.5 * gap[vertices] / column_height[column_of[vertices]]
    if np.any(scale[vertices] < fraction):
        raise _failure(
            MeshingFailureCategory.CONTROL_CONFLICT,
            "Merged fronts compress layers below the minimum thickness fraction.",
            vertices[scale[vertices] < fraction],
            wall.points,
        )
    lower = vertices[vertices < partner[vertices]]
    merged_top[column_of[partner[lower]]] = column_of[lower]


def _grow_layers(
    wall: _Wall,
    front: _Front,
    columns: _Columns,
    environment: _Environment,
    control: BoundaryLayerControl,
    policy: BoundaryLayerPolicy,
    graph: Any,
    /,
    periodic_source: CellMesh | None = None,
) -> _Resolution:
    layers = columns.levels.size - 1
    base = wall.points.shape[0]
    detected = 0
    iterations = 0
    periodic_topology = (
        None if periodic_source is None else periodic_source.periodic_topology
    )
    if periodic_source is not None and periodic_topology is None:
        raise ValueError("Periodic layer growth requires the source periodic topology.")
    vertex_orbits = (
        None
        if periodic_topology is None
        else np.asarray(periodic_topology.vertex_representatives, dtype=np.int64)
    )
    while True:
        if vertex_orbits is not None:
            scale = np.full_like(columns.scale, np.inf)
            count = np.full_like(columns.count, layers)
            stretch = np.zeros_like(columns.stretch)
            np.minimum.at(scale, vertex_orbits, columns.scale)
            np.minimum.at(count, vertex_orbits, columns.count)
            np.maximum.at(stretch, front.column_orbits, columns.stretch)
            columns = _Columns(
                columns.levels,
                stretch[front.column_orbits],
                scale[vertex_orbits],
                count[vertex_orbits],
                columns.merged_top,
            )
        accepted: list[dict[str, np.ndarray]] = []
        accepted_columns: list[dict[str, np.ndarray]] = []
        accepted_validity: list[CellValidityCertificate] = []
        points = _positions(front, columns, wall.points)
        if periodic_source is not None and periodic_topology is not None:
            roots, shifts = _periodic_layer_vertices(
                periodic_source, front, columns, points.shape[0]
            )
            points[base:] = apply_periodic(
                periodic_topology.cell,
                points[roots[base:]],
                shifts[base:],
            )
        rows, arity, source_columns = _front_rows(front, columns)
        for layer in range(layers):
            cells, cell_columns = _layer_cells(
                rows,
                arity,
                _level_ids(front, columns, base, layer),
                _level_ids(front, columns, base, layer + 1),
                source_columns,
            )
            bad, hits, certificate = _certify_cells(
                points, cells, accepted, environment, policy
            )
            if any(np.any(mask) for mask in bad.values()):
                break
            accepted.append(cells)
            accepted_columns.append(cell_columns)
            if certificate is not None:
                accepted_validity.append(certificate)
        else:
            return _Resolution(
                columns,
                accepted,
                accepted_columns,
                points,
                detected,
                iterations,
                tuple(accepted_validity),
            )
        iterations += 1
        offending = np.unique(
            np.concatenate([cells[name][bad[name]].reshape(-1) for name in _VOLUME_KINDS])
        )
        column = (offending - base) % front.column_vertex.size
        vertices = np.unique(
            np.where(offending < base, offending, front.column_vertex[column])
        )
        vertices = vertices[np.isin(vertices, wall.wall_vertices)]
        match control.collision:
            case BoundaryLayerCollisionPolicy.TERMINATE_LOCALLY:
                count = columns.count.copy()
                count[vertices] = np.minimum(count[vertices], layer)
                count = _smooth_counts(count, graph)
                _require_first_layer(wall, count)
                if np.array_equal(count, columns.count):
                    raise _failure(
                        MeshingFailureCategory.CONTROL_CONFLICT,
                        "Local termination cannot remove another colliding layer.",
                        vertices,
                        wall.points,
                    )
                columns = _Columns(
                    columns.levels,
                    columns.stretch,
                    columns.scale,
                    count,
                    columns.merged_top,
                )
            case BoundaryLayerCollisionPolicy.REDUCE_THICKNESS:
                scale = columns.scale.copy()
                scale[vertices] = np.maximum(
                    scale[vertices] * policy.reduction_factor,
                    control.minimum_thickness_fraction,
                )
                scale = _smooth_scale(scale, graph, control.smoothing_iterations)
                if np.any(scale[wall.wall_vertices] < control.minimum_thickness_fraction):
                    raise _failure(
                        MeshingFailureCategory.CONTROL_CONFLICT,
                        "Certified collisions persist at the minimum thickness fraction.",
                        vertices,
                        wall.points,
                    )
                if np.array_equal(scale, columns.scale):
                    raise _failure(
                        MeshingFailureCategory.CONTROL_CONFLICT,
                        "Certified collisions persist without a representable thickness reduction.",
                        vertices,
                        wall.points,
                    )
                columns = _Columns(
                    columns.levels,
                    columns.stretch,
                    scale,
                    columns.count,
                    columns.merged_top,
                )
            case BoundaryLayerCollisionPolicy.FAIL | BoundaryLayerCollisionPolicy.MERGE:
                raise _failure(
                    MeshingFailureCategory.CONTROL_CONFLICT,
                    f"Layer {layer} cells intersect or are not certified valid "
                    f"({hits} certified intersections).",
                    vertices,
                    wall.points,
                )
            case _:
                raise TypeError("collision must be BoundaryLayerCollisionPolicy.")


def _require_first_layer(wall: _Wall, count: np.ndarray, /) -> None:
    """Local termination keeps at least the first layer at every wall vertex."""
    empty = wall.wall_vertices[count[wall.wall_vertices] < 1]
    if empty.size:
        raise _failure(
            MeshingFailureCategory.CONTROL_CONFLICT,
            "Local termination would remove the first layer; the first layer itself collides.",
            empty,
            wall.points,
        )


# ---------------------------------------------------------------- cap and pyramids


def _cap_faces(
    front: _Front, columns: _Columns, base: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, arity, source_columns = _front_rows(front, columns)
    layers = columns.levels.size - 1
    ids = _level_ids(front, columns, base, layers)
    top = np.where(rows >= 0, ids[np.maximum(rows, 0)], -1)
    faces = []
    face_columns = []
    for row, size, column in zip(top, arity, source_columns, strict=True):
        loop = [int(value) for value in row[:size]]
        distinct = []
        for value in loop:
            if not distinct or distinct[-1] != value:
                distinct.append(value)
        if len(distinct) > 1 and distinct[0] == distinct[-1]:
            distinct.pop()
        if len(distinct) >= 3:
            faces.append(distinct + [-1] * (4 - len(distinct)))
            face_columns.append(int(column))
    cap = np.asarray(faces, dtype=np.int64).reshape(-1, 4)
    cap_columns = np.asarray(face_columns, dtype=np.int64)
    keys = np.sort(np.where(cap >= 0, cap, np.iinfo(np.int64).max), axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    single = counts[inverse.reshape(-1)] == 1
    cap = cap[single]
    cap_columns = cap_columns[single]
    return cap, np.where(cap[:, 3] < 0, 3, 4), cap_columns


def _cap_pyramids(
    points: np.ndarray,
    cap: np.ndarray,
    arity: np.ndarray,
    accepted: list[dict[str, np.ndarray]],
    environment: _Environment,
    policy: BoundaryLayerPolicy,
    /,
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    tuple[CellValidityCertificate, ...],
]:
    quads = cap[arity == 4]
    empty = {
        name: np.empty((0, _CELL_ARITY[name]), dtype=np.int64) for name in _VOLUME_KINDS
    }
    if not quads.size:
        return points, empty, cap, arity, ()
    corners = points[quads]
    normal, _ = _newell_normals(points, quads, np.full((quads.shape[0],), 4))
    edge = binary64_norm(corners - np.roll(corners, -1, axis=1))
    height = 0.5 * np.mean(edge, axis=1)
    centroid = np.mean(corners, axis=1)
    apex_ids = points.shape[0] + np.arange(quads.shape[0])
    while True:
        apex = centroid + height[:, None] * normal
        candidate = np.concatenate((points, apex))
        # The cap quad faces away from the layer; the pyramid base must face its apex.
        pyramids = np.concatenate((quads[:, (0, 1, 2, 3)], apex_ids[:, None]), axis=1)
        cells = dict(empty)
        cells["pyramid"] = pyramids
        bad, _, certificate = _certify_cells(
            candidate, cells, accepted, environment, policy
        )
        if not np.any(bad["pyramid"]):
            sides = np.concatenate(
                [
                    np.stack((quads[:, i], quads[:, (i + 1) % 4], apex_ids), axis=1)
                    for i in range(4)
                ]
            )
            triangles = cap[arity == 3]
            faces = np.concatenate(
                (
                    np.pad(triangles[:, :3], ((0, 0), (0, 1)), constant_values=-1),
                    np.pad(sides, ((0, 0), (0, 1)), constant_values=-1),
                )
            )
            return (
                candidate,
                cells,
                faces,
                np.full((faces.shape[0],), 3),
                () if certificate is None else (certificate,),
            )
        reduced = np.where(bad["pyramid"], 0.5 * height, height)
        if np.any(bad["pyramid"] & ((reduced == height) | (reduced == 0.0))):
            raise _failure(
                MeshingFailureCategory.CONTROL_CONFLICT,
                "Transition pyramids cannot resolve collisions with a smaller positive height.",
                quads[bad["pyramid"]].reshape(-1),
                points,
            )
        height = reduced


# ---------------------------------------------------------------- evidence


def _measured_thicknesses(
    wall: _Wall, front: _Front, columns: _Columns, points: np.ndarray, /
) -> Any:
    layers = columns.levels.size - 1
    grow_triangles, _ = _split_polygons(wall.faces[wall.grow], wall.arity[wall.grow])
    total = front.column_vertex.size
    level_points = points[wall.points.shape[0] :].reshape(layers, total, 3)
    distance = _nearest_distances(
        wall.points[grow_triangles], level_points.reshape(-1, 3)
    ).reshape(layers, total)
    distance = np.concatenate((np.zeros((1, total)), distance))
    carried = (
        np.arange(1, layers + 1)[:, None] <= columns.count[front.column_vertex][None, :]
    )
    active = np.any(carried, axis=1)
    increments = np.diff(distance, axis=0)
    deviation = np.abs(
        distance[1:]
        - columns.levels[1:, None] * columns.scale[front.column_vertex][None, :]
    )
    mean = np.full((layers,), np.nan)
    minimum = np.full((layers,), np.nan)
    maximum = np.full((layers,), np.nan)
    level_deviation = np.full((layers,), np.nan)
    for layer in range(layers):
        if active[layer]:
            values = increments[layer, carried[layer]]
            mean[layer] = binary64_sum(values, axis=0) / values.size
            minimum[layer] = np.min(values)
            maximum[layer] = np.max(values)
            level_deviation[layer] = np.max(deviation[layer, carried[layer]])
    return mean, minimum, maximum, level_deviation, active


# ---------------------------------------------------------------- entry points


def _reprove_retained_front(
    retained: BoundaryLayerMesh,
    source_wall: CellMesh,
    control: BoundaryLayerControl,
    policy: BoundaryLayerPolicy,
    wall_association: GeometryAssociation | None,
    /,
) -> tuple[_Wall, _Front, _Directions, _NativeColumns | None]:
    """Reprove source binding and front ancestry, without accepting the layers.

    This is only the front portion of retained-state reproof.  In particular,
    it does not establish cell geometry, cap conformity or collision freedom.
    Callers must prove those properties against the retained output separately.
    """
    from ..geometry._mesh_certificates import _same_tree_content

    if not isinstance(retained, BoundaryLayerMesh):
        raise TypeError("retained must be a BoundaryLayerMesh.")
    if (
        not isinstance(source_wall, CellMesh)
        or not isinstance(control, BoundaryLayerControl)
        or not isinstance(policy, BoundaryLayerPolicy)
    ):
        raise TypeError(
            "Retained layers require their original wall, control and policy."
        )
    if not bool(eqx.tree_equal(retained.source_wall, source_wall)):
        raise ValueError("Retained layers do not bind the actual source wall.")
    if not _same_tree_content(retained.wall_association, wall_association):
        raise ValueError("Retained layers do not bind the actual wall association.")
    if (
        retained.control_id != control.control_id
        or retained.policy_id != policy.policy_id
    ):
        raise ValueError("Retained layers do not bind the supplied control and policy.")
    if control.route is not BoundaryLayerRoute.ADVANCING:
        raise ValueError("Retained boundary layers require an ADVANCING control.")
    if source_wall.topological_dimension != 2 or source_wall.ambient_dimension != 3:
        raise ValueError("Boundary-layer walls are surfaces in three dimensions.")
    scope = control.wall_scope
    cells = source_wall.entity_set(2)
    if (
        scope.entity_kind is not MeshingEntityKind.MESH
        or scope.source_id != source_wall.mesh_id
        or scope.source_revision != source_wall.numeric_version
        or scope.entity_set_id != cells.entity_set_id
    ):
        raise ValueError("control.wall_scope must bind the actual source wall cells.")
    identifiers = np.sort(np.asarray(cells.entity_ids, dtype=np.int64))
    selected = np.asarray(scope.entity_ids, dtype=np.int64)
    if np.setdiff1d(selected, identifiers).size:
        raise ValueError("control.wall_scope selects cells absent from the source wall.")
    faces, arity = _mesh_faces(source_wall)
    grow = np.isin(identifiers, selected)
    if not np.any(grow):
        raise ValueError("Boundary layers require at least one wall face.")
    wall = _analyze_wall(
        np.asarray(source_wall.coordinates, dtype=np.float64),
        faces,
        arity,
        grow,
        control.feature_angle,
    )
    split = _split_ridges(wall, control.corner)
    sectors = _sectors(wall, split)
    rotations = None
    if source_wall.periodic_topology is not None:
        sectors, rotations = _periodic_sectors(
            source_wall, wall, sectors, split, control.feature_angle
        )
    obstacle_triangles = (
        np.empty((0, 3), dtype=np.int64)
        if retained.obstacles is None
        else _split_polygons(*_mesh_faces(retained.obstacles))[0]
    )
    native = (
        _native_columns(
            wall,
            sectors,
            control,
            None
            if retained.source_frames is None
            else np.asarray(retained.source_frames, dtype=np.float64),
        )
        if _native_route(wall, split, source_wall, obstacle_triangles, control)
        else None
    )
    if native is not None:
        directions = native.directions
    else:
        directions = _sector_directions(wall, sectors, control)
        if rotations is not None:
            directions = _synchronize_periodic_directions(
                wall, directions, sectors, rotations
            )
    front = _build_front(
        wall, sectors, split, directions, control, source_wall, wall_association
    )
    for name in front.ancestry.__dataclass_fields__:
        if name == "column_ids_by_front_vertex":
            continue
        actual = getattr(retained, name)
        expected = getattr(front.ancestry, name)
        if isinstance(expected, np.ndarray):
            equal = np.array_equal(np.asarray(actual), expected)
        else:
            equal = actual == expected
        if not equal:
            raise ValueError(f"Retained layer front ancestry differs in {name}.")
    return wall, front, directions, native


def _reprove_retained_cell_intersections(
    retained: BoundaryLayerMesh,
    wall: _Wall,
    policy: BoundaryLayerPolicy,
    obstacles: CellMesh | None,
    /,
) -> CellValidityCertificate:
    """Recheck retained cell validity and the advancing-front intersection tests.

    This does not prove that the retained topology is the prescribed front
    complex, or that its cap and physical controls are correct.
    """
    if obstacles is not None and (
        not isinstance(obstacles, CellMesh)
        or obstacles.topological_dimension != 2
        or obstacles.ambient_dimension != 3
    ):
        raise ValueError("Obstacles must be surfaces in three dimensions.")
    points = np.asarray(retained.mesh.coordinates, dtype=np.float64)
    wall_map = np.asarray(retained.wall_vertices, dtype=np.int64).copy()
    missing = np.flatnonzero(wall_map < 0)
    wall_map[missing] = points.shape[0] + np.arange(missing.size)
    points = np.concatenate((points, wall.points[missing]))
    triangles, _ = _split_polygons(wall.faces, wall.arity)
    grown = np.concatenate(
        (wall.grow[wall.arity == 3], np.repeat(wall.grow[wall.arity == 4], 2))
    )
    if obstacles is None:
        obstacle_points = np.empty((0, 3), dtype=np.float64)
        obstacle_triangles = np.empty((0, 3), dtype=np.int64)
    else:
        obstacle_faces, obstacle_arity = _mesh_faces(obstacles)
        obstacle_points = np.asarray(obstacles.coordinates, dtype=np.float64)
        obstacle_triangles, _ = _split_polygons(obstacle_faces, obstacle_arity)
    environment = _Environment(
        wall_map[triangles], ~grown, obstacle_points, obstacle_triangles
    )
    indices = np.asarray(retained.layer_index, dtype=np.int64)
    layer_count = len(retained.evidence.requested_thicknesses)
    if np.any(indices < 0) or np.any(indices > layer_count):
        raise ValueError("Retained layer cell indices are outside the schedule.")
    groups: list[dict[str, list[np.ndarray]]] = [
        {name: [] for name in _VOLUME_KINDS} for _ in range(layer_count + 1)
    ]
    cursor = 0
    for block in retained.mesh.blocks:
        if block.cell_kind not in _VOLUME_KINDS:
            raise ValueError("Retained boundary layers contain an unsupported cell kind.")
        rows = np.asarray(block.vertices, dtype=np.int64)
        block_indices = indices[cursor : cursor + block.cell_count]
        cursor += block.cell_count
        for level in range(layer_count + 1):
            groups[level][block.cell_kind].append(rows[block_indices == level])
    if groups[-1]["pyramid"] and not policy.simplex_cap:
        if any(rows.size for rows in groups[-1]["pyramid"]):
            raise ValueError("Retained transition pyramids require simplex_cap.")
    if any(
        rows.size
        for name in _VOLUME_KINDS
        if name != "pyramid"
        for rows in groups[-1][name]
    ):
        raise ValueError("Only cap transition pyramids may follow the layer schedule.")
    accepted: list[dict[str, np.ndarray]] = []
    for group in groups:
        layer = {
            name: (
                np.concatenate(group[name])
                if group[name]
                else np.empty((0, _CELL_ARITY[name]), dtype=np.int64)
            )
            for name in _VOLUME_KINDS
        }
        bad, _, _ = _certify_cells(points, layer, accepted, environment, policy)
        if any(np.any(mask) for mask in bad.values()):
            raise ValueError("Retained boundary-layer cells are invalid or intersect.")
        accepted.append(layer)
    certificate = certify_cell_geometry_validity(retained.mesh, policy=policy.validity)
    if np.any(np.asarray(certificate.status) != int(CellValidityStatus.CERTIFIED_VALID)):
        raise ValueError("Retained boundary-layer cells are not certified valid.")
    return certificate


def _reprove_advancing_parameters(
    wall: _Wall,
    front: _Front,
    columns: _Columns,
    stretch: np.ndarray,
    obstacles: CellMesh | None,
    source_wall: CellMesh,
    control: BoundaryLayerControl,
    policy_: BoundaryLayerPolicy,
    /,
) -> None:
    """Check advancing-front column parameters against the collision policy."""
    thicknesses = np.asarray(control.schedule.thicknesses, dtype=np.float64)
    scale = columns.scale
    count = columns.count
    obstacle_points = (
        np.empty((0, 3), dtype=np.float64)
        if obstacles is None
        else np.asarray(obstacles.coordinates, dtype=np.float64)
    )
    if obstacles is None:
        obstacle_triangles = np.empty((0, 3), dtype=np.int64)
    else:
        obstacle_faces, obstacle_arity = _mesh_faces(obstacles)
        obstacle_triangles, _ = _split_polygons(obstacle_faces, obstacle_arity)
    limits, curvature_limited, medial = _column_limits(
        wall, front, stretch, obstacle_points[obstacle_triangles], control, policy_
    )
    initial, _ = _initial_columns(
        wall,
        front,
        stretch,
        limits,
        medial,
        curvature_limited,
        control,
        _vertex_graph(wall),
    )
    if np.any(scale[wall.wall_vertices] < control.minimum_thickness_fraction):
        raise ValueError("Retained column scale violates the physical thickness floor.")
    if source_wall.periodic_topology is not None:
        orbits = np.asarray(
            source_wall.periodic_topology.vertex_representatives, dtype=np.int64
        )
        initial_scale = np.full_like(initial.scale, np.inf)
        initial_count = np.full_like(initial.count, thicknesses.size)
        np.minimum.at(initial_scale, orbits, initial.scale)
        np.minimum.at(initial_count, orbits, initial.count)
        initial = replace(
            initial, scale=initial_scale[orbits], count=initial_count[orbits]
        )
        if not np.array_equal(scale, scale[orbits]) or not np.array_equal(
            count, count[orbits]
        ):
            raise ValueError("Retained periodic column parameters are not synchronized.")
    if control.collision is BoundaryLayerCollisionPolicy.REDUCE_THICKNESS:
        valid_parameters = (
            np.all(scale <= initial.scale)
            and np.array_equal(count, initial.count)
            and np.array_equal(columns.merged_top, initial.merged_top)
        )
    elif control.collision is BoundaryLayerCollisionPolicy.TERMINATE_LOCALLY:
        valid_parameters = (
            np.array_equal(scale, initial.scale)
            and np.all(count <= initial.count)
            and np.array_equal(count, _smooth_counts(count.copy(), _vertex_graph(wall)))
            and np.array_equal(columns.merged_top, initial.merged_top)
        )
    else:
        valid_parameters = (
            np.array_equal(scale, initial.scale)
            and np.array_equal(count, initial.count)
            and np.array_equal(columns.merged_top, initial.merged_top)
        )
    if not valid_parameters:
        raise ValueError("Retained column parameters violate the collision policy.")


def _reprove_retained_layer_carriers(
    retained: BoundaryLayerMesh,
    source_wall: CellMesh,
    wall: _Wall,
    front: _Front,
    columns: _Columns,
    thicknesses: np.ndarray,
    native: _NativeColumns | None,
    policy_: BoundaryLayerPolicy,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Rebuild prescribed cell and cap incidence and prove the archived coordinates and ordered ownership."""
    base = wall.points.shape[0]
    rows, arity, source_rows = _front_rows(front, columns)
    by_level = []
    owners = []
    for level in range(thicknesses.size):
        cells, cell_owners = _layer_cells(
            rows,
            arity,
            _level_ids(front, columns, base, level),
            _level_ids(front, columns, base, level + 1),
            source_rows,
        )
        by_level.append(cells)
        owners.append(cell_owners)
    cap, cap_arity, cap_columns = _cap_faces(front, columns, base)
    quads = (
        cap[cap_arity == 4] if policy_.simplex_cap else np.empty((0, 4), dtype=np.int64)
    )
    pyramid_columns = (
        cap_columns[cap_arity == 4]
        if policy_.simplex_cap
        else np.empty((0,), dtype=np.int64)
    )
    point_count = base + thicknesses.size * front.column_vertex.size
    apex_ids = point_count + np.arange(quads.shape[0], dtype=np.int64)
    pyramids = {
        name: np.empty((0, _CELL_ARITY[name]), dtype=np.int64) for name in _VOLUME_KINDS
    }
    pyramids["pyramid"] = np.column_stack((quads, apex_ids))
    cells = {
        name: np.concatenate([level[name] for level in by_level] + [pyramids[name]])
        for name in _VOLUME_KINDS
    }
    expected_layers = np.concatenate(
        [
            np.concatenate(
                [
                    np.full(level[name].shape[0], i, dtype=np.int64)
                    for i, level in enumerate(by_level)
                ]
                + [np.full(pyramids[name].shape[0], thicknesses.size, dtype=np.int64)]
            )
            for name in _VOLUME_KINDS
        ]
    )
    expected_owners = np.concatenate(
        [
            np.concatenate(
                [front.ancestry.front_row_ids[level[name]] for level in owners]
                + [
                    front.ancestry.front_row_ids[pyramid_columns]
                    if name == "pyramid"
                    else np.empty((0,), dtype=np.int64)
                ]
            )
            for name in _VOLUME_KINDS
        ]
    )
    if not np.array_equal(
        expected_layers, np.asarray(retained.layer_index)
    ) or not np.array_equal(expected_owners, np.asarray(retained.column_index)):
        raise ValueError(
            "Retained cells do not have the prescribed front and layer ownership."
        )
    used = np.unique(np.concatenate([value.reshape(-1) for value in cells.values()]))
    actual_points = np.asarray(retained.mesh.coordinates, dtype=np.float64)
    if used.size != actual_points.shape[0]:
        raise ValueError("Retained layer vertex bank does not match its front complex.")
    points = np.concatenate(
        (
            wall.points,
            np.asarray(retained.column_level_coordinates, dtype=np.float64).reshape(
                -1, 3
            ),
            np.zeros((quads.shape[0], 3), dtype=np.float64),
        )
    )
    ordinary_mask = used < point_count
    if not np.array_equal(points[used[ordinary_mask]], actual_points[ordinary_mask]):
        raise ValueError(
            "Retained mesh vertices differ from their actual column coordinates."
        )
    points[used[~ordinary_mask]] = actual_points[~ordinary_mask]
    expected_points = (
        _positions(front, columns, wall.points)
        if native is None
        else np.array(native.points, dtype=np.float64)
    )
    periodic_vertices = None
    if source_wall.periodic_topology is not None:
        roots, shifts = _periodic_layer_vertices(
            source_wall, front, columns, points.shape[0]
        )
        expected_points[base:] = apply_periodic(
            source_wall.periodic_topology.cell,
            expected_points[roots[base:point_count]],
            shifts[base:point_count],
        )
        periodic_vertices = (roots, shifts)
    if not np.array_equal(points[:point_count], expected_points):
        raise ValueError(
            "Retained column coordinates differ from the prescribed schedule."
        )
    if quads.size:
        corners = points[quads]
        normals, _ = _newell_normals(points, quads, np.full(quads.shape[0], 4))
        heights = 0.5 * np.mean(
            binary64_norm(corners - np.roll(corners, -1, axis=1)), axis=1
        )
        centroids = np.mean(corners, axis=1)
        for index, apex in enumerate(points[apex_ids]):
            height = heights[index]
            while height > 0.0 and not np.array_equal(
                apex, centroids[index] + height * normals[index]
            ):
                next_height = 0.5 * height
                if (
                    next_height == height
                    or binary64_norm(apex - centroids[index]) > height * 2.0
                ):
                    break
                height = next_height
            if height == 0.0 or not np.array_equal(
                apex, centroids[index] + height * normals[index]
            ):
                raise ValueError("Retained cap apex is not a valid transition point.")
    expected_mesh, _ = _cell_mesh(points, cells)
    if periodic_vertices is not None:
        expected_mesh = _bind_layer_periodic_mesh(
            source_wall, expected_mesh, used, *periodic_vertices
        )
    if not bool(eqx.tree_equal(retained.mesh, expected_mesh)):
        raise ValueError("Retained layer cells differ from the prescribed front complex.")
    remap = np.full(points.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    if not np.array_equal(np.asarray(retained.wall_vertices), remap[:base]):
        raise ValueError("Retained wall vertex rows differ from the source complex.")
    if quads.size:
        sides = np.concatenate(
            [
                np.stack((quads[:, i], quads[:, (i + 1) % 4], apex_ids), axis=1)
                for i in range(4)
            ]
        )
        triangles = cap[cap_arity == 3]
        cap = np.concatenate(
            (triangles, np.pad(sides, ((0, 0), (0, 1)), constant_values=-1))
        )
        cap_arity = np.full(cap.shape[0], 3)
    expected_cap, cap_vertices = _cap_mesh(points, cap, cap_arity)
    if expected_cap is not None and periodic_vertices is not None:
        expected_cap = _bind_layer_periodic_mesh(
            source_wall, expected_cap, cap_vertices, *periodic_vertices
        )
    if not bool(eqx.tree_equal(retained.cap, expected_cap)) or not np.array_equal(
        np.asarray(retained.cap_vertices), remap[cap_vertices]
    ):
        raise ValueError("Retained cap is not the prescribed layer boundary.")
    return points, used, pyramid_columns, base, point_count


def _reprove_retained_layer_measurements(
    retained: BoundaryLayerMesh,
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    control: BoundaryLayerControl,
    wall: _Wall,
    front: _Front,
    directions: _Directions,
    columns: _Columns,
    points: np.ndarray,
    used: np.ndarray,
    pyramid_columns: np.ndarray,
    base: int,
    point_count: int,
    thicknesses: np.ndarray,
    count: np.ndarray,
    scale: np.ndarray,
    realized_stretch: np.ndarray,
    /,
) -> BoundaryLayerEvidence:
    """Reprove source ancestry and the stored physical thickness, growth and final evidence."""
    ancestry = _output_vertex_ancestry(
        source_wall, wall_association, front, columns, used, pyramid_columns
    )
    for name, expected in zip(
        (
            "vertex_source_vertex_ids",
            "vertex_source_entity_ids",
            "vertex_column_ids",
            "vertex_source_occurrence_paths",
            "vertex_column_parent_offsets",
            "vertex_column_parent_ids",
            "vertex_column_parent_weights",
        ),
        ancestry,
        strict=True,
    ):
        actual = getattr(retained, name)
        if not (
            np.array_equal(np.asarray(actual), expected)
            if isinstance(expected, np.ndarray)
            else actual == expected
        ):
            raise ValueError(f"Retained vertex ancestry differs in {name}.")
    mean, minimum, maximum, deviation, active = _measured_thicknesses(
        wall, front, columns, points[:point_count]
    )
    evidence = retained.evidence
    for name, expected in (
        ("achieved_thicknesses", mean),
        ("minimum_thicknesses", minimum),
        ("maximum_thicknesses", maximum),
        ("maximum_level_deviations", deviation),
        ("layer_active", active),
        ("achieved_growth_rates", mean[1:] / mean[:-1]),
    ):
        if not np.array_equal(
            np.asarray(getattr(evidence, name)), expected, equal_nan=True
        ):
            raise ValueError(f"Retained layer evidence differs in {name}.")
    if evidence.requested_thicknesses != tuple(control.schedule.thicknesses):
        raise ValueError("Retained requested thicknesses differ from the control.")
    wall_triangles, _ = _split_polygons(wall.faces[wall.grow], wall.arity[wall.grow])
    level_points = points[base:point_count].reshape(thicknesses.size, -1, 3)
    distances = _nearest_distances(
        wall.points[wall_triangles], level_points.reshape(-1, 3)
    ).reshape(thicknesses.size, -1)
    increments = np.diff(
        np.concatenate((np.zeros((1, distances.shape[1])), distances)), axis=0
    )
    carried = np.arange(1, thicknesses.size + 1)[:, None] <= count[front.column_vertex]
    minimum_required = thicknesses[:, None] * control.minimum_thickness_fraction
    if np.any((increments < minimum_required) & carried):
        raise ValueError("Retained column wall thickness violates the control.")
    final_fields = {
        "column_count": front.column_vertex.size,
        "fan_column_count": front.fan_column_count,
        "corner_patch_count": front.corner_patch_count,
        "convex_ridge_count": np.count_nonzero(wall.convex),
        "concave_ridge_count": np.count_nonzero(wall.concave),
        "rim_vertex_count": np.count_nonzero(wall.rim_vertex),
        "minimum_visibility": float(np.min(directions.visibility)),
        "maximum_stretch": float(np.max(realized_stretch)),
        "collision_policy": control.collision,
        "reduced_vertex_count": np.count_nonzero(scale[wall.wall_vertices] < 1.0),
        "terminated_vertex_count": np.count_nonzero(
            count[wall.wall_vertices] < thicknesses.size
        ),
        "merged_vertex_count": 2 * np.count_nonzero(columns.merged_top >= 0),
        "minimum_scale": float(np.min(scale[wall.wall_vertices])),
        "cell_counts": tuple(
            (block.cell_kind, block.cell_count) for block in retained.mesh.blocks
        ),
    }
    for name, expected in final_fields.items():
        if getattr(evidence, name) != expected:
            raise ValueError(f"Retained final-state evidence differs in {name}.")
    if control.growth_rate_bounds is not None:
        lower, upper = control.growth_rate_bounds
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = increments[1:] / increments[:-1]
        active_pairs = carried[1:] & carried[:-1]
        if np.any(
            ((growth < lower) | (growth > upper) | ~np.isfinite(growth)) & active_pairs
        ):
            raise ValueError("Retained physical column growth violates the control.")
    return evidence


def _reprove_retained_boundary_layers(
    retained: BoundaryLayerMesh,
    source_wall: CellMesh,
    control: BoundaryLayerControl,
    /,
    *,
    obstacles: CellMesh | None = None,
    wall_association: GeometryAssociation | None = None,
    policy: BoundaryLayerPolicy | None = None,
) -> BoundaryLayerMesh:
    """Reprove retained cells against their actual source; never grow replacement layers."""
    policy_ = BoundaryLayerPolicy() if policy is None else policy
    if not bool(eqx.tree_equal(retained.obstacles, obstacles)):
        raise ValueError("Retained layers do not bind the actual obstacles.")
    wall, front, directions, native = _reprove_retained_front(
        retained, source_wall, control, policy_, wall_association
    )
    thicknesses = np.asarray(control.schedule.thicknesses, dtype=np.float64)
    levels = np.concatenate(([0.0], np.cumsum(thicknesses)))
    count = np.asarray(retained.column_layer_count, dtype=np.int64)
    scale = np.asarray(retained.column_scale, dtype=np.float64)
    # The column stretch is stored evidence: the generator's acceptance
    # (``stretch <= maximum_corner_stretch``, periodic orbit synchronization) is
    # decided exactly on the stored array, never on a float re-derivation of the
    # probe, which depends on the host's floating-point kernels.
    realized_stretch = np.asarray(retained.column_stretch, dtype=np.float64)
    if realized_stretch.shape != front.column_vertex.shape:
        raise ValueError("Retained column stretch does not match the source front.")
    if np.any(realized_stretch > control.maximum_corner_stretch):
        raise ValueError("Retained layer front exceeds maximum_corner_stretch.")
    if source_wall.periodic_topology is None:
        # The generator's collision predictor read exactly this stretch.
        stretch = realized_stretch
    else:
        synchronized = np.zeros_like(realized_stretch)
        np.maximum.at(synchronized, front.column_orbits, realized_stretch)
        if not np.array_equal(realized_stretch, synchronized[front.column_orbits]):
            raise ValueError("Retained periodic column stretch is not synchronized.")
        # The generator's collision predictor read the unsynchronized probe,
        # which the archive does not store; only the predictor consumes it.
        stretch = _probe_stretch(wall, front)
    columns = _Columns(
        levels,
        realized_stretch,
        scale,
        count,
        np.asarray(retained.column_merged_top, dtype=np.int64),
    )
    if native is None:
        _reprove_advancing_parameters(
            wall, front, columns, stretch, obstacles, source_wall, control, policy_
        )
    elif not (
        np.array_equal(realized_stretch, native.columns.stretch)
        and np.array_equal(scale, native.columns.scale)
        and np.array_equal(count, native.columns.count)
        and np.array_equal(columns.merged_top, native.columns.merged_top)
    ):
        raise ValueError("Retained columns differ from the certified native columns.")
    points, used, pyramid_columns, base, point_count = _reprove_retained_layer_carriers(
        retained, source_wall, wall, front, columns, thicknesses, native, policy_
    )
    evidence = _reprove_retained_layer_measurements(
        retained,
        source_wall,
        wall_association,
        control,
        wall,
        front,
        directions,
        columns,
        points,
        used,
        pyramid_columns,
        base,
        point_count,
        thicknesses,
        count,
        scale,
        realized_stretch,
    )
    certificate = _reprove_retained_cell_intersections(retained, wall, policy_, obstacles)
    if evidence.certified_valid_count != certificate.certified_valid_count:
        raise ValueError("Retained validity evidence differs from the actual cells.")
    if not bool(eqx.tree_equal(retained.validity, certificate)):
        raise ValueError(
            "Retained validity certificate differs from the independently computed proof."
        )
    from ..discretization import CellGeometrySpec
    from ..geometry._global_embedding import certify_global_embedding

    embedding = certify_global_embedding(
        retained.mesh, CellGeometrySpec.affine(retained.mesh), certificate
    )
    if embedding.status != "certified":
        raise ValueError("Retained layer cells lack a global embedding proof.")
    return retained


def _native_route(
    wall: _Wall,
    split: np.ndarray,
    source_wall: CellMesh,
    obstacle_triangles: np.ndarray,
    control: BoundaryLayerControl,
    /,
) -> bool:
    """Whether ``phx_mc_prism_layers`` realizes the request.

    The native route takes a closed, fully grown triangle wall with one column
    per vertex (no split ridge: SMOOTH, REJECT without features, or FAN
    without convex ridges), no obstacles, no periodic topology and a FAIL or
    REDUCE_THICKNESS collision policy. Rims, quadrilateral faces, split
    columns with fans and corner patches, obstacles, periodic walls, local
    termination and merging stay on the advancing-front route.
    """
    return bool(
        control.collision
        in (
            BoundaryLayerCollisionPolicy.FAIL,
            BoundaryLayerCollisionPolicy.REDUCE_THICKNESS,
        )
        and source_wall.periodic_topology is None
        and not obstacle_triangles.size
        and not np.any(split)
        and np.all(wall.grow)
        and np.all(wall.arity == 3)
        and np.all(wall.interior)
        and wall.wall_vertices.size == wall.points.shape[0]
    )


@dataclass(frozen=True, slots=True)
class _NativeColumns:
    """Certified columns of ``phx_mc_prism_layers`` in front layout."""

    points: np.ndarray
    columns: _Columns
    directions: _Directions
    iterations: int
    detected: int


def _native_columns(
    wall: _Wall,
    sectors: _Sectors,
    control: BoundaryLayerControl,
    source_frames: np.ndarray | None,
    /,
) -> _NativeColumns:
    """Grow and certify one column per wall vertex natively.

    Level ``k`` of vertex ``v`` is row ``k n + v`` (level 0 the wall bitwise),
    the front layout of one sector column per vertex. The kernel certifies
    every prism by the exact signs of its nine Bernstein Jacobian controls
    and the top level embedded and disjoint from the wall by exact triangle
    contacts; with a positive Jacobian everywhere and an embedded boundary the
    layer map is injective, so no layer face meets another or the wall.
    REDUCE_THICKNESS thins failing columns down to the minimum thickness
    fraction; FAIL admits no thinning. Directions are the unit displacement,
    and each column records its incident faces with equal weights.
    ``source_frames`` (see :func:`_wall_source_frames`) give the kernel the
    source surface's normals and curvatures in place of its fit.
    """
    from .._meshcore import MeshcoreStatus, prism_layers

    thicknesses = np.asarray(control.schedule.thicknesses, dtype=np.float64)
    levels = np.concatenate(([0.0], np.cumsum(thicknesses)))
    total = float(levels[-1])
    reduce = control.collision is BoundaryLayerCollisionPolicy.REDUCE_THICKNESS
    layers = prism_layers(
        wall.points,
        wall.faces[:, :3],
        levels[1:],
        feature_angle_degrees=float(np.degrees(control.feature_angle)),
        minimum_scale=control.minimum_thickness_fraction if reduce else 1.0,
        prove=True,
        source_normals=None if source_frames is None else source_frames[..., :3],
        source_shape_operators=None if source_frames is None else source_frames[..., 3:],
    )
    if layers.status is not MeshcoreStatus.OK:
        thinned = np.flatnonzero(layers.scale < 1.0)
        raise _failure(
            MeshingFailureCategory.CONTROL_CONFLICT,
            (
                "Certified collisions persist at the minimum thickness fraction"
                if reduce
                else "Layer cells intersect or are not certified valid"
            )
            + f" ({int(layers.stats[14])} invalid prisms, "
            f"{max(int(layers.stats[15]), 0)} top-level contacts).",
            thinned if thinned.size else wall.wall_vertices,
            wall.points,
        )
    count = wall.points.shape[0]
    direction, length = _unit(layers.displacement)
    stretch = length / total
    too_stretched = stretch > control.maximum_corner_stretch
    if np.any(too_stretched):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "Concave corner columns need a height stretch of "
            f"{float(np.max(stretch)):.6g} > maximum_corner_stretch "
            f"{control.maximum_corner_stretch:.6g}.",
            np.flatnonzero(too_stretched),
            wall.points,
        )
    faces = sectors.incidence_keys % sectors.face_count
    padded, face_counts = _padded_groups(sectors.incidence_sector, faces, count)
    normals = wall.normals[padded]
    visibility = np.min(np.sum(normals * direction[:, None, :], axis=-1), axis=1)
    if np.any(visibility <= 0.0):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "No visible column direction exists at concave corners or folds "
            f"(minimum visibility {float(np.min(visibility)):.6g}).",
            np.flatnonzero(visibility <= 0.0),
            wall.points,
        )
    weights = np.where(
        np.arange(padded.shape[1])[None, :] < face_counts[:, None],
        1.0 / face_counts[:, None],
        0.0,
    )
    directions = _Directions(
        direction,
        visibility,
        normals,
        padded,
        face_counts,
        weights,
        *_constraint_face_ancestry(wall, sectors, count),
    )
    columns = _Columns(
        levels,
        stretch,
        np.array(layers.scale, dtype=np.float64),
        np.full((count,), thicknesses.size, dtype=np.int64),
        np.full((count,), -1, dtype=np.int64),
    )
    return _NativeColumns(
        layers.points, columns, directions, int(layers.stats[13]), int(layers.stats[20])
    )


def _native_resolution(
    wall: _Wall, front: _Front, native: _NativeColumns, /
) -> _Resolution:
    if not np.array_equal(front.column_vertex, np.arange(wall.points.shape[0])):
        raise ValueError("Native layers require one front column per wall vertex.")
    rows, arity, source_columns = _front_rows(front, native.columns)
    base = wall.points.shape[0]
    cells = []
    cell_columns = []
    for layer in range(native.columns.levels.size - 1):
        values, owners = _layer_cells(
            rows,
            arity,
            _level_ids(front, native.columns, base, layer),
            _level_ids(front, native.columns, base, layer + 1),
            source_columns,
        )
        cells.append(values)
        cell_columns.append(owners)
    return _Resolution(
        native.columns,
        cells,
        cell_columns,
        native.points,
        native.detected,
        native.iterations,
        (),
    )


def _grow_boundary_layers(
    points: np.ndarray,
    faces: np.ndarray,
    arity: np.ndarray,
    grow: np.ndarray,
    obstacle_points: np.ndarray,
    obstacle_triangles: np.ndarray,
    control: BoundaryLayerControl,
    policy: BoundaryLayerPolicy,
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    obstacle_source: CellMesh | None = None,
    source_frames: np.ndarray | None = None,
    /,
) -> BoundaryLayerMesh:
    """Grow certified layers from ``grow`` faces of one oriented surface mesh."""
    if not np.any(grow):
        raise ValueError("Boundary layers require at least one wall face.")
    # Layer certification decides exact coplanar contacts; no filtered fallback.
    load_meshcore()
    wall = _analyze_wall(points, faces, arity, grow, control.feature_angle)
    split = _split_ridges(wall, control.corner)
    sectors = _sectors(wall, split)
    rotations = None
    if source_wall.periodic_topology is not None:
        sectors, rotations = _periodic_sectors(
            source_wall, wall, sectors, split, control.feature_angle
        )
    wall_triangles, _ = _split_polygons(faces, arity)
    grown = np.concatenate((grow[arity == 3], np.repeat(grow[arity == 4], 2)))
    environment = _Environment(
        wall_triangles, ~grown, obstacle_points, obstacle_triangles
    )
    if _native_route(wall, split, source_wall, obstacle_triangles, control):
        native = _native_columns(wall, sectors, control, source_frames)
        front = _build_front(
            wall,
            sectors,
            split,
            native.directions,
            control,
            source_wall,
            wall_association,
        )
        return _assemble(
            wall,
            front,
            native.directions,
            native.columns.stretch,
            0,
            _native_resolution(wall, front, native),
            environment,
            control,
            policy,
            source_wall,
            wall_association,
            obstacle_source,
            source_frames,
        )
    directions = _sector_directions(wall, sectors, control)
    if rotations is not None:
        directions = _synchronize_periodic_directions(
            wall, directions, sectors, rotations
        )
    front = _build_front(
        wall, sectors, split, directions, control, source_wall, wall_association
    )
    stretch = _probe_stretch(wall, front)
    too_stretched = stretch > control.maximum_corner_stretch
    if np.any(too_stretched):
        raise _failure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "Concave corner columns need a height stretch of "
            f"{float(np.max(stretch)):.6g} > maximum_corner_stretch "
            f"{control.maximum_corner_stretch:.6g}.",
            front.column_vertex[too_stretched],
            points,
        )
    obstacles = obstacle_points[obstacle_triangles]
    limits, curvature_limited, medial = _column_limits(
        wall, front, stretch, obstacles, control, policy
    )
    graph = _vertex_graph(wall)
    columns, predicted = _initial_columns(
        wall, front, stretch, limits, medial, curvature_limited, control, graph
    )
    periodic_source = source_wall if source_wall.periodic_topology is not None else None
    resolution = _grow_layers(
        wall, front, columns, environment, control, policy, graph, periodic_source
    )
    return _assemble(
        wall,
        front,
        directions,
        stretch,
        predicted,
        resolution,
        environment,
        control,
        policy,
        source_wall,
        wall_association,
        obstacle_source,
        source_frames,
    )


def _column_limits(
    wall: Any, front: Any, stretch: Any, obstacles: Any, control: Any, policy: Any, /
) -> Any:
    """Per-column height limits, curvature-limited vertices, and medial heights."""
    total = control.schedule.total_thickness
    proximity = _proximity_limits(wall, front, stretch, total, obstacles, policy)
    curvature = _curvature_limits(wall, policy)[front.column_vertex]
    count = wall.points.shape[0]
    curvature_limited = np.zeros((count,), dtype=np.bool_)
    np.logical_or.at(curvature_limited, front.column_vertex, curvature < stretch * total)
    medial = np.full((count,), np.inf)
    np.minimum.at(medial, front.column_vertex, proximity / policy.proximity_fraction)
    return np.minimum(proximity, curvature), curvature_limited, medial


def _cap_mesh(points: np.ndarray, cap: np.ndarray, arity: np.ndarray, /) -> Any:
    vertices = np.unique(cap[cap >= 0])
    if not vertices.size:
        return None, vertices
    local = np.full((points.shape[0],), -1, dtype=np.int64)
    local[vertices] = np.arange(vertices.size)
    blocks = []
    cursor = 0
    for name, size in (("triangle", 3), ("quadrilateral", 4)):
        rows = cap[arity == size][:, :size]
        if rows.size:
            blocks.append(
                CellBlock(
                    _BLOCK_NAMES[name],
                    name,
                    local[rows],
                    global_ids=np.arange(cursor, cursor + rows.shape[0], dtype=np.int64),
                )
            )
            cursor += rows.shape[0]
    return CellMesh(points[vertices], tuple(blocks)), vertices


def _output_vertex_ancestry(
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    front: _Front,
    columns: _Columns,
    used: np.ndarray,
    pyramid_front_rows: np.ndarray,
    /,
) -> tuple[
    np.ndarray,
    tuple[tuple[str, ...], ...],
    np.ndarray,
    tuple[tuple[tuple[str, ...], ...], ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return exact source-root and column lineage for the used coordinate bank."""
    source_vertex_ids = np.asarray(source_wall.vertex_global_ids, dtype=np.int64)
    column_ids = front.ancestry.column_ids_by_front_vertex
    roots = source_vertex_ids[front.column_vertex]
    base_count = source_vertex_ids.size
    column_count = front.column_vertex.size
    layer_count = columns.levels.size - 1
    point_count = base_count + layer_count * column_count + pyramid_front_rows.size
    point_source_ids = np.full((point_count,), -1, dtype=np.int64)
    point_column_ids = np.full((point_count,), -1, dtype=np.int64)
    point_parents: list[tuple[tuple[int, float], ...]] = [() for _ in range(point_count)]
    point_source_ids[:base_count] = source_vertex_ids
    # A layer vertex descends from its own column, except a merged top.
    layer_columns = np.tile(np.arange(column_count), layer_count)
    layer_points = base_count + np.arange(layer_columns.size)
    point_source_ids[layer_points] = roots[layer_columns]
    point_column_ids[layer_points] = column_ids[layer_columns]
    for point, identifier in zip(
        layer_points.tolist(), column_ids[layer_columns].tolist(), strict=True
    ):
        point_parents[point] = ((identifier, 1.0),)
    merged: dict[int, list[int]] = {}
    for partner, lower in enumerate(columns.merged_top):
        if lower >= 0:
            merged.setdefault(int(lower), [int(lower)]).append(partner)
    for column, members in merged.items():
        point = base_count + (layer_count - 1) * column_count + column
        member_ids = sorted(int(column_ids[member]) for member in members)
        source_ids = {int(roots[member]) for member in members}
        point_source_ids[point] = next(iter(source_ids)) if len(source_ids) == 1 else -1
        point_column_ids[point] = member_ids[0]
        weight = 1.0 / len(member_ids)
        point_parents[point] = tuple((identifier, weight) for identifier in member_ids)
    for apex, front_row in enumerate(pyramid_front_rows):
        point = base_count + layer_count * column_count + apex
        parent_ids = tuple(
            int(value)
            for value in front.ancestry.front_row_column_ids[int(front_row)]
            if value >= 0
        )
        if not parent_ids:
            raise ValueError("A cap transition apex must inherit a nonempty front row.")
        source_ids = {
            int(front.ancestry.column_vertex_sources[identifier])
            for identifier in parent_ids
        }
        point_source_ids[point] = next(iter(source_ids)) if len(source_ids) == 1 else -1
        point_column_ids[point] = min(parent_ids)
        weight = 1.0 / len(parent_ids)
        point_parents[point] = tuple((identifier, weight) for identifier in parent_ids)
    if used.size and int(np.max(used)) >= point_count:
        raise ValueError("Layer coordinate ancestry does not cover every output vertex.")

    association_rows: dict[int, int] = {}
    if wall_association is not None:
        association_rows = {
            int(identifier): row
            for row, identifier in enumerate(
                np.asarray(wall_association.target_global_ids, dtype=np.int64)
            )
        }

    def source_entities(
        source_ids: set[int],
    ) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
        entities: set[str] = set()
        occurrences: set[tuple[str, ...]] = set()
        if wall_association is not None:
            for source_id in source_ids:
                row = association_rows.get(source_id)
                if row is not None:
                    entities.add(wall_association.source_entity_ids[row])
                    path = wall_association.source_occurrence_paths[row]
                    if path:
                        occurrences.add(path)
        return tuple(sorted(entities)), tuple(sorted(occurrences))

    vertex_source_entities: list[tuple[str, ...]] = []
    vertex_occurrences: list[tuple[tuple[str, ...], ...]] = []
    if wall_association is None:
        # Without an association every vertex has no source entities.
        vertex_source_entities = [()] * used.size
        vertex_occurrences = [()] * used.size
    for point in used if wall_association is not None else ():
        source_id = int(point_source_ids[point])
        if source_id >= 0:
            source_ids = {source_id}
        else:
            source_ids = {
                int(front.ancestry.column_vertex_sources[column])
                for column, _ in point_parents[int(point)]
            }
        entities, occurrences = source_entities(source_ids)
        vertex_source_entities.append(entities)
        vertex_occurrences.append(occurrences)
    parent_offsets = [0]
    parent_ids = []
    parent_weights = []
    for point in used:
        for identifier, weight in point_parents[int(point)]:
            parent_ids.append(identifier)
            parent_weights.append(weight)
        parent_offsets.append(len(parent_ids))
    return (
        point_source_ids[used],
        tuple(vertex_source_entities),
        point_column_ids[used],
        tuple(vertex_occurrences),
        np.asarray(parent_offsets, dtype=np.int64),
        np.asarray(parent_ids, dtype=np.int64),
        np.asarray(parent_weights, dtype=np.float64),
    )


def _assemble(
    wall: _Wall,
    front: _Front,
    directions: _Directions,
    stretch: np.ndarray,
    predicted: int,
    resolution: _Resolution,
    environment: _Environment,
    control: BoundaryLayerControl,
    policy: BoundaryLayerPolicy,
    source_wall: CellMesh,
    wall_association: GeometryAssociation | None,
    obstacle_source: CellMesh | None,
    source_frames: np.ndarray | None,
    /,
) -> BoundaryLayerMesh:
    columns = resolution.columns
    layers = columns.levels.size - 1
    cap, cap_arity, cap_columns = _cap_faces(front, columns, wall.points.shape[0])
    all_points = resolution.points
    pyramids = {
        name: np.empty((0, _CELL_ARITY[name]), dtype=np.int64) for name in _VOLUME_KINDS
    }
    pyramid_columns = np.empty((0,), dtype=np.int64)
    pyramid_validity: tuple[CellValidityCertificate, ...] = ()
    if policy.simplex_cap:
        pyramid_columns = cap_columns[cap_arity == 4]
        all_points, pyramids, cap, cap_arity, pyramid_validity = _cap_pyramids(
            all_points, cap, cap_arity, resolution.cells, environment, policy
        )
    cells = {}
    layer_index = []
    column_index = []
    for name in _VOLUME_KINDS:
        rows = [values[name] for values in resolution.cells] + [pyramids[name]]
        column_rows = [
            front.ancestry.front_row_ids[values[name]]
            for values in resolution.cell_columns
        ] + [
            front.ancestry.front_row_ids[pyramid_columns]
            if name == "pyramid"
            else np.empty((0,), dtype=np.int64)
        ]
        cells[name] = np.concatenate(rows)
        column_index.extend(column_rows)
        layer_index.extend(
            np.full((values.shape[0],), layer) for layer, values in enumerate(rows)
        )
    mesh, used = _cell_mesh(all_points, cells)
    remap = np.full((all_points.shape[0],), -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    periodic_vertices = None
    if source_wall.periodic_topology is not None:
        periodic_vertices = _periodic_layer_vertices(
            source_wall, front, columns, all_points.shape[0]
        )
        mesh = _bind_layer_periodic_mesh(source_wall, mesh, used, *periodic_vertices)
    # Layer and pyramid cells keep the exact maps their acceptance proved.
    certificate = certify_cell_geometry_validity(
        mesh,
        policy=policy.validity,
        parent=resolution.validity + pyramid_validity,
    )
    if not certificate.all_certified:
        invalid = np.asarray(certificate.status) != int(
            CellValidityStatus.CERTIFIED_VALID
        )
        offsets = np.cumsum([0, *(cells[name].shape[0] for name in _VOLUME_KINDS)])
        offending = np.concatenate(
            [
                cells[name][invalid[offsets[index] : offsets[index + 1]]].reshape(-1)
                for index, name in enumerate(_VOLUME_KINDS)
            ]
        )
        raise _failure(
            MeshingFailureCategory.AUDIT_FAILED,
            "Assembled boundary-layer cells are not all certified valid.",
            offending,
            all_points,
        )
    cap_mesh, cap_vertices = _cap_mesh(all_points, cap, cap_arity)
    if cap_mesh is not None and periodic_vertices is not None:
        cap_mesh = _bind_layer_periodic_mesh(
            source_wall, cap_mesh, cap_vertices, *periodic_vertices
        )
    mean, minimum, maximum, deviation, active = _measured_thicknesses(
        wall, front, columns, resolution.points
    )
    wall_scale = columns.scale[wall.wall_vertices]
    evidence = BoundaryLayerEvidence(
        requested_thicknesses=control.schedule.thicknesses,
        achieved_thicknesses=mean,
        minimum_thicknesses=minimum,
        maximum_thicknesses=maximum,
        maximum_level_deviations=deviation,
        achieved_growth_rates=mean[1:] / mean[:-1],
        layer_active=active,
        column_count=front.column_vertex.size,
        fan_column_count=front.fan_column_count,
        corner_patch_count=front.corner_patch_count,
        convex_ridge_count=np.count_nonzero(wall.convex),
        concave_ridge_count=np.count_nonzero(wall.concave),
        rim_vertex_count=np.count_nonzero(wall.rim_vertex),
        minimum_visibility=np.min(directions.visibility),
        maximum_stretch=np.max(stretch),
        collision_policy=control.collision,
        predicted_collision_vertex_count=predicted,
        detected_collision_count=resolution.detected,
        resolution_iterations=resolution.iterations,
        reduced_vertex_count=np.count_nonzero(wall_scale < 1.0),
        terminated_vertex_count=np.count_nonzero(
            columns.count[wall.wall_vertices] < layers
        ),
        merged_vertex_count=2 * np.count_nonzero(columns.merged_top >= 0),
        minimum_scale=np.min(wall_scale),
        cell_counts=tuple((block.cell_kind, block.cell_count) for block in mesh.blocks),
        certified_valid_count=certificate.certified_valid_count,
    )
    (
        vertex_source_vertex_ids,
        vertex_source_entity_ids,
        vertex_column_ids,
        vertex_source_occurrence_paths,
        vertex_column_parent_offsets,
        vertex_column_parent_ids,
        vertex_column_parent_weights,
    ) = _output_vertex_ancestry(
        source_wall,
        wall_association,
        front,
        columns,
        used,
        pyramid_columns,
    )
    return BoundaryLayerMesh(
        mesh,
        cap_mesh,
        remap[: wall.points.shape[0]],
        remap[cap_vertices],
        np.concatenate(layer_index),
        certificate,
        evidence,
        source_wall=source_wall,
        wall_association=wall_association,
        source_frames=source_frames,
        obstacles=obstacle_source,
        column_index=np.concatenate(column_index),
        column_scale=columns.scale,
        column_layer_count=columns.count,
        column_stretch=columns.stretch,
        column_merged_top=columns.merged_top,
        column_level_coordinates=resolution.points[wall.points.shape[0] :].reshape(
            layers, front.column_vertex.size, 3
        ),
        column_vertex_sources=front.ancestry.column_vertex_sources,
        column_vertex_ids=front.ancestry.column_vertex_ids,
        column_vertex_identity=front.ancestry.column_vertex_identity,
        column_source_geometry_entity_ids=(
            front.ancestry.column_source_geometry_entity_ids
        ),
        column_source_occurrence_paths=front.ancestry.column_source_occurrence_paths,
        column_source_face_offsets=front.ancestry.column_source_face_offsets,
        column_source_face_ids=front.ancestry.column_source_face_ids,
        column_source_face_orientations=front.ancestry.column_source_face_orientations,
        column_source_face_weights=front.ancestry.column_source_face_weights,
        column_source_face_roles=front.ancestry.column_source_face_roles,
        column_parent_offsets=front.ancestry.column_parent_offsets,
        column_parent_ids=front.ancestry.column_parent_ids,
        column_parent_weights=front.ancestry.column_parent_weights,
        column_construction_kinds=front.ancestry.column_construction_kinds,
        front_row_ids=front.ancestry.front_row_ids,
        front_row_identity=front.ancestry.front_row_identity,
        front_row_source_piece_indices=front.ancestry.front_row_source_piece_indices,
        front_row_column_ids=front.ancestry.front_row_column_ids,
        front_row_source_entity_ids=front.ancestry.front_row_source_entity_ids,
        front_row_source_entity_kinds=front.ancestry.front_row_source_entity_kinds,
        front_row_source_global_ids=front.ancestry.front_row_source_global_ids,
        front_row_orientations=front.ancestry.front_row_orientations,
        front_row_source_occurrence_paths=(
            front.ancestry.front_row_source_occurrence_paths
        ),
        vertex_source_vertex_ids=vertex_source_vertex_ids,
        vertex_source_entity_ids=vertex_source_entity_ids,
        vertex_column_ids=vertex_column_ids,
        vertex_source_occurrence_paths=vertex_source_occurrence_paths,
        vertex_column_parent_offsets=vertex_column_parent_offsets,
        vertex_column_parent_ids=vertex_column_parent_ids,
        vertex_column_parent_weights=vertex_column_parent_weights,
        control_id=control.control_id,
        policy_id=policy.policy_id,
    )


def prepare_boundary_layers(
    wall: CellMesh,
    control: BoundaryLayerControl,
    /,
    *,
    obstacles: CellMesh | None = None,
    wall_association: GeometryAssociation | None = None,
    policy: BoundaryLayerPolicy | None = None,
    source_frames: ArrayLike | None = None,
) -> BoundaryLayerMesh:
    """Grow the ADVANCING layers of ``control`` from an oriented surface mesh.

    ``wall`` is a triangle/quadrilateral surface in three dimensions whose face
    orientation points in the growth direction. ``control.wall_scope`` must bind
    its cells; unselected cells are fixed adjacent surfaces along which rim
    columns slide. ``obstacles`` are further fixed surfaces the layers must not
    cross (their orientation is irrelevant).

    A closed, fully grown triangle wall without split ridges, obstacles or
    periodicity under a FAIL or REDUCE_THICKNESS collision policy grows on the
    native prism layers (``phx_mc_prism_layers``). There level heights are
    measured from the smooth surface the wall samples, not from the
    triangles, and ridge columns reach the scheduled height from every smooth
    sector. ``source_frames`` (triangle_count, 3, 9), for a triangle wall
    sampled from a known source surface, give per wall cell (global-ID order)
    and corner the unit source normal into the layer domain followed by the
    shape operator entries (xx, xy, xz, yy, yz, zz), normal curvature
    positive where the surface bends toward that normal; a zero row marks a
    singular chart point. Sectors framed at every corner take their normal
    and curvature from the source surface itself, so levels lie at their
    heights from it (a CAD wall). Other sectors, and every sector of a bare
    wall, take them from a weighted quadratic fit through the wall vertices.
    The frames are retained as ``source_frames`` of the result.
    ``evidence.maximum_level_deviations`` reports the levels' departure from
    the wall triangles. Every other wall takes the advancing-front route,
    whose column stretch measures levels from the triangles.
    """
    if not isinstance(wall, CellMesh):
        raise TypeError("wall must be CellMesh.")
    if not isinstance(control, BoundaryLayerControl):
        raise TypeError("control must be BoundaryLayerControl.")
    if control.route is not BoundaryLayerRoute.ADVANCING:
        raise ValueError("prepare_boundary_layers realizes ADVANCING controls only.")
    if obstacles is not None and not isinstance(obstacles, CellMesh):
        raise TypeError("obstacles must be CellMesh or None.")
    policy_ = BoundaryLayerPolicy() if policy is None else policy
    if not isinstance(policy_, BoundaryLayerPolicy):
        raise TypeError("policy must be BoundaryLayerPolicy or None.")
    if wall.topological_dimension != 2 or wall.ambient_dimension != 3:
        raise ValueError("Boundary-layer walls are surfaces in three dimensions.")
    if wall_association is not None:
        if not isinstance(wall_association, GeometryAssociation):
            raise TypeError("wall_association must be GeometryAssociation or None.")
        vertex_set = wall.entity_set(0)
        if (
            wall_association.target_entity_set_id != vertex_set.entity_set_id
            or not np.array_equal(
                np.sort(np.asarray(wall_association.target_global_ids, dtype=np.int64)),
                np.sort(np.asarray(vertex_set.entity_ids, dtype=np.int64)),
            )
        ):
            raise ValueError("wall_association must bind the exact source wall vertices.")
    scope = control.wall_scope
    cells = wall.entity_set(2)
    if (
        scope.entity_kind is not MeshingEntityKind.MESH
        or scope.source_id != wall.mesh_id
        or scope.source_revision != wall.numeric_version
        or scope.entity_set_id != cells.entity_set_id
    ):
        raise ValueError("control.wall_scope must bind the cells of the wall mesh.")
    selected = np.asarray(scope.entity_ids, dtype=np.int64)
    identifiers = np.sort(np.asarray(cells.entity_ids, dtype=np.int64))
    if np.setdiff1d(selected, identifiers).size:
        raise ValueError("control.wall_scope selects cells absent from the wall mesh.")
    faces, arity = _mesh_faces(wall)
    frames = _wall_source_frames(source_frames, wall)
    grow = np.isin(identifiers, selected)
    if obstacles is None:
        obstacle_points = np.empty((0, 3))
        obstacle_triangles = np.empty((0, 3), dtype=np.int64)
    else:
        if obstacles.topological_dimension != 2 or obstacles.ambient_dimension != 3:
            raise ValueError("Obstacles are surfaces in three dimensions.")
        obstacle_faces, obstacle_arity = _mesh_faces(obstacles)
        obstacle_points = np.asarray(obstacles.coordinates, dtype=np.float64)
        obstacle_triangles, _ = _split_polygons(obstacle_faces, obstacle_arity)
    return _grow_boundary_layers(
        np.asarray(wall.coordinates, dtype=np.float64),
        faces,
        arity,
        grow,
        obstacle_points,
        obstacle_triangles,
        control,
        policy_,
        wall,
        wall_association,
        obstacles,
        frames,
    )


__all__ = [
    "BoundaryLayerEvidence",
    "BoundaryLayerMesh",
    "BoundaryLayerPolicy",
    "prepare_boundary_layers",
]
