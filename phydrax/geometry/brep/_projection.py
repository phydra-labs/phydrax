#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Source-native B-Rep closest-point projection and exact solid location."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import ceil, floor
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._validation import positive_finite_float
from ...linalg._hermitian_spectral import fraction_sqrt_interval
from ...typing import checked
from .._atlas import TrimEnclosures
from .._interval_enclosure import IntervalExtensionError, PreparedIntervalFunction
from .._planar_embedding import PlanarEmbedding
from .._rational import (
    binary64_matmul,
    binary64_norm,
    fraction_endpoint,
)
from .._source_boundary_records import SourceBoundaryDistance
from ._bspline_ops import eval_surface_patch_host, eval_surface_patch_jacobian_host
from ._carrier_pieces import carrier_content_id
from ._host_program import evaluate_host_program, prepare_host_program
from ._model import BRepModel
from ._patches import (
    AbstractSurfacePatch,
    BSplineCurve,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    ExactLineCurve,
    ExtrusionSurface,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._projection_analytic import (
    _AffineProjectionFrame,
    _AMBIGUOUS,
    _BoundaryEntity,
    _bounded_unresolved_face,
    _distance_bounds,
    _exact_dot,
    _exact_point_distance_upper,
    _face_normal_and_frame as _face_normal_and_frame,
    _FAILED,
    _failed,
    _Hit,
    _HOST_FAST_PATCHES,
    _IDENTITY_ROTATION,
    _line_curve_hit,
    _map_frame,
    _NAN2,
    _NAN3,
    _NAN_FRAME3,
    _NON_ISOLATED,
    _Occurrence,
    _patch_jacobian,
    _prepare_affine_projection_frame,
    _project_affine_frame_exact,
    _ProjectionPreparation,
    _regular_face_frames as _regular_face_frames,
    _SEAM,
    _SINGULAR,
    _UNIQUE,
    _UNRESOLVED,
    _unresolved,
    _ZERO_TRANSLATION,
)
from ._projection_contracts import (
    AbstractBRepProjection,
    brep_entity_id,
    BRepEntityDimension,
    BRepProjectionPolicy,
    BRepProjectionResult,
    BRepProjectionStatus,
    closure_codes,
)
from ._projection_trim import (
    _closed_revolution_profile,
    _containment_ray_directions as _containment_ray_directions,
    _cylinder_chart_lifts as _cylinder_chart_lifts,
    _cylinder_contains_origin,
    _cylinder_frame_point as _cylinder_frame_point,
    _cylindrical_trim_distance as _cylindrical_trim_distance,
    _exact_cylinder as _exact_cylinder,
    _exact_line_boundary_parameter as _exact_line_boundary_parameter,
    _exact_torus as _exact_torus,
    _ExactCylinder,
    _ExactTorus,
    _prepare_face,
    _project_face,
    _ray_cylinder_crossings as _ray_cylinder_crossings,
    _ray_torus_crossings as _ray_torus_crossings,
    _RayCarrier,
    _revolution_profile_contains,
    _RevolutionProfile,
    _source_boundary_bounds as _source_boundary_bounds,
    _torus_contains_origin,
    _trim_classification,
    _upper_half_profile_admitted as _upper_half_profile_admitted,
)


_HOST_PROGRAM_CACHE_CAPACITY = 256
_PATCH_PROGRAM_CACHE: OrderedDict[str, PreparedIntervalFunction | None] = OrderedDict()
_FRAME_PROGRAM_CACHE: OrderedDict[str, PreparedIntervalFunction | None] = OrderedDict()


def _cached_patch_program(
    patch: AbstractSurfacePatch, /
) -> PreparedIntervalFunction | None:
    key = carrier_content_id(patch)
    if key in _PATCH_PROGRAM_CACHE:
        _PATCH_PROGRAM_CACHE.move_to_end(key)
        return _PATCH_PROGRAM_CACHE[key]
    program = prepare_host_program(patch.evaluate, 2)
    _PATCH_PROGRAM_CACHE[key] = program
    if len(_PATCH_PROGRAM_CACHE) > _HOST_PROGRAM_CACHE_CAPACITY:
        _PATCH_PROGRAM_CACHE.popitem(last=False)
    return program


def _cached_frame_program(
    patch: AbstractSurfacePatch, /
) -> PreparedIntervalFunction | None:
    key = carrier_content_id(patch)
    if key in _FRAME_PROGRAM_CACHE:
        _FRAME_PROGRAM_CACHE.move_to_end(key)
        return _FRAME_PROGRAM_CACHE[key]
    program = prepare_host_program(jax.jacfwd(patch.evaluate), 2)
    _FRAME_PROGRAM_CACHE[key] = program
    if len(_FRAME_PROGRAM_CACHE) > _HOST_PROGRAM_CACHE_CAPACITY:
        _FRAME_PROGRAM_CACHE.popitem(last=False)
    return program


@final
class NativeBRepProjection(AbstractBRepProjection):
    """Source-evaluating closest-point and point-location queries without tessellation."""

    source_id: str = eqx.field(static=True)
    source_revision: str = eqx.field(static=True)
    frame_id: str = eqx.field(static=True)
    model_id: str = eqx.field(static=True)
    policy: BRepProjectionPolicy = eqx.field(static=True)
    embedding: PlanarEmbedding | None = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    entity_counts: tuple[int, int, int, int] = eqx.field(static=True)
    closure_codes: Array
    entity_boxes: Array
    edge_degenerate: Array
    affine_projection_frames: tuple[_AffineProjectionFrame | None, ...] = eqx.field(
        static=True
    )
    projection_id: str = eqx.field(static=True)
    model: BRepModel
    occurrences: tuple[_Occurrence, ...] = eqx.field(static=True)
    boundary_entities: tuple[_BoundaryEntity, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model: BRepModel,
        policy: BRepProjectionPolicy,
        embedding: PlanarEmbedding | None,
        /,
    ) -> None:
        affine_projection_frames = tuple(
            _prepare_affine_projection_frame(patch) for patch in model.patches
        )
        topology = model.topology
        if embedding is not None and topology.num_solids:
            raise ValueError("embedding is only valid for face-only B-Rep sources.")
        if embedding is not None:
            residual = np.asarray(
                embedding.plane_residual(np.asarray(model.geometry.vertex_points))
            )
            if np.max(np.abs(residual), initial=0.0) > policy.classifier_tolerance:
                raise ValueError(
                    "embedding must contain every source vertex within classifier_tolerance."
                )
        occurrences: list[_Occurrence] = []
        if topology.num_solids:
            for item in model.geometry.assembly_graph.iter_occurrences():
                raw_matrix = item.placement.matrix
                linear_exact = tuple(row[:3] for row in raw_matrix[:3])
                translation_exact = tuple(row[3] for row in raw_matrix[:3])
                bottom_exact = raw_matrix[3]
                is_exact_isometry = (
                    len(raw_matrix) == 4
                    and all(len(row) == 4 for row in raw_matrix)
                    and bottom_exact
                    == (Fraction(0), Fraction(0), Fraction(0), Fraction(1))
                    and all(
                        sum(
                            (linear_exact[k][i] * linear_exact[k][j] for k in range(3)),
                            Fraction(0),
                        )
                        == (Fraction(1) if i == j else Fraction(0))
                        for i in range(3)
                        for j in range(3)
                    )
                    and (
                        linear_exact[0][0]
                        * (
                            linear_exact[1][1] * linear_exact[2][2]
                            - linear_exact[1][2] * linear_exact[2][1]
                        )
                        - linear_exact[0][1]
                        * (
                            linear_exact[1][0] * linear_exact[2][2]
                            - linear_exact[1][2] * linear_exact[2][0]
                        )
                        + linear_exact[0][2]
                        * (
                            linear_exact[1][0] * linear_exact[2][1]
                            - linear_exact[1][1] * linear_exact[2][0]
                        )
                        == Fraction(1)
                    )
                )
                matrix = np.asarray(
                    [[float(value) for value in row] for row in raw_matrix],
                    dtype=np.float64,
                )
                rotation_matrix = matrix[:3, :3]
                translation_vector = matrix[:3, 3]
                if not is_exact_isometry or not np.all(np.isfinite(matrix)):
                    rotation_values = ((np.nan, np.nan, np.nan),) * 3
                    translation_values = (np.nan, np.nan, np.nan)
                    exact_matrix: tuple[tuple[Fraction, ...], ...] | None = raw_matrix
                else:
                    rotation_values = tuple(
                        tuple(float(value) for value in row) for row in rotation_matrix
                    )
                    translation_values = tuple(
                        float(value) for value in translation_vector
                    )
                    exact_matrix = (
                        None
                        if rotation_values == _IDENTITY_ROTATION
                        and translation_values == _ZERO_TRANSLATION
                        and all(value == 0 for value in translation_exact)
                        else raw_matrix
                    )
                occurrences.append(
                    _Occurrence(
                        item.path,
                        item.solid_index,
                        rotation_values,
                        translation_values,
                        exact_matrix,
                    )
                )
        occurrence_rows = tuple(sorted(occurrences, key=lambda value: value.path))
        counts = (
            topology.num_vertices,
            topology.num_edges,
            topology.num_faces,
            topology.num_solids,
        )
        total = sum(counts)
        boxes = np.empty((total, 2, 3), dtype=np.float64)
        boxes[:, 0, :] = -np.inf
        boxes[:, 1, :] = np.inf
        vertices = np.asarray(model.geometry.vertex_points)
        if vertices.size:
            boxes[: counts[0], 0] = vertices
            boxes[: counts[0], 1] = vertices
        # Certified source boxes bound whole edges, independently of whether
        # closest-point projection on the carrier can resolve the query.
        from ._intersection_curve import IntersectionCurve

        for edge, carrier in enumerate(model.geometry.edge_curves):
            if carrier < 0:
                continue
            curve = model.geometry.curves[carrier]
            if isinstance(curve, IntersectionCurve) and not curve.fully_certified:
                continue
            if not isinstance(
                curve,
                (LineCurve, ExactLineCurve, CircleCurve, BSplineCurve, IntersectionCurve),
            ):
                continue
            first, last = np.asarray(model.geometry.edge_ranges[edge], dtype=np.float64)
            try:
                box = np.asarray(
                    curve.bounding_box(float(first), float(last)), dtype=np.float64
                )
            except (NotImplementedError, ValueError, IntervalExtensionError):
                continue
            if (
                box.shape == (2, 3)
                and np.all(np.isfinite(box))
                and np.all(box[0] <= box[1])
            ):
                boxes[counts[0] + edge] = box

        for face, patch in enumerate(model.patches):
            try:
                box = patch.bounding_box(np.asarray(model.parameter_bounds[face]))
            except (NotImplementedError, IntervalExtensionError):
                continue
            if box.shape != (2, 3) or np.any(box[0] > box[1]) or np.any(np.isnan(box)):
                raise ValueError(
                    "A source face enclosure must be ordered and shaped (2, 3)."
                )
            boxes[counts[0] + counts[1] + face] = box
        closure = closure_codes(
            topology,
            model.geometry.edge_vertices,
            counts,
        )
        self.source_id = model.source_id
        self.source_revision = model.source_revision
        self.model_id = model.model_id
        self.frame_id = model.coordinate_contract.spatial_id
        self.policy = policy
        self.embedding = embedding
        self.ambient_dimension = 2 if embedding is not None else 3
        self.entity_counts = counts
        self.closure_codes = jnp.asarray(closure, dtype=jnp.int64)
        self.entity_boxes = jnp.asarray(boxes, dtype=jnp.float64)
        self.edge_degenerate = jnp.asarray(
            np.asarray(model.geometry.edge_curves, dtype=np.int32) < 0,
            dtype=jnp.bool_,
        )
        self.affine_projection_frames = affine_projection_frames
        self.model = model
        self.occurrences = occurrence_rows
        boundary_entities: list[_BoundaryEntity] = []
        for dimension, count in enumerate(counts[:3]):
            dimensions = np.full((count,), dimension, dtype=np.int8)
            indices = np.arange(count, dtype=np.int64)
            for index, paths in enumerate(
                self.occurrence_paths_for_entities(dimensions, indices)
            ):
                for path in paths:
                    boundary_entities.append(
                        _BoundaryEntity(
                            brep_entity_id(
                                model.source_id,
                                model.source_revision,
                                dimension,
                                index,
                                occurrence_path=path,
                            ),
                            dimension,
                            index,
                            path,
                        )
                    )
        self.boundary_entities = tuple(boundary_entities)
        occurrence_fingerprints: list[object] = []
        for value in occurrence_rows:
            finite_pose = all(
                bool(np.isfinite(entry)) for row in value.rotation for entry in row
            ) and all(bool(np.isfinite(entry)) for entry in value.translation)
            if finite_pose:
                occurrence_fingerprints.append(
                    (value.path, value.solid, value.rotation, value.translation)
                )
            else:
                exact_payload = (
                    None
                    if value.exact_matrix is None
                    else tuple(
                        tuple((entry.numerator, entry.denominator) for entry in row)
                        for row in value.exact_matrix
                    )
                )
                occurrence_fingerprints.append(
                    (value.path, value.solid, "non-isometry", exact_payload)
                )
        self.projection_id = canonical_fingerprint(
            {
                "kind": "native-brep-projection",
                "source_id": model.source_id,
                "source_revision": model.source_revision,
                "model_id": model.model_id,
                "affine_frame_solver": "exact-prepared-lu-v1",
                "policy_id": policy.policy_id,
                "embedding": None if embedding is None else embedding.embedding_id,
                "frame_id": self.frame_id,
                "occurrences": tuple(occurrence_fingerprints),
            }
        )

    def _world(self, points: np.ndarray, /) -> np.ndarray:
        return points if self.embedding is None else self.embedding.to_world(points)

    def _ambient(self, points: np.ndarray, /) -> np.ndarray:
        return points if self.embedding is None else self.embedding.to_planar(points)

    def _source_edge_boxes(self) -> dict[int, np.ndarray]:
        """Source-local certified edge boxes, prepared once per query call."""
        boxes = np.asarray(self.entity_boxes)
        offset = self.entity_counts[0]
        return {
            edge: boxes[offset + edge][None, :, :]
            for edge in range(self.entity_counts[1])
            if np.all(np.isfinite(boxes[offset + edge]))
        }

    def _belongs(self, dimension: int, index: int, solid: int, /) -> bool:
        geometry = self.model.geometry
        if dimension == BRepEntityDimension.SOLID:
            return index == solid
        if dimension == BRepEntityDimension.FACE:
            return index in self.model.topology.solid_faces[solid]
        if dimension == BRepEntityDimension.EDGE:
            return any(
                index in self.model.topology.face_edges[face]
                for face in self.model.topology.solid_faces[solid]
            )
        if dimension == BRepEntityDimension.VERTEX:
            edges = {
                edge
                for face in self.model.topology.solid_faces[solid]
                for edge in self.model.topology.face_edges[face]
            }
            return any(index in geometry.edge_vertices[edge] for edge in edges)
        return False

    def _target_occurrences(
        self,
        dimension: int,
        index: int,
        occurrence_path: tuple[str, ...] | None,
        /,
    ) -> tuple[_Occurrence, ...]:
        definition_only = self.entity_counts[3] == 0 or (
            dimension < BRepEntityDimension.SOLID
            and not any(
                self._belongs(dimension, index, solid)
                for solid in range(self.entity_counts[3])
            )
        )
        if occurrence_path == ():
            if definition_only:
                return (_Occurrence((), -1, _IDENTITY_ROTATION, _ZERO_TRANSLATION),)
            raise ValueError(
                "An empty occurrence path cannot select an instantiated solid entity."
            )
        available = tuple(
            value
            for value in self.occurrences
            if occurrence_path is None or value.path == occurrence_path
            if self._belongs(dimension, index, value.solid)
        )
        if occurrence_path is not None and not available:
            raise ValueError("occurrence_path must own the requested source entity.")
        if available:
            return available
        if occurrence_path is not None:
            raise ValueError("occurrence_path does not belong to the B-Rep source.")
        if definition_only:
            return (_Occurrence((), -1, _IDENTITY_ROTATION, _ZERO_TRANSLATION),)
        return ()

    def occurrence_paths_for_entities(
        self,
        dimensions: ArrayLike,
        indices: ArrayLike,
        /,
    ) -> tuple[tuple[tuple[str, ...], ...], ...]:
        """Return exact owning occurrence paths for each definition entity row."""
        dims = np.asarray(dimensions)
        rows = np.asarray(indices)
        if not np.issubdtype(dims.dtype, np.integer) or not np.issubdtype(
            rows.dtype, np.integer
        ):
            raise TypeError("Entity dimensions and indices must be integer arrays.")
        if dims.ndim != 1 or rows.shape != dims.shape:
            raise ValueError("Entity dimensions and indices must be aligned vectors.")
        if np.any((dims < 0) | (dims > 3)) or any(
            int(index) >= self.entity_counts[int(dimension)]
            for dimension, index in zip(dims, rows, strict=True)
        ):
            raise ValueError("Entity dimension or index lies outside the B-Rep source.")
        return tuple(
            tuple(
                occurrence.path
                for occurrence in self._target_occurrences(
                    int(dimension), int(index), None
                )
            )
            for dimension, index in zip(dims, rows, strict=True)
        )

    def entity_codes(self, dimensions: ArrayLike, indices: ArrayLike, /) -> np.ndarray:
        """Encode aligned definition-entity rows in the canonical topology bank."""
        dims = np.asarray(dimensions)
        rows = np.asarray(indices)
        if not np.issubdtype(dims.dtype, np.integer) or not np.issubdtype(
            rows.dtype, np.integer
        ):
            raise TypeError("Entity dimensions and indices must be integer arrays.")
        if dims.ndim != 1 or rows.shape != dims.shape:
            raise ValueError("Entity dimensions and indices must be aligned vectors.")
        if np.any((dims < 0) | (dims > 3)):
            raise ValueError("Entity dimensions must lie between vertex and solid.")
        if any(
            index < 0 or index >= self.entity_counts[int(dimension)]
            for dimension, index in zip(dims, rows, strict=True)
        ):
            raise ValueError("Entity index lies outside its B-Rep topology bank.")
        offsets = np.cumsum((0, *self.entity_counts), dtype=np.int64)
        return offsets[dims] + rows

    def code_entities(self, codes: ArrayLike, /) -> tuple[np.ndarray, np.ndarray]:
        """Decode canonical topology-bank codes to dimensions and row indices."""
        values = np.asarray(codes)
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("Entity codes must be an integer array.")
        if values.ndim != 1:
            raise ValueError("Entity codes must be a vector.")
        total = sum(self.entity_counts)
        if np.any(values < 0) or np.any(values >= total):
            raise ValueError("Entity code lies outside the B-Rep topology banks.")
        values = values.astype(np.int64, copy=False)
        offsets = np.cumsum((0, *self.entity_counts), dtype=np.int64)
        dimensions = np.searchsorted(offsets[1:], values, side="right").astype(
            np.int64, copy=False
        )
        return dimensions, values - offsets[dimensions]

    def members(
        self, dimensions: ArrayLike, indices: ArrayLike, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return each input entity's reflexive definition-topology closure."""
        codes = self.entity_codes(dimensions, indices)
        total = sum(self.entity_counts)
        if not len(codes):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        if total == 0:
            raise ValueError("An empty topology has no member entities.")
        encoded = np.asarray(self.closure_codes, dtype=np.int64)
        owners, members = encoded // total, encoded % total
        owner_rows: list[int] = []
        member_codes: list[np.ndarray] = []
        for row, code in enumerate(codes):
            start = int(np.searchsorted(owners, code, side="left"))
            stop = int(np.searchsorted(owners, code, side="right"))
            if stop > start:
                owner_rows.extend([row] * (stop - start))
                member_codes.append(members[start:stop])
        if not member_codes:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        member_dimensions, member_indices = self.code_entities(
            np.concatenate(member_codes)
        )
        return np.asarray(owner_rows, dtype=np.int64), member_dimensions, member_indices

    def containers(
        self, dimensions: ArrayLike, indices: ArrayLike, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return each input entity's reflexive definition-topology containers."""
        codes = self.entity_codes(dimensions, indices)
        total = sum(self.entity_counts)
        if not len(codes):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        if total == 0:
            raise ValueError("An empty topology has no container entities.")
        encoded = np.asarray(self.closure_codes, dtype=np.int64)
        owners, members = encoded // total, encoded % total
        order = np.argsort(members, kind="stable")
        sorted_members, sorted_owners = members[order], owners[order]
        owner_rows: list[int] = []
        container_codes: list[np.ndarray] = []
        for row, code in enumerate(codes):
            start = int(np.searchsorted(sorted_members, code, side="left"))
            stop = int(np.searchsorted(sorted_members, code, side="right"))
            if stop > start:
                owner_rows.extend([row] * (stop - start))
                container_codes.append(sorted_owners[start:stop])
        if not container_codes:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        container_dimensions, container_indices = self.code_entities(
            np.concatenate(container_codes)
        )
        return (
            np.asarray(owner_rows, dtype=np.int64),
            container_dimensions,
            container_indices,
        )

    def contains(
        self,
        container_dimensions: ArrayLike,
        container_indices: ArrayLike,
        child_dimensions: ArrayLike,
        child_indices: ArrayLike,
        /,
    ) -> np.ndarray:
        """Test reflexive definition-topology containment for aligned entity rows.

        Occurrence identity is intentionally outside this relation; callers that
        materialize instances must additionally match their occurrence paths.
        """
        containers = self.entity_codes(container_dimensions, container_indices)
        children = self.entity_codes(child_dimensions, child_indices)
        if containers.shape != children.shape:
            raise ValueError("Container and child entity rows must be aligned.")
        if not len(containers):
            return np.empty(0, dtype=np.bool_)
        total = sum(self.entity_counts)
        encoded = containers * total + children
        return np.isin(encoded, np.asarray(self.closure_codes, dtype=np.int64))

    def _face_orientation(
        self,
        face: int,
        solid: int,
        /,
        *,
        preparation: _ProjectionPreparation | None = None,
    ) -> float:
        key = (face, solid)
        if preparation is not None and key in preparation.orientations:
            return preparation.orientations[key]
        orientation = float(np.asarray(self.model.orientation)[face])
        if solid >= 0:
            faces = self.model.topology.solid_faces[solid]
            signs = self.model.topology.solid_face_orientations[solid]
            orientation *= signs[faces.index(face)]
        if preparation is not None:
            preparation.orientations[key] = orientation
        return orientation

    def _project_one(
        self,
        dimension: int,
        index: int,
        query: np.ndarray,
        occurrence_path: tuple[str, ...] | None,
        /,
        *,
        enclosures: dict[int, TrimEnclosures] | None = None,
        lifts: dict[tuple[int, int], bool] | None = None,
        boxes: dict[int, np.ndarray] | None = None,
        distance_threshold: float | None = None,
        angle_bounds: dict[int, tuple[float, float] | None] | None = None,
        defer_frame: bool = False,
        batch_points: bool = False,
        preparation: _ProjectionPreparation | None = None,
        _occurrence: _Occurrence | None = None,
        _targets: tuple[_Occurrence, ...] | None = None,
    ) -> _Hit:
        count = self.entity_counts[dimension]
        if index < 0 or index >= count:
            raise ValueError("Entity index lies outside its B-Rep dimension.")
        if _occurrence is not None:
            targets = (_occurrence,)
        elif _targets is not None:
            targets = _targets
        else:
            targets = self._target_occurrences(dimension, index, occurrence_path)
        if not targets:
            return _failed(self.ambient_dimension)
        hits: list[_Hit] = []
        for occurrence in targets:
            rotation = np.asarray(occurrence.rotation, dtype=np.float64)
            translation = np.asarray(occurrence.translation, dtype=np.float64)
            local = binary64_matmul(rotation.T, query - translation)
            if not np.all(np.isfinite(local)):
                hits.append(_unresolved(dimension, index, occurrence.path))
                continue
            local_error = 0.0
            if occurrence.exact_matrix is not None:
                raw_m = occurrence.exact_matrix
                q_exact = tuple(Fraction.from_float(float(v)) for v in query)
                shifted_exact = tuple(q_exact[i] - raw_m[i][3] for i in range(3))
                local_exact = tuple(
                    sum(
                        (raw_m[k][i] * shifted_exact[k] for k in range(3)),
                        Fraction(0),
                    )
                    for i in range(3)
                )
                diff_sq = sum(
                    (
                        (local_exact[i] - Fraction.from_float(float(local[i]))) ** 2
                        for i in range(3)
                    ),
                    Fraction(0),
                )
                if diff_sq > 0:
                    local_error = fraction_endpoint(
                        fraction_sqrt_interval(diff_sq)[1],
                        upper=True,
                        saturate=True,
                    )
            if dimension == BRepEntityDimension.VERTEX:
                point = np.asarray(
                    self.model.geometry.vertex_points[index], dtype=np.float64
                )
                lower, upper = _distance_bounds(local, point)
                hit = _Hit(
                    dimension,
                    index,
                    point,
                    _NAN2.copy(),
                    lower,
                    upper,
                    _UNIQUE,
                    _NAN3.copy(),
                    _NAN_FRAME3.copy(),
                    occurrence.path,
                )
            elif dimension == BRepEntityDimension.EDGE:
                defer_point = False
                carrier = self.model.geometry.edge_curves[index]
                if (
                    batch_points
                    and preparation is not None
                    and len(targets) == 1
                    and carrier >= 0
                ):
                    curve = self.model.geometry.curves[carrier]
                    if isinstance(curve, (LineCurve, ExactLineCurve, CircleCurve)):
                        if carrier not in preparation.curve_programs:
                            preparation.curve_programs[carrier] = prepare_host_program(
                                lambda value: curve.evaluate(value[0]), 1
                            )
                        defer_point = preparation.curve_programs[carrier] is not None
                hit = _line_curve_hit(
                    self.model,
                    index,
                    local,
                    occurrence.path,
                    self.policy,
                    distance_threshold=distance_threshold,
                    preparation=preparation,
                    defer_point=defer_point,
                )
            elif dimension == BRepEntityDimension.FACE:
                prepared = None
                if preparation is not None:
                    prepared = preparation.faces.get(index)
                    if prepared is None:
                        prepared = _prepare_face(self.model, index)
                        preparation.faces[index] = prepared
                hit = _project_face(
                    self.model,
                    index,
                    local,
                    occurrence.path,
                    self._face_orientation(
                        index, occurrence.solid, preparation=preparation
                    ),
                    self.policy,
                    embedding=None,
                    affine_frame=self.affine_projection_frames[index],
                    enclosures=enclosures,
                    lifts=lifts,
                    boxes=boxes,
                    distance_threshold=distance_threshold,
                    angle_bounds=angle_bounds,
                    defer_frame=defer_frame and len(targets) == 1,
                    defer_candidate=(
                        batch_points
                        and len(targets) == 1
                        and occurrence.rotation == _IDENTITY_ROTATION
                        and occurrence.translation == _ZERO_TRANSLATION
                    ),
                    prepared=prepared,
                    preparation=preparation,
                )
                if hit.status == _UNRESOLVED and not (
                    distance_threshold is not None and hit.lower > distance_threshold
                ):
                    source_box = (
                        np.asarray(self.entity_boxes[sum(self.entity_counts[:2]) + index])
                        if occurrence.rotation
                        == ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
                        and occurrence.translation == (0.0, 0.0, 0.0)
                        else None
                    )
                    hit = _bounded_unresolved_face(
                        self.model, index, local, hit, source_box
                    )
            else:
                return _failed(self.ambient_dimension)
            if hit.status not in (_FAILED, _UNRESOLVED) and occurrence.path:
                point = (
                    binary64_matmul(rotation, hit.point) + translation
                    if np.all(np.isfinite(hit.point))
                    else hit.point
                )
                normal = (
                    binary64_matmul(rotation, hit.normal)
                    if np.all(np.isfinite(hit.normal))
                    else hit.normal
                )
                tangents = _map_frame(hit.tangents, rotation.T)
                hit_lower = (
                    max(0.0, float(np.nextafter(hit.lower - local_error, -np.inf)))
                    if local_error > 0.0
                    else hit.lower
                )
                hit_upper = (
                    float(np.nextafter(hit.upper + local_error, np.inf))
                    if local_error > 0.0
                    else hit.upper
                )
                hit = _Hit(
                    hit.dimension,
                    hit.index,
                    point,
                    hit.parameters,
                    hit_lower,
                    hit_upper,
                    hit.status,
                    normal,
                    tangents,
                    occurrence.path,
                    hit.piece_id,
                    hit.root_id,
                    hit.pending_frame,
                    hit.pending_point,
                    hit.unrealized_candidate,
                )
            hits.append(hit)
        if len(hits) == 1:
            hit = hits[0]
            return hit
        if any(hit.status in (_FAILED, _UNRESOLVED) for hit in hits):
            return _unresolved(dimension, index)
        best = min(hits, key=lambda value: value.upper)
        tied = [
            hit
            for hit in hits
            if hit is not best
            and hit.lower <= best.upper + self.policy.ambiguity_tolerance
            and (
                hit.path != best.path
                or (
                    np.all(np.isfinite(hit.point))
                    and np.all(np.isfinite(best.point))
                    and binary64_norm(hit.point - best.point)
                    > self.policy.ambiguity_tolerance
                )
            )
        ]
        if tied:
            return _Hit(
                best.dimension,
                best.index,
                best.point,
                best.parameters,
                min(hit.lower for hit in hits),
                best.upper,
                _AMBIGUOUS,
                best.normal,
                best.tangents,
                best.path,
                best.piece_id,
                best.root_id,
            )
        return _Hit(
            best.dimension,
            best.index,
            best.point,
            best.parameters,
            min(hit.lower for hit in hits),
            best.upper,
            best.status,
            best.normal,
            best.tangents,
            best.path,
            best.piece_id,
            best.root_id,
        )

    def _result(self, queries: np.ndarray, hits: list[_Hit], /) -> BRepProjectionResult:
        dimensions = np.asarray([hit.dimension for hit in hits], dtype=np.int8)
        indices = np.asarray([hit.index for hit in hits], dtype=np.int64)
        points_3d = np.stack([hit.point for hit in hits]) if hits else np.empty((0, 3))
        parameters = (
            np.stack([hit.parameters for hit in hits]) if hits else np.empty((0, 2))
        )
        lower = np.asarray([hit.lower for hit in hits], dtype=np.float64)
        upper = np.asarray([hit.upper for hit in hits], dtype=np.float64)
        status = np.asarray([hit.status for hit in hits], dtype=np.int8)
        normals_3d = np.stack([hit.normal for hit in hits]) if hits else np.empty((0, 3))
        tangents_3d = (
            np.stack([hit.tangents for hit in hits]) if hits else np.empty((0, 2, 3))
        )
        if self.embedding is None:
            points, normals, tangents = points_3d, normals_3d, tangents_3d
        else:
            points = np.full((len(hits), 2), np.nan, dtype=np.float64)
            finite_points = np.all(np.isfinite(points_3d), axis=1)
            if np.any(finite_points):
                points[finite_points] = self.embedding.to_planar(points_3d[finite_points])
                for row in np.flatnonzero(finite_points):
                    upper[row] = max(
                        upper[row], _exact_point_distance_upper(queries[row], points[row])
                    )
            normals = np.full((len(hits), 2), np.nan, dtype=np.float64)
            tangents = _map_frame(
                tangents_3d,
                np.stack((self.embedding.x_axis, self.embedding.y_axis), axis=1),
            )
        occurrence_paths = tuple(hit.path for hit in hits)
        return BRepProjectionResult(
            self.source_id,
            self.source_revision,
            dimensions,
            indices,
            queries,
            points,
            parameters,
            upper,
            status,
            normals,
            tangents,
            distance_lower_bounds=lower,
            frame_id=self.frame_id,
            occurrence_paths=occurrence_paths,
        )

    def project(
        self,
        points: ArrayLike,
        dimensions: ArrayLike,
        indices: ArrayLike,
        /,
        *,
        occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
    ) -> BRepProjectionResult:
        return self._project_prepared(
            points,
            dimensions,
            indices,
            occurrence_paths=occurrence_paths,
            preparation=self._prepare_project(),
        )

    def _prepare_project(self) -> _ProjectionPreparation:
        return _ProjectionPreparation(self.model, self._source_edge_boxes())

    def _project_prepared(
        self,
        points: ArrayLike,
        dimensions: ArrayLike,
        indices: ArrayLike,
        /,
        *,
        occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
        preparation: _ProjectionPreparation,
    ) -> BRepProjectionResult:
        if preparation.model is not self.model:
            raise ValueError(
                "Projection preparation belongs to a different source model."
            )
        queries = np.asarray(points, dtype=np.float64)
        dims = np.asarray(dimensions)
        rows = np.asarray(indices)
        if (
            queries.ndim != 2
            or queries.shape[1] != self.ambient_dimension
            or not np.all(np.isfinite(queries))
        ):
            raise ValueError("Projection queries must be finite ambient points.")
        if not np.issubdtype(dims.dtype, np.integer) or not np.issubdtype(
            rows.dtype, np.integer
        ):
            raise TypeError("Projection dimensions and indices must be integer arrays.")
        if dims.shape != (queries.shape[0],) or rows.shape != dims.shape:
            raise ValueError(
                "Projection dimensions and indices must align with query rows."
            )
        if np.any((dims < 0) | (dims > 2)):
            raise ValueError(
                "Projection dimensions must select vertices, edges, or faces."
            )
        if occurrence_paths is not None and (
            not isinstance(occurrence_paths, tuple)
            or len(occurrence_paths) != queries.shape[0]
            or any(not isinstance(path, tuple) for path in occurrence_paths)
        ):
            raise ValueError("occurrence_paths must contain one tuple path per query.")
        requested = (
            (None,) * queries.shape[0] if occurrence_paths is None else occurrence_paths
        )
        world = self._world(queries)
        hits = []
        enclosures = preparation.enclosures
        lifts = preparation.lifts
        angle_bounds = preparation.angle_bounds
        boxes = preparation.boxes
        targets: dict[
            tuple[int, int, tuple[str, ...] | None], tuple[_Occurrence, ...]
        ] = {}
        for row, (dimension, index) in enumerate(zip(dims, rows, strict=True)):
            if row % 64 == 0:
                for trim_cache in enclosures.values():
                    trim_cache.retain_coarse()
            patch = (
                self.model.patches[int(index)]
                if int(dimension) == 2 and 0 <= int(index) < len(self.model.patches)
                else None
            )
            selected_targets = None
            if (
                occurrence_paths is None
                and 0 <= int(index) < self.entity_counts[int(dimension)]
            ):
                key = (int(dimension), int(index), None)
                selected_targets = targets.get(key)
                if selected_targets is None:
                    selected_targets = self._target_occurrences(*key)
                    targets[key] = selected_targets
            hits.append(
                self._project_one(
                    int(dimension),
                    int(index),
                    world[row],
                    requested[row],
                    enclosures=enclosures,
                    lifts=lifts,
                    boxes=boxes,
                    angle_bounds=angle_bounds,
                    preparation=preparation,
                    _targets=selected_targets,
                    batch_points=True,
                    defer_frame=(
                        isinstance(
                            patch, (ConePatch, CylinderPatch, SpherePatch, TorusPatch)
                        )
                        or (
                            isinstance(patch, RevolutionSurface)
                            and isinstance(patch.curve, (LineCurve, ExactLineCurve))
                        )
                    ),
                )
            )
        pending_points: dict[tuple[int, int], list[int]] = {}
        for row, hit in enumerate(hits):
            if hit.pending_point and hit.dimension == 1:
                carrier = self.model.geometry.edge_curves[hit.index]
                pending_points.setdefault((1, carrier), []).append(row)
            elif hit.pending_point and hit.dimension == 2:
                face = hit.index
                patch = self.model.patches[face]
                if isinstance(patch, _HOST_FAST_PATCHES):
                    pending_points.setdefault((2, face), []).append(row)
                else:
                    if face not in preparation.patch_programs:
                        preparation.patch_programs[face] = _cached_patch_program(patch)
                    if preparation.patch_programs[face] is not None:
                        pending_points.setdefault((2, face), []).append(row)
        for (dimension, source), selected in pending_points.items():
            parameters = np.asarray(
                [hits[row].parameters[:dimension] for row in selected],
                dtype=np.float64,
            )
            if dimension == 2 and isinstance(
                self.model.patches[source], _HOST_FAST_PATCHES
            ):
                values = eval_surface_patch_host(self.model.patches[source], parameters)
            else:
                program = (
                    preparation.curve_programs[source]
                    if dimension == 1
                    else preparation.patch_programs[source]
                )
                if program is None:
                    raise RuntimeError("Missing prepared projection point program.")
                values = evaluate_host_program(program, parameters)
            for row, value in zip(selected, values, strict=True):
                value = np.asarray(value, dtype=np.float64)
                hit = hits[row]
                key = (dimension, hit.index, hit.path)
                occurrences = targets.get(key)
                if occurrences is None:
                    occurrences = self._target_occurrences(*key)
                    targets[key] = occurrences
                occurrence = occurrences[0]
                if occurrence.path:
                    value = binary64_matmul(
                        np.asarray(occurrence.rotation, dtype=np.float64), value
                    ) + np.asarray(occurrence.translation, dtype=np.float64)
                hits[row] = replace(
                    hit,
                    point=value,
                    upper=max(hit.upper, _exact_point_distance_upper(world[row], value)),
                    pending_point=False,
                    unrealized_candidate=False,
                )
        for row, hit in enumerate(hits):
            if hit.unrealized_candidate:
                raise RuntimeError(f"Unrealized projection candidate at row {row}.")
        # Frame values enter result identities and regularity decisions. Native
        # interval representatives are batch-independent; unsupported patches
        # retain one fixed-shape JAX evaluation per item.
        pending: dict[int, list[int]] = {}
        for row, hit in enumerate(hits):
            if hit.pending_frame:
                pending.setdefault(hit.index, []).append(row)
        for face, selected in pending.items():
            patch = self.model.patches[face]
            parameters = np.asarray(
                [hits[row].parameters for row in selected], dtype=np.float64
            )
            if isinstance(patch, _HOST_FAST_PATCHES):
                jacobians: np.ndarray | tuple[np.ndarray, ...] = (
                    eval_surface_patch_jacobian_host(patch, parameters)
                )
                batch_frames_ready = True
            else:
                if face not in preparation.frame_programs:
                    preparation.frame_programs[face] = _cached_frame_program(patch)
                program = preparation.frame_programs[face]
                if program is None:
                    jacobians = tuple(
                        np.asarray(_patch_jacobian(patch, jnp.asarray(parameter)))
                        for parameter in parameters
                    )
                    batch_frames_ready = False
                else:
                    jacobians = evaluate_host_program(program, parameters)
                    batch_frames_ready = True
            bounds = preparation.faces[face].bounds
            frames = None
            first_path = hits[selected[0]].path
            if batch_frames_ready and all(
                hits[row].path == first_path for row in selected
            ):
                key = (2, face, first_path)
                occurrences = targets.get(key)
                if occurrences is None:
                    occurrences = self._target_occurrences(*key)
                    targets[key] = occurrences
                orientation = self._face_orientation(
                    face, occurrences[0].solid, preparation=preparation
                )
                frames = _regular_face_frames(
                    np.asarray(jacobians, dtype=np.float64), orientation
                )
            for position, (row, jacobian) in enumerate(
                zip(selected, jacobians, strict=True)
            ):
                hit = hits[row]
                key = (2, face, hit.path)
                occurrences = targets.get(key)
                if occurrences is None:
                    occurrences = self._target_occurrences(*key)
                    targets[key] = occurrences
                occurrence = occurrences[0]
                if frames is not None and frames[0][position]:
                    normal, tangents, regular = (
                        frames[1][position],
                        frames[2][position],
                        True,
                    )
                else:
                    normal, tangents, regular = _face_normal_and_frame(
                        patch,
                        hit.parameters,
                        self._face_orientation(
                            face, occurrence.solid, preparation=preparation
                        ),
                        embedding=None,
                        profile_interval=(float(bounds[0, 1]), float(bounds[1, 1])),
                        jacobian=np.asarray(jacobian, dtype=np.float64),
                    )
                if occurrence.path:
                    rotation = np.asarray(occurrence.rotation, dtype=np.float64)
                    normal = (
                        binary64_matmul(rotation, normal)
                        if np.all(np.isfinite(normal))
                        else normal
                    )
                    tangents = _map_frame(tangents, rotation.T)
                hits[row] = replace(
                    hit,
                    normal=normal,
                    tangents=tangents,
                    status=hit.status if regular else _SINGULAR,
                    pending_frame=False,
                )
        return self._result(queries, hits)

    def project_boundary(
        self,
        points: ArrayLike,
        /,
        *,
        entity_ids: tuple[str, ...] | None = None,
        occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
    ) -> BRepProjectionResult:
        """Project to the complete source boundary or an exact entity scope."""
        queries = np.asarray(points, dtype=np.float64)
        if (
            queries.ndim != 2
            or queries.shape[1] != self.ambient_dimension
            or not np.all(np.isfinite(queries))
        ):
            raise ValueError("Boundary projection queries must be finite ambient points.")
        if entity_ids is None:
            candidates = self.boundary_entities
        else:
            if not isinstance(entity_ids, tuple) or any(
                not isinstance(value, str) or not value or value.strip() != value
                for value in entity_ids
            ):
                raise TypeError(
                    "entity_ids must be a tuple of canonical source entity IDs."
                )
            if len(set(entity_ids)) != len(entity_ids):
                raise ValueError("entity_ids must not repeat a source entity.")
            by_id = {value.entity_id: value for value in self.boundary_entities}
            unknown = tuple(value for value in entity_ids if value not in by_id)
            if unknown:
                raise ValueError(f"entity_ids do not belong to this source: {unknown!r}.")
            candidates = tuple(by_id[value] for value in entity_ids)
        if occurrence_paths is not None and (
            not isinstance(occurrence_paths, tuple)
            or len(occurrence_paths) != queries.shape[0]
            or any(
                not isinstance(path, tuple)
                or any(not isinstance(part, str) or not part for part in path)
                for path in occurrence_paths
            )
        ):
            raise ValueError(
                "occurrence_paths must contain one exact path tuple per query."
            )
        known_paths = {value.path for value in self.occurrences}
        if occurrence_paths is not None and any(
            path not in known_paths and path != () for path in occurrence_paths
        ):
            raise ValueError("occurrence_paths must select an occurrence of this source.")
        world = self._world(queries)
        hits: list[_Hit] = []
        enclosures: dict[int, TrimEnclosures] = {}
        lifts: dict[tuple[int, int], bool] = {}
        angle_bounds: dict[int, tuple[float, float] | None] = {}
        boxes = self._source_edge_boxes()
        for row, query in enumerate(world):
            if row % 64 == 0:
                for trim_cache in enclosures.values():
                    trim_cache.retain_coarse()
            path = None if occurrence_paths is None else occurrence_paths[row]
            eligible = tuple(
                entity for entity in candidates if path is None or entity.path == path
            )
            if not eligible:
                if path is not None and candidates:
                    raise ValueError(
                        "occurrence_path does not own the selected source entities."
                    )
                hits.append(_failed(self.ambient_dimension))
                continue
            projected: list[_Hit] = []
            unresolved: list[_Hit] = []
            for entity in eligible:
                hit = self._project_one(
                    entity.dimension,
                    entity.index,
                    query,
                    entity.path,
                    enclosures=enclosures,
                    lifts=lifts,
                    boxes=boxes,
                    angle_bounds=angle_bounds,
                )
                if hit.status == _UNRESOLVED:
                    unresolved.append(hit)
                elif hit.status != _FAILED:
                    projected.append(hit)
            if unresolved:
                hits.append(unresolved[0])
                continue
            if not projected:
                hits.append(_failed(self.ambient_dimension))
                continue
            best = min(projected, key=lambda hit: hit.upper)
            lower = min(hit.lower for hit in projected)
            overlaps = [
                hit
                for hit in projected
                if hit is not best
                and hit.lower <= best.upper + self.policy.ambiguity_tolerance
                and best.lower <= hit.upper + self.policy.ambiguity_tolerance
                and (
                    hit.dimension != best.dimension
                    or hit.index != best.index
                    or hit.path != best.path
                )
            ]
            status = (
                _AMBIGUOUS if overlaps and best.status != _NON_ISOLATED else best.status
            )
            hits.append(
                _Hit(
                    best.dimension,
                    best.index,
                    best.point,
                    best.parameters,
                    lower,
                    best.upper,
                    status,
                    best.normal,
                    best.tangents,
                    best.path,
                )
            )
        return self._result(queries, hits)

    def boundary_distance(self, points: np.ndarray, /) -> SourceBoundaryDistance:
        """Return certified physical distance bounds to this source boundary."""
        result = self.project_boundary(points)
        return SourceBoundaryDistance(
            np.asarray(result.distance_lower_bounds),
            np.asarray(result.residuals),
            "certified",
        )

    @staticmethod
    def _choose(
        candidates: list[_Hit],
        unresolved: list[_Hit],
        ambiguity_tolerance: float,
        ambient: int,
        /,
    ) -> _Hit:
        if not candidates:
            return unresolved[0] if unresolved else _failed(ambient)
        dimension = min(hit.dimension for hit in candidates)
        for hit in unresolved:
            if hit.dimension <= dimension:
                return hit
        candidates = [hit for hit in candidates if hit.dimension == dimension]
        best = min(candidates, key=lambda hit: hit.upper)
        ties = [
            hit
            for hit in candidates
            if hit is not best
            and hit.lower <= best.upper + ambiguity_tolerance
            and (
                hit.index != best.index
                or hit.path != best.path
                or (
                    np.all(np.isfinite(hit.point))
                    and np.all(np.isfinite(best.point))
                    and binary64_norm(hit.point - best.point) > ambiguity_tolerance
                )
            )
        ]
        if ties:
            return _Hit(
                best.dimension,
                best.index,
                best.point,
                best.parameters,
                min(hit.lower for hit in candidates),
                best.upper,
                _AMBIGUOUS,
                best.normal,
                best.tangents,
                best.path,
            )
        return _Hit(
            best.dimension,
            best.index,
            best.point,
            best.parameters,
            min(hit.lower for hit in candidates),
            best.upper,
            best.status,
            best.normal,
            best.tangents,
            best.path,
        )

    def classify(
        self,
        points: ArrayLike,
        /,
        *,
        tolerance: float,
        maximum_dimension: int = 2,
        groups: ArrayLike | None = None,
        allowed_groups: ArrayLike | None = None,
        allowed_dimensions: ArrayLike | None = None,
        allowed_indices: ArrayLike | None = None,
        allowed_occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
    ) -> BRepProjectionResult:
        """Choose the lowest-dimensional source entity within the tolerance.

        Unresolved entities at that dimension or below prevent a decision;
        higher-dimensional entities cannot replace an already proved candidate.
        """
        queries = np.asarray(points, dtype=np.float64)
        if (
            queries.ndim != 2
            or queries.shape[1] != self.ambient_dimension
            or not np.all(np.isfinite(queries))
        ):
            raise ValueError("Classification queries must be finite ambient points.")
        radius = positive_finite_float(tolerance, "tolerance")
        if isinstance(maximum_dimension, bool) or maximum_dimension not in (0, 1, 2):
            raise ValueError("maximum_dimension must be 0, 1, or 2.")

        restrictions = (
            groups,
            allowed_groups,
            allowed_dimensions,
            allowed_indices,
            allowed_occurrence_paths,
        )
        restricted = any(value is not None for value in restrictions)
        if restricted and any(value is None for value in restrictions):
            raise ValueError(
                "Occurrence-restricted classification requires groups, allowed groups, dimensions, indices, and paths."
            )
        group_values: np.ndarray | None = None
        allowed_values: dict[int, tuple[tuple[int, int, tuple[str, ...]], ...]] | None = (
            None
        )
        if restricted:
            if (
                groups is None
                or allowed_groups is None
                or allowed_dimensions is None
                or allowed_indices is None
                or allowed_occurrence_paths is None
            ):
                raise ValueError(
                    "Occurrence-restricted classification requires groups, allowed groups, dimensions, indices, and paths."
                )
            raw_groups = np.asarray(groups)
            raw_allowed_groups = np.asarray(allowed_groups)
            raw_dimensions = np.asarray(allowed_dimensions)
            raw_indices = np.asarray(allowed_indices)
            if any(
                not np.issubdtype(values.dtype, np.integer)
                for values in (
                    raw_groups,
                    raw_allowed_groups,
                    raw_dimensions,
                    raw_indices,
                )
            ):
                raise TypeError(
                    "Occurrence-restricted classification IDs must be integer arrays."
                )
            if (
                raw_groups.shape != (queries.shape[0],)
                or raw_allowed_groups.ndim != 1
                or raw_dimensions.shape != raw_allowed_groups.shape
                or raw_indices.shape != raw_allowed_groups.shape
                or len(allowed_occurrence_paths) != raw_allowed_groups.size
            ):
                raise ValueError(
                    "Occurrence-restricted classification filters must be row-aligned."
                )
            if not isinstance(allowed_occurrence_paths, tuple) or any(
                not isinstance(path, tuple)
                or any(not isinstance(part, str) or not part for part in path)
                for path in allowed_occurrence_paths
            ):
                raise TypeError(
                    "allowed_occurrence_paths must contain exact occurrence-path tuples."
                )
            if np.any((raw_dimensions < 0) | (raw_dimensions > 2)) or np.any(
                raw_indices < 0
            ):
                raise ValueError(
                    "Allowed entity dimensions and indices must select B-Rep entities."
                )
            if any(
                int(index) >= self.entity_counts[int(dimension)]
                for dimension, index in zip(raw_dimensions, raw_indices, strict=True)
            ):
                raise ValueError("Allowed entity index lies outside its B-Rep dimension.")
            group_values = raw_groups.astype(np.int64, copy=False)
            allowed_lists: dict[int, list[tuple[int, int, tuple[str, ...]]]] = {}
            for group, dimension, index, path in zip(
                raw_allowed_groups,
                raw_dimensions,
                raw_indices,
                allowed_occurrence_paths,
                strict=True,
            ):
                allowed_lists.setdefault(int(group), []).append(
                    (int(dimension), int(index), path)
                )
            allowed_values = {
                group: tuple(dict.fromkeys(values))
                for group, values in allowed_lists.items()
            }

        world = self._world(queries)
        offsets = np.cumsum((0,) + self.entity_counts)
        entity_boxes = np.asarray(self.entity_boxes)
        occurrence_by_path = {value.path: value for value in self.occurrences}
        # Classification only needs entities within its radius. Prepare exact
        # branch-chart enclosures once, rather than solving every implicit edge
        # closest-point problem for every unrelated mesh vertex. For placed
        # assemblies retain the general occurrence-aware projection path.
        identity_occurrences = all(
            np.array_equal(np.asarray(occurrence.rotation), np.eye(3))
            and np.array_equal(np.asarray(occurrence.translation), np.zeros(3))
            for occurrence in self.occurrences
        )
        branch_boxes = self._source_edge_boxes()
        if identity_occurrences:
            from ._intersection_curve import IntersectionCurve

            for edge, carrier in enumerate(self.model.geometry.edge_curves):
                if carrier < 0:
                    continue
                curve = self.model.geometry.curves[carrier]
                if not isinstance(curve, IntersectionCurve) or not curve.fully_certified:
                    continue
                first, last = np.asarray(
                    self.model.geometry.edge_ranges[edge], dtype=np.float64
                )
                cuts = (
                    float(first),
                    *(float(value) for value in range(floor(first) + 1, ceil(last))),
                    float(last),
                )
                try:
                    boxes = np.asarray(
                        tuple(
                            curve.bounding_box(start, end)
                            for start, end in zip(cuts[:-1], cuts[1:], strict=True)
                        ),
                        dtype=np.float64,
                    )
                except (NotImplementedError, ValueError, IntervalExtensionError):
                    continue
                if (
                    boxes.ndim == 3
                    and boxes.shape[1:] == (2, 3)
                    and boxes.shape[0] > 0
                    and np.all(np.isfinite(boxes))
                    and np.all(boxes[:, 0] <= boxes[:, 1])
                ):
                    branch_boxes[edge] = boxes

        def branch_is_far(edge: int, query: np.ndarray, /) -> bool:
            boxes = branch_boxes.get(edge)
            if boxes is None:
                return False
            closest = np.maximum(boxes[:, 0], np.minimum(query, boxes[:, 1]))
            distances = np.linalg.norm(closest - query, axis=1)
            scale = np.maximum(
                1.0,
                np.maximum(
                    np.max(np.abs(query)),
                    np.maximum(np.max(np.abs(closest), axis=1), distances),
                ),
            )
            lower = np.nextafter(
                distances - 64.0 * np.finfo(np.float64).eps * scale, -np.inf
            )
            return bool(np.all(lower > radius))

        hits: list[_Hit] = []

        def unresolved_is_near(hit: _Hit, query: np.ndarray, /) -> bool:
            box = entity_boxes[offsets[hit.dimension] + hit.index]
            if not np.all(np.isfinite(box)):
                return True
            if hit.path:
                occurrence = occurrence_by_path.get(hit.path)
                if occurrence is None:
                    return True
                if not (
                    np.array_equal(np.asarray(occurrence.rotation), np.eye(3))
                    and np.array_equal(np.asarray(occurrence.translation), np.zeros(3))
                ):
                    return True
            closest = np.clip(query, box[0], box[1])
            return _distance_bounds(query, closest)[0] <= radius

        def add_hit(
            hit: _Hit,
            query: np.ndarray,
            candidates: list[_Hit],
            unresolved: list[_Hit],
            /,
        ) -> None:
            if hit.status == _UNRESOLVED:
                if hit.lower <= radius and unresolved_is_near(hit, query):
                    unresolved.append(hit)
            elif hit.status == _NON_ISOLATED:
                if hit.upper <= radius:
                    candidates.append(hit)
            elif (
                hit.status
                in (
                    _UNIQUE,
                    _SEAM,
                    _AMBIGUOUS,
                    int(BRepProjectionStatus.SINGULAR),
                )
                and hit.upper <= radius
            ):
                candidates.append(hit)

        enclosures: dict[int, TrimEnclosures] = {}
        lifts: dict[tuple[int, int], bool] = {}
        angle_bounds: dict[int, tuple[float, float] | None] = {}
        for row, query in enumerate(world):
            if row % 64 == 0:
                for trim_cache in enclosures.values():
                    trim_cache.retain_coarse()
            candidates: list[_Hit] = []
            unresolved: list[_Hit] = []
            if group_values is None or allowed_values is None:
                entity_requests = (
                    (dimension, index, None)
                    for dimension in range(maximum_dimension + 1)
                    for index in range(self.entity_counts[dimension])
                )
            else:
                entity_requests = (
                    (dimension, index, path)
                    for dimension, index, path in allowed_values.get(
                        int(group_values[row]), ()
                    )
                    if dimension <= maximum_dimension
                )
            seen: set[tuple[int, int, tuple[str, ...] | None]] = set()
            selected_dimension = maximum_dimension + 1
            for dimension, index, path in entity_requests:
                if dimension > selected_dimension:
                    continue
                key = dimension, index, path
                if key in seen:
                    continue
                seen.add(key)
                if identity_occurrences and dimension == 2:
                    box = entity_boxes[offsets[dimension] + index]
                    if np.all(np.isfinite(box)):
                        closest = np.clip(query, box[0], box[1])
                        if _distance_bounds(query, closest)[0] > radius:
                            if path is not None:
                                self._target_occurrences(dimension, index, path)
                            continue
                if (
                    identity_occurrences
                    and dimension == 1
                    and branch_is_far(index, query)
                ):
                    if path is not None:
                        self._target_occurrences(dimension, index, path)
                    continue
                hit = self._project_one(
                    dimension,
                    index,
                    query,
                    path,
                    enclosures=enclosures,
                    lifts=lifts,
                    boxes=branch_boxes,
                    distance_threshold=radius,
                    angle_bounds=angle_bounds,
                )
                add_hit(hit, query, candidates, unresolved)
                if candidates:
                    selected_dimension = min(selected_dimension, candidates[-1].dimension)
            hits.append(
                self._choose(
                    candidates,
                    unresolved,
                    self.policy.ambiguity_tolerance,
                    self.ambient_dimension,
                )
            )
        return self._result(queries, hits)

    def _contains_solid(
        self,
        point: np.ndarray,
        solid: int,
        /,
        *,
        prepared: dict[
            int, tuple[_RevolutionProfile | None, tuple[_RayCarrier, ...] | None]
        ]
        | None = None,
        enclosures: dict[int, TrimEnclosures] | None = None,
    ) -> bool | None:
        """Exact ray-parity containment; ``None`` on the boundary or unsupported faces.

        Unsupported carriers or trims and a ray origin on (or float-undecidably
        near) a trimmed face refuse before any ray is cast. Otherwise rays follow
        the unbounded dense direction sequence `_containment_ray_directions` until
        one crosses every face transversally away from trim boundaries. For a
        point off the boundary the non-generic directions (tangent, through a
        trim edge, inside a face plane) form a closed nowhere-dense set, so the
        dense sequence reaches a decisive direction after finitely many rays.
        """
        cached = None if prepared is None else prepared.get(solid)
        if cached is None:
            profile = _closed_revolution_profile(self.model, solid)
            carriers = None if profile is not None else self._ray_carriers(solid)
            cached = (profile, carriers)
            if prepared is not None:
                prepared[solid] = cached
        profile, carriers = cached
        if profile is not None:
            return _revolution_profile_contains(profile, point)
        from .._rational import rational_vector

        if carriers is None:
            return None
        origin_values = rational_vector(np.asarray(point, dtype=np.float64))
        ray_origin = (origin_values[0], origin_values[1], origin_values[2])
        for face, carrier in carriers:
            if isinstance(carrier, _ExactTorus):
                if _torus_contains_origin(
                    self.model, face, carrier, ray_origin, enclosures=enclosures
                ):
                    return None
                continue
            if isinstance(carrier, _ExactCylinder):
                if _cylinder_contains_origin(
                    self.model, face, carrier, ray_origin, enclosures=enclosures
                ):
                    return None
                continue
            frame, _ = carrier
            projected = _project_affine_frame_exact(frame, ray_origin)
            if projected is None:
                return None
            if projected[2] == 0:
                uv = np.asarray(tuple(float(value) for value in projected[0]))
                if (
                    not np.all(np.isfinite(uv))
                    or _trim_classification(self.model, face, uv) != 0
                ):
                    return None
        for direction in _containment_ray_directions():
            parity = self._ray_parity(
                carriers, ray_origin, direction, enclosures=enclosures
            )
            if parity is not None:
                return bool(parity)
        raise AssertionError("the containment ray sequence is unbounded")

    def _ray_carriers(self, solid: int, /) -> tuple[_RayCarrier, ...] | None:
        """Exact ray carriers of every solid face, or ``None`` when unsupported."""
        from .._rational import rational_cross

        # A chart point beyond every trim curve: trims whose classification
        # refuses even there are structurally unsupported, not near-boundary.
        far = np.full((2,), 2.0**256, dtype=np.float64)
        carriers: list[_RayCarrier] = []
        for face in self.model.topology.solid_faces[solid]:
            patch = self.model.patches[face]
            if _trim_classification(self.model, face, far) is None:
                return None
            if isinstance(patch, TorusPatch):
                torus = _exact_torus(self.model, face)
                if torus is None:
                    return None
                carriers.append((face, torus))
                continue
            if isinstance(patch, (CylinderPatch, RevolutionSurface)):
                domain = self.model.trim_domains[face]
                if domain is None or domain.numeric_only:
                    return None
                cylinder = _exact_cylinder(self.model, face)
                if cylinder is None:
                    return None
                carriers.append((face, cylinder))
                continue
            if not (
                isinstance(patch, PlanePatch)
                or (
                    isinstance(patch, ExtrusionSurface)
                    and isinstance(patch.curve, (LineCurve, ExactLineCurve))
                )
            ):
                return None
            frame = self.affine_projection_frames[face]
            if frame is None or frame.factorization is None:
                return None
            carriers.append((face, (frame, rational_cross(frame.first, frame.second))))
        return tuple(carriers)

    def _ray_parity(
        self,
        carriers: Sequence[_RayCarrier],
        ray_origin: tuple[Fraction, Fraction, Fraction],
        ray_direction: tuple[Fraction, Fraction, Fraction],
        /,
        *,
        enclosures: dict[int, TrimEnclosures] | None = None,
    ) -> int | None:
        """Crossing parity of one exact ray, or ``None`` when it is not generic.

        The ray origin lies off every trimmed face (checked by `_contains_solid`).
        """
        crossings = 0
        for face, carrier in carriers:
            if isinstance(carrier, _ExactTorus):
                torus_crossings = _ray_torus_crossings(
                    self.model,
                    face,
                    carrier,
                    ray_origin,
                    ray_direction,
                    enclosures=enclosures,
                )
                if torus_crossings is None:
                    return None
                crossings += torus_crossings
                continue
            if isinstance(carrier, _ExactCylinder):
                cylinder_crossings = _ray_cylinder_crossings(
                    self.model,
                    face,
                    carrier,
                    ray_origin,
                    ray_direction,
                    enclosures=enclosures,
                )
                if cylinder_crossings is None:
                    return None
                crossings += cylinder_crossings
                continue
            frame, normal = carrier
            denominator = _exact_dot(normal, ray_direction)
            numerator = sum(
                (
                    value * (origin - query)
                    for value, origin, query in zip(
                        normal, frame.origin, ray_origin, strict=True
                    )
                ),
                Fraction(0),
            )
            if denominator == 0:
                if numerator == 0:
                    # The ray runs inside the face plane.
                    return None
                continue
            ray_parameter = numerator / denominator
            if ray_parameter <= 0:
                # Behind the origin, or the origin in the plane outside the face:
                # the ray leaves the plane at once.
                continue
            intersection = (
                ray_origin[0] + ray_parameter * ray_direction[0],
                ray_origin[1] + ray_parameter * ray_direction[1],
                ray_origin[2] + ray_parameter * ray_direction[2],
            )
            projected = _project_affine_frame_exact(frame, intersection)
            if projected is None:
                return None
            uv = np.asarray(tuple(float(value) for value in projected[0]))
            if not np.all(np.isfinite(uv)):
                return None
            trim = _trim_classification(self.model, face, uv)
            if trim is None or trim < 0:
                return None
            crossings += trim
        return crossings % 2

    def locate_solids(
        self,
        points: ArrayLike,
        /,
        *,
        occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
        solid_indices: ArrayLike | None = None,
    ) -> BRepProjectionResult:
        """Locate points, optionally restricting each query to one native solid.

        ``solid_indices`` supplies one definition-solid index per point. When
        paired with ``occurrence_paths``, both the index and path must match;
        an empty path selects that solid in the unplaced definition frame.
        Omitting the indices retains the unscoped location behavior.
        """
        queries = np.asarray(points, dtype=np.float64)
        if (
            queries.ndim != 2
            or queries.shape[1] != self.ambient_dimension
            or not np.all(np.isfinite(queries))
        ):
            raise ValueError("Solid-location queries must be finite ambient points.")
        if not self.entity_counts[3]:
            raise ValueError("The B-Rep source contains no solids.")
        if occurrence_paths is not None and (
            not isinstance(occurrence_paths, tuple)
            or len(occurrence_paths) != queries.shape[0]
            or any(not isinstance(path, tuple) for path in occurrence_paths)
        ):
            raise ValueError("occurrence_paths must contain one tuple path per query.")
        if solid_indices is None:
            selected_solids: tuple[int | None, ...] = (None,) * queries.shape[0]
        else:
            indices = np.asarray(solid_indices)
            if (
                indices.shape != (queries.shape[0],)
                or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0)
                or np.any(indices >= self.entity_counts[3])
            ):
                raise ValueError(
                    "solid_indices must contain one valid solid index per query."
                )
            selected_solids = tuple(int(index) for index in indices)
        requested = (
            (None,) * queries.shape[0] if occurrence_paths is None else occurrence_paths
        )
        world = self._world(queries)
        hits: list[_Hit] = []
        prepared: dict[
            int, tuple[_RevolutionProfile | None, tuple[_RayCarrier, ...] | None]
        ] = {}
        enclosures: dict[int, TrimEnclosures] = {}
        lifts: dict[tuple[int, int], bool] = {}
        angle_bounds: dict[int, tuple[float, float] | None] = {}
        boxes = self._source_edge_boxes()
        for row, (query, selected_path, selected_solid) in enumerate(
            zip(world, requested, selected_solids, strict=True)
        ):
            if row % 64 == 0:
                for trim_cache in enclosures.values():
                    trim_cache.retain_coarse()
            if selected_path == ():
                targets = tuple(
                    _Occurrence((), solid, _IDENTITY_ROTATION, _ZERO_TRANSLATION)
                    for solid in range(self.entity_counts[3])
                )
            else:
                targets = tuple(
                    occurrence
                    for occurrence in self.occurrences
                    if selected_path is None or occurrence.path == selected_path
                )
            if selected_path is not None and selected_path and not targets:
                raise ValueError("occurrence_path does not belong to the B-Rep source.")
            if selected_solid is not None:
                targets = tuple(
                    occurrence
                    for occurrence in targets
                    if occurrence.solid == selected_solid
                )
                if not targets:
                    raise ValueError(
                        "The requested solid index and occurrence_path must name a source solid."
                    )
            inside: list[_Hit] = []
            boundary: list[_Hit] = []
            unresolved: list[_Hit] = []
            for occurrence in targets:
                rotation = np.asarray(occurrence.rotation, dtype=np.float64)
                translation = np.asarray(occurrence.translation, dtype=np.float64)
                local = binary64_matmul(rotation.T, query - translation)
                if not np.all(np.isfinite(local)):
                    unresolved.append(_unresolved(3, occurrence.solid, occurrence.path))
                    continue
                face_hits = [
                    self._project_one(
                        BRepEntityDimension.FACE,
                        face,
                        query,
                        occurrence.path,
                        enclosures=enclosures,
                        boxes=boxes,
                        lifts=lifts,
                        distance_threshold=self.policy.classifier_tolerance,
                        angle_bounds=angle_bounds,
                        _occurrence=occurrence if selected_solid is not None else None,
                    )
                    for face in self.model.topology.solid_faces[occurrence.solid]
                ]
                near = [
                    hit
                    for hit in face_hits
                    if hit.status in (_UNIQUE, _SEAM, _AMBIGUOUS)
                    and hit.upper <= self.policy.classifier_tolerance
                ]
                if near:
                    face = min(near, key=lambda hit: hit.upper)
                    boundary.append(
                        _Hit(
                            3,
                            occurrence.solid,
                            face.point,
                            _NAN2.copy(),
                            face.lower,
                            face.upper,
                            _AMBIGUOUS,
                            face.normal,
                            face.tangents,
                            occurrence.path,
                        )
                    )
                    continue
                if any(
                    hit.status == _UNRESOLVED
                    and hit.lower <= self.policy.classifier_tolerance
                    for hit in face_hits
                ):
                    unresolved.append(_unresolved(3, occurrence.solid, occurrence.path))
                    continue
                contained = self._contains_solid(
                    local, occurrence.solid, prepared=prepared, enclosures=enclosures
                )
                if contained is None:
                    unresolved.append(_unresolved(3, occurrence.solid, occurrence.path))
                elif contained:
                    inside.append(
                        _Hit(
                            3,
                            occurrence.solid,
                            query,
                            _NAN2.copy(),
                            0.0,
                            0.0,
                            _UNIQUE,
                            _NAN3.copy(),
                            _NAN_FRAME3.copy(),
                            occurrence.path,
                        )
                    )
            if unresolved:
                hits.append(unresolved[0])
            elif boundary:
                hits.append(
                    self._choose(boundary, [], self.policy.ambiguity_tolerance, 3)
                )
            elif len(inside) > 1:
                first = inside[0]
                hits.append(
                    _Hit(
                        3,
                        first.index,
                        first.point,
                        first.parameters,
                        0.0,
                        0.0,
                        _AMBIGUOUS,
                        first.normal,
                        first.tangents,
                        first.path,
                    )
                )
            elif inside:
                hits.append(inside[0])
            else:
                hits.append(_failed(self.ambient_dimension))
        return self._result(queries, hits)


@checked
def prepare_brep_projection(
    model: BRepModel,
    /,
    *,
    policy: BRepProjectionPolicy | None = None,
    embedding: PlanarEmbedding | None = None,
) -> NativeBRepProjection:
    """Prepare source-native B-Rep projection without consulting a mesh or CAD engine."""
    policy_ = BRepProjectionPolicy() if policy is None else policy
    if not isinstance(policy_, BRepProjectionPolicy):
        raise TypeError("policy must be a BRepProjectionPolicy or None.")
    if embedding is not None and not isinstance(embedding, PlanarEmbedding):
        raise TypeError("embedding must be a PlanarEmbedding or None.")
    return NativeBRepProjection(model, policy_, embedding)


__all__ = [
    "NativeBRepProjection",
    "prepare_brep_projection",
]
