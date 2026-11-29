#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache, partial
from typing import final, Literal, Protocol, runtime_checkable, TYPE_CHECKING
from weakref import ref, ReferenceType

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..._bvh import bvh_overlap_pair_blocks, PackedBVH, prepare_bvh
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._meshcore import implicit_face_proposals
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier
from ...discretization._cell_geometry import (
    CellGeometrySpec,
    ScalarCoordinateElement,
)
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._cell_mesh import CellMesh
from ...discretization._coordinate_enclosure import (
    compose_expression,
    coordinate_map_expressions,
    CoordinateSourceBank,
    derivative,
    evaluate_expression,
    Expression,
    Polynomial,
    polynomial_bounds,
)
from ...discretization._exact_algebraic_geometry import (
    coefficient_endpoint,
    ExactScalar,
    RadicalElement,
    rational_coefficient,
)
from ...geometry._certificate import FieldRegularity
from ...geometry._contracts import CompiledGeometry
from ...geometry._embedding_state import MeshCertificateFinding
from ...geometry._interval_enclosure import (
    Interval as ArrayInterval,
    interval_acos,
    interval_add,
    interval_divide,
    interval_multiply,
    interval_sqrt,
    interval_square,
    interval_subtract,
    IntervalExtensionError,
    prepare_interval_function,
    PreparedIntervalFunction,
)
from ...geometry._mesh_certificates import MeshCertificateBinding
from ...geometry._rational import binary64_difference_magnitude, binary64_norm_upper
from ...geometry._source_boundary_records import (
    SourceBoundaryChartWitness,
    SourceBoundaryProjectionQuery,
    SourceProjectionStatus,
)
from ...linalg._exact import (
    ExactRationalAlgebraicFactorization,
    factor_exact_rational_algebraic,
)
from ...typing import ConvertibleToArray
from .._source_identity import source_entity_id
from ._adaptive_discovery import (
    _evaluate_interval_boxes,
    _FieldEnclosures,
    _root_on_edges,
    AdaptiveImplicitBoundarySource,
    AdaptiveImplicitBoxIssue,
    AdaptiveImplicitCover,
    AdaptiveImplicitSurface,
)
from ._analytic_profile import AnalyticImplicitProfile
from ._chart_restriction import (
    certify_implicit_chart_restriction,
    CHART_ROW_COLUMNS,
    ImplicitChartPremise,
    ImplicitChartRestriction,
    ImplicitChartRows,
    ValidatedImplicitChartParent,
)


if TYPE_CHECKING:
    from ...geometry._source_fidelity import ValidatedSourceFidelityWitness
    from ...geometry._source_fidelity_certificate import SourceFidelityCertificate
type Interval = tuple[float, float]
type GridCorner = tuple[int, int, int]
type GridEdge = tuple[GridCorner, GridCorner]
type SourceCellKey = tuple[int, int, int, int]
type RootEdgeTriangle = tuple[GridEdge, GridEdge, GridEdge]
type ReferencePoint = tuple[Fraction, ...]
type ExactReferencePoint = tuple[ExactScalar, ...]


def _exact_reference_scalar(value: object, /) -> ExactScalar:
    if isinstance(value, (Fraction, RadicalElement)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating)):
        scalar = float(value)
        if math.isfinite(scalar):
            return Fraction.from_float(scalar)
        raise ValueError("Target reference coordinates must be finite.")
    raise TypeError(
        "Target reference coordinates require exact scalars or authored floats."
    )


type ReferenceTriangle = tuple[ReferencePoint, ReferencePoint, ReferencePoint]
type TrianglePoint = tuple[Fraction, Fraction]
type TriangleReference = tuple[TrianglePoint, TrianglePoint, TrianglePoint]
type _BarycentricSolver = tuple[
    tuple[int, int], ExactRationalAlgebraicFactorization[RadicalElement]
]
type SplitTriangles = tuple[
    TriangleReference,
    TriangleReference,
    TriangleReference,
    TriangleReference,
]
type Polynomial3 = tuple[Polynomial, Polynomial, Polynomial]
type IntervalVector2 = tuple[Interval, Interval]
type IntervalMatrix2 = tuple[IntervalVector2, IntervalVector2]
type FractionMatrix2 = tuple[
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
]
type IntervalVector3 = tuple[Interval, Interval, Interval]
type IntervalMatrix3 = tuple[IntervalVector3, IntervalVector3, IntervalVector3]
type IntervalDerivative3x2 = tuple[
    IntervalVector2,
    IntervalVector2,
    IntervalVector2,
]
type RootCorner = tuple[GridEdge, np.ndarray, float] | None


@runtime_checkable
class _AdaptiveImplicitBoundaryCarrier(SourceBoundaryProjectionQuery, Protocol):
    @property
    def adaptive_source(self) -> AdaptiveImplicitBoundarySource: ...

    @property
    def authoring_profile(self) -> AnalyticImplicitProfile | None: ...

    def require_current(self, /) -> None: ...


type AdaptiveImplicitSourceQuery = (
    AdaptiveImplicitBoundarySource | _AdaptiveImplicitBoundaryCarrier
)


@dataclass(frozen=True, slots=True)
class _PieceProof:
    triangle: TriangleReference
    solver: _BarycentricSolver
    maximum_root_parameter: float
    root_parameter_bound: float
    field_residual: Interval
    target_to_source: Interval
    normal_deviation: Interval
    chart_jacobian_lower: float
    source_gradient_lower: float
    source_gradient_upper: float
    directional_derivative_lower: float
    directional_derivative_upper: float
    target_jacobian: IntervalMatrix2
    # Enclosure of the target-map derivative DP over the piece.
    target_derivatives: IntervalDerivative3x2
    # DP K over the piece for a conditioned face (see `_tangent_conditioner`).
    conditioned_derivatives: IntervalDerivative3x2 | None
    # Enclosure of the piece's target points P.
    target_box: IntervalVector3
    # Enclosure of grad f over the piece's target box.
    source_gradient: IntervalVector3
    # Certified normal-line root parameters of every target point of the piece.
    root_parameters: Interval
    # Enclosure of the lifted points P + t grad f(P) over the piece.
    root_box: IntervalVector3


type _PieceOutcome = tuple[_PieceProof | None, str, bool]
type _PieceProver = Callable[[Sequence[TriangleReference]], tuple[_PieceSteps, ...]]


# How one face's target-to-zero-set distance is bounded: by its interval
# root chart over boxes the field program proves smooth, or, where the face
# meets a crease of a non-smooth field, by the retained root witnesses.
type ImplicitChartBound = Literal["root_chart", "root_witness"]


@dataclass(frozen=True, slots=True)
class ImplicitRootChartEvidence:
    """Recomputable whole-face evidence for one adaptive implicit root chart.

    ``bound`` names the region kind: a ``root_witness`` face carries a
    certified upper distance bound from root witnesses but no chart, so its
    Jacobian, injectivity, gradient and normal fields prove nothing.
    """

    row: int
    target_cell_global_id: int
    target_entity_global_id: int
    target_local_entity_index: int
    source_cell_key: SourceCellKey
    root_edge_keys: RootEdgeTriangle
    status: str
    field_residual_bound: float
    target_to_root_lower_bound: float
    target_to_root_bound: float
    source_normal_deviation_bounds: Interval
    chart_jacobian_lower: float
    chart_injectivity_margin: float
    source_gradient_lower: float
    detail: str
    bound: ImplicitChartBound = "root_chart"


@dataclass(frozen=True, slots=True)
class _PreparedFace:
    row: int
    block_index: int
    cell_row: int
    cell_global_id: int
    entity_global_id: int
    local_entity_index: int
    source_cell_key: SourceCellKey
    root_edge_keys: RootEdgeTriangle
    reference_corners: ReferenceTriangle
    reference_solver: _BarycentricSolver
    source_parameters: TriangleReference
    cell_expressions: Polynomial3
    face_expressions: Polynomial3
    face_enclosure: _FaceEnclosure
    pieces: tuple[_PieceProof, ...]
    root_corner_points: tuple[RootCorner, ...]
    projected_axes: tuple[int, int, int]
    orientation: int
    maximum_root_parameter: float
    evidence: ImplicitRootChartEvidence
    identity_key: bytes | None


@dataclass(frozen=True, slots=True)
class ImplicitRootChartPoint:
    """One certified local source-root lift; not a global closest-point result."""

    point: np.ndarray
    displacement_upper: float
    root_error: float
    source_cell_key: SourceCellKey
    root_edge_keys: RootEdgeTriangle
    status: str


class AdaptiveImplicitRootChartMap:
    """Whole-face target-to-root map over a retained adaptive scaffold triangle.

    The lift follows the scalar-field gradient line through the target point.
    Its local root is isolated by a monotone interval tube, but is deliberately
    not described as the globally closest point. The direction is a deterministic
    function of the physical point, so adjacent target facets share the same map
    wherever their full coordinate maps agree.
    """

    def __init__(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: AdaptiveImplicitSourceQuery,
        witness: SourceBoundaryChartWitness,
        frame_id: str,
        faces: tuple[_PreparedFace, ...],
        bounds: _FieldEnclosures,
        tolerance: float | None,
        maximum_normal_deviation: float | None,
        surface: AdaptiveImplicitSurface,
        hessian_program: PreparedIntervalFunction,
        branches: bool,
        /,
    ) -> None:
        self.mesh = mesh
        self.geometry = geometry
        self.source = source
        self.witness = witness
        self.frame_id = canonical_identifier(frame_id, "frame_id")
        self.source_id = str(source.source_id)
        self.source_revision = str(source.source_revision)
        self.mesh_id = mesh.mesh_id
        self.topology_id = mesh.topology_id
        self.geometry_id = cell_geometry_id(geometry)
        self.chart_evidence = tuple(face.evidence for face in faces)
        self._faces = faces
        # Minted only after this live map's own proof preparation finishes.
        self._coverage_owner: ReferenceType[AdaptiveImplicitRootChartMap] | None = None
        self._coverage_faces: tuple[_PreparedFace, ...] | None = None
        self._bounds = bounds
        self._surface = surface
        self._hessian_program = hessian_program
        # Whether proofs must decide every branch of a non-smooth field.
        self._branches = branches
        # Set by the preparation: every row's own proof evidence, and how many
        # rows took a parent's evidence by identity.
        self.chart_rows: ImplicitChartRows | None = None
        self.reused_row_count = 0
        self.tolerance = tolerance
        self.maximum_normal_deviation = maximum_normal_deviation
        # Root intervals and derivative margins are recomputed diagnostics.
        # Identity binds the exact operands, requested claim, and proved route.
        self.witness_id = canonical_fingerprint(
            {
                "kind": "adaptive-implicit-root-chart-map",
                "source": (self.source_id, self.source_revision, self.frame_id),
                "mesh": (self.mesh_id, self.topology_id, self.geometry_id),
                "controls": (self.tolerance, self.maximum_normal_deviation),
                "chart_witness": witness.witness_id,
                "evidence": tuple(
                    (
                        row.status,
                        row.source_cell_key,
                        row.root_edge_keys,
                        row.bound,
                    )
                    for row in self.chart_evidence
                ),
            }
        )

    @property
    def status(self) -> str:
        return (
            "certified"
            if all(row.status == "certified" for row in self.chart_evidence)
            else "unresolved"
        )

    def project_target(
        self,
        row: int,
        target_cell_reference: ConvertibleToArray | Sequence[ExactScalar],
        /,
    ) -> ImplicitRootChartPoint:
        return self.project_targets((row,), (target_cell_reference,))[0]

    def project_targets(
        self,
        rows: Sequence[int],
        target_cell_references: Sequence[ConvertibleToArray | Sequence[ExactScalar]],
        /,
    ) -> tuple[ImplicitRootChartPoint, ...]:
        """Lift many full target-cell reference points; each lift is the single-point lift.

        The interval queries of all lifts run batched, which leaves every lift
        unchanged; a point shared by several queries is lifted once.
        """
        if len(rows) != len(target_cell_references):
            raise ValueError("rows and target_cell_references must align.")
        results: list[ImplicitRootChartPoint | None] = []
        lifts: list[tuple[np.ndarray, _PreparedFace, float]] = []
        lift_rows: list[int] = []
        for row, target_cell_reference in zip(rows, target_cell_references, strict=True):
            query = self._target_query(row, target_cell_reference)
            if isinstance(query, ImplicitRootChartPoint):
                results.append(query)
                continue
            lift_rows.append(len(results))
            results.append(None)
            lifts.append(query)
        for index, lifted in zip(
            lift_rows,
            _lift_points(self._surface, self.frame_id, self._bounds, lifts),
            strict=True,
        ):
            results[index] = lifted
        return tuple(result for result in results if result is not None)

    def excludes_point(
        self,
        rows: Sequence[int],
        point: np.ndarray,
        error: float,
        /,
    ) -> tuple[bool, ...]:
        """Decide per certified face that no chart point lifts within ``error`` of ``point``.

        A piece is excluded when the distance lower bound from ``point`` to its
        root box (the enclosure of its lifted points) exceeds ``error``.
        Starting from the prepared pieces, only pieces that are not
        excluded are split and re-proved, until every piece is excluded (True)
        or a remaining piece cannot be proved or split further in binary64
        (False, the face may cover the point). The prepared chart is unchanged.
        """
        target = np.asarray(point, dtype=np.float64)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("point must be one finite physical point.")
        error_ = float(error)
        if not math.isfinite(error_) or error_ < 0.0:
            raise ValueError("error must be finite and nonnegative.")
        faces = [self._faces[int(row)] for row in rows]
        if any(
            face.evidence.status != "certified" or face.evidence.bound != "root_chart"
            for face in faces
        ):
            raise ValueError("Only certified implicit root charts can exclude a point.")
        return tuple(
            result is True
            for result in _run_faces(
                self._bounds,
                self._hessian_program,
                [
                    _point_exclusion_steps(self._surface, face, target, error_)
                    for face in faces
                ],
                self._branches,
            )
        )

    def _target_query(
        self,
        row: int,
        target_cell_reference: ConvertibleToArray | Sequence[ExactScalar],
        /,
    ) -> ImplicitRootChartPoint | tuple[np.ndarray, _PreparedFace, float]:
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)):
            raise TypeError("row must be an integer chart-witness row.")
        index = int(row)
        if index < 0 or index >= len(self._faces):
            raise IndexError("implicit root-chart row is outside its witness.")
        face = self._faces[index]
        if face.evidence.status != "certified":
            raise ValueError(
                face.evidence.detail or "The implicit root chart is unresolved."
            )
        reference = tuple(
            _exact_reference_scalar(value)
            for value in np.asarray(target_cell_reference, dtype=object).reshape(-1)
        )
        if len(reference) != len(face.reference_corners[0]):
            raise ValueError("target_cell_reference has the wrong reference dimension.")
        barycentric = _barycentric(
            reference, face.reference_corners, solver=face.reference_solver
        )
        if any(value < 0 for value in barycentric) or sum(barycentric, Fraction(0)) != 1:
            raise ValueError(
                "target_cell_reference lies outside its witnessed source face."
            )
        target_chart_point = (barycentric[1], barycentric[2])
        physical_exact = tuple(
            evaluate_expression(expression, reference)
            for expression in face.cell_expressions
        )
        point = np.asarray(
            tuple(float(value) for value in physical_exact), dtype=np.float64
        )
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(
                "target coordinate map produced a non-finite implicit query point."
            )
        for corner, root_corner in enumerate(face.root_corner_points):
            unit = tuple(Fraction(int(index == corner)) for index in range(3))
            if barycentric == unit and root_corner is not None:
                _, root_point, root_error = root_corner
                return ImplicitRootChartPoint(
                    np.array(root_point, copy=True),
                    math.nextafter(root_error, math.inf),
                    math.nextafter(root_error, math.inf),
                    face.source_cell_key,
                    face.root_edge_keys,
                    "certified_root_chart",
                )
        for piece in face.pieces:
            local = _barycentric(target_chart_point, piece.triangle, solver=piece.solver)
            if all(value >= 0 for value in local):
                return point, face, piece.maximum_root_parameter
        raise ValueError(
            "Target reference point is not covered by a certified implicit chart subtriangle."
        )

    def evaluate_target(
        self,
        row: int,
        target_cell_reference: ConvertibleToArray | Sequence[ExactScalar],
        /,
    ) -> np.ndarray:
        """Evaluate the source-root lift at one full target-cell reference point."""
        return np.array(self.project_target(row, target_cell_reference).point, copy=True)

    def evaluate_targets(
        self,
        rows: Sequence[int],
        target_cell_references: Sequence[ConvertibleToArray | Sequence[ExactScalar]],
        /,
    ) -> np.ndarray:
        """Evaluate many source-root lifts with batched interval queries, shape ``(N, 3)``."""
        lifted = self.project_targets(rows, target_cell_references)
        return np.asarray([item.point for item in lifted], dtype=np.float64).reshape(
            (len(lifted), 3)
        )

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: AdaptiveImplicitSourceQuery,
        witness: SourceBoundaryChartWitness,
        /,
    ) -> None:
        fresh = prepare_adaptive_implicit_root_charts(
            mesh,
            geometry,
            source,
            witness,
            frame_id=self.frame_id,
            tolerance=self.tolerance,
            maximum_normal_deviation=self.maximum_normal_deviation,
        )
        if fresh.witness_id != self.witness_id:
            raise ValueError(
                "Adaptive implicit root-chart map no longer matches its source and target map."
            )

    def require_request(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: AdaptiveImplicitSourceQuery,
        witness: SourceBoundaryChartWitness,
        /,
        *,
        tolerance: float | None,
        maximum_normal_deviation: float | None,
    ) -> None:
        """Require this map to be the one prepared for exactly these operands."""
        _, inherited_frame = _source_authority(source)
        tolerance_ = None if tolerance is None else float(tolerance)
        normal_ = (
            None if maximum_normal_deviation is None else float(maximum_normal_deviation)
        )
        if (
            self.mesh_id != mesh.mesh_id
            or self.topology_id != mesh.topology_id
            or self.geometry_id != cell_geometry_id(geometry)
            or self.source_id != str(source.source_id)
            or self.source_revision != str(source.source_revision)
            or (inherited_frame and self.frame_id != inherited_frame)
            or self.witness.witness_id != witness.witness_id
            or self.tolerance != tolerance_
            or self.maximum_normal_deviation != normal_
        ):
            raise ValueError(
                "Prepared implicit root charts were prepared for a different mesh, "
                "geometry, source, witness or control."
            )


def _coverage_chart_complete(charts: AdaptiveImplicitRootChartMap, /) -> bool:
    """Whether every coverage-visible chart has its own retained piece proofs."""
    return (
        charts._coverage_owner is not None
        and charts._coverage_owner() is charts
        and charts._coverage_faces is charts._faces
        and charts.reused_row_count == 0
        and bool(charts._faces)
        and len(charts._faces) == len(charts.chart_evidence)
        and len(charts._faces) == len(charts.witness.source_chart_ids)
        and all(
            face.evidence is evidence
            and evidence.status == "certified"
            and (
                (evidence.bound == "root_chart" and bool(face.pieces))
                or evidence.bound == "root_witness"
            )
            for face, evidence in zip(charts._faces, charts.chart_evidence, strict=True)
        )
    )


def _same_chart_control(first: float | None, second: float | None, /) -> bool:
    if first is None or second is None:
        return first is second
    return float(first).hex() == float(second).hex()


def _live_chart_operands(
    charts: AdaptiveImplicitRootChartMap,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: AdaptiveImplicitSourceQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float | None,
    maximum_normal_deviation: float | None,
) -> bool:
    return (
        charts.mesh is mesh
        and charts.geometry is geometry
        and charts.source is source
        and charts.witness is witness
        and _same_chart_control(charts.tolerance, tolerance)
        and _same_chart_control(charts.maximum_normal_deviation, maximum_normal_deviation)
    )


def _require_live_coverage_charts(
    charts: AdaptiveImplicitRootChartMap,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: AdaptiveImplicitSourceQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float | None,
    maximum_normal_deviation: float | None,
) -> None:
    """Refuse a coverage handoff not bound to these live operands and proofs."""
    if not _live_chart_operands(
        charts,
        mesh,
        geometry,
        source,
        witness,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
    ):
        raise ValueError(
            "Implicit coverage root charts require identical live operands and controls."
        )
    charts.require_request(
        mesh,
        geometry,
        source,
        witness,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
    )
    adaptive, frame = _source_authority(source)
    if charts._surface is not adaptive.surface or charts.frame_id != frame:
        raise ValueError(
            "Implicit coverage root charts require the identical live source frame."
        )
    if not _coverage_chart_complete(charts):
        raise ValueError(
            "Implicit coverage root charts require complete retained piece proofs."
        )


@final
class _ImplicitChartHandoff:
    """One operation's optional complete live chart map; never a content cache."""

    __slots__ = ("_root_charts",)

    def __init__(self) -> None:
        self._root_charts: AdaptiveImplicitRootChartMap | None = None

    @property
    def root_charts(self) -> AdaptiveImplicitRootChartMap | None:
        return self._root_charts

    def offer(
        self,
        charts: AdaptiveImplicitRootChartMap,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: AdaptiveImplicitSourceQuery,
        witness: SourceBoundaryChartWitness,
        /,
        *,
        tolerance: float,
        maximum_normal_deviation: float | None,
    ) -> None:
        if self._root_charts is not None:
            raise RuntimeError("An implicit chart handoff may be filled only once.")
        if _live_chart_operands(
            charts,
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        ) and _coverage_chart_complete(charts):
            self._root_charts = charts


def _interval_add(first: Interval, second: Interval, /) -> Interval:
    return (
        math.nextafter(first[0] + second[0], -math.inf),
        math.nextafter(first[1] + second[1], math.inf),
    )


def _interval_scale(value: Interval, scalar: float, /) -> Interval:
    products = (value[0] * scalar, value[1] * scalar)
    return (
        math.nextafter(min(products), -math.inf),
        math.nextafter(max(products), math.inf),
    )


def _interval_multiply(first: Interval, second: Interval, /) -> Interval:
    a, b = first
    c, d = second
    ac, ad, bc, bd = a * c, a * d, b * c, b * d
    if ac != ac or ad != ad or bc != bc or bd != bd:
        return (-math.inf, math.inf)
    return (
        math.nextafter(min(ac, ad, bc, bd), -math.inf),
        math.nextafter(max(ac, ad, bc, bd), math.inf),
    )


def _interval_subtract(first: Interval, second: Interval, /) -> Interval:
    return _interval_add(first, (-second[1], -second[0]))


def _interval_divide(numerator: Interval, denominator: Interval, /) -> Interval:
    if denominator[0] <= 0.0 <= denominator[1]:
        return (-math.inf, math.inf)
    reciprocal = (
        math.nextafter(1.0 / denominator[1], -math.inf),
        math.nextafter(1.0 / denominator[0], math.inf),
    )
    return _interval_multiply(numerator, reciprocal)


def _interval_vector_norm_bounds(
    intervals: tuple[Interval, ...],
) -> Interval:
    lower_squared = 0.0
    upper_squared = 0.0
    for lower, upper in intervals:
        minimum = 0.0 if lower <= 0.0 <= upper else min(abs(lower), abs(upper))
        maximum = max(abs(lower), abs(upper))
        minimum_square = math.nextafter(minimum * minimum, 0.0)
        maximum_square = (
            math.nextafter(maximum * maximum, math.inf) if maximum > 0.0 else 0.0
        )
        lower_sum = lower_squared + minimum_square
        upper_sum = upper_squared + maximum_square
        lower_squared = (
            math.nextafter(lower_sum, 0.0)
            if lower_squared > 0.0 and minimum_square > 0.0
            else lower_sum
        )
        upper_squared = (
            math.nextafter(upper_sum, math.inf)
            if upper_squared > 0.0 and maximum_square > 0.0
            else upper_sum
        )
    return (
        math.nextafter(math.sqrt(lower_squared), 0.0),
        math.nextafter(math.sqrt(upper_squared), math.inf),
    )


def _exact_interval(value: ExactScalar) -> tuple[float, float]:
    if isinstance(value, RadicalElement):
        return (
            coefficient_endpoint(value, upper=False, saturate=True),
            coefficient_endpoint(value, upper=True, saturate=True),
        )
    represented = float(value)
    if not math.isfinite(represented):
        return (-math.inf, math.inf)
    numerator, denominator = represented.as_integer_ratio()
    left = numerator * value.denominator
    right = value.numerator * denominator
    sign = (left > right) - (left < right)
    return (
        represented if sign <= 0 else math.nextafter(represented, -math.inf),
        represented if sign >= 0 else math.nextafter(represented, math.inf),
    )


def _poly_interval(expression: Polynomial, triangle: TriangleReference) -> Interval:
    controls = _simplex_controls(expression)
    if controls is not None:
        return _restricted_bounds(controls, triangle)
    arguments = _triangle_arguments(triangle)
    restricted = compose_expression(expression, arguments)
    if not isinstance(restricted, dict):
        raise TypeError(
            "Implicit source chart target maps must be polynomial coordinate maps."
        )
    return polynomial_bounds(restricted, "simplex", 2)


# A standard-triangle Bernstein control index: the exponents of the barycentric
# weights of the corners (0, 0), (1, 0) and (0, 1).
type _ControlIndex = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _SimplexControls:
    """Exact standard-triangle Bernstein controls as integers over one denominator.

    A polynomial restricted to a subtriangle ``(A, B, C)`` has the blossom
    values ``b(A^a, B^b, C^c)`` as its Bernstein controls, which integer de
    Casteljau steps with the corners' common-denominator barycentric weights
    give exactly. An invertible affine restriction keeps the least degree, so
    these are the controls whose extremes `polynomial_bounds` rounds outward
    for the composed polynomial.
    """

    degree: int
    numerators: dict[_ControlIndex, int]
    denominator: int


@lru_cache(maxsize=64)
def _control_indices(degree: int, /) -> tuple[_ControlIndex, ...]:
    return tuple(
        (degree - first - second, first, second)
        for first in range(degree + 1)
        for second in range(degree + 1 - first)
    )


def _simplex_controls(expression: Polynomial, /) -> _SimplexControls | None:
    """Standard-triangle Bernstein controls of a rational bivariate polynomial.

    ``u^a v^b`` contributes ``j! k! (n-a-b)! / ((j-a)! (k-b)! n!)`` to control
    ``(i, j, k)``. Non-rational coefficients return ``None``.
    """
    terms: list[tuple[int, int, Fraction]] = []
    for exponent, coefficient in expression.items():
        if not isinstance(coefficient, Fraction) or len(exponent) != 2:
            return None
        if coefficient:
            terms.append((exponent[0], exponent[1], coefficient))
    degree = max((first + second for first, second, _ in terms), default=0)
    factorial = math.factorial
    controls: dict[_ControlIndex, Fraction] = {}
    for index in _control_indices(degree):
        _, along_u, along_v = index
        total = Fraction(0)
        for first, second, coefficient in terms:
            if first <= along_u and second <= along_v:
                total += coefficient * Fraction(
                    factorial(along_u)
                    * factorial(along_v)
                    * factorial(degree - first - second),
                    factorial(along_u - first)
                    * factorial(along_v - second)
                    * factorial(degree),
                )
        controls[index] = total
    denominator = math.lcm(*(value.denominator for value in controls.values()))
    return _SimplexControls(
        degree,
        {
            index: value.numerator * (denominator // value.denominator)
            for index, value in controls.items()
        },
        denominator,
    )


def _restricted_bounds(
    controls: _SimplexControls, triangle: TriangleReference, /
) -> Interval:
    """`polynomial_bounds` of the polynomial restricted to a rational subtriangle."""
    degree = controls.degree
    if degree == 0 or triangle == _STANDARD_TRIANGLE:
        values = tuple(controls.numerators.values())
        scale = controls.denominator
    else:
        common = math.lcm(*(value.denominator for point in triangle for value in point))
        corners = []
        for first, second in triangle:
            scaled_first = first.numerator * (common // first.denominator)
            scaled_second = second.numerator * (common // second.denominator)
            corners.append(
                (common - scaled_first - scaled_second, scaled_first, scaled_second)
            )
        # Nets after applying a nondecreasing corner sequence ending at `last`.
        nets: list[tuple[int, dict[_ControlIndex, int]]] = [(0, controls.numerators)]
        for remaining in range(degree - 1, -1, -1):
            indices = _control_indices(remaining)
            following: list[tuple[int, dict[_ControlIndex, int]]] = []
            for last, net in nets:
                for corner in range(last, 3):
                    weight_0, weight_1, weight_2 = corners[corner]
                    following.append(
                        (
                            corner,
                            {
                                (i, j, k): weight_0 * net[(i + 1, j, k)]
                                + weight_1 * net[(i, j + 1, k)]
                                + weight_2 * net[(i, j, k + 1)]
                                for i, j, k in indices
                            },
                        )
                    )
            nets = following
        values = tuple(net[(0, 0, 0)] for _, net in nets)
        scale = controls.denominator * common**degree
    return (
        _ratio_endpoint(min(values), scale, upper=False),
        _ratio_endpoint(max(values), scale, upper=True),
    )


_MAXIMUM_FLOAT = float(np.finfo(np.float64).max)


def _ratio_endpoint(numerator: int, scale: int, /, *, upper: bool) -> float:
    """``coefficient_endpoint(Fraction(numerator, scale), saturate=True)`` for ``scale > 0``.

    Integer true division rounds to nearest, so one exact comparison of the
    rounded quotient with the ratio fixes the directed endpoint.
    """
    try:
        rounded = numerator / scale
    except OverflowError:
        if numerator > 0:
            return math.inf if upper else _MAXIMUM_FLOAT
        return -_MAXIMUM_FLOAT if upper else -math.inf
    rounded_numerator, rounded_denominator = rounded.as_integer_ratio()
    excess = rounded_numerator * scale - numerator * rounded_denominator
    if upper:
        return rounded if excess >= 0 else math.nextafter(rounded, math.inf)
    return rounded if excess <= 0 else math.nextafter(rounded, -math.inf)


def _triangle_arguments(
    triangle: TriangleReference,
) -> tuple[Polynomial, Polynomial]:
    first, second, third = triangle
    return (
        {
            (0, 0): first[0],
            (1, 0): second[0] - first[0],
            (0, 1): third[0] - first[0],
        },
        {
            (0, 0): first[1],
            (1, 0): second[1] - first[1],
            (0, 1): third[1] - first[1],
        },
    )


@dataclass(frozen=True, slots=True)
class _EnclosedPolynomial:
    """A face polynomial on the standard triangle as rational center plus error.

    Rational coefficients stay exact. Each quadratic-radical coefficient is
    enclosed once by an outward-rounded binary64 (dyadic) interval and replaced
    by its dyadic midpoint, with the radius kept per monomial. Every monomial
    ``u^a v^b`` lies in ``[0, 1]`` on the standard triangle and its
    subtriangles, so the polynomial is within ``error`` of its center there and
    interval proofs compose only rational coefficients.
    """

    center: Polynomial
    radii: dict[tuple[int, ...], float]
    error: float
    # Exact Bernstein controls of `center`, built on the first enclosure.
    controls: list[_SimplexControls | None] = field(
        default_factory=list, compare=False, repr=False
    )


def _coefficient_error(radii: dict[tuple[int, ...], float], /) -> float:
    if not radii:
        return 0.0
    return math.nextafter(math.fsum(radii.values()), math.inf)


def _enclose_polynomial(expression: Polynomial, /) -> _EnclosedPolynomial:
    center: Polynomial = {}
    radii: dict[tuple[int, ...], float] = {}
    for exponent, coefficient in expression.items():
        if isinstance(coefficient, Fraction):
            center[exponent] = coefficient
            continue
        lower, upper = _exact_interval(coefficient)
        middle = 0.5 * lower + 0.5 * upper
        if not (
            math.isfinite(lower) and math.isfinite(upper) and lower <= middle <= upper
        ):
            raise ValueError(
                "Implicit target map coefficients require finite binary64 enclosures."
            )
        center[exponent] = Fraction.from_float(middle)
        radius = max(middle - lower, upper - middle)
        if radius > 0.0:
            radii[exponent] = math.nextafter(radius, math.inf)
    return _EnclosedPolynomial(center, radii, _coefficient_error(radii))


def _enclosed_derivative(value: _EnclosedPolynomial, axis: int, /) -> _EnclosedPolynomial:
    radii: dict[tuple[int, ...], float] = {}
    for exponent, radius in value.radii.items():
        if exponent[axis]:
            lowered = (*exponent[:axis], exponent[axis] - 1, *exponent[axis + 1 :])
            radii[lowered] = math.nextafter(radius * exponent[axis], math.inf)
    return _EnclosedPolynomial(
        derivative(value.center, axis), radii, _coefficient_error(radii)
    )


def _widen(value: Interval, error: float, /) -> Interval:
    if error == 0.0:
        return value
    return (
        math.nextafter(value[0] - error, -math.inf),
        math.nextafter(value[1] + error, math.inf),
    )


def _enclosed_interval(
    value: _EnclosedPolynomial, triangle: TriangleReference, /
) -> Interval:
    """Enclose an enclosed face polynomial over a subtriangle of the standard triangle."""
    if not value.controls:
        value.controls.append(_simplex_controls(value.center))
    controls = value.controls[0]
    if controls is None:
        return _widen(_poly_interval(value.center, triangle), value.error)
    return _widen(_restricted_bounds(controls, triangle), value.error)


@dataclass(frozen=True, slots=True)
class _FaceEnclosure:
    """Enclosed face coordinates and their first and second derivatives, built once per face."""

    values: tuple[_EnclosedPolynomial, _EnclosedPolynomial, _EnclosedPolynomial]
    tangents: tuple[
        tuple[_EnclosedPolynomial, _EnclosedPolynomial],
        tuple[_EnclosedPolynomial, _EnclosedPolynomial],
        tuple[_EnclosedPolynomial, _EnclosedPolynomial],
    ]
    # Per coordinate: (P_uu, P_uv, P_vv).
    curvatures: tuple[
        tuple[_EnclosedPolynomial, _EnclosedPolynomial, _EnclosedPolynomial],
        tuple[_EnclosedPolynomial, _EnclosedPolynomial, _EnclosedPolynomial],
        tuple[_EnclosedPolynomial, _EnclosedPolynomial, _EnclosedPolynomial],
    ]
    # Reference directions (columns) whose physical tangents are orthonormal at
    # the face centroid, kept only for ill-conditioned (needle) faces.
    conditioner: FractionMatrix2 | None
    # Per coordinate, the conditioned tangent columns ``[P_u, P_v] K e_j`` with
    # their outward-rounded radical-coefficient error; empty without ``K``.
    conditioned_tangents: tuple[tuple[_EnclosedPolynomial, _EnclosedPolynomial], ...]


# Faces whose centroid tangent condition number exceeds this get conditioned
# tangents for their chart Jacobian.
_CONDITIONING_THRESHOLD = 8.0


def _tangent_conditioner(
    tangents: tuple[
        tuple[_EnclosedPolynomial, _EnclosedPolynomial],
        tuple[_EnclosedPolynomial, _EnclosedPolynomial],
        tuple[_EnclosedPolynomial, _EnclosedPolynomial],
    ],
    /,
) -> FractionMatrix2 | None:
    """``R^-1`` of the QR factorization of the centroid tangents, if ill-conditioned.

    Along its columns ``d`` the physical tangents ``DP d`` are orthonormal at
    the centroid, so a needle face's nearly parallel tangent pair becomes a
    well-conditioned pair whose cross product does not cancel.
    """
    centroid = (Fraction(1, 3), Fraction(1, 3))
    matrix = np.asarray(
        [
            [
                float(evaluate_expression(value.center, centroid))
                if value.center
                else 0.0
                for value in row
            ]
            for row in tangents
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(matrix)):
        return None
    # The Gram matrix decides the conditioning exactly: with trace t and
    # determinant d, sigma_0 > k sigma_1 iff k^2 t^2 > (k^2 + 1)^2 d. The
    # Gram-Schmidt factor then uses correctly rounded operations only, so the
    # conditioner is the same on every platform (no LAPACK reduction order).
    columns = tuple(
        tuple(Fraction(float(matrix[row, column])) for row in range(3))
        for column in range(2)
    )
    first_square = sum((value * value for value in columns[0]), Fraction(0))
    product = sum(
        (left * right for left, right in zip(*columns, strict=True)), Fraction(0)
    )
    second_square = sum((value * value for value in columns[1]), Fraction(0))
    trace = first_square + second_square
    determinant = first_square * second_square - product * product
    threshold = Fraction(_CONDITIONING_THRESHOLD) ** 2
    if (
        determinant <= 0
        or threshold * trace * trace <= (threshold + 1) ** 2 * determinant
    ):
        return None
    diagonal_first = math.sqrt(float(first_square))
    diagonal_second = math.sqrt(float(determinant / first_square))
    if not (0.0 < diagonal_first < math.inf and 0.0 < diagonal_second < math.inf):
        return None
    off_diagonal = float(product) / diagonal_first
    inverse = (
        (1.0 / diagonal_first, -off_diagonal / (diagonal_first * diagonal_second)),
        (0.0, 1.0 / diagonal_second),
    )
    if not all(math.isfinite(value) for row in inverse for value in row):
        return None
    return (
        (Fraction(inverse[0][0]), Fraction(inverse[0][1])),
        (Fraction(inverse[1][0]), Fraction(inverse[1][1])),
    )


def _enclose_face(expressions: Polynomial3, /) -> _FaceEnclosure:
    first, second, third = (_enclose_polynomial(value) for value in expressions)
    zero_derivative = _EnclosedPolynomial({}, {}, 0.0)

    def enclosed_derivative(
        value: _EnclosedPolynomial, axis: int, /
    ) -> _EnclosedPolynomial:
        if not value.center and not value.radii:
            return zero_derivative
        result = _enclosed_derivative(value, axis)
        if not result.center and not result.radii:
            return zero_derivative
        return result

    def tangent(
        value: _EnclosedPolynomial, /
    ) -> tuple[_EnclosedPolynomial, _EnclosedPolynomial]:
        return enclosed_derivative(value, 0), enclosed_derivative(value, 1)

    def curvature(
        first_derivatives: tuple[_EnclosedPolynomial, _EnclosedPolynomial], /
    ) -> tuple[_EnclosedPolynomial, _EnclosedPolynomial, _EnclosedPolynomial]:
        along_u, along_v = first_derivatives
        return (
            enclosed_derivative(along_u, 0),
            enclosed_derivative(along_u, 1),
            enclosed_derivative(along_v, 1),
        )

    tangents = (tangent(first), tangent(second), tangent(third))
    conditioner = _tangent_conditioner(tangents)
    conditioned: list[tuple[_EnclosedPolynomial, _EnclosedPolynomial]] = []
    if conditioner is not None:
        zero = Fraction(0)
        for tangent_u, tangent_v in tangents:
            columns: list[_EnclosedPolynomial] = []
            for column in range(2):
                first_weight = conditioner[0][column]
                second_weight = conditioner[1][column]
                # The weights are binary64 values, so these outward-rounded
                # products bound the radical-coefficient error exactly.
                error = _interval_add(
                    _interval_scale(
                        (tangent_u.error, tangent_u.error), abs(float(first_weight))
                    ),
                    _interval_scale(
                        (tangent_v.error, tangent_v.error), abs(float(second_weight))
                    ),
                )[1]
                columns.append(
                    _EnclosedPolynomial(
                        {
                            exponent: tangent_u.center.get(exponent, zero) * first_weight
                            + tangent_v.center.get(exponent, zero) * second_weight
                            for exponent in set(tangent_u.center) | set(tangent_v.center)
                        },
                        {},
                        error,
                    )
                )
            conditioned.append((columns[0], columns[1]))
    return _FaceEnclosure(
        (first, second, third),
        tangents,
        (curvature(tangents[0]), curvature(tangents[1]), curvature(tangents[2])),
        conditioner,
        tuple(conditioned),
    )


def _enclosed_box(
    face: _FaceEnclosure, triangle: TriangleReference, /
) -> tuple[np.ndarray, np.ndarray]:
    intervals = tuple(_enclosed_interval(value, triangle) for value in face.values)
    return (
        np.asarray([value[0] for value in intervals], dtype=np.float64),
        np.asarray([value[1] for value in intervals], dtype=np.float64),
    )


def _restricted_face(
    face: _FaceEnclosure, triangle: TriangleReference, /
) -> tuple[
    tuple[np.ndarray, np.ndarray], IntervalDerivative3x2, IntervalDerivative3x2 | None
]:
    """Enclose each face coordinate and its gradient over a piece.

    The restriction ``R = C(a + E s)`` to the piece corners ``a, b, c`` has
    ``[C_u, C_v](a + E s) = [R_s, R_t] E^-1`` exactly, so the face's own
    derivative polynomials restricted to the piece are the piece derivatives.
    A face conditioner ``K`` also yields ``[C_u, C_v] K``, each column
    enclosed from its own exact polynomial.
    """
    a, b, c = triangle
    if (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]) == 0:
        raise ValueError("Implicit chart pieces must be nondegenerate triangles.")
    lower: list[float] = []
    upper: list[float] = []
    derivatives: list[IntervalVector2] = []
    for value, (tangent_u, tangent_v) in zip(face.values, face.tangents, strict=True):
        low, high = _enclosed_interval(value, triangle)
        lower.append(low)
        upper.append(high)
        derivatives.append(
            (
                _enclosed_interval(tangent_u, triangle),
                _enclosed_interval(tangent_v, triangle),
            )
        )
    conditioned = tuple(
        (_enclosed_interval(first, triangle), _enclosed_interval(second, triangle))
        for first, second in face.conditioned_tangents
    )
    return (
        (np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)),
        (derivatives[0], derivatives[1], derivatives[2]),
        (conditioned[0], conditioned[1], conditioned[2]) if conditioned else None,
    )


def _evaluate_exact_polynomial(
    expression: Polynomial, point: tuple[Fraction, ...], /
) -> ExactScalar:
    value = evaluate_expression(expression, point)
    if isinstance(value, RadicalElement) and (
        not value.terms or (len(value.terms) == 1 and value.terms[0][0] == 1)
    ):
        return rational_coefficient(value, role="Implicit target map value")
    if not isinstance(value, (Fraction, RadicalElement)):
        raise TypeError(
            "Certified implicit target maps require exact algebraic coordinate values."
        )
    return value


def _prepare_barycentric_solver(
    corners: Sequence[Sequence[Fraction]], /
) -> _BarycentricSolver:
    if len(corners) != 3:
        raise ValueError("Implicit source charts require exactly three corners.")
    dimension = len(corners[0])
    if dimension not in (2, 3) or any(len(point) != dimension for point in corners):
        raise ValueError("Implicit source chart corners have an unsupported dimension.")
    first = tuple(corners[1][axis] - corners[0][axis] for axis in range(dimension))
    second = tuple(corners[2][axis] - corners[0][axis] for axis in range(dimension))
    for axis_a, axis_b in ((0, 1), (0, 2), (1, 2)):
        if axis_b >= dimension:
            continue
        matrix = (
            (first[axis_a], second[axis_a]),
            (first[axis_b], second[axis_b]),
        )
        try:
            return (
                (axis_a, axis_b),
                factor_exact_rational_algebraic(matrix, RadicalElement),
            )
        except ValueError:
            continue
    raise ValueError("Implicit source chart target reference face is degenerate.")


def _barycentric(
    point: ExactReferencePoint,
    corners: ReferenceTriangle,
    /,
    *,
    solver: _BarycentricSolver | None = None,
) -> tuple[ExactScalar, ExactScalar, ExactScalar]:
    if len(point) != len(corners[0]):
        raise ValueError(
            "Implicit source chart point has a different reference dimension."
        )
    if solver is None:
        solver = _prepare_barycentric_solver(corners)
    axes, factorization = solver
    right_hand_side = (
        (point[axes[0]] - corners[0][axes[0]],),
        (point[axes[1]] - corners[0][axes[1]],),
    )
    solved = factorization.solve(right_hand_side)
    alpha, beta = solved[0][0], solved[1][0]
    if any(
        corners[0][axis]
        + alpha * (corners[1][axis] - corners[0][axis])
        + beta * (corners[2][axis] - corners[0][axis])
        != point[axis]
        for axis in range(len(point))
    ):
        raise ValueError(
            "target reference point is not on its exact witnessed face plane."
        )
    return Fraction(1) - alpha - beta, alpha, beta


def _split_triangle(triangle: TriangleReference, /) -> SplitTriangles | None:
    a, b, c = triangle
    ab: TrianglePoint = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    bc: TrianglePoint = ((b[0] + c[0]) / 2, (b[1] + c[1]) / 2)
    ca: TrianglePoint = ((c[0] + a[0]) / 2, (c[1] + a[1]) / 2)
    midpoints = ((a, b, ab), (b, c, bc), (c, a, ca))
    for first, second, middle in midpoints:
        represented_first = (float(first[0]), float(first[1]))
        represented_second = (float(second[0]), float(second[1]))
        represented_middle = (float(middle[0]), float(middle[1]))
        if represented_middle in (represented_first, represented_second):
            return None
    return ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))


def _prepare_hessian(geometry: CompiledGeometry) -> PreparedIntervalFunction:
    kernel, state = geometry.kernel, geometry.state

    def hessian(point: jax.Array) -> jax.Array:
        def field(point: jax.Array) -> jax.Array:
            return kernel.boundary_field(state, point[None, :])[0]

        return jax.hessian(field)(point)

    return prepare_interval_function(hessian, 3)


def _normal_angle_bounds(
    tangent_u: IntervalVector3,
    tangent_v: IntervalVector3,
    source_gradient: IntervalVector3,
    orientation: int,
) -> Interval:
    cross = (
        _interval_subtract(
            _interval_multiply(tangent_u[1], tangent_v[2]),
            _interval_multiply(tangent_u[2], tangent_v[1]),
        ),
        _interval_subtract(
            _interval_multiply(tangent_u[2], tangent_v[0]),
            _interval_multiply(tangent_u[0], tangent_v[2]),
        ),
        _interval_subtract(
            _interval_multiply(tangent_u[0], tangent_v[1]),
            _interval_multiply(tangent_u[1], tangent_v[0]),
        ),
    )
    oriented_gradient = tuple(
        _interval_scale(value, float(orientation)) for value in source_gradient
    )
    dot = (0.0, 0.0)
    for first, second in zip(cross, oriented_gradient, strict=True):
        dot = _interval_add(dot, _interval_multiply(first, second))
    target_norm = _interval_vector_norm_bounds(cross)
    source_norm = _interval_vector_norm_bounds(oriented_gradient)
    if target_norm[0] <= 0.0 or source_norm[0] <= 0.0:
        return 0.0, math.pi
    denominator = _interval_multiply(target_norm, source_norm)
    if denominator[0] <= 0.0:
        return 0.0, math.pi
    cosines = tuple(numerator / divisor for numerator in dot for divisor in denominator)
    cosine_lower = math.nextafter(min(cosines), -math.inf)
    cosine_upper = math.nextafter(max(cosines), math.inf)
    cosine_lower = min(1.0, max(-1.0, cosine_lower))
    cosine_upper = min(1.0, max(-1.0, cosine_upper))
    lower, upper = interval_acos((np.float64(cosine_lower), np.float64(cosine_upper)))
    return float(lower), float(upper)


def _chart_derivative_intervals(
    target_derivatives: IntervalDerivative3x2,
    gradient_p: IntervalVector3,
    gradient_q: IntervalVector3,
    hessian_p: IntervalMatrix3,
    root_parameters: Interval,
) -> IntervalDerivative3x2 | None:
    identity: IntervalMatrix3 = (
        ((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
        ((0.0, 0.0), (1.0, 1.0), (0.0, 0.0)),
        ((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)),
    )
    matrix_b: list[list[Interval]] = []
    t_interval: Interval = root_parameters
    for row in range(3):
        matrix_row: list[Interval] = []
        for column in range(3):
            entry = _interval_multiply(hessian_p[row][column], t_interval)
            matrix_row.append(_interval_add(identity[row][column], entry))
        matrix_b.append(matrix_row)
    b: IntervalMatrix3 = (
        (matrix_b[0][0], matrix_b[0][1], matrix_b[0][2]),
        (matrix_b[1][0], matrix_b[1][1], matrix_b[1][2]),
        (matrix_b[2][0], matrix_b[2][1], matrix_b[2][2]),
    )
    b_transpose_gradient: IntervalVector3 = (
        sum_interval(
            (
                _interval_multiply(b[0][0], gradient_q[0]),
                _interval_multiply(b[1][0], gradient_q[1]),
                _interval_multiply(b[2][0], gradient_q[2]),
            )
        ),
        sum_interval(
            (
                _interval_multiply(b[0][1], gradient_q[0]),
                _interval_multiply(b[1][1], gradient_q[1]),
                _interval_multiply(b[2][1], gradient_q[2]),
            )
        ),
        sum_interval(
            (
                _interval_multiply(b[0][2], gradient_q[0]),
                _interval_multiply(b[1][2], gradient_q[1]),
                _interval_multiply(b[2][2], gradient_q[2]),
            )
        ),
    )
    denominator = sum_interval(
        (
            _interval_multiply(gradient_q[0], gradient_p[0]),
            _interval_multiply(gradient_q[1], gradient_p[1]),
            _interval_multiply(gradient_q[2], gradient_p[2]),
        )
    )
    if denominator[0] <= 0.0:
        return None
    dt_values: list[Interval] = []
    for column in range(2):
        numerator = sum_interval(
            (
                _interval_multiply(
                    b_transpose_gradient[0], target_derivatives[0][column]
                ),
                _interval_multiply(
                    b_transpose_gradient[1], target_derivatives[1][column]
                ),
                _interval_multiply(
                    b_transpose_gradient[2], target_derivatives[2][column]
                ),
            )
        )
        quotient = _interval_divide(numerator, denominator)
        dt_values.append((-quotient[1], -quotient[0]))
    dt: IntervalVector2 = (dt_values[0], dt_values[1])

    def derivative_row(row: int, /) -> IntervalVector2:
        result: list[Interval] = []
        for column in range(2):
            base = sum_interval(
                (
                    _interval_multiply(b[row][0], target_derivatives[0][column]),
                    _interval_multiply(b[row][1], target_derivatives[1][column]),
                    _interval_multiply(b[row][2], target_derivatives[2][column]),
                )
            )
            correction = _interval_multiply(gradient_p[row], dt[column])
            result.append(_interval_add(base, correction))
        return result[0], result[1]

    return (derivative_row(0), derivative_row(1), derivative_row(2))


def sum_interval(values: tuple[Interval, ...], /) -> Interval:
    total = (0.0, 0.0)
    for value in values:
        total = _interval_add(total, value)
    return total


def _preconditioned_symmetric_part(
    jacobian: IntervalMatrix2, preconditioner: FractionMatrix2, /
) -> tuple[Interval, Interval]:
    """Enclose ``S_11`` and ``det S`` for ``S = sym(C J)`` over a Jacobian box."""
    rows: list[list[Interval]] = []
    for row in range(2):
        values: list[Interval] = []
        for column in range(2):
            total: Interval = (0.0, 0.0)
            for axis in range(2):
                total = _interval_add(
                    total,
                    _interval_multiply(
                        _exact_interval(preconditioner[row][axis]),
                        jacobian[axis][column],
                    ),
                )
            values.append(total)
        rows.append(values)
    symmetric_11 = rows[0][0]
    symmetric_22 = rows[1][1]
    symmetric_12 = _interval_scale(_interval_add(rows[0][1], rows[1][0]), 0.5)
    determinant = _interval_subtract(
        _interval_multiply(symmetric_11, symmetric_22),
        _interval_multiply(symmetric_12, symmetric_12),
    )
    return symmetric_11, determinant


def _projected_injectivity_margin(
    jacobian: IntervalMatrix2, preconditioner: FractionMatrix2, /
) -> tuple[float, bool]:
    """Return the certified margin of ``sym(C J)`` and whether it is refuted.

    The margin is positive when every matrix of the box has a positive-definite
    preconditioned symmetric part; the box is refuted when none has one.
    """
    symmetric_11, determinant = _preconditioned_symmetric_part(jacobian, preconditioner)
    if symmetric_11[0] > 0.0 and determinant[0] > 0.0:
        return min(symmetric_11[0], determinant[0]), False
    return 0.0, symmetric_11[1] <= 0.0 or determinant[1] <= 0.0


def _fraction_barycentric_area(points: TriangleReference, /) -> Fraction:
    return (points[1][0] - points[0][0]) * (points[2][1] - points[0][1]) - (
        points[1][1] - points[0][1]
    ) * (points[2][0] - points[0][0])


def _point_interval(value: Interval, /) -> float:
    return 0.0 if value[0] <= 0.0 <= value[1] else min(abs(value[0]), abs(value[1]))


def _absolute_residual_interval(value: Interval, /) -> Interval:
    """Outward enclosure of the magnitude of a signed field interval."""
    if math.isnan(value[0]) or math.isnan(value[1]):
        return math.nan, math.nan
    return (
        max(0.0, math.nextafter(_point_interval(value), -math.inf)),
        math.nextafter(max(abs(value[0]), abs(value[1])), math.inf),
    )


def _gradient_norm_interval(lower: np.ndarray, upper: np.ndarray, /) -> Interval:
    return _interval_vector_norm_bounds(
        tuple((float(lower[axis]), float(upper[axis])) for axis in range(3))
    )


def _triangle_coordinate_expressions(
    cell_expressions: Polynomial3,
    corners: ReferenceTriangle,
) -> Polynomial3:
    # The standard reference triangle is the identity chart. Canonical target
    # map polynomials already retain nonzero exact terms in their proof order,
    # so composition would reproduce those same dictionaries verbatim.
    if corners == _STANDARD_TRIANGLE and all(
        len(exponent) == 2 and bool(coefficient)
        for expression in cell_expressions
        for exponent, coefficient in expression.items()
    ):
        return cell_expressions
    arguments: tuple[Polynomial, ...] = tuple(
        {
            (0, 0): corners[0][axis],
            (1, 0): corners[1][axis] - corners[0][axis],
            (0, 1): corners[2][axis] - corners[0][axis],
        }
        for axis in range(len(corners[0]))
    )
    first = compose_expression(cell_expressions[0], arguments)
    second = compose_expression(cell_expressions[1], arguments)
    third = compose_expression(cell_expressions[2], arguments)
    if (
        not isinstance(first, dict)
        or not isinstance(second, dict)
        or not isinstance(third, dict)
    ):
        raise TypeError(
            "Adaptive implicit target maps require three polynomial coordinates."
        )
    return first, second, third


def _source_authority(
    source: AdaptiveImplicitSourceQuery,
) -> tuple[AdaptiveImplicitBoundarySource, str]:
    if isinstance(source, AdaptiveImplicitBoundarySource):
        adaptive = source
        frame_id = source.frame_id
    else:
        source.require_current()
        adaptive = source.adaptive_source
        frame_id = source.frame_id
    adaptive.require_current()
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError(
            "Adaptive implicit root charts require a bound source coordinate frame."
        )
    return adaptive, canonical_identifier(frame_id, "frame_id")


def _source_authoring_profile(
    source: AdaptiveImplicitSourceQuery, /
) -> AnalyticImplicitProfile | None:
    if isinstance(source, AdaptiveImplicitBoundarySource):
        return None
    profile = source.authoring_profile
    if profile is not None and not isinstance(profile, AnalyticImplicitProfile):
        raise TypeError(
            "Adaptive implicit boundary authority must retain an AnalyticImplicitProfile or None."
        )
    return profile


def _profile_covers_singularities_away_from_zero_set(
    source: AdaptiveImplicitSourceQuery,
    surface: AdaptiveImplicitSurface,
    frame_id: str,
    /,
) -> bool:
    profile = _source_authoring_profile(source)
    if profile is None:
        return False
    if (
        profile.source_id != source.source_id
        or profile.source_revision != source.source_revision
        or profile.coordinate_contract.spatial_id != frame_id
    ):
        raise ValueError(
            "Implicit authoring profile must bind the exact boundary source and frame."
        )
    profile.require_bound(surface.geometry, profile.coordinate_contract)
    certificate = surface.geometry.field_certificate
    cover = surface.cover
    if (
        certificate.validity_region != "all_space"
        or cover is None
        or not cover.complete
        or not cover.certified
        or cover.enclosure != "interval"
        or not surface.volume.bounds.gradient_rigorous
    ):
        return False
    found = False
    for boxes in _possible_zero_box_blocks(cover):
        found = True
        if profile._field_singular_set_intersects_boxes(boxes):
            return False
    return found


@dataclass(frozen=True, slots=True)
class _PieceIntervalInputs:
    """Geometry held fixed until a piece's initial field boxes are enclosed."""

    face: _FaceEnclosure
    triangle: TriangleReference
    tangents: IntervalDerivative3x2
    center_tangents: IntervalDerivative3x2
    offsets: IntervalVector2


type _PieceResidual = tuple[IntervalVector3, Interval, Interval | None]


@dataclass(frozen=True, slots=True)
class _BoxRequests:
    """Field and Hessian boxes one piece proof needs before its next step."""

    field: tuple[tuple[np.ndarray, np.ndarray], ...]
    hessian: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    piece: _PieceIntervalInputs | None = None


type _FieldBox = tuple[Interval, IntervalVector3]
type _BoxResults = tuple[
    tuple[_FieldBox, ...], tuple[IntervalMatrix3, ...], _PieceResidual | None
]
type _PieceSteps = Generator[_BoxRequests, _BoxResults, _PieceOutcome]


@dataclass(frozen=True, slots=True)
class _FaceRound:
    """Piece proofs and standalone box queries one face needs before its next step."""

    pieces: tuple[_PieceSteps, ...] = ()
    queries: tuple[_BoxRequests, ...] = ()


type _FaceReply = tuple[list[_PieceOutcome], list[_BoxResults]]

type _FaceSteps[T] = Generator[_FaceRound, _FaceReply, T]


def _interval_vector3(lower: np.ndarray, upper: np.ndarray, /) -> IntervalVector3:
    return (
        (float(lower[0]), float(upper[0])),
        (float(lower[1]), float(upper[1])),
        (float(lower[2]), float(upper[2])),
    )


def _branch_box_bounds(
    bounds: _FieldEnclosures, lower: np.ndarray, upper: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Field value and gradient enclosures with each box's smoothness evidence.

    The value enclosure and the smoothness decision are one evaluation of the
    discovery's interval value program; the gradient program encloses the
    true gradient exactly on the boxes that evaluation proves smooth.
    """
    program = bounds._values
    if bounds.selector != "interval" or program is None:
        raise ValueError(
            "Branch-decided implicit charts require interval field programs."
        )
    value_lower, value_upper, smooth, _ = program.evaluate_branches(lower, upper)
    gradient_program = bounds._gradients
    if gradient_program is None:
        gradient_lower = np.full((lower.shape[0], 3), -np.inf, dtype=np.float64)
        gradient_upper = np.full((lower.shape[0], 3), np.inf, dtype=np.float64)
    else:
        gradient_lower, gradient_upper = gradient_program.evaluate(lower, upper)
    return (
        np.asarray(value_lower, dtype=np.float64).reshape((-1,)),
        np.asarray(value_upper, dtype=np.float64).reshape((-1,)),
        np.asarray(gradient_lower, dtype=np.float64).reshape((-1, 3)),
        np.asarray(gradient_upper, dtype=np.float64).reshape((-1, 3)),
        np.asarray(smooth, dtype=np.bool_),
    )


def _evaluate_box_requests(
    bounds: _FieldEnclosures,
    hessian_program: PreparedIntervalFunction,
    requests: Sequence[_BoxRequests],
    /,
    branches: bool = False,
) -> list[_BoxResults | None]:
    """Enclose every requested box of all pieces in one batched evaluation.

    With ``branches`` a request is answered only when the field program is
    proved smooth on every box it names (field and Hessian boxes alike);
    otherwise its result is ``None``, a crease the root chart cannot cross.
    """
    field_boxes = [box for request in requests for box in request.field]
    hessian_boxes = [box for request in requests for box in request.hessian]
    field_values: list[_FieldBox] = []
    field_smooth = np.ones((len(field_boxes),), dtype=np.bool_)
    hessian_smooth = np.ones((len(hessian_boxes),), dtype=np.bool_)
    if field_boxes:
        field_lower = np.stack([low for low, _ in field_boxes])
        field_upper = np.stack([high for _, high in field_boxes])
        if branches:
            (
                value_lower,
                value_upper,
                gradient_lower,
                gradient_upper,
                field_smooth,
            ) = _branch_box_bounds(bounds, field_lower, field_upper)
        else:
            result = bounds.boxes(field_lower, field_upper)
            value_lower = np.asarray(result.value_lower, dtype=np.float64).reshape((-1,))
            value_upper = np.asarray(result.value_upper, dtype=np.float64).reshape((-1,))
            gradient_lower = np.asarray(result.gradient_lower, dtype=np.float64).reshape(
                (-1, 3)
            )
            gradient_upper = np.asarray(result.gradient_upper, dtype=np.float64).reshape(
                (-1, 3)
            )
        field_values = [
            (
                (float(value_lower[row]), float(value_upper[row])),
                _interval_vector3(gradient_lower[row], gradient_upper[row]),
            )
            for row in range(len(field_boxes))
        ]
    hessian_values: list[IntervalMatrix3] = []
    if hessian_boxes:
        hessian_box_lower = np.stack([low for low, _ in hessian_boxes])
        hessian_box_upper = np.stack([high for _, high in hessian_boxes])
        if branches:
            hessian_smooth = _branch_box_bounds(
                bounds, hessian_box_lower, hessian_box_upper
            )[4]
        lower, upper = hessian_program.evaluate(hessian_box_lower, hessian_box_upper)
        hessian_lower = np.asarray(lower, dtype=np.float64).reshape((-1, 3, 3))
        hessian_upper = np.asarray(upper, dtype=np.float64).reshape((-1, 3, 3))
        hessian_values = [
            (
                _interval_vector3(hessian_lower[row, 0], hessian_upper[row, 0]),
                _interval_vector3(hessian_lower[row, 1], hessian_upper[row, 1]),
                _interval_vector3(hessian_lower[row, 2], hessian_upper[row, 2]),
            )
            for row in range(len(hessian_boxes))
        ]
    results: list[_BoxResults | None] = []
    piece_inputs: list[
        tuple[_PieceIntervalInputs, _FieldBox, _FieldBox, IntervalMatrix3]
    ] = []
    piece_rows: list[int] = []
    field_start = hessian_start = 0
    for request in requests:
        field_stop = field_start + len(request.field)
        hessian_stop = hessian_start + len(request.hessian)
        if bool(np.all(field_smooth[field_start:field_stop])) and bool(
            np.all(hessian_smooth[hessian_start:hessian_stop])
        ):
            fields = tuple(field_values[field_start:field_stop])
            hessians = tuple(hessian_values[hessian_start:hessian_stop])
            results.append((fields, hessians, None))
            if request.piece is not None:
                piece_rows.append(len(results) - 1)
                piece_inputs.append((request.piece, fields[0], fields[1], hessians[0]))
        else:
            results.append(None)
        field_start, hessian_start = field_stop, hessian_stop
    for row, residual in zip(
        piece_rows, _piece_interval_batches(piece_inputs), strict=True
    ):
        result = results[row]
        if result is None:
            raise RuntimeError("A smooth implicit piece lost its interval boxes.")
        results[row] = (result[0], result[1], residual)
    return results


# A piece proof that met a box its field program does not prove smooth.
_CREASE_OUTCOME: _PieceOutcome = (
    None,
    "implicit root-chart piece meets a non-smooth branch of its source field",
    False,
)

# Independent proof continuations share pure point-map evaluations. Bound their
# active numerical scratch, not the number of faces, pieces, or proof rounds.
_PROOF_WORKSET_SIZE = 1024


def _run_piece_steps(
    bounds: _FieldEnclosures,
    hessian_program: PreparedIntervalFunction,
    steps: Sequence[_PieceSteps],
    queries: Sequence[_BoxRequests] = (),
    /,
    branches: bool = False,
) -> tuple[list[_PieceOutcome], list[_BoxResults | None]]:
    """Finish every independent piece and query in bounded, ordered worksets."""
    count = max(len(steps), len(queries))
    if count <= _PROOF_WORKSET_SIZE:
        return _run_piece_workset(bounds, hessian_program, steps, queries, branches)
    outcomes: list[_PieceOutcome] = []
    answers: list[_BoxResults | None] = []
    for start in range(0, count, _PROOF_WORKSET_SIZE):
        stop = start + _PROOF_WORKSET_SIZE
        finished, answered = _run_piece_workset(
            bounds, hessian_program, steps[start:stop], queries[start:stop], branches
        )
        outcomes.extend(finished)
        answers.extend(answered)
    return outcomes, answers


def _run_piece_workset(
    bounds: _FieldEnclosures,
    hessian_program: PreparedIntervalFunction,
    steps: Sequence[_PieceSteps],
    queries: Sequence[_BoxRequests] = (),
    /,
    branches: bool = False,
) -> tuple[list[_PieceOutcome], list[_BoxResults | None]]:
    """Advance all piece proofs together, batching each round of box queries.

    Standalone ``queries`` join the first round's evaluation. With
    ``branches`` a piece whose request meets a non-smooth box stops with
    `_CREASE_OUTCOME` and a crease query answers ``None``.
    """
    outcomes: list[_PieceOutcome | None] = [None] * len(steps)
    pending: dict[int, _BoxRequests] = {}
    for index, step in enumerate(steps):
        try:
            pending[index] = next(step)
        except StopIteration as stop:
            outcomes[index] = stop.value
    query_results: list[_BoxResults | None] = []
    while pending or len(query_results) < len(queries):
        indices = tuple(pending)
        extra = list(queries) if len(query_results) < len(queries) else []
        results = _evaluate_box_requests(
            bounds,
            hessian_program,
            [pending[index] for index in indices] + extra,
            branches,
        )
        query_results.extend(results[len(indices) :])
        pending = {}
        for offset, index in enumerate(indices):
            result = results[offset]
            # Each response is consumed exactly once. Release it before the
            # next proof allocates its next-round boxes.
            results[offset] = ((), (), None)
            if result is None:
                steps[index].close()
                outcomes[index] = _CREASE_OUTCOME
                continue
            try:
                pending[index] = steps[index].send(result)
            except StopIteration as stop:
                outcomes[index] = stop.value
    finished: list[_PieceOutcome] = []
    for outcome in outcomes:
        if outcome is None:
            raise RuntimeError("An implicit root-chart piece proof did not finish.")
        finished.append(outcome)
    return finished, query_results


def _run_faces[T](
    bounds: _FieldEnclosures,
    hessian_program: PreparedIntervalFunction,
    faces: Sequence[_FaceSteps[T]],
    /,
    branches: bool = False,
) -> list[T | None]:
    """Complete all face proofs without retaining every face's live frontier."""
    if len(faces) <= _PROOF_WORKSET_SIZE:
        return _run_face_workset(bounds, hessian_program, faces, branches)
    results: list[T | None] = []
    for start in range(0, len(faces), _PROOF_WORKSET_SIZE):
        results.extend(
            _run_face_workset(
                bounds,
                hessian_program,
                faces[start : start + _PROOF_WORKSET_SIZE],
                branches,
            )
        )
    return results


def _run_face_workset[T](
    bounds: _FieldEnclosures,
    hessian_program: PreparedIntervalFunction,
    faces: Sequence[_FaceSteps[T]],
    /,
    branches: bool = False,
) -> list[T | None]:
    """Advance every face proof together, one batched round of piece proofs at a time.

    Each face yields its next round independently of the others; every round
    evaluates the field and Hessian boxes of all faces' pending pieces at once,
    which leaves each face's proof unchanged. With ``branches`` a face whose
    round meets a box the field program does not prove smooth is closed and
    answers ``None``: its root chart would cross a crease of the field.
    """
    results: list[T | None] = [None] * len(faces)
    finished_rows = [False] * len(faces)
    active: dict[int, _FaceRound] = {}
    for index, face in enumerate(faces):
        try:
            active[index] = next(face)
        except StopIteration as stop:
            results[index] = stop.value
            finished_rows[index] = True
    while active:
        order = tuple(active)
        outcomes, query_results = _run_piece_steps(
            bounds,
            hessian_program,
            [step for index in order for step in active[index].pieces],
            [query for index in order for query in active[index].queries],
            branches,
        )
        following: dict[int, _FaceRound] = {}
        piece_start = query_start = 0
        for index in order:
            round_ = active[index]
            piece_stop = piece_start + len(round_.pieces)
            query_stop = query_start + len(round_.queries)
            face_outcomes = outcomes[piece_start:piece_stop]
            face_queries = query_results[query_start:query_stop]
            piece_start, query_start = piece_stop, query_stop
            answered = [result for result in face_queries if result is not None]
            if len(answered) != len(face_queries) or any(
                outcome is _CREASE_OUTCOME for outcome in face_outcomes
            ):
                faces[index].close()
                finished_rows[index] = True
                continue
            try:
                following[index] = faces[index].send((face_outcomes, answered))
            except StopIteration as stop:
                results[index] = stop.value
                finished_rows[index] = True
        active = following
        # Replies are now owned only by the face proofs that retained them.
        # Do not keep the preceding round alive while allocating the next one.
        del outcomes, query_results, round_, face_outcomes, face_queries, answered
    if not all(finished_rows):
        raise RuntimeError("An implicit root-chart face proof did not finish.")
    return results


def _intersect_intervals(first: Interval, second: Interval, /) -> Interval:
    """Intersect two enclosures of one range; disjoint input keeps the first."""
    lower, upper = max(first[0], second[0]), min(first[1], second[1])
    return (lower, upper) if lower <= upper else first


def _mean_value_interval(
    center: Interval, slopes: IntervalVector2, offsets: IntervalVector2, /
) -> Interval:
    return sum_interval(
        (
            center,
            _interval_multiply(slopes[0], offsets[0]),
            _interval_multiply(slopes[1], offsets[1]),
        )
    )


def _chain_slopes(
    row: IntervalVector3, tangents: IntervalDerivative3x2, /
) -> IntervalVector2:
    """Enclose ``row · ∂P/∂u_j`` for both target parameters."""
    return (
        sum_interval(
            tuple(_interval_multiply(row[axis], tangents[axis][0]) for axis in range(3))
        ),
        sum_interval(
            tuple(_interval_multiply(row[axis], tangents[axis][1]) for axis in range(3))
        ),
    )


def _shifted_tangents(
    tangents: IntervalDerivative3x2, hessian: IntervalMatrix3, scale: Interval, /
) -> IntervalDerivative3x2:
    """Enclose ``∂/∂u (P + t ∇f(P)) = (I + t H) ∂P/∂u`` for ``t`` in ``scale``."""

    def row(axis: int, /) -> IntervalVector2:
        curvature = _chain_slopes(hessian[axis], tangents)
        return (
            _interval_add(tangents[axis][0], _interval_multiply(scale, curvature[0])),
            _interval_add(tangents[axis][1], _interval_multiply(scale, curvature[1])),
        )

    return row(0), row(1), row(2)


def _piece_center(
    face: _FaceEnclosure, triangle: TriangleReference, /
) -> tuple[np.ndarray, np.ndarray, IntervalVector2, IntervalDerivative3x2]:
    """Enclose the target point and tangents at the piece centroid, and the offsets."""
    center: TrianglePoint = (
        (triangle[0][0] + triangle[1][0] + triangle[2][0]) / 3,
        (triangle[0][1] + triangle[1][1] + triangle[2][1]) / 3,
    )

    def at_center(value: _EnclosedPolynomial, /) -> Interval:
        if not value.center:
            return _widen((0.0, 0.0), value.error)
        return _widen(
            _exact_interval(_evaluate_exact_polynomial(value.center, center)),
            value.error,
        )

    coordinates = tuple(at_center(value) for value in face.values)
    tangents: IntervalDerivative3x2 = (
        (at_center(face.tangents[0][0]), at_center(face.tangents[0][1])),
        (at_center(face.tangents[1][0]), at_center(face.tangents[1][1])),
        (at_center(face.tangents[2][0]), at_center(face.tangents[2][1])),
    )
    offsets: IntervalVector2 = (
        (
            _exact_interval(min(point[0] for point in triangle) - center[0])[0],
            _exact_interval(max(point[0] for point in triangle) - center[0])[1],
        ),
        (
            _exact_interval(min(point[1] for point in triangle) - center[1])[0],
            _exact_interval(max(point[1] for point in triangle) - center[1])[1],
        ),
    )
    return (
        np.asarray([value[0] for value in coordinates], dtype=np.float64),
        np.asarray([value[1] for value in coordinates], dtype=np.float64),
        offsets,
        tangents,
    )


def _piece_curvatures(
    face: _FaceEnclosure, triangle: TriangleReference, /
) -> tuple[IntervalVector3, IntervalVector3, IntervalVector3]:
    """Enclose ``(P_uu, P_uv, P_vv)`` per coordinate over a piece; zero for P1 faces."""

    def enclose(value: _EnclosedPolynomial, /) -> Interval:
        if not value.center and value.error == 0.0:
            return (0.0, 0.0)
        return _enclosed_interval(value, triangle)

    return (
        (
            enclose(face.curvatures[0][0]),
            enclose(face.curvatures[0][1]),
            enclose(face.curvatures[0][2]),
        ),
        (
            enclose(face.curvatures[1][0]),
            enclose(face.curvatures[1][1]),
            enclose(face.curvatures[1][2]),
        ),
        (
            enclose(face.curvatures[2][0]),
            enclose(face.curvatures[2][1]),
            enclose(face.curvatures[2][2]),
        ),
    )


type _IntervalLanes = tuple[np.ndarray, np.ndarray]


def _lane_interval(values: np.ndarray, /) -> _IntervalLanes:
    return values[..., 0], values[..., 1]


def _lane_add(first: _IntervalLanes, second: _IntervalLanes, /) -> _IntervalLanes:
    return (
        np.nextafter(first[0] + second[0], -np.inf),
        np.nextafter(first[1] + second[1], np.inf),
    )


def _lane_multiply(first: _IntervalLanes, second: _IntervalLanes, /) -> _IntervalLanes:
    ac = first[0] * second[0]
    ad = first[0] * second[1]
    bc = first[1] * second[0]
    bd = first[1] * second[1]
    invalid = np.isnan(ac) | np.isnan(ad) | np.isnan(bc) | np.isnan(bd)
    low = ac
    high = ac
    for product in (ad, bc, bd):
        # Python's min/max keep the first operand on ties, including signed zero.
        low = np.where(product < low, product, low)
        high = np.where(product > high, product, high)
    return (
        np.where(invalid, -np.inf, np.nextafter(low, -np.inf)),
        np.where(invalid, np.inf, np.nextafter(high, np.inf)),
    )


def _lane_scale(value: _IntervalLanes, scalar: float, /) -> _IntervalLanes:
    first = value[0] * scalar
    second = value[1] * scalar
    return (
        np.nextafter(np.where(second < first, second, first), -np.inf),
        np.nextafter(np.where(second > first, second, first), np.inf),
    )


def _lane_sum(values: tuple[_IntervalLanes, ...], /) -> _IntervalLanes:
    zero = np.zeros_like(values[0][0], dtype=np.float64)
    total = (zero, zero)
    for value in values:
        total = _lane_add(total, value)
    return total


def _lane_intersection(
    first: _IntervalLanes, second: _IntervalLanes, /
) -> _IntervalLanes:
    lower = np.where(second[0] > first[0], second[0], first[0])
    upper = np.where(second[1] < first[1], second[1], first[1])
    overlaps = lower <= upper
    return np.where(overlaps, lower, first[0]), np.where(overlaps, upper, first[1])


def _lane_slopes(
    row: np.ndarray, tangents: np.ndarray, /
) -> tuple[_IntervalLanes, _IntervalLanes]:
    return (
        _lane_sum(
            tuple(
                _lane_multiply(
                    _lane_interval(row[:, axis]), _lane_interval(tangents[:, axis, 0])
                )
                for axis in range(3)
            )
        ),
        _lane_sum(
            tuple(
                _lane_multiply(
                    _lane_interval(row[:, axis]), _lane_interval(tangents[:, axis, 1])
                )
                for axis in range(3)
            )
        ),
    )


def _lane_mean(
    center: _IntervalLanes,
    slopes: tuple[_IntervalLanes, _IntervalLanes],
    offsets: np.ndarray,
    /,
) -> _IntervalLanes:
    return _lane_sum(
        (
            center,
            _lane_multiply(slopes[0], _lane_interval(offsets[:, 0])),
            _lane_multiply(slopes[1], _lane_interval(offsets[:, 1])),
        )
    )


def _offset_square(value: Interval, /) -> Interval:
    magnitude = max(abs(value[0]), abs(value[1]))
    lower = (
        0.0
        if value[0] <= 0.0 <= value[1]
        else min(value[0] * value[0], value[1] * value[1])
    )
    return (
        math.nextafter(lower, -math.inf) if lower > 0.0 else 0.0,
        math.nextafter(magnitude * magnitude, math.inf),
    )


def _lane_taylor(
    center_value: np.ndarray,
    center_gradient: np.ndarray,
    center_tangents: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray,
    tangents: np.ndarray,
    curvatures: np.ndarray,
    offsets: np.ndarray,
    squares: np.ndarray,
    /,
) -> _IntervalLanes:
    linear = _lane_mean(
        _lane_interval(center_value),
        _lane_slopes(center_gradient, center_tangents),
        offsets,
    )
    hessian_tangents = tuple(_lane_slopes(hessian[:, row], tangents) for row in range(3))

    def second(first: int, second_axis: int, curvature: int, /) -> _IntervalLanes:
        return _lane_sum(
            (
                *(
                    _lane_multiply(
                        _lane_interval(tangents[:, row, first]),
                        hessian_tangents[row][second_axis],
                    )
                    for row in range(3)
                ),
                *(
                    _lane_multiply(
                        _lane_interval(gradient[:, row]),
                        _lane_interval(curvatures[:, row, curvature]),
                    )
                    for row in range(3)
                ),
            )
        )

    quadratic = _lane_sum(
        (
            _lane_multiply(second(0, 0, 0), _lane_interval(squares[:, 0])),
            _lane_scale(
                _lane_multiply(
                    second(0, 1, 1),
                    _lane_multiply(
                        _lane_interval(offsets[:, 0]), _lane_interval(offsets[:, 1])
                    ),
                ),
                2.0,
            ),
            _lane_multiply(second(1, 1, 2), _lane_interval(squares[:, 1])),
        )
    )
    return _lane_add(linear, _lane_scale(quadratic, 0.5))


def _piece_interval_batches(
    inputs: Sequence[tuple[_PieceIntervalInputs, _FieldBox, _FieldBox, IntervalMatrix3]],
    /,
) -> list[_PieceResidual]:
    """Evaluate the same interval operation order for each independent piece."""
    if not inputs:
        return []
    natural_values = np.asarray([item[1][0] for item in inputs], dtype=np.float64)
    natural_gradients = np.asarray([item[1][1] for item in inputs], dtype=np.float64)
    center_values = np.asarray([item[2][0] for item in inputs], dtype=np.float64)
    center_gradients = np.asarray([item[2][1] for item in inputs], dtype=np.float64)
    hessians = np.asarray([item[3] for item in inputs], dtype=np.float64)
    tangents = np.asarray([item[0].tangents for item in inputs], dtype=np.float64)
    center_tangents = np.asarray(
        [item[0].center_tangents for item in inputs], dtype=np.float64
    )
    offsets = np.asarray([item[0].offsets for item in inputs], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        gradients = tuple(
            _lane_intersection(
                _lane_interval(natural_gradients[:, axis]),
                _lane_mean(
                    _lane_interval(center_gradients[:, axis]),
                    _lane_slopes(hessians[:, axis], tangents),
                    offsets,
                ),
            )
            for axis in range(3)
        )
        gradient_array = np.stack(
            [np.stack(gradient, axis=-1) for gradient in gradients], axis=1
        )
        norms = [
            _gradient_norm_interval(gradient_array[row, :, 0], gradient_array[row, :, 1])
            for row in range(len(inputs))
        ]
        active = [row for row, norm in enumerate(norms) if not norm[0] <= 0.0]
        values: dict[int, Interval] = {}
        if active:
            active_inputs = [inputs[row][0] for row in active]
            curvature = np.asarray(
                [_piece_curvatures(item.face, item.triangle) for item in active_inputs],
                dtype=np.float64,
            )
            squares = np.asarray(
                [
                    [_offset_square(value) for value in item.offsets]
                    for item in active_inputs
                ],
                dtype=np.float64,
            )
            target = tangents[active]
            offset = offsets[active]
            gradient = gradient_array[active]
            center_value = center_values[active]
            mean = _lane_mean(
                _lane_interval(center_value), _lane_slopes(gradient, target), offset
            )
            taylor = _lane_taylor(
                center_value,
                center_gradients[active],
                center_tangents[active],
                gradient,
                hessians[active],
                target,
                curvature,
                offset,
                squares,
            )
            residual = _lane_intersection(
                _lane_intersection(_lane_interval(natural_values[active]), mean), taylor
            )
            values = {
                row: (float(residual[0][index]), float(residual[1][index]))
                for index, row in enumerate(active)
            }
    return [
        (
            _interval_vector3(gradient_array[row, :, 0], gradient_array[row, :, 1]),
            norms[row],
            values.get(row),
        )
        for row in range(len(inputs))
    ]


def _shifted_center_box(
    center_low: np.ndarray,
    center_high: np.ndarray,
    center_gradient: IntervalVector3,
    shift: float,
    /,
) -> tuple[np.ndarray, np.ndarray] | None:
    scale: Interval = (shift, shift)
    shifted = tuple(
        _interval_add(
            (float(center_low[axis]), float(center_high[axis])),
            _interval_multiply(scale, center_gradient[axis]),
        )
        for axis in range(3)
    )
    lower = np.asarray([value[0] for value in shifted], dtype=np.float64)
    upper = np.asarray([value[1] for value in shifted], dtype=np.float64)
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        return None
    return lower, upper


def _face_piece_proofs(
    surface: AdaptiveImplicitSurface,
    face: _FaceEnclosure,
    triangles: Sequence[TriangleReference],
    *,
    source_orientation: int,
    projected_axes: tuple[int, int, int],
    tolerance: float | None,
    maximum_normal_deviation: float | None,
    root_newton_steps: int = 0,
) -> tuple[_PieceSteps, ...]:
    """Piece proofs of sibling subtriangles, run together by `_run_piece_steps`."""
    return tuple(
        _face_piece_steps(
            surface,
            face,
            triangle,
            source_orientation,
            projected_axes,
            tolerance,
            maximum_normal_deviation,
            root_newton_steps,
        )
        for triangle in triangles
    )


def _face_piece_steps(
    surface: AdaptiveImplicitSurface,
    face: _FaceEnclosure,
    triangle: TriangleReference,
    source_orientation: int,
    projected_axes: tuple[int, int, int],
    tolerance: float | None,
    maximum_normal_deviation: float | None,
    root_newton_steps: int = 0,
) -> _PieceSteps:
    """Prove one subtriangle's scalar root chart and interval differential.

    The proof yields its field and Hessian box queries, so sibling pieces share
    one batched interval evaluation per step. ``root_newton_steps`` further
    narrows the root parameter interval, and so the piece's root box, by
    midpoint interval Newton steps after the proof.
    """
    (p_low, p_high), target_derivatives, conditioned_derivatives = _restricted_face(
        face, triangle
    )
    if np.array_equal(p_low, p_high):
        return (
            None,
            "Target coordinate map has no physical two-dimensional chart extent.",
            False,
        )
    center_low, center_high, offsets, center_tangents = _piece_center(face, triangle)
    fields, hessians, piece = yield _BoxRequests(
        ((p_low, p_high), (center_low, center_high)),
        ((p_low, p_high),),
        _PieceIntervalInputs(
            face, triangle, target_derivatives, center_tangents, offsets
        ),
    )
    (_, _), (center_value, center_gradient) = fields
    hessian_intervals = hessians[0]
    if piece is None:
        raise RuntimeError("An implicit piece omitted its interval residual.")
    gradient_p, gradient_norm, residual = piece
    if gradient_norm[0] <= 0.0:
        return None, "target face has no strict source-gradient norm enclosure", True
    if residual is None:
        raise RuntimeError("A regular implicit piece omitted its residual bounds.")
    value_low, value_high = residual
    residual = (value_low, value_high)
    exact_on_source = value_low == 0.0 and value_high == 0.0
    # The normal-line root parameter interval T contains 0 and the root estimated
    # at the piece center with a margin for the residual spread across the piece;
    # strict field signs at both ends of T certify it below.
    if exact_on_source:
        root_parameters: Interval = (0.0, 0.0)
    else:
        center_slope = float(
            sum(
                midpoint * midpoint
                for component in center_gradient
                for midpoint in (0.5 * (component[0] + component[1]),)
            )
        )
        center_parameter = (
            -0.5 * (center_value[0] + center_value[1]) / center_slope
            if center_slope > 0.0
            else math.nan
        )
        radius = 2.0 * (value_high - value_low) / (
            gradient_norm[0] * gradient_norm[0]
        ) + 0.5 * abs(center_parameter)
        lower = min(0.0, center_parameter - radius)
        upper = max(0.0, center_parameter + radius)
        # The root side spans twice its estimate: the face-independent doubling
        # bracket of a point lift then stays inside the certified interval.
        if center_parameter >= 0.0:
            upper *= 2.0
        else:
            lower *= 2.0
        root_parameters = (
            math.nextafter(lower, -math.inf),
            math.nextafter(upper, math.inf),
        )
    if not (math.isfinite(root_parameters[0]) and math.isfinite(root_parameters[1])):
        return None, "implicit root-chart normal tube is not finitely enclosed", True
    base_box = _interval_vector3(p_low, p_high)
    if exact_on_source:
        gradient_q = gradient_p
        directional_derivative = (
            math.nextafter(gradient_norm[0] * gradient_norm[0], 0.0),
            math.nextafter(gradient_norm[1] * gradient_norm[1], math.inf),
        )
    else:
        # A bracket that misses a strict endpoint sign widens on the failing
        # side until it is signed, its tube leaves the certified domain, or
        # phi' loses strict positivity on it; sign success then never hinges on
        # how the bracket estimate and the endpoint enclosures scale with the
        # piece. Each widening at least doubles the side, so the tube reaches
        # the domain boundary (or binary64 overflow) after finitely many rounds.
        while True:
            tube = _lifted_box(base_box, root_parameters, gradient_p)
            tube_lower, tube_upper = _box_arrays(tube)
            if (
                not (np.all(np.isfinite(tube_lower)) and np.all(np.isfinite(tube_upper)))
                or np.any(tube_lower < surface.volume.domain[0])
                or np.any(tube_upper > surface.volume.domain[1])
            ):
                return (
                    None,
                    "implicit root-chart tube leaves the certified source domain",
                    True,
                )
            endpoint_boxes = [
                _box_arrays(_lifted_box(base_box, (shift, shift), gradient_p))
                for shift in root_parameters
            ]
            shifted_centers = [
                _shifted_center_box(center_low, center_high, center_gradient, shift)
                for shift in root_parameters
            ]
            fields, _, _ = yield _BoxRequests(
                (
                    (tube_lower, tube_upper),
                    *endpoint_boxes,
                    *(box for box in shifted_centers if box is not None),
                )
            )
            gradient_q = fields[0][1]
            (_, minus_value_upper), minus_gradient = fields[1]
            (plus_value_lower, _), plus_gradient = fields[2]
            center_fields = iter(fields[3:])
            if shifted_centers[0] is not None:
                minus_value_upper = min(
                    minus_value_upper,
                    _mean_value_interval(
                        next(center_fields)[0],
                        _chain_slopes(
                            minus_gradient,
                            _shifted_tangents(
                                target_derivatives,
                                hessian_intervals,
                                (root_parameters[0], root_parameters[0]),
                            ),
                        ),
                        offsets,
                    )[1],
                )
            if shifted_centers[1] is not None:
                plus_value_lower = max(
                    plus_value_lower,
                    _mean_value_interval(
                        next(center_fields)[0],
                        _chain_slopes(
                            plus_gradient,
                            _shifted_tangents(
                                target_derivatives,
                                hessian_intervals,
                                (root_parameters[1], root_parameters[1]),
                            ),
                        ),
                        offsets,
                    )[0],
                )
            directional_derivative = sum_interval(
                (
                    _interval_multiply(gradient_q[0], gradient_p[0]),
                    _interval_multiply(gradient_q[1], gradient_p[1]),
                    _interval_multiply(gradient_q[2], gradient_p[2]),
                )
            )
            if directional_derivative[0] <= 0.0:
                return (
                    None,
                    "normal-line field derivative is not strictly positive",
                    True,
                )
            # phi(t) = f(P + t grad f(P)) has phi' >= D_lo on the tube of T, which
            # contains 0, so phi(T_hi) >= f(P) + T_hi D_lo and phi(T_lo) <=
            # f(P) + T_lo D_lo: the piece residual itself bounds both endpoint signs.
            if root_parameters[1] > 0.0:
                plus_value_lower = max(
                    plus_value_lower,
                    _interval_add(
                        (value_low, value_low),
                        _interval_multiply(
                            (root_parameters[1], root_parameters[1]),
                            (directional_derivative[0], directional_derivative[0]),
                        ),
                    )[0],
                )
            if root_parameters[0] < 0.0:
                minus_value_upper = min(
                    minus_value_upper,
                    _interval_add(
                        (value_high, value_high),
                        _interval_multiply(
                            (root_parameters[0], root_parameters[0]),
                            (directional_derivative[0], directional_derivative[0]),
                        ),
                    )[1],
                )
            minus_signed = minus_value_upper < 0.0
            plus_signed = plus_value_lower > 0.0
            if minus_signed and plus_signed:
                break
            span = max(-root_parameters[0], root_parameters[1])
            lower, upper = root_parameters
            # The monotone bounds above sign an endpoint once |T| D_lo exceeds
            # the residual on its side; jump past that point when it beats
            # doubling (the margin absorbs D_lo shrinking on the wider tube).
            if not minus_signed:
                lower = min(
                    2.0 * lower if lower < 0.0 else -span,
                    -1.25 * value_high / directional_derivative[0],
                )
            if not plus_signed:
                upper = max(
                    2.0 * upper if upper > 0.0 else span,
                    -1.25 * value_low / directional_derivative[0],
                )
            root_parameters = (
                math.nextafter(lower, -math.inf),
                math.nextafter(upper, math.inf),
            )
    maximum_root_parameter = max(-root_parameters[0], root_parameters[1])
    if not exact_on_source:
        # Mean-value (interval Newton) step: 0 = f(P) + t* grad f(xi) . grad f(P)
        # with xi on the certified segment, so t* lies in -f(P box) / D.
        root_parameters = _intersect_intervals(
            root_parameters,
            _interval_divide((-value_high, -value_low), directional_derivative),
        )
    map_derivatives = (
        target_derivatives
        if exact_on_source
        else _chart_derivative_intervals(
            target_derivatives,
            gradient_p,
            gradient_q,
            hessian_intervals,
            root_parameters,
        )
    )
    if map_derivatives is None:
        return (
            None,
            "implicit root-chart differential denominator contains zero",
            True,
        )
    # With R_u = Pi B P_u, where Pi projects along grad f(P) onto grad f(R)^perp,
    # det[R_u, R_v, grad f(R)] = det[B P_u, B P_v, grad f(P)] |grad f(R)|^2 /
    # (grad f(R) . grad f(P)); this avoids the dependency of the projected rows.
    # A needle face uses det[B DP K, grad f(P)] / det K with its conditioner K,
    # whose conditioned tangents do not cancel in the cross product.
    source_norm = _interval_vector_norm_bounds(gradient_q)
    if conditioned_derivatives is None or face.conditioner is None:
        normal_area = _normal_area_interval(
            _shifted_tangents(target_derivatives, hessian_intervals, root_parameters),
            gradient_p,
            source_orientation,
        )
    else:
        (k00, k01), (k10, k11) = face.conditioner
        conditioner_determinant = k00 * k11 - k01 * k10
        normal_area = _interval_multiply(
            _normal_area_interval(
                _shifted_tangents(
                    conditioned_derivatives, hessian_intervals, root_parameters
                ),
                gradient_p,
                source_orientation,
            ),
            _exact_interval(1 / conditioner_determinant),
        )
    cross_dot = _interval_multiply(
        normal_area,
        _interval_divide(
            _interval_multiply(source_norm, source_norm), directional_derivative
        ),
    )
    chart_jacobian = cross_dot[0]
    if cross_dot[0] <= 0.0:
        if cross_dot[1] <= 0.0:
            # Every Jacobian in the enclosure is non-positive, so the actual chart
            # folds against its source orientation on this piece.
            return (
                None,
                "implicit source chart Jacobian is certifiably non-positive in its "
                "source orientation",
                False,
            )
        return (
            None,
            "implicit source chart Jacobian is not strictly positive in its source orientation",
            True,
        )
    # The normal of DP K is det K times the normal of DP, so a conditioned
    # needle face measures its normal from the non-canceling tangent pair.
    normal_derivatives = target_derivatives
    normal_orientation = source_orientation
    if conditioned_derivatives is not None and face.conditioner is not None:
        (k00, k01), (k10, k11) = face.conditioner
        normal_derivatives = conditioned_derivatives
        if k00 * k11 - k01 * k10 < 0:
            normal_orientation = -source_orientation
    tangent_u: IntervalVector3 = (
        normal_derivatives[0][0],
        normal_derivatives[1][0],
        normal_derivatives[2][0],
    )
    tangent_v: IntervalVector3 = (
        normal_derivatives[0][1],
        normal_derivatives[1][1],
        normal_derivatives[2][1],
    )
    target_normal = _normal_angle_bounds(
        tangent_u, tangent_v, gradient_q, normal_orientation
    )
    lower_distance = 0.0
    f_abs_lower = _point_interval(residual)
    directional_upper = sum(
        max(abs(gradient_q[axis][0]), abs(gradient_q[axis][1]))
        * max(abs(gradient_p[axis][0]), abs(gradient_p[axis][1]))
        for axis in range(3)
    )
    if directional_upper > 0.0:
        lower_distance = math.nextafter(
            f_abs_lower * gradient_norm[0] / directional_upper, 0.0
        )
    upper_distance = math.nextafter(
        max(-root_parameters[0], root_parameters[1]) * gradient_norm[1], math.inf
    )
    # A limit of pi admits every normal; the angle enclosure itself may round
    # past the binary64 pi.
    normal_limit = (
        maximum_normal_deviation
        if maximum_normal_deviation is not None and maximum_normal_deviation < math.pi
        else None
    )
    unresolved_requirement = (tolerance is not None and upper_distance > tolerance) or (
        normal_limit is not None and target_normal[1] > normal_limit
    )
    violated_requirement = (tolerance is not None and lower_distance > tolerance) or (
        normal_limit is not None and target_normal[0] > normal_limit
    )
    if violated_requirement:
        detail = (
            "certified lower target-to-root deviation or normal-angle lower bound "
            "exceeds its limit"
        )
        return None, detail, False
    normal_unresolved = normal_limit is not None and target_normal[1] > normal_limit
    if unresolved_requirement and not normal_unresolved and not exact_on_source:
        if tolerance is None:
            raise RuntimeError(
                "Unresolved tolerance refinement requires a declared tolerance."
            )
        # The tolerance alone is undecided. Both distance bounds above use
        # slope enclosures over the whole normal tube, which do not shrink
        # with the piece, so subdividing a near-band face alone never decides
        # it. Midpoint Newton steps narrow T to a width that does shrink, and
        # |t*| |grad f(P)| over the narrowed T bounds the distance both ways.
        narrowed = yield from _narrowed_root_parameters(
            base_box, gradient_p, root_parameters, _TOLERANCE_NEWTON_STEPS
        )
        narrowed_upper = math.nextafter(
            max(-narrowed[0], narrowed[1]) * gradient_norm[1], math.inf
        )
        # The root parameter nearest zero; the narrowed T contains every root.
        nearest = max(narrowed[0], -narrowed[1], 0.0)
        narrowed_lower = max(
            lower_distance, math.nextafter(nearest * gradient_norm[0], 0.0)
        )
        if narrowed_lower <= tolerance < narrowed_upper:
            centered = yield from _centered_root_distance(
                base_box,
                gradient_p,
                narrowed,
                target_derivatives,
                hessian_intervals,
                _interval_vector3(center_low, center_high),
                center_gradient,
                offsets,
            )
            if centered is not None:
                narrowed_lower = max(narrowed_lower, centered[0])
                narrowed_upper = min(narrowed_upper, centered[1])
        if narrowed_upper <= tolerance:
            root_parameters = narrowed
            upper_distance = narrowed_upper
            lower_distance = narrowed_lower
            unresolved_requirement = False
        elif narrowed_lower > tolerance:
            return (
                None,
                "certified lower target-to-root deviation exceeds tolerance",
                False,
            )
        elif (
            narrowed_lower >= tolerance - _TOLERANCE_STRADDLE_ULPS * math.ulp(tolerance)
            and narrowed_upper
            <= tolerance + _TOLERANCE_STRADDLE_ULPS * math.ulp(tolerance)
        ) or all(
            high - low <= _TOLERANCE_STRADDLE_ULPS * math.ulp(max(abs(low), abs(high)))
            for low, high in base_box
        ):
            # Either both endpoints sit at the tolerance in binary64, or the
            # piece's physical points already are binary64 neighbors: the
            # enclosure can no longer contract past the tolerance by splitting.
            return (
                None,
                "certified target-to-root deviation straddles tolerance at "
                "binary64 resolution",
                False,
            )
    if unresolved_requirement:
        return (
            None,
            "target-to-root or normal interval bound needs face subdivision",
            True,
        )
    lifted_parameters = (
        root_parameters
        if exact_on_source
        else (
            yield from _narrowed_root_parameters(
                base_box, gradient_p, root_parameters, root_newton_steps
            )
        )
    )
    return (
        _PieceProof(
            triangle,
            _prepare_barycentric_solver(triangle),
            maximum_root_parameter,
            max(-root_parameters[0], root_parameters[1]),
            _absolute_residual_interval(residual),
            (lower_distance, upper_distance),
            target_normal,
            math.nextafter(chart_jacobian, 0.0),
            gradient_norm[0],
            gradient_norm[1],
            directional_derivative[0],
            directional_derivative[1],
            (
                map_derivatives[projected_axes[1]],
                map_derivatives[projected_axes[2]],
            ),
            target_derivatives,
            conditioned_derivatives,
            base_box,
            gradient_p,
            root_parameters,
            _lifted_box(base_box, lifted_parameters, gradient_p),
        ),
        "",
        False,
    )


# Midpoint Newton steps a piece takes to decide a tolerance its plain root
# interval leaves undecided.
_TOLERANCE_NEWTON_STEPS = 3
# Ulps within which a tolerance-straddling distance enclosure, or the physical
# box of its piece, is at binary64 resolution and no split can decide it.
_TOLERANCE_STRADDLE_ULPS = 4


def _centered_root_distance(
    base_box: IntervalVector3,
    gradient_p: IntervalVector3,
    parameters: Interval,
    target_derivatives: IntervalDerivative3x2,
    hessian_p: IntervalMatrix3,
    center_box: IntervalVector3,
    center_gradient: IntervalVector3,
    offsets: IntervalVector2,
    /,
) -> Generator[_BoxRequests, _BoxResults, Interval | None]:
    """Enclose squared root displacement with its centered mean-value form.

    For R = P + t grad f(P), d|R-P|² = 2(R-P)·(dR-dP). Keeping that
    cancellation before applying reference offsets avoids first-order box
    overestimation near a stationary distance maximum. The center uses the
    same certified root branch, not a separately selected numerical root.
    """
    center_parameters = yield from _narrowed_root_parameters(
        center_box, center_gradient, parameters, _TOLERANCE_NEWTON_STEPS
    )
    center_norm = _interval_vector_norm_bounds(center_gradient)
    center_squared = _interval_multiply(
        _interval_square(center_parameters), _interval_square(center_norm)
    )
    tube = _lifted_box(base_box, parameters, gradient_p)
    fields, _, _ = yield _BoxRequests((_box_arrays(tube),))
    derivatives = _chart_derivative_intervals(
        target_derivatives, gradient_p, fields[0][1], hessian_p, parameters
    )
    if derivatives is None:
        return None
    root_derivatives = derivatives
    displacement = tuple(
        _interval_multiply(parameters, component) for component in gradient_p
    )

    def slope(column: int, /) -> Interval:
        return _interval_scale(
            sum_interval(
                tuple(
                    _interval_multiply(
                        displacement[axis],
                        _interval_subtract(
                            root_derivatives[axis][column],
                            target_derivatives[axis][column],
                        ),
                    )
                    for axis in range(3)
                )
            ),
            2.0,
        )

    squared = _mean_value_interval(center_squared, (slope(0), slope(1)), offsets)
    if not all(math.isfinite(value) for value in squared) or squared[1] < 0.0:
        return None
    return (
        math.nextafter(math.sqrt(max(0.0, squared[0])), 0.0),
        math.nextafter(math.sqrt(max(0.0, squared[1])), math.inf),
    )


def _narrowed_root_parameters(
    base_box: IntervalVector3,
    gradient_p: IntervalVector3,
    parameters: Interval,
    steps: int,
    /,
) -> Generator[_BoxRequests, _BoxResults, Interval]:
    """Narrow a certified normal-line root interval by midpoint interval Newton.

    For phi(t) = f(P + t grad f(P)) every root in ``parameters`` lies in
    m - phi(m) / phi'(T), with phi'(T) enclosed over the tube of T; unlike the
    step from t = 0 its width shrinks with the piece. A slope enclosure that is
    not strictly positive ends the narrowing.
    """
    for _ in range(steps):
        middle = 0.5 * parameters[0] + 0.5 * parameters[1]
        fields, _, _ = yield _BoxRequests(
            (
                _box_arrays(_lifted_box(base_box, (middle, middle), gradient_p)),
                _box_arrays(_lifted_box(base_box, parameters, gradient_p)),
            )
        )
        (middle_value, _), (_, tube_gradient) = fields
        slope = sum_interval(
            (
                _interval_multiply(tube_gradient[0], gradient_p[0]),
                _interval_multiply(tube_gradient[1], gradient_p[1]),
                _interval_multiply(tube_gradient[2], gradient_p[2]),
            )
        )
        if not slope[0] > 0.0:
            break
        parameters = _intersect_intervals(
            parameters,
            _interval_subtract((middle, middle), _interval_divide(middle_value, slope)),
        )
    return parameters


def _lifted_box(
    base: Sequence[Interval], scale: Interval, gradient: IntervalVector3, /
) -> IntervalVector3:
    """Enclose ``P + t grad f(P)`` for ``P`` in ``base`` and ``t`` in ``scale``."""
    return (
        _interval_add(base[0], _interval_multiply(scale, gradient[0])),
        _interval_add(base[1], _interval_multiply(scale, gradient[1])),
        _interval_add(base[2], _interval_multiply(scale, gradient[2])),
    )


def _box_arrays(box: IntervalVector3, /) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([value[0] for value in box], dtype=np.float64),
        np.asarray([value[1] for value in box], dtype=np.float64),
    )


def _normal_area_interval(
    derivatives: IntervalDerivative3x2,
    gradient: IntervalVector3,
    orientation: int,
) -> Interval:
    tangent_u = tuple(row[0] for row in derivatives)
    tangent_v = tuple(row[1] for row in derivatives)
    cross = (
        _interval_subtract(
            _interval_multiply(tangent_u[1], tangent_v[2]),
            _interval_multiply(tangent_u[2], tangent_v[1]),
        ),
        _interval_subtract(
            _interval_multiply(tangent_u[2], tangent_v[0]),
            _interval_multiply(tangent_u[0], tangent_v[2]),
        ),
        _interval_subtract(
            _interval_multiply(tangent_u[0], tangent_v[1]),
            _interval_multiply(tangent_u[1], tangent_v[0]),
        ),
    )
    result = sum_interval(
        tuple(_interval_multiply(cross[axis], gradient[axis]) for axis in range(3))
    )
    return _interval_scale(result, float(orientation))


_STANDARD_TRIANGLE = (
    (Fraction(0), Fraction(0)),
    (Fraction(1), Fraction(0)),
    (Fraction(0), Fraction(1)),
)


def _prove_face_triangles(
    prove: _PieceProver,
    triangles: Sequence[TriangleReference],
) -> _FaceSteps[tuple[tuple[_PieceProof, ...], str]]:
    """Prove target subtriangles, splitting only the pieces that need refinement.

    Each refinement generation is one face round, batched across faces.
    """
    pending = list(triangles)
    accepted: list[_PieceProof] = []
    while pending:
        children: list[TriangleReference] = []
        outcomes, _ = yield _FaceRound(prove(pending))
        for triangle, (proof, detail, refine) in zip(pending, outcomes, strict=True):
            if proof is not None:
                accepted.append(proof)
                continue
            if not refine:
                return tuple(accepted), detail
            split = _split_triangle(triangle)
            if split is None:
                return tuple(
                    accepted
                ), detail or "implicit chart reached target-parameter representability"
            children.extend(split)
        pending = children
    return tuple(accepted), ""


_IDENTITY_BASIS: FractionMatrix2 = (
    (Fraction(1), Fraction(0)),
    (Fraction(0), Fraction(1)),
)
# Vertices of the chord set of the standard triangle: the differences u1 - u2
# fill the hexagon spanned by these directions and their negatives.
_CHORD_DIRECTIONS = ((1, 0), (0, 1), (1, -1))


def _chord_errors(
    face: _FaceEnclosure, basis: FractionMatrix2, /
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Bound the chord-mean error ``|D^3 P[d, d, B e_j]| / 24`` per coordinate.

    For a map of degree at most three the chord mean of ``DP B`` differs from
    its midpoint value by ``D^2(DP)[d, d] B / 24``, whose column ``j`` is
    ``D^3 P[d, d, B e_j] / 24``. With ``d = B s`` this is
    ``sum_ab D^3 P[B e_a, B e_b, B e_j] s_a s_b / 24``: the directional third
    derivatives are formed exactly before their magnitudes are taken, and
    ``|s_a|`` is bounded by ``B^-1`` over the chord hexagon. A needle face's
    reference derivatives then cancel exactly along its conditioned basis
    instead of being bounded term by term and amplified by ``B``.
    """
    (k00, k01), (k10, k11) = basis
    determinant = k00 * k11 - k01 * k10
    inverse = (
        (k11 / determinant, -k01 / determinant),
        (-k10 / determinant, k00 / determinant),
    )
    extents = tuple(
        max(
            abs(inverse[axis][0] * x + inverse[axis][1] * y) for x, y in _CHORD_DIRECTIONS
        )
        for axis in range(2)
    )
    columns = ((k00, k10), (k01, k11))
    rows: list[tuple[float, float]] = []
    for along_uu, along_uv, along_vv in face.curvatures:
        # Third derivatives indexed by their number of v differentiations.
        thirds = (
            _enclosed_derivative(along_uu, 0),
            _enclosed_derivative(along_uu, 1),
            _enclosed_derivative(along_uv, 1),
            _enclosed_derivative(along_vv, 1),
        )
        if all(not third.center and not third.error for third in thirds):
            # A coordinate of degree at most two has an exact chord mean.
            rows.append((0.0, 0.0))
            continue
        row: list[float] = []
        for column in range(2):
            total = Fraction(0)
            for first in range(2):
                for second in range(2):
                    weights = [Fraction(0)] * 4
                    for p in range(2):
                        for q in range(2):
                            for r in range(2):
                                weights[p + q + r] += (
                                    columns[first][p]
                                    * columns[second][q]
                                    * columns[column][r]
                                )
                    center: Polynomial = {}
                    error = 0.0
                    for weight, third in zip(weights, thirds, strict=True):
                        if weight == 0:
                            continue
                        for exponent, coefficient in third.center.items():
                            center[exponent] = (
                                center.get(exponent, Fraction(0)) + weight * coefficient
                            )
                        if third.error:
                            error = math.nextafter(
                                error
                                + math.nextafter(
                                    _exact_interval(abs(weight))[1] * third.error,
                                    math.inf,
                                ),
                                math.inf,
                            )
                    magnitude = (
                        max(
                            abs(value)
                            for value in _widen(
                                _poly_interval(center, _STANDARD_TRIANGLE), error
                            )
                        )
                        if center or error
                        else 0.0
                    )
                    if not math.isfinite(magnitude):
                        unbounded = (math.inf, math.inf)
                        return unbounded, unbounded, unbounded
                    total += Fraction(magnitude) * extents[first] * extents[second]
            row.append(_exact_interval(total / 24)[1])
        rows.append((row[0], row[1]))
    return rows[0], rows[1], rows[2]


type _TransversalCertificate = Callable[
    [Sequence[_PieceProof]], _FaceSteps[tuple[float, tuple[int, ...]]]
]


def _interval_hull(values: Sequence[Interval], /) -> Interval:
    return min(value[0] for value in values), max(value[1] for value in values)


def _interval_square(value: Interval, /) -> Interval:
    lower, upper = value
    largest = math.nextafter(max(lower * lower, upper * upper), math.inf)
    if lower <= 0.0 <= upper:
        return 0.0, largest
    smallest = min(abs(lower), abs(upper))
    return max(0.0, math.nextafter(smallest * smallest, 0.0)), largest


def _proof_box_neighborhoods(
    items: PackedBVH, lower: np.ndarray, upper: np.ndarray, /
) -> tuple[np.ndarray, ...]:
    """Exact touching neighborhoods, in original piece order within each query."""
    queries = prepare_bvh(lower, upper, dtype=np.float64)
    blocks = list(bvh_overlap_pair_blocks(items, queries, include_touching=True))
    if not blocks:
        return tuple(np.empty(0, dtype=np.int64) for _ in range(lower.shape[0]))
    item_rows = np.concatenate([block[0] for block in blocks])
    query_rows = np.concatenate([block[1] for block in blocks])
    # Traversal order is not proof order. Restore the original flatnonzero order
    # before min/max reductions and interval hulls, including signed-zero ties.
    order = np.lexsort((item_rows, query_rows))
    item_rows = item_rows[order]
    counts = np.bincount(query_rows, minlength=lower.shape[0])
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
    return tuple(
        item_rows[first:last]
        for first, last in zip(offsets[:-1], offsets[1:], strict=True)
    )


def _transversal_neighborhoods(
    pieces: Sequence[_PieceProof], /
) -> Generator[
    tuple[
        int,
        tuple[np.ndarray, ...],
        tuple[np.ndarray, ...],
        tuple[tuple[np.ndarray, np.ndarray], ...],
    ],
    None,
    None,
]:
    """Prepare local collision/chord neighborhoods without all-piece scans."""
    root_boxes = np.asarray([piece.root_box for piece in pieces], dtype=np.float64)
    target_boxes = np.asarray([piece.target_box for piece in pieces], dtype=np.float64)
    corners = np.asarray(
        [
            [[float(value) for value in point] for point in piece.triangle]
            for piece in pieces
        ],
        dtype=np.float64,
    )
    reference_low = corners.min(axis=1)
    reference_high = corners.max(axis=1)
    roots = prepare_bvh(root_boxes[:, :, 0], root_boxes[:, :, 1], dtype=np.float64)
    references = prepare_bvh(reference_low, reference_high, dtype=np.float64)
    # Even a fully overlapping query batch retains at most this Cartesian
    # working set; one query's true neighborhood remains output-sized.
    width = max(1, min(_PROOF_WORKSET_SIZE, _PROOF_WORKSET_SIZE**2 // len(pieces)))
    # Preserve the original widening of rounded reference corners.
    slack = 4.0 * np.finfo(np.float64).eps
    for start in range(0, len(pieces), width):
        selected = root_boxes[start : start + width]
        neighborhoods = _proof_box_neighborhoods(
            roots, selected[:, :, 0], selected[:, :, 1]
        )
        hessian_boxes = tuple(
            (
                target_boxes[rows, :, 0].min(axis=0),
                target_boxes[rows, :, 1].max(axis=0),
            )
            for rows in neighborhoods
        )
        region_low = np.asarray(
            [reference_low[rows].min(axis=0) - slack for rows in neighborhoods],
            dtype=np.float64,
        )
        region_high = np.asarray(
            [reference_high[rows].max(axis=0) + slack for rows in neighborhoods],
            dtype=np.float64,
        )
        midpoint_pieces = _proof_box_neighborhoods(references, region_low, region_high)
        yield start, neighborhoods, midpoint_pieces, hessian_boxes


def _transversal_injectivity(
    face: _FaceEnclosure,
    orientation: int,
    /,
) -> _FaceSteps[_TransversalCertificate]:
    """Certify whole-face injectivity of the normal-line root chart directly.

    If ``R(u1) = R(u2)`` with ``R = P + t grad f(P)``, the mean-value forms
    ``P1 - P2 = A (u1 - u2)`` and ``grad f(P2) - grad f(P1) = H (P2 - P1)`` give
    ``(I + t1 H) A (u1 - u2) = (t2 - t1) grad f(P2)``, so
    ``det[(I + t1 H) A_u, (I + t1 H) A_v, grad f(P2)] = 0``: the polynomial
    ``M + t1 L + t1^2 Q`` in the root parameter ``t1`` of ``P1``. ``H`` is the
    mean Hessian on the segment ``P1 P2``. ``A`` is the chord mean of ``DP``;
    with ``m`` the chord midpoint and ``d = u1 - u2``, a map of degree at most
    three has ``A = DP(m) + D^2(DP)[d, d] / 24`` exactly.

    With ``u1`` in piece ``i`` and ``u2`` in piece ``j``, a collision needs the
    pieces' root boxes to meet. The certificate is a strictly signed enclosure
    of the determinant for every such pair, in one of three forms: every
    piece's ``A`` with the whole-face gradient and Hessian; the face hull of
    ``A`` with every piece's gradient and the whole-face Hessian; or, per piece
    ``j``, its gradient, the Hessian over the target boxes of the pieces whose
    root boxes meet its own, their root parameters, and the chord means of the
    pieces meeting the reference bounding box of those pieces (which contains
    every chord midpoint). The last form localizes with refinement, so pieces
    blocking it are returned for splitting.

    Returns a step function of the face pieces giving the normalized lower
    bound of the determinant (0.0 when no form is strictly signed) and the
    indices of the pieces blocking the local form.
    """
    face_low, face_high = _enclosed_box(face, _STANDARD_TRIANGLE)
    face_fields: tuple[IntervalVector3, IntervalMatrix3] | None = None
    if np.all(np.isfinite(face_low)) and np.all(np.isfinite(face_high)):
        _, results = yield _FaceRound(
            queries=(_BoxRequests(((face_low, face_high),), ((face_low, face_high),)),)
        )
        ((_, face_gradient),), (face_hessian,), _ = results[0]
        face_fields = (face_gradient, face_hessian)
    conditioner = face.conditioner
    # For a conditioned face A K replaces A: det[A K, w] = det K det[A, w].
    errors = _chord_errors(face, _IDENTITY_BASIS if conditioner is None else conditioner)
    inverse_determinant = (
        None
        if conditioner is None
        else _exact_interval(
            1
            / (
                conditioner[0][0] * conditioner[1][1]
                - conditioner[0][1] * conditioner[1][0]
            )
        )
    )

    def chord_mean(piece: _PieceProof, /) -> IntervalDerivative3x2 | None:
        derivatives = (
            piece.target_derivatives
            if conditioner is None
            else piece.conditioned_derivatives
        )
        if derivatives is None:
            return None

        def widened(axis: int, /) -> IntervalVector2:
            row, error = derivatives[axis], errors[axis]
            return (
                _interval_add(row[0], (-error[0], error[0])),
                _interval_add(row[1], (-error[1], error[1])),
            )

        return widened(0), widened(1), widened(2)

    def chord_hull(chords: Sequence[IntervalDerivative3x2], /) -> IntervalDerivative3x2:
        def row(axis: int, /) -> IntervalVector2:
            return (
                _interval_hull([chord[axis][0] for chord in chords]),
                _interval_hull([chord[axis][1] for chord in chords]),
            )

        return row(0), row(1), row(2)

    def bent_columns(
        chord: IntervalDerivative3x2, hessian: IntervalMatrix3, /
    ) -> tuple[IntervalVector3, IntervalVector3]:
        def hessian_times(column: IntervalVector3, /) -> IntervalVector3:
            return (
                sum_interval(
                    tuple(_interval_multiply(hessian[0][k], column[k]) for k in range(3))
                ),
                sum_interval(
                    tuple(_interval_multiply(hessian[1][k], column[k]) for k in range(3))
                ),
                sum_interval(
                    tuple(_interval_multiply(hessian[2][k], column[k]) for k in range(3))
                ),
            )

        return (
            hessian_times((chord[0][0], chord[1][0], chord[2][0])),
            hessian_times((chord[0][1], chord[1][1], chord[2][1])),
        )

    def determinant(
        chord: IntervalDerivative3x2,
        direction: IntervalVector3,
        hessian: IntervalMatrix3,
        parameters: Interval,
        /,
        bent: tuple[IntervalVector3, IntervalVector3] | None = None,
    ) -> Interval:
        def triple(first: IntervalVector3, second: IntervalVector3, /) -> Interval:
            return _normal_area_interval(
                (
                    (first[0], second[0]),
                    (first[1], second[1]),
                    (first[2], second[2]),
                ),
                direction,
                orientation,
            )

        column_u: IntervalVector3 = (chord[0][0], chord[1][0], chord[2][0])
        column_v: IntervalVector3 = (chord[0][1], chord[1][1], chord[2][1])
        bent_u, bent_v = bent_columns(chord, hessian) if bent is None else bent
        linear = _interval_add(triple(bent_u, column_v), triple(column_u, bent_v))
        value = _interval_add(
            _interval_add(
                triple(column_u, column_v), _interval_multiply(parameters, linear)
            ),
            _interval_multiply(_interval_square(parameters), triple(bent_u, bent_v)),
        )
        if inverse_determinant is None:
            return value
        return _interval_multiply(value, inverse_determinant)

    face_tangents = tuple(
        tuple(_enclosed_interval(value, _STANDARD_TRIANGLE) for value in row)
        for row in face.tangents
    )
    area_norm = _interval_vector_norm_bounds(
        (
            _interval_subtract(
                _interval_multiply(face_tangents[1][0], face_tangents[2][1]),
                _interval_multiply(face_tangents[2][0], face_tangents[1][1]),
            ),
            _interval_subtract(
                _interval_multiply(face_tangents[2][0], face_tangents[0][1]),
                _interval_multiply(face_tangents[0][0], face_tangents[2][1]),
            ),
            _interval_subtract(
                _interval_multiply(face_tangents[0][0], face_tangents[1][1]),
                _interval_multiply(face_tangents[1][0], face_tangents[0][1]),
            ),
        )
    )[1]

    def margin(
        pieces: Sequence[_PieceProof], /
    ) -> _FaceSteps[tuple[float, tuple[int, ...]]]:
        scale = area_norm * max(
            _interval_vector_norm_bounds(piece.source_gradient)[1] for piece in pieces
        )
        chords = [chord_mean(piece) for piece in pieces]
        known = [chord for chord in chords if chord is not None]
        if not math.isfinite(scale) or scale <= 0.0 or len(known) != len(chords):
            return 0.0, ()
        best = 0.0
        if face_fields is not None:
            face_gradient, face_hessian = face_fields
            bends = [bent_columns(chord, face_hessian) for chord in known]
            parameters = _interval_hull([piece.root_parameters for piece in pieces])
            # |(I + tH)^-1 g - g|_inf <= rho / (1 - rho) |g|_inf with
            # rho = |t| ||H||_inf bounds the direction of the inverted form
            # det[A_u, A_v, (I + t1 H)^-1 grad f(P2)] without its t1 expansion.
            contraction = math.nextafter(
                max(-parameters[0], parameters[1])
                * max(
                    sum(max(abs(entry[0]), abs(entry[1])) for entry in row)
                    for row in face_hessian
                ),
                math.inf,
            )
            if math.isfinite(contraction) and contraction < 1.0:
                perturbation = math.nextafter(
                    contraction
                    / math.nextafter(1.0 - contraction, 0.0)
                    * max(max(abs(entry[0]), abs(entry[1])) for entry in face_gradient),
                    math.inf,
                )
                direction: IntervalVector3 = (
                    _interval_add(face_gradient[0], (-perturbation, perturbation)),
                    _interval_add(face_gradient[1], (-perturbation, perturbation)),
                    _interval_add(face_gradient[2], (-perturbation, perturbation)),
                )
                best = max(
                    best,
                    min(
                        determinant(chord, direction, face_hessian, (0.0, 0.0), bent)[0]
                        for chord, bent in zip(known, bends, strict=True)
                    ),
                )
            # Every midpoint piece's chord mean against the whole-face gradient.
            best = max(
                best,
                min(
                    determinant(chord, face_gradient, face_hessian, parameters, bent)[0]
                    for chord, bent in zip(known, bends, strict=True)
                ),
            )
            # The face hull of the chord means against every piece's gradient.
            hull = chord_hull(known)
            hull_bent = bent_columns(hull, face_hessian)
            best = max(
                best,
                min(
                    determinant(
                        hull, piece.source_gradient, face_hessian, parameters, hull_bent
                    )[0]
                    for piece in pieces
                ),
            )
            if best > 0.0:
                return math.nextafter(best / scale, 0.0), ()
        lower = math.inf
        blocking: set[int] = set()
        for (
            start,
            neighborhoods,
            midpoint_rows,
            hessian_boxes,
        ) in _transversal_neighborhoods(pieces):
            _, results = yield _FaceRound(queries=(_BoxRequests((), hessian_boxes),))
            hessians = results[0][1]
            for offset, (neighborhood, midpoint_pieces, hessian) in enumerate(
                zip(neighborhoods, midpoint_rows, hessians, strict=True)
            ):
                row = start + offset
                piece = pieces[row]
                value = determinant(
                    chord_hull([known[index] for index in midpoint_pieces]),
                    piece.source_gradient,
                    hessian,
                    _interval_hull(
                        [pieces[index].root_parameters for index in neighborhood]
                    ),
                )[0]
                if value > 0.0:
                    lower = min(lower, value)
                else:
                    blocking.update(int(index) for index in neighborhood)
                    blocking.add(row)
        if blocking:
            return 0.0, tuple(sorted(blocking))
        return math.nextafter(lower / scale, 0.0), ()

    return margin


def _injectivity_preconditioners(
    pieces: tuple[_PieceProof, ...], /
) -> tuple[FractionMatrix2, ...]:
    """Candidate preconditioners from the area-weighted mean projected Jacobian.

    With the mean ``M``, ``M^-1`` makes ``C J`` the identity at the mean, while
    ``M^T / |M|_F^2`` pairs each chord image with its mean image,
    ``(v-u)·C J (v-u) = (M d)·(J d)``, which a rotating Jacobian keeps positive
    on thin faces where ``M^-1`` amplifies the rotation by the condition number.
    """
    total = np.zeros((2, 2), dtype=np.float64)
    weight = 0.0
    for piece in pieces:
        midpoint = np.asarray(
            [
                [0.5 * (value[0] + value[1]) for value in row]
                for row in piece.target_jacobian
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(midpoint)):
            continue
        area = float(abs(_fraction_barycentric_area(piece.triangle)))
        total += area * midpoint
        weight += area
    if weight <= 0.0:
        return ()
    mean = total / weight
    if not np.all(np.isfinite(mean)):
        return ()
    exact = tuple(tuple(Fraction(float(value)) for value in row) for row in mean)
    determinant = exact[0][0] * exact[1][1] - exact[0][1] * exact[1][0]
    if determinant == 0:
        return ()
    # The exact inverse, correctly rounded: no LAPACK pivoting decides it.
    candidates: list[np.ndarray] = []
    try:
        candidates.append(
            np.asarray(
                (
                    (
                        float(exact[1][1] / determinant),
                        float(-exact[0][1] / determinant),
                    ),
                    (
                        float(-exact[1][0] / determinant),
                        float(exact[0][0] / determinant),
                    ),
                ),
                dtype=np.float64,
            )
        )
    except OverflowError:
        pass
    candidates.append(mean.T / float(np.sum(mean * mean)))
    return tuple(
        (
            (Fraction(float(matrix[0, 0])), Fraction(float(matrix[0, 1]))),
            (Fraction(float(matrix[1, 0])), Fraction(float(matrix[1, 1]))),
        )
        for matrix in candidates
        if np.all(np.isfinite(matrix))
    )


def _preconditioners_agree(first: FractionMatrix2, second: FractionMatrix2, /) -> bool:
    """Whether two mean preconditioners agree to 1% of their largest entry."""
    scale = max(abs(value) for row in first for value in row)
    return all(
        abs(left - right) <= scale / 100
        for row_first, row_second in zip(first, second, strict=True)
        for left, right in zip(row_first, row_second, strict=True)
    )


def _certify_face_injectivity(
    prove: _PieceProver,
    transversal: _TransversalCertificate,
    pieces: tuple[_PieceProof, ...],
) -> _FaceSteps[tuple[tuple[_PieceProof, ...], float, str]]:
    """Prove the projected root chart injective on the whole convex target face.

    Each generation first tries the transversal certificate on the current
    pieces. Otherwise, for a preconditioner ``C`` of the current pieces and
    distinct face points ``u, v``, the mean-value form gives
    ``(v-u)·C(F(v)-F(u)) = ∫ (v-u)·C J(u+s(v-u)) (v-u) ds``, so ``F`` is
    injective when ``sym(C J)`` is positive definite at every face point. Each
    piece checks its own Jacobian enclosure against every candidate ``C``. The
    pieces blocking the local transversal form split together with the
    undecided pieces of the best unrefuted candidate, so both certificates
    sharpen with the pieces. A candidate set is final once every candidate is
    refuted by a piece and refinement no longer moves them or leaves nothing
    undecided; the proof refuses when it is final and no piece blocks the local
    transversal form, and refinement ends at target-parameter representability.
    """
    current = list(pieces)
    previous: tuple[FractionMatrix2, ...] = ()
    while True:
        transversal_margin, blocking = yield from transversal(current)
        if transversal_margin > 0.0:
            return tuple(current), transversal_margin, ""
        candidates = _injectivity_preconditioners(tuple(current))
        monotone_split: list[int] = []
        refusal = "Implicit root chart has no invertible mean projected Jacobian."
        if candidates:
            outcomes: list[tuple[bool, list[int]]] = []
            for preconditioner in candidates:
                undecided: list[int] = []
                margin = math.inf
                refuted_any = False
                for index, piece in enumerate(current):
                    piece_margin, refuted = _projected_injectivity_margin(
                        piece.target_jacobian, preconditioner
                    )
                    if piece_margin > 0.0 or refuted:
                        margin = min(margin, piece_margin)
                        refuted_any = refuted_any or refuted
                    else:
                        undecided.append(index)
                if not refuted_any and not undecided:
                    return tuple(current), margin, ""
                outcomes.append((refuted_any, undecided))
            # A refutation is final once refinement no longer moves the mean
            # preconditioners; refusing is always sound, it only withholds a proof.
            settled = len(previous) == len(candidates) and all(
                _preconditioners_agree(first, second)
                for first, second in zip(previous, candidates, strict=True)
            )
            open_outcomes = [outcome for outcome in outcomes if outcome[1]]
            refusal = (
                "Implicit root chart is not strongly monotone under its mean "
                "projected-Jacobian preconditioners."
            )
            if not (
                all(outcome[0] for outcome in outcomes) and (settled or not open_outcomes)
            ):
                unrefuted = [outcome for outcome in open_outcomes if not outcome[0]]
                _, monotone_split = min(
                    unrefuted or open_outcomes, key=lambda outcome: len(outcome[1])
                )
            previous = candidates
        split_rows = sorted(set(blocking) | set(monotone_split))
        if not split_rows:
            return pieces, 0.0, refusal
        children: list[TriangleReference] = []
        for row in split_rows:
            split = _split_triangle(current[row].triangle)
            if split is None:
                return (
                    pieces,
                    0.0,
                    "Implicit root-chart injectivity reached target-parameter representability.",
                )
            children.extend(split)
        refined, detail = yield from _prove_face_triangles(prove, children)
        if detail:
            return pieces, 0.0, detail
        kept = set(split_rows)
        current = [piece for row, piece in enumerate(current) if row not in kept] + list(
            refined
        )


def _grid_corner(values: np.ndarray, /) -> GridCorner:
    return (int(values[0]), int(values[1]), int(values[2]))


def _canonical_grid_edge(edge: GridEdge, /) -> GridEdge:
    return edge if edge[0] <= edge[1] else (edge[1], edge[0])


def _grid_edge(values: np.ndarray, /) -> GridEdge:
    if values.shape != (2, 3):
        raise ValueError(
            "An adaptive root edge requires two three-dimensional grid keys."
        )
    return _canonical_grid_edge((_grid_corner(values[0]), _grid_corner(values[1])))


def _source_cell_key(values: np.ndarray, /) -> SourceCellKey:
    if values.shape != (4,):
        raise ValueError(
            "An adaptive source cell key requires level and three grid indices."
        )
    return (int(values[0]), int(values[1]), int(values[2]), int(values[3]))


def _root_edge_triangle(values: np.ndarray, /) -> RootEdgeTriangle:
    if values.shape != (3, 2, 3):
        raise ValueError(
            "An implicit chart requires three exact scaffold root-edge keys."
        )
    return (
        (_grid_corner(values[0, 0]), _grid_corner(values[0, 1])),
        (_grid_corner(values[1, 0]), _grid_corner(values[1, 1])),
        (_grid_corner(values[2, 0]), _grid_corner(values[2, 1])),
    )


def _token_chart(
    tokens: tuple[tuple[tuple[int, int], ...], ...], /
) -> tuple[tuple[Fraction, ...], ...]:
    # Per-row witness reads use token fields: binding a witness method builds an
    # equinox bound-method module that flattens the whole witness on every row.
    return tuple(
        tuple(Fraction(numerator, denominator) for numerator, denominator in point)
        for point in tokens
    )


def _reference_triangle(points: tuple[tuple[Fraction, ...], ...], /) -> ReferenceTriangle:
    if (
        len(points) != 3
        or not points[0]
        or len(points[1]) != len(points[0])
        or len(points[2]) != len(points[0])
    ):
        raise ValueError(
            "An implicit target chart requires three equal-dimensional exact corners."
        )
    return points[0], points[1], points[2]


def _source_parameter_triangle(
    points: tuple[tuple[Fraction, ...], ...], /
) -> TriangleReference:
    if len(points) != 3 or any(len(point) != 2 for point in points):
        raise ValueError(
            "An implicit source parameter chart requires three exact 2D corners."
        )
    return (
        (points[0][0], points[0][1]),
        (points[1][0], points[1][1]),
        (points[2][0], points[2][1]),
    )


@dataclass(frozen=True, slots=True)
class _TargetMapSource:
    """Resolved coordinate elements, routes and rational source bank of a target map."""

    elements: tuple[object, ...]
    routes: tuple[np.ndarray, ...]
    source_bank: CoordinateSourceBank


def _target_map_source(mesh: CellMesh, geometry: CellGeometrySpec, /) -> _TargetMapSource:
    elements, routes, _ = geometry.resolve(mesh)
    return _TargetMapSource(
        tuple(elements),
        tuple(np.asarray(route, dtype=np.int64) for route in routes),
        geometry.rational_source_coordinates(),
    )


def _target_cell_coordinate_expressions(
    target: _TargetMapSource,
    block_index: int,
    cell_row: int,
    /,
) -> Polynomial3:
    element = target.elements[block_index]
    if not isinstance(element, ScalarCoordinateElement):
        raise TypeError(
            "Implicit source charts require standard scalar coordinate elements."
        )
    local_route = target.routes[block_index][cell_row]
    local: CoordinateSourceBank = tuple(
        target.source_bank[int(index)] for index in local_route
    )
    raw: tuple[Expression, ...] = coordinate_map_expressions(
        element, local, cell_row=cell_row
    )
    if len(raw) != 3:
        raise ValueError(
            "Adaptive implicit P2/P3 charts require three exact target coordinates."
        )
    first, second, third = raw
    if (
        not isinstance(first, dict)
        or not isinstance(second, dict)
        or not isinstance(third, dict)
        or any(
            not isinstance(coefficient, (Fraction, RadicalElement))
            for expression in (first, second, third)
            if isinstance(expression, dict)
            for coefficient in expression.values()
        )
    ):
        raise ValueError(
            "Adaptive implicit P2/P3 charts require exact algebraic polynomial target maps."
        )
    return first, second, third


class _SourceRootRows:
    """Borrow root arrays and retain only requested edge lookups."""

    def __init__(self, surface: AdaptiveImplicitSurface) -> None:
        scaffold = surface.scaffold
        self.edges = np.asarray(scaffold.root_edge_ids, dtype=np.int64)
        self.points = np.asarray(scaffold.root_points, dtype=np.float64)
        self.errors = np.asarray(scaffold.root_errors, dtype=np.float64)
        if self.edges.ndim != 3 or self.edges.shape[1:] != (2, 3):
            raise ValueError(
                "An adaptive root edge requires two three-dimensional grid keys."
            )
        if len(self.edges) != len(self.points) or len(self.edges) != len(self.errors):
            raise ValueError("Root edge, point, and error rows must align.")
        self.rows: dict[GridEdge, int | None] = {}

    def prepare(self, keys: Sequence[GridEdge]) -> None:
        missing = list(dict.fromkeys(key for key in keys if key not in self.rows))
        if not missing:
            return
        # Both endpoint orders map to the same canonical edge. Later rows win,
        # exactly as in the original dictionary construction.
        probes: dict[tuple[int, ...], GridEdge] = {}
        for key in missing:
            self.rows[key] = None
            probes[(*key[0], *key[1])] = key
            probes[(*key[1], *key[0])] = key
        for row, key in _matching_integer_rows(self.edges, tuple(probes)):
            self.rows[probes[key]] = row

    def __contains__(self, key: GridEdge) -> bool:
        self.prepare((key,))
        return self.rows[key] is not None

    def __getitem__(self, key: GridEdge) -> tuple[np.ndarray, float]:
        self.prepare((key,))
        row = self.rows[key]
        if row is None:
            raise KeyError(key)
        return self.points[row], float(self.errors[row])


def _matching_integer_rows(
    rows: np.ndarray, probes: Sequence[tuple[int, ...]], /
) -> Generator[tuple[int, tuple[int, ...]], None, None]:
    """Find requested integer tuples in bounded chunks, in source order."""
    if not probes:
        return
    width = len(probes[0])
    dtype = np.dtype([(f"f{i}", np.int64) for i in range(width)])
    query = np.asarray(probes, dtype=np.int64).reshape(-1, width)
    ordered = np.sort(query.view(dtype).reshape(-1))
    for start in range(0, len(rows), 8192):
        part = np.ascontiguousarray(rows[start : start + 8192]).reshape(-1, width)
        records = part.view(dtype).reshape(-1)
        positions = np.searchsorted(ordered, records)
        valid = positions < len(ordered)
        valid[valid] = ordered[positions[valid]] == records[valid]
        for offset in np.flatnonzero(valid):
            yield start + int(offset), tuple(int(value) for value in part[offset])


class _RootRowsByPoint:
    """Exact point-byte lookup, resolving duplicate edges before least-edge ties."""

    def __init__(self, roots: _SourceRootRows) -> None:
        self.roots = roots
        self.rows: dict[bytes, GridEdge | None] = {}

    def prepare(self, keys: Sequence[bytes]) -> None:
        missing = list(dict.fromkeys(key for key in keys if key not in self.rows))
        if not missing:
            return
        for key in missing:
            self.rows[key] = None
        points = self.roots.points
        query = np.frombuffer(b"".join(missing), dtype=np.dtype((np.void, 24)))
        for start in range(0, len(points), 8192):
            part = np.ascontiguousarray(points[start : start + 8192])
            records = part.view(query.dtype).reshape(-1)
            matches = np.isin(records, query)
            candidates: dict[bytes, list[tuple[GridEdge, int]]] = {}
            for offset in np.flatnonzero(matches):
                row = start + int(offset)
                key = points[row].tobytes()
                candidates.setdefault(key, []).append(
                    (_grid_edge(self.roots.edges[row]), row)
                )
            edges = tuple(edge for rows in candidates.values() for edge, _ in rows)
            existing = set(self.roots.rows)
            self.roots.prepare(edges)
            for key, rows in candidates.items():
                live = [edge for edge, row in rows if self.roots.rows[edge] == row]
                if live:
                    edge = min(live)
                    previous = self.rows[key]
                    if previous is None or edge < previous:
                        self.rows[key] = edge
            for edge in edges:
                if edge not in existing:
                    self.roots.rows.pop(edge, None)
        # The chosen edges are all that later corner lookups need.
        self.roots.prepare(tuple(edge for edge in self.rows.values() if edge is not None))

    def get(self, key: bytes) -> GridEdge | None:
        self.prepare((key,))
        return self.rows[key]


class _SourceCellRows:
    """Borrow cell IDs and cache only queried rows, preserving last-row wins."""

    def __init__(self, surface: AdaptiveImplicitSurface) -> None:
        self.cells = np.asarray(surface.scaffold.cell_indices, dtype=np.int64)
        self.surface = surface
        self.projection_axes: dict[int, tuple[bool, int]] = {}
        if self.cells.ndim != 2 or self.cells.shape[1] != 4:
            raise ValueError(
                "An adaptive source cell key requires level and three grid indices."
            )
        self.rows: dict[SourceCellKey, int | None] = {}

    def prepare(self, keys: Sequence[SourceCellKey]) -> None:
        missing = list(dict.fromkeys(key for key in keys if key not in self.rows))
        if not missing:
            return
        self.rows.update(dict.fromkeys(missing))
        for row, key in _matching_integer_rows(self.cells, missing):
            self.rows[(key[0], key[1], key[2], key[3])] = row

    def prepare_projection_axes(self, keys: Sequence[SourceCellKey], /) -> None:
        """Evaluate the crease decisions for the current frontier of source cells."""
        from ._adaptive_discovery import _branch_bounds, _ledger_crease_cells

        self.prepare(keys)
        scaffold = self.surface.scaffold
        pending: list[int] = []
        seen: set[int] = set()
        for key in keys:
            row = self.rows[key]
            if row is None or row in seen or row in self.projection_axes:
                continue
            seen.add(row)
            lower = np.asarray(scaffold.cell_gradient_lower[row], dtype=np.float64)
            upper = np.asarray(scaffold.cell_gradient_upper[row], dtype=np.float64)
            if not np.any((lower > 0.0) | (upper < 0.0)):
                pending.append(row)
        bounds = self.surface.volume.bounds
        for start in range(0, len(pending), _PROOF_WORKSET_SIZE):
            rows = pending[start : start + _PROOF_WORKSET_SIZE]
            boxes = np.asarray(scaffold.cell_boxes[rows], dtype=np.float64)
            crease = _ledger_crease_cells(bounds, boxes[:, 0], boxes[:, 1])
            crease_rows = np.flatnonzero(crease)
            tree = bounds.branch_tree() if crease_rows.size else None
            slopes = (
                _branch_bounds(tree, boxes[crease_rows, 0], boxes[crease_rows, 1])[2]
                if tree is not None
                else np.zeros((crease_rows.size, 3), dtype=np.int8)
            )
            for row in rows:
                self.projection_axes[row] = (False, 0)
            for offset, position in enumerate(crease_rows):
                row = rows[int(position)]
                monotone = np.flatnonzero(slopes[offset])
                lower = scaffold.cell_gradient_lower[row]
                upper = scaffold.cell_gradient_upper[row]
                axis = (
                    int(monotone[0])
                    if monotone.size
                    else int(np.argmax(np.abs(lower + upper)))
                )
                self.projection_axes[row] = (True, axis)

    def get(self, key: SourceCellKey) -> int | None:
        self.prepare((key,))
        return self.rows[key]


def _source_root_rows(surface: AdaptiveImplicitSurface) -> _SourceRootRows:
    return _SourceRootRows(surface)


def _root_rows_by_point(root_rows: _SourceRootRows, /) -> _RootRowsByPoint:
    return _RootRowsByPoint(root_rows)


def _source_cell_rows(surface: AdaptiveImplicitSurface, /) -> _SourceCellRows:
    return _SourceCellRows(surface)


def _box_distance_lower(point: np.ndarray, box: IntervalVector3, /) -> float:
    """A rounded-down lower bound on the distance from a point to a closed box."""
    gaps = []
    for axis in range(3):
        gap = max(box[axis][0] - float(point[axis]), float(point[axis]) - box[axis][1])
        gaps.append(math.nextafter(gap, 0.0) if gap > 0.0 else 0.0)
    squared = math.nextafter(
        math.fsum(math.nextafter(gap * gap, 0.0) for gap in gaps), 0.0
    )
    return max(0.0, math.nextafter(math.sqrt(max(squared, 0.0)), 0.0))


def _point_exclusion_steps(
    surface: AdaptiveImplicitSurface,
    face: _PreparedFace,
    point: np.ndarray,
    error: float,
) -> _FaceSteps[bool]:
    """Exclude ``point`` from one face's lift, splitting only the pieces that reach it.

    A piece's lifted points lie in its root box (target box plus the certified
    root parameter times the gradient box), whose width shrinks with the piece;
    the piece is excluded once that box is farther than ``error`` from the point.
    A piece whose root box is within ``error`` of the point and no wider than
    ``error`` on every axis already lifts into the point's uncertainty, so the
    face is not excluded; so is a piece that cannot be proved or split in binary64.
    """
    prove: _PieceProver = partial(
        _face_piece_proofs,
        surface,
        _enclose_face(face.face_expressions),
        source_orientation=face.orientation,
        projected_axes=face.projected_axes,
        tolerance=None,
        maximum_normal_deviation=None,
        root_newton_steps=3,
    )

    def decide(proof: _PieceProof, /) -> bool | None:
        """True: excluded; False: reaches the point at its resolution; None: split."""
        if _box_distance_lower(point, proof.root_box) > error:
            return True
        if all(upper - lower <= error for lower, upper in proof.root_box):
            return False
        return None

    pending: list[TriangleReference] = []
    proofs: list[_PieceProof | None] = list(face.pieces)
    triangles: list[TriangleReference] = [piece.triangle for piece in face.pieces]
    refinable = [True] * len(proofs)
    while True:
        for triangle, proof, refine in zip(triangles, proofs, refinable, strict=True):
            if proof is not None:
                decision = decide(proof)
                if decision is True:
                    continue
                if decision is False:
                    return False
            elif not refine:
                return False
            split = _split_triangle(triangle)
            if split is None:
                return False
            pending.extend(split)
        if not pending:
            return True
        outcomes, _ = yield _FaceRound(prove(pending))
        triangles, pending = pending, []
        proofs = [proof for proof, _detail, _refine in outcomes]
        refinable = [refine for _proof, _detail, refine in outcomes]


@dataclass(frozen=True, slots=True)
class _FaceSetup:
    """The exact inputs of one face proof, resolved before any interval work."""

    row: int
    block_index: int
    cell_row: int
    cell_key: SourceCellKey
    root_edges: RootEdgeTriangle
    reference_corners: ReferenceTriangle
    source_parameters: TriangleReference
    orientation: int
    projected_axes: tuple[int, int, int]
    cell_expressions: Polynomial3
    target_expressions: Polynomial3
    # Digest of everything the face proof reads; ``None`` when a coefficient
    # has no canonical exact spelling.
    identity_key: bytes | None
    corner_points: list[tuple[bytes, ...]] = field(
        default_factory=list, compare=False, repr=False
    )


def _face_identity_key(
    cell_key: SourceCellKey,
    root_edges: RootEdgeTriangle,
    source_parameters: TriangleReference,
    expressions: Polynomial3,
    /,
) -> bytes | None:
    """Digest the proof inputs; term order is kept because enclosures sum in it."""
    terms = []
    for expression in expressions:
        if any(type(value) is not Fraction for value in expression.values()):
            return None
        terms.append(tuple(expression.items()))
    payload = repr((cell_key, root_edges, source_parameters, tuple(terms)))
    return hashlib.blake2b(payload.encode(), digest_size=16).digest()


def _face_setup(
    row: int,
    target_row: tuple[int, int],
    target: _TargetMapSource,
    witness: SourceBoundaryChartWitness,
    surface: AdaptiveImplicitSurface,
    root_rows: _SourceRootRows,
    cell_rows: _SourceCellRows,
    /,
) -> _FaceSetup:
    block_index, cell_row = target_row
    cell_expressions = _target_cell_coordinate_expressions(target, block_index, cell_row)
    reference_corners = _reference_triangle(
        _token_chart(witness.target_reference_rational_tokens[row])
    )
    target_expressions = _triangle_coordinate_expressions(
        cell_expressions, reference_corners
    )
    if any(
        max((sum(power) for power in expression), default=0) > 3
        for expression in target_expressions
    ):
        raise ValueError(
            "Adaptive implicit root charts support target maps of degree at most P3."
        )
    scaffold = surface.scaffold
    cell_key = _source_cell_key(
        np.asarray(witness.implicit_cell_keys[row], dtype=np.int64)
    )
    cell_row_source = cell_rows.get(cell_key)
    if cell_row_source is None:
        raise ValueError("Implicit chart witness names an absent scaffold root cell.")
    cell_gradient_lower = np.asarray(
        scaffold.cell_gradient_lower[cell_row_source], dtype=np.float64
    )
    cell_gradient_upper = np.asarray(
        scaffold.cell_gradient_upper[cell_row_source], dtype=np.float64
    )
    strict_axes = [
        axis
        for axis in range(3)
        if cell_gradient_lower[axis] > 0.0 or cell_gradient_upper[axis] < 0.0
    ]
    if strict_axes:
        selected_axis = max(
            strict_axes,
            key=lambda axis: min(
                abs(cell_gradient_lower[axis]), abs(cell_gradient_upper[axis])
            ),
        )
    else:
        # Only a crease cell of a non-smooth field may lack a strict regular
        # gradient. Its face goes to the branch-decided prover, which bounds a
        # face meeting the crease by root witnesses; the projection follows an
        # axis along which the branches prove the field strictly monotone, or
        # else the gradient enclosure's largest midpoint magnitude.
        crease, selected_axis = cell_rows.projection_axes[cell_row_source]
        if not crease:
            raise ValueError(
                "Implicit root cell has no strictly regular gradient component."
            )
    if selected_axis == 0:
        projected_axes = (0, 1, 2)
    elif selected_axis == 1:
        projected_axes = (1, 0, 2)
    else:
        projected_axes = (2, 0, 1)
    source_parameters = _source_parameter_triangle(
        _token_chart(witness.source_parameter_rational_tokens[row])
    )
    source_area = _fraction_barycentric_area(source_parameters)
    if source_area == 0:
        raise ValueError("Implicit source chart parameters are degenerate.")
    orientation = 1 if source_area > 0 else -1
    root_edges = _root_edge_triangle(
        np.asarray(witness.implicit_root_edge_keys[row], dtype=np.int64)
    )
    for edge in root_edges:
        if _canonical_grid_edge(edge) not in root_rows:
            raise ValueError(
                "Implicit chart root edge has no retained adaptive root witness."
            )
    return _FaceSetup(
        row,
        block_index,
        cell_row,
        cell_key,
        root_edges,
        reference_corners,
        source_parameters,
        orientation,
        projected_axes,
        cell_expressions,
        target_expressions,
        _face_identity_key(cell_key, root_edges, source_parameters, target_expressions),
    )


def _face_corner_point_bytes(setup: _FaceSetup) -> tuple[bytes, ...]:
    if not setup.corner_points:
        setup.corner_points.append(
            tuple(
                np.asarray(
                    tuple(
                        float(evaluate_expression(expression, corner))
                        for expression in setup.cell_expressions
                    ),
                    dtype=np.float64,
                ).tobytes()
                for corner in setup.reference_corners
            )
        )
    return setup.corner_points[0]


def _face_root_corners(
    setup: _FaceSetup,
    root_rows: _SourceRootRows,
    root_by_point: _RootRowsByPoint,
    /,
) -> tuple[RootCorner, ...]:
    root_corners: list[RootCorner] = []
    for point in _face_corner_point_bytes(setup):
        corner_edge = root_by_point.get(point)
        if corner_edge is None:
            root_corners.append(None)
        else:
            point, error = root_rows[corner_edge]
            root_corners.append((corner_edge, point, error))
    return tuple(root_corners)


def _build_face(
    setup: _FaceSetup,
    witness: SourceBoundaryChartWitness,
    surface: AdaptiveImplicitSurface,
    root_rows: _SourceRootRows,
    root_by_point: _RootRowsByPoint,
    *,
    tolerance: float | None,
    maximum_normal_deviation: float | None,
) -> _FaceSteps[_PreparedFace]:
    """Prove one face's root chart; its piece rounds are batched across faces."""

    row = setup.row
    orientation = setup.orientation
    face = _enclose_face(setup.target_expressions)
    prove: _PieceProver = partial(
        _face_piece_proofs,
        surface,
        face,
        source_orientation=orientation,
        projected_axes=setup.projected_axes,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
    )
    pieces, detail = yield from _prove_face_triangles(prove, (_STANDARD_TRIANGLE,))
    if not pieces:
        raise ValueError(
            detail or "Implicit root chart has no certified target subtriangle."
        )
    injectivity_margin = 0.0
    if not detail:
        transversal = yield from _transversal_injectivity(face, orientation)
        pieces, injectivity_margin, detail = yield from _certify_face_injectivity(
            prove, transversal, pieces
        )
    jacobian_lower = min(piece.chart_jacobian_lower for piece in pieces)
    if any(
        not math.isfinite(bound) for piece in pieces for bound in piece.field_residual
    ):
        raise ValueError("Implicit chart field residual enclosure is not finite.")
    residual_upper = max(piece.field_residual[1] for piece in pieces)
    target_to_root_lower = max(piece.target_to_source[0] for piece in pieces)
    target_to_root_upper = max(piece.target_to_source[1] for piece in pieces)
    normal_lower = max(piece.normal_deviation[0] for piece in pieces)
    normal_upper = max(piece.normal_deviation[1] for piece in pieces)
    status = "certified" if not detail else "unresolved"
    evidence = ImplicitRootChartEvidence(
        row,
        int(witness.cell_global_ids[row]),
        int(witness.entity_global_ids[row]),
        int(witness.local_entity_indices[row]),
        setup.cell_key,
        setup.root_edges,
        status,
        math.nextafter(residual_upper, math.inf),
        math.nextafter(target_to_root_lower, 0.0),
        math.nextafter(target_to_root_upper, math.inf),
        (
            math.nextafter(normal_lower, 0.0),
            math.nextafter(normal_upper, math.inf),
        ),
        math.nextafter(jacobian_lower, 0.0),
        math.nextafter(injectivity_margin, 0.0),
        min(piece.source_gradient_lower for piece in pieces),
        detail,
    )
    return _prepared_face(
        setup,
        evidence,
        face,
        pieces,
        _face_root_corners(setup, root_rows, root_by_point),
        max(piece.maximum_root_parameter for piece in pieces),
    )


def _prepared_face(
    setup: _FaceSetup,
    evidence: ImplicitRootChartEvidence,
    face: _FaceEnclosure,
    pieces: tuple[_PieceProof, ...],
    root_corners: tuple[RootCorner, ...],
    maximum_root_parameter: float,
    /,
) -> _PreparedFace:
    return _PreparedFace(
        setup.row,
        setup.block_index,
        setup.cell_row,
        evidence.target_cell_global_id,
        evidence.target_entity_global_id,
        evidence.target_local_entity_index,
        setup.cell_key,
        setup.root_edges,
        setup.reference_corners,
        _prepare_barycentric_solver(setup.reference_corners),
        setup.source_parameters,
        setup.cell_expressions,
        setup.target_expressions,
        face,
        pieces,
        root_corners,
        setup.projected_axes,
        setup.orientation,
        maximum_root_parameter,
        evidence,
        setup.identity_key,
    )


def _reused_face(
    setup: _FaceSetup,
    witness: SourceBoundaryChartWitness,
    values: np.ndarray,
    root_corners: tuple[RootCorner, ...],
    /,
) -> _PreparedFace:
    """A face whose proof inputs equal a certified parent row's: its evidence, relabelled.

    The face carries no piece proofs; it serves certification (evidence, face
    maps, shared edges), never point projection.
    """
    row = setup.row
    (
        residual,
        lower,
        upper,
        normal_lower,
        normal_upper,
        jacobian,
        margin,
        gradient,
    ) = (float(value) for value in values)
    evidence = ImplicitRootChartEvidence(
        row,
        int(witness.cell_global_ids[row]),
        int(witness.entity_global_ids[row]),
        int(witness.local_entity_indices[row]),
        setup.cell_key,
        setup.root_edges,
        "certified",
        residual,
        lower,
        upper,
        (normal_lower, normal_upper),
        jacobian,
        margin,
        gradient,
        "",
    )
    return _prepared_face(
        setup, evidence, _enclose_face(setup.target_expressions), (), root_corners, 0.0
    )


# A root-witness piece splits until its bound meets the target resolution or
# its box is finer than this fraction of that resolution; its bound is then
# certified as it stands.
_ROOT_WITNESS_FLOOR = 2.0**-6
# Initial witness search reach as a fraction of the target resolution.
_ROOT_WITNESS_REACH = 2.0**-6


def _box_witness_distance_upper(
    witnesses: PackedBVH,
    witness_lower: np.ndarray,
    witness_upper: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    reach: float,
    /,
    *,
    directed: bool = False,
) -> np.ndarray:
    """Per box, ``min_w max_{x in box, z in w} |x - z|`` over the witness boxes.

    ``directed`` bounds ``min_w max_{x in box} min_{z in w} |x - z|`` instead,
    for witness boxes every point of which serves (opposite-sign leaves).
    Witness boxes beyond a reach ``r`` are farther than ``r`` from the whole
    box, so a box is settled once its least upper distance is at most ``r``;
    the reach doubles until every box is settled.
    """
    distance = _directed_distance_upper if directed else _distance_upper
    nearest = np.full((lower.shape[0],), np.inf, dtype=np.float64)
    pending = np.arange(lower.shape[0])
    while pending.shape[0]:
        reached = prepare_bvh(
            np.nextafter(lower[pending] - reach, -np.inf),
            np.nextafter(upper[pending] + reach, np.inf),
            dtype=np.float64,
        )
        for witness_rows, rows in bvh_overlap_pair_blocks(
            witnesses, reached, include_touching=True
        ):
            boxes = pending[rows]
            np.minimum.at(
                nearest,
                boxes,
                distance(
                    lower[boxes],
                    upper[boxes],
                    witness_lower[witness_rows],
                    witness_upper[witness_rows],
                ),
            )
        pending = pending[nearest[pending] > reach]
        reach = math.nextafter(2.0 * reach, math.inf)
        if not math.isfinite(reach):
            raise ValueError("Implicit root witnesses are not within a finite reach.")
    return nearest


def _root_witness_bounds(
    surface: AdaptiveImplicitSurface,
    faces: Sequence[_FaceEnclosure],
    target: float,
    /,
) -> list[tuple[float, float]]:
    """Certified upper bounds of ``sup_x d(x, Z)`` and ``|f|`` over each face.

    Every retained root witness encloses a zero of the field within its
    error, so a face piece's distance to the zero set is at most its farthest
    distance to any witness box: the possible-zero-box bound of adaptive
    discovery, which needs no field regularity. Pieces split until their
    bound is at most ``target`` or they reach the root-witness floor.
    """
    points = np.asarray(surface.boundary_witnesses, dtype=np.float64).reshape((-1, 3))
    errors = np.asarray(surface.boundary_errors, dtype=np.float64).reshape((-1,))
    if (
        points.shape[0] == 0
        or errors.shape != (points.shape[0],)
        or not np.all(np.isfinite(points))
        or not np.all(np.isfinite(errors))
        or np.any(errors < 0.0)
    ):
        raise ValueError(
            "Crease faces require finite retained root witnesses of the source."
        )
    witness_lower = np.nextafter(points - errors[:, None], -np.inf)
    witness_upper = np.nextafter(points + errors[:, None], np.inf)
    witnesses = prepare_bvh(witness_lower, witness_upper, dtype=np.float64)
    distances = [0.0] * len(faces)
    residuals = [0.0] * len(faces)
    floor = target * _ROOT_WITNESS_FLOOR
    pending: list[tuple[int, TriangleReference]] = [
        (index, _STANDARD_TRIANGLE) for index in range(len(faces))
    ]
    while pending:
        boxes = [_enclosed_box(faces[index], triangle) for index, triangle in pending]
        lower = np.stack([low for low, _ in boxes])
        upper = np.stack([high for _, high in boxes])
        nearest = _box_witness_distance_upper(
            witnesses,
            witness_lower,
            witness_upper,
            lower,
            upper,
            target * _ROOT_WITNESS_REACH,
        )
        diagonals = _distance_upper(lower, upper, lower, upper)
        value_lower, value_upper = _box_value_bounds(surface.volume.bounds, lower, upper)
        following: list[tuple[int, TriangleReference]] = []
        for row, (index, triangle) in enumerate(pending):
            if nearest[row] > target and diagonals[row] > floor:
                split = _split_triangle(triangle)
                if split is not None:
                    following.extend((index, child) for child in split)
                    continue
            distances[index] = max(distances[index], float(nearest[row]))
            residuals[index] = max(
                residuals[index],
                _absolute_residual_interval(
                    (float(value_lower[row]), float(value_upper[row]))
                )[1],
            )
        pending = following
    return list(zip(distances, residuals, strict=True))


def _root_witness_faces(
    setups: Sequence[_FaceSetup],
    witness: SourceBoundaryChartWitness,
    surface: AdaptiveImplicitSurface,
    root_rows: _SourceRootRows,
    root_by_point: _RootRowsByPoint,
    /,
    *,
    tolerance: float | None,
) -> list[_PreparedFace]:
    """Faces whose root chart meets a crease, bounded by the root witnesses.

    The bound is resolved to the fidelity tolerance, else to the discovery's
    largest surface box. No chart is claimed: such a face carries no pieces,
    so it never projects or excludes a point and proves no Jacobian, normal
    or gradient bound.
    """
    if not setups:
        return []
    target = (
        tolerance
        if tolerance is not None and tolerance > 0.0
        else float(surface.evidence.maximum_surface_box_diagonal)
    )
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("Crease faces require a positive bound resolution.")
    enclosures = [_enclose_face(setup.target_expressions) for setup in setups]
    faces: list[_PreparedFace] = []
    for setup, enclosure, (distance, residual) in zip(
        setups,
        enclosures,
        _root_witness_bounds(surface, enclosures, target),
        strict=True,
    ):
        row = setup.row
        evidence = ImplicitRootChartEvidence(
            row,
            int(witness.cell_global_ids[row]),
            int(witness.entity_global_ids[row]),
            int(witness.local_entity_indices[row]),
            setup.cell_key,
            setup.root_edges,
            "certified",
            math.nextafter(residual, math.inf),
            0.0,
            math.nextafter(distance, math.inf),
            (0.0, math.pi),
            0.0,
            0.0,
            0.0,
            "Face meets a crease of the source field; its distance is bounded by "
            "root witnesses, not a root chart.",
            "root_witness",
        )
        faces.append(
            _prepared_face(
                setup,
                evidence,
                enclosure,
                (),
                _face_root_corners(setup, root_rows, root_by_point),
                0.0,
            )
        )
    return faces


def _edge_polynomial(
    expression: Polynomial, start: TrianglePoint, stop: TrianglePoint, /
) -> Expression:
    """``expression(start + s (stop - start))`` as an exact univariate map.

    Rational coefficients expand binomially into the canonical form
    `compose_expression` returns; other coefficients compose there.
    """
    if (
        start in _STANDARD_TRIANGLE
        and stop in _STANDARD_TRIANGLE
        and all(exponent in ((0, 0), (1, 0), (0, 1)) for exponent in expression)
    ):
        zero = Fraction(0)
        constant = expression.get((0, 0), zero)
        along_u = expression.get((1, 0), zero)
        along_v = expression.get((0, 1), zero)
        if all(isinstance(value, Fraction) for value in (constant, along_u, along_v)):
            first = (
                constant + along_u
                if start[0]
                else constant + along_v
                if start[1]
                else constant
            )
            last = (
                constant + along_u
                if stop[0]
                else constant + along_v
                if stop[1]
                else constant
            )
            change = last - first
            return {
                power: value for power, value in (((0,), first), ((1,), change)) if value
            }
    first_start, second_start = start
    first_step, second_step = stop[0] - first_start, stop[1] - second_start
    result: dict[int, Fraction] = {}
    for (first_power, second_power), coefficient in expression.items():
        if not isinstance(coefficient, Fraction):
            return compose_expression(
                expression,
                (
                    {(0,): first_start, (1,): first_step},
                    {(0,): second_start, (1,): second_step},
                ),
            )
        for first_order in range(first_power + 1):
            first_term = (
                math.comb(first_power, first_order)
                * first_start ** (first_power - first_order)
                * first_step**first_order
            )
            if not first_term:
                continue
            for second_order in range(second_power + 1):
                term = (
                    first_term
                    * math.comb(second_power, second_order)
                    * second_start ** (second_power - second_order)
                    * second_step**second_order
                )
                if term:
                    power = first_order + second_order
                    result[power] = result.get(power, Fraction(0)) + coefficient * term
    return {(power,): value for power, value in result.items() if value}


def _shared_edge_map_issues(
    mesh: CellMesh,
    witness: SourceBoundaryChartWitness,
    target_rows: tuple[tuple[int, int], ...],
    faces: tuple[_PreparedFace, ...],
) -> dict[int, str]:
    """Require exact target polynomial agreement and root ancestry on shared edges.

    A chart corner whose target point is exactly a retained scaffold root point
    takes that root (the scaffold path, where every corner is its named root);
    any other corner lifts its own physical point. Both depend only on the
    point, so a shared target vertex must be taken from the same scaffold root
    edge by every adjacent chart, or be lifted by all of them.
    """
    from ...discretization._reference_cell import reference_cell_topology

    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    edge_maps: dict[tuple[int, int], Polynomial3] = {}
    root_at_vertex: dict[int, GridEdge | None] = {}
    issues: dict[int, str] = {}
    standard: TriangleReference = _STANDARD_TRIANGLE
    for row, (face, (block_index, cell_row)) in enumerate(
        zip(faces, target_rows, strict=True)
    ):
        block = mesh.blocks[block_index]
        topology = reference_cell_topology(block.cell_kind)
        local_positions: tuple[int, ...]
        if mesh.topological_dimension == 2:
            local_positions = tuple(range(3))
        else:
            local_entity = int(witness.local_entity_indices[row])
            if local_entity < 0 or local_entity >= len(topology.entities[2]):
                issues[row] = "Target implicit chart has no canonical local face route."
                continue
            local_positions = tuple(
                int(value) for value in topology.entities[2][local_entity]
            )
        reference_vertices: tuple[ReferencePoint, ...] = tuple(
            tuple(Fraction(float(value)) for value in point)
            for point in np.asarray(topology.vertices, dtype=np.float64)
        )
        cell_vertices = np.asarray(block.vertices, dtype=np.int64)[cell_row]
        chart_vertex_global_ids: list[int] = []
        for chart_corner in face.reference_corners:
            matches = tuple(
                position
                for position in local_positions
                if reference_vertices[position] == chart_corner
            )
            if len(matches) != 1:
                issues[row] = (
                    "Target chart corner does not bind one unique target-face vertex."
                )
                break
            local_position = matches[0]
            target_vertex_id = int(vertex_ids[int(cell_vertices[local_position])])
            chart_vertex_global_ids.append(target_vertex_id)
        if row in issues:
            continue
        for corner, target_vertex_id in enumerate(chart_vertex_global_ids):
            root_corner = face.root_corner_points[corner]
            root_key: GridEdge | None = None if root_corner is None else root_corner[0]
            if (
                target_vertex_id in root_at_vertex
                and root_at_vertex[target_vertex_id] != root_key
            ):
                issues[row] = (
                    "Adjacent target charts assign different exact scaffold root edges "
                    "to one shared target vertex."
                )
                break
            root_at_vertex[target_vertex_id] = root_key
        if row in issues:
            continue
        for first_corner, second_corner in ((0, 1), (1, 2), (2, 0)):
            first_id = chart_vertex_global_ids[first_corner]
            second_id = chart_vertex_global_ids[second_corner]
            if first_id == second_id:
                issues[row] = "Implicit source target face has a collapsed shared edge."
                break
            if first_id < second_id:
                start_corner, stop_corner = first_corner, second_corner
            else:
                start_corner, stop_corner = second_corner, first_corner
            start_uv = standard[start_corner]
            stop_uv = standard[stop_corner]
            first_map, second_map, third_map = (
                _edge_polynomial(expression, start_uv, stop_uv)
                for expression in face.face_expressions
            )
            if (
                not isinstance(first_map, dict)
                or not isinstance(second_map, dict)
                or not isinstance(third_map, dict)
            ):
                issues[row] = (
                    "Implicit shared-edge target maps must remain exact polynomials."
                )
                break
            edge_key = (min(first_id, second_id), max(first_id, second_id))
            canonical_map: Polynomial3 = (first_map, second_map, third_map)
            previous_map = edge_maps.get(edge_key)
            if previous_map is not None and previous_map != canonical_map:
                issues[row] = (
                    "Adjacent high-order target charts disagree exactly on a shared "
                    "physical edge map."
                )
                break
            edge_maps[edge_key] = canonical_map
    return issues


def _mark_chart_unresolved(face: _PreparedFace, detail: str, /) -> _PreparedFace:
    evidence = replace(
        face.evidence,
        status="unresolved",
        detail=detail,
        chart_jacobian_lower=0.0,
        chart_injectivity_margin=0.0,
    )
    return replace(face, evidence=evidence)


def prepare_adaptive_implicit_root_charts(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: AdaptiveImplicitSourceQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    frame_id: str | None = None,
    tolerance: float | None = None,
    maximum_normal_deviation: float | None = None,
) -> AdaptiveImplicitRootChartMap:
    """Prepare interval-certified nonlinear target-to-root charts for P1–P3 maps.

    `frame_id` may be supplied only by the caller that owns the exact spatial
    coordinate contract. No frame is inferred from field values or source IDs.
    """
    return _prepare_root_charts(
        mesh,
        geometry,
        source,
        witness,
        frame_id=frame_id,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
        target_rows=None,
    )


def _prepare_root_charts(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: AdaptiveImplicitSourceQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    frame_id: str | None,
    tolerance: float | None,
    maximum_normal_deviation: float | None,
    target_rows: tuple[tuple[int, int], ...] | None,
    reuse: ValidatedImplicitChartParent | None = None,
) -> AdaptiveImplicitRootChartMap:
    """`prepare_adaptive_implicit_root_charts` body.

    ``target_rows`` are the witness's target chart rows from a caller that has
    already validated this mesh, geometry, source and witness; ``None``
    validates them and derives the rows here. ``reuse`` is an operation-local
    chain of replayed parent capabilities. A digest selects candidate rows,
    but exact proof inputs and chart metadata must agree before evidence is
    reused; such faces carry no piece proofs, so the map is
    then for certification only.
    """
    from ...geometry._source_fidelity import (
        _surface_target_chart_rows,
        validate_source_fidelity_witness,
    )

    if not isinstance(mesh, CellMesh) or not isinstance(geometry, CellGeometrySpec):
        raise TypeError(
            "Implicit root charts require canonical CellMesh and CellGeometrySpec operands."
        )
    if not isinstance(witness, SourceBoundaryChartWitness):
        raise TypeError("witness must be SourceBoundaryChartWitness.")
    adaptive, inherited_frame = _source_authority(source)
    selected_frame = (
        inherited_frame
        if frame_id is None
        else canonical_identifier(frame_id, "frame_id")
    )
    if inherited_frame and selected_frame != inherited_frame:
        raise ValueError(
            "Explicit frame_id differs from the source-bound coordinate frame."
        )
    if not selected_frame:
        raise ValueError(
            "Adaptive implicit root charts require a bound source coordinate frame."
        )
    surface = adaptive.surface
    regularity = surface.geometry.field_certificate.regularity
    # A smooth field, or an exact profile whose singular set misses every
    # possible-zero box, proves the Hessian sound everywhere. Any other field
    # proves smoothness box by box from its interval program's branch
    # decisions; faces meeting a crease take the root-witness bound instead.
    branches = regularity is not FieldRegularity.SMOOTH and not (
        regularity is FieldRegularity.PIECEWISE_SMOOTH
        and _profile_covers_singularities_away_from_zero_set(
            source, surface, selected_frame
        )
    )
    if target_rows is None:
        validate_source_fidelity_witness(mesh, geometry, source, witness)
    if (
        surface.cover is None
        or not surface.cover.complete
        or not surface.cover.certified
        or surface.cover.enclosure != "interval"
        or surface.volume.bounds.selector != "interval"
        or not surface.volume.bounds.gradient_rigorous
        or np.any(surface.scaffold.cell_issues != 0)
        or np.any(surface.scaffold.root_issues != 0)
    ):
        raise ValueError(
            "Implicit root charts require a complete interval source cover and regular root scaffold."
        )
    if branches:
        values = surface.volume.bounds._values
        try:
            if values is None:
                raise IntervalExtensionError("The field has no interval value program.")
            empty = np.empty((0, 3), dtype=np.float64)
            values.evaluate_branches(empty, empty)
        except IntervalExtensionError as error:
            raise ValueError(
                "Implicit root charts of a non-smooth field require per-box branch "
                f"evidence from its interval program: {error}"
            ) from error
    tolerance_ = None if tolerance is None else float(tolerance)
    normal_ = (
        None if maximum_normal_deviation is None else float(maximum_normal_deviation)
    )
    if tolerance_ is not None and (not math.isfinite(tolerance_) or tolerance_ < 0.0):
        raise ValueError("tolerance must be finite and nonnegative when supplied.")
    if normal_ is not None and (
        not math.isfinite(normal_) or normal_ < 0.0 or normal_ > math.pi
    ):
        raise ValueError("maximum_normal_deviation must be radians in [0, pi].")
    try:
        hessian_program = _prepare_hessian(surface.geometry)
    except (IntervalExtensionError, ArithmeticError, TypeError, ValueError) as error:
        raise ValueError(
            "Implicit root charts require a continuous interval Hessian enclosure."
        ) from error
    bounds = surface.volume.bounds
    if target_rows is None:
        target_rows, _, _ = _surface_target_chart_rows(
            mesh, geometry, None, witness, full_source=False
        )
    if len(target_rows) != len(witness.source_chart_ids):
        raise ValueError(
            "Implicit target chart rows do not align with the retained source witness."
        )
    root_rows = _source_root_rows(surface)
    root_by_point = _root_rows_by_point(root_rows)
    cell_rows = _source_cell_rows(surface)
    cell_keys = tuple(
        _source_cell_key(np.asarray(key, dtype=np.int64))
        for key in witness.implicit_cell_keys
    )
    cell_rows.prepare_projection_axes(cell_keys)
    root_rows.prepare(
        tuple(
            _grid_edge(np.asarray(edge, dtype=np.int64))
            for triangle in witness.implicit_root_edge_keys
            for edge in triangle
        )
    )
    target = _target_map_source(mesh, geometry)
    setups = [
        _face_setup(row, target_row, target, witness, surface, root_rows, cell_rows)
        for row, target_row in enumerate(target_rows)
    ]
    root_by_point.prepare(
        tuple(point for setup in setups for point in _face_corner_point_bytes(setup))
    )
    # A digest selects candidates only; the original exact proof inputs and
    # source-chart metadata must still compare equal before taking evidence.
    candidates: dict[bytes, list[_FaceSetup]] = {}
    if reuse is not None:
        for setup in setups:
            if setup.identity_key is not None:
                candidates.setdefault(setup.identity_key, []).append(setup)
    prepared: list[_PreparedFace | None] = [None] * len(setups)
    capability = reuse
    while capability is not None:
        certificate = capability.certificate
        rows = certificate.chart_rows
        parent_witness = certificate.witness
        if (
            rows is not None
            and isinstance(parent_witness, SourceBoundaryChartWitness)
            and capability.source is source
            and certificate.tolerance == tolerance_
            and certificate.maximum_normal_deviation == normal_
        ):
            certificate.require_current(capability.mesh, capability.geometry, source)
            parent_rows, _, _ = _surface_target_chart_rows(
                capability.mesh,
                capability.geometry,
                None,
                parent_witness,
                full_source=False,
            )
            parent_target = _target_map_source(capability.mesh, capability.geometry)
            parent_indices = [
                int(index)
                for index in np.flatnonzero(rows.reusable)
                if rows.keys[index].tobytes() in candidates
            ]
            cell_rows.prepare_projection_axes(
                tuple(
                    _source_cell_key(
                        np.asarray(
                            parent_witness.implicit_cell_keys[index], dtype=np.int64
                        )
                    )
                    for index in parent_indices
                )
            )
            for index in parent_indices:
                key = rows.keys[index].tobytes()
                parent_setup = _face_setup(
                    index,
                    parent_rows[index],
                    parent_target,
                    parent_witness,
                    surface,
                    root_rows,
                    cell_rows,
                )
                for setup in candidates[key]:
                    if prepared[setup.row] is not None:
                        continue
                    if (
                        setup.cell_key == parent_setup.cell_key
                        and setup.root_edges == parent_setup.root_edges
                        and setup.source_parameters == parent_setup.source_parameters
                        and tuple(
                            tuple(expr.items()) for expr in setup.target_expressions
                        )
                        == tuple(
                            tuple(expr.items())
                            for expr in parent_setup.target_expressions
                        )
                        and witness.source_chart_ids[setup.row]
                        == parent_witness.source_chart_ids[index]
                        and witness.source_entity_ids[setup.row]
                        == parent_witness.source_entity_ids[index]
                        and witness.occurrence_paths[setup.row]
                        == parent_witness.occurrence_paths[index]
                    ):
                        prepared[setup.row] = _reused_face(
                            setup,
                            witness,
                            rows.values[index],
                            _face_root_corners(setup, root_rows, root_by_point),
                        )
        capability = capability.ancestor
    proved = [setup.row for setup in setups if prepared[setup.row] is None]
    del candidates
    creases: list[int] = []
    for row, face in zip(
        proved,
        _run_faces(
            bounds,
            hessian_program,
            [
                _build_face(
                    setups[row],
                    witness,
                    surface,
                    root_rows,
                    root_by_point,
                    tolerance=tolerance_,
                    maximum_normal_deviation=normal_,
                )
                for row in proved
            ],
            branches,
        ),
        strict=True,
    ):
        if face is None:
            creases.append(row)
        else:
            prepared[row] = face
    for row, face in zip(
        creases,
        _root_witness_faces(
            [setups[row] for row in creases],
            witness,
            surface,
            root_rows,
            root_by_point,
            tolerance=tolerance_,
        ),
        strict=True,
    ):
        prepared[row] = face
    faces = tuple(face for face in prepared if face is not None)
    if len(faces) != len(setups):
        raise RuntimeError("Every implicit chart row must be proved or reused.")
    rows = _chart_rows(faces)
    edge_issues = _shared_edge_map_issues(mesh, witness, target_rows, faces)
    marked = list(faces)
    for row, detail in edge_issues.items():
        marked[row] = _mark_chart_unresolved(marked[row], detail)
    root_map = AdaptiveImplicitRootChartMap(
        mesh,
        geometry,
        source,
        witness,
        selected_frame,
        tuple(marked),
        bounds,
        tolerance_,
        normal_,
        surface,
        hessian_program,
        branches,
    )
    root_map.chart_rows = rows
    root_map.reused_row_count = len(setups) - len(proved)
    root_map._coverage_faces = root_map._faces
    root_map._coverage_owner = ref(root_map)
    return root_map


def _chart_rows(faces: Sequence[_PreparedFace], /) -> ImplicitChartRows:
    """Each face's own proof evidence, before shared-edge marking, by proof inputs."""
    count = len(faces)
    keys = np.zeros((count, 16), dtype=np.uint8)
    reusable = np.zeros((count,), dtype=np.bool_)
    values = np.zeros((count, len(CHART_ROW_COLUMNS)), dtype=np.float64)
    for row, face in enumerate(faces):
        evidence = face.evidence
        if (
            face.identity_key is None
            or evidence.status != "certified"
            or evidence.bound != "root_chart"
        ):
            continue
        keys[row] = np.frombuffer(face.identity_key, dtype=np.uint8)
        reusable[row] = True
        values[row] = (
            evidence.field_residual_bound,
            evidence.target_to_root_lower_bound,
            evidence.target_to_root_bound,
            evidence.source_normal_deviation_bounds[0],
            evidence.source_normal_deviation_bounds[1],
            evidence.chart_jacobian_lower,
            evidence.chart_injectivity_margin,
            evidence.source_gradient_lower,
        )
    return ImplicitChartRows(keys, reusable, values)


# Rows per eager point-field block; blocks pad to power-of-two row buckets.
_POINT_FIELD_BLOCK = 1024
_MINIMUM_POINT_BUCKET = 8


def _field_values_and_gradients(
    geometry: CompiledGeometry, points: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Boundary-field values and gradients of concrete host points, per block.

    Each row is the single-point eager evaluation ``boundary_field(state,
    p[None])[0]`` and its gradient, vmapped over bounded blocks of rows that
    are padded with copies of their last row to a power-of-two bucket, so the
    eager primitives see a bounded set of shapes.
    """

    def scalar(value: jax.Array, /) -> jax.Array:
        return geometry.kernel.boundary_field(geometry.state, value[None, :])[0]

    values = jax.vmap(scalar)
    gradients = jax.vmap(jax.grad(scalar))
    count = points.shape[0]
    field = np.empty((count,), dtype=np.float64)
    gradient = np.empty((count, 3), dtype=np.float64)
    for start in range(0, count, _POINT_FIELD_BLOCK):
        block = points[start : start + _POINT_FIELD_BLOCK]
        rows = block.shape[0]
        bucket = max(_MINIMUM_POINT_BUCKET, 1 << (rows - 1).bit_length())
        padded = jnp.asarray(
            np.concatenate((block, np.repeat(block[-1:], bucket - rows, axis=0)))
        )
        field[start : start + rows] = np.asarray(values(padded), dtype=np.float64)[:rows]
        gradient[start : start + rows] = np.asarray(
            gradients(padded), dtype=np.float64
        ).reshape((bucket, -1))[:rows]
    return field, gradient


def _doubling_steps(start: float, maximum_step: float, /) -> list[float]:
    """The coordinate-spacing doubling sequence inside a normal tube; never empty."""
    steps = [start]
    while True:
        next_step = math.nextafter(steps[-1] * 2.0, math.inf)
        if not math.isfinite(next_step) or next_step <= steps[-1]:
            break
        if next_step > maximum_step:
            break
        steps.append(next_step)
    return steps


def _normal_bracket_start_steps(points: np.ndarray, /) -> np.ndarray:
    """Choose platform-identical spacing from certified point-norm bounds."""
    return np.spacing(np.maximum(1.0, binary64_norm_upper(points)))


def _root_displacement_upper(
    roots: np.ndarray, targets: np.ndarray, errors: np.ndarray, /
) -> np.ndarray:
    """Enclose root-to-target distances plus root errors for aligned rows."""
    magnitudes = binary64_difference_magnitude(roots, targets)[1]
    return np.nextafter(binary64_norm_upper(magnitudes) + errors, np.inf)


def _lift_points(
    surface: AdaptiveImplicitSurface,
    frame_id: str,
    bounds: _FieldEnclosures,
    requests: Sequence[tuple[np.ndarray, _PreparedFace, float]],
    /,
) -> list[ImplicitRootChartPoint]:
    """Lift target points along their gradient lines to certified local roots.

    Doubling from the coordinate spacing keeps each bracket independent of the
    face, so faces sharing a node lift it to the same root: every doubling
    candidate inside a face's normal tube is signed and the first strictly
    opposite one closes the bracket. Requests sharing a point are lifted once
    over the widest tube and each keeps exactly the single-request outcome; all
    interval queries are batched, which leaves every enclosure unchanged.
    ``surface`` and ``frame_id`` are the source authority the caller's map
    resolved once at preparation.
    """
    if not requests:
        return []
    if not frame_id:
        raise ValueError(
            "Implicit root-chart point evaluation requires a bound source frame."
        )
    geometry = surface.geometry
    unique_rows: dict[bytes, int] = {}
    points: list[np.ndarray] = []
    widest: list[float] = []
    request_rows: list[int] = []
    for point, _, maximum_step in requests:
        key = point.tobytes()
        unique = unique_rows.get(key)
        if unique is None:
            unique = unique_rows[key] = len(points)
            points.append(point)
            widest.append(maximum_step)
        else:
            widest[unique] = max(widest[unique], maximum_step)
        request_rows.append(unique)
    stacked = np.stack(points)
    field_values, gradient_rows = _field_values_and_gradients(geometry, stacked)
    if gradient_rows.shape != (stacked.shape[0], 3) or not (
        np.all(np.isfinite(gradient_rows)) and np.all(np.isfinite(field_values))
    ):
        raise ValueError("Implicit root-chart point has a nonfinite field or gradient.")
    gradients = list(gradient_rows)
    boxes = bounds.boxes(stacked, stacked)
    for gradient_lower, gradient_upper in zip(
        boxes.gradient_lower, boxes.gradient_upper, strict=True
    ):
        if _gradient_norm_interval(gradient_lower, gradient_upper)[0] <= 0.0:
            raise ValueError(
                "Implicit root-chart point is singular or lacks an interval gradient norm."
            )
    field_lower, field_upper = bounds.point_values(stacked)
    signs: list[int] = []
    step_rows: list[list[float]] = []
    start_steps = _normal_bracket_start_steps(stacked)
    candidate_rows: list[np.ndarray] = []
    for unique, point in enumerate(points):
        low_value = float(field_lower[unique])
        high_value = float(field_upper[unique])
        if low_value <= 0.0 <= high_value:
            if low_value == 0.0 and high_value == 0.0:
                signs.append(0)
                step_rows.append([])
                candidate_rows.append(np.empty((0, 3), dtype=np.float64))
                continue
            raise ValueError(
                "Pointwise implicit field sign is unresolved at target-map resolution."
            )
        point_sign = -1 if high_value < 0.0 else 1
        step = float(start_steps[unique])
        if step <= 0.0 or not math.isfinite(step):
            raise ValueError(
                "Implicit normal root bracket reached coordinate representability."
            )
        steps = _doubling_steps(step, widest[unique])
        direction = -1.0 if point_sign > 0 else 1.0
        signs.append(point_sign)
        step_rows.append(steps)
        candidate_rows.append(
            point[None, :]
            + (
                direction
                * np.asarray(steps, dtype=np.float64)[:, None]
                * gradients[unique][None, :]
            )
        )
    candidate_lower, candidate_upper = bounds.point_values(np.concatenate(candidate_rows))
    # Per point: the first doubling index that either closes the bracket
    # (True) or reaches coordinate representability (False).
    events: list[tuple[int, bool] | None] = []
    brackets: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    bracket_rows: dict[int, int] = {}
    offset = 0
    for unique, (point, candidates) in enumerate(
        zip(points, candidate_rows, strict=True)
    ):
        event: tuple[int, bool] | None = None
        for index, second in enumerate(candidates):
            if not np.all(np.isfinite(second)) or np.array_equal(second, point):
                event = (index, False)
                break
            if float(candidate_upper[offset + index]) < 0.0:
                second_sign = -1
            elif float(candidate_lower[offset + index]) > 0.0:
                second_sign = 1
            else:
                continue
            if second_sign != signs[unique]:
                event = (index, True)
                bracket_rows[unique] = len(brackets)
                brackets.append(
                    (point, np.array(second, copy=True), signs[unique], second_sign)
                )
                break
        offset += candidates.shape[0]
        events.append(event)
    roots = (
        _root_on_edges(
            bounds,
            np.asarray(
                [(first, second) for first, second, _, _ in brackets], dtype=np.float64
            ),
            np.asarray(
                [(first, second) for _, _, first, second in brackets], dtype=np.int8
            ),
            surface.policy.root_tolerance,
        )
        if brackets
        else ()
    )
    displacements = (
        _root_displacement_upper(
            np.stack([root[0] for root in roots]),
            np.stack([bracket[0] for bracket in brackets]),
            np.asarray([root[1] for root in roots], dtype=np.float64),
        )
        if roots
        else np.empty((0,), dtype=np.float64)
    )
    lifted: list[ImplicitRootChartPoint] = []
    for (point, face, maximum_step), unique in zip(requests, request_rows, strict=True):
        if signs[unique] == 0:
            lifted.append(
                ImplicitRootChartPoint(
                    np.array(point, copy=True),
                    0.0,
                    0.0,
                    face.source_cell_key,
                    face.root_edge_keys,
                    "certified_root_chart",
                )
            )
            continue
        steps = step_rows[unique]
        tube = 1 + sum(1 for value in steps[1:] if value <= maximum_step)
        event = events[unique]
        if event is None or event[0] >= tube:
            raise ValueError(
                "Implicit root is not isolated inside the certified face-local normal tube."
            )
        index, closes = event
        if not closes:
            raise ValueError(
                "Implicit normal root bracket reached coordinate representability."
            )
        if steps[index] > maximum_step:
            raise ValueError(
                "Implicit root bracket exceeds its certified face-local normal tube."
            )
        root_row = bracket_rows[unique]
        root_point, error, issue = roots[root_row][:3]
        if issue:
            label = AdaptiveImplicitBoxIssue(issue).name.lower()
            raise ValueError(f"Implicit normal root isolation is unresolved ({label}).")
        displacement = displacements[root_row]
        root_copy = np.array(root_point, dtype=np.float64, copy=True)
        root_copy.setflags(write=False)
        lifted.append(
            ImplicitRootChartPoint(
                root_copy,
                float(displacement),
                float(error),
                face.source_cell_key,
                face.root_edge_keys,
                "certified_root_chart",
            )
        )
    return lifted


# Monomials of a bivariate target face map of degree at most three.
_MONOMIALS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
)
# A possible-zero box that halving has shrunk below this fraction of the
# tolerance without being proved near the mesh or zero-free is refused.
_REVERSE_COVER_FLOOR = 2.0**-24
# Possible-zero boxes decided per interval evaluation round.
_REVERSE_COVER_ROUND = 8192


@dataclass(frozen=True, slots=True)
class _FaceMaps:
    """Binary64 coefficient enclosures of every target face map and their boxes."""

    # Nearest coefficients, used only to choose a face parameter to enclose.
    middle: np.ndarray
    # Outward coefficient enclosures (faces, coordinates, monomials) and each
    # coordinate's radical-coefficient error over the standard triangle.
    lower: np.ndarray
    upper: np.ndarray
    error: np.ndarray
    box_lower: np.ndarray
    box_upper: np.ndarray
    bvh: PackedBVH


def _face_maps(enclosures: Sequence[_FaceEnclosure], /) -> _FaceMaps:
    count = len(enclosures)
    columns = {monomial: column for column, monomial in enumerate(_MONOMIALS)}
    middle = np.zeros((count, 3, len(_MONOMIALS)), dtype=np.float64)
    lower = np.zeros_like(middle)
    upper = np.zeros_like(middle)
    error = np.zeros((count, 3), dtype=np.float64)
    box_lower = np.empty((count, 3), dtype=np.float64)
    box_upper = np.empty((count, 3), dtype=np.float64)
    for row, enclosure in enumerate(enclosures):
        for axis, value in enumerate(enclosure.values):
            for exponent, coefficient in value.center.items():
                column = columns[(exponent[0], exponent[1])]
                middle[row, axis, column] = float(coefficient)
                lower[row, axis, column], upper[row, axis, column] = _exact_interval(
                    coefficient
                )
            error[row, axis] = value.error
        box_lower[row], box_upper[row] = _enclosed_box(enclosure, _STANDARD_TRIANGLE)
    return _FaceMaps(
        middle,
        lower,
        upper,
        error,
        box_lower,
        box_upper,
        prepare_bvh(box_lower, box_upper, dtype=np.float64),
    )


def _array_interval_dot(first: ArrayInterval, second: ArrayInterval, /) -> ArrayInterval:
    """Three-coordinate dot product in fixed order with native endpoint arithmetic."""
    product = interval_multiply(first, second)
    lower, upper = np.asarray(product[0]), np.asarray(product[1])
    total = (lower[..., 0], upper[..., 0])
    for axis in (1, 2):
        total = interval_add(total, (lower[..., axis], upper[..., axis]))
    return total


def _array_interval_cross(
    first: ArrayInterval, second: ArrayInterval, /
) -> ArrayInterval:
    first_lower, first_upper = np.asarray(first[0]), np.asarray(first[1])
    second_lower, second_upper = np.asarray(second[0]), np.asarray(second[1])
    forward, backward = (1, 2, 0), (2, 0, 1)
    return interval_subtract(
        interval_multiply(
            (first_lower[..., forward], first_upper[..., forward]),
            (second_lower[..., backward], second_upper[..., backward]),
        ),
        interval_multiply(
            (first_lower[..., backward], first_upper[..., backward]),
            (second_lower[..., forward], second_upper[..., forward]),
        ),
    )


@dataclass(frozen=True, slots=True)
class _AffineFacePlanes:
    admitted: np.ndarray
    origin: ArrayInterval
    normal: ArrayInterval
    squared_normal: ArrayInterval
    edge_normals: tuple[ArrayInterval, ArrayInterval, ArrayInterval]
    edge_origins: tuple[ArrayInterval, ArrayInterval, ArrayInterval]


def _affine_face_planes(maps: _FaceMaps, /) -> _AffineFacePlanes | None:
    """Prepare exact-affine face halfspaces once for one reverse-cover operation."""
    admitted = np.all(
        (maps.lower[:, :, 3:] == 0.0) & (maps.upper[:, :, 3:] == 0.0), axis=(1, 2)
    ) & np.all(maps.error == 0.0, axis=1)
    if not np.any(admitted):
        return None
    origin = (maps.lower[:, :, 0], maps.upper[:, :, 0])
    first = (maps.lower[:, :, 1], maps.upper[:, :, 1])
    second = (maps.lower[:, :, 2], maps.upper[:, :, 2])
    normal = _array_interval_cross(first, second)
    squared_normal = _array_interval_dot(normal, normal)
    admitted &= (
        (np.asarray(squared_normal[0]) > 0.0)
        & np.isfinite(squared_normal[0])
        & np.isfinite(squared_normal[1])
    )
    if not np.any(admitted):
        return None
    reverse_second = (-second[1], -second[0])
    return _AffineFacePlanes(
        admitted,
        origin,
        normal,
        squared_normal,
        (
            _array_interval_cross(normal, first),
            _array_interval_cross(normal, interval_subtract(second, first)),
            _array_interval_cross(normal, reverse_second),
        ),
        (origin, interval_add(origin, first), interval_add(origin, second)),
    )


def _zero_set_candidate_bounds(
    planes: _AffineFacePlanes,
    faces: np.ndarray,
    boxes: ArrayInterval,
    centers: np.ndarray,
    field_center: ArrayInterval,
    gradients: ArrayInterval,
    /,
) -> np.ndarray:
    """Enclose plane distance on F=0, only where projection stays inside the face."""
    result = np.full(faces.shape, np.inf, dtype=np.float64)
    contained = planes.admitted[faces].copy()
    for edge_normal, edge_origin in zip(
        planes.edge_normals, planes.edge_origins, strict=True
    ):
        normal = (np.asarray(edge_normal[0])[faces], np.asarray(edge_normal[1])[faces])
        origin = (np.asarray(edge_origin[0])[faces], np.asarray(edge_origin[1])[faces])
        halfspace = _array_interval_dot(normal, interval_subtract(boxes, origin))
        contained &= np.asarray(halfspace[0]) >= 0.0
    normal = (np.asarray(planes.normal[0])[faces], np.asarray(planes.normal[1])[faces])
    gradient_middle = 0.5 * np.asarray(gradients[0]) + 0.5 * np.asarray(gradients[1])
    normal_middle = 0.5 * normal[0] + 0.5 * normal[1]
    axis = np.argmax(np.abs(gradient_middle), axis=1)
    rows = np.arange(len(faces))
    numerator, denominator = normal_middle[rows, axis], gradient_middle[rows, axis]
    quotient = interval_divide((numerator, numerator), (denominator, denominator))
    valid = contained & np.isfinite(quotient[0]) & np.isfinite(quotient[1])
    selected = np.flatnonzero(valid)
    if not selected.shape[0]:
        return result
    multiplier = (
        0.5 * np.asarray(quotient[0])[selected] + 0.5 * np.asarray(quotient[1])[selected]
    )
    chosen_faces = faces[selected]
    normal = (normal[0][selected], normal[1][selected])
    origin = (
        np.asarray(planes.origin[0])[chosen_faces],
        np.asarray(planes.origin[1])[chosen_faces],
    )
    center = centers[selected]
    center_plane = _array_interval_dot(
        normal, interval_subtract((center, center), origin)
    )
    center_value = interval_subtract(
        center_plane,
        interval_multiply(
            (multiplier, multiplier),
            (
                np.asarray(field_center[0])[selected],
                np.asarray(field_center[1])[selected],
            ),
        ),
    )
    slopes = interval_subtract(
        normal,
        interval_multiply(
            (multiplier[:, None], multiplier[:, None]),
            (np.asarray(gradients[0])[selected], np.asarray(gradients[1])[selected]),
        ),
    )
    offsets = interval_subtract(
        (np.asarray(boxes[0])[selected], np.asarray(boxes[1])[selected]), (center, center)
    )
    # On F=0, q = q-lambda*F. Its centered derivative n-lambda*grad(F)
    # keeps the cancellation of normal box width before taking the enclosure.
    plane_value = interval_add(center_value, _array_interval_dot(slopes, offsets))
    squared_distance = interval_divide(
        interval_square(plane_value),
        (
            np.asarray(planes.squared_normal[0])[chosen_faces],
            np.asarray(planes.squared_normal[1])[chosen_faces],
        ),
    )
    result[selected] = interval_sqrt(squared_distance)[1]
    return result


def _zero_set_face_bounds(
    bounds: _FieldEnclosures,
    maps: _FaceMaps,
    planes: _AffineFacePlanes,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    tolerance: float,
    /,
) -> np.ndarray:
    """Certified zero-set bounds on smooth boxes; other rows remain undecided."""
    result = np.full((box_lower.shape[0],), np.inf, dtype=np.float64)
    if bounds.selector != "interval" or not bounds.gradient_rigorous:
        return result
    _, _, gradient_lower, gradient_upper, smooth = _branch_box_bounds(
        bounds, box_lower, box_upper
    )
    centers = 0.5 * box_lower + 0.5 * box_upper
    value_lower, value_upper = _box_value_bounds(bounds, centers, centers)
    selected = np.flatnonzero(
        smooth
        & np.all(np.isfinite(gradient_lower) & np.isfinite(gradient_upper), axis=1)
        & np.isfinite(value_lower)
        & np.isfinite(value_upper)
    )
    for boxes, faces in _box_face_pair_blocks(
        maps, box_lower[selected], box_upper[selected], tolerance
    ):
        admitted = planes.admitted[faces]
        rows, faces = selected[boxes[admitted]], faces[admitted]
        if not rows.shape[0]:
            continue
        enclosed = _zero_set_candidate_bounds(
            planes,
            faces,
            (box_lower[rows], box_upper[rows]),
            centers[rows],
            (value_lower[rows], value_upper[rows]),
            (gradient_lower[rows], gradient_upper[rows]),
        )
        np.minimum.at(result, rows, enclosed)
    return result


def _monomial_values(first: np.ndarray, second: np.ndarray, /) -> np.ndarray:
    one = np.ones_like(first)
    return np.stack(
        (
            one,
            first,
            second,
            first * first,
            first * second,
            second * second,
            first * first * first,
            first * first * second,
            first * second * second,
            second * second * second,
        ),
        axis=0,
    )


def _inside_standard_triangle(
    first: np.ndarray, second: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp binary64 parameters into the closed standard triangle exactly.

    ``second`` stays two ulps below the rounded ``1 - first``, so the exact
    sum of both parameters never exceeds one.
    """
    first = np.clip(np.nan_to_num(first, nan=0.0), 0.0, 1.0)
    second = np.clip(np.nan_to_num(second, nan=0.0), 0.0, 1.0)
    total = first + second
    over = total > 1.0
    first = np.where(over, first / np.where(over, total, 1.0), first)
    second = np.where(over, second / np.where(over, total, 1.0), second)
    first = np.clip(first, 0.0, 1.0)
    second = np.clip(
        np.minimum(second, np.nextafter(np.nextafter(1.0 - first, 0.0), 0.0)), 0.0, 1.0
    )
    return first, second


def _ordered_contraction(coefficients: np.ndarray, values: np.ndarray, /) -> np.ndarray:
    """``einsum("mna,mn->na")`` summed in monomial order on every platform."""
    total = coefficients[0] * values[0, :, None]
    for index in range(1, values.shape[0]):
        total = total + coefficients[index] * values[index, :, None]
    return total


def _nearest_face_parameters(
    maps: _FaceMaps, faces: np.ndarray, points: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Parameters of the face points nearest the query points, by Gauss-Newton.

    Only the choice of the enclosed face point depends on these; their accuracy
    never enters a bound.
    """
    native = implicit_face_proposals(maps.middle, faces, points)
    if native is not None:
        return native
    coefficients = np.ascontiguousarray(maps.middle[faces].transpose(2, 0, 1))
    first = np.full((faces.shape[0],), 1.0 / 3.0)
    second = np.full((faces.shape[0],), 1.0 / 3.0)
    zero = np.zeros_like(first)
    one = np.ones_like(first)
    for _ in range(8):
        residual = (
            _ordered_contraction(coefficients, _monomial_values(first, second)) - points
        )
        along_first = _ordered_contraction(
            coefficients,
            np.stack(
                (
                    zero,
                    one,
                    zero,
                    2.0 * first,
                    second,
                    zero,
                    3.0 * first * first,
                    2.0 * first * second,
                    second * second,
                    zero,
                ),
                axis=0,
            ),
        )
        along_second = _ordered_contraction(
            coefficients,
            np.stack(
                (
                    zero,
                    zero,
                    one,
                    zero,
                    first,
                    2.0 * second,
                    zero,
                    first * first,
                    2.0 * first * second,
                    3.0 * second * second,
                ),
                axis=0,
            ),
        )
        a11 = np.sum(along_first * along_first, axis=1)
        a12 = np.sum(along_first * along_second, axis=1)
        a22 = np.sum(along_second * along_second, axis=1)
        b1 = -np.sum(along_first * residual, axis=1)
        b2 = -np.sum(along_second * residual, axis=1)
        determinant = a11 * a22 - a12 * a12
        valid = np.isfinite(determinant) & (determinant > 0.0)
        safe = np.where(valid, determinant, 1.0)
        first, second = _inside_standard_triangle(
            first + np.where(valid, (b1 * a22 - b2 * a12) / safe, 0.0),
            second + np.where(valid, (a11 * b2 - a12 * b1) / safe, 0.0),
        )
    return first, second


def _face_point_enclosures(
    maps: _FaceMaps,
    faces: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward enclosures ``(n, 3)`` of exact face points at standard-triangle parameters."""

    def product(
        left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray], /
    ) -> tuple[np.ndarray, np.ndarray]:
        # Both factors are nonnegative.
        return (
            np.nextafter(left[0] * right[0], -np.inf),
            np.nextafter(left[1] * right[1], np.inf),
        )

    one = (np.ones_like(first), np.ones_like(first))
    along_first = (first, first)
    along_second = (second, second)
    first_squared = product(along_first, along_first)
    mixed = product(along_first, along_second)
    second_squared = product(along_second, along_second)
    monomials = (
        one,
        along_first,
        along_second,
        first_squared,
        mixed,
        second_squared,
        product(first_squared, along_first),
        product(first_squared, along_second),
        product(along_first, second_squared),
        product(second_squared, along_second),
    )
    coefficient_lower = maps.lower[faces]
    coefficient_upper = maps.upper[faces]
    lower = np.zeros((faces.shape[0], 3), dtype=np.float64)
    upper = np.zeros((faces.shape[0], 3), dtype=np.float64)
    for column, (monomial_lower, monomial_upper) in enumerate(monomials):
        products = np.stack(
            (
                coefficient_lower[:, :, column] * monomial_lower[:, None],
                coefficient_lower[:, :, column] * monomial_upper[:, None],
                coefficient_upper[:, :, column] * monomial_lower[:, None],
                coefficient_upper[:, :, column] * monomial_upper[:, None],
            )
        )
        lower = np.nextafter(
            lower + np.nextafter(np.min(products, axis=0), -np.inf), -np.inf
        )
        upper = np.nextafter(
            upper + np.nextafter(np.max(products, axis=0), np.inf), np.inf
        )
    errors = maps.error[faces]
    return (
        np.nextafter(lower - errors, -np.inf),
        np.nextafter(upper + errors, np.inf),
    )


def _distance_upper(
    lower: np.ndarray,
    upper: np.ndarray,
    point_lower: np.ndarray,
    point_upper: np.ndarray,
    /,
) -> np.ndarray:
    """Upper bounds of ``|x - q|`` over ``x`` in each box and ``q`` in each point box."""
    extent = np.maximum(
        np.nextafter(upper - point_lower, np.inf),
        np.nextafter(point_upper - lower, np.inf),
    )
    squared = np.nextafter(extent * extent, np.inf)
    total = np.zeros((lower.shape[0],), dtype=np.float64)
    for axis in range(3):
        total = np.nextafter(total + squared[:, axis], np.inf)
    return np.nextafter(np.sqrt(total), np.inf)


def _directed_distance_upper(
    lower: np.ndarray,
    upper: np.ndarray,
    other_lower: np.ndarray,
    other_upper: np.ndarray,
    /,
) -> np.ndarray:
    """Upper bounds of ``max_{x in box} min_{q in other} |x - q|`` for paired boxes.

    Per axis the farthest gap of a coordinate in ``[l, u]`` from ``[a, b]``
    is ``max(a - l, u - b, 0)``; the axes are independent, so the squared
    farthest gaps add. Every rounded step moves up.
    """
    gap = np.maximum(
        np.maximum(
            np.nextafter(other_lower - lower, np.inf),
            np.nextafter(upper - other_upper, np.inf),
        ),
        0.0,
    )
    squared = np.nextafter(gap * gap, np.inf)
    total = np.zeros((lower.shape[0],), dtype=np.float64)
    for axis in range(3):
        total = np.nextafter(total + squared[:, axis], np.inf)
    return np.nextafter(np.sqrt(total), np.inf)


def _distance_lower(
    lower: np.ndarray,
    upper: np.ndarray,
    other_lower: np.ndarray,
    other_upper: np.ndarray,
    /,
) -> np.ndarray:
    """Lower bounds of the distance between paired boxes."""
    gap = np.maximum(
        np.maximum(
            np.nextafter(other_lower - upper, -np.inf),
            np.nextafter(lower - other_upper, -np.inf),
        ),
        0.0,
    )
    squared = np.nextafter(gap * gap, 0.0)
    total = np.zeros((lower.shape[0],), dtype=np.float64)
    for axis in range(3):
        total = np.maximum(np.nextafter(total + squared[:, axis], -np.inf), 0.0)
    return np.nextafter(np.sqrt(total), 0.0)


def _box_value_bounds(
    bounds: _FieldEnclosures, lower: np.ndarray, upper: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Field value enclosures of boxes, without the gradient enclosures `boxes` adds."""
    program = bounds._values
    if bounds.selector == "interval" and program is not None:
        value_lower, value_upper = _evaluate_interval_boxes(program, lower, upper)
        return value_lower.reshape((-1,)), value_upper.reshape((-1,))
    values = bounds.boxes(lower, upper)
    return values.value_lower, values.value_upper


def _box_face_pair_blocks(
    maps: _FaceMaps, lower: np.ndarray, upper: np.ndarray, reach: float, /
) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
    """Blocks of ``(box, face)`` pairs whose boxes come within ``reach`` in every coordinate.

    A face missing a box's pairs is farther than ``reach`` from the whole box.
    Blocks stream, so no query materializes all pairs at once.
    """
    if lower.shape[0] == 0:
        return
    reached = prepare_bvh(
        np.nextafter(lower - reach, -np.inf),
        np.nextafter(upper + reach, np.inf),
        dtype=np.float64,
    )
    # BVH leaves can produce many tiny blocks. Coalesce consecutive pairs in
    # traversal order so the exact per-pair face calculations stay vectorized.
    box_buffer = np.empty(_REVERSE_COVER_ROUND, dtype=np.int64)
    face_buffer = np.empty(_REVERSE_COVER_ROUND, dtype=np.int64)
    used = 0
    for faces, boxes in bvh_overlap_pair_blocks(maps.bvh, reached, include_touching=True):
        offset = 0
        while offset < len(boxes):
            count = min(_REVERSE_COVER_ROUND - used, len(boxes) - offset)
            box_buffer[used : used + count] = boxes[offset : offset + count]
            face_buffer[used : used + count] = faces[offset : offset + count]
            used += count
            offset += count
            if used == _REVERSE_COVER_ROUND:
                yield box_buffer, face_buffer
                box_buffer = np.empty(_REVERSE_COVER_ROUND, dtype=np.int64)
                face_buffer = np.empty(_REVERSE_COVER_ROUND, dtype=np.int64)
                used = 0
    if used:
        yield box_buffer[:used], face_buffer[:used]


def _box_face_distance_lower(
    maps: _FaceMaps, lower: np.ndarray, upper: np.ndarray, reach: float, /
) -> np.ndarray:
    """Per box, the least lower distance to the face boxes within ``reach``; else ``inf``."""
    nearest = np.full((lower.shape[0],), np.inf, dtype=np.float64)
    for boxes, faces in _box_face_pair_blocks(maps, lower, upper, reach):
        np.minimum.at(
            nearest,
            boxes,
            _distance_lower(
                lower[boxes], upper[boxes], maps.box_lower[faces], maps.box_upper[faces]
            ),
        )
    return nearest


def _witness_distance_lower(
    maps: _FaceMaps, points: np.ndarray, errors: np.ndarray, tolerance: float, /
) -> float:
    """The largest certified distance from a retained source root to the target mesh.

    Faces outside a reach ``r`` are farther than ``r`` from a root, so its
    distance is the least lower distance to the faces within ``r`` once that is
    below ``r``, and at least ``r`` when nothing comes within ``r``. The reach
    doubles from a small fraction of the tolerance until one of these holds or
    it exceeds the tolerance, so each query only meets the faces near a root.
    """
    lower = 0.0
    for start in range(0, points.shape[0], _REVERSE_COVER_ROUND):
        batch = points[start : start + _REVERSE_COVER_ROUND]
        batch_errors = errors[start : start + _REVERSE_COVER_ROUND]
        nearest = np.empty((batch.shape[0],), dtype=np.float64)
        pending = np.arange(batch.shape[0])
        reach = tolerance * 2.0**-6
        while pending.shape[0]:
            selected = batch[pending]
            found = _box_face_distance_lower(maps, selected, selected, reach)
            settled = (found < reach) | (reach > tolerance)
            nearest[pending[settled]] = np.minimum(found[settled], reach)
            pending = pending[~settled]
            reach = math.nextafter(2.0 * reach, math.inf)
        lower = max(
            lower,
            float(
                np.max(
                    np.maximum(np.nextafter(nearest - batch_errors, -np.inf), 0.0),
                    initial=0.0,
                )
            ),
        )
    return lower


def _possible_zero_box_blocks(
    cover: AdaptiveImplicitCover, /
) -> Generator[np.ndarray, None, None]:
    """Yield the original possible-zero rows in full, source-ordered worksets."""
    size = _REVERSE_COVER_ROUND
    block = np.empty((size, 2, 3), dtype=np.float64)
    count = 0
    for start in range(0, len(cover.boxes), size):
        stop = min(start + size, len(cover.boxes))
        mask = (cover.value_lower[start:stop] <= 0.0) & (
            cover.value_upper[start:stop] >= 0.0
        )
        selected = cover.boxes[start:stop][mask]
        offset = 0
        while offset < len(selected):
            take = min(size - count, len(selected) - offset)
            block[count : count + take] = selected[offset : offset + take]
            count += take
            offset += take
            if count == size:
                yield block
                block = np.empty((size, 2, 3), dtype=np.float64)
                count = 0
    if count:
        yield block[:count]


def _source_box_face_bounds(
    maps: _FaceMaps,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    tolerance: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Return source-box radii and distance bounds from expanding face neighborhoods."""
    centers = 0.5 * box_lower + 0.5 * box_upper
    radius = _distance_upper(box_lower, box_upper, centers, centers)
    reach = np.full((box_lower.shape[0],), np.inf, dtype=np.float64)
    trial = np.flatnonzero(radius <= tolerance)
    search = tolerance * 2.0**-6
    previous_search: float | None = None
    while trial.shape[0] and search <= 2.0 * tolerance:
        selected = centers[trial]
        if previous_search is not None:
            previous_lower = np.nextafter(selected - previous_search, -np.inf)
            previous_upper = np.nextafter(selected + previous_search, np.inf)
        for boxes, faces in _box_face_pair_blocks(maps, selected, selected, search):
            if previous_search is not None:
                # Every retained query visited all faces intersecting its
                # previous outward-rounded box. Repeating those identical
                # point bounds cannot improve its retained minimum.
                fresh = np.any(
                    (maps.box_lower[faces] > previous_upper[boxes])
                    | (maps.box_upper[faces] < previous_lower[boxes]),
                    axis=1,
                )
                boxes, faces = boxes[fresh], faces[fresh]
                if not boxes.shape[0]:
                    continue
            rows = trial[boxes]
            first, second = _nearest_face_parameters(maps, faces, centers[rows])
            point_lower, point_upper = _face_point_enclosures(maps, faces, first, second)
            np.minimum.at(
                reach,
                rows,
                _distance_upper(
                    box_lower[rows], box_upper[rows], point_lower, point_upper
                ),
            )
        trial = trial[reach[trial] > tolerance]
        previous_search = search
        search = math.nextafter(2.0 * search, math.inf)
    return radius, reach


def _source_to_mesh_bounds(
    surface: AdaptiveImplicitSurface, maps: _FaceMaps, tolerance: float, /
) -> tuple[float, float]:
    """Certified lower and upper bounds of the zero set's distance to the target mesh.

    The retained cover proves every box outside its possible-zero boxes
    sign-definite. A possible-zero box is accepted by an enclosed face point
    or a smooth zero-set-constrained affine-face bound, dropped if its own
    enclosure is sign-definite, and otherwise halved. Refinement depth also
    depends on the remaining distance margin and enclosure tightness. A box
    farther than the tolerance from every face box whose corners certify a
    sign change holds a zero point beyond the tolerance (the violated lower bound).
    The upper bound is infinite once a box reaches the refinement floor undecided.
    Retained source roots bound the distance from below.
    """
    cover = surface.cover
    if cover is None:
        return 0.0, math.inf
    bounds = surface.volume.bounds
    planes = _affine_face_planes(maps)
    lower_bound = _witness_distance_lower(
        maps,
        np.asarray(surface.boundary_witnesses, dtype=np.float64).reshape((-1, 3)),
        np.asarray(surface.boundary_errors, dtype=np.float64).reshape((-1,)),
        tolerance,
    )
    upper_bound = 0.0
    floor = tolerance * _REVERSE_COVER_FLOOR
    # Keep the exact source order and original round boundaries without
    # gathering the entire possible-zero cover.
    source_blocks = iter(_possible_zero_box_blocks(cover))
    queue: list[np.ndarray] = []
    while True:
        if queue:
            pending = queue.pop()
        else:
            pending = next(source_blocks, None)
            if pending is None:
                break
        if pending.shape[0] > _REVERSE_COVER_ROUND:
            queue.append(pending[_REVERSE_COVER_ROUND:])
            pending = pending[:_REVERSE_COVER_ROUND]
        value_lower, value_upper = _box_value_bounds(bounds, pending[:, 0], pending[:, 1])
        definite = (value_lower > 0.0) | (value_upper < 0.0)
        pending = pending[~definite]
        if not pending.shape[0]:
            continue
        box_lower, box_upper = pending[:, 0], pending[:, 1]
        # A nearby face box is only a candidate; keep searching until an
        # enclosed face point certifies the box or the original reach limit.
        radius, reach = _source_box_face_bounds(maps, box_lower, box_upper, tolerance)
        undecided = np.flatnonzero(reach > tolerance)
        if planes is not None and undecided.shape[0]:
            constrained = _zero_set_face_bounds(
                bounds,
                maps,
                planes,
                box_lower[undecided],
                box_upper[undecided],
                tolerance,
            )
            reach[undecided] = np.minimum(reach[undecided], constrained)
        accepted = reach <= tolerance
        if np.any(accepted):
            upper_bound = max(upper_bound, float(np.max(reach[accepted])))
        near = accepted.copy()
        undecided = np.flatnonzero(~accepted)
        for boxes, _faces in _box_face_pair_blocks(
            maps, box_lower[undecided], box_upper[undecided], tolerance
        ):
            near[undecided[boxes]] = True
        far = ~near & ~accepted
        for row in np.flatnonzero(far):
            corners = np.where(
                np.asarray(
                    [[(index >> axis) & 1 for axis in range(3)] for index in range(8)]
                )
                == 0,
                box_lower[row],
                box_upper[row],
            )
            corner_lower, corner_upper = bounds.point_values(corners)
            if np.any(corner_lower > 0.0) and np.any(corner_upper < 0.0):
                # A certified zero lies in a box farther than the tolerance
                # from every face box: the reverse tolerance is violated.
                count = maps.box_lower.shape[0]
                beyond = float(
                    np.min(
                        _distance_lower(
                            np.broadcast_to(box_lower[row], (count, 3)),
                            np.broadcast_to(box_upper[row], (count, 3)),
                            maps.box_lower,
                            maps.box_upper,
                        )
                    )
                )
                return max(lower_bound, beyond), math.inf
        remaining = pending[~accepted]
        middle = 0.5 * remaining[:, 0] + 0.5 * remaining[:, 1]
        splittable = np.all(
            (remaining[:, 0] < middle) & (middle < remaining[:, 1]), axis=1
        ) & (radius[~accepted] > floor)
        if not np.all(splittable):
            upper_bound = math.inf
        remaining, middle = remaining[splittable], middle[splittable]
        children = []
        for index in range(8):
            choice = np.asarray(
                [(index >> axis) & 1 for axis in range(3)], dtype=np.bool_
            )
            children.append(
                np.stack(
                    (
                        np.where(choice, middle, remaining[:, 0]),
                        np.where(choice, remaining[:, 1], middle),
                    ),
                    axis=1,
                )
            )
        if remaining.shape[0]:
            queue.append(np.concatenate(children, axis=0))
    return lower_bound, upper_bound


# Sign-component region coverage cuts target triangles into dyadic pieces
# ``a + s (b - a) + t (c - a)`` with parameter corners ``i / 2**k``. Parameters
# with ``k`` up to this depth, and their midpoints, are exact in binary64, so
# the four halves of a piece tile it exactly; a deeper piece is not split.
_SIGN_COVER_PIECE_DEPTH = 52
_SIGN_COVER_WHOLE_PIECE = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
# A band leaf no wider than this fraction of the band resolution is not halved:
# its proved extent then stands.
_SIGN_COVER_LEAF_FRACTION = 0.25


@dataclass(frozen=True, slots=True)
class ImplicitSignCoverage:
    """Outcome of `certify_implicit_sign_coverage`.

    ``certified`` proves that the target region ``M`` and the source region
    ``{f < 0}`` agree everywhere outside a band of leaves meeting the target
    boundary, leaves that may hold a zero, and disagreeing components proved
    within the tolerance of the zero set. Every band point lies within
    ``band_extent`` of the target boundary; ``distance_upper`` bounds the
    distance to the zero set of every point of all three (``band_extent``
    plus the certified target-to-zero-set bound, the root-witness bound of
    the possible-zero leaves, and the absorbed components' bound).
    """

    status: Literal["certified", "violated", "unresolved"]
    detail: str
    distance_upper: float
    band_extent: float
    band_leaf_count: int
    far_leaf_count: int
    component_count: int
    evidence_id: str


def _triangle_piece_boxes(
    triangles: np.ndarray, rows: np.ndarray, parameters: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward boxes of flat pieces of target triangles.

    Piece ``i`` of triangle ``rows[i]`` ``(a, b, c)`` is the hull of the exact
    points ``a + s (b - a) + t (c - a)`` at its three nonnegative dyadic
    parameter corners ``parameters[i]`` ``(3, 2)``. Each rounded difference,
    product and sum moves outward by one step, so the hull of the corner
    enclosures holds the piece.
    """
    chosen = np.asarray(triangles, dtype=np.float64)[rows]
    origin = chosen[:, None, 0]
    along_first = (chosen[:, 1] - chosen[:, 0])[:, None, :]
    along_second = (chosen[:, 2] - chosen[:, 0])[:, None, :]
    first = parameters[:, :, 0, None]
    second = parameters[:, :, 1, None]

    def corners(direction: float, /) -> np.ndarray:
        return np.nextafter(
            np.nextafter(
                origin
                + np.nextafter(first * np.nextafter(along_first, direction), direction),
                direction,
            )
            + np.nextafter(second * np.nextafter(along_second, direction), direction),
            direction,
        )

    return np.min(corners(-np.inf), axis=1), np.max(corners(np.inf), axis=1)


def _split_triangle_pieces(
    rows: np.ndarray, parameters: np.ndarray, depths: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The four exact midpoint halves of each piece, in piece-major order."""
    first, second, third = parameters[:, 0], parameters[:, 1], parameters[:, 2]
    first_second = 0.5 * first + 0.5 * second
    second_third = 0.5 * second + 0.5 * third
    third_first = 0.5 * third + 0.5 * first
    children = np.stack(
        (
            np.stack((first, first_second, third_first), axis=1),
            np.stack((first_second, second, second_third), axis=1),
            np.stack((third_first, second_third, third), axis=1),
            np.stack((second_third, third_first, first_second), axis=1),
        ),
        axis=1,
    )
    return (
        np.repeat(rows, 4),
        children.reshape((-1, 3, 2)),
        np.repeat(depths + 1, 4),
    )


def _box_octants(
    lower: np.ndarray, upper: np.ndarray, middle: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """The eight closed octants of each box at ``middle``, in octant-major order."""
    child_lower: list[np.ndarray] = []
    child_upper: list[np.ndarray] = []
    for index in range(8):
        choice = np.asarray([(index >> axis) & 1 for axis in range(3)], dtype=np.bool_)
        child_lower.append(np.where(choice, middle, lower))
        child_upper.append(np.where(choice, upper, middle))
    return np.concatenate(child_lower), np.concatenate(child_upper)


def _touching_rows(
    pieces: PackedBVH, lower: np.ndarray, upper: np.ndarray, /
) -> np.ndarray:
    """Rows whose closed boxes meet a closed piece box."""
    touching = np.zeros(lower.shape[0], dtype=np.bool_)
    if lower.shape[0]:
        query = prepare_bvh(lower, upper, dtype=np.float64)
        for _pieces, rows in bvh_overlap_pair_blocks(
            pieces, query, include_touching=True
        ):
            touching[rows] = True
    return touching


def _orientation(
    first: Sequence[Fraction],
    second: Sequence[Fraction],
    third: Sequence[Fraction],
    fourth: Sequence[Fraction],
    /,
) -> Fraction:
    """Exact ``det[b - a, c - a, d - a]``."""
    u = [second[axis] - first[axis] for axis in range(3)]
    v = [third[axis] - first[axis] for axis in range(3)]
    w = [fourth[axis] - first[axis] for axis in range(3)]
    return (
        u[0] * (v[1] * w[2] - v[2] * w[1])
        - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
    )


def _point_in_tetrahedra(point: np.ndarray, cells: np.ndarray, /) -> bool | None:
    """Whether the exact point lies in a closed tetrahedron; ``None`` if degenerate."""
    candidates = np.flatnonzero(
        np.all(np.min(cells, axis=1) <= point, axis=1)
        & np.all(point <= np.max(cells, axis=1), axis=1)
    )
    exact_point = [Fraction(float(value)) for value in point]
    for row in candidates.tolist():
        corners = [[Fraction(float(value)) for value in corner] for corner in cells[row]]
        volume = _orientation(*corners)
        if volume == 0:
            return None
        inside = True
        for replaced in range(4):
            moved = list(corners)
            moved[replaced] = exact_point
            part = _orientation(*moved)
            if part != 0 and (part > 0) != (volume > 0):
                inside = False
                break
        if inside:
            return True
    return False


def _source_cell_extent_upper(domain: np.ndarray, level: int, /) -> float:
    """Enclose the exact discovery-cell diagonal from represented endpoints."""
    widths = binary64_difference_magnitude(domain[1], domain[0])[1]
    with np.errstate(under="ignore"):
        scaled = np.ldexp(widths, -level)
        # Scaling a normal binary64 by a power of two is exact unless the
        # result is subnormal; step outward there, including underflow to zero.
        scaled = np.where(
            (widths > 0.0) & (scaled < np.finfo(np.float64).tiny),
            np.nextafter(scaled, np.inf),
            scaled,
        )
    return float(binary64_norm_upper(scaled))


def certify_implicit_sign_coverage(
    surface: AdaptiveImplicitSurface,
    triangles: np.ndarray,
    cells: np.ndarray,
    /,
    *,
    mesh_to_source: float,
    tolerance: float,
) -> ImplicitSignCoverage:
    """Prove region agreement of an affine target with ``{f < 0}`` off a boundary band.

    ``triangles`` ``(t, 3, 3)`` are the exact corners of every boundary facet
    of the target region ``M`` (the union of the exact affine tetrahedra
    ``cells`` ``(m, 4, 3)``), and ``mesh_to_source`` a certified bound of
    their distance to the zero set ``Z``. No chart, lift or field regularity
    is used, so crease faces of a non-smooth field are covered like any
    other face:

    1. The band is the set of leaves of the discovery's complete cover
       (refined further where needed) that touch the outward box of a
       facet piece, so it holds the topological boundary of ``M``. The band
       resolution is the larger of ``tolerance - mesh_to_source`` and the
       diagonal of a target-level discovery cell: the band is not resolved
       below the source's own certified resolution. A band leaf is halved
       while some point of it may be farther than the band resolution from
       every piece and it is wider than ``_SIGN_COVER_LEAF_FRACTION`` of
       that resolution; its proved extent then stands. Pieces start as whole
       facets and are halved (exact dyadic midpoints) while wider than a
       leaf whose box they touch, so they follow the band instead of tiling
       every facet at its finest scale; only binary64 parameter resolution
       stops a piece earlier.
    2. A leaf off the band whose value enclosure contains zero may hold a
       zero; it stands unrefined. Every retained root witness encloses a
       zero, so the leaf's farthest distance to the nearest witness box
       bounds its distance to ``Z`` (the possible-zero-box bound of
       discovery), with no reference to the target. The band and these
       leaves hold the topological boundaries of ``M`` and of ``{f < 0}``.
    3. Every other leaf has one field sign and misses the target boundary,
       so membership in ``M`` and in ``{f < 0}`` is constant on each
       connected union of such closed leaves (touching leaves must agree in
       sign).
    4. A component touching the domain boundary joins the unbounded
       exterior, outside both regions, so it must be positive. Any other
       component is inside ``M`` when a cell corner, a cell centroid
       enclosure or its largest leaf's center lies in a cell (exactly), and
       outside when that center lies in none; its sign must agree.

    Then ``M`` and ``{f < 0}`` differ only inside the band, inside
    possible-zero leaves, and inside disagreeing components proved within
    ``tolerance`` of the zero set; a farther disagreeing component is a
    violation. A point of one strict sign is at most its distance to any
    point of the opposite sign from ``Z`` (the segment between them meets
    ``Z``), and at most its farthest distance to a root witness box, so each
    leaf's nearest opposite-sign leaf (directed distance) or witness box
    bounds it. The argument needs only the discovery's enclosure-complete box
    cover and its root witnesses, as the donor's possible-zero-box distance
    bounds did, and applies them to regions.
    """
    # The exact dyadic far leaves fix the leaf structure that the resolution
    # (and so ``mesh_to_source``) decided; set once they are known.
    structure = ""

    def outcome(
        status: Literal["certified", "violated", "unresolved"],
        detail: str,
        /,
        *,
        extent: float = math.inf,
        band: int = 0,
        far: int = 0,
        components: int = 0,
        possible: float = 0.0,
        absorbed: float = 0.0,
    ) -> ImplicitSignCoverage:
        distance = (
            max(math.nextafter(mesh_to_source + extent, math.inf), possible, absorbed)
            if math.isfinite(extent)
            else math.inf
        )
        # Identity carries content, the control, the decision and the discrete
        # leaf structure. ``mesh_to_source`` and every bound derived from it are
        # platform-rounded evidence returned beside it: a consumer re-derives
        # them from its own (adopted) bound, and a bound that moves the
        # resolution enough to change the leaf structure changes this identity.
        evidence = canonical_fingerprint(
            {
                "kind": "implicit-sign-component-coverage",
                "source": surface.source_id,
                "cover": "" if surface.cover is None else surface.cover.cover_id,
                "status": status,
                "tolerance": repr(float(tolerance)),
                "band_leaves": band,
                "far_leaves": far,
                "components": components,
                "structure": structure,
            }
        )
        return ImplicitSignCoverage(
            status, detail, distance, extent, band, far, components, evidence
        )

    cover = surface.cover
    if cover is None or not cover.complete or not cover.certified:
        return outcome(
            "unresolved", "The adaptive source has no complete certified cover."
        )
    triangles = np.asarray(triangles, dtype=np.float64).reshape((-1, 3, 3))
    cells = np.asarray(cells, dtype=np.float64).reshape((-1, 4, 3))
    if (
        triangles.shape[0] == 0
        or cells.shape[0] == 0
        or not np.all(np.isfinite(triangles))
        or not np.all(np.isfinite(cells))
    ):
        return outcome(
            "unresolved", "Sign coverage needs finite target facets and cells."
        )
    if not (
        math.isfinite(mesh_to_source)
        and math.isfinite(tolerance)
        and 0.0 <= mesh_to_source < tolerance
    ):
        return outcome(
            "unresolved",
            "Sign coverage needs a target-to-zero-set bound below the tolerance.",
        )
    domain = np.asarray(cover.domain, dtype=np.float64)
    scaffold = surface.scaffold
    source_cell = (
        0.0
        if scaffold is None
        else _source_cell_extent_upper(
            np.asarray(scaffold.domain, dtype=np.float64), scaffold.target_level
        )
    )
    resolution = max(tolerance - mesh_to_source, source_cell)
    leaf_floor = resolution * _SIGN_COVER_LEAF_FRACTION
    # A triangle is the hull of its corners, so this decides it exactly.
    if np.any(triangles <= domain[0]) or np.any(triangles >= domain[1]):
        return outcome(
            "unresolved", "The target boundary reaches the discovery domain boundary."
        )
    piece_rows = np.arange(triangles.shape[0], dtype=np.int64)
    piece_parameters = np.repeat(
        _SIGN_COVER_WHOLE_PIECE[None], triangles.shape[0], axis=0
    )
    piece_depths = np.zeros(triangles.shape[0], dtype=np.int64)
    piece_lower, piece_upper = _triangle_piece_boxes(
        triangles, piece_rows, piece_parameters
    )
    bounds = surface.volume.bounds
    boxes = np.asarray(cover.boxes, dtype=np.float64)
    lower, upper = boxes[:, 0].copy(), boxes[:, 1].copy()
    signs = np.where(
        np.asarray(cover.value_lower) > 0.0,
        1,
        np.where(np.asarray(cover.value_upper) < 0.0, -1, 0),
    ).astype(np.int8)
    far_lower: list[np.ndarray] = []
    far_upper: list[np.ndarray] = []
    far_signs: list[np.ndarray] = []
    # Settled band leaves of one strict sign: opposite-sign evidence only.
    signed_band_lower: list[np.ndarray] = []
    signed_band_upper: list[np.ndarray] = []
    signed_band_signs: list[np.ndarray] = []
    # Possible-zero leaves off the band: bounded by root witnesses.
    possible_lower: list[np.ndarray] = []
    possible_upper: list[np.ndarray] = []
    extent_upper = 0.0
    band_count = 0
    while lower.shape[0]:
        # Pieces touching a narrower leaf are halved first, so a leaf touches a
        # piece box only near the target boundary at its own scale; pieces
        # thus follow the band instead of tiling every facet at its finest.
        leaf_bvh = prepare_bvh(lower, upper, dtype=np.float64)
        leaf_widths = _distance_upper(lower, upper, lower, upper)
        while True:
            piece_bvh = prepare_bvh(piece_lower, piece_upper, dtype=np.float64)
            widths = _distance_upper(piece_lower, piece_upper, piece_lower, piece_upper)
            refine = np.zeros(piece_rows.shape[0], dtype=np.bool_)
            for pieces, rows in bvh_overlap_pair_blocks(
                piece_bvh, leaf_bvh, include_touching=True
            ):
                refine[pieces[widths[pieces] > leaf_widths[rows]]] = True
            refine &= piece_depths < _SIGN_COVER_PIECE_DEPTH
            if not np.any(refine):
                break
            rows, parameters, depths = _split_triangle_pieces(
                piece_rows[refine], piece_parameters[refine], piece_depths[refine]
            )
            child_piece_lower, child_piece_upper = _triangle_piece_boxes(
                triangles, rows, parameters
            )
            kept = ~refine
            piece_rows = np.concatenate((piece_rows[kept], rows))
            piece_parameters = np.concatenate((piece_parameters[kept], parameters))
            piece_depths = np.concatenate((piece_depths[kept], depths))
            piece_lower = np.concatenate((piece_lower[kept], child_piece_lower))
            piece_upper = np.concatenate((piece_upper[kept], child_piece_upper))
        del leaf_bvh
        # Leaves that may hold a target boundary point form the band.
        band = _touching_rows(piece_bvh, lower, upper)
        extent = np.zeros(lower.shape[0], dtype=np.float64)
        if np.any(band):
            extent[band] = _box_witness_distance_upper(
                piece_bvh,
                piece_lower,
                piece_upper,
                lower[band],
                upper[band],
                resolution,
            )
        middle = 0.5 * lower + 0.5 * upper
        # Halving a leaf no wider than the leaf floor cannot bring it much
        # nearer the target boundary; its proved extent then stands.
        splittable = np.all((lower < middle) & (middle < upper), axis=1) & (
            leaf_widths > leaf_floor
        )
        split = band & (extent > resolution) & splittable
        settled = band & ~split
        # Off the band, a leaf that may hold a zero stands as it is: its
        # distance to the zero set is bounded by root witnesses, not by
        # its distance to the target.
        possible = ~band & (signs == 0)
        standing = settled | possible
        if np.any(standing) and (
            np.any(lower[standing] <= domain[0]) or np.any(upper[standing] >= domain[1])
        ):
            return outcome(
                "unresolved",
                "The target boundary band or a possible-zero leaf reaches the "
                "discovery domain boundary.",
            )
        if np.any(settled):
            extent_upper = max(extent_upper, float(np.max(extent[settled])))
            band_count += int(np.count_nonzero(settled))
            signed = settled & (signs != 0)
            signed_band_lower.append(lower[signed])
            signed_band_upper.append(upper[signed])
            signed_band_signs.append(signs[signed])
        band_count += int(np.count_nonzero(possible))
        possible_lower.append(lower[possible])
        possible_upper.append(upper[possible])
        far = ~band & (signs != 0)
        far_lower.append(lower[far])
        far_upper.append(upper[far])
        far_signs.append(signs[far])
        lower, upper = _box_octants(lower[split], upper[split], middle[split])
        signs = np.tile(signs[split], 8)
        undecided = np.flatnonzero(signs == 0)
        if undecided.shape[0]:
            value_lower, value_upper = _box_value_bounds(
                bounds, lower[undecided], upper[undecided]
            )
            signs[undecided] = np.where(
                value_lower > 0.0, 1, np.where(value_upper < 0.0, -1, 0)
            )
    region_lower = np.concatenate(far_lower)
    region_upper = np.concatenate(far_upper)
    region_signs = np.concatenate(far_signs)
    far_count = region_lower.shape[0]
    if far_count == 0:
        return outcome(
            "unresolved", "No zero-free leaf lies away from the target boundary."
        )
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    region_bvh = prepare_bvh(region_lower, region_upper, dtype=np.float64)
    first_rows: list[np.ndarray] = []
    second_rows: list[np.ndarray] = []
    for first, second in bvh_overlap_pair_blocks(
        region_bvh, region_bvh, include_touching=True
    ):
        kept = first < second
        first, second = first[kept], second[kept]
        if np.any(region_signs[first] != region_signs[second]):
            return outcome(
                "unresolved",
                "Touching zero-free leaves have opposite field signs; the field is "
                "not continuous there.",
            )
        first_rows.append(first.astype(np.int64))
        second_rows.append(second.astype(np.int64))
    rows = np.concatenate(first_rows) if first_rows else np.empty(0, dtype=np.int64)
    columns = np.concatenate(second_rows) if second_rows else np.empty(0, dtype=np.int64)
    component_count, labels = connected_components(
        coo_array(
            (np.ones(rows.shape[0], dtype=np.int8), (rows, columns)),
            shape=(far_count, far_count),
        ),
        directed=False,
    )
    component_count = int(component_count)
    structure = array_tree_fingerprint((region_lower, region_upper))
    counts = {
        "extent": extent_upper,
        "band": band_count,
        "far": far_count,
        "components": component_count,
    }
    witness_points = np.asarray(surface.boundary_witnesses, dtype=np.float64).reshape(
        (-1, 3)
    )
    witness_errors = np.asarray(surface.boundary_errors, dtype=np.float64).reshape((-1,))
    witness_bvh = None
    witness_lower = witness_upper = np.empty((0, 3), dtype=np.float64)
    if (
        witness_points.shape[0] > 0
        and witness_errors.shape == (witness_points.shape[0],)
        and bool(np.all(np.isfinite(witness_points)))
        and bool(np.all(np.isfinite(witness_errors)))
        and not bool(np.any(witness_errors < 0.0))
    ):
        # Every retained root witness box encloses a zero of the field.
        witness_lower = np.nextafter(witness_points - witness_errors[:, None], -np.inf)
        witness_upper = np.nextafter(witness_points + witness_errors[:, None], np.inf)
        witness_bvh = prepare_bvh(witness_lower, witness_upper, dtype=np.float64)
    zero_lower = np.concatenate(possible_lower)
    zero_upper = np.concatenate(possible_upper)
    if zero_lower.shape[0]:
        if witness_bvh is None:
            return outcome(
                "unresolved",
                "A possible-zero leaf needs finite retained root witnesses of the "
                "source.",
                **counts,
            )
        counts["possible"] = float(
            np.max(
                _box_witness_distance_upper(
                    witness_bvh,
                    witness_lower,
                    witness_upper,
                    zero_lower,
                    zero_upper,
                    resolution,
                )
            )
        )
    component_signs = np.zeros(component_count, dtype=np.int8)
    component_signs[labels] = region_signs
    exterior = np.zeros(component_count, dtype=np.bool_)
    exterior[
        labels[
            np.any(region_lower <= domain[0], axis=1)
            | np.any(region_upper >= domain[1], axis=1)
        ]
    ] = True
    if np.any(exterior & (component_signs < 0)):
        return outcome(
            "unresolved",
            "The source region reaches the discovery domain boundary.",
            **counts,
        )
    corners = np.unique(cells.reshape((-1, 3)), axis=0)
    centroid_lower = 0.25 * np.nextafter(
        np.nextafter(cells[:, 0] + cells[:, 1], -np.inf)
        + np.nextafter(cells[:, 2] + cells[:, 3], -np.inf),
        -np.inf,
    )
    centroid_upper = 0.25 * np.nextafter(
        np.nextafter(cells[:, 0] + cells[:, 1], np.inf)
        + np.nextafter(cells[:, 2] + cells[:, 3], np.inf),
        np.inf,
    )
    member_lower = np.concatenate((corners, centroid_lower))
    member_upper = np.concatenate((corners, centroid_upper))
    inside = np.zeros(component_count, dtype=np.bool_)
    for leaves, points in bvh_overlap_pair_blocks(
        region_bvh,
        prepare_bvh(member_lower, member_upper, dtype=np.float64),
        include_touching=True,
    ):
        contained = np.all(region_lower[leaves] <= member_lower[points], axis=1) & np.all(
            member_upper[points] <= region_upper[leaves], axis=1
        )
        inside[labels[leaves[contained]]] = True
    outside = exterior & ~inside
    order = np.argsort(labels, kind="stable")
    starts = np.searchsorted(labels[order], np.arange(component_count))
    stops = np.append(starts[1:], far_count)
    volumes = np.prod(region_upper - region_lower, axis=1)
    for component in np.flatnonzero(~inside & ~outside).tolist():
        rows_of = order[starts[component] : stops[component]]
        largest = int(rows_of[int(np.argmax(volumes[rows_of]))])
        center = 0.5 * region_lower[largest] + 0.5 * region_upper[largest]
        decided = _point_in_tetrahedra(center, cells)
        if decided is None:
            return outcome("unresolved", "A target tetrahedron is degenerate.", **counts)
        inside[component] = decided
        outside[component] = not decided
    # A disagreeing component is absorbed into the band when every point of it
    # is proved within the tolerance of the zero set: each of its leaves has
    # one strict sign, and every segment to a point of the opposite sign meets
    # the zero set, so its directed distance to the nearest leaf of the
    # opposite sign, or its farthest distance to the nearest root witness box,
    # bounds its distance to the zero set. A leaf of one sign is halved while
    # its bound exceeds the tolerance and it is wider than the leaf floor.
    disagree = ((inside & (component_signs > 0)) | (outside & (component_signs < 0))) & ~(
        inside & exterior
    )
    absorbed = 0.0
    farther = 0
    if np.any(disagree):
        evidence_lower = np.concatenate((region_lower, *signed_band_lower))
        evidence_upper = np.concatenate((region_upper, *signed_band_upper))
        evidence_signs = np.concatenate((region_signs, *signed_band_signs))
        for sign in (1, -1):
            members = np.flatnonzero(disagree[labels] & (region_signs == sign))
            if not members.shape[0]:
                continue
            opposite = np.flatnonzero(evidence_signs == -sign)
            if not opposite.shape[0] and witness_bvh is None:
                absorbed, farther = math.inf, sign
                break
            opposite_lower = evidence_lower[opposite]
            opposite_upper = evidence_upper[opposite]
            opposite_bvh = (
                prepare_bvh(opposite_lower, opposite_upper, dtype=np.float64)
                if opposite.shape[0]
                else None
            )
            member_lower, member_upper = region_lower[members], region_upper[members]
            while member_lower.shape[0]:
                nearest = np.full(member_lower.shape[0], np.inf, dtype=np.float64)
                if opposite_bvh is not None:
                    nearest = _box_witness_distance_upper(
                        opposite_bvh,
                        opposite_lower,
                        opposite_upper,
                        member_lower,
                        member_upper,
                        resolution,
                        directed=True,
                    )
                if witness_bvh is not None:
                    nearest = np.minimum(
                        nearest,
                        _box_witness_distance_upper(
                            witness_bvh,
                            witness_lower,
                            witness_upper,
                            member_lower,
                            member_upper,
                            resolution,
                        ),
                    )
                member_middle = 0.5 * member_lower + 0.5 * member_upper
                split = (
                    (nearest > tolerance)
                    & np.all(
                        (member_lower < member_middle) & (member_middle < member_upper),
                        axis=1,
                    )
                    & (
                        _distance_upper(
                            member_lower, member_upper, member_lower, member_upper
                        )
                        > leaf_floor
                    )
                )
                if np.any(~split):
                    absorbed = max(absorbed, float(np.max(nearest[~split])))
                if absorbed > tolerance:
                    farther = sign
                    break
                member_lower, member_upper = _box_octants(
                    member_lower[split], member_upper[split], member_middle[split]
                )
            if farther:
                break
    if farther > 0:
        return outcome(
            "violated",
            "The target region contains a zero-free leaf outside the source region "
            "farther than the tolerance from the zero set.",
            **counts,
        )
    if farther < 0:
        return outcome(
            "violated",
            "The target region misses a zero-free leaf inside the source region "
            "farther than the tolerance from the zero set.",
            **counts,
        )
    counts["absorbed"] = absorbed
    if np.any(inside & exterior):
        return outcome(
            "violated",
            "The target region reaches the unbounded exterior of the source.",
            **counts,
        )
    return outcome(
        "certified",
        "The target and source regions agree on every zero-free leaf beyond the "
        "target boundary band, except on components proved within the tolerance "
        "of the zero set.",
        **counts,
    )


def certify_adaptive_implicit_charts(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: AdaptiveImplicitSourceQuery,
    witness: SourceBoundaryChartWitness | ValidatedSourceFidelityWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    root_charts: AdaptiveImplicitRootChartMap | None = None,
    chart_parent: ImplicitChartPremise | None = None,
    validated_chart_parent: ValidatedImplicitChartParent | None = None,
    _handoff: _ImplicitChartHandoff | None = None,
) -> SourceFidelityCertificate:
    """Certify nonlinear P1/P2/P3 target maps against an adaptive implicit root cover.

    ``root_charts`` is a chart map the caller already prepared for exactly this
    mesh, geometry, source, witness and controls; it is checked against them
    and used instead of preparing the charts again.

    ``chart_parent`` offers a certified parent certificate for the same source
    and controls (see :mod:`._chart_restriction`). When its exact transition
    restricts every target row to a tiled parent row, the certificate inherits
    the parent's bounds and records the restriction evidence. Otherwise rows
    whose proof inputs equal a parent row's take its evidence by identity and
    only the other rows are proved; that certificate is the full proof's.
    """
    from ...geometry._source_fidelity import (
        _surface_target_chart_rows,
        _unresolved_fidelity,
        validate_source_fidelity_witness,
    )
    from ...geometry._source_fidelity_certificate import SourceFidelityCertificate

    chart_witness = validate_source_fidelity_witness(
        mesh, geometry, source, witness
    ).witness
    if not isinstance(chart_witness, SourceBoundaryChartWitness):
        raise TypeError("witness must be SourceBoundaryChartWitness.")
    witness = chart_witness
    if root_charts is not None and chart_parent is not None:
        raise ValueError("Prepared root charts and a chart parent are exclusive.")
    reuse: ValidatedImplicitChartParent | None = None
    if chart_parent is not None:
        if not isinstance(chart_parent, ImplicitChartPremise):
            raise TypeError("chart_parent must be ImplicitChartPremise or None.")
        if validated_chart_parent is None:
            validated_chart_parent = ValidatedImplicitChartParent(
                chart_parent.parent_mesh,
                chart_parent.parent_geometry,
                source,
                chart_parent.parent_certificate,
            )
        parent = chart_parent.certified_parent(
            source, tolerance, maximum_normal_deviation, validated=validated_chart_parent
        )
        if parent is not None:
            restriction = certify_implicit_chart_restriction(
                mesh, geometry, witness, parent, chart_parent
            )
            if restriction is not None and not bool(np.all(restriction.identity_rows)):
                return _restricted_certificate(
                    mesh, geometry, source, witness, parent, chart_parent, restriction
                )
            reuse = validated_chart_parent
    if root_charts is not None:
        root_charts.require_request(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
        root_map = root_charts
    else:
        try:
            target_rows, _, _ = _surface_target_chart_rows(
                mesh, geometry, None, witness, full_source=False
            )
            root_map = _prepare_root_charts(
                mesh,
                geometry,
                source,
                witness,
                frame_id=None,
                tolerance=tolerance,
                maximum_normal_deviation=maximum_normal_deviation,
                target_rows=target_rows,
                reuse=reuse,
            )
        except (ArithmeticError, IndexError, TypeError, ValueError) as error:
            return _unresolved_fidelity(
                mesh,
                geometry,
                source,
                tolerance=tolerance,
                maximum_normal_deviation=maximum_normal_deviation,
                witness=witness,
                coverage=None,
                findings=(
                    MeshCertificateFinding(
                        "implicit_root_chart",
                        "unresolved",
                        "mesh",
                        detail=f"Source-owned implicit target-to-root chart is unresolved: {error}",
                    ),
                ),
            )
    if _handoff is not None and root_charts is None:
        _handoff.offer(
            root_map,
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    findings: list[MeshCertificateFinding] = []
    for evidence in root_map.chart_evidence:
        if evidence.status != "certified":
            findings.append(
                MeshCertificateFinding(
                    "implicit_root_chart",
                    "unresolved",
                    "cell",
                    (evidence.target_cell_global_id,),
                    detail=evidence.detail,
                )
            )
        if evidence.target_to_root_lower_bound > tolerance:
            findings.append(
                MeshCertificateFinding(
                    "source_fidelity_tolerance",
                    "violated",
                    "cell",
                    (evidence.target_cell_global_id,),
                    detail="Continuous target-to-root lower bound exceeds the tolerance.",
                )
            )
        elif evidence.target_to_root_bound > tolerance:
            findings.append(
                MeshCertificateFinding(
                    "source_fidelity_tolerance",
                    "unresolved",
                    "cell",
                    (evidence.target_cell_global_id,),
                    detail="Continuous target-to-root upper bound exceeds the tolerance.",
                )
            )
        if maximum_normal_deviation is not None and maximum_normal_deviation < math.pi:
            normal_status = (
                "violated"
                if evidence.source_normal_deviation_bounds[0] > maximum_normal_deviation
                else "unresolved"
            )
            if evidence.source_normal_deviation_bounds[1] > maximum_normal_deviation:
                findings.append(
                    MeshCertificateFinding(
                        "normal_deviation_limit",
                        normal_status,
                        "cell",
                        (evidence.target_cell_global_id,),
                        detail=(
                            "Continuous implicit source-normal angle bound exceeds "
                            "the normal-deviation limit."
                        ),
                    )
                )
    adaptive, _ = _source_authority(source)
    if tolerance <= 0.0:
        return _unresolved_fidelity(
            mesh,
            geometry,
            source,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            witness=witness,
            coverage=None,
            findings=tuple(
                findings
                + [
                    MeshCertificateFinding(
                        "implicit_source_cover",
                        "unresolved",
                        "source_facet",
                        detail="A positive fidelity tolerance is required to construct a finite implicit source cover.",
                    )
                ]
            ),
        )
    cover = adaptive.surface.cover
    if (
        cover is None
        or not cover.complete
        or not cover.certified
        or not any(
            np.any(
                (cover.value_lower[start : start + _REVERSE_COVER_ROUND] <= 0.0)
                & (cover.value_upper[start : start + _REVERSE_COVER_ROUND] >= 0.0)
            )
            for start in range(0, len(cover.boxes), _REVERSE_COVER_ROUND)
        )
    ):
        return _unresolved_fidelity(
            mesh,
            geometry,
            source,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            witness=witness,
            coverage=None,
            findings=tuple(
                findings
                + [
                    MeshCertificateFinding(
                        "implicit_source_cover",
                        "unresolved",
                        "source_facet",
                        detail="The current adaptive source root cover is incomplete.",
                    )
                ]
            ),
        )
    source_to_mesh_lower, source_to_mesh_upper = _source_to_mesh_bounds(
        adaptive.surface,
        _face_maps(tuple(face.face_enclosure for face in root_map._faces)),
        float(tolerance),
    )
    per_face = np.asarray(
        [
            (
                item.target_to_root_lower_bound,
                max(item.target_to_root_bound, source_to_mesh_upper),
            )
            for item in root_map.chart_evidence
        ],
        dtype=np.float64,
    )
    normal_bounds = np.asarray(
        [item.source_normal_deviation_bounds[1] for item in root_map.chart_evidence],
        dtype=np.float64,
    )
    if source_to_mesh_lower > tolerance:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "violated",
                "source_sample",
                detail="A certified adaptive source root is farther than the requested tolerance from every target chart.",
            )
        )
    elif source_to_mesh_upper > tolerance:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "unresolved",
                "source_sample",
                detail="The local adaptive source cover does not yet prove the reverse source-to-target tolerance.",
            )
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    forward_lower = max(
        (
            Fraction.from_float(float(item.target_to_root_lower_bound))
            for item in root_map.chart_evidence
        ),
        default=Fraction(0),
    )
    forward_upper = max(
        (
            Fraction.from_float(float(item.target_to_root_bound))
            for item in root_map.chart_evidence
        ),
        default=Fraction(0),
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        per_face,
        # Distances are nonnegative: rounding a zero lower bound down stays at 0.
        max(0.0, math.nextafter(float(forward_lower), -math.inf)),
        math.nextafter(float(forward_upper), math.inf),
        max(0.0, math.nextafter(float(source_to_mesh_lower), -math.inf)),
        math.nextafter(float(source_to_mesh_upper), math.inf),
        normal_bounds,
        max(
            (item.source_normal_deviation_bounds[0] for item in root_map.chart_evidence),
            default=0.0,
        ),
        tuple(int(value) for value in witness.entity_global_ids),
        tuple(0 for _ in witness.entity_global_ids),
        witness.occurrence_paths,
        witness,
        None,
        tuple(findings),
        chart_rows=root_map.chart_rows,
    )


def _restricted_certificate(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: AdaptiveImplicitSourceQuery,
    witness: SourceBoundaryChartWitness,
    parent: SourceFidelityCertificate,
    premise: ImplicitChartPremise,
    restriction: ImplicitChartRestriction,
    /,
) -> SourceFidelityCertificate:
    """The target certificate the chart-restriction theorem inherits from ``parent``.

    Per row: the parent row's upper bounds; its lower bound only where the row
    is the whole parent row. Directed and normal bounds: the parent's, since
    the tiled target image and its lifts are the parent's.
    """
    from ...geometry._source_fidelity_certificate import SourceFidelityCertificate

    rows = restriction.parent_rows
    parent_bounds = np.asarray(parent.deviation_bounds, dtype=np.float64)
    parent_normals = np.asarray(parent.normal_deviation_bounds, dtype=np.float64)
    per_face = np.stack(
        (
            np.where(restriction.identity_rows, parent_bounds[rows, 0], 0.0),
            parent_bounds[rows, 1],
        ),
        axis=1,
    )
    return SourceFidelityCertificate._from_computed(
        MeshCertificateBinding(
            mesh,
            geometry,
            "mapped",
            source=source,
            source_id=source.source_id,
            source_revision=source.source_revision,
        ),
        source,
        parent.tolerance,
        parent.maximum_normal_deviation,
        per_face,
        parent.mesh_to_source_lower,
        parent.mesh_to_source_upper,
        parent.source_to_mesh_lower,
        parent.source_to_mesh_upper,
        parent_normals[rows],
        parent.maximum_normal_deviation_lower,
        tuple(int(value) for value in witness.entity_global_ids),
        tuple(0 for _ in witness.entity_global_ids),
        witness.occurrence_paths,
        witness,
        None,
        (),
        chart_restriction=restriction.evidence,
        chart_premise=premise,
    )


@final
class _AdaptiveImplicitProjectionResult(StrictModule, NonTrainableState):
    """Conservative globally scoped result; candidates never imply uniqueness."""

    source_id: str
    source_revision: str
    surface_entity_id: str = eqx.field(static=True)
    frame_id: str
    queries: ArrayLike
    points: ArrayLike
    parameters: ArrayLike
    residuals: ArrayLike
    distance_lower_bounds: ArrayLike
    status: ArrayLike
    normals: ArrayLike
    tangents: ArrayLike
    occurrence_paths: tuple[tuple[str, ...], ...]
    candidate_root_rows: np.ndarray
    reasons: tuple[str, ...]

    def __init__(
        self,
        source_id: str,
        source_revision: str,
        frame_id: str,
        queries: np.ndarray,
        points: np.ndarray,
        residuals: np.ndarray,
        lower: np.ndarray,
        candidate_rows: np.ndarray,
        reasons: tuple[str, ...],
        /,
    ) -> None:
        source_id_ = str(source_id)
        source_revision_ = str(source_revision)
        surface_entity_id_ = source_entity_id(
            source_id_,
            source_revision_,
            "implicit-surface",
            "zero-set",
        )
        frame_id_ = canonical_identifier(frame_id, "frame_id")
        queries_ = np.asarray(queries, dtype=np.float64)
        points_ = np.asarray(points, dtype=np.float64)
        parameters_ = np.full((queries_.shape[0], 0), np.nan, dtype=np.float64)
        residuals_ = np.asarray(residuals, dtype=np.float64).reshape((-1,))
        lower_ = np.asarray(lower, dtype=np.float64).reshape((-1,))
        status_ = np.full(
            (queries_.shape[0],),
            int(SourceProjectionStatus.UNRESOLVED),
            dtype=np.int8,
        )
        normals_ = np.full((queries_.shape[0], 3), np.nan, dtype=np.float64)
        tangents_ = np.full((queries_.shape[0], 2, 3), np.nan, dtype=np.float64)
        occurrence_paths_ = tuple(() for _ in range(queries_.shape[0]))
        candidate_rows_ = np.asarray(candidate_rows, dtype=np.int64).reshape((-1,))
        reasons_ = tuple(reasons)
        if (
            queries_.ndim != 2
            or queries_.shape[1] != 3
            or points_.shape != queries_.shape
            or residuals_.shape != (queries_.shape[0],)
            or lower_.shape != residuals_.shape
            or candidate_rows_.shape != residuals_.shape
            or len(reasons_) != residuals_.size
        ):
            raise ValueError("Adaptive implicit projection evidence rows must align.")
        for array in (
            queries_,
            points_,
            parameters_,
            residuals_,
            lower_,
            status_,
            normals_,
            tangents_,
            candidate_rows_,
        ):
            array.setflags(write=False)
        self.source_id = source_id_
        self.source_revision = source_revision_
        self.surface_entity_id = surface_entity_id_
        self.frame_id = frame_id_
        self.queries = queries_
        self.points = points_
        self.parameters = parameters_
        self.residuals = residuals_
        self.distance_lower_bounds = lower_
        self.status = status_
        self.normals = normals_
        self.tangents = tangents_
        self.occurrence_paths = occurrence_paths_
        self.candidate_root_rows = candidate_rows_
        self.reasons = reasons_

    def entity_ids(self, /) -> tuple[str, ...]:
        """Return the canonical source entity even when its closest point is unresolved."""
        return tuple(
            self.surface_entity_id for _ in range(np.asarray(self.queries).shape[0])
        )


def project_adaptive_implicit_boundary(
    source: AdaptiveImplicitBoundarySource,
    points: ConvertibleToArray,
    /,
    *,
    frame_id: str,
    entity_ids: tuple[str, ...] | None = None,
    occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
) -> _AdaptiveImplicitProjectionResult:
    """Return conservative global bounds without converting a root anchor to a closest-point proof."""
    source.require_current()
    frame = canonical_identifier(frame_id, "frame_id")
    queries = np.asarray(points, dtype=np.float64)
    if queries.ndim != 2 or queries.shape[1] != 3 or not np.all(np.isfinite(queries)):
        raise ValueError("points must be finite with shape (N, 3).")
    surface_entity_id = source_entity_id(
        source.source_id,
        source.source_revision,
        "implicit-surface",
        "zero-set",
    )
    if entity_ids is not None and (
        len(entity_ids) != queries.shape[0]
        or any(value != surface_entity_id for value in entity_ids)
    ):
        raise ValueError(
            "Adaptive implicit projection scope must name its canonical zero-set entity."
        )
    if occurrence_paths is not None and (
        len(occurrence_paths) != queries.shape[0]
        or any(tuple(path) for path in occurrence_paths)
    ):
        raise ValueError(
            "Adaptive implicit sources have a definition-only empty occurrence path."
        )
    distance = source.boundary_distance(queries)
    roots = np.asarray(source.surface.boundary_witnesses, dtype=np.float64)
    root_errors = np.asarray(source.surface.boundary_errors, dtype=np.float64)
    lower = np.asarray(distance.lower, dtype=np.float64)
    if roots.shape[0] == 0:
        candidate_points = np.full_like(queries, np.nan)
        candidate_rows = np.full((queries.shape[0],), -1, dtype=np.int64)
        upper = np.full((queries.shape[0],), np.inf, dtype=np.float64)
    else:
        delta = np.nextafter(np.abs(queries[:, None, :] - roots[None, :, :]), np.inf)
        squared = np.nextafter(delta * delta, np.inf)
        sum_upper = np.nextafter(np.sum(squared, axis=2), np.inf)
        distance_upper = np.nextafter(np.sqrt(sum_upper), np.inf)
        candidate_upper = np.nextafter(distance_upper + root_errors[None, :], np.inf)
        candidate_rows = np.argmin(candidate_upper, axis=1).astype(np.int64)
        candidate_points = np.array(roots[candidate_rows], copy=True)
        upper = candidate_upper[np.arange(queries.shape[0]), candidate_rows]
    reason = (
        "A globally closest implicit projection is unresolved: complete possible-zero boxes and root anchors bound distance, but do not isolate the unique global minimizer."
        if distance.semantics == "certified"
        else "A globally closest implicit projection is unresolved because the source has no complete certified possible-zero cover."
    )
    reasons = tuple(reason for _ in range(queries.shape[0]))
    return _AdaptiveImplicitProjectionResult(
        source.source_id,
        source.source_revision,
        frame,
        queries,
        candidate_points,
        upper,
        lower,
        candidate_rows,
        reasons,
    )


__all__ = [
    "AdaptiveImplicitRootChartMap",
    "ImplicitRootChartEvidence",
    "ImplicitRootChartPoint",
    "prepare_adaptive_implicit_root_charts",
    "certify_adaptive_implicit_charts",
    "project_adaptive_implicit_boundary",
]
