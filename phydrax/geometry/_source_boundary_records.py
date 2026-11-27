#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Immutable source-boundary query results and continuous chart covers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from itertools import groupby
from math import gcd, isfinite
from typing import final, Literal, Protocol, runtime_checkable, TYPE_CHECKING

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike

from .._fingerprint import (
    array_tree_fingerprint,
    canonical_fingerprint,
    numeric_array_fingerprint,
    rational_chart_bank_fingerprint,
)
from .._live_proofs import live_content_fingerprint, LiveProofLedger
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier
from ..typing import ConvertibleToArray, Dim, HostFloat64, parse, Scope
from ._embedding_state import MeshCertificateFinding


if TYPE_CHECKING:
    from ..discretization._cell_geometry import CellGeometrySpec
    from ..discretization._cell_mesh import CellMesh
    from ..meshing._association import GeometryAssociation
    from ..meshing._plc_source import PiecewiseLinearComplex
    from ._meshing_domain import MeshingDomain
    from ._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from .reconstruction._envelope import (
        SurfaceEnvelopeMode,
        SurfaceEnvelopeReproduction,
    )


type SourceBoundSemantics = Literal["certified", "sampled"]


class SourceProjectionStatus(IntEnum):
    """UNIQUE and SEAM are resolved; every other outcome is non-resolved evidence."""

    UNIQUE = 0
    SEAM = 1
    AMBIGUOUS = 2
    FAILED = 3
    UNRESOLVED = 4
    NON_ISOLATED = 5
    SINGULAR = 6


class _SourcePointDim(Dim):
    """Queries or representatives of one source boundary."""


class _SourceChartCornerDim(Dim, minimum=3):
    """Three vertices of one affine chart simplex."""


class SourceAmbientDim(Dim, minimum=1):
    """Physical coordinate dimension of a source query."""


class SourceBoundaryCellDim(Dim, minimum=1):
    """Global cells carrying oriented source-boundary sides."""


class SourceBoundarySideDim(Dim, minimum=3):
    """Oriented local sides of a triangle."""


class SourceBoundaryOccurrenceDim(Dim, minimum=3):
    """Loop, use ordinal, and authored traversal orientation."""


@final
class SourceBoundaryDistance(StrictModule, NonTrainableState):
    """Lower and upper Euclidean-distance bounds in query-point order."""

    __strict_contract__ = True

    lower: HostFloat64[_SourcePointDim]
    upper: HostFloat64[_SourcePointDim]
    semantics: SourceBoundSemantics

    def __init__(
        self,
        lower: ConvertibleToArray,
        upper: ConvertibleToArray,
        semantics: SourceBoundSemantics,
        /,
    ) -> None:
        scope = Scope()
        low = parse(
            np.asarray(lower, dtype=np.float64),
            HostFloat64[_SourcePointDim],
            "lower",
            scope=scope,
        )
        high = parse(
            np.asarray(upper, dtype=np.float64),
            HostFloat64[_SourcePointDim],
            "upper",
            scope=scope,
        )
        if np.any(np.isnan(low)) or np.any(np.isnan(high)) or np.any(low > high):
            raise ValueError(
                "SourceBoundaryDistance requires non-NaN lower <= upper bounds."
            )
        low_ = np.array(low, copy=True)
        high_ = np.array(high, copy=True)
        low_.setflags(write=False)
        high_.setflags(write=False)
        self.lower = low_
        self.upper = high_
        self.semantics = parse(semantics, SourceBoundSemantics, "semantics")


# Private producer-to-record ownership transfer; public inputs are always copied.
_SOURCE_BOUNDARY_SAMPLES_OWNERSHIP = object()
_SOURCE_BOUNDARY_SAMPLE_BATCH = 16384


@final
class SourceBoundarySamples(StrictModule, NonTrainableState):
    """Source representatives with point-error and continuous cover radii."""

    __strict_contract__ = True

    points: HostFloat64[_SourcePointDim, SourceAmbientDim]
    covering_radius: HostFloat64[_SourcePointDim]
    point_error: HostFloat64[_SourcePointDim]
    semantics: SourceBoundSemantics
    complete: bool

    def __init__(
        self,
        points: ConvertibleToArray,
        covering_radius: ConvertibleToArray,
        point_error: ConvertibleToArray,
        semantics: SourceBoundSemantics,
        /,
        *,
        complete: bool,
        _ownership: object = None,
    ) -> None:
        owned = _ownership is _SOURCE_BOUNDARY_SAMPLES_OWNERSHIP
        if owned:
            for array, rank in ((points, 2), (covering_radius, 1), (point_error, 1)):
                if (
                    not isinstance(array, np.ndarray)
                    or array.dtype != np.dtype(np.float64)
                    or array.ndim != rank
                    or not array.flags.owndata
                    or not array.flags.c_contiguous
                    or array.flags.writeable
                ):
                    raise ValueError(
                        "Owned source boundary sample buffers must be sealed, "
                        "owning, C-contiguous float64 arrays of the required rank."
                    )
        scope = Scope()
        values = parse(
            np.asarray(points, dtype=np.float64),
            HostFloat64[_SourcePointDim, SourceAmbientDim],
            "points",
            scope=scope,
        )
        radius = parse(
            np.asarray(covering_radius, dtype=np.float64),
            HostFloat64[_SourcePointDim],
            "covering_radius",
            scope=scope,
        )
        error = parse(
            np.asarray(point_error, dtype=np.float64),
            HostFloat64[_SourcePointDim],
            "point_error",
            scope=scope,
        )
        if not isinstance(complete, (bool, np.bool_)):
            raise ValueError(
                "SourceBoundarySamples requires finite points and nonnegative radii/errors."
            )
        for start in range(0, len(values), _SOURCE_BOUNDARY_SAMPLE_BATCH):
            stop = min(start + _SOURCE_BOUNDARY_SAMPLE_BATCH, len(values))
            if (
                not np.all(np.isfinite(values[start:stop]))
                or np.any(~(radius[start:stop] >= 0.0))
                or np.any(~(error[start:stop] >= 0.0))
            ):
                raise ValueError(
                    "SourceBoundarySamples requires finite points and nonnegative radii/errors."
                )
        if owned:
            points_, radius_, error_ = values, radius, error
        else:
            points_ = np.array(values, copy=True)
            radius_ = np.array(radius, copy=True)
            error_ = np.array(error, copy=True)
            for array in (points_, radius_, error_):
                array.setflags(write=False)
        self.points = points_
        self.covering_radius = radius_
        self.point_error = error_
        self.semantics = parse(semantics, SourceBoundSemantics, "semantics")
        self.complete = bool(complete)


@final
class SourceBoundaryChartCover(StrictModule, NonTrainableState):
    """Independent continuous source cover by affine physical chart triangles."""

    __strict_contract__ = True

    simplices: HostFloat64[_SourcePointDim, _SourceChartCornerDim, SourceAmbientDim]
    deviation_bounds: HostFloat64[_SourcePointDim]
    semantics: SourceBoundSemantics
    complete: bool
    source_id: str
    source_revision: str
    findings: tuple[MeshCertificateFinding, ...]
    restriction_ids: tuple[str, ...]
    cover_id: str

    def __init__(
        self,
        simplices: ConvertibleToArray,
        deviation_bounds: ConvertibleToArray,
        semantics: SourceBoundSemantics,
        complete: bool,
        source_id: str,
        source_revision: str,
        /,
        *,
        findings: tuple[MeshCertificateFinding, ...] = (),
        restriction_ids: tuple[str, ...] = (),
    ) -> None:
        scope = Scope()
        values = parse(
            np.asarray(simplices, dtype=np.float64),
            HostFloat64[_SourcePointDim, _SourceChartCornerDim, SourceAmbientDim],
            "simplices",
            scope=scope,
        )
        bounds = parse(
            np.asarray(deviation_bounds, dtype=np.float64),
            HostFloat64[_SourcePointDim],
            "deviation_bounds",
            scope=scope,
        )
        if values.shape[1] != 3:
            raise ValueError("SourceBoundaryChartCover.simplices must contain triangles.")
        if not np.all(np.isfinite(values)) or np.any(~(bounds >= 0.0)):
            raise ValueError(
                "SourceBoundaryChartCover requires finite charts and nonnegative bounds."
            )
        if not isinstance(complete, (bool, np.bool_)):
            raise TypeError("SourceBoundaryChartCover.complete must be boolean.")
        if not all(isinstance(finding, MeshCertificateFinding) for finding in findings):
            raise TypeError(
                "SourceBoundaryChartCover.findings must contain certificate findings."
            )
        source = canonical_identifier(source_id, "source_id")
        revision = canonical_identifier(source_revision, "source_revision")
        restrictions = tuple(
            canonical_identifier(value, "restriction_id") for value in restriction_ids
        )
        if len(set(restrictions)) != len(restrictions):
            raise ValueError("SourceBoundaryChartCover.restriction_ids must be unique.")
        simplices_ = np.array(values, copy=True)
        bounds_ = np.array(bounds, copy=True)
        simplices_.setflags(write=False)
        bounds_.setflags(write=False)
        self.simplices = simplices_
        self.deviation_bounds = bounds_
        self.semantics = parse(semantics, SourceBoundSemantics, "semantics")
        self.complete = bool(complete)
        self.source_id = source
        self.source_revision = revision
        self.findings = tuple(findings)
        self.restriction_ids = restrictions
        self.cover_id = self._exact_identity()

    def _exact_identity(self) -> str:
        """Hash only exact content; simplices and their bounds are stored evidence.

        The simplex corners are decided points and the bounds certified upper
        bounds, both rounded through platform arithmetic, so the identity binds
        their layout and the exact restriction rows they cover, not their bits.
        """
        return canonical_fingerprint(
            {
                "kind": "source-boundary-chart-cover",
                "source": self.source_id,
                "revision": self.source_revision,
                "simplices": self.simplices.shape[0],
                "semantics": self.semantics,
                "complete": self.complete,
                "findings": tuple(finding.finding_id for finding in self.findings),
                "restrictions": self.restriction_ids,
            }
        )

    def require_reproduced_by(self, fresh: SourceBoundaryChartCover, /) -> None:
        """Require ``fresh``, this cover's recomputation, to reproduce it exactly.

        Exact content must be equal field by field: source, semantics,
        completeness, findings, restriction rows and the simplex and bound
        layouts. Each stored deviation bound is a one-sided certified upper bound
        with no stored lower bound, so the sound check on the evidence itself is
        that every corner is finite and every bound nonnegative.
        """
        from ._source_fidelity_certificate import SourceFidelityReproofError

        if type(fresh) is not SourceBoundaryChartCover:
            raise TypeError("A cover reproof must be a SourceBoundaryChartCover.")
        if self.cover_id != self._exact_identity():
            raise SourceFidelityReproofError(
                "Stored source chart cover differs from its identity", bound="cover_id"
            )
        simplices = np.asarray(self.simplices, dtype=np.float64)
        bounds = np.asarray(self.deviation_bounds, dtype=np.float64)
        for name, stored, recomputed in (
            ("source_id", self.source_id, fresh.source_id),
            ("source_revision", self.source_revision, fresh.source_revision),
            ("semantics", self.semantics, fresh.semantics),
            ("complete", self.complete, fresh.complete),
            (
                "findings",
                tuple(finding.finding_id for finding in self.findings),
                tuple(finding.finding_id for finding in fresh.findings),
            ),
            ("restriction_ids", self.restriction_ids, fresh.restriction_ids),
            ("simplices", simplices.shape, np.shape(fresh.simplices)),
            ("deviation_bounds", bounds.shape, np.shape(fresh.deviation_bounds)),
        ):
            if stored != recomputed:
                raise SourceFidelityReproofError(
                    "Recomputed source chart cover has other exact content",
                    bound=f"cover.{name}",
                )
        if not np.all(np.isfinite(simplices)) or np.any(~(bounds >= 0.0)):
            raise SourceFidelityReproofError(
                "Stored source chart cover evidence is not a finite certified cover",
                bound="cover.deviation_bounds",
            )


type _RationalToken = tuple[int, int]
type SourceBoundaryRationalChartBank = tuple[tuple[tuple[_RationalToken, ...], ...], ...]


@dataclass(frozen=True, slots=True, order=True)
class SourceBoundaryImagePullback:
    """Exact target-face reference subset defined by a physical image polygon."""

    cell_global_id: int
    local_entity_index: int
    image_rational_tokens: tuple[tuple[_RationalToken, ...], ...]
    source_chart_id: str

    def __post_init__(self) -> None:
        if (
            type(self.cell_global_id) is not int
            or self.cell_global_id < 0
            or type(self.local_entity_index) is not int
            or self.local_entity_index < 0
        ):
            raise ValueError(
                "Image pullbacks require a nonnegative target cell and face."
            )
        if (
            not isinstance(self.image_rational_tokens, tuple)
            or len(self.image_rational_tokens) < 2
            or any(
                not isinstance(point, tuple) or len(point) != 3
                for point in self.image_rational_tokens
            )
        ):
            raise ValueError(
                "Image pullbacks require an exact physical 3D polygon or segment."
            )
        for point in self.image_rational_tokens:
            for token in point:
                if (
                    not isinstance(token, tuple)
                    or len(token) != 2
                    or type(token[0]) is not int
                    or type(token[1]) is not int
                    or token[1] <= 0
                    or gcd(token[0], token[1]) != 1
                ):
                    raise ValueError("Image pullbacks require canonical rational tokens.")
        if (
            canonical_identifier(self.source_chart_id, "source_chart_id")
            != self.source_chart_id
        ):
            raise ValueError("Image pullbacks require a canonical source chart identity.")


def rational_chart_tokens(
    values: Iterable[Iterable[Iterable[Fraction | int | np.integer]]],
    /,
) -> SourceBoundaryRationalChartBank:
    """Encode exact chart coordinates as reduced numerator/denominator pairs."""
    rows: list[tuple[tuple[_RationalToken, ...], ...]] = []
    distinct: dict[
        tuple[tuple[_RationalToken, ...], ...], tuple[tuple[_RationalToken, ...], ...]
    ] = {}
    for row in values:
        points: list[tuple[_RationalToken, ...]] = []
        for point in row:
            coordinates: list[_RationalToken] = []
            for value in point:
                if isinstance(value, (bool, np.bool_)) or not isinstance(
                    value, (Fraction, int, np.integer)
                ):
                    raise TypeError(
                        "Exact chart coordinates must be Fraction or integer values."
                    )
                exact = value if isinstance(value, Fraction) else Fraction(int(value))
                coordinates.append((exact.numerator, exact.denominator))
            points.append(tuple(coordinates))
        canonical_row = tuple(points)
        rows.append(distinct.setdefault(canonical_row, canonical_row))
    return tuple(rows)


def _validated_rational_chart_tokens(
    supplied: SourceBoundaryRationalChartBank | None,
    realization: np.ndarray,
    count: int,
    corners: int,
    dimension: int,
    name: str,
    /,
) -> SourceBoundaryRationalChartBank:
    if supplied is None:
        generated_rows: dict[
            tuple[tuple[_RationalToken, ...], ...],
            tuple[tuple[_RationalToken, ...], ...],
        ] = {}
        rows = (
            tuple(
                tuple(float(value).as_integer_ratio() for value in point) for point in row
            )
            for row in realization
        )
        return tuple(generated_rows.setdefault(row, row) for row in rows)
    if len(supplied) != count:
        raise ValueError(f"{name} must contain one exact chart row per witness row.")
    result: list[tuple[tuple[_RationalToken, ...], ...]] = []
    distinct: dict[
        tuple[tuple[_RationalToken, ...], ...], tuple[tuple[_RationalToken, ...], ...]
    ] = {}
    for row_index, row in enumerate(supplied):
        canonical_input = isinstance(row, tuple)
        if len(row) != corners:
            raise ValueError(f"{name} chart rows have the wrong corner count.")
        points: list[tuple[_RationalToken, ...]] = []
        for corner_index, point in enumerate(row):
            canonical_input = canonical_input and isinstance(point, tuple)
            if len(point) != dimension:
                raise ValueError(
                    f"{name} chart points have the wrong coordinate dimension."
                )
            coordinates: list[_RationalToken] = []
            for axis, token in enumerate(point):
                if (
                    type(token) is tuple
                    and len(token) == 2
                    and type(token[0]) is int
                    and type(token[1]) is int
                ):
                    numerator, denominator = token
                else:
                    if (
                        not isinstance(token, tuple)
                        or len(token) != 2
                        or isinstance(token[0], (bool, np.bool_))
                        or not isinstance(token[0], (int, np.integer))
                        or isinstance(token[1], (bool, np.bool_))
                        or not isinstance(token[1], (int, np.integer))
                    ):
                        raise TypeError(
                            f"{name} coordinates must be integer numerator/denominator pairs."
                        )
                    numerator, denominator = int(token[0]), int(token[1])
                    canonical_input = canonical_input and (
                        type(token[0]) is int and type(token[1]) is int
                    )
                if denominator <= 0:
                    raise ValueError(f"{name} denominators must be positive.")
                represented = float(realization[row_index, corner_index, axis])
                if (
                    gcd(numerator, denominator) != 1
                    or not isfinite(represented)
                    or numerator / denominator != represented
                ):
                    raise ValueError(
                        f"{name} exact coordinate differs from its binary64 realization."
                    )
                coordinates.append((numerator, denominator))
            points.append(tuple(coordinates))
        canonical_row = tuple(points)
        if canonical_input and row == canonical_row:
            canonical_row = row
        result.append(distinct.setdefault(canonical_row, canonical_row))
    return tuple(result)


def _chart_tokens_nondegenerate(
    chart: tuple[tuple[_RationalToken, ...], ...], dimension: int, /
) -> bool:
    """Test affine independence with integer determinants of reduced tokens."""
    if len(chart) == 2:
        return chart[0] != chart[1]
    first, second, third = chart
    differences = tuple(
        (
            second[axis][0] * first[axis][1] - first[axis][0] * second[axis][1],
            second[axis][1] * first[axis][1],
            third[axis][0] * first[axis][1] - first[axis][0] * third[axis][1],
            third[axis][1] * first[axis][1],
        )
        for axis in range(dimension)
    )
    return any(
        differences[left][0]
        * differences[right][2]
        * differences[left][3]
        * differences[right][1]
        != differences[right][0]
        * differences[left][2]
        * differences[right][3]
        * differences[left][1]
        for left in range(dimension)
        for right in range(left + 1, dimension)
    )


def _chart_tokens_in_parent_triangle(
    chart: tuple[tuple[_RationalToken, ...], ...], /
) -> bool:
    return all(
        x[0] >= 0 and y[0] >= 0 and x[0] * y[1] + y[0] * x[1] <= x[1] * y[1]
        for x, y in chart
    )


def _fractions_from_chart_tokens(
    bank: SourceBoundaryRationalChartBank, row: int, /
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(Fraction(numerator, denominator) for numerator, denominator in point)
        for point in bank[row]
    )


def _fraction_charts_from_tokens(
    bank: SourceBoundaryRationalChartBank, /
) -> tuple[tuple[tuple[Fraction, ...], ...], ...]:
    distinct: dict[
        tuple[tuple[_RationalToken, ...], ...], tuple[tuple[Fraction, ...], ...]
    ] = {}
    rows = []
    for chart in bank:
        exact = distinct.get(chart)
        if exact is None:
            exact = tuple(
                tuple(
                    Fraction(numerator, denominator) for numerator, denominator in point
                )
                for point in chart
            )
            distinct[chart] = exact
        rows.append(exact)
    return tuple(rows)


@final
class SourceBoundaryFaceImageWitness(StrictModule, NonTrainableState):
    """Exact physical overlap pieces with implicit full-target-face pullbacks.

    A row identifies an original source occurrence and an actual target face.
    Its target support is the inverse image of the exact physical triangle
    under that face's complete coordinate map; no affine reference simplex or
    rounded physical shadow is asserted to be that support.
    """

    mesh_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    source_revision: str = eqx.field(static=True)
    source_query_id: str = eqx.field(static=True)
    cell_global_ids: np.ndarray
    entity_global_ids: np.ndarray
    local_entity_indices: np.ndarray
    source_chart_ids: tuple[str, ...] = eqx.field(static=True)
    source_entity_ids: tuple[str, ...] = eqx.field(static=True)
    occurrence_paths: tuple[tuple[str, ...], ...] = eqx.field(static=True)
    source_region_sides: tuple[tuple[str | None, str | None], ...] = eqx.field(
        static=True
    )
    orientations: np.ndarray
    image_triangle_rational_tokens: SourceBoundaryRationalChartBank = eqx.field(
        static=True
    )
    witness_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mesh_id: str,
        geometry_id: str,
        topology_id: str,
        source_id: str,
        source_revision: str,
        source_query_id: str,
        cell_global_ids: ArrayLike,
        entity_global_ids: ArrayLike,
        local_entity_indices: ArrayLike,
        source_chart_ids: tuple[str, ...],
        source_entity_ids: tuple[str, ...],
        occurrence_paths: tuple[tuple[str, ...], ...],
        source_region_sides: tuple[tuple[str | None, str | None], ...],
        orientations: ArrayLike,
        image_triangle_rational_tokens: SourceBoundaryRationalChartBank,
    ) -> None:
        identities = tuple(
            canonical_identifier(value, name)
            for name, value in (
                ("mesh_id", mesh_id),
                ("geometry_id", geometry_id),
                ("topology_id", topology_id),
                ("source_id", source_id),
                ("source_revision", source_revision),
                ("source_query_id", source_query_id),
            )
        )
        raw_banks = tuple(
            np.asarray(value)
            for value in (
                cell_global_ids,
                entity_global_ids,
                local_entity_indices,
                orientations,
            )
        )
        if any(bank.ndim != 1 or bank.dtype.kind not in "iu" for bank in raw_banks):
            raise TypeError(
                "Face image incidence and orientation must be integer vectors."
            )
        count = raw_banks[0].size
        if not count or any(bank.size != count for bank in raw_banks):
            raise ValueError("Face image witness rows must be nonempty and aligned.")
        if any(
            np.any(bank < 0) or np.any(bank > np.iinfo(np.int64).max)
            for bank in raw_banks[:3]
        ):
            raise ValueError("Face image incidence IDs must be nonnegative int64 values.")
        if np.any(~np.isin(raw_banks[3], (-1, 1))):
            raise ValueError("Face image orientations must be +1 or -1.")
        charts, entities, paths, sides, tokens = (
            tuple(source_chart_ids),
            tuple(source_entity_ids),
            tuple(occurrence_paths),
            tuple(source_region_sides),
            tuple(image_triangle_rational_tokens),
        )
        if any(len(bank) != count for bank in (charts, entities, paths, sides, tokens)):
            raise ValueError("Face image source identities and exact pieces must align.")
        for row in range(count):
            if (
                canonical_identifier(charts[row], "source_chart_id") != charts[row]
                or canonical_identifier(entities[row], "source_entity_id")
                != entities[row]
                or not isinstance(paths[row], tuple)
                or any(
                    canonical_identifier(value, "occurrence_path") != value
                    for value in paths[row]
                )
                or not isinstance(sides[row], tuple)
                or len(sides[row]) != 2
                or any(
                    value is not None
                    and canonical_identifier(value, "region_side") != value
                    for value in sides[row]
                )
                or not isinstance(tokens[row], tuple)
                or len(tokens[row]) != 3
            ):
                raise ValueError(
                    "Face image source occurrence, sides or triangle are invalid."
                )
            SourceBoundaryImagePullback(
                int(raw_banks[0][row]), int(raw_banks[2][row]), tokens[row], charts[row]
            )
            first = tuple(
                (
                    tokens[row][1][axis][0] * tokens[row][0][axis][1]
                    - tokens[row][0][axis][0] * tokens[row][1][axis][1],
                    tokens[row][1][axis][1] * tokens[row][0][axis][1],
                )
                for axis in range(3)
            )
            second = tuple(
                (
                    tokens[row][2][axis][0] * tokens[row][0][axis][1]
                    - tokens[row][0][axis][0] * tokens[row][2][axis][1],
                    tokens[row][2][axis][1] * tokens[row][0][axis][1],
                )
                for axis in range(3)
            )
            if not any(
                first[i][0] * second[j][0] * first[j][1] * second[i][1]
                != first[j][0] * second[i][0] * first[i][1] * second[j][1]
                for i, j in ((0, 1), (0, 2), (1, 2))
            ):
                raise ValueError(
                    "Face image witness contains a degenerate physical triangle."
                )
        order = sorted(
            range(count),
            key=lambda row: (
                int(raw_banks[0][row]),
                int(raw_banks[2][row]),
                int(raw_banks[1][row]),
                charts[row],
                entities[row],
                paths[row],
                tuple(value or "" for value in sides[row]),
                tokens[row],
                int(raw_banks[3][row]),
            ),
        )
        keys = tuple(
            (
                int(raw_banks[0][row]),
                int(raw_banks[2][row]),
                int(raw_banks[1][row]),
                charts[row],
                entities[row],
                paths[row],
                sides[row],
                tokens[row],
                int(raw_banks[3][row]),
            )
            for row in order
        )
        if len(set(keys)) != len(keys):
            raise ValueError("Face image witness must not repeat an exact support piece.")
        banks = tuple(
            np.asarray(bank[order], dtype=np.int64).copy() for bank in raw_banks
        )
        for bank in banks:
            bank.setflags(write=False)
        (
            self.mesh_id,
            self.geometry_id,
            self.topology_id,
            self.source_id,
            self.source_revision,
            self.source_query_id,
        ) = identities
        (
            self.cell_global_ids,
            self.entity_global_ids,
            self.local_entity_indices,
            self.orientations,
        ) = banks
        self.source_chart_ids = tuple(charts[row] for row in order)
        self.source_entity_ids = tuple(entities[row] for row in order)
        self.occurrence_paths = tuple(paths[row] for row in order)
        self.source_region_sides = tuple(sides[row] for row in order)
        self.image_triangle_rational_tokens = tuple(tokens[row] for row in order)
        self.witness_id = canonical_fingerprint(
            {
                "kind": "source-boundary-face-image-witness",
                "operands": identities,
                "incidence": tuple(array_tree_fingerprint(bank) for bank in banks),
                "charts": self.source_chart_ids,
                "entities": self.source_entity_ids,
                "occurrences": self.occurrence_paths,
                "region_sides": self.source_region_sides,
                "image_triangles": rational_chart_bank_fingerprint(
                    self.image_triangle_rational_tokens
                ),
            }
        )

    def image_triangle(self, row: int, /) -> tuple[tuple[Fraction, ...], ...]:
        if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)):
            raise TypeError("Face image row must be an integer.")
        if not 0 <= row < len(self.source_chart_ids):
            raise IndexError("Face image row is out of range.")
        return _fractions_from_chart_tokens(self.image_triangle_rational_tokens, int(row))

    def require_current(
        self, mesh: CellMesh, geometry: CellGeometrySpec, source: SourceBoundaryQuery, /
    ) -> None:
        """Reprove full face images and source overlap on the current operands."""
        from ._source_fidelity import validate_source_fidelity_witness

        validate_source_fidelity_witness(mesh, geometry, source, self)


_PATCH_CHART_CAPABILITIES: LiveProofLedger[tuple[str | None, bool]] = LiveProofLedger()


def _source_patch_chart_capability(
    domain: MeshingDomain, patch: int, /
) -> tuple[str | None, bool]:
    """Prove one patch's plane and affine chart capability for this live source."""
    from ..meshing.providers._native_cad_volume import _exact_patch_chart
    from ._domain_boundary import exact_plane_chart
    from .brep._patches import _exact_cross3

    operands, parameters = (domain,), (patch,)
    capability = _PATCH_CHART_CAPABILITIES.find(operands, parameters=parameters)
    if capability is None:
        fingerprint = live_content_fingerprint(operands)
        plane = exact_plane_chart(domain, patch)
        affine = _exact_patch_chart(domain, patch)
        capability = (
            None if plane is None else plane.chart_id,
            affine is not None and any(_exact_cross3(affine[1], affine[2])),
        )
        _PATCH_CHART_CAPABILITIES.record(
            operands, fingerprint, capability, parameters=parameters
        )
    return capability


@final
class SourceBoundaryChartWitness(StrictModule, NonTrainableState):
    """Cell-bound source chart pieces for curves and oriented surface boundaries.

    Standard targets use parent-cell reference charts. Polyhedral targets carry
    actual face-triangle vertex IDs; their 2D reference rows may be virtual
    subtriangles of that actual target triangle and never invent polyhedron
    volume-reference coordinates. Exact rational chart-token banks are the
    topology authority; float arrays are checked rounded realizations and never
    substitute for exact partition or ancestry validation.

    CAD rows retain the source PLC and final target curve association. Each
    root ID names an original source-surface cell; -1 is reserved for an
    independently exact planar chart with no unique original cell.
    """

    mesh_id: str
    geometry_id: str
    topology_id: str
    source_id: str
    source_revision: str
    source_query_id: str
    chart_dimension: int
    reference_dimension: int
    cell_global_ids: np.ndarray
    entity_global_ids: np.ndarray
    local_entity_indices: np.ndarray
    target_reference_vertices: np.ndarray
    target_reference_rational_tokens: SourceBoundaryRationalChartBank = eqx.field(
        static=True
    )
    target_face_vertex_global_ids: np.ndarray
    source_chart_ids: tuple[str, ...] = eqx.field(static=True)
    source_entity_ids: tuple[str, ...] = eqx.field(static=True)
    occurrence_paths: tuple[tuple[str, ...], ...] = eqx.field(static=True)
    source_parameters: np.ndarray
    source_parameter_rational_tokens: SourceBoundaryRationalChartBank = eqx.field(
        static=True
    )
    orientations: np.ndarray
    implicit_cell_keys: np.ndarray
    implicit_root_edge_keys: np.ndarray
    cad_plc: PiecewiseLinearComplex | None
    cad_curve_association: GeometryAssociation | None
    cad_root_cell_ids: np.ndarray
    witness_id: str

    def __init__(
        self,
        *,
        mesh_id: str,
        geometry_id: str,
        topology_id: str,
        source_id: str,
        source_revision: str,
        source_query_id: str,
        chart_dimension: int,
        reference_dimension: int,
        cell_global_ids: ConvertibleToArray,
        entity_global_ids: ConvertibleToArray,
        local_entity_indices: ConvertibleToArray,
        target_reference_vertices: ConvertibleToArray,
        target_reference_rational_tokens: SourceBoundaryRationalChartBank | None = None,
        source_chart_ids: tuple[str, ...],
        source_entity_ids: tuple[str, ...],
        occurrence_paths: tuple[tuple[str, ...], ...],
        source_parameters: ConvertibleToArray,
        source_parameter_rational_tokens: SourceBoundaryRationalChartBank | None = None,
        orientations: ConvertibleToArray,
        implicit_cell_keys: ConvertibleToArray | None = None,
        implicit_root_edge_keys: ConvertibleToArray | None = None,
        target_face_vertex_global_ids: ConvertibleToArray | None = None,
        cad_plc: PiecewiseLinearComplex | None = None,
        cad_curve_association: GeometryAssociation | None = None,
        cad_root_cell_ids: ConvertibleToArray | None = None,
    ) -> None:
        identity_values = tuple(
            canonical_identifier(value, name)
            for value, name in (
                (mesh_id, "mesh_id"),
                (geometry_id, "geometry_id"),
                (topology_id, "topology_id"),
                (source_id, "source_id"),
                (source_revision, "source_revision"),
                (source_query_id, "source_query_id"),
            )
        )
        if type(chart_dimension) is not int or chart_dimension not in (1, 2):
            raise ValueError("chart_dimension must be one or two.")
        if (
            type(reference_dimension) is not int
            or reference_dimension < chart_dimension
            or reference_dimension > 3
        ):
            raise ValueError(
                "reference_dimension must contain the source chart and be at most three."
            )
        cell_ids = np.asarray(cell_global_ids)
        entity_ids = np.asarray(entity_global_ids)
        local_entity_values = np.asarray(local_entity_indices)
        if any(
            value.dtype.kind not in "iu"
            for value in (cell_ids, entity_ids, local_entity_values)
        ):
            raise TypeError(
                "Chart witness cell, entity, and local-entity IDs must be integers."
            )
        if (
            cell_ids.dtype.kind == "u"
            and cell_ids.size
            and np.max(cell_ids) > np.iinfo(np.int64).max
        ) or (
            entity_ids.dtype.kind == "u"
            and entity_ids.size
            and np.max(entity_ids) > np.iinfo(np.int64).max
        ):
            raise ValueError(
                "Chart witness IDs must fit the canonical nonnegative int64 range."
            )
        if local_entity_values.size and (
            np.min(local_entity_values) < -1
            or np.max(local_entity_values) > np.iinfo(np.int32).max
        ):
            raise ValueError(
                "Chart witness local-entity indices exceed the supported range."
            )
        cell_ids = np.asarray(cell_ids, dtype=np.int64)
        entity_ids = np.asarray(entity_ids, dtype=np.int64)
        local_entities = np.asarray(local_entity_values, dtype=np.int32)
        count = cell_ids.size
        corners = chart_dimension + 1
        target = np.asarray(target_reference_vertices, dtype=np.float64)
        parameters = np.asarray(source_parameters, dtype=np.float64)
        if target_face_vertex_global_ids is None:
            face_vertices = np.empty((0, 3), dtype=np.int64)
        else:
            raw_face_vertices = np.asarray(target_face_vertex_global_ids)
            if raw_face_vertices.size == 0:
                face_vertices = np.empty((0, 3), dtype=np.int64)
            elif (
                raw_face_vertices.shape != (count, 3)
                or raw_face_vertices.dtype.kind not in "iu"
            ):
                raise TypeError(
                    "target_face_vertex_global_ids must be an integer (rows, 3) bank."
                )
            elif (
                raw_face_vertices.dtype.kind == "u"
                and np.max(raw_face_vertices) > np.iinfo(np.int64).max
            ):
                raise ValueError("Polyhedral target vertex IDs must fit canonical int64.")
            else:
                face_vertices = np.asarray(raw_face_vertices, dtype=np.int64)
                if (
                    np.any(face_vertices < 0)
                    or np.any(face_vertices[:, 0] == face_vertices[:, 1])
                    or np.any(face_vertices[:, 1] == face_vertices[:, 2])
                    or np.any(face_vertices[:, 2] == face_vertices[:, 0])
                ):
                    raise ValueError(
                        "Polyhedral target triangles require distinct nonnegative vertex IDs."
                    )
        orientation_values = np.asarray(orientations)
        if orientation_values.dtype.kind not in "iu" or np.any(
            ~np.isin(orientation_values, (-1, 1))
        ):
            raise TypeError("Chart witness orientations must be integer signs ±1.")
        orientation = np.asarray(orientation_values, dtype=np.int8)

        if (implicit_cell_keys is None) != (implicit_root_edge_keys is None):
            raise ValueError(
                "Implicit scaffold cell and root-edge keys must be supplied together."
            )
        if implicit_cell_keys is None:
            root_cells = np.empty((0, 4), dtype=np.int64)
            root_edges = np.empty((0, 3, 2, 3), dtype=np.int64)
        else:
            cell_values = np.asarray(implicit_cell_keys)
            edge_values = np.asarray(implicit_root_edge_keys)
            if cell_values.dtype.kind not in "iu" or edge_values.dtype.kind not in "iu":
                raise TypeError("Implicit scaffold keys must be integer arrays.")
            if (
                cell_values.dtype.kind == "u"
                and cell_values.size
                and np.max(cell_values) > np.iinfo(np.int64).max
            ) or (
                edge_values.dtype.kind == "u"
                and edge_values.size
                and np.max(edge_values) > np.iinfo(np.int64).max
            ):
                raise ValueError(
                    "Implicit scaffold keys must fit canonical int64 values."
                )
            root_cells = np.asarray(cell_values, dtype=np.int64)
            root_edges = np.asarray(edge_values, dtype=np.int64)
        from ..meshing._association import (
            GeometryAssociation,
            GeometryAssociationArchiveRecipe,
            GeometryAssociationKind,
            GeometrySourceEntityRole,
        )
        from ..meshing._plc_source import (
            _validated_cad_ancestry_digest,
            PiecewiseLinearComplex,
        )

        if cad_plc is None:
            if cad_curve_association is not None or (
                cad_root_cell_ids is not None and np.asarray(cad_root_cell_ids).size
            ):
                raise ValueError("CAD ancestry requires its source charts.")
            cad_roots = np.empty((0,), dtype=np.int64)
            cad_ancestry_digest = None
        else:
            if not isinstance(cad_plc, PiecewiseLinearComplex):
                raise TypeError("cad_plc must be PiecewiseLinearComplex.")
            cad_source_charts = cad_plc.cad_source_charts
            if cad_source_charts is None:
                raise ValueError("CAD PLC must retain its source charts.")
            cad_ancestry_digest = _validated_cad_ancestry_digest(cad_plc)
            cad_source_charts.require_current()
            if (
                chart_dimension != 2
                or cad_source_charts.source_id != identity_values[3]
                or cad_source_charts.source_revision != identity_values[4]
            ):
                raise ValueError(
                    "CAD source charts must bind this surface source revision."
                )
            raw_cad_roots = np.asarray(cad_root_cell_ids)
            if raw_cad_roots.shape != (count,) or raw_cad_roots.dtype.kind not in "iu":
                raise TypeError(
                    "CAD root cell IDs must be an integer vector aligned with rows."
                )
            if raw_cad_roots.dtype.kind == "u" and np.any(
                raw_cad_roots > np.iinfo(np.int64).max
            ):
                raise ValueError("CAD root cell IDs must fit int64.")
            cad_roots = np.asarray(raw_cad_roots, dtype=np.int64)
            if np.any(cad_roots < -1) or not set(cad_roots[cad_roots >= 0]).issubset(
                set(cad_source_charts.cell_global_ids)
            ):
                raise ValueError(
                    "CAD root cell IDs must name retained source cells or -1."
                )
            if (
                cad_curve_association is None
                and cad_plc.cad_segment_edge_ids is not None
                and np.asarray(cad_plc.cad_segment_edge_ids).size
            ):
                raise ValueError("CAD PLC curve segments require target curve ancestry.")
            if cad_curve_association is not None:
                if not isinstance(cad_curve_association, GeometryAssociation):
                    raise TypeError("cad_curve_association must be GeometryAssociation.")
                GeometryAssociationArchiveRecipe.from_association(
                    cad_curve_association
                ).restore()
                if (
                    cad_curve_association.association_kind
                    is not GeometryAssociationKind.CURVE
                    or cad_curve_association.source_id != identity_values[3]
                    or cad_curve_association.source_revision != identity_values[4]
                    or not cad_curve_association.complete
                    or any(
                        value is None
                        for value in cad_curve_association.source_parameter_intervals
                    )
                    or np.any(
                        ~np.isin(np.asarray(cad_curve_association.orientations), (-1, 1))
                    )
                    or np.any(~np.isfinite(np.asarray(cad_curve_association.residuals)))
                ):
                    raise ValueError(
                        "CAD curve ancestry must be resolved and source-bound with exact intervals."
                    )
                if (
                    np.any(np.asarray(cad_curve_association.source_dimensions) != 1)
                    or any(
                        role is not GeometrySourceEntityRole.EDGE
                        for role in cad_curve_association.source_roles
                    )
                    or any(
                        value is not None
                        for value in cad_curve_association.source_parameter_points
                    )
                ):
                    raise ValueError(
                        "CAD curve ancestry must identify source edges and intervals."
                    )
        charts = tuple(
            canonical_identifier(value, "source_chart_id") for value in source_chart_ids
        )
        entities = tuple(
            canonical_identifier(value, "source_entity_id") for value in source_entity_ids
        )
        paths = tuple(
            tuple(canonical_identifier(part, "occurrence_path") for part in path)
            for path in occurrence_paths
        )
        if (
            cell_ids.ndim != 1
            or count == 0
            or entity_ids.shape != (count,)
            or local_entities.shape != (count,)
            or target.shape != (count, corners, reference_dimension)
            or parameters.shape != (count, corners, chart_dimension)
            or orientation.shape != (count,)
            or len(charts) != count
            or len(entities) != count
            or len(paths) != count
            or root_cells.shape not in ((0, 4), (count, 4))
            or root_edges.shape not in ((0, 3, 2, 3), (count, 3, 2, 3))
            or root_cells.shape[0] != root_edges.shape[0]
            or np.any(root_cells < 0)
            or np.any(root_edges < 0)
            or np.any(cell_ids < 0)
            or np.any(entity_ids < 0)
            or np.any(~np.isfinite(target))
            or np.any(~np.isfinite(parameters))
            or np.any(~np.isin(orientation, (-1, 1)))
            or (
                face_vertices.shape[0] == 0
                and (
                    (
                        chart_dimension == reference_dimension
                        and np.any(local_entities != -1)
                    )
                    or (
                        chart_dimension < reference_dimension
                        and np.any(local_entities < 0)
                    )
                )
            )
            or (
                face_vertices.shape[0] != 0
                and (
                    face_vertices.shape != (count, 3)
                    or chart_dimension != 2
                    or reference_dimension != 2
                    or np.any(local_entities < 0)
                )
            )
        ):
            raise ValueError(
                "SourceBoundaryChartWitness rows and source identities must align."
            )
        if cad_plc is not None:
            domain = cad_source_charts.domain
            patch_keys = domain.stratum_entity_ids(2)
            patch_by_key = {
                (entity, domain.source_occurrences[2][patch]): patch
                for patch, entity in enumerate(patch_keys)
            }
            if len(patch_by_key) != len(patch_keys):
                raise ValueError("CAD source face occurrences must be unique.")
            roots_by_patch = {
                (int(root), int(patch))
                for root, patch in zip(
                    cad_source_charts.cell_global_ids,
                    cad_source_charts.root_patches,
                    strict=True,
                )
            }
            patch_charts: dict[int, tuple[str | None, bool]] = {}
            for row, (entity, path) in enumerate(zip(entities, paths, strict=True)):
                patch = patch_by_key.get((entity, path))
                if patch is None:
                    raise ValueError(
                        "CAD row does not name a unique source face occurrence."
                    )
                root = int(cad_roots[row])
                if root < 0:
                    capability = patch_charts.get(patch)
                    if capability is None:
                        capability = _source_patch_chart_capability(domain, patch)
                        patch_charts[patch] = capability
                    plane_id, affine_nondegenerate = capability
                    if charts[row] != plane_id and not (
                        charts[row] == entity and affine_nondegenerate
                    ):
                        raise ValueError(
                            "CAD rows without a root require an exact plane chart."
                        )
                elif (root, patch) not in roots_by_patch:
                    raise ValueError("CAD row root does not belong to its source face.")
        target_rational_tokens = _validated_rational_chart_tokens(
            target_reference_rational_tokens,
            target,
            count,
            corners,
            reference_dimension,
            "target_reference_rational_tokens",
        )
        source_rational_tokens = _validated_rational_chart_tokens(
            source_parameter_rational_tokens,
            parameters,
            count,
            corners,
            chart_dimension,
            "source_parameter_rational_tokens",
        )
        # Tokens are reduced with positive denominators. Integer determinants
        # preserve exact degeneracy without allocating per-coordinate Fractions.
        # The operation-local target cache has at most one entry per row.
        target_checks: dict[
            tuple[tuple[_RationalToken, ...], ...], tuple[bool, bool]
        ] = {}
        for target_tokens, source_tokens in dict.fromkeys(
            zip(target_rational_tokens, source_rational_tokens, strict=True)
        ):
            checks = target_checks.get(target_tokens)
            if checks is None:
                checks = (
                    face_vertices.shape[0] == 0
                    or _chart_tokens_in_parent_triangle(target_tokens),
                    _chart_tokens_nondegenerate(target_tokens, reference_dimension),
                )
                target_checks[target_tokens] = checks
            if not checks[0]:
                raise ValueError(
                    "Polyhedral target face chart points must stay in the parent triangle."
                )
            target_nondegenerate = checks[1]
            source_nondegenerate = _chart_tokens_nondegenerate(
                source_tokens, chart_dimension
            )
            if not target_nondegenerate or not source_nondegenerate:
                raise ValueError(
                    "SourceBoundaryChartWitness contains a degenerate exact chart piece."
                )
        # Most witnesses have one row per cell. Resolve later sort keys only
        # for ties instead of retaining expanded float chart tuples per row.
        order: list[int] = []
        for _, group in groupby(
            sorted(range(count), key=lambda row: int(cell_ids[row])),
            key=lambda row: int(cell_ids[row]),
        ):
            rows = list(group)
            if len(rows) > 1:
                rows.sort(
                    key=lambda row: (
                        int(local_entities[row]),
                        int(entity_ids[row]),
                        charts[row],
                        target_rational_tokens[row],
                        tuple(float(value) for value in target[row].reshape(-1)),
                        tuple(int(value) for value in face_vertices[row])
                        if face_vertices.shape[0]
                        else (),
                        tuple(float(value) for value in parameters[row].reshape(-1)),
                        source_rational_tokens[row],
                        entities[row],
                        paths[row],
                        int(cad_roots[row]) if cad_roots.size else -1,
                        int(orientation[row]),
                        tuple(int(value) for value in root_cells[row])
                        if root_cells.size
                        else (),
                        tuple(int(value) for value in root_edges[row].reshape(-1))
                        if root_edges.size
                        else (),
                    )
                )
            order.extend(rows)
        arrays = (
            cell_ids[order],
            entity_ids[order],
            local_entities[order],
            target[order],
            face_vertices if face_vertices.shape[0] == 0 else face_vertices[order],
            parameters[order],
            orientation[order],
            root_cells if root_cells.shape[0] == 0 else root_cells[order],
            root_edges if root_edges.shape[0] == 0 else root_edges[order],
            cad_roots if cad_roots.size == 0 else cad_roots[order],
        )
        immutable: list[np.ndarray] = []
        for value in arrays:
            copied = np.array(value, copy=True)
            copied.setflags(write=False)
            immutable.append(copied)
        self.mesh_id, self.geometry_id, self.topology_id = identity_values[:3]
        self.source_id, self.source_revision, self.source_query_id = identity_values[3:]
        self.chart_dimension = chart_dimension
        self.reference_dimension = reference_dimension
        (
            self.cell_global_ids,
            self.entity_global_ids,
            self.local_entity_indices,
            self.target_reference_vertices,
            self.target_face_vertex_global_ids,
            self.source_parameters,
            self.orientations,
            self.implicit_cell_keys,
            self.implicit_root_edge_keys,
            self.cad_root_cell_ids,
        ) = immutable
        self.source_chart_ids = tuple(charts[row] for row in order)
        self.source_entity_ids = tuple(entities[row] for row in order)
        self.occurrence_paths = tuple(paths[row] for row in order)
        self.target_reference_rational_tokens = tuple(
            target_rational_tokens[row] for row in order
        )
        self.source_parameter_rational_tokens = tuple(
            source_rational_tokens[row] for row in order
        )
        self.cad_plc = cad_plc
        self.cad_curve_association = cad_curve_association
        self.witness_id = canonical_fingerprint(
            {
                "kind": "source-boundary-chart-witness",
                "identities": identity_values,
                "dimensions": (chart_dimension, reference_dimension),
                "arrays": tuple(
                    numeric_array_fingerprint(value)
                    for value in (
                        self.cell_global_ids,
                        self.entity_global_ids,
                        self.local_entity_indices,
                        self.target_reference_vertices,
                        self.target_face_vertex_global_ids,
                        self.source_parameters,
                        self.orientations,
                        self.implicit_cell_keys,
                        self.implicit_root_edge_keys,
                        self.cad_root_cell_ids,
                    )
                ),
                "charts": self.source_chart_ids,
                "entities": self.source_entity_ids,
                "occurrences": self.occurrence_paths,
                "exact_rational_charts": (
                    rational_chart_bank_fingerprint(
                        self.target_reference_rational_tokens
                    ),
                    rational_chart_bank_fingerprint(
                        self.source_parameter_rational_tokens
                    ),
                ),
                "cad_ancestry": (
                    None
                    if cad_plc is None
                    else (
                        cad_plc.complex_id,
                        cad_source_charts.source_chart_id,
                        # The CAD fidelity proof enters through ``complex_id``
                        # by its exact identity; its certified float bounds
                        # are stored evidence and are not hashed here. The
                        # source charts enter through ``source_chart_id``,
                        # which excludes their association residual evidence.
                        cad_ancestry_digest,
                    ),
                    None
                    if cad_curve_association is None
                    else cad_curve_association.association_id,
                ),
            }
        )

    def target_reference_chart(self, row: int, /) -> tuple[tuple[Fraction, ...], ...]:
        if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)):
            raise IndexError("source-bound target chart row must be an integer.")
        row = int(row)
        if not 0 <= row < len(self.source_chart_ids):
            raise IndexError("source-bound target chart row is out of range.")
        return _fractions_from_chart_tokens(self.target_reference_rational_tokens, row)

    def source_parameter_chart(self, row: int, /) -> tuple[tuple[Fraction, ...], ...]:
        if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)):
            raise IndexError("source-bound source chart row must be an integer.")
        row = int(row)
        if not 0 <= row < len(self.source_chart_ids):
            raise IndexError("source-bound source chart row is out of range.")
        return _fractions_from_chart_tokens(self.source_parameter_rational_tokens, row)

    def target_reference_charts(self) -> tuple[tuple[tuple[Fraction, ...], ...], ...]:
        """Decode all target reference charts for one operation."""
        return _fraction_charts_from_tokens(self.target_reference_rational_tokens)

    def source_parameter_charts(self) -> tuple[tuple[tuple[Fraction, ...], ...], ...]:
        """Decode all source parameter charts for one operation."""
        return _fraction_charts_from_tokens(self.source_parameter_rational_tokens)

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: SourceBoundaryQuery,
        /,
    ) -> None:
        """Revalidate source chart ancestry against its current scientific operands."""
        from ._source_fidelity import validate_source_fidelity_witness

        validate_source_fidelity_witness(mesh, geometry, source, self)


@final
class SourceBoundaryPointWitness(StrictModule, NonTrainableState):
    """Input-bound source point to target vertex correspondence for 0D scopes."""

    mesh_id: str
    geometry_id: str
    topology_id: str
    source_id: str
    source_revision: str
    source_query_id: str
    vertex_global_ids: np.ndarray
    source_entity_ids: tuple[str, ...]
    occurrence_paths: tuple[tuple[str, ...], ...]
    witness_id: str

    def __init__(
        self,
        *,
        mesh_id: str,
        geometry_id: str,
        topology_id: str,
        source_id: str,
        source_revision: str,
        source_query_id: str,
        vertex_global_ids: ConvertibleToArray,
        source_entity_ids: tuple[str, ...],
        occurrence_paths: tuple[tuple[str, ...], ...],
    ) -> None:
        identities = tuple(
            canonical_identifier(value, name)
            for value, name in (
                (mesh_id, "mesh_id"),
                (geometry_id, "geometry_id"),
                (topology_id, "topology_id"),
                (source_id, "source_id"),
                (source_revision, "source_revision"),
                (source_query_id, "source_query_id"),
            )
        )
        raw_ids = np.asarray(vertex_global_ids)
        if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iu" or raw_ids.size == 0:
            raise TypeError(
                "Point witness vertex_global_ids must be a nonempty integer vector."
            )
        if raw_ids.dtype.kind == "u" and np.max(raw_ids) > np.iinfo(np.int64).max:
            raise ValueError("Point witness vertex IDs must fit canonical int64 values.")
        ids = np.asarray(raw_ids, dtype=np.int64)
        entities = tuple(
            canonical_identifier(value, "source_entity_id") for value in source_entity_ids
        )
        paths = tuple(
            tuple(canonical_identifier(part, "occurrence_path") for part in path)
            for path in occurrence_paths
        )
        if (
            np.any(ids < 0)
            or len(entities) != ids.size
            or len(paths) != ids.size
            or np.unique(ids).size != ids.size
            or len(set(zip(entities, paths, strict=True))) != ids.size
        ):
            raise ValueError(
                "Point witness requires a one-to-one target vertex/source occurrence map."
            )
        order = sorted(
            range(ids.size),
            key=lambda row: (int(ids[row]), entities[row], paths[row]),
        )
        ids = np.array(ids[order], dtype=np.int64, copy=True)
        ids.setflags(write=False)
        self.mesh_id, self.geometry_id, self.topology_id = identities[:3]
        self.source_id, self.source_revision, self.source_query_id = identities[3:]
        self.vertex_global_ids = ids
        self.source_entity_ids = tuple(entities[row] for row in order)
        self.occurrence_paths = tuple(paths[row] for row in order)
        self.witness_id = canonical_fingerprint(
            {
                "kind": "source-boundary-point-witness",
                "identities": identities,
                "vertices": array_tree_fingerprint(ids),
                "entities": self.source_entity_ids,
                "occurrences": self.occurrence_paths,
            }
        )

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: SourceBoundaryQuery,
        /,
    ) -> None:
        from ._source_fidelity import validate_source_fidelity_witness

        validate_source_fidelity_witness(mesh, geometry, source, self)


@final
class SurfaceEnvelopeDistanceWitness(StrictModule, NonTrainableState):
    """Continuous distance evidence for a distinct PWL surface envelope.

    ``reproduction`` optionally carries the record of the kernel run that
    produced the envelope; validation trusts it only when it binds exactly the
    witnessed source triangles, controls, and envelope, and otherwise reruns
    the kernel. It is evidence about the bound content, not part of its identity.

    A paired ``derived_source`` and ``derived_witness`` describe a complete
    chart correspondence from the reproduced envelope to an independently
    organized target boundary. Validation checks both partitions and bounds
    their actual geometric displacement before composing the kernel bounds.
    """

    mesh_id: str
    geometry_id: str
    topology_id: str
    source_id: str
    source_revision: str
    source_query_id: str
    offset: float = eqx.field(static=True)
    spacing: float = eqx.field(static=True)
    certificate_spacing: float = eqx.field(static=True)
    envelope_mode: SurfaceEnvelopeMode = eqx.field(static=True)
    bounds: np.ndarray
    envelope_vertices: np.ndarray
    envelope_triangles: np.ndarray
    target_vertex_global_ids: np.ndarray
    target_facet_global_ids: np.ndarray
    witness_id: str
    reproduction: SurfaceEnvelopeReproduction | None
    derived_source: PiecewiseLinearBoundarySource | None
    derived_witness: SourceBoundaryChartWitness | None

    def __init__(
        self,
        *,
        mesh_id: str,
        geometry_id: str,
        topology_id: str,
        source_id: str,
        source_revision: str,
        source_query_id: str,
        offset: float,
        spacing: float,
        certificate_spacing: float,
        envelope_mode: SurfaceEnvelopeMode,
        bounds: ConvertibleToArray,
        envelope_vertices: ConvertibleToArray,
        envelope_triangles: ConvertibleToArray,
        target_vertex_global_ids: ConvertibleToArray,
        target_facet_global_ids: ConvertibleToArray,
        reproduction: SurfaceEnvelopeReproduction | None = None,
        derived_source: PiecewiseLinearBoundarySource | None = None,
        derived_witness: SourceBoundaryChartWitness | None = None,
    ) -> None:
        from ._piecewise_linear_boundary import PiecewiseLinearBoundarySource
        from .reconstruction._envelope import (
            parse_envelope_mode,
            SurfaceEnvelopeReproduction,
        )

        if (derived_source is None) != (derived_witness is None):
            raise ValueError(
                "Derived envelope source and chart witness must be supplied together."
            )
        if derived_source is not None and not isinstance(
            derived_source, PiecewiseLinearBoundarySource
        ):
            raise TypeError("derived_source must be a PiecewiseLinearBoundarySource.")
        if derived_witness is not None and not isinstance(
            derived_witness, SourceBoundaryChartWitness
        ):
            raise TypeError("derived_witness must be a SourceBoundaryChartWitness.")

        if reproduction is not None and not isinstance(
            reproduction, SurfaceEnvelopeReproduction
        ):
            raise TypeError(
                "reproduction must be a SurfaceEnvelopeReproduction when provided."
            )
        identities = tuple(
            canonical_identifier(value, name)
            for value, name in (
                (mesh_id, "mesh_id"),
                (geometry_id, "geometry_id"),
                (topology_id, "topology_id"),
                (source_id, "source_id"),
                (source_revision, "source_revision"),
                (source_query_id, "source_query_id"),
            )
        )
        controls = tuple(float(value) for value in (offset, spacing, certificate_spacing))
        if any(not np.isfinite(value) or value <= 0.0 for value in controls):
            raise ValueError(
                "Surface envelope offset and spacings must be finite and positive."
            )
        mode = parse_envelope_mode(envelope_mode)
        bound_values = np.asarray(bounds, dtype=np.float64)
        points = np.asarray(envelope_vertices, dtype=np.float64)
        raw_triangles = np.asarray(envelope_triangles)
        raw_vertex_ids = np.asarray(target_vertex_global_ids)
        raw_facet_ids = np.asarray(target_facet_global_ids)
        if (
            bound_values.shape != (4,)
            or np.any(~np.isfinite(bound_values))
            or bound_values[0] < 0.0
            or bound_values[1] < 0.0
            or bound_values[2] <= 0.0
            or bound_values[3] < 0.0
            or bound_values[2] > controls[0]
            or points.ndim != 2
            or points.shape[1] != 3
            or points.shape[0] == 0
            or np.any(~np.isfinite(points))
            or raw_triangles.ndim != 2
            or raw_triangles.shape[1] != 3
            or raw_triangles.shape[0] == 0
            or raw_triangles.dtype.kind not in "iu"
            or np.any(raw_triangles < 0)
            or np.any(raw_triangles >= points.shape[0])
            or np.any(raw_triangles[:, 0] == raw_triangles[:, 1])
            or np.any(raw_triangles[:, 1] == raw_triangles[:, 2])
            or np.any(raw_triangles[:, 2] == raw_triangles[:, 0])
            or raw_vertex_ids.ndim != 1
            or raw_vertex_ids.size == 0
            or raw_vertex_ids.dtype.kind not in "iu"
            or raw_facet_ids.ndim != 1
            or raw_facet_ids.size == 0
            or raw_facet_ids.dtype.kind not in "iu"
        ):
            raise ValueError(
                "Surface envelope witness bounds, triangles, or target identities are malformed."
            )
        if derived_source is None and (
            raw_vertex_ids.shape != (points.shape[0],)
            or raw_facet_ids.shape != (raw_triangles.shape[0],)
        ):
            raise ValueError(
                "Envelope target identities must align with the original envelope."
            )
        if (
            raw_vertex_ids.dtype.kind == "u"
            and raw_vertex_ids.size
            and np.max(raw_vertex_ids) > np.iinfo(np.int64).max
        ) or (
            raw_facet_ids.dtype.kind == "u"
            and raw_facet_ids.size
            and np.max(raw_facet_ids) > np.iinfo(np.int64).max
        ):
            raise ValueError(
                "Surface envelope target identities must fit canonical int64 values."
            )
        triangles = np.asarray(raw_triangles, dtype=np.int64)
        vertex_ids = np.asarray(raw_vertex_ids, dtype=np.int64)
        facet_ids = np.asarray(raw_facet_ids, dtype=np.int64)
        if (
            np.any(vertex_ids < 0)
            or np.unique(vertex_ids).size != vertex_ids.size
            or np.any(facet_ids < 0)
            or np.unique(facet_ids).size != facet_ids.size
        ):
            raise ValueError(
                "Surface envelope target vertex/facet identities must be unique and nonnegative."
            )
        arrays = tuple(
            np.array(value, copy=True)
            for value in (bound_values, points, triangles, vertex_ids, facet_ids)
        )
        for value in arrays:
            value.setflags(write=False)
        self.mesh_id, self.geometry_id, self.topology_id = identities[:3]
        self.source_id, self.source_revision, self.source_query_id = identities[3:]
        self.offset, self.spacing, self.certificate_spacing = controls
        self.envelope_mode = mode
        (
            self.bounds,
            self.envelope_vertices,
            self.envelope_triangles,
            self.target_vertex_global_ids,
            self.target_facet_global_ids,
        ) = arrays
        self.reproduction = reproduction
        self.derived_source = derived_source
        self.derived_witness = derived_witness
        self.witness_id = canonical_fingerprint(
            {
                "kind": "surface-envelope-distance-witness",
                "identities": identities,
                "controls": controls,
                "envelope_mode": mode,
                "bounds": array_tree_fingerprint(self.bounds),
                "envelope": array_tree_fingerprint(
                    (self.envelope_vertices, self.envelope_triangles)
                ),
                "target": array_tree_fingerprint(
                    (self.target_vertex_global_ids, self.target_facet_global_ids)
                ),
                "derived": None
                if derived_source is None or derived_witness is None
                else (derived_source.source_query_id, derived_witness.witness_id),
            }
        )

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: SourceBoundaryQuery,
        /,
    ) -> None:
        from ._source_fidelity import validate_source_fidelity_witness

        validate_source_fidelity_witness(mesh, geometry, source, self)


@final
class SourceBoundaryDistanceWitness(StrictModule, NonTrainableState):
    """Continuous two-directed distance evidence without chart ancestry.

    ``reverse_tolerance`` is the bound the source-to-target direction is
    certified within. For an analytic profile the zero-set certificate proves
    every target facet and every source point within it, or the witness does
    not revalidate. For a complete PWL facet stratum both directed distances
    between the exterior facets of the source and the target's exterior
    surface are bounded directly; a larger source-to-target bound is a finding.
    """

    mesh_id: str
    geometry_id: str
    topology_id: str
    source_id: str
    source_revision: str
    source_query_id: str
    reverse_tolerance: float = eqx.field(static=True)
    target_facet_global_ids: np.ndarray
    witness_id: str

    def __init__(
        self,
        *,
        mesh_id: str,
        geometry_id: str,
        topology_id: str,
        source_id: str,
        source_revision: str,
        source_query_id: str,
        reverse_tolerance: float,
        target_facet_global_ids: ConvertibleToArray,
    ) -> None:
        identities = tuple(
            canonical_identifier(value, name)
            for value, name in (
                (mesh_id, "mesh_id"),
                (geometry_id, "geometry_id"),
                (topology_id, "topology_id"),
                (source_id, "source_id"),
                (source_revision, "source_revision"),
                (source_query_id, "source_query_id"),
            )
        )
        if isinstance(reverse_tolerance, (bool, np.bool_)):
            raise TypeError(
                "reverse_tolerance must be a real positive distance, not a boolean."
            )
        reverse_tolerance_ = float(reverse_tolerance)
        if not np.isfinite(reverse_tolerance_) or reverse_tolerance_ <= 0.0:
            raise ValueError("reverse_tolerance must be finite and positive.")
        raw_ids = np.asarray(target_facet_global_ids)
        if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iu" or raw_ids.size == 0:
            raise TypeError("target_facet_global_ids must be a nonempty integer vector.")
        if raw_ids.dtype.kind == "u" and np.max(raw_ids) > np.iinfo(np.int64).max:
            raise ValueError("Target facet global IDs must fit canonical int64 values.")
        facet_ids = np.asarray(raw_ids, dtype=np.int64)
        if np.any(facet_ids < 0) or np.unique(facet_ids).size != facet_ids.size:
            raise ValueError("Target facet global IDs must be unique and nonnegative.")
        facet_ids = np.array(facet_ids, copy=True)
        facet_ids.setflags(write=False)
        self.mesh_id, self.geometry_id, self.topology_id = identities[:3]
        self.source_id, self.source_revision, self.source_query_id = identities[3:]
        self.reverse_tolerance = reverse_tolerance_
        self.target_facet_global_ids = facet_ids
        self.witness_id = canonical_fingerprint(
            {
                "kind": "source-bound-distance-witness",
                "identities": identities,
                "reverse_tolerance": self.reverse_tolerance,
                "target_facets": array_tree_fingerprint(facet_ids),
            }
        )

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: SourceBoundaryQuery,
        /,
    ) -> None:
        from ._source_fidelity import validate_source_fidelity_witness

        validate_source_fidelity_witness(mesh, geometry, source, self)


@runtime_checkable
class SourceBoundaryQuery(Protocol):
    """Geometry-owned batched boundary queries for one source revision."""

    @property
    def source_id(self) -> str: ...

    @property
    def source_revision(self) -> str: ...

    @property
    def ambient_dimension(self) -> int: ...

    def boundary_distance(self, points: np.ndarray, /) -> SourceBoundaryDistance: ...


@runtime_checkable
class SourceBoundaryProjectionResult(Protocol):
    """Source/frame-bound continuous projection evidence for batched points.

    distance_lower_bounds are certified lower distances and residuals are
    certified upper distances to the returned points. Only UNIQUE and SEAM
    outcomes are resolved for projection-specific acceptance.
    """

    source_id: str
    source_revision: str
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

    def entity_ids(self, /) -> tuple[str, ...]:
        """Return each known classified source ID; failures return an empty ID."""
        ...


@runtime_checkable
class SourceBoundaryProjectionQuery(SourceBoundaryQuery, Protocol):
    """Optional isolated projection capability with explicit source scopes."""

    @property
    def frame_id(self) -> str: ...

    def project_boundary(
        self,
        points: np.ndarray,
        /,
        *,
        entity_ids: tuple[str, ...] | None = None,
        occurrence_paths: tuple[tuple[str, ...], ...] | None = None,
    ) -> SourceBoundaryProjectionResult: ...


@runtime_checkable
class SourceBoundaryCoverQuery(SourceBoundaryQuery, Protocol):
    """Optional source cover refined by a requested physical radius."""

    def boundary_cover(self, maximum_radius: float, /) -> SourceBoundarySamples: ...


@runtime_checkable
class SourceBoundaryChartQuery(Protocol):
    """A source's independent complete trim/chart cover capability."""

    def boundary_chart_cover(self, /) -> SourceBoundaryChartCover: ...


__all__ = [
    "SourceAmbientDim",
    "SourceBoundSemantics",
    "SourceBoundaryCellDim",
    "SurfaceEnvelopeDistanceWitness",
    "SourceBoundaryDistanceWitness",
    "SourceBoundaryChartWitness",
    "SourceBoundaryFaceImageWitness",
    "SourceBoundaryImagePullback",
    "SourceBoundaryRationalChartBank",
    "SourceBoundaryChartCover",
    "SourceBoundaryPointWitness",
    "SourceBoundaryChartQuery",
    "SourceBoundaryDistance",
    "SourceBoundaryOccurrenceDim",
    "SourceBoundaryQuery",
    "SourceBoundaryProjectionQuery",
    "SourceBoundaryProjectionResult",
    "SourceBoundarySamples",
    "SourceProjectionStatus",
    "SourceBoundaryCoverQuery",
    "rational_chart_tokens",
    "SourceBoundarySideDim",
]
