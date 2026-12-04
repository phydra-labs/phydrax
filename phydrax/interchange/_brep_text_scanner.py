#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""OCCT BRep text (``.brep``/``.brp``) lexical scanner and geometry/shape decoder."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import cos, isfinite, pi
from typing import Any, Literal, TypeAlias

import numpy as np

from .._meshcore import _codecs as _native_codecs
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExtrusionSurface,
    HyperbolaCurve,
    LineCurve,
    OffsetCurve,
    OffsetSurface,
    ParabolaCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._cad_carriers import RigidPlacement
from ._cad_policy import refuse
from ._report import AdapterFormatProfile


BRepTextVersion: TypeAlias = Literal["V1", "V2", "V3"]

_HEADERS: dict[str, BRepTextVersion] = {
    "CASCADE Topology V1, (c) Matra-Datavision": "V1",
    "CASCADE Topology V2, (c) Matra-Datavision": "V2",
    "CASCADE Topology V3, (c) Open Cascade": "V3",
}
_DRAWABLE = "DBRep_DrawableShape"
_FORMAT = "occt-brep-text"
_KINDS = ("Ve", "Ed", "Wi", "Fa", "Sh", "So", "CS", "Co")
_NATIVE_TSHAPE_KINDS = {
    "vertex": "Ve",
    "edge": "Ed",
    "face": "Fa",
    "shell": "Sh",
    "solid": "So",
}
_REGULARITIES = ("C0", "G1", "C1", "G2", "C2", "C3", "CN")
_REGULARITY_RE = re.compile(rb"\s*(C0|G1|C1|G2|C2|C3|CN)")
_INTEGER = re.compile(rb"\s*([+-]?\d+)")
_REAL = re.compile(rb"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")
_WORD = re.compile(rb"\s*(\S+)")
_TWO_PI = 2.0 * pi
_MINIMUM_TSHAPE_BYTES = len("Co 0000000 *")


def _profile(version: BRepTextVersion, /) -> AdapterFormatProfile:
    return AdapterFormatProfile(
        _FORMAT, qualifiers={"profile": f"cascade-topology-{version}"}
    )


def _unit_speed(vector: np.ndarray, /) -> float:
    """Return speed with a four-ulp unit-direction normalization allowance."""
    speed = float(np.linalg.norm(vector))
    return 1.0 if abs(speed - 1.0) <= 4.0 * np.finfo(np.float64).eps else speed


class _Scanner:
    """Scan OCCT tokens in a caller-owned source buffer."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0
        self.label = "header"

    def _fail(self, message: str) -> Exception:
        return refuse(
            "malformed",
            self.label,
            f"{message} at byte {self.position}",
        )

    def _match(self, pattern: re.Pattern[bytes], what: str) -> bytes:
        found = pattern.match(self.data, self.position)
        if found is None:
            raise self._fail(
                f"{self.label}.token must parse as {what}; got {self.peek_word()!r}"
            )
        self.position = found.end()
        return found.group(1)

    def integer(self) -> int:
        return int(self._match(_INTEGER, "an integer"))

    def real(self) -> float:
        value = float(self._match(_REAL, "a real number"))
        if not isfinite(value):
            raise self._fail(f"{self.label}.number must be finite; got {value!r}")
        return value

    def reals(self, count: int) -> np.ndarray:
        remaining = len(self.data) - self.position
        if count < 0 or count > remaining:
            raise self._fail(
                f"{self.label}.numeric_count must fit the remaining source payload; got count={count}, remaining_bytes={remaining}"
            )
        if count == 0:
            return np.empty((0,), dtype=np.float64)
        parsed: list[float] = []
        position = self.position
        data = self.data
        match_real = _REAL.match
        for index in range(count):
            found = match_real(data, position)
            if found is None:
                self.position = position
                raise self._fail(
                    f"{self.label}.numeric_count must match available numeric tokens before allocation; got expected={count}, found={index}"
                )
            value = float(found.group(1))
            position = found.end()
            if not isfinite(value):
                self.position = position
                raise self._fail(f"{self.label}.number must be finite; got {value!r}")
            parsed.append(value)
        self.position = position
        values = np.empty((count,), dtype=np.float64)
        values[:] = parsed
        return values

    def word(self) -> str:
        return self._match(_WORD, "a token").decode("ascii", "replace")

    def keyword(self, expected: str) -> None:
        found = self.word()
        if found != expected:
            raise self._fail(
                f"{self.label}.keyword must equal {expected!r}; got {found!r}"
            )

    def count(self, name: str) -> int:
        self.keyword(name)
        value = self.integer()
        if value < 0:
            raise self._fail(f"{name}.count must be nonnegative; got {value}")
        remaining = len(self.data) - self.position
        if value > remaining:
            raise self._fail(
                f"{name}.count must fit the remaining source payload before allocation; got count={value}, remaining_bytes={remaining}"
            )
        return value

    def require_payload(self, count: int, name: str) -> None:
        remaining = len(self.data) - self.position
        if count < 0 or count > remaining:
            raise self._fail(
                f"{name}.count must fit the remaining source payload before traversal; got count={count}, remaining_bytes={remaining}"
            )

    def boolean(self) -> bool:
        value = self.integer()
        if value not in (0, 1):
            raise self._fail(f"{self.label}.flag must be 0 or 1; got {value}")
        return value == 1

    def regularity(self) -> str:
        found = _REGULARITY_RE.match(self.data, self.position)
        if found is None:
            raise self._fail(
                f"{self.label}.regularity must be one of {_REGULARITIES!r}; got {self.peek_word()!r}"
            )
        self.position = found.end()
        return found.group(1).decode("ascii")

    def line(self) -> str:
        end = self.data.find(b"\n", self.position)
        end = len(self.data) if end < 0 else end
        text = self.data[self.position : end].decode("ascii", "replace").strip()
        self.position = end + 1
        return text

    def peek_word(self) -> str:
        found = _WORD.match(self.data, self.position)
        return "" if found is None else found.group(1).decode("ascii", "replace")


@dataclass(frozen=True, slots=True)
class _Carrier:
    """Decoded curve/surface: a native carrier or a deferred refusal."""

    label: str
    value: AbstractCurve | AbstractSurfacePatch | None
    refusal: str | None = None
    trim: tuple[float, float] | None = None
    v_factor: float = 1.0
    parameter_factor: float = 1.0
    u_factor: float = 1.0
    surface_trim: tuple[float, float, float, float] | None = None


def _unsupported(label: str, reason: str) -> _Carrier:
    return _Carrier(label, None, reason)


def _expanded_knots(values: np.ndarray, multiplicities: list[int]) -> np.ndarray:
    return np.repeat(values, multiplicities)


class _GeometryReader:
    def __init__(self, scanner: _Scanner, factor: float) -> None:
        self.scanner = scanner
        self.factor = factor

    def _point(self, dimension: int) -> np.ndarray:
        return self.scanner.reals(dimension) * self.factor

    def _direction(self, dimension: int) -> np.ndarray:
        vector = self.scanner.reals(dimension)
        norm = float(np.linalg.norm(vector))
        if not norm > 0.0:
            raise self.scanner._fail(
                f"{self.scanner.label}.direction must have positive norm; got norm={norm!r}"
            )
        return vector if _unit_speed(vector) == 1.0 else vector / norm

    def _spline_poles(
        self, count: int, dimension: int, rational: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        self.scanner.require_payload(
            count * (dimension + int(rational)), self.scanner.label
        )
        points = []
        weights = []
        for _ in range(count):
            points.append(self._point(dimension))
            w = self.scanner.real() if rational else 1.0
            weights.append(w)
            if w <= 0.0:
                raise self.scanner._fail(
                    f"{self.scanner.label}.weights must be positive; got pole={len(weights) - 1}, weight={w!r}"
                )
        return np.asarray(points, dtype=np.float64), np.asarray(weights, dtype=np.float64)

    def _knots(self, count: int) -> tuple[np.ndarray, list[int]]:
        self.scanner.require_payload(count * 2, self.scanner.label)
        values = []
        multiplicities = []
        for _ in range(count):
            values.append(self.scanner.real())
            multiplicities.append(self.scanner.integer())
        if any(value < 1 for value in multiplicities):
            raise self.scanner._fail(
                f"{self.scanner.label}.multiplicities must be positive; got {multiplicities!r}"
            )
        self._require_payload_extent(sum(multiplicities), self.scanner.label)
        return np.asarray(values, dtype=np.float64), multiplicities

    def _spline_axis(
        self,
        values: np.ndarray,
        multiplicities: list[int],
        degree: int,
        poles: int,
        periodic: bool,
        label: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if np.any(np.diff(values) <= 0.0):
            raise self.scanner._fail(
                f"{label}.knots must strictly increase; got {values!r}"
            )
        if not periodic:
            if sum(multiplicities) != poles + degree + 1:
                raise self.scanner._fail(
                    f"{label}.multiplicities must sum to poles + degree + 1; got sum={sum(multiplicities)}, poles={poles}, degree={degree}"
                )
            return _expanded_knots(values, multiplicities), np.arange(poles)
        seam = multiplicities[0]
        if (
            seam != multiplicities[-1]
            or max(multiplicities) > degree
            or sum(multiplicities[:-1]) != poles
        ):
            raise self.scanner._fail(
                f"{label}.periodic_multiplicities must match at the seam, not exceed degree and sum without the final seam to poles; got multiplicities={multiplicities!r}, degree={degree}, poles={poles}"
            )
        padding = degree + 1 - seam
        total_knots = sum(multiplicities) + 2 * padding
        expanded_poles = total_knots - degree - 1
        self._require_payload_extent(total_knots + expanded_poles, label)
        base = _expanded_knots(values, multiplicities)
        period = float(values[-1] - values[0])
        before = base[:-seam][-padding:] - period
        after = base[seam:][:padding] + period
        expanded = np.concatenate((before, base, after))
        if not np.all(np.isfinite(expanded)):
            raise self.scanner._fail(
                f"{label}.expanded_knots must remain finite; got first={expanded[0]!r}, last={expanded[-1]!r}, period={period!r}"
            )
        return expanded, np.arange(expanded_poles) % poles

    def curve(self, dimension: int, label: str) -> _Carrier:
        scanner = self.scanner
        wrappers: list[tuple[int, Any, Any]] = []
        while True:
            kind = scanner.integer()
            if kind == 8:
                wrappers.append((kind, scanner.real(), scanner.real()))
                continue
            if kind == 9:
                distance = scanner.real() * self.factor
                direction = self._direction(3) if dimension == 3 else None
                wrappers.append((kind, distance, direction))
                continue
            match kind:
                case 1:
                    result = _Carrier(
                        label,
                        LineCurve(self._point(dimension), self._direction(dimension)),
                        parameter_factor=self.factor,
                    )
                case 2 | 3 | 4 | 5:
                    center = self._point(dimension)
                    normal = self._direction(3) if dimension == 3 else None
                    first, second = self._direction(dimension), self._direction(dimension)
                    if (
                        dimension == 3
                        and np.max(np.abs(np.cross(first, second) - normal)) > 1.0e-9
                    ):
                        raise scanner._fail(
                            f"{label}.frame must have cross(first_axis, second_axis) equal normal within 1e-9; got residual={np.max(np.abs(np.cross(first, second) - normal)):.17g}"
                        )
                    if kind == 2:
                        result = _Carrier(
                            label,
                            CircleCurve(
                                center, first, second, scanner.real() * self.factor
                            ),
                        )
                    elif kind == 4:
                        result = _Carrier(
                            label,
                            ParabolaCurve(
                                center,
                                first,
                                second,
                                scanner.real() * self.factor,
                            ),
                            parameter_factor=self.factor,
                        )
                    else:
                        major = scanner.real() * self.factor
                        minor = scanner.real() * self.factor
                        conic = (
                            EllipseCurve(center, first, second, major, minor)
                            if kind == 3
                            else HyperbolaCurve(center, first, second, major, minor)
                        )
                        result = _Carrier(label, conic)
                case 6:
                    rational = scanner.boolean()
                    degree = scanner.integer()
                    if not 1 <= degree <= 25:
                        raise scanner._fail(
                            f"{label}.degree must be between 1 and 25; got {degree}"
                        )
                    points, weights = self._spline_poles(degree + 1, dimension, rational)
                    knots = np.concatenate(
                        (
                            np.zeros(degree + 1, dtype=np.float64),
                            np.ones(degree + 1, dtype=np.float64),
                        )
                    )
                    result = _Carrier(label, BSplineCurve(points, weights, knots, degree))
                case 7:
                    rational, periodic = scanner.boolean(), scanner.boolean()
                    degree, poles, knots = (
                        scanner.integer(),
                        scanner.integer(),
                        scanner.integer(),
                    )
                    if not (1 <= degree <= 25 and poles > degree and knots >= 2):
                        raise scanner._fail(
                            f"{label}.spline_header must have degree in [1, 25], poles greater than degree and at least two distinct knots; got degree={degree}, poles={poles}, knots={knots}"
                        )
                    self._require_payload_extent(
                        poles * (dimension + 1) + 2 * knots, label
                    )
                    points, weights = self._spline_poles(poles, dimension, rational)
                    values, multiplicities = self._knots(knots)
                    expanded, indices = self._spline_axis(
                        values,
                        multiplicities,
                        degree,
                        poles,
                        periodic,
                        label,
                    )
                    self._require_payload_extent(
                        indices.size * (dimension + 1) + expanded.size, label
                    )
                    result = _Carrier(
                        label,
                        BSplineCurve(points[indices], weights[indices], expanded, degree),
                    )
                case _:
                    raise scanner._fail(
                        f"{label}.curve_kind must be between 1 and 9; got {kind}"
                    )
            break
        for kind, first, second in reversed(wrappers):
            if kind == 8:
                bounds = (
                    first * result.parameter_factor,
                    second * result.parameter_factor,
                )
                if not bounds[1] > bounds[0]:
                    raise scanner._fail(
                        f"{label}.trim must have increasing endpoints; got {bounds!r}"
                    )
                if result.trim is not None:
                    bounds = (
                        max(bounds[0], result.trim[0]),
                        min(bounds[1], result.trim[1]),
                    )
                    if not bounds[1] > bounds[0]:
                        raise scanner._fail(
                            f"{label}.trim must overlap its basis trim; got intersection={bounds!r}"
                        )
                result = _Carrier(
                    label,
                    result.value,
                    result.refusal,
                    bounds,
                    parameter_factor=result.parameter_factor,
                )
                continue
            if result.refusal is not None:
                result = _Carrier(
                    label,
                    None,
                    result.refusal,
                    result.trim,
                    parameter_factor=result.parameter_factor,
                )
                continue
            if not isinstance(result.value, AbstractCurve):
                raise scanner._fail(
                    f"{label}.offset_basis must be a curve; got {type(result.value).__name__}"
                )
            result = _Carrier(
                label,
                OffsetCurve(result.value, first, second),
                trim=result.trim,
                parameter_factor=result.parameter_factor,
            )
        return result

    def _require_payload_extent(self, count: int, label: str) -> None:
        remaining = len(self.scanner.data) - self.scanner.position
        if count < 0 or count > remaining:
            raise self.scanner._fail(
                f"{label}.declared_payload_count must fit remaining source bytes before allocation; got count={count}, remaining_bytes={remaining}"
            )

    def surface(self, label: str) -> _Carrier:
        scanner = self.scanner
        wrappers: list[tuple[int, Any]] = []
        while True:
            kind = scanner.integer()
            if kind == 10:
                wrappers.append((kind, tuple(float(value) for value in scanner.reals(4))))
                continue
            if kind == 11:
                wrappers.append((kind, scanner.real() * self.factor))
                continue
            match kind:
                case 1 | 2 | 3 | 4 | 5:
                    result = self._analytic_surface(kind, label)
                case 6 | 7:
                    result = self._swept_surface(kind, label)
                case 8 | 9:
                    result = self._spline_surface(kind, label)
                case _:
                    raise scanner._fail(
                        f"{label}.surface_kind must be between 1 and 11; got {kind}"
                    )
            break
        for kind, value in reversed(wrappers):
            if kind == 10:
                u0, u1, v0, v1 = value
                bounds = (
                    float(u0 * result.u_factor),
                    float(u1 * result.u_factor),
                    float(v0 * result.v_factor),
                    float(v1 * result.v_factor),
                )
                if result.surface_trim is not None:
                    inner = result.surface_trim
                    bounds = (
                        max(bounds[0], inner[0]),
                        min(bounds[1], inner[1]),
                        max(bounds[2], inner[2]),
                        min(bounds[3], inner[3]),
                    )
                if not bounds[1] > bounds[0] or not bounds[3] > bounds[2]:
                    raise scanner._fail(
                        f"{label}.surface_trim must have increasing bounds on both axes after basis intersection; got {bounds!r}"
                    )
                result = _Carrier(
                    label,
                    result.value,
                    result.refusal,
                    u_factor=result.u_factor,
                    v_factor=result.v_factor,
                    surface_trim=bounds,
                )
                continue
            if result.value is None:
                result = _unsupported(
                    label,
                    f"{label}.offset_basis must decode to a supported surface; got {result.refusal!r}",
                )
                continue
            if not isinstance(result.value, AbstractSurfacePatch):
                raise scanner._fail(
                    f"{label}.offset_basis must be a surface; got {type(result.value).__name__}"
                )
            result = _Carrier(
                label,
                OffsetSurface(result.value, value),
                u_factor=result.u_factor,
                v_factor=result.v_factor,
                surface_trim=result.surface_trim,
            )
        return result

    def _analytic_surface(self, kind: int, label: str) -> _Carrier:
        scanner = self.scanner
        origin = self._point(3)
        axis, first, second = (self._direction(3) for _ in range(3))
        cross = np.cross(first, second)
        if min(np.max(np.abs(cross - axis)), np.max(np.abs(cross + axis))) > 1.0e-9:
            raise scanner._fail(
                f"{label}.frame must have cross(first_axis, second_axis) equal axis or its negative within 1e-9; got residual={min(np.max(np.abs(cross - axis)), np.max(np.abs(cross + axis))):.17g}"
            )
        match kind:
            case 1:
                return _Carrier(
                    label,
                    PlanePatch(origin, first, second),
                    u_factor=self.factor,
                    v_factor=self.factor,
                )
            case 2:
                radius = scanner.real() * self.factor
                return _Carrier(
                    label,
                    CylinderPatch(origin, first, second, axis, radius),
                    v_factor=self.factor,
                )
            case 3:
                radius, angle = scanner.real() * self.factor, scanner.real()
                return _Carrier(
                    label,
                    ConePatch(origin, first, second, axis, radius, angle),
                    v_factor=self.factor * cos(angle),
                )
            case 4:
                radius = scanner.real() * self.factor
                return _Carrier(label, SpherePatch(origin, first, second, axis, radius))
            case 5:
                major, minor = scanner.real() * self.factor, scanner.real() * self.factor
                return _Carrier(
                    label, TorusPatch(origin, first, second, axis, major, minor)
                )
            case _:
                raise scanner._fail(
                    f"{label}.analytic_surface_kind must be between 1 and 5; got {kind}"
                )

    def _swept_surface(self, kind: int, label: str) -> _Carrier:
        scanner = self.scanner
        match kind:
            case 6:
                direction = self._direction(3)
                basis = self.curve(3, label)
                if basis.value is None:
                    return _unsupported(
                        label,
                        f"{label}.extrusion_basis must decode to a supported curve; got {basis.refusal!r}",
                    )
                if not isinstance(basis.value, AbstractCurve):
                    raise scanner._fail(
                        f"{label}.extrusion_basis must be a curve; got {type(basis.value).__name__}"
                    )
                return _Carrier(
                    label,
                    ExtrusionSurface(basis.value, direction),
                    u_factor=basis.parameter_factor,
                    v_factor=self.factor,
                    surface_trim=None
                    if basis.trim is None
                    else (basis.trim[0], basis.trim[1], -np.inf, np.inf),
                )
            case 7:
                origin, direction = self._point(3), self._direction(3)
                basis = self.curve(3, label)
                if basis.value is None:
                    return _unsupported(
                        label,
                        f"{label}.revolution_basis must decode to a supported curve; got {basis.refusal!r}",
                    )
                if not isinstance(basis.value, AbstractCurve):
                    raise scanner._fail(
                        f"{label}.revolution_basis must be a curve; got {type(basis.value).__name__}"
                    )
                return _Carrier(
                    label,
                    RevolutionSurface(basis.value, origin, direction),
                    v_factor=basis.parameter_factor,
                    surface_trim=None
                    if basis.trim is None
                    else (-np.inf, np.inf, basis.trim[0], basis.trim[1]),
                )
            case _:
                raise scanner._fail(
                    f"{label}.swept_surface_kind must be 6 or 7; got {kind}"
                )

    def _spline_surface(self, kind: int, label: str) -> _Carrier:
        scanner = self.scanner
        match kind:
            case 8:
                u_rational, v_rational = scanner.boolean(), scanner.boolean()
                u_degree, v_degree = scanner.integer(), scanner.integer()
                if not (1 <= u_degree <= 25 and 1 <= v_degree <= 25):
                    raise scanner._fail(
                        f"{label}.degrees must each be between 1 and 25; got u={u_degree}, v={v_degree}"
                    )
                count = (u_degree + 1) * (v_degree + 1)
                points, weights = self._spline_poles(count, 3, u_rational or v_rational)
                u_knots = np.repeat(
                    np.asarray((0.0, 1.0), dtype=np.float64), u_degree + 1
                )
                v_knots = np.repeat(
                    np.asarray((0.0, 1.0), dtype=np.float64), v_degree + 1
                )
                return _Carrier(
                    label,
                    BSplineSurfacePatch(
                        points.reshape(u_degree + 1, v_degree + 1, 3),
                        weights.reshape(u_degree + 1, v_degree + 1),
                        u_knots,
                        v_knots,
                        u_degree,
                        v_degree,
                        control_point_ids=np.arange(count).reshape(
                            u_degree + 1, v_degree + 1
                        ),
                    ),
                )
            case 9:
                u_rational, v_rational = scanner.boolean(), scanner.boolean()
                u_periodic, v_periodic = scanner.boolean(), scanner.boolean()
                u_degree, v_degree = scanner.integer(), scanner.integer()
                u_poles, v_poles = scanner.integer(), scanner.integer()
                u_count, v_count = scanner.integer(), scanner.integer()
                if not (
                    1 <= u_degree <= 25
                    and 1 <= v_degree <= 25
                    and u_poles > u_degree
                    and v_poles > v_degree
                    and u_count >= 2
                    and v_count >= 2
                ):
                    raise scanner._fail(
                        f"{label}.spline_header must have degrees in [1, 25], pole counts above degrees and at least two distinct knots per axis; got degrees={(u_degree, v_degree)!r}, poles={(u_poles, v_poles)!r}, knots={(u_count, v_count)!r}"
                    )
                self._require_payload_extent(
                    u_poles * v_poles * 4 + 2 * (u_count + v_count), label
                )
                points, weights = self._spline_poles(
                    u_poles * v_poles, 3, u_rational or v_rational
                )
                u_values, u_multiplicities = self._knots(u_count)
                v_values, v_multiplicities = self._knots(v_count)
                u_expanded, u_indices = self._spline_axis(
                    u_values, u_multiplicities, u_degree, u_poles, u_periodic, label
                )
                v_expanded, v_indices = self._spline_axis(
                    v_values, v_multiplicities, v_degree, v_poles, v_periodic, label
                )
                self._require_payload_extent(
                    u_indices.size * v_indices.size * 4
                    + u_expanded.size
                    + v_expanded.size,
                    label,
                )
                grid = points.reshape(u_poles, v_poles, 3)
                weight_grid = weights.reshape(u_poles, v_poles)
                return _Carrier(
                    label,
                    BSplineSurfacePatch(
                        grid[u_indices[:, None], v_indices[None, :]],
                        weight_grid[u_indices[:, None], v_indices[None, :]],
                        u_expanded,
                        v_expanded,
                        u_degree,
                        v_degree,
                        control_point_ids=np.arange(
                            u_indices.size * v_indices.size
                        ).reshape(u_indices.size, v_indices.size),
                    ),
                )
            case _:
                raise scanner._fail(
                    f"{label}.spline_surface_kind must be 8 or 9; got {kind}"
                )


@dataclass(frozen=True, slots=True)
class _Reference:
    orientation: str
    number: int
    location: int


@dataclass(frozen=True, slots=True)
class _CurveRepresentation:
    kind: int
    curve: int
    second: int
    surface: int
    location: int
    first: float
    last: float


@dataclass(slots=True)
class _TShape:
    kind: str
    number: int
    tolerance: float | None = None
    point: np.ndarray | None = None
    same_parameter: bool = True
    same_range: bool = True
    degenerated: bool = False
    representations: list[_CurveRepresentation] = field(default_factory=list)
    surface: int = 0
    surface_location: int = 0
    children: tuple[_Reference, ...] = ()

    @property
    def label(self) -> str:
        return f"TShapes#{self.number} {self.kind}"


@dataclass(slots=True)
class _Decoded:
    version: BRepTextVersion
    locations: list[RigidPlacement]
    curves2d: list[_Carrier]
    curves: list[_Carrier]
    surfaces: list[_Carrier]
    shapes: dict[int, _TShape]
    root: _Reference
    derived: dict[str, int]
    native_reachable: np.ndarray | None = None
    native_free_shape: np.ndarray | None = None


def _read_locations(scanner: _Scanner, factor: float) -> list[RigidPlacement]:
    locations = [RigidPlacement.identity()]
    for index in range(1, scanner.count("Locations") + 1):
        scanner.label = f"Locations#{index}"
        kind = scanner.integer()
        if kind == 1:
            matrix = scanner.reals(12).reshape(3, 4)
            matrix[:, 3] *= factor
            locations.append(RigidPlacement.from_matrix(matrix, scanner.label))
        elif kind == 2:
            placement = RigidPlacement.identity()
            factor_index = scanner.integer()
            while factor_index != 0:
                power = scanner.integer()
                if not 0 < factor_index < index:
                    raise refuse(
                        "dangling-reference",
                        scanner.label,
                        f"{scanner.label}.factor_reference must lie between 1 and {index - 1}; got {factor_index}",
                    )
                placement = locations[factor_index].power(power).compose(placement)
                factor_index = scanner.integer()
            locations.append(placement)
        else:
            raise scanner._fail(
                f"{scanner.label}.location_kind must be 1 or 2; got {kind}"
            )
    return locations


def _skip_derived(scanner: _Scanner) -> dict[str, int]:
    derived = {}
    count = scanner.count("Polygon3D")
    for index in range(count):
        scanner.label = f"Polygon3D#{index + 1}"
        nodes, has_parameters = scanner.integer(), scanner.boolean()
        if nodes < 0:
            raise scanner._fail(f"{scanner.label}.nodes must be nonnegative; got {nodes}")
        scanner.real()
        scanner.reals(3 * nodes + (nodes if has_parameters else 0))
    derived["Polygon3D"] = count
    count = scanner.count("PolygonOnTriangulations")
    for index in range(count):
        scanner.label = f"PolygonOnTriangulations#{index + 1}"
        nodes = scanner.integer()
        if nodes < 0:
            raise scanner._fail(f"{scanner.label}.nodes must be nonnegative; got {nodes}")
        scanner.require_payload(nodes, scanner.label)
        for _ in range(nodes):
            scanner.integer()
        scanner.keyword("p")
        scanner.real()
        if scanner.boolean():
            scanner.reals(nodes)
    derived["PolygonOnTriangulations"] = count
    return derived


def _skip_triangulations(scanner: _Scanner, version: BRepTextVersion) -> int:
    count = scanner.count("Triangulations")
    for index in range(count):
        scanner.label = f"Triangulations#{index + 1}"
        nodes, triangles, has_uv = scanner.integer(), scanner.integer(), scanner.boolean()
        has_normals = scanner.boolean() if version == "V3" else False
        if nodes < 0 or triangles < 0:
            raise scanner._fail(
                f"{scanner.label}.sizes must be nonnegative; got nodes={nodes}, triangles={triangles}"
            )
        scanner.require_payload(3 * triangles, scanner.label)
        scanner.real()
        scanner.reals(3 * nodes + (2 * nodes if has_uv else 0))
        for _ in range(3 * triangles):
            scanner.integer()
        if has_normals:
            scanner.reals(3 * nodes)
    return count


def _read_tolerance(scanner: _Scanner) -> float:
    tolerance = scanner.real()
    if tolerance < 0.0:
        raise scanner._fail(
            f"{scanner.label}.tolerance must be nonnegative; got {tolerance!r}"
        )
    return tolerance


def _read_edge_geometry(
    scanner: _Scanner, shape: _TShape, version: BRepTextVersion
) -> None:
    shape.tolerance = _read_tolerance(scanner)
    shape.same_parameter = scanner.boolean()
    shape.same_range = scanner.boolean()
    shape.degenerated = scanner.boolean()
    while True:
        kind = scanner.integer()
        match kind:
            case 0:
                return
            case 1:
                curve, location = scanner.integer(), scanner.integer()
                first, last = scanner.real(), scanner.real()
                shape.representations.append(
                    _CurveRepresentation(1, curve, 0, 0, location, first, last)
                )
            case 2 | 3:
                curve = scanner.integer()
                second = 0
                if kind == 3:
                    second = scanner.integer()
                    scanner.regularity()
                surface, location = scanner.integer(), scanner.integer()
                first, last = scanner.real(), scanner.real()
                if version == "V2":
                    scanner.reals(4)
                shape.representations.append(
                    _CurveRepresentation(
                        kind, curve, second, surface, location, first, last
                    )
                )
            case 4:
                scanner.regularity()
                scanner.integer(), scanner.integer(), scanner.integer(), scanner.integer()
            case 5:
                scanner.integer(), scanner.integer()
            case 6 | 7:
                scanner.integer()
                if kind == 7:
                    scanner.integer()
                scanner.integer(), scanner.integer()
            case _:
                raise scanner._fail(
                    f"{shape.label}.representation_kind must be between 0 and 7; got {kind}"
                )


def _read_shape_geometry(
    scanner: _Scanner, shape: _TShape, version: BRepTextVersion, factor: float
) -> None:
    match shape.kind:
        case "Ve":
            shape.tolerance = _read_tolerance(scanner)
            shape.point = scanner.reals(3) * factor
            while True:
                scanner.real()
                kind = scanner.integer()
                match kind:
                    case 0:
                        break
                    case 1:
                        scanner.integer()
                    case 2:
                        scanner.integer(), scanner.integer()
                    case 3:
                        scanner.real()
                        scanner.integer()
                    case _:
                        raise scanner._fail(
                            f"{shape.label}.representation_kind must be between 0 and 3; got {kind}"
                        )
                scanner.integer()
        case "Ed":
            _read_edge_geometry(scanner, shape, version)
        case "Fa":
            scanner.boolean()
            shape.tolerance = _read_tolerance(scanner)
            shape.surface, shape.surface_location = scanner.integer(), scanner.integer()
            if scanner.peek_word() == "2":
                scanner.integer(), scanner.integer()
        case _:
            pass


def _read_shapes(
    scanner: _Scanner, version: BRepTextVersion, factor: float
) -> dict[int, _TShape]:
    count = scanner.count("TShapes")
    scanner.require_payload(count * _MINIMUM_TSHAPE_BYTES, "TShapes")
    shapes: dict[int, _TShape] = {}
    for position in range(count):
        number = count - position
        scanner.label = f"TShapes#{number}"
        kind = scanner.word()
        if kind not in _KINDS:
            raise scanner._fail(
                f"{scanner.label}.shape_kind must be one of {_KINDS!r}; got {kind!r}"
            )
        shape = _TShape(kind, number)
        scanner.label = shape.label
        _read_shape_geometry(scanner, shape, version, factor)
        flags = scanner.word()
        if len(flags) != 7 or set(flags) - {"0", "1"}:
            raise scanner._fail(
                f"{shape.label}.flags must contain seven binary digits; got {flags!r}"
            )
        children = []
        while scanner.peek_word() != "*":
            children.append(_read_reference(scanner, count, number))
        scanner.keyword("*")
        shape.children = tuple(children)
        shapes[number] = shape
    return shapes


def _read_reference(scanner: _Scanner, count: int, owner: int | None) -> _Reference:
    token = scanner.word()
    orientation, digits = token[:1], token[1:]
    if orientation not in ("+", "-", "i", "e") or not digits.isdigit():
        raise scanner._fail(
            f"{scanner.label}.reference must contain an orientation and unsigned shape number; got {token!r}"
        )
    number = int(digits)
    location = scanner.integer()
    if not 0 < number <= count:
        raise refuse(
            "dangling-reference",
            scanner.label,
            f"{scanner.label}.shape_reference must lie between 1 and {count}; got {number}",
        )
    if owner is not None and number <= owner:
        raise refuse(
            "cyclic-reference",
            scanner.label,
            f"{scanner.label}.shape_reference must be greater than owner={owner} in reverse declaration order; got {number}",
        )
    return _Reference(orientation, number, location)


_NATIVE_VERSIONS: dict[int, BRepTextVersion] = {1: "V1", 2: "V2", 3: "V3"}
_NATIVE_ORIENTATIONS: tuple[str, ...] = ("+", "-", "i", "e")


def _native_direction(vec: np.ndarray, label: str) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not norm > 0.0:
        raise refuse(
            "malformed",
            label,
            f"{label}.direction must have positive norm; got norm={norm!r}",
        )
    return vec if _unit_speed(vec) == 1.0 else vec / norm


def _native_spline_axis(
    values: np.ndarray,
    multiplicities: list[int],
    degree: int,
    poles: int,
    periodic: bool,
    label: str,
    payload_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    if np.any(np.diff(values) <= 0.0):
        raise refuse(
            "malformed", label, f"{label}.knots must strictly increase; got {values!r}"
        )
    if not periodic:
        if sum(multiplicities) != poles + degree + 1:
            raise refuse(
                "malformed",
                label,
                f"{label}.multiplicities must sum to poles + degree + 1; got sum={sum(multiplicities)}, poles={poles}, degree={degree}",
            )
        return _expanded_knots(values, multiplicities), np.arange(poles)
    seam = multiplicities[0]
    if (
        seam != multiplicities[-1]
        or max(multiplicities) > degree
        or sum(multiplicities[:-1]) != poles
    ):
        raise refuse(
            "malformed",
            label,
            f"{label}.periodic_multiplicities must match at the seam, not exceed degree and sum without the final seam to poles; got multiplicities={multiplicities!r}, degree={degree}, poles={poles}",
        )
    padding = degree + 1 - seam
    total_knots = sum(multiplicities) + 2 * padding
    expanded_poles = total_knots - degree - 1
    if total_knots + expanded_poles > payload_len:
        raise refuse(
            "malformed",
            label,
            f"{label}.declared_payload_count exceeds source payload bytes",
        )
    base = _expanded_knots(values, multiplicities)
    period = float(values[-1] - values[0])
    before = base[:-seam][-padding:] - period
    after = base[seam:][:padding] + period
    expanded = np.concatenate((before, base, after))
    if not np.all(np.isfinite(expanded)):
        raise refuse(
            "malformed",
            label,
            f"{label}.expanded_knots must remain finite; got first={expanded[0]!r}, last={expanded[-1]!r}, period={period!r}",
        )
    return expanded, np.arange(expanded_poles) % poles


def _hydrate_native_curve(
    row: np.void,
    native: _native_codecs.NativeBrepTextParsed,
    factor: float,
    label: str,
    payload_len: int,
) -> _Carrier:
    kind = int(row["kind"])
    dim = int(row["dimension"])
    r_off = int(row["real_offset"])
    r_cnt = int(row["real_count"])
    i_off = int(row["int_offset"])
    i_cnt = int(row["int_count"])
    reals = native.real_arena[r_off : r_off + r_cnt]
    ints = native.int_arena[i_off : i_off + i_cnt]

    match kind:
        case 1:
            pt = reals[:dim] * factor
            direction = _native_direction(reals[dim : 2 * dim], label)
            result = _Carrier(label, LineCurve(pt, direction), parameter_factor=factor)
        case 2 | 3 | 4 | 5:
            center = reals[:dim] * factor
            if dim == 3:
                normal = _native_direction(reals[3:6], label)
                first = _native_direction(reals[6:9], label)
                second = _native_direction(reals[9:12], label)
                p_start = 12
                if np.max(np.abs(np.cross(first, second) - normal)) > 1.0e-9:
                    raise refuse(
                        "malformed",
                        label,
                        f"{label}.frame must have cross(first_axis, second_axis) equal normal within 1e-9",
                    )
            else:
                first = _native_direction(reals[2:4], label)
                second = _native_direction(reals[4:6], label)
                p_start = 6
            if kind == 2:
                result = _Carrier(
                    label,
                    CircleCurve(center, first, second, float(reals[p_start]) * factor),
                )
            elif kind == 4:
                result = _Carrier(
                    label,
                    ParabolaCurve(center, first, second, float(reals[p_start]) * factor),
                    parameter_factor=factor,
                )
            else:
                major = float(reals[p_start]) * factor
                minor = float(reals[p_start + 1]) * factor
                conic = (
                    EllipseCurve(center, first, second, major, minor)
                    if kind == 3
                    else HyperbolaCurve(center, first, second, major, minor)
                )
                result = _Carrier(label, conic)
        case 6:
            rational = bool(row["rational"])
            degree = int(row["degree"])
            poles = int(row["pole_count"])
            stride = dim + (1 if rational else 0)
            packed = reals[: poles * stride].reshape((poles, stride))
            points = packed[:, :dim] * factor
            weights = (
                packed[:, dim].copy() if rational else np.ones((poles,), dtype=np.float64)
            )
            knots = np.concatenate(
                (
                    np.zeros(degree + 1, dtype=np.float64),
                    np.ones(degree + 1, dtype=np.float64),
                )
            )
            result = _Carrier(label, BSplineCurve(points, weights, knots, degree))
        case 7:
            rational = bool(row["rational"])
            periodic = bool(row["periodic"])
            degree = int(row["degree"])
            poles = int(row["pole_count"])
            knots_n = int(row["knot_count"])
            stride = dim + (1 if rational else 0)
            pole_reals = poles * stride
            packed = reals[:pole_reals].reshape((poles, stride))
            points = packed[:, :dim] * factor
            weights = (
                packed[:, dim].copy() if rational else np.ones((poles,), dtype=np.float64)
            )
            knot_vals = reals[pole_reals : pole_reals + knots_n]
            mults = [int(v) for v in ints.tolist()]
            expanded, indices = _native_spline_axis(
                knot_vals, mults, degree, poles, periodic, label, payload_len
            )
            result = _Carrier(
                label, BSplineCurve(points[indices], weights[indices], expanded, degree)
            )
        case _:
            raise refuse(
                "malformed",
                label,
                f"{label}.curve_kind must be between 1 and 9; got {kind}",
            )

    w_off = int(row["wrapper_offset"])
    w_cnt = int(row["wrapper_count"])
    for wi in range(w_off + w_cnt - 1, w_off - 1, -1):
        wrow = native.curve_wrappers[wi]
        wkind = int(wrow["kind"])
        if wkind == 8:
            bounds = (
                float(wrow["param0"]) * result.parameter_factor,
                float(wrow["param1"]) * result.parameter_factor,
            )
            if not bounds[1] > bounds[0]:
                raise refuse(
                    "malformed",
                    label,
                    f"{label}.trim must have increasing endpoints; got {bounds!r}",
                )
            if result.trim is not None:
                bounds = (
                    max(bounds[0], result.trim[0]),
                    min(bounds[1], result.trim[1]),
                )
                if not bounds[1] > bounds[0]:
                    raise refuse(
                        "malformed",
                        label,
                        f"{label}.trim must overlap its basis trim; got intersection={bounds!r}",
                    )
            result = _Carrier(
                label,
                result.value,
                result.refusal,
                bounds,
                parameter_factor=result.parameter_factor,
            )
        else:
            dist = float(wrow["param0"]) * factor
            wdir = (
                _native_direction(np.asarray(wrow["direction"], dtype=np.float64), label)
                if int(wrow["has_direction"]) != 0
                else None
            )
            if result.refusal is not None:
                result = _Carrier(
                    label,
                    None,
                    result.refusal,
                    result.trim,
                    parameter_factor=result.parameter_factor,
                )
            elif not isinstance(result.value, AbstractCurve):
                raise refuse(
                    "malformed",
                    label,
                    f"{label}.offset_basis must be a curve; got {type(result.value).__name__}",
                )
            else:
                result = _Carrier(
                    label,
                    OffsetCurve(result.value, dist, wdir),
                    trim=result.trim,
                    parameter_factor=result.parameter_factor,
                )
    return result


def _hydrate_native_surface(
    row: np.void,
    native: _native_codecs.NativeBrepTextParsed,
    factor: float,
    label: str,
    payload_len: int,
) -> _Carrier:
    kind = int(row["kind"])
    r_off = int(row["real_offset"])
    r_cnt = int(row["real_count"])
    i_off = int(row["int_offset"])
    i_cnt = int(row["int_count"])
    reals = native.real_arena[r_off : r_off + r_cnt]
    ints = native.int_arena[i_off : i_off + i_cnt]

    match kind:
        case 1 | 2 | 3 | 4 | 5:
            origin = reals[0:3] * factor
            axis = _native_direction(reals[3:6], label)
            first = _native_direction(reals[6:9], label)
            second = _native_direction(reals[9:12], label)
            cross = np.cross(first, second)
            if min(np.max(np.abs(cross - axis)), np.max(np.abs(cross + axis))) > 1.0e-9:
                raise refuse(
                    "malformed",
                    label,
                    f"{label}.frame must have cross(first_axis, second_axis) equal axis or its negative within 1e-9",
                )
            match kind:
                case 1:
                    result = _Carrier(
                        label,
                        PlanePatch(origin, first, second),
                        u_factor=factor,
                        v_factor=factor,
                    )
                case 2:
                    result = _Carrier(
                        label,
                        CylinderPatch(
                            origin, first, second, axis, float(reals[12]) * factor
                        ),
                        v_factor=factor,
                    )
                case 3:
                    radius = float(reals[12]) * factor
                    angle = float(reals[13])
                    result = _Carrier(
                        label,
                        ConePatch(origin, first, second, axis, radius, angle),
                        v_factor=factor * cos(angle),
                    )
                case 4:
                    result = _Carrier(
                        label,
                        SpherePatch(
                            origin, first, second, axis, float(reals[12]) * factor
                        ),
                    )
                case 5:
                    result = _Carrier(
                        label,
                        TorusPatch(
                            origin,
                            first,
                            second,
                            axis,
                            float(reals[12]) * factor,
                            float(reals[13]) * factor,
                        ),
                    )
                case _:
                    raise refuse(
                        "malformed", label, f"Invalid analytic surface kind {kind}"
                    )
        case 6:
            direction = _native_direction(reals[0:3], label)
            basis = _hydrate_native_curve(
                native.swept_curves[int(row["swept_curve_index"])],
                native,
                factor,
                label,
                payload_len,
            )
            if basis.value is None:
                result = _unsupported(
                    label,
                    f"{label}.extrusion_basis must decode to a supported curve; got {basis.refusal!r}",
                )
            elif not isinstance(basis.value, AbstractCurve):
                raise refuse(
                    "malformed", label, f"{label}.extrusion_basis must be a curve"
                )
            else:
                result = _Carrier(
                    label,
                    ExtrusionSurface(basis.value, direction),
                    u_factor=basis.parameter_factor,
                    v_factor=factor,
                    surface_trim=None
                    if basis.trim is None
                    else (basis.trim[0], basis.trim[1], -np.inf, np.inf),
                )
        case 7:
            origin = reals[0:3] * factor
            direction = _native_direction(reals[3:6], label)
            basis = _hydrate_native_curve(
                native.swept_curves[int(row["swept_curve_index"])],
                native,
                factor,
                label,
                payload_len,
            )
            if basis.value is None:
                result = _unsupported(
                    label,
                    f"{label}.revolution_basis must decode to a supported curve; got {basis.refusal!r}",
                )
            elif not isinstance(basis.value, AbstractCurve):
                raise refuse(
                    "malformed", label, f"{label}.revolution_basis must be a curve"
                )
            else:
                result = _Carrier(
                    label,
                    RevolutionSurface(basis.value, origin, direction),
                    v_factor=basis.parameter_factor,
                    surface_trim=None
                    if basis.trim is None
                    else (-np.inf, np.inf, basis.trim[0], basis.trim[1]),
                )
        case 8:
            rational = bool(row["u_rational"]) or bool(row["v_rational"])
            u_deg = int(row["u_degree"])
            v_deg = int(row["v_degree"])
            count = (u_deg + 1) * (v_deg + 1)
            stride = 4 if rational else 3
            packed = reals[: count * stride].reshape((count, stride))
            points = packed[:, :3] * factor
            weights = (
                packed[:, 3].copy() if rational else np.ones((count,), dtype=np.float64)
            )
            u_knots = np.repeat(np.asarray((0.0, 1.0), dtype=np.float64), u_deg + 1)
            v_knots = np.repeat(np.asarray((0.0, 1.0), dtype=np.float64), v_deg + 1)
            result = _Carrier(
                label,
                BSplineSurfacePatch(
                    points.reshape(u_deg + 1, v_deg + 1, 3),
                    weights.reshape(u_deg + 1, v_deg + 1),
                    u_knots,
                    v_knots,
                    u_deg,
                    v_deg,
                    control_point_ids=np.arange(count).reshape(u_deg + 1, v_deg + 1),
                ),
            )
        case 9:
            rational = bool(row["u_rational"]) or bool(row["v_rational"])
            u_per = bool(row["u_periodic"])
            v_per = bool(row["v_periodic"])
            u_deg = int(row["u_degree"])
            v_deg = int(row["v_degree"])
            u_poles = int(row["u_poles"])
            v_poles = int(row["v_poles"])
            u_cnt = int(row["u_knots"])
            v_cnt = int(row["v_knots"])
            p_total = u_poles * v_poles
            stride = 4 if rational else 3
            p_reals = p_total * stride
            packed = reals[:p_reals].reshape((p_total, stride))
            points = packed[:, :3] * factor
            weights = (
                packed[:, 3].copy() if rational else np.ones((p_total,), dtype=np.float64)
            )
            u_vals = reals[p_reals : p_reals + u_cnt]
            v_vals = reals[p_reals + u_cnt : p_reals + u_cnt + v_cnt]
            u_mults = [int(v) for v in ints[:u_cnt].tolist()]
            v_mults = [int(v) for v in ints[u_cnt : u_cnt + v_cnt].tolist()]
            u_exp, u_idx = _native_spline_axis(
                u_vals, u_mults, u_deg, u_poles, u_per, label, payload_len
            )
            v_exp, v_idx = _native_spline_axis(
                v_vals, v_mults, v_deg, v_poles, v_per, label, payload_len
            )
            if u_idx.size * v_idx.size * 4 + u_exp.size + v_exp.size > payload_len:
                raise refuse(
                    "malformed",
                    label,
                    f"{label}.declared_payload_count exceeds source payload bytes",
                )
            grid = points.reshape(u_poles, v_poles, 3)
            wgrid = weights.reshape(u_poles, v_poles)
            result = _Carrier(
                label,
                BSplineSurfacePatch(
                    grid[u_idx[:, None], v_idx[None, :]],
                    wgrid[u_idx[:, None], v_idx[None, :]],
                    u_exp,
                    v_exp,
                    u_deg,
                    v_deg,
                    control_point_ids=np.arange(u_idx.size * v_idx.size).reshape(
                        u_idx.size, v_idx.size
                    ),
                ),
            )
        case _:
            raise refuse(
                "malformed",
                label,
                f"{label}.surface_kind must be between 1 and 11; got {kind}",
            )

    w_off = int(row["wrapper_offset"])
    w_cnt = int(row["wrapper_count"])
    for wi in range(w_off + w_cnt - 1, w_off - 1, -1):
        wrow = native.surface_wrappers[wi]
        wkind = int(wrow["kind"])
        if wkind == 10:
            p = wrow["params"]
            bounds = (
                float(p[0]) * result.u_factor,
                float(p[1]) * result.u_factor,
                float(p[2]) * result.v_factor,
                float(p[3]) * result.v_factor,
            )
            if result.surface_trim is not None:
                inner = result.surface_trim
                bounds = (
                    max(bounds[0], inner[0]),
                    min(bounds[1], inner[1]),
                    max(bounds[2], inner[2]),
                    min(bounds[3], inner[3]),
                )
            if not bounds[1] > bounds[0] or not bounds[3] > bounds[2]:
                raise refuse(
                    "malformed",
                    label,
                    f"{label}.surface_trim must have increasing bounds on both axes after basis intersection; got {bounds!r}",
                )
            result = _Carrier(
                label,
                result.value,
                result.refusal,
                u_factor=result.u_factor,
                v_factor=result.v_factor,
                surface_trim=bounds,
            )
        else:
            dist = float(wrow["params"][0]) * factor
            if result.value is None:
                result = _unsupported(
                    label,
                    f"{label}.offset_basis must decode to a supported surface; got {result.refusal!r}",
                )
            elif not isinstance(result.value, AbstractSurfacePatch):
                raise refuse(
                    "malformed", label, f"{label}.offset_basis must be a surface"
                )
            else:
                result = _Carrier(
                    label,
                    OffsetSurface(result.value, dist),
                    u_factor=result.u_factor,
                    v_factor=result.v_factor,
                    surface_trim=result.surface_trim,
                )
    return result


def _decode_native(data: bytes, factor: float) -> _Decoded | None:
    native = _native_codecs.brep_text_parse(data)
    if native is None:
        return None
    if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
        reason = (
            "dangling-reference"
            if native.error_kind is _native_codecs.MeshIoErrorKind.DANGLING_REF
            else "cyclic-reference"
            if native.error_kind is _native_codecs.MeshIoErrorKind.CYCLIC_REF
            else "malformed"
        )
        raise refuse(reason, native.error_entity or "header", native.error_message)

    payload_len = len(data)
    version = _NATIVE_VERSIONS[native.version]
    locations = [RigidPlacement.identity()]
    for idx, lrow in enumerate(native.locations, start=1):
        lbl = f"Locations#{idx}"
        if int(lrow["kind"]) == 1:
            mat = np.asarray(lrow["matrix"], dtype=np.float64).reshape((3, 4)).copy()
            mat[:, 3] *= factor
            locations.append(RigidPlacement.from_matrix(mat, lbl))
        else:
            placement = RigidPlacement.identity()
            f_off = int(lrow["factor_offset"])
            f_cnt = int(lrow["factor_count"])
            for j in range(f_off, f_off + f_cnt):
                frow = native.location_factors[j]
                placement = (
                    locations[int(frow["factor_index"])]
                    .power(int(frow["power"]))
                    .compose(placement)
                )
            locations.append(placement)

    curves2d = [
        _hydrate_native_curve(row, native, 1.0, f"Curve2ds#{i + 1}", payload_len)
        for i, row in enumerate(native.curves2d)
    ]
    curves = [
        _hydrate_native_curve(row, native, factor, f"Curves#{i + 1}", payload_len)
        for i, row in enumerate(native.curves3d)
    ]
    surfaces = [
        _hydrate_native_surface(row, native, factor, f"Surfaces#{i + 1}", payload_len)
        for i, row in enumerate(native.surfaces)
    ]
    derived = {
        "Polygon3D": native.derived_polygon3d,
        "PolygonOnTriangulations": native.derived_polygon_on_tri,
        "Triangulations": native.derived_triangulations,
    }
    shapes: dict[int, _TShape] = {}
    for trow in native.tshapes:
        number = int(trow["number"])
        kind = _KINDS[int(trow["kind"])]
        r_off = int(trow["rep_offset"])
        r_cnt = int(trow["rep_count"])
        reps = [
            _CurveRepresentation(
                int(native.reps[j]["kind"]),
                int(native.reps[j]["curve"]),
                int(native.reps[j]["second"]),
                int(native.reps[j]["surface"]),
                int(native.reps[j]["location"]),
                float(native.reps[j]["first"]),
                float(native.reps[j]["last"]),
            )
            for j in range(r_off, r_off + r_cnt)
        ]
        c_off = int(trow["child_offset"])
        c_cnt = int(trow["child_count"])
        children = tuple(
            _Reference(
                _NATIVE_ORIENTATIONS[int(native.children[j]["orientation"])],
                int(native.children[j]["number"]),
                int(native.children[j]["location"]),
            )
            for j in range(c_off, c_off + c_cnt)
        )
        shapes[number] = _TShape(
            kind=kind,
            number=number,
            tolerance=float(trow["tolerance"])
            if int(trow["has_tolerance"]) != 0
            else None,
            point=(
                np.asarray(trow["point"], dtype=np.float64) * factor
                if int(trow["has_point"]) != 0
                else None
            ),
            same_parameter=bool(trow["same_parameter"]),
            same_range=bool(trow["same_range"]),
            degenerated=bool(trow["degenerated"]),
            representations=reps,
            surface=int(trow["surface"]),
            surface_location=int(trow["surface_location"]),
            children=children,
        )
    root = _Reference(
        _NATIVE_ORIENTATIONS[native.root_orientation],
        native.root_number,
        native.root_location,
    )
    return _Decoded(
        version,
        locations,
        curves2d,
        curves,
        surfaces,
        shapes,
        root,
        derived,
        native_reachable=native.reachable,
        native_free_shape=native.free_shape,
    )


def _decode(data: bytes, factor: float) -> _Decoded:
    native_decoded = _decode_native(data, factor)
    if native_decoded is not None:
        return native_decoded
    scanner = _Scanner(data)
    header = scanner.line()
    while not header and scanner.position < len(data):
        header = scanner.line()
    if header == _DRAWABLE:
        header = scanner.line()
        while not header and scanner.position < len(data):
            header = scanner.line()
    if header not in _HEADERS:
        raise refuse(
            "malformed",
            "header",
            f"brep.header must equal one of {tuple(_HEADERS)!r}; got {header!r}",
        )
    version = _HEADERS[header]
    locations = _read_locations(scanner, factor)
    geometry = _GeometryReader(scanner, factor)
    curves2d = []
    reader_2d = _GeometryReader(scanner, 1.0)
    for index in range(scanner.count("Curve2ds")):
        scanner.label = f"Curve2ds#{index + 1}"
        curves2d.append(reader_2d.curve(2, scanner.label))
    curves = []
    for index in range(scanner.count("Curves")):
        scanner.label = f"Curves#{index + 1}"
        curves.append(geometry.curve(3, scanner.label))
    derived = _skip_derived(scanner)
    surfaces = []
    for index in range(scanner.count("Surfaces")):
        scanner.label = f"Surfaces#{index + 1}"
        surfaces.append(geometry.surface(scanner.label))
    derived["Triangulations"] = _skip_triangulations(scanner, version)
    shapes = _read_shapes(scanner, version, factor)
    scanner.label = "root"
    root = _read_reference(scanner, len(shapes), None)
    if scanner.peek_word():
        raise scanner._fail(
            f"brep.trailing_content must be empty after the root reference; got {scanner.peek_word()!r}"
        )
    return _Decoded(version, locations, curves2d, curves, surfaces, shapes, root, derived)
