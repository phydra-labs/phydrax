# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Native ASCII DXF profiles preserving source curves and declared units.

No fit-point interpolation, endpoint snapping, or inferred drawing units are
performed. Input storage follows the caller-owned bytes or mapped source;
counts are checked against present group-code payloads before coefficient
construction. Angular source uses retain analytic carriers and certify their
junction displacement against the caller's physical declaration. As DXF format
semantics, an ELLIPSE parameter bit-equal to the binary64 nearest ``k pi / 2``
denotes that exact right angle, and a full ellipse is written ``0 .. fl(2 pi)``.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import assert_never, final

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._publication import PublicationMode, publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar
from ..geometry.brep._carrier_pieces import carrier_payload
from ..geometry.brep._conic_gaps import endpoint_gap_bounds
from ..geometry.brep._constructors import (
    PlanarProfile,
    ProfileArc,
    ProfileCurveUse,
    ProfileLine,
    ProfileLoop,
    ProfilePlane,
    ProfileSegment,
    UnsupportedProfileLoop,
)
from ..geometry.brep._intersection import NativePeriodEndpoint
from ..geometry.brep._patches import (
    BSplineCurve,
    CircleCurve,
    ConicParameterRoot,
    EllipseCurve,
)
from ..typing import checked, parse
from ..units import (
    CENTIMETER,
    FOOT,
    INCH,
    KILOMETER,
    LENGTH,
    METER,
    MICROMETER,
    MILLIMETER,
    UnitDefinition,
)
from ._cad_io import _read_confined_resource
from ._report import (
    _AdapterDirection,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)


type _Point = tuple[float, float]
type _Groups = tuple[tuple[int, str], ...]
type _Edge = tuple[_Point, _Point, ProfileSegment, str]

_UNITS = {
    1: INCH,
    2: FOOT,
    4: MILLIMETER,
    5: CENTIMETER,
    6: METER,
    7: KILOMETER,
    13: MICROMETER,
}
_ANNOTATIONS = frozenset(("TEXT", "MTEXT", "DIMENSION", "POINT", "VIEWPORT"))


@final
class DxfImportPolicy(StrictModule, NonTrainableState):
    """Declare the physical bound for source endpoint gaps."""

    maximum_junction_gap: float = eqx.field(static=True)

    def __init__(self, *, maximum_junction_gap: float = 0.0) -> None:
        gap = finite_real_scalar(maximum_junction_gap, "maximum_junction_gap")
        if gap < 0.0:
            raise ValueError("maximum_junction_gap must be nonnegative.")
        self.maximum_junction_gap = gap


@final
class DxfImportResult(StrictModule, NonTrainableState):
    """One certified planar region, its declared coordinate unit and coverage."""

    profile: PlanarProfile
    coordinate_unit: UnitDefinition = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)

    @checked
    def __init__(
        self,
        profile: PlanarProfile,
        coordinate_unit: UnitDefinition,
        report: AdapterReport,
    ) -> None:
        if coordinate_unit.dimension != LENGTH:
            raise ValueError(
                "DxfImportResult.coordinate_unit must declare length; got a nonlength unit."
            )
        if not report.valid or report.target_format != "phydrax-planar-profile":
            raise ValueError(
                "DxfImportResult.report must describe a successful planar import; got invalid conversion evidence."
            )
        self.profile = profile
        self.coordinate_unit = coordinate_unit
        self.report = report


@final
class DxfExportResult(StrictModule, NonTrainableState):
    """Published DXF path and format-preservation evidence."""

    path: Path = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)

    @checked
    def __init__(self, path: Path, report: AdapterReport) -> None:
        if not report.valid or report.target_format != "dxf":
            raise ValueError(
                "DxfExportResult.report must describe a successful DXF export; got invalid conversion evidence."
            )
        self.path = path
        self.report = report


class DxfImportError(ValueError):
    """Refused source with adapter coverage and any unjoined endpoints."""

    @checked
    def __init__(
        self,
        message: str,
        report: AdapterReport,
        *,
        open_endpoints: tuple[_Point, ...] = (),
    ) -> None:
        super().__init__(message)
        self.report = report
        self.open_endpoints = open_endpoints


class _SourceRefusal(ValueError):
    def __init__(
        self,
        message: str,
        *,
        endpoints: tuple[_Point, ...] = (),
        gaps: tuple[tuple[float, float], ...] = (),
    ) -> None:
        super().__init__(message)
        self.endpoints = endpoints
        self.gaps = gaps


def _junction_waivers(
    losses: tuple[AdapterLoss, ...],
    gaps: Sequence[tuple[float, float]],
    declared: float | None,
) -> tuple[AdapterWaiver, ...]:
    if not losses or declared is None or declared <= 0.0:
        return ()
    if any(max(row) > declared for row in gaps):
        return ()
    return tuple(
        AdapterWaiver(
            loss,
            f"Caller declared maximum_junction_gap={declared:.17g}; every recomputed bound is within that fixed declaration.",
        )
        for loss in losses
    )


def _report(
    digest: str,
    *,
    consumed: Sequence[str],
    refused: Sequence[str],
    ignored: Sequence[str],
    unit: UnitDefinition | None,
    failure: str | None = None,
    gaps: Sequence[tuple[float, float]] = (),
    declared_junction_gap: float | None = None,
    direction: _AdapterDirection = "import",
) -> AdapterReport:
    direction = parse(direction, _AdapterDirection, "direction")
    qualifiers = {
        "coverage-consumed": json.dumps(tuple(consumed), separators=(",", ":")),
        "coverage-refused": json.dumps(tuple(refused), separators=(",", ":")),
        "coverage-ignored-by-design": json.dumps(tuple(ignored), separators=(",", ":")),
    }
    if unit is not None:
        qualifiers["coordinate-unit"] = unit.unit_id
    if declared_junction_gap is not None:
        qualifiers["declared-maximum-junction-gap"] = format(
            declared_junction_gap, ".17g"
        )
    if failure is not None:
        qualifiers["refusal"] = failure
    if gaps:
        qualifiers["junction-gap-bounds"] = json.dumps(tuple(gaps), separators=(",", ":"))
    losses = ()
    if failure is None and any(max(row) > 0.0 for row in gaps):
        losses = (
            AdapterLoss(
                "geometry.junction-gaps",
                direction,
                "transformed",
                "Authored vertices and analytic endpoints retain certified nonzero displacement; no geometry moves.",
                changes_interpretation=True,
            ),
        )
    status = (
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        if failure is not None
        else AdapterStatus.DECLARED_LOSS
        if losses
        else AdapterStatus.LOSSLESS
    )
    match direction:
        case "import":
            source, target = "dxf", "phydrax-planar-profile"
        case "export":
            source, target = "phydrax-planar-profile", "dxf"
        case _:
            assert_never(direction)
    return AdapterReport(
        status,
        source,
        target,
        source_id=canonical_fingerprint({"kind": source, "source": digest}),
        target_id=canonical_fingerprint({"kind": target, "source": digest}),
        source_profile=AdapterFormatProfile(source, qualifiers=qualifiers),
        preserved_fields=(
            ("source-curves", "declared-units", "certified-loop-topology")
            if failure is None
            else ()
        ),
        losses=losses,
        waivers=_junction_waivers(losses, gaps, declared_junction_gap),
    )


def _parse(
    data: bytes | mmap.mmap,
) -> tuple[_Groups, tuple[tuple[str, _Groups], ...], tuple[str, ...]]:
    lines: list[str] = []
    offset = 0
    line_number = 0
    while offset < len(data):
        end = data.find(b"\n", offset)
        next_offset = len(data) if end < 0 else end + 1
        raw = data[offset : len(data) if end < 0 else end]
        offset = next_offset
        line_number += 1
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        try:
            lines.append(raw.decode("ascii").strip())
        except UnicodeDecodeError as error:
            raise _SourceRefusal(
                f"DXF line {line_number} must contain ASCII group text."
            ) from error
    if len(lines) % 2:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF requires paired group-code lines."
        )
    try:
        groups = tuple(
            (int(lines[index]), lines[index + 1]) for index in range(0, len(lines), 2)
        )
    except ValueError as error:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + f"invalid DXF group code: {error}"
        ) from error
    if not groups or groups[-1] != (0, "EOF"):
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF requires a terminal EOF group."
        )
    return _sections(groups)


def _sections(
    groups: _Groups,
) -> tuple[_Groups, tuple[tuple[str, _Groups], ...], tuple[str, ...]]:
    header: _Groups = ()
    header_seen = False
    entities: list[tuple[str, _Groups]] = []
    ignored: list[str] = []
    index = 0
    while index < len(groups) - 1:
        if (
            groups[index] != (0, "SECTION")
            or index + 1 >= len(groups)
            or groups[index + 1][0] != 2
        ):
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF requires named sections."
            )
        name = groups[index + 1][1]
        start = index + 2
        index = start
        while index < len(groups) and groups[index] != (0, "ENDSEC"):
            index += 1
        if index == len(groups):
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF section lacks ENDSEC."
            )
        section = groups[start:index]
        if name == "HEADER":
            if header_seen:
                raise _SourceRefusal(
                    "DxfSource.geometry must satisfy its declared planar source contract; got "
                    + "DXF has duplicate HEADER sections."
                )
            header_seen = True
            header = section
        elif name == "ENTITIES":
            entities.extend(_entities(section))
        elif name in ("TABLES", "BLOCKS", "CLASSES", "OBJECTS"):
            ignored.append("section:" + name)
        else:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "Unsupported DXF section: "
                + name
            )
        index += 1
    return header, tuple(entities), tuple(ignored)


def _entities(groups: _Groups) -> list[tuple[str, _Groups]]:
    entities: list[tuple[str, _Groups]] = []
    index = 0
    while index < len(groups):
        code, name = groups[index]
        if code != 0:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF entity must begin with group code 0."
            )
        start = index + 1
        index = start
        while index < len(groups) and groups[index][0] != 0:
            index += 1
        entities.append((name, groups[start:index]))
    return entities


def _values(groups: _Groups, code: int) -> tuple[str, ...]:
    return tuple(value for key, value in groups if key == code)


def _number(groups: _Groups, code: int, default: float | None = None) -> float:
    values = _values(groups, code)
    if not values and default is not None:
        return default
    if len(values) != 1:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + f"DXF group {code} requires exactly one value."
        )
    value = float(values[0])
    if not math.isfinite(value):
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + f"DXF group {code} must be finite."
        )
    return value


def _integer(groups: _Groups, code: int, default: int | None = None) -> int:
    values = _values(groups, code)
    if not values and default is not None:
        return default
    if len(values) != 1:
        raise _SourceRefusal(
            f"DxfSource.group must supply one integer for code {code}; got {len(values)} values."
        )
    return int(values[0])


def _point(groups: _Groups, code: int) -> _Point:
    if _number(groups, code + 20, 0.0) != 0.0:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF profiles require zero out-of-plane coordinates."
        )
    return _number(groups, code), _number(groups, code + 10)


def _header_unit(header: _Groups) -> UnitDefinition | None:
    codes = [index for index, pair in enumerate(header) if pair == (9, "$INSUNITS")]
    if len(codes) > 1:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF has duplicate $INSUNITS declarations."
        )
    file_unit = None
    if codes:
        index = codes[0] + 1
        if index >= len(header) or header[index][0] != 70:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF $INSUNITS requires group 70."
            )
        code = int(header[index][1])
        if code != 0:
            file_unit = _UNITS.get(code)
            if file_unit is None:
                raise _SourceRefusal(
                    "DxfSource.geometry must satisfy its declared planar source contract; got "
                    + f"Unsupported DXF $INSUNITS code {code}."
                )
    return file_unit


def _unit(header: _Groups, declared: UnitDefinition | None) -> UnitDefinition:
    file_unit = _header_unit(header)
    if declared is not None and declared.dimension != LENGTH:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF caller unit must have length dimension."
        )
    if (
        declared is not None
        and file_unit is not None
        and declared.unit_id != file_unit.unit_id
    ):
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF file and caller units disagree; implicit conversion is forbidden."
        )
    unit = file_unit if file_unit is not None else declared
    if unit is None:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF drawing unit must be declared by $INSUNITS or the caller."
        )
    return unit


def _binary(value: Fraction) -> float:
    if abs(value) > Fraction(float(np.finfo(np.float64).max)):
        raise _SourceRefusal(
            "DxfSource.coefficient must fit finite binary64 storage; got rational coefficient overflow."
        )
    result = float(value)
    if not math.isfinite(result) or Fraction(result) != value:
        raise _SourceRefusal(
            "DxfSource.geometry must preserve rational source coefficients; got a coefficient not representable in binary64."
        )
    return result


def _bulge(start: _Point, end: _Point, bulge: float) -> ProfileLine | ProfileArc:
    if bulge == 0.0:
        return ProfileLine()
    x, y = (Fraction(value) for value in start)
    u, v = (Fraction(value) for value in end)
    b = Fraction(bulge)
    factor = (1 - b * b) / (4 * b)
    center = (
        _binary((x + u) / 2 - (v - y) * factor),
        _binary((y + v) / 2 + (u - x) * factor),
    )
    return ProfileArc(center, counterclockwise=bulge > 0.0)


def _polyline(groups: _Groups, label: str) -> list[_Edge]:
    if _number(groups, 38, 0.0) != 0.0:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF polyline elevation must be zero."
        )
    vertices: list[_Point] = []
    bulges: list[float] = []
    index = 0
    while index < len(groups):
        if groups[index][0] != 10:
            index += 1
            continue
        start = index
        index += 1
        while index < len(groups) and groups[index][0] != 10:
            index += 1
        bank = groups[start:index]
        vertices.append(_point(bank, 10))
        bulges.append(_number(bank, 42, 0.0))
        if _number(bank, 40, 0.0) != 0.0 or _number(bank, 41, 0.0) != 0.0:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF nonzero polyline widths are unsupported required geometry."
            )
    count = _integer(groups, 90)
    flags = _integer(groups, 70, 0)
    if count != len(vertices) or count < 2 or flags & ~129:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF polyline count or flags are invalid."
        )
    if _number(groups, 43, 0.0) != 0.0:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF nonzero constant width is unsupported required geometry."
        )
    edges = count if flags & 1 else count - 1
    return [
        (
            vertices[i],
            vertices[(i + 1) % count],
            _bulge(vertices[i], vertices[(i + 1) % count], bulges[i]),
            label,
        )
        for i in range(edges)
    ]


def _spline(groups: _Groups, label: str) -> list[_Edge]:
    xs, ys = _values(groups, 10), _values(groups, 20)
    if not xs:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF fit-point-only SPLINE refuses: interpolation would invent geometry."
        )
    degree = _integer(groups, 71)
    knots = tuple(float(value) for value in _values(groups, 40))
    weights = tuple(float(value) for value in _values(groups, 41))
    zs = _values(groups, 30)
    if len(xs) != len(ys) or (
        zs and (len(zs) != len(xs) or any(float(z) != 0.0 for z in zs))
    ):
        raise _SourceRefusal(
            "DxfSource.controls must have planar rows with matching coordinates; got nonplanar or mismatched spline controls."
        )
    if _integer(groups, 72) != len(knots) or _integer(groups, 73) != len(xs):
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF spline declared counts disagree with source coefficients."
        )
    if _integer(groups, 70, 0) & 2:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF periodic unclamped spline is unsupported by PlanarProfile."
        )
    points = tuple((float(x), float(y)) for x, y in zip(xs, ys, strict=True))
    curve = BSplineCurve(
        points, weights if weights else (1.0,) * len(points), knots, degree
    )
    return [(points[0], points[-1], curve, label)]


def _quadrant(degrees: float) -> tuple[float, float] | None:
    """Exact axis direction when ``degrees`` is exactly a multiple of 90.

    The decision is exact in rationals; radian parameters use ``_right_angle``.
    """
    quotient = Fraction(degrees) / 90
    if quotient.denominator != 1:
        return None
    return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[quotient.numerator % 4]


# Binary64 values nearest ``k pi / 2`` for ``k = 0 .. 4``.
_RIGHT_ANGLES = tuple(
    float.fromhex(value)
    for value in (
        "0x0.0p+0",
        "0x1.921fb54442d18p+0",
        "0x1.921fb54442d18p+1",
        "0x1.2d97c7f3321d2p+2",
        "0x1.921fb54442d18p+2",
    )
)


def _right_angle(radians: float) -> int | None:
    """Index ``k`` when an ELLIPSE parameter is bit-equal to ``fl(k pi / 2)``.

    No nonzero binary64 value equals an irrational right angle, so DXF format
    semantics, not proximity, read these exact values as the right angles.
    """
    if math.copysign(1.0, radians) < 0.0 or radians not in _RIGHT_ANGLES:
        return None
    return _RIGHT_ANGLES.index(radians)


def _exact_binary(value: Fraction) -> float | None:
    if abs(value) > Fraction(float(np.finfo(np.float64).max)):
        return None
    result = float(value)
    return result if Fraction(result) == value else None


def _quarter_roots(
    segment: ProfileCurveUse,
) -> tuple[ConicParameterRoot | None, ConicParameterRoot | None]:
    """Exact conic roots for ELLIPSE use ends bit-equal to ``fl(k pi / 2)``, k = 1..3.

    A parameter of 0 is already exact; wrapped parameters lie at or above
    ``fl(2 pi)`` and never match, so only authored right angles are bound. As
    in the profile owner's root recovery, the exact frame must be orthonormal.
    """
    curve = segment.curve
    if not isinstance(curve, EllipseCurve):
        return None, None
    first, second = curve.first_axis_exact, curve.second_axis_exact
    if (
        first[0] * first[0] + first[1] * first[1] != 1
        or second[0] * second[0] + second[1] * second[1] != 1
        or first[0] * second[0] + first[1] * second[1] != 0
    ):
        return None, None

    def root(parameter: float) -> ConicParameterRoot | None:
        if parameter < 0.0:
            k = _right_angle(-parameter)
            if k is None or not 1 <= k <= 3:
                return None
            cosine, sine = ((0, -1), (-1, 0), (0, 1))[k - 1]
            return ConicParameterRoot(curve, Fraction(cosine), Fraction(sine))
        k = _right_angle(parameter)
        if k is None or not 1 <= k <= 3:
            return None
        cosine, sine = ((0, 1), (-1, 0), (0, -1))[k - 1]
        return ConicParameterRoot(curve, Fraction(cosine), Fraction(sine))

    return root(segment.first), root(segment.last)


def _ellipse_quarters(
    center: _Point, major: _Point, ratio: float, first: int, quarters: int
) -> BSplineCurve | None:
    """Exact rational quarter arcs of ``center + cos t major + sin t ratio major^perp``.

    Returns ``None`` when a control point is not exactly binary64.
    """
    cx, cy = map(Fraction, center)
    ux, uy = map(Fraction, major)
    vx, vy = -uy * Fraction(ratio), ux * Fraction(ratio)
    axes = ((1, 0), (0, 1), (-1, 0), (0, -1))
    controls: list[_Point] = []
    weights: list[float] = []
    for i in range(quarters):
        a, b = axes[(first + i) % 4], axes[(first + i + 1) % 4]
        mapped: list[_Point] = []
        for x, y in (a, (a[0] + b[0], a[1] + b[1]), b):
            px = _exact_binary(cx + x * ux + y * vx)
            py = _exact_binary(cy + x * uy + y * vy)
            if px is None or py is None:
                return None
            mapped.append((px, py))
        # Rational quadratic quarter arcs: w1^2 = w0 w2 / 2, doubling per arc.
        factor = float(2**i)
        if not controls:
            controls.append(mapped[0])
            weights.append(factor)
        controls.extend(mapped[1:])
        weights.extend((factor, 2 * factor))
    knots = (
        [0.0] * 3
        + [float(i) for i in range(1, quarters) for _ in range(2)]
        + [float(quarters)] * 3
    )
    return BSplineCurve(controls, weights, knots, 2)


def _conic_angles(groups: _Groups, degrees: bool) -> tuple[float, float]:
    first = _number(groups, 50 if degrees else 41)
    last = _number(groups, 51 if degrees else 42)
    period = 360.0 if degrees else 2 * math.pi
    if not 0.0 <= first < period or not 0.0 <= last <= period:
        raise _SourceRefusal(
            "DxfSource.angles must lie in one declared period; got out-of-period conic angles."
        )
    if last <= first:
        last += period
    return first, last


def _conic(name: str, groups: _Groups, label: str) -> list[_Edge]:
    center = _point(groups, 10)
    if name == "CIRCLE":
        radius = _number(groups, 40)
        if radius <= 0.0:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF circle radius must be positive."
            )
        start = (_binary(Fraction(center[0]) + Fraction(radius)), center[1])
        return [(start, start, ProfileArc(center), label)]
    degrees = name == "ARC"
    first, last = _conic_angles(groups, degrees)
    if degrees:
        radius = _number(groups, 40)
        if radius <= 0.0:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF arc radius must be positive."
            )
        a, b = _quadrant(first), _quadrant(last)
        if a is not None and b is not None:
            points = [
                (
                    _binary(Fraction(center[0]) + Fraction(radius) * Fraction(x)),
                    _binary(Fraction(center[1]) + Fraction(radius) * Fraction(y)),
                )
                for x, y in (a, b)
            ]
            return [(points[0], points[1], ProfileArc(center), label)]
        curve = CircleCurve(center, (1.0, 0.0), (0.0, 1.0), radius)
        first, last = math.radians(first), math.radians(last)
    else:
        major = _point(groups, 11)
        ratio = _number(groups, 40)
        length = math.hypot(*major)
        if not length > 0.0 or not 0.0 < ratio <= 1.0:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF ellipse requires nonzero major axis and 0 < ratio <= 1."
            )
        quarter_first = _right_angle(first)
        quarter_last = _right_angle(_number(groups, 42))
        # The full ellipse 0 .. fl(2 pi) stays the closed periodic carrier.
        if (
            quarter_first is not None
            and quarter_last is not None
            and (quarter_first, quarter_last) != (0, 4)
        ):
            spline = _ellipse_quarters(
                center,
                major,
                ratio,
                quarter_first,
                (quarter_last - quarter_first) % 4 or 4,
            )
            if spline is not None:
                points = np.asarray(spline.control_points)
                return [(tuple(points[0]), tuple(points[-1]), spline, label)]
        axis = (major[0] / length, major[1] / length)
        curve = EllipseCurve(center, axis, (-axis[1], axis[0]), length, ratio * length)
    points = np.asarray(curve.evaluate(jnp.asarray((first, last), dtype=jnp.float64)))
    return [
        (tuple(points[0]), tuple(points[1]), ProfileCurveUse(curve, first, last), label)
    ]


def _closed_ellipse(groups: _Groups, edge: _Edge, limit: float) -> ProfileLoop | None:
    """Closed periodic carrier for the DXF full-ellipse parameter convention.

    The one-vertex loop closes on the carrier's exact native full turn, so no
    junction is formed. Its vertex is the correctly rounded exact carrier point
    at parameter 0; a nonzero rounding displacement needs a declared gap.
    """
    first, last = _number(groups, 41), _number(groups, 42)
    # DXF writes a full ellipse as 0 .. fl(2 pi). Equality is bit-exact for the
    # nonzero end; the sign test excludes -0.0 from the start.
    if not (first == 0.0 and math.copysign(1.0, first) > 0.0 and last == 2 * math.pi):
        return None
    segment = edge[2]
    if not isinstance(segment, ProfileCurveUse) or not isinstance(
        segment.curve, EllipseCurve
    ):
        raise TypeError("A decoded DXF ellipse must be an analytic ellipse use.")
    curve = segment.curve
    center = np.asarray(curve.center).tolist()
    axis = np.asarray(curve.first_axis).tolist()
    radius = Fraction(float(np.asarray(curve.first_radius)))
    vertex = (
        float(Fraction(center[0]) + radius * Fraction(axis[0])),
        float(Fraction(center[1]) + radius * Fraction(axis[1])),
    )
    loop = ProfileLoop((vertex,), (segment,))
    gaps = _segment_gaps(loop, 0, full_turn=True)
    if max(gaps) > limit:
        raise _SourceRefusal(
            "DxfSource.junctions must satisfy declared loop closure; got "
            + f"DXF closed ellipse vertex gap {max(gaps):.17g} exceeds declared maximum_junction_gap {limit:.17g}.",
            endpoints=(vertex,),
            gaps=(gaps,),
        )
    return loop


def _segment_gaps(
    loop: ProfileLoop, index: int, *, full_turn: bool
) -> tuple[float, float]:
    segment = loop.segments[index]
    vertices = np.asarray(
        (loop.vertices[index], loop.vertices[(index + 1) % len(loop.vertices)]),
        dtype=np.float64,
    )
    if isinstance(segment, BSplineCurve):
        return endpoint_gap_bounds(segment, segment.parameter_domain, vertices)
    if not isinstance(segment, ProfileCurveUse):
        return 0.0, 0.0
    # A closed periodic carrier ends on its exact native full turn.
    rational = Fraction(segment.first)
    roots = (
        (
            NativePeriodEndpoint(segment.curve, rational=rational, turns=0),
            NativePeriodEndpoint(segment.curve, rational=rational, turns=1),
        )
        if full_turn
        else _quarter_roots(segment)
    )
    return endpoint_gap_bounds(
        segment.curve,
        (segment.first, segment.last),
        vertices,
        endpoint_roots=roots,
    )


def _decode_entity(name: str, groups: _Groups, label: str) -> list[_Edge]:
    if _number(groups, 39, 0.0) != 0.0:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF entity thickness is unsupported required geometry."
        )
    extrusion = (
        _number(groups, 210, 0.0),
        _number(groups, 220, 0.0),
        _number(groups, 230, 1.0),
    )
    if extrusion != (0.0, 0.0, 1.0):
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF profile entities require the declared XY extrusion direction."
        )
    match name:
        case "LINE":
            return [(_point(groups, 10), _point(groups, 11), ProfileLine(), label)]
        case "LWPOLYLINE":
            return _polyline(groups, label)
        case "SPLINE":
            return _spline(groups, label)
        case "ARC" | "CIRCLE" | "ELLIPSE":
            return _conic(name, groups, label)
        case _:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "Unsupported required DXF entity: "
                + name
            )


def _classify_entities(
    entities: tuple[tuple[str, _Groups], ...],
    refused: list[str],
    ignored: list[str],
) -> tuple[tuple[str, _Groups, str], ...]:
    labeled = tuple(
        (name, groups, f"{name}:{handles[0] if handles else index}")
        for index, (name, groups) in enumerate(entities)
        for handles in (_values(groups, 5),)
    )
    refused.extend(label for name, _, label in labeled if name not in _ANNOTATIONS)
    ignored.extend(label for name, _, label in labeled if name in _ANNOTATIONS)
    return labeled


def _reverse(edge: _Edge) -> _Edge:
    start, end, segment, label = edge
    match segment:
        case ProfileLine():
            reversed_segment = segment
        case ProfileArc():
            reversed_segment = ProfileArc(segment.center, not segment.counterclockwise)
        case BSplineCurve():
            knots = np.asarray(segment.knots)
            reversed_segment = BSplineCurve(
                np.asarray(segment.control_points)[::-1],
                np.asarray(segment.weights)[::-1],
                knots[0] + knots[-1] - knots[::-1],
                segment.degree,
            )
        case ProfileCurveUse():
            curve = segment.curve
            if isinstance(curve, CircleCurve):
                reversed_curve: CircleCurve | EllipseCurve = CircleCurve(
                    curve.center,
                    curve.first_axis,
                    -curve.second_axis,
                    curve.radius,
                    center_exact=curve.center_exact,
                    first_axis_exact=curve.first_axis_exact,
                    second_axis_exact=tuple(-value for value in curve.second_axis_exact),
                    radius_exact=curve.radius_exact,
                )
            elif isinstance(curve, EllipseCurve):
                reversed_curve = EllipseCurve(
                    curve.center,
                    curve.first_axis,
                    -curve.second_axis,
                    curve.first_radius,
                    curve.second_radius,
                    center_exact=curve.center_exact,
                    first_axis_exact=curve.first_axis_exact,
                    second_axis_exact=tuple(-value for value in curve.second_axis_exact),
                    first_radius_exact=curve.first_radius_exact,
                    second_radius_exact=curve.second_radius_exact,
                )
            else:
                raise TypeError(
                    "DxfExport.segment must have a supported profile kind; got "
                    + "Unsupported DXF profile curve."
                )
            first_param = 0.0 if segment.last == 0.0 else -segment.last
            last_param = 0.0 if segment.first == 0.0 else -segment.first
            reversed_segment = ProfileCurveUse(reversed_curve, first_param, last_param)
        case _:
            raise TypeError(
                "DxfExport.segment must have a supported profile kind; got "
                + "Unsupported DXF profile segment."
            )
    return end, start, reversed_segment, label


def _endpoint_bound(edge: _Edge, vertex: _Point, endpoint: int) -> float:
    """Certified distance from a junction vertex to one source segment end.

    Lines and circular arcs are defined by their vertices and join exactly;
    conic uses and B-splines keep their source ends under a declared gap.
    """
    segment = edge[2]
    vertices = np.asarray((vertex, vertex), dtype=np.float64)
    if isinstance(segment, BSplineCurve):
        return endpoint_gap_bounds(segment, segment.parameter_domain, vertices)[endpoint]
    if not isinstance(segment, ProfileCurveUse):
        return 0.0 if edge[endpoint] == vertex else math.inf
    parameters = (segment.first, segment.last)
    return endpoint_gap_bounds(
        segment.curve, parameters, vertices, endpoint_roots=_quarter_roots(segment)
    )[endpoint]


def _join(
    left: _Edge,
    right: _Edge,
    limit: float,
    failed_bounds: list[tuple[float, float]] | None = None,
) -> _Point | None:
    source_end = isinstance(left[2], (ProfileCurveUse, BSplineCurve))
    vertex = right[0] if source_end else left[1]
    first = _endpoint_bound(left, vertex, 1)
    second = _endpoint_bound(right, vertex, 0)
    bound = max(first, second)
    if left[1] == right[0] and bound > limit and math.isfinite(bound):
        raise _SourceRefusal(
            "DxfSource.junctions must satisfy declared loop closure; got "
            + f"DXF analytic junction gap {bound:.17g} exceeds declared maximum_junction_gap {limit:.17g}.",
            endpoints=(left[1], right[0]),
            gaps=((first, second),),
        )
    if failed_bounds is not None and math.isfinite(bound) and bound > limit:
        failed_bounds.append((first, second))
    return vertex if bound <= limit else None


def _bucket_key(point: _Point, cell: float, /) -> tuple[int, int]:
    return (math.floor(point[0] / cell), math.floor(point[1] / cell))


def _continuations(
    left: _Edge,
    edges: list[_Edge],
    active: set[int],
    buckets: dict[tuple[int, int], list[int]] | None,
    exact_buckets: dict[_Point, list[int]] | None,
    cell: float,
    limit: float,
) -> tuple[list[tuple[int, _Edge, _Point]], list[tuple[float, float]]]:
    candidates: list[tuple[int, _Edge, _Point]] = []
    failed_bounds: list[tuple[float, float]] = []
    endpoint = left[1]
    if exact_buckets is not None:
        probe_indices = sorted(
            {idx for idx in exact_buckets.get(endpoint, ()) if idx in active}
        )
    elif buckets is not None:
        bx, by = _bucket_key(endpoint, cell)
        found_set: set[int] = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for idx in buckets.get((bx + dx, by + dy), ()):
                    if idx in active:
                        found_set.add(idx)
        probe_indices = sorted(found_set)
    else:
        probe_indices = sorted(active)
    for index in probe_indices:
        edge = edges[index]
        for oriented in (edge, _reverse(edge)):
            vertex = _join(left, oriented, limit, failed_bounds)
            if vertex is not None:
                candidates.append((index, oriented, vertex))
    return candidates, failed_bounds


def _open_endpoint_context(edges: list[_Edge]) -> tuple[_Point, ...]:
    counts = Counter(point for edge in edges for point in edge[:2])
    unmatched = tuple(point for point, count in counts.items() if count == 1)
    return unmatched if unmatched else tuple(counts)


def _loops(edges: list[_Edge], policy: DxfImportPolicy) -> tuple[ProfileLoop, ...]:
    limit = policy.maximum_junction_gap
    has_source_end = any(
        isinstance(edge[2], (ProfileCurveUse, BSplineCurve)) for edge in edges
    )
    use_exact = limit == 0.0 and not has_source_end
    cell = max(2.0 * limit, 1.0e-9)
    exact_buckets: dict[_Point, list[int]] | None = None
    spatial_buckets: dict[tuple[int, int], list[int]] | None = None
    if use_exact:
        exact_buckets = {}
        for idx, edge in enumerate(edges):
            exact_buckets.setdefault(edge[0], []).append(idx)
            if edge[1] != edge[0]:
                exact_buckets.setdefault(edge[1], []).append(idx)
    elif not has_source_end and math.isfinite(cell) and cell > 0.0:
        spatial_buckets = {}
        for idx, edge in enumerate(edges):
            k0 = _bucket_key(edge[0], cell)
            spatial_buckets.setdefault(k0, []).append(idx)
            k1 = _bucket_key(edge[1], cell)
            if k1 != k0:
                spatial_buckets.setdefault(k1, []).append(idx)

    active = set(range(len(edges)))
    cursor = 0
    loops: list[ProfileLoop] = []
    while active:
        while cursor not in active:
            cursor += 1
        active.remove(cursor)
        chain = [edges[cursor]]
        joins: list[_Point] = []
        while True:
            closing = _join(chain[-1], chain[0], limit)
            if closing is not None:
                vertices = (closing, *joins)
                loops.append(
                    ProfileLoop(tuple(vertices), tuple(edge[2] for edge in chain))
                )
                break
            candidates, failed_bounds = _continuations(
                chain[-1],
                edges,
                active,
                spatial_buckets,
                exact_buckets,
                cell,
                limit,
            )
            if len(candidates) != 1:
                remaining_edges = [edges[idx] for idx in sorted(active)]
                endpoints = _open_endpoint_context(chain + remaining_edges)
                raise _SourceRefusal(
                    "DxfSource.junctions must satisfy declared loop closure; got open or ambiguous endpoints and refused source-coordinate or declared-gap joining.",
                    endpoints=endpoints,
                    gaps=tuple(failed_bounds),
                )
            index, edge, vertex = candidates[0]
            active.remove(index)
            joins.append(vertex)
            chain.append(edge)
    return tuple(loops)


def _profile(
    joined: tuple[ProfileLoop, ...], closed: tuple[ProfileLoop, ...]
) -> PlanarProfile:
    loops = joined + closed
    rows = tuple(
        tuple(
            _segment_gaps(loop, index, full_turn=False)
            for index in range(len(loop.segments))
        )
        for loop in joined
    ) + tuple((_segment_gaps(loop, 0, full_turn=True),) for loop in closed)
    gap_rows = rows if any(max(row) > 0.0 for loop in rows for row in loop) else None
    failures: list[str] = []
    for index, outer in enumerate(loops):
        ordered = (
            None
            if gap_rows is None
            else (gap_rows[index], *gap_rows[:index], *gap_rows[index + 1 :])
        )
        try:
            return PlanarProfile(
                ProfilePlane(),
                outer,
                loops[:index] + loops[index + 1 :],
                endpoint_gap_bounds=ordered,
            )
        except ValueError as error:
            failures.append(str(error))
        except UnsupportedProfileLoop as error:
            failures.append(f"unsupported {error.feature}: {error}")
    raise _SourceRefusal(
        "DxfSource.geometry must satisfy its declared planar source contract; got "
        + "DXF loops do not form one certified planar region: "
        + "; ".join(failures)
    )


def _entity_space(groups: _Groups) -> tuple[int, str]:
    """Return normalized ``(space_code, layout_key)`` from DXF groups 67 and 410."""
    space_values = _values(groups, 67)
    has_space = bool(space_values)
    space = _integer(groups, 67, 0)
    if space not in (0, 1):
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + f"unsupported DXF space code {space} (expected 0 for model space or 1 for paper space)."
        )
    layouts = _values(groups, 410)
    if len(layouts) > 1:
        raise _SourceRefusal(
            "DxfSource.geometry must satisfy its declared planar source contract; got "
            + "DXF entity has multiple group 410 layout names."
        )
    if layouts:
        layout = layouts[0]
        normalized = layout.casefold()
        is_model = normalized == "model"
        if has_space and space == 0 and not is_model:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + f"DXF model-space entity declares non-Model layout {layout!r}."
            )
        if has_space and space == 1 and is_model:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF paper-space entity declares Model layout."
            )
        return (0, "model") if is_model else (1, normalized)
    return (0, "model") if space == 0 else (1, "")


def _decode_dxf_source(
    data: bytes | mmap.mmap,
    digest: str,
    policy: DxfImportPolicy,
    source_length_unit: UnitDefinition | None,
) -> DxfImportResult:
    consumed: list[str] = []
    consumed_set: set[str] = set()
    refused: list[str] = []
    ignored: list[str] = []
    unit = source_length_unit
    try:
        header, entities, sections = _parse(data)
        ignored.extend(sections)
        labeled = _classify_entities(entities, refused, ignored)
        unit = _unit(header, source_length_unit)
        edges: list[_Edge] = []
        closed: list[ProfileLoop] = []
        spaces: set[tuple[int, str]] = set()
        for name, groups, label in labeled:
            if name in _ANNOTATIONS:
                continue
            space = _entity_space(groups)
            spaces.add(space)
            if len(spaces) > 1:
                raise _SourceRefusal(
                    "DxfSource.geometry must satisfy its declared planar source contract; got "
                    + "DXF profile entities mix model space and paper space or multiple layouts."
                )
            decoded = _decode_entity(name, groups, label)
            closed_loop = (
                _closed_ellipse(groups, decoded[0], policy.maximum_junction_gap)
                if name == "ELLIPSE"
                else None
            )
            if closed_loop is None:
                edges.extend(decoded)
            else:
                closed.append(closed_loop)
            consumed_set.add(label)
            consumed.append(label)
        if not edges and not closed:
            raise _SourceRefusal(
                "DxfSource.geometry must satisfy its declared planar source contract; got "
                + "DXF contains no supported profile geometry."
            )
        profile = _profile(_loops(edges, policy), tuple(closed))
    except ValueError as error:
        endpoints = error.endpoints if isinstance(error, _SourceRefusal) else ()
        remaining_refused = [label for label in refused if label not in consumed_set]
        report = _report(
            digest,
            consumed=consumed,
            refused=remaining_refused if remaining_refused else ("source-contract",),
            ignored=ignored,
            unit=unit,
            failure=str(error),
            gaps=error.gaps if isinstance(error, _SourceRefusal) else (),
            declared_junction_gap=policy.maximum_junction_gap,
        )
        raise DxfImportError(str(error), report, open_endpoints=endpoints) from error
    gaps = tuple(row for loop in profile.endpoint_gap_bounds or () for row in loop)
    report = _report(
        digest,
        consumed=consumed,
        refused=(),
        ignored=ignored,
        unit=unit,
        gaps=gaps,
        declared_junction_gap=policy.maximum_junction_gap,
    )
    return DxfImportResult(profile, unit, report)


@checked
def decode_dxf_bytes(
    data: bytes,
    policy: DxfImportPolicy,
    /,
    *,
    source_length_unit: UnitDefinition | None = None,
) -> DxfImportResult:
    """Decode caller-owned ASCII DXF bytes."""
    if not isinstance(data, bytes):
        raise TypeError("DXF input must be bytes.")
    digest = hashlib.sha256(data).hexdigest()
    return _decode_dxf_source(data, digest, policy, source_length_unit)


@checked
def read_dxf(
    path: str | os.PathLike[str],
    policy: DxfImportPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str],
    source_length_unit: UnitDefinition | None = None,
) -> DxfImportResult:
    """Read a descriptor-owned DXF mapping beneath a trusted root."""
    try:
        with _read_confined_resource(path, trusted_root) as resource:
            return _decode_dxf_source(
                resource.data,
                resource.digest,
                policy,
                source_length_unit,
            )
    except DxfImportError:
        raise
    except (OSError, ValueError, OverflowError) as error:
        report = _report(
            "unreadable",
            consumed=(),
            refused=("file",),
            ignored=(),
            unit=source_length_unit,
            failure=str(error),
        )
        raise DxfImportError(str(error), report) from error


def _pairs(groups: Sequence[tuple[int, str | float | int]]) -> str:
    return "".join(
        f"{code}\n{value if isinstance(value, str) else format(value, '.17g')}\n"
        for code, value in groups
    )


def _write_spline(segment: BSplineCurve) -> str:
    controls = np.asarray(segment.control_points)
    knots, weights = np.asarray(segment.knots), np.asarray(segment.weights)
    groups: list[tuple[int, str | float | int]] = [
        (0, "SPLINE"),
        (70, 4),
        (71, segment.degree),
        (72, knots.size),
        (73, controls.shape[0]),
        (74, 0),
    ]
    groups.extend((40, float(value)) for value in knots)
    groups.extend((41, float(value)) for value in weights)
    for x, y in controls:
        groups.extend(((10, float(x)), (20, float(y)), (30, 0)))
    return _pairs(groups)


def _rational_sqrt(value: Fraction) -> Fraction:
    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if (
        numerator * numerator != value.numerator
        or denominator * denominator != value.denominator
    ):
        raise ValueError(
            "DxfExport.coefficient must have a rational square root; got an unrepresentable conic coefficient."
        )
    return Fraction(numerator, denominator)


def _write_arc(start: _Point, end: _Point, segment: ProfileArc) -> str:
    if start == end:
        squared = sum(
            (
                (Fraction(a) - Fraction(b)) ** 2
                for a, b in zip(start, segment.center, strict=True)
            ),
            Fraction(),
        )
        radius = _binary(_rational_sqrt(squared))
        return _pairs(
            (
                (0, "CIRCLE"),
                (10, segment.center[0]),
                (20, segment.center[1]),
                (40, radius),
            )
        )
    cx, cy = map(Fraction, segment.center)
    ax, ay = Fraction(start[0]) - cx, Fraction(start[1]) - cy
    bx, by = Fraction(end[0]) - cx, Fraction(end[1]) - cy
    radius_squared = ax * ax + ay * ay
    if (ax == 0 or ay == 0) and (bx == 0 or by == 0):
        radius = _binary(_rational_sqrt(radius_squared))
        first = math.degrees(math.atan2(float(ay), float(ax))) % 360
        last = math.degrees(math.atan2(float(by), float(bx))) % 360
        if not segment.counterclockwise:
            first, last = last, first
        return _pairs(
            (
                (0, "ARC"),
                (10, segment.center[0]),
                (20, segment.center[1]),
                (40, radius),
                (50, first),
                (51, last),
            )
        )
    dx, dy = bx - ax, by - ay
    chord_squared = dx * dx + dy * dy
    factor = ((ax + bx) * dy - (ay + by) * dx) / (2 * chord_squared)
    root = _rational_sqrt(4 * factor * factor + 1)
    bulge = _binary(-2 * factor + (root if segment.counterclockwise else -root))
    candidate = _bulge(start, end, bulge)
    if not isinstance(candidate, ProfileArc) or candidate.center != segment.center:
        raise ValueError(
            "DxfExport.geometry must satisfy representability and resource limits; got "
            + "DXF bulge cannot exactly reproduce the source center; export refuses."
        )
    return _pairs(
        (
            (0, "LWPOLYLINE"),
            (90, 2),
            (70, 0),
            (10, start[0]),
            (20, start[1]),
            (42, bulge),
            (10, end[0]),
            (20, end[1]),
        )
    )


def _export_preflight(profile: PlanarProfile, coordinate_unit: UnitDefinition, /) -> int:
    unit_codes = [
        code for code, unit in _UNITS.items() if unit.unit_id == coordinate_unit.unit_id
    ]
    if not unit_codes:
        raise ValueError(
            "DxfExport.geometry must be representable; DXF export requires a supported explicit drawing unit."
        )
    if profile.plane != ProfilePlane():
        raise ValueError(
            "DxfExport.plane must be the XY frame; got a translated or rotated source frame."
        )
    return unit_codes[0]


@checked
def encode_dxf(
    profile: PlanarProfile,
    /,
    *,
    coordinate_unit: UnitDefinition,
) -> bytes:
    """Encode source controls and analytic profiles without refitting."""
    unit_code = _export_preflight(profile, coordinate_unit)
    chunks = [
        _pairs(
            (
                (0, "SECTION"),
                (2, "HEADER"),
                (9, "$INSUNITS"),
                (70, unit_code),
                (0, "ENDSEC"),
                (0, "SECTION"),
                (2, "ENTITIES"),
            )
        )
    ]
    for loop in profile.loops:
        for index, segment in enumerate(loop.segments):
            start, end = (
                loop.vertices[index],
                loop.vertices[(index + 1) % len(loop.vertices)],
            )
            match segment:
                case ProfileLine():
                    chunk = _pairs(
                        (
                            (0, "LINE"),
                            (10, start[0]),
                            (20, start[1]),
                            (11, end[0]),
                            (21, end[1]),
                        )
                    )
                case ProfileArc():
                    chunk = _write_arc(start, end, segment)
                case BSplineCurve():
                    chunk = _write_spline(segment)
                case ProfileCurveUse():
                    chunk = _write_conic_use(segment)
                case _:
                    raise TypeError(
                        "DxfExport.segment must have a supported profile kind; got "
                        + "DXF export requires a supported profile segment."
                    )
            chunks.append(chunk)
    chunks.append(_pairs(((0, "ENDSEC"), (0, "EOF"))))
    return "".join(chunks).encode("ascii")


def _neighbor_values(value: float) -> tuple[float, float, float]:
    return value, float(np.nextafter(value, -np.inf)), float(np.nextafter(value, np.inf))


def _ellipse_encoding(curve: EllipseCurve) -> tuple[_Point, float]:
    """Invert factorized ellipse coefficients only after binary identity replay."""
    radius, minor = float(curve.first_radius), float(curve.second_radius)
    axes = tuple(float(value) for value in np.asarray(curve.first_axis))
    if tuple(float(value) for value in np.asarray(curve.second_axis)) != (
        -axes[1],
        axes[0],
    ):
        raise ValueError(
            "DxfExport.axes must encode a perpendicular ellipse frame; got incompatible axes."
        )
    # Adjacent dyadic values can invert a rounded axis-radius product.
    # Finite candidates are admitted by coefficient equality, never proximity.
    for x, y in product(
        _neighbor_values(radius * axes[0]), _neighbor_values(radius * axes[1])
    ):
        length = math.hypot(x, y)
        if length != radius or (x / length, y / length) != axes:
            continue
        for ratio in _neighbor_values(minor / radius):
            if 0.0 < ratio <= 1.0 and ratio * radius == minor:
                return (x, y), ratio
    raise ValueError(
        "DxfExport.ellipse must retain its coefficient identity; got a nonrepresentable DXF axis or ratio."
    )


def _write_conic_use(segment: ProfileCurveUse) -> str:
    curve = segment.curve
    first, last = segment.first, segment.last
    if last < first:
        first, last = last, first
    center = np.asarray(curve.center)
    groups: list[tuple[int, str | float | int]]
    if isinstance(curve, CircleCurve):
        groups = [
            (0, "ARC"),
            (10, float(center[0])),
            (20, float(center[1])),
            (40, float(curve.radius)),
            (50, math.degrees(first) % 360),
            (51, math.degrees(last) % 360),
        ]
    else:
        major, ratio = _ellipse_encoding(curve)
        # A full turn is written as the DXF full-ellipse convention 0 .. fl(2 pi).
        full_turn = first == 0.0 and last == 2 * math.pi
        groups = [
            (0, "ELLIPSE"),
            (10, float(center[0])),
            (20, float(center[1])),
            (11, float(major[0])),
            (21, float(major[1])),
            (40, ratio),
            (41, 0.0 if full_turn else first % (2 * math.pi)),
            (42, last if full_turn else last % (2 * math.pi)),
        ]
    entity_name = groups[0][1]
    if not isinstance(entity_name, str):
        raise TypeError(
            "DxfExport.entity must have a DXF entity name; got a numerical name."
        )
    parsed = _conic(
        entity_name, tuple((code, str(value)) for code, value in groups[1:]), "export"
    )[0][2]
    if (
        not isinstance(parsed, ProfileCurveUse)
        or parsed.first != first
        or parsed.last != last
        or carrier_payload(parsed.curve) != carrier_payload(curve)
    ):
        raise ValueError(
            "DxfExport.conic must retain its source parameters and coefficient identity; got a nonrepresentable DXF angle or axis encoding."
        )
    return _pairs(groups)


@checked
def write_dxf(
    profile: PlanarProfile,
    path: str | os.PathLike[str],
    /,
    *,
    coordinate_unit: UnitDefinition,
    mode: PublicationMode = "exclusive",
) -> DxfExportResult:
    """Atomically publish one profile and return its codec report."""
    data = encode_dxf(profile, coordinate_unit=coordinate_unit)
    publish_bytes(path, data, maximum_bytes=len(data), mode=mode)
    report = _report(
        hashlib.sha256(data).hexdigest(),
        consumed=("profile",),
        refused=(),
        ignored=(),
        unit=coordinate_unit,
        direction="export",
    )
    return DxfExportResult(Path(path).expanduser().resolve(), report)


__all__ = [
    "DxfExportResult",
    "DxfImportError",
    "DxfImportPolicy",
    "DxfImportResult",
    "decode_dxf_bytes",
    "encode_dxf",
    "read_dxf",
    "write_dxf",
]
