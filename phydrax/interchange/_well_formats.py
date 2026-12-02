#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import csv
from collections.abc import Iterator
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import assert_never, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._external_resource import BoundedResource, read_bounded_resource, ResourceLimits
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse as parse_typed
from ..units import conversion_factor, METER, UnitDefinition
from ._borehole import BoreholeTrajectory
from ._report import (
    AdapterCapability,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
)


type _LasDelimiter = Literal["SPACE", "COMMA", "TAB"]


class QualifiedWellLog(StrictModule, NonTrainableState):
    measured_depth_m: Array
    values: Array
    valid: Array
    mnemonic: str = eqx.field(static=True)
    value_unit_label: str = eqx.field(static=True)
    null_value: float = eqx.field(static=True)
    trajectory_id: str = eqx.field(static=True)
    resource: BoundedResource = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    log_id: str = eqx.field(static=True)


def _classify_las_section(header_line: str, /) -> str:
    body = header_line[1:].strip()
    if not body:
        raise ValueError("LAS section header cannot be empty.")
    name = body.split("|", 1)[0].split()
    if not name:
        raise ValueError("LAS section header cannot be empty.")
    token = name[0].upper()
    if token == "V" or token.startswith("VERSION"):
        return "version"
    if token == "W" or token.startswith("WELL"):
        return "well"
    if token == "C" or token.startswith("CURVE") or token == "LOG_DEFINITION":
        return "curve"
    if token == "A" or token.startswith("ASCII") or token == "LOG_DATA":
        return "data"
    return "other"


def _parse_las_header_line(line: str, /) -> tuple[str, str, str]:
    if "." not in line:
        raise ValueError("Malformed LAS header line; missing '.' delimiter.")
    left, right = line.split(".", 1)
    mnem = left.strip().upper()
    if not mnem:
        raise ValueError("LAS header mnemonic must be non-empty.")
    if not right:
        return mnem, "", ""
    if right[0].isspace():
        unit = ""
        after_unit = right
    else:
        split_at = len(right)
        for index, character in enumerate(right):
            if character.isspace() or character == ":":
                split_at = index
                break
        unit = right[:split_at].strip()
        after_unit = right[split_at:]
    data_part = after_unit.split(":", 1)[0] if ":" in after_unit else after_unit
    return mnem, unit, data_part.strip()


def _parse_las_version_policy(
    version_fields: dict[str, str], /
) -> tuple[int, bool, _LasDelimiter]:
    vers_tokens = version_fields.get("VERS", "").split()
    if not vers_tokens:
        raise ValueError("LAS version section requires VERS.")
    try:
        version_value = float(vers_tokens[0])
    except ValueError as error:
        raise ValueError("LAS VERS value must be numeric.") from error
    if version_value == 2.0:
        major = 2
    elif version_value == 3.0:
        major = 3
    else:
        raise ValueError("Only CWLS LAS 2.0 and 3.0 files are supported.")
    wrap_token = version_fields.get("WRAP", "").strip().upper()
    if wrap_token == "NO":
        wrapped = False
    elif wrap_token == "YES":
        if major == 3:
            raise ValueError("CWLS LAS 3.0 forbids WRAP=YES.")
        wrapped = True
    else:
        raise ValueError("LAS version section requires WRAP to be YES or NO.")
    dlm_token = version_fields.get("DLM", "SPACE").strip().upper()
    delimiter: _LasDelimiter = parse_typed(dlm_token, _LasDelimiter, "LAS delimiter")
    if wrapped and delimiter != "SPACE":
        raise ValueError("LAS WRAP=YES requires SPACE delimiter.")
    return major, wrapped, delimiter


def _split_las_data_line(raw_line: str, delimiter: _LasDelimiter, /) -> list[str]:
    match delimiter:
        case "SPACE":
            return raw_line.split()
        case "COMMA":
            row = next(csv.reader([raw_line.strip()], delimiter=","))
            return [item.strip() for item in row]
        case "TAB":
            return [item.strip() for item in raw_line.rstrip("\r\n").split("\t")]
        case _:
            assert_never(delimiter)


def _parse_las_float(token: str, label: str, /) -> float:
    try:
        return float(token)
    except ValueError as error:
        raise ValueError(f"LAS {label} token {token!r} is not a valid number.") from error


def _collect_las_sections(
    lines: Iterator[str], limits: ResourceLimits, /
) -> tuple[
    dict[str, str],
    dict[str, str],
    list[tuple[str, str]],
    dict[str, int],
    str,
]:
    section: str | None = None
    version_fields: dict[str, str] = {}
    well_fields: dict[str, str] = {}
    curves: list[tuple[str, str]] = []
    curve_indices: dict[str, int] = {}
    header_count = 0

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("~"):
            section = _classify_las_section(stripped)
            if section == "data":
                return version_fields, well_fields, curves, curve_indices, stripped
            continue
        if section in {"version", "well", "curve"}:
            header_count += 1
            if header_count > limits.max_attributes:
                raise ValueError("LAS selected curve exceeds decoded resource limits.")
        if section == "version":
            mnem, _, value = _parse_las_header_line(stripped)
            if mnem in {"VERS", "DLM", "WRAP"} and mnem in version_fields:
                raise ValueError(f"Duplicate LAS version field {mnem!r}.")
            version_fields[mnem] = value
        elif section == "well":
            mnem, _, value = _parse_las_header_line(stripped)
            if mnem == "NULL" and mnem in well_fields:
                raise ValueError("Duplicate LAS NULL field.")
            well_fields[mnem] = value
        elif section == "curve":
            mnem, unit, _ = _parse_las_header_line(stripped)
            if mnem in curve_indices:
                raise ValueError(f"Duplicate LAS curve mnemonic {mnem!r}.")
            curve_indices[mnem] = len(curves)
            curves.append((mnem, unit))
    raise ValueError("LAS file is missing log data.")


def _las_data_lines(lines: Iterator[str], /) -> Iterator[str]:
    in_data = True
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("~"):
            section = _classify_las_section(stripped)
            if section != "other":
                raise ValueError(
                    "LAS contains an unexpected section following the log data."
                )
            in_data = False
        elif in_data and stripped and not stripped.startswith("#"):
            yield line


def _stream_las_rows(
    data_lines: Iterator[str],
    *,
    n_curves: int,
    target_column: int,
    curve_name: str,
    wrapped: bool,
    delimiter: _LasDelimiter,
    limits: ResourceLimits,
) -> tuple[np.ndarray, np.ndarray]:
    depths: list[float] = []
    values: list[float] = []
    pending: list[str] = []
    for raw_line in data_lines:
        tokens = _split_las_data_line(raw_line, delimiter)
        if not wrapped:
            if len(tokens) != n_curves:
                raise ValueError(
                    "LAS data row column count does not match curve definitions."
                )
            row_tokens = tokens
        else:
            if len(pending) + len(tokens) > n_curves:
                raise ValueError("LAS wrapped data row exceeds declared curve count.")
            pending.extend(tokens)
            if len(pending) < n_curves:
                continue
            row_tokens = pending
            pending = []
        if 3 * (len(depths) + 1) > limits.max_nodes:
            raise ValueError("LAS selected curve exceeds decoded resource limits.")
        depths.append(_parse_las_float(row_tokens[0], "depth"))
        values.append(_parse_las_float(row_tokens[target_column], curve_name))
    if pending:
        raise ValueError("LAS wrapped data row is truncated.")
    if not depths:
        raise ValueError("LAS index and selected curve must be matching vectors.")
    return np.asarray(depths, dtype=np.float64), np.asarray(values, dtype=np.float64)


def _parse_las_document(
    lines: Iterator[str],
    *,
    curve_name: str,
    expected_depth_unit: str,
    limits: ResourceLimits,
) -> tuple[np.ndarray, np.ndarray, str, str, float]:
    (
        version_fields,
        well_fields,
        curves,
        curve_indices,
        section_header,
    ) = _collect_las_sections(lines, limits)
    major, wrapped, delimiter = _parse_las_version_policy(version_fields)
    if not curves:
        raise ValueError("LAS file is missing curve definitions.")
    _, separator, association = section_header.partition("|")
    if major == 3 and separator and association.strip().upper() != "LOG_DEFINITION":
        raise ValueError(
            "LAS log data must reference the admitted Log_Definition section."
        )
    if curve_name not in curve_indices:
        raise ValueError("Requested LAS curve is absent.")
    depth_name = curves[0][1].strip().upper()
    if not depth_name or depth_name != expected_depth_unit:
        raise ValueError("LAS measured-depth index unit is absent or unexpected.")
    if "NULL" not in well_fields or not well_fields["NULL"]:
        raise ValueError("LAS well section requires a finite NULL sentinel.")
    null_value = _parse_las_float(well_fields["NULL"], "NULL")
    if not np.isfinite(null_value):
        raise ValueError("LAS NULL sentinel must be finite.")
    target_column = curve_indices[curve_name]
    depths, values = _stream_las_rows(
        _las_data_lines(lines),
        n_curves=len(curves),
        target_column=target_column,
        curve_name=curve_name,
        wrapped=wrapped,
        delimiter=delimiter,
        limits=limits,
    )
    unit_label = curves[target_column][1].strip()
    return depths, values, depth_name, unit_label, null_value


def read_las_curve(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    trajectory: BoreholeTrajectory,
    mnemonic: str,
    measured_depth_unit: UnitDefinition,
    expected_index_unit_label: str,
) -> QualifiedWellLog:
    if not isinstance(trajectory, BoreholeTrajectory):
        raise TypeError("LAS curve requires a qualified BoreholeTrajectory.")
    curve_name = str(mnemonic).strip().upper()
    expected_depth_unit = str(expected_index_unit_label).strip().upper()
    if not curve_name or not expected_depth_unit:
        raise ValueError("LAS curve mnemonic and expected index-unit label are required.")
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    try:
        with TextIOWrapper(BytesIO(resource.data), encoding="utf-8-sig") as stream:
            raw_depth, values, depth_name, unit_label, null = _parse_las_document(
                iter(stream),
                curve_name=curve_name,
                expected_depth_unit=expected_depth_unit,
                limits=limits,
            )
    except UnicodeDecodeError as error:
        raise ValueError("LAS file must be valid UTF-8 text.") from error
    if np.any(raw_depth == null):
        raise ValueError("LAS measured depths cannot contain the NULL sentinel.")
    factor = float(conversion_factor(measured_depth_unit, METER))
    depth = raw_depth * factor
    if np.any(~np.isfinite(depth)):
        raise ValueError("LAS measured depth must be finite and strictly monotonic.")
    steps = np.diff(depth)
    if steps.size and np.all(steps < 0):
        depth, values = depth[::-1], values[::-1]
    elif np.any(steps <= 0):
        raise ValueError("LAS measured depth must be finite and strictly monotonic.")
    stations = np.asarray(trajectory.measured_depth_m)
    if depth[0] < stations[0] or depth[-1] > stations[-1]:
        raise ValueError("LAS curve lies outside the qualified borehole trajectory.")
    valid = np.isfinite(values) & (values != null)
    data = np.where(valid, values, 0.0)
    identity = canonical_fingerprint(
        {
            "kind": "qualified-las-curve",
            "resource": resource.manifest.content_sha256,
            "trajectory": trajectory.trajectory_id,
            "mnemonic": curve_name,
            "value_unit_label": unit_label,
            "depth_unit_label": depth_name,
            "depth_unit": measured_depth_unit.unit_id,
            "depth_m": depth,
            "values": data,
            "valid": valid,
        }
    )
    report = AdapterReport(
        AdapterStatus.DECLARED_LOSS,
        "LAS",
        "QualifiedWellLog",
        source_id=resource.manifest.content_sha256,
        target_id=identity,
        source_profile=AdapterFormatProfile(
            "LAS", qualifiers={"profile": "2-or-3-selected-curve"}
        ),
        preserved_fields=(
            "measured depth",
            "selected curve values and null mask",
            "curve mnemonic and unit label",
            "exact source bytes",
        ),
        assumptions=(
            "Caller explicitly binds the matched LAS depth-unit label to the supplied UnitDefinition.",
            "Curve value unit remains an uninterpreted external label until a modality adapter qualifies it.",
        ),
        losses=(
            AdapterLoss(
                "unselected-curves-and-headers",
                "import",
                "dropped",
                "Only the requested curve is materialized; exact source bytes remain retained.",
                changes_interpretation=False,
            ),
        ),
        capabilities=(
            AdapterCapability("borehole-log"),
            AdapterCapability("explicit-null-mask"),
        ),
    )
    return QualifiedWellLog(
        jnp.asarray(depth),
        jnp.asarray(data),
        jnp.asarray(valid),
        curve_name,
        unit_label,
        null,
        trajectory.trajectory_id,
        resource,
        report,
        identity,
    )


__all__ = ["QualifiedWellLog", "read_las_curve"]
