#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from io import BytesIO, TextIOWrapper
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._external_resource import BoundedResource, read_bounded_resource, ResourceLimits
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ._report import (
    AdapterCapability,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
)
from ._time_reference import TimeReferenceContract


_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_RINEX_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")
_VALID_RINEX_SYSTEMS = frozenset({"G", "R", "E", "S", "C", "J", "I"})


class SINEXPositionSolution(StrictModule, NonTrainableState):
    stations: tuple[str, ...] = eqx.field(static=True)
    point_codes: tuple[str, ...] = eqx.field(static=True)
    solution_ids: tuple[str, ...] = eqx.field(static=True)
    reference_epochs: tuple[str, ...] = eqx.field(static=True)
    ecef_m: Array
    standard_deviation_m: Array
    frame_id: str = eqx.field(static=True)
    resource: BoundedResource = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    solution_id: str = eqx.field(static=True)


class RINEXObservationData(StrictModule, NonTrainableState):
    times_tai_seconds: Array
    satellites: tuple[str, ...] = eqx.field(static=True)
    observables: tuple[str, ...] = eqx.field(static=True)
    values: Array
    valid: Array
    resource: BoundedResource = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    observation_id: str = eqx.field(static=True)


def read_sinex_positions(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    frame_id: str,
) -> SINEXPositionSolution:
    frame = str(frame_id).strip()
    if not frame:
        raise ValueError("SINEX position import requires an explicit frame identity.")
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    try:
        text = resource.data.decode("ascii", errors="strict")
    except UnicodeDecodeError as error:
        raise ValueError("SINEX must be ASCII.") from error
    if not text.startswith("%=SNX"):
        raise ValueError("SINEX file lacks its required %=SNX header.")
    active = False
    grouped: dict[tuple[str, str, str, str], dict[str, tuple[float, float]]] = {}
    for line in text.splitlines():
        if line.startswith("+SOLUTION/ESTIMATE"):
            active = True
            continue
        if line.startswith("-SOLUTION/ESTIMATE"):
            active = False
            continue
        if not active or not line.strip() or line.startswith("*"):
            continue
        fields = line.split()
        if len(fields) < 10 or fields[1] not in ("STAX", "STAY", "STAZ"):
            continue
        if fields[6] != "m":
            raise ValueError("SINEX station coordinates must use meters.")
        key = (fields[2], fields[3], fields[4], fields[5])
        if key not in grouped and 6 * (len(grouped) + 1) > limits.max_nodes:
            raise ValueError("SINEX station solutions exceed the decoded-node limit.")
        component = fields[1][-1]
        if component in grouped.setdefault(key, {}):
            raise ValueError("SINEX station component is duplicated.")
        value, sigma = float(fields[8]), float(fields[9])
        if not np.isfinite(value) or not np.isfinite(sigma) or sigma < 0:
            raise ValueError("SINEX station estimates and sigmas must be finite.")
        grouped[key][component] = (value, sigma)
    complete = sorted(
        (key, value) for key, value in grouped.items() if set(value) == {"X", "Y", "Z"}
    )
    if not complete or len(complete) != len(grouped):
        raise ValueError("SINEX profile requires complete X/Y/Z station solutions.")
    stations, points, solutions, epochs = zip(*(key for key, _ in complete), strict=True)
    positions = np.asarray(
        [[values[axis][0] for axis in "XYZ"] for _, values in complete],
        dtype=np.float64,
    )
    deviations = np.asarray(
        [[values[axis][1] for axis in "XYZ"] for _, values in complete],
        dtype=np.float64,
    )
    identity = canonical_fingerprint(
        {
            "kind": "sinex-position-solution",
            "resource": resource.manifest.content_sha256,
            "frame_id": frame,
            "keys": [key for key, _ in complete],
            "positions_m": positions,
            "standard_deviation_m": deviations,
        }
    )
    report = AdapterReport(
        AdapterStatus.DECLARED_LOSS,
        "SINEX",
        "SINEXPositionSolution",
        source_id=resource.manifest.content_sha256,
        target_id=identity,
        source_profile=AdapterFormatProfile(
            "SINEX", qualifiers={"profile": "solution-estimate-position"}
        ),
        preserved_fields=(
            "station, point, solution, and reference-epoch identifiers",
            "ECEF position estimates and standard deviations in meters",
            "exact source bytes",
        ),
        assumptions=(
            "The caller binds the SINEX solution to the supplied reference-frame identity.",
        ),
        losses=(
            AdapterLoss(
                "non-position-solution-blocks",
                "import",
                "dropped",
                "Only complete STAX/STAY/STAZ solution estimates are normalized; all source bytes remain retained.",
                changes_interpretation=False,
            ),
        ),
        capabilities=(
            AdapterCapability("geodetic-position-solution"),
            AdapterCapability("measurement-uncertainty"),
        ),
    )
    return SINEXPositionSolution(
        tuple(stations),
        tuple(points),
        tuple(solutions),
        tuple(epochs),
        jnp.asarray(positions),
        jnp.asarray(deviations),
        frame,
        resource,
        report,
        identity,
    )


def _parse_rinex_version_line(line: str, /) -> tuple[int, int, str]:
    label = line[60:].strip()
    if "COMPACT RINEX FORMAT" in line.upper() or label.upper().startswith("CRINEX"):
        raise ValueError(
            "Hatanaka COMPACT RINEX FORMAT is not supported; decompress to RINEX first."
        )
    if label != "RINEX VERSION / TYPE":
        raise ValueError("RINEX file must begin with a RINEX VERSION / TYPE record.")
    version_text = line[:9].strip()
    match = _RINEX_VERSION_RE.match(version_text)
    if match is None:
        raise ValueError(f"Invalid RINEX version token {version_text!r}.")
    major = int(match.group(1))
    minor_text = match.group(2)
    if len(minor_text) == 1:
        minor = int(minor_text) * 10
    elif len(minor_text) == 2:
        minor = int(minor_text)
    else:
        raise ValueError(f"Unsupported RINEX version {version_text!r}.")
    supported = (
        (major == 2 and 10 <= minor <= 12)
        or (major == 3 and 0 <= minor <= 5)
        or (major == 4 and 0 <= minor <= 2)
    )
    if not supported:
        raise ValueError(
            f"Unsupported RINEX version {version_text!r}; expected 2.10-2.12, 3.00-3.05, or 4.00-4.02."
        )
    if len(line) <= 20 or line[20].upper() != "O":
        raise ValueError("RINEX file must be an observation ('O') file.")
    sys_char = line[40].upper() if len(line) > 40 else " "
    if sys_char in (" ", "M"):
        default_sys = "G"
    elif sys_char in _VALID_RINEX_SYSTEMS:
        default_sys = sys_char
    else:
        raise ValueError(f"Unsupported RINEX satellite system code {sys_char!r}.")
    return major, minor, default_sys


def _consume_rinex_v2_obs_line(
    line: str, v2_expected: int | None, v2_types: list[str], /
) -> int:
    count_field = line[:6].strip()
    if count_field:
        if v2_expected is not None:
            raise ValueError("Duplicate RINEX 2 # / TYPES OF OBSERV count.")
        v2_expected = int(count_field)
        if v2_expected <= 0:
            raise ValueError("RINEX 2 observation type count must be positive.")
    elif v2_expected is None:
        raise ValueError("RINEX 2 # / TYPES OF OBSERV continuation precedes count.")
    for slot in range(9):
        token = line[6 + 6 * slot : 6 + 6 * (slot + 1)].strip()
        if token:
            v2_types.append(token)
    return v2_expected


def _consume_rinex_v3_obs_line(
    line: str,
    current_sys: str | None,
    sys_expected: dict[str, int],
    sys_types: dict[str, list[str]],
    /,
) -> str:
    if line and line[0] != " ":
        sys_id = line[0].upper()
        if sys_id not in _VALID_RINEX_SYSTEMS:
            raise ValueError(f"Unsupported RINEX constellation {sys_id!r}.")
        if sys_id in sys_expected:
            raise ValueError(
                f"Duplicate RINEX constellation {sys_id!r} in SYS / # / OBS TYPES."
            )
        count = int(line[3:6].strip())
        if count <= 0:
            raise ValueError(f"RINEX observation count for {sys_id!r} must be positive.")
        sys_expected[sys_id] = count
        sys_types[sys_id] = []
        current_sys = sys_id
    elif current_sys is None or line[:6].strip():
        raise ValueError("Malformed RINEX 3/4 SYS / # / OBS TYPES continuation.")
    tokens = line[6:60].split()
    if len(tokens) > 13:
        raise ValueError("RINEX 3/4 SYS / # / OBS TYPES line exceeds 13 entries.")
    sys_types[current_sys].extend(tokens)
    return current_sys


def _finalize_rinex_header(
    major: int,
    v2_expected: int | None,
    v2_types: list[str],
    sys_expected: dict[str, int],
    sys_types: dict[str, list[str]],
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    if major == 2:
        if (
            v2_expected is None
            or len(v2_types) != v2_expected
            or len(set(v2_types)) != len(v2_types)
        ):
            raise ValueError("RINEX 2 header lacks valid unique # / TYPES OF OBSERV.")
        return tuple(v2_types), {}
    if not sys_types:
        raise ValueError("RINEX 3/4 header lacks SYS / # / OBS TYPES.")
    finalized: dict[str, tuple[str, ...]] = {}
    for sys_id, codes in sys_types.items():
        if len(codes) != sys_expected[sys_id] or len(set(codes)) != len(codes):
            raise ValueError(
                f"RINEX 3/4 SYS / # / OBS TYPES for {sys_id!r} is incomplete or duplicated."
            )
        finalized[sys_id] = tuple(codes)
    return (), finalized


def _rinex_scale_factors(
    scale_records: list[tuple[str, int, int, list[str]]],
    sys_obs_types: dict[str, tuple[str, ...]],
    /,
) -> dict[tuple[str, str], int]:
    factors: dict[tuple[str, str], int] = {}
    for system, scale, count, codes in scale_records:
        declared = sys_obs_types.get(system)
        if (
            declared is None
            or len(codes) != count
            or any(code not in declared for code in codes)
        ):
            raise ValueError(
                "RINEX SYS / SCALE FACTOR does not match declared observations."
            )
        for code in codes or declared:
            if (system, code) in factors:
                raise ValueError("Duplicate RINEX scale factor for an observable.")
            factors[system, code] = scale
    return factors


def _read_rinex_scale_line(
    line: str, records: list[tuple[str, int, int, list[str]]], /
) -> None:
    codes = line[10:60].split()
    if len(codes) > 12:
        raise ValueError("RINEX scale factor line exceeds 12 observation types.")
    if line[:10].strip():
        system = line[0].upper()
        scale = int(line[2:6])
        count = int(line[8:10].strip() or "0")
        if scale not in (1, 10, 100, 1000) or count < 0:
            raise ValueError("Invalid RINEX scale factor or observation count.")
        records.append((system, scale, count, codes))
    elif records and len(records[-1][3]) < records[-1][2]:
        records[-1][3].extend(codes)
    else:
        raise ValueError("Unexpected RINEX scale factor continuation.")


def _parse_rinex_header(
    lines: Iterator[str], limits: ResourceLimits, time_reference: TimeReferenceContract, /
) -> tuple[
    int, int, str, tuple[str, ...], dict[str, tuple[str, ...]], dict[tuple[str, str], int]
]:
    first = next(lines, None)
    if first is None:
        raise ValueError("RINEX observation file is empty.")
    major, minor, default_sys = _parse_rinex_version_line(first)
    v2_expected: int | None = None
    v2_types: list[str] = []
    sys_expected: dict[str, int] = {}
    sys_types: dict[str, list[str]] = {}
    current_sys: str | None = None
    scale_records: list[tuple[str, int, int, list[str]]] = []
    header_records = 1

    for line in lines:
        label = line[60:].strip()
        header_records += 1
        if header_records > limits.max_attributes:
            raise ValueError("RINEX header exceeds resource attribute limit.")
        if label == "END OF HEADER":
            v2_codes, system_codes = _finalize_rinex_header(
                major, v2_expected, v2_types, sys_expected, sys_types
            )
            factors = _rinex_scale_factors(scale_records, system_codes)
            return major, minor, default_sys, v2_codes, system_codes, factors
        if major == 2 and label == "# / TYPES OF OBSERV":
            v2_expected = _consume_rinex_v2_obs_line(line, v2_expected, v2_types)
        elif major in (3, 4) and label == "SYS / # / OBS TYPES":
            current_sys = _consume_rinex_v3_obs_line(
                line, current_sys, sys_expected, sys_types
            )
        elif major in (3, 4) and label == "SYS / SCALE FACTOR":
            _read_rinex_scale_line(line, scale_records)
        elif label == "TIME OF FIRST OBS":
            time_system = line[48:51].strip()
            source_scale = {"GPS": "gps", "GLO": "utc", "UTC": "utc"}.get(time_system)
            if source_scale is not None and time_reference.scale != source_scale:
                raise ValueError(
                    f"RINEX declared time system {time_system!r} conflicts with the supplied source-time contract."
                )
    raise ValueError("RINEX observation file is missing END OF HEADER.")


def _rinex_epoch_seconds(
    year: int, month: int, day: int, hour: int, minute: int, seconds_text: str, /
) -> float:
    try:
        sec = float(seconds_text.strip())
    except ValueError as error:
        raise ValueError("RINEX epoch seconds field is invalid.") from error
    if not np.isfinite(sec) or sec < 0.0 or sec >= 60.0:
        raise ValueError("RINEX epoch seconds must be finite in [0, 60).")
    try:
        base = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    except ValueError as error:
        raise ValueError("RINEX epoch calendar fields are invalid.") from error
    return (base - _UNIX_EPOCH).total_seconds() + sec


def _normalize_rinex_sv(raw: str, default_sys: str | None, /) -> str:
    if len(raw) != 3:
        raise ValueError(f"Invalid RINEX satellite identifier {raw!r}.")
    sys_char = default_sys if (raw[0] == " " and default_sys is not None) else raw[0]
    prn_text = raw[1:3].strip()
    if sys_char.upper() not in _VALID_RINEX_SYSTEMS or not prn_text.isdigit():
        raise ValueError(f"Invalid RINEX satellite identifier {raw!r}.")
    return f"{sys_char.upper()}{int(prn_text):02d}"


def _parse_rinex_slot(raw_field: str, /) -> float | None:
    stripped = raw_field.strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
    except ValueError as error:
        raise ValueError(
            f"RINEX observation field {stripped!r} is not numeric."
        ) from error
    if not np.isfinite(value):
        raise ValueError("RINEX observation values must be finite.")
    return value if value != 0.0 else None


def _check_rinex_node_budget(
    n_epochs: int, n_sv: int, n_requested: int, limits: ResourceLimits, /
) -> None:
    decoded_nodes = n_epochs + n_sv + n_epochs * n_sv * n_requested
    if decoded_nodes > limits.max_nodes:
        raise ValueError(
            "Selected RINEX observables exceed resource limits or are not real numeric."
        )


def _read_v2_epoch_svs(
    header: str,
    lines: Iterator[str],
    count: int,
    default_sys: str,
) -> list[str]:
    epoch_svs: list[str] = []
    sv_line = header
    while len(epoch_svs) < count:
        take = min(12, count - len(epoch_svs))
        for slot in range(take):
            token = sv_line[32 + 3 * slot : 32 + 3 * (slot + 1)]
            epoch_svs.append(_normalize_rinex_sv(token, default_sys))
        if len(epoch_svs) < count:
            sv_line = _next_rinex_record(lines, "RINEX 2 satellite list continuation")
    if len(set(epoch_svs)) != len(epoch_svs):
        raise ValueError("Duplicate satellite within one RINEX 2 epoch.")
    return epoch_svs


def _next_rinex_record(lines: Iterator[str], context: str, /) -> str:
    line = next(lines, None)
    if line is None:
        raise ValueError(f"Truncated {context}.")
    return line


def _skip_rinex_event(lines: Iterator[str], flag: int, count: int, /) -> None:
    if count < 0:
        raise ValueError("Invalid RINEX special event count.")
    for _ in range(count):
        line = _next_rinex_record(lines, "RINEX special event block")
        if flag == 4 and line[60:].strip() in {
            "# / TYPES OF OBSERV",
            "SYS / # / OBS TYPES",
            "SYS / SCALE FACTOR",
            "TIME OF FIRST OBS",
            "RCV CLOCK OFFS APPL",
            "WAVELENGTH FACT L1/2",
        }:
            raise ValueError("RINEX event changes the admitted observation schema.")


def _read_v2_epoch_observations(
    lines: Iterator[str],
    epoch_svs: list[str],
    lines_per_sv: int,
    req_cols: tuple[tuple[int, int], ...],
) -> dict[str, dict[int, float]]:
    epoch_map: dict[str, dict[int, float]] = {}
    for sv in epoch_svs:
        sv_lines = [
            _next_rinex_record(lines, "RINEX 2 observation block")
            for _ in range(lines_per_sv)
        ]
        sv_obs: dict[int, float] = {}
        for req_idx, obs_col in req_cols:
            line_no, slot_no = divmod(obs_col, 5)
            parsed = _parse_rinex_slot(
                sv_lines[line_no][16 * slot_no : 16 * slot_no + 14]
            )
            if parsed is not None:
                sv_obs[req_idx] = parsed
        epoch_map[sv] = sv_obs
    return epoch_map


def _parse_rinex_v2_body(
    lines: Iterator[str],
    default_sys: str,
    obs_types: tuple[str, ...],
    requested: tuple[str, ...],
    limits: ResourceLimits,
) -> tuple[list[float], list[dict[str, dict[int, float]]], set[str]]:
    req_cols = tuple((i, obs_types.index(name)) for i, name in enumerate(requested))
    lines_per_sv = (len(obs_types) + 4) // 5
    times: list[float] = []
    records: list[dict[str, dict[int, float]]] = []
    sv_set: set[str] = set()

    for header in lines:
        if not header.strip():
            continue
        if len(header) < 32:
            raise ValueError("Malformed RINEX 2 epoch header.")
        flag = int(header[28:29])
        count = int(header[29:32].strip())
        if flag == 6:
            raise ValueError("RINEX epoch flag 6 (cycle slip record) is not supported.")
        if flag in (2, 3, 4, 5):
            _skip_rinex_event(lines, flag, count)
            continue
        if flag not in (0, 1) or count < 0:
            raise ValueError(f"Unsupported RINEX 2 epoch flag {flag} or count {count}.")
        yy = int(header[1:3].strip())
        if not (0 <= yy <= 99):
            raise ValueError("RINEX 2 two-digit year must be in 0..99.")
        year = 1900 + yy if yy >= 80 else 2000 + yy
        epoch_sec = _rinex_epoch_seconds(
            year,
            int(header[4:6].strip()),
            int(header[7:9].strip()),
            int(header[10:12].strip()),
            int(header[13:15].strip()),
            header[15:26],
        )
        epoch_svs = _read_v2_epoch_svs(header, lines, count, default_sys)
        sv_set.update(epoch_svs)
        _check_rinex_node_budget(len(times) + 1, len(sv_set), len(requested), limits)
        epoch_map = _read_v2_epoch_observations(lines, epoch_svs, lines_per_sv, req_cols)
        times.append(epoch_sec)
        records.append(epoch_map)
    return times, records, sv_set


def _parse_rinex_v3_body(
    lines: Iterator[str],
    sys_obs_types: dict[str, tuple[str, ...]],
    high_precision_epoch: bool,
    factors: dict[tuple[str, str], int],
    requested: tuple[str, ...],
    limits: ResourceLimits,
) -> tuple[list[float], list[dict[str, dict[int, float]]], set[str]]:
    req_by_sys: dict[str, tuple[tuple[int, int, int], ...]] = {}
    for sys_id, codes in sys_obs_types.items():
        index_map = {code: pos for pos, code in enumerate(codes)}
        req_by_sys[sys_id] = tuple(
            (req_idx, index_map[name], factors.get((sys_id, name), 1))
            for req_idx, name in enumerate(requested)
            if name in index_map
        )
    times: list[float] = []
    records: list[dict[str, dict[int, float]]] = []
    sv_set: set[str] = set()

    for header in lines:
        if not header.strip():
            continue
        if not header.startswith(">") or len(header) < 35:
            raise ValueError("Malformed RINEX 3/4 epoch header.")
        flag = int(header[31:32])
        count = int(header[32:35].strip())
        if flag == 6:
            raise ValueError("RINEX epoch flag 6 (cycle slip record) is not supported.")
        if flag in (2, 3, 4, 5):
            _skip_rinex_event(lines, flag, count)
            continue
        if flag not in (0, 1):
            raise ValueError(f"Unsupported RINEX 3/4 epoch flag {flag}.")
        if count < 0:
            raise ValueError("Invalid RINEX 3/4 satellite count.")
        seconds_text = header[18:29]
        if high_precision_epoch and (subseconds := header[57:62].strip()):
            if (
                len(subseconds) != 5
                or not subseconds.isdigit()
                or not re.fullmatch(r"\d{1,2}\.\d{7}", seconds_text.strip())
            ):
                raise ValueError("Invalid RINEX 4.02 additional epoch precision.")
            seconds_text += subseconds
        epoch_sec = _rinex_epoch_seconds(
            int(header[2:6].strip()),
            int(header[7:9].strip()),
            int(header[10:12].strip()),
            int(header[13:15].strip()),
            int(header[16:18].strip()),
            seconds_text,
        )
        epoch_map: dict[str, dict[int, float]] = {}
        for _ in range(count):
            obs_line = _next_rinex_record(lines, "RINEX 3/4 observation block")
            sv = _normalize_rinex_sv(obs_line[:3], None)
            if sv in epoch_map:
                raise ValueError(f"Duplicate satellite {sv!r} within one RINEX epoch.")
            sys_id = sv[0]
            if sys_id not in req_by_sys:
                raise ValueError(
                    f"RINEX observation references undeclared constellation {sys_id!r}."
                )
            sv_set.add(sv)
            _check_rinex_node_budget(len(times) + 1, len(sv_set), len(requested), limits)
            sv_obs: dict[int, float] = {}
            for req_idx, obs_col, scale in req_by_sys[sys_id]:
                parsed = _parse_rinex_slot(
                    obs_line[3 + 16 * obs_col : 3 + 16 * obs_col + 14]
                )
                if parsed is not None:
                    sv_obs[req_idx] = parsed / scale
            epoch_map[sv] = sv_obs
        times.append(epoch_sec)
        records.append(epoch_map)
        _check_rinex_node_budget(len(times), len(sv_set), len(requested), limits)
    return times, records, sv_set


def read_rinex_observations(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    time_reference: TimeReferenceContract,
    observables: Sequence[str],
) -> RINEXObservationData:
    if (
        time_reference.epoch_nominal_seconds is None
        or time_reference.scale == "source-relative"
    ):
        raise ValueError(
            "RINEX timestamps require an explicit absolute source-time contract and nominal epoch."
        )
    requested = tuple(str(value).strip() for value in observables)
    if (
        not requested
        or any(not value for value in requested)
        or len(set(requested)) != len(requested)
    ):
        raise ValueError("RINEX observable names must be explicit, nonempty, and unique.")
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    try:
        with TextIOWrapper(BytesIO(resource.data), encoding="ascii") as stream:
            lines = (line.removesuffix("\n") for line in stream)
            major, minor, default_sys, v2_types, sys_obs_types, factors = (
                _parse_rinex_header(lines, limits, time_reference)
            )
            if major == 2:
                if any(name not in v2_types for name in requested):
                    raise ValueError("Requested RINEX observable is absent.")
                epoch_times, epoch_records, sv_set = _parse_rinex_v2_body(
                    lines, default_sys, v2_types, requested, limits
                )
            else:
                declared = {code for codes in sys_obs_types.values() for code in codes}
                if any(name not in declared for name in requested):
                    raise ValueError("Requested RINEX observable is absent.")
                epoch_times, epoch_records, sv_set = _parse_rinex_v3_body(
                    lines,
                    sys_obs_types,
                    major == 4 and minor == 2,
                    factors,
                    requested,
                    limits,
                )
    except UnicodeDecodeError as error:
        raise ValueError("RINEX observation file must be strict ASCII.") from error
    if not epoch_times or not sv_set:
        raise ValueError("RINEX dataset lacks time or satellite observations.")
    satellites = tuple(sorted(sv_set))
    sv_index = {sv: pos for pos, sv in enumerate(satellites)}
    _check_rinex_node_budget(len(epoch_times), len(satellites), len(requested), limits)
    values = np.full(
        (len(epoch_times), len(satellites), len(requested)), np.nan, dtype=np.float64
    )
    for t_idx, epoch_map in enumerate(epoch_records):
        for sv, obs_map in epoch_map.items():
            s_idx = sv_index[sv]
            for obs_idx, val in obs_map.items():
                values[t_idx, s_idx, obs_idx] = val
    nominal_source = np.asarray(epoch_times, dtype=np.float64)
    recorded = nominal_source - time_reference.epoch_nominal_seconds
    times_tai = np.asarray(time_reference.to_tai(recorded), dtype=np.float64)
    valid = np.isfinite(values)
    data = np.where(valid, values, 0.0)
    identity = canonical_fingerprint(
        {
            "kind": "rinex-observation-data",
            "resource": resource.manifest.content_sha256,
            "time_contract": time_reference.time_id,
            "times_tai_seconds": times_tai,
            "satellites": satellites,
            "observables": requested,
            "values": data,
            "valid": valid,
        }
    )
    report = AdapterReport(
        AdapterStatus.DECLARED_LOSS,
        "RINEX",
        "RINEXObservationData",
        source_id=resource.manifest.content_sha256,
        target_id=identity,
        source_profile=AdapterFormatProfile(
            "RINEX",
            qualifiers={
                "profile": "selected-observables",
                "revision": f"{major}.{minor:02d}",
                "time_scale": time_reference.scale,
                "observables": ",".join(requested),
            },
        ),
        preserved_fields=(
            "selected time/satellite/observable values and validity",
            "absolute TAI timestamps through the supplied source-time contract",
            "exact source bytes",
        ),
        assumptions=(
            "The caller binds decoded nominal timestamps to the supplied source-time contract.",
        ),
        losses=(
            AdapterLoss(
                "unselected-observables-and-headers",
                "import",
                "dropped",
                "Only requested observables are normalized; all source bytes remain retained.",
                changes_interpretation=False,
            ),
        ),
        capabilities=(
            AdapterCapability("gnss-observations"),
            AdapterCapability("absolute-time"),
            AdapterCapability("sample-validity"),
        ),
    )
    return RINEXObservationData(
        jnp.asarray(times_tai),
        satellites,
        requested,
        jnp.asarray(data),
        jnp.asarray(valid),
        resource,
        report,
        identity,
    )


__all__ = [
    "RINEXObservationData",
    "SINEXPositionSolution",
    "read_rinex_observations",
    "read_sinex_positions",
]
