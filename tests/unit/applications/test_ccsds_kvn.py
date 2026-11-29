#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import pytest

from phydrax.applications.astrodynamics import (
    CcsdsHeader,
    CcsdsMessageKind,
    parse_ccsds_kvn,
)


_HEADER = (
    "CCSDS_OEM_VERS = 2.0\nCREATION_DATE = 2026-01-01T00:00:00\nORIGINATOR = PHYDRA\n"
)
_FIRST_ROW = "2026-01-01T00:00:00 1 2 3 4 5 6"
_SECOND_ROW = "2026-01-01T00:00:01 7 8 9 10 11 12"
_FIRST_BLOCK = (
    "META_START\n"
    "OBJECT_NAME = TEST SAT\n"
    "REF_FRAME = ICRF\n"
    "X_FRAME_NOTE = custom = value\n"
    "META_STOP\n"
    f"{_FIRST_ROW}\n"
)


def test_oem_preserves_order_across_metadata_and_data_blocks() -> None:
    message = parse_ccsds_kvn(
        _HEADER + "COMMENT before metadata\n" + _FIRST_BLOCK + "\n"
        "META_START\n"
        "COMMENT inside the second metadata block\n"
        "REF_FRAME = GCRF\n"
        "TIME_SYSTEM = UTC\n"
        "META_STOP\n"
        f"{_SECOND_ROW}\n"
        "X_DATA_NOTE = after records\n",
        "OEM",
    )
    assert message.kind == "OEM"
    assert message.header == CcsdsHeader(
        "2.0",
        "2026-01-01T00:00:00",
        "PHYDRA",
        ("before metadata", "inside the second metadata block"),
    )
    assert message.metadata == (
        ("OBJECT_NAME", "TEST SAT"),
        ("REF_FRAME", "ICRF"),
        ("REF_FRAME", "GCRF"),
        ("TIME_SYSTEM", "UTC"),
    )
    assert message.data == (tuple(_FIRST_ROW.split()), tuple(_SECOND_ROW.split()))
    assert message.raw_extensions == (
        ("X_FRAME_NOTE", "custom = value"),
        ("X_DATA_NOTE", "after records"),
    )


@pytest.mark.parametrize(
    ("body", "diagnostic"),
    [
        ("\nMETA_START\nMETA_START\n", r"line 6: nested META_START"),
        ("META_STOP\n", r"line 4: META_STOP without META_START"),
        (_FIRST_BLOCK + "META_STOP\n", r"line 10: META_STOP without META_START"),
        (
            _FIRST_BLOCK + "META_START\nTIME_SYSTEM = UTC\n",
            r"line 10: META_START without META_STOP",
        ),
        (
            _FIRST_BLOCK + f"META_START\n{_SECOND_ROW}\nMETA_STOP\n",
            r"line 11: expected key/value inside metadata",
        ),
    ],
    ids=("nested-start", "stop-in-header", "stop-in-data", "unclosed", "row-in-metadata"),
)
def test_oem_reports_invalid_metadata_transition(body: str, diagnostic: str) -> None:
    with pytest.raises(ValueError, match=diagnostic):
        parse_ccsds_kvn(_HEADER + body, "OEM")


@pytest.mark.parametrize(
    ("kind", "payload"),
    [
        ("OPM", ("X", "123.0")),
        ("APM", ("Q1", "0.0")),
        ("CDM", ("MISS_DISTANCE", "125.0")),
    ],
    ids=("opm", "apm", "cdm"),
)
def test_markerless_products_preserve_key_value_payloads(
    kind: CcsdsMessageKind,
    payload: tuple[str, str],
) -> None:
    key, value = payload
    message = parse_ccsds_kvn(
        _HEADER.replace("OEM", kind) + f"{key} = {value}\nX_NOTE = unrecognized\n",
        kind,
    )
    assert message.kind == kind
    assert message.header.version == "2.0"
    assert message.metadata == ()
    assert message.data == ()
    assert message.raw_extensions == (payload, ("X_NOTE", "unrecognized"))
