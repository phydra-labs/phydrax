#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""IGES 5.3 section parsing, typed parameter access, and unit decoding."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

import numpy as np

from ._cad_policy import refuse


_FORMAT = "iges"
_MAX_OFFSET_SURFACE_DEPTH = 512
_MAX_COMPOSITE_SEGMENTS = 65_536
_SCHEMA = "iges-5.3"

# IGES global unit flags: (standard name, rational meters per unit).
_UNITS: dict[int, tuple[str, Fraction]] = {
    1: ("INCH", Fraction(254, 10_000)),
    2: ("MM", Fraction(1, 1_000)),
    4: ("FT", Fraction(3_048, 10_000)),
    5: ("MI", Fraction(1_609_344, 1_000)),
    6: ("M", Fraction(1)),
    7: ("KM", Fraction(1_000)),
    8: ("MIL", Fraction(254, 10_000_000)),
    9: ("UM", Fraction(1, 1_000_000)),
    10: ("CM", Fraction(1, 100)),
    11: ("UIN", Fraction(254, 10_000_000_000)),
}
_UNIT_NAMES: dict[str, int] = {
    "IN": 1,
    "INCH": 1,
    "MM": 2,
    "FT": 4,
    "MI": 5,
    "M": 6,
    "KM": 7,
    "MIL": 8,
    "UM": 9,
    "MICRON": 9,
    "CM": 10,
    "UIN": 11,
}
_DROPPABLE = frozenset(
    (
        0,
        202,
        206,
        208,
        210,
        212,
        214,
        216,
        218,
        220,
        222,
        228,
        230,
        302,
        304,
        306,
        308,
        310,
        312,
        314,
        316,
        320,
        322,
        402,
        404,
        406,
        408,
        410,
        412,
        414,
        416,
        418,
        420,
        422,
        430,
    )
)


@dataclass(frozen=True, slots=True)
class _Hollerith:
    text: str


type _Parameter = int | float | str | _Hollerith | None


@dataclass(frozen=True, slots=True)
class _Entry:
    """One directory entry and its decoded parameter list."""

    number: int
    entity_type: int
    transform: int
    form: int
    parameters: tuple[_Parameter, ...]
    entity_label: str = ""
    param_offset: int = 0

    @property
    def name(self) -> str:
        return f"D{self.number} E{self.entity_type}"


def _integer(value: _Parameter, label: str, default: int | None = None) -> int:
    if value is None:
        if default is None:
            raise refuse(
                "malformed",
                label,
                "iges.parameters.integer must be present; got a missing parameter",
            )
        return default
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, _Hollerith):
        raise refuse(
            "malformed",
            label,
            "iges.parameters.integer must contain integer text; got a Hollerith string",
        )
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as error:
            raise refuse(
                "malformed",
                label,
                f"iges.parameters.integer must contain integer text; got {value!r}",
            ) from error
    raise refuse(
        "malformed",
        label,
        f"iges.parameters.integer must contain integer text; got {value!r}",
    )


def _real(value: _Parameter, label: str, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise refuse(
                "malformed",
                label,
                "iges.parameters.real must be present; got a missing parameter",
            )
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
    elif isinstance(value, _Hollerith):
        raise refuse(
            "malformed",
            label,
            "iges.parameters.real must contain real-number text; got a Hollerith string",
        )
    elif isinstance(value, str):
        try:
            number = float(value.replace("D", "E").replace("d", "e"))
        except ValueError as error:
            raise refuse(
                "malformed",
                label,
                f"iges.parameters.real must contain real-number text; got {value!r}",
            ) from error
    else:
        raise refuse(
            "malformed",
            label,
            f"iges.parameters.real must contain real-number text; got {value!r}",
        )
    if not isfinite(number):
        raise refuse(
            "malformed", label, f"iges.parameters.real must be finite; got {number!r}"
        )
    return number


def _string(value: _Parameter) -> str:
    if isinstance(value, _Hollerith):
        return value.text
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


@dataclass(slots=True)
class _File:
    unit_flag: int
    unit_meters: Fraction
    entries: dict[int, _Entry]
    minimum_resolution: _Parameter
    minimum_resolution_raw: str | None = None
    arena: bytes = b""
    param_offsets: np.ndarray | None = None
    param_lengths: np.ndarray | None = None
    bulk_param_reals: dict[int, np.ndarray] | None = None

    def raw_param_text(self, flat_index: int, /) -> str | None:
        if self.param_offsets is None or self.param_lengths is None:
            return None
        off = int(self.param_offsets[flat_index])
        ln = int(self.param_lengths[flat_index])
        return self.arena[off : off + ln].decode("ascii")


def _units(values: list[_Parameter]) -> tuple[int, Fraction]:
    padded = values + [None] * max(0, 16 - len(values))
    scale = _real(padded[12], "G13", 1.0)
    if scale != 1.0:
        raise refuse(
            "units", "G13", f"iges.global.model_scale must equal 1; got {scale!r}"
        )
    flag = _integer(padded[13], "G14", 1)
    name = _string(padded[14]).strip().upper()
    if flag == 3:
        if name not in _UNIT_NAMES:
            raise refuse(
                "units",
                "G15",
                f"iges.global.unit_name must name a supported length unit; got {name!r}",
            )
        flag = _UNIT_NAMES[name]
    if flag not in _UNITS:
        raise refuse(
            "units",
            "G14",
            f"iges.global.unit_flag must name a supported length unit; got {flag}",
        )
    if name and _UNIT_NAMES.get(name, flag) != flag:
        raise refuse(
            "units",
            "G15",
            f"iges.global.unit_name must agree with unit flag {flag}; got {name!r}",
        )
    return flag, _UNITS[flag][1]


_BSPLINE_REAL_START: dict[int, int] = {126: 6, 128: 9}


def _decode(data: bytes | bytearray | memoryview) -> _File:
    from .._meshcore import NativeIgesDocument
    from .._meshcore._cad_brep import NativeEntityInputError

    bulk_reals: dict[int, np.ndarray] = {}
    with NativeIgesDocument(memoryview(data), validate_graph=False) as doc:
        ast = doc.export_ast()
        if not ast.ok:
            label = (
                f"D{ast.error_de_pointer}"
                if ast.error_de_pointer > 0
                else f"line {ast.error_line_number}"
            )
            chain = tuple(f"D{p}" for p in ast.error_chain)
            # IgesErrorKind: 4=kUnsupportedFormat, 20=kDanglingReference, 21=kCyclicReference
            if ast.error_kind == 4:
                raise refuse("unsupported-entity", label, ast.error_message, chain)
            if ast.error_kind == 20:
                raise refuse("dangling-reference", label, ast.error_message, chain)
            if ast.error_kind == 21:
                raise refuse("cyclic-reference", label, ast.error_message, chain)
            raise refuse("malformed", label, ast.error_message, chain)
        for entity_type, start_param in _BSPLINE_REAL_START.items():
            try:
                extracted = doc.extract_param_reals(
                    entity_type=entity_type,
                    start_param=start_param,
                    param_count=0,
                )
            except NativeEntityInputError:
                continue
            des = extracted.de_pointers.tolist()
            offs = extracted.offsets.tolist()
            vals = extracted.values
            for idx, de_ptr in enumerate(des):
                bulk_reals[de_ptr] = vals[offs[idx] : offs[idx + 1]]

    arena = ast.arena
    params_arr = ast.params
    p_kinds = params_arr["kind"].tolist()
    p_ints = params_arr["int_val"].tolist()
    p_reals = params_arr["real_val"].tolist()
    p_offs_arr = params_arr["raw_offset"]
    p_lens_arr = params_arr["raw_length"]
    p_offs = p_offs_arr.tolist()
    p_lens = p_lens_arr.tolist()

    def _is_hollerith_span(offset: int, length: int) -> bool:
        if offset < 2 or arena[offset - 1] != 72:  # b'H'
            return False
        digit_end = offset - 1
        digit_start = digit_end
        while digit_start > 0 and 48 <= arena[digit_start - 1] <= 57:
            digit_start -= 1
        if digit_start == digit_end:
            return False
        if digit_start > 0:
            prev = arena[digit_start - 1]
            if (65 <= prev <= 90) or (97 <= prev <= 122) or (48 <= prev <= 57):
                return False
        try:
            declared = int(arena[digit_start:digit_end])
        except ValueError:
            return False
        return declared == length

    def _materialize_param(idx: int) -> _Parameter:
        k = p_kinds[idx]
        if k == 0:
            return None
        if k == 1:
            return p_ints[idx]
        if k == 2:
            return p_reals[idx]
        off = p_offs[idx]
        ln = p_lens[idx]
        text = arena[off : off + ln].decode("ascii")
        if k == 3 and _is_hollerith_span(off, ln):
            return _Hollerith(text)
        return text

    g_off = ast.global_param_offset
    g_cnt = ast.global_param_count
    global_values: list[_Parameter] = [
        _materialize_param(i) for i in range(g_off, g_off + g_cnt)
    ]
    unit_flag, unit_meters = _units(global_values)

    min_res: _Parameter = global_values[18] if g_cnt > 18 else None
    min_res_raw: str | None = None
    if min_res is not None:
        g19_idx = g_off + 18
        if isinstance(min_res, _Hollerith):
            min_res_raw = min_res.text
        else:
            off = p_offs[g19_idx]
            ln = p_lens[g19_idx]
            min_res_raw = arena[off : off + ln].decode("ascii")

    entries: dict[int, _Entry] = {}
    de_ptrs = ast.entries["de_pointer"].tolist()
    e_types = ast.entries["entity_type"].tolist()
    e_transforms = ast.entries["transform_ptr"].tolist()
    e_forms = ast.entries["form"].tolist()
    e_offs = ast.entries["param_offset"].tolist()
    e_cnts = ast.entries["param_count"].tolist()
    e_labels = ast.entries["label"]
    p_kinds_arr = params_arr["kind"]
    for row_idx in range(len(de_ptrs)):
        de_ptr = de_ptrs[row_idx]
        entity_type = e_types[row_idx]
        off = e_offs[row_idx]
        cnt = e_cnts[row_idx]
        label_bytes = bytes(e_labels[row_idx]).split(b"\x00", 1)[0]
        start_real = _BSPLINE_REAL_START.get(entity_type)
        fast_tail = bulk_reals.get(de_ptr) if start_real is not None else None
        if (
            start_real is not None
            and fast_tail is not None
            and cnt >= start_real
            and fast_tail.size == cnt - start_real
            and bool(np.all(p_kinds_arr[off + start_real : off + cnt] == 2))
        ):
            head = tuple(_materialize_param(i) for i in range(off, off + start_real))
            params_tuple: tuple[_Parameter, ...] = head + tuple(fast_tail.tolist())
        else:
            params_tuple = tuple(_materialize_param(i) for i in range(off, off + cnt))
        entries[de_ptr] = _Entry(
            de_ptr,
            entity_type,
            e_transforms[row_idx],
            e_forms[row_idx],
            params_tuple,
            label_bytes.decode("ascii").strip(),
            param_offset=off,
        )
    return _File(
        unit_flag,
        unit_meters,
        entries,
        min_res,
        min_res_raw,
        arena,
        p_offs_arr,
        p_lens_arr,
        bulk_reals if bulk_reals else None,
    )
