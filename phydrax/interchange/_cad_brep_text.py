#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Thin re-export facade for the OCCT BRep text codec."""

from __future__ import annotations

from ._brep_text_reader import (
    _Resolver as _Resolver,
    decode_brep_text_bytes,
    decode_brep_text_resource,
    read_brep_text,
)
from ._brep_text_scanner import (
    _decode as _decode,
    _Scanner as _Scanner,
    BRepTextVersion,
    np as np,
)
from ._brep_text_writer import _Writer as _Writer, write_brep_text


__all__ = [
    "BRepTextVersion",
    "decode_brep_text_bytes",
    "decode_brep_text_resource",
    "read_brep_text",
    "write_brep_text",
]
