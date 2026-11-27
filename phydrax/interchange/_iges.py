#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Thin re-export facade for the IGES 5.3 B-Rep codec."""

from __future__ import annotations

from ._iges_brep import (
    _Resolver as _Resolver,
    decode_iges_bytes,
    decode_iges_resource,
    read_iges,
)
from ._iges_codec import _decode as _decode
from ._iges_writer import _IgesWriter as _IgesWriter, write_iges


__all__ = ["decode_iges_bytes", "decode_iges_resource", "read_iges", "write_iges"]
