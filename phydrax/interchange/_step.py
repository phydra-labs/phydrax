#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Thin re-export facade for the ISO 10303-21 (STEP Part 21) B-Rep codec."""

from __future__ import annotations

from ._step_brep import (
    _Decoder as _Decoder,
    decode_step_bytes,
    decode_step_resource,
    read_step,
)
from ._step_codec import (
    _decode_string as _decode_string,
    STEP_ENTITY_COVERAGE,
    StepSchema,
)
from ._step_writer import (
    _edge_sense_plane_conic as _edge_sense_plane_conic,
    _Writer as _Writer,
    write_step,
)


__all__ = [
    "STEP_ENTITY_COVERAGE",
    "StepSchema",
    "decode_step_bytes",
    "decode_step_resource",
    "read_step",
    "write_step",
]
