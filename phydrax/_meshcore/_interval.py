#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Interval box/branch program execution and implicit face proposals."""

from __future__ import annotations

import ctypes
from typing import NamedTuple

import numpy as np

from ._runtime import (
    _current,
    _I32,
    _I64,
    _load_library,
    _native_integer_array,
    _P,
    _raise_for_call,
    _real_array,
    register_signatures,
)


class _IntervalBoxProgram(ctypes.Structure):
    _fields_ = (
        ("instructions", _P),
        ("instruction_count", _I64),
        ("indices", _P),
        ("index_count", _I64),
        ("parameters", _P),
        ("parameter_count", _I64),
        ("workspace_lower", _P),
        ("workspace_upper", _P),
        ("workspace_size", _I64),
        ("outputs", _P),
        ("output_count", _I64),
        ("guards", _P),
        ("guard_count", _I64),
    )


def _interval_program_arrays(
    instructions: object,
    indices: object,
    parameters: object,
    lower: object,
    upper: object,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    instruction_array = _native_integer_array(
        instructions, "instructions", np.dtype(np.int64)
    )
    index_array = _native_integer_array(indices, "indices", np.dtype(np.int64))
    parameter_array = _real_array(parameters, "parameters")
    lower_array = _real_array(lower, "lower")
    upper_array = _real_array(upper, "upper")
    if instruction_array.ndim != 2 or instruction_array.shape[1] != 8:
        raise ValueError("instructions must have shape (rows, 8).")
    if index_array.ndim != 1 or parameter_array.ndim != 1:
        raise ValueError("indices and parameters must be one-dimensional.")
    if lower_array.ndim != 1 or upper_array.shape != lower_array.shape:
        raise ValueError("lower and upper must be equal-shaped one-dimensional arrays.")
    if not lower_array.flags.writeable or not upper_array.flags.writeable:
        raise ValueError("lower and upper workspaces must be writable.")
    if np.shares_memory(lower_array, upper_array):
        raise ValueError("lower and upper workspaces must not overlap.")
    for input_array in (instruction_array, index_array, parameter_array):
        if np.shares_memory(input_array, lower_array) or np.shares_memory(
            input_array, upper_array
        ):
            raise ValueError(
                "interval program inputs must not overlap output workspaces."
            )
    return instruction_array, index_array, parameter_array, lower_array, upper_array


def implicit_face_proposals(
    coefficients: np.ndarray, face_rows: np.ndarray, points: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Propose implicit-face parameters, or return None for native fallback.

    Coefficients have shape ``(face_count, 3, 10)``, face rows shape
    ``(count,)``, and points shape ``(count, 3)``. The returned writable
    float64 arrays have shape ``(count,)``. Inputs must be aligned,
    C-contiguous float64 arrays and int64 face rows. None means the inputs
    are unsuitable, the optional entry is unavailable, or native declined
    the entire batch; no proposal is then usable.
    """
    if (
        not isinstance(coefficients, np.ndarray)
        or coefficients.dtype != np.dtype(np.float64)
        or coefficients.ndim != 3
        or coefficients.shape[1:] != (3, 10)
        or not coefficients.flags.c_contiguous
        or not coefficients.flags.aligned
        or not isinstance(face_rows, np.ndarray)
        or face_rows.dtype != np.dtype(np.int64)
        or face_rows.ndim != 1
        or not face_rows.flags.c_contiguous
        or not face_rows.flags.aligned
        or not isinstance(points, np.ndarray)
        or points.dtype != np.dtype(np.float64)
        or points.ndim != 2
        or points.shape[1] != 3
        or not points.flags.c_contiguous
        or not points.flags.aligned
        or face_rows.shape[0] != points.shape[0]
        or np.any(face_rows < 0)
        or np.any(face_rows >= coefficients.shape[0])
    ):
        return None
    library = _current()
    if isinstance(library, str):
        return None
    function = library.implicit_face_proposals()
    if function is None:
        return None
    count = points.shape[0]
    first = np.empty((count,), dtype=np.float64)
    second = np.empty((count,), dtype=np.float64)
    handled = _I32(0)
    status = function(
        coefficients.ctypes.data,
        coefficients.shape[0],
        face_rows.ctypes.data,
        points.ctypes.data,
        count,
        first.ctypes.data,
        second.ctypes.data,
        ctypes.byref(handled),
    )
    _raise_for_call(status, "implicit_face_proposals")
    if not handled.value:
        return None
    return first, second


def interval_program_execute(
    instructions: object,
    indices: object,
    parameters: object,
    lower: object,
    upper: object,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute an interval program in caller-owned mutable binary64 workspaces.

    ``instructions`` has shape ``(rows, 8)``; lower and upper are equal-shaped
    one-dimensional workspaces whose length is their actual native output extent.
    """
    instruction_array, index_array, parameter_array, lower_array, upper_array = (
        _interval_program_arrays(instructions, indices, parameters, lower, upper)
    )
    library = _load_library()
    status = library["phx_mc_interval_program_execute"](
        instruction_array.ctypes.data,
        instruction_array.shape[0],
        index_array.ctypes.data,
        index_array.shape[0],
        parameter_array.ctypes.data,
        parameter_array.shape[0],
        lower_array.ctypes.data,
        upper_array.ctypes.data,
        lower_array.size,
    )
    _raise_for_call(status, "interval_program_execute")
    return lower_array, upper_array


def interval_program_branches(
    instructions: object,
    indices: object,
    parameters: object,
    lower: object,
    upper: object,
    events: object,
    box_count: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute an interval program and record its per-box branch evidence.

    As `interval_program_execute`, plus ``events`` of shape ``(rows, 6)``
    (kind, test, size, a, a_index, boxes; see ``phx_mc_interval_program_branches``).
    Returns the workspaces and the ``(box_count,)`` smooth and continuous flags.
    """
    instruction_array, index_array, parameter_array, lower_array, upper_array = (
        _interval_program_arrays(instructions, indices, parameters, lower, upper)
    )
    event_array = _native_integer_array(events, "events", np.dtype(np.int64))
    if event_array.ndim != 2 or event_array.shape[1] != 6:
        raise ValueError("events must have shape (rows, 6).")
    if np.shares_memory(event_array, lower_array) or np.shares_memory(
        event_array, upper_array
    ):
        raise ValueError("interval program inputs must not overlap output workspaces.")
    boxes = int(box_count)
    if boxes < 0:
        raise ValueError("box_count must be nonnegative.")
    smooth = np.zeros((boxes,), dtype=np.uint8)
    continuous = np.zeros((boxes,), dtype=np.uint8)
    library = _load_library()
    status = library["phx_mc_interval_program_branches"](
        instruction_array.ctypes.data,
        instruction_array.shape[0],
        index_array.ctypes.data,
        index_array.shape[0],
        parameter_array.ctypes.data,
        parameter_array.shape[0],
        lower_array.ctypes.data,
        upper_array.ctypes.data,
        lower_array.size,
        event_array.ctypes.data,
        event_array.shape[0],
        boxes,
        smooth.ctypes.data,
        continuous.ctypes.data,
    )
    _raise_for_call(status, "interval_program_branches")
    return lower_array, upper_array, smooth.astype(np.bool_), continuous.astype(np.bool_)


class IntervalBoxProgram(NamedTuple):
    """A native interval program over one three-dimensional box.

    The workspace template carries the program's constant seeds; entries
    ``[0, 3)`` receive the box and ``outputs`` name the result entries.
    """

    instructions: np.ndarray
    indices: np.ndarray
    parameters: np.ndarray
    workspace_lower: np.ndarray
    workspace_upper: np.ndarray
    outputs: np.ndarray
    guards: np.ndarray
    """Workspace entries (real-power bases) whose lower bound must be >= 0."""


class IntervalBranchProgram(NamedTuple):
    """A one-box native interval program with its branch-evidence events.

    ``events`` (``(rows, 6)`` int64: kind, test, size, a, a_index, boxes; see
    ``phx_mc_interval_program_branches``) clear the box's ``continuous`` flag
    where a jump (a select that may switch, a pole, a domain edge) may lie in
    it; ``program`` is the field lowered together with those events.
    """

    program: IntervalBoxProgram
    events: np.ndarray


def _interval_box_program(
    program: IntervalBoxProgram, outputs: int, name: str, /
) -> tuple[_IntervalBoxProgram, tuple[np.ndarray, ...]]:
    instructions = _native_integer_array(
        program.instructions, f"{name}.instructions", np.dtype(np.int64)
    )
    indices = _native_integer_array(
        program.indices, f"{name}.indices", np.dtype(np.int64)
    )
    locations = _native_integer_array(
        program.outputs, f"{name}.outputs", np.dtype(np.int64)
    )
    guards = _native_integer_array(
        program.guards, f"{name}.guards", np.dtype(np.int64)
    ).reshape((-1,))
    parameters = np.ascontiguousarray(program.parameters, dtype=np.float64)
    lower = np.ascontiguousarray(program.workspace_lower, dtype=np.float64)
    upper = np.ascontiguousarray(program.workspace_upper, dtype=np.float64)
    if (
        instructions.ndim != 2
        or instructions.shape[1] != 8
        or indices.ndim != 1
        or parameters.ndim != 1
        or lower.ndim != 1
        or upper.shape != lower.shape
        or locations.shape != (outputs,)
    ):
        raise ValueError(
            f"{name} must be an interval program with (rows, 8) instructions, "
            f"aligned one-dimensional workspaces, and {outputs} output locations."
        )
    view = _IntervalBoxProgram(
        instructions.ctypes.data,
        instructions.shape[0],
        indices.ctypes.data,
        indices.shape[0],
        parameters.ctypes.data,
        parameters.shape[0],
        lower.ctypes.data,
        upper.ctypes.data,
        lower.shape[0],
        locations.ctypes.data,
        locations.shape[0],
        guards.ctypes.data,
        guards.shape[0],
    )
    return view, (instructions, indices, locations, guards, parameters, lower, upper)


register_signatures(
    {
        "phx_mc_interval_program_execute": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _P, _I64),
        ),
        "phx_mc_interval_program_batch": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _P, _I64, _I64, _I32),
        ),
        "phx_mc_interval_program_branches": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _P, _I64, _P, _I64, _I64, _P, _P),
        ),
        "phx_mc_program_evaluate": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _I64, _P, _I64, _P, _I64, _P),
        ),
        "phx_mc_program_jet": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _I64, _P, _I64, _P, _I64, _P),
        ),
    }
)
