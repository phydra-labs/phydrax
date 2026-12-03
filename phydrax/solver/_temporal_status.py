#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Portable terminal status codes and predicates for native temporal solvers."""

from __future__ import annotations

from enum import IntEnum
from numbers import Integral

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


class TemporalStatus(IntEnum):
    """Portable terminal status codes for native differential-equation solves."""

    SUCCESS = 0
    EVENT_OCCURRED = 1
    MAX_STEPS_REACHED = 2
    DT_MIN_REACHED = 3
    NONLINEAR_SOLVE_FAILED = 4
    LINEAR_SOLVE_FAILED = 5
    NONFINITE_STATE = 6
    EVENT_ROOT_FAILED = 7
    EVENT_CAPACITY_EXCEEDED = 8
    HISTORY_OVERFLOW = 9
    SEGMENT_LIMIT_REACHED = 10
    ITERATION_STOPPED = 11
    GEOMETRY_VIOLATED = 12


_STATUS_MESSAGES: dict[TemporalStatus, str] = {
    TemporalStatus.SUCCESS: "success",
    TemporalStatus.EVENT_OCCURRED: "integration terminated at a detected event",
    TemporalStatus.MAX_STEPS_REACHED: "maximum number of integration steps reached",
    TemporalStatus.DT_MIN_REACHED: "step size fell below the minimum allowed step",
    TemporalStatus.NONLINEAR_SOLVE_FAILED: "implicit stage nonlinear solve failed",
    TemporalStatus.LINEAR_SOLVE_FAILED: "implicit stage linear solve failed",
    TemporalStatus.NONFINITE_STATE: "non-finite state or vector-field value encountered",
    TemporalStatus.EVENT_ROOT_FAILED: "event root localization failed to converge",
    TemporalStatus.EVENT_CAPACITY_EXCEEDED: "recorded event buffer capacity exceeded",
    TemporalStatus.HISTORY_OVERFLOW: "delay or dense history buffer capacity exceeded",
    TemporalStatus.SEGMENT_LIMIT_REACHED: "maximum dense segment capacity reached",
    TemporalStatus.ITERATION_STOPPED: "integration stopped by iteration control",
    TemporalStatus.GEOMETRY_VIOLATED: "state departed its declared geometric manifold",
}


def is_temporal_okay(status: ArrayLike) -> Array:
    """Return whether a temporal status code represents successful completion."""
    code = jnp.asarray(status, dtype=jnp.int32)
    return (code == jnp.int32(TemporalStatus.SUCCESS)) | (
        code == jnp.int32(TemporalStatus.EVENT_OCCURRED)
    )


def is_temporal_event(status: ArrayLike) -> Array:
    """Return whether a temporal status code indicates event termination."""
    code = jnp.asarray(status, dtype=jnp.int32)
    return code == jnp.int32(TemporalStatus.EVENT_OCCURRED)


def temporal_status_array(status: TemporalStatus) -> Array:
    """Return a scalar ``int32`` JAX array encoding one ``TemporalStatus``."""
    if not isinstance(status, TemporalStatus):
        raise TypeError("status must be a TemporalStatus member.")
    return jnp.asarray(int(status), dtype=jnp.int32)


def temporal_status_message(status: int) -> str:
    """Return the canonical human-readable message for one temporal status code."""
    if isinstance(status, bool) or not isinstance(status, Integral):
        raise TypeError("status must be an integer or TemporalStatus.")
    return _STATUS_MESSAGES[TemporalStatus(int(status))]


__all__ = [
    "TemporalStatus",
    "is_temporal_event",
    "is_temporal_okay",
    "temporal_status_array",
    "temporal_status_message",
]
