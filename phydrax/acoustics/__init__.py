#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from importlib import import_module
from typing import Any, TYPE_CHECKING

from .._jax_config import process_numerics
from ._core import (
    AcousticMedium,
    acoustics_candidate_profiles,
    monopole_pressure,
    normal_incidence_transmission_loss,
    vibroacoustic_power,
)
from ._coupled import VibroacousticResult, VibroacousticSystem
from ._helmholtz import solve_helmholtz


if TYPE_CHECKING:
    from ._bubbly import (
        bubbly_medium_candidate_profiles,
        BubblyMediumDispersionEvidence,
        BubblyMediumDispersionPlan,
        BubblyMediumDispersionResult,
        BubblyMediumDispersionStatus,
        solve_bubbly_medium_dispersion,
        wood_sound_speed,
    )
    from ._ray_tracing import (
        AcousticBoundaryKind,
        AcousticImpulseResponseResult,
        AcousticPathDim,
        AcousticRayTracingPlan,
        AcousticResponseMode,
        AcousticSampleDim,
        AcousticSurfaceMaterial,
        AcousticTraceStatus,
        iso9613_air_attenuation_np_m,
        trace_acoustic_impulse_response,
    )


# `_bubbly` composes `phydrax.bubble_dynamics`, whose solver import chain reaches
# packages that are still initializing when the root package imports this
# facade; its exports resolve on first access.
_BUBBLY_EXPORTS = frozenset(
    {
        "BubblyMediumDispersionEvidence",
        "BubblyMediumDispersionPlan",
        "BubblyMediumDispersionResult",
        "BubblyMediumDispersionStatus",
        "bubbly_medium_candidate_profiles",
        "solve_bubbly_medium_dispersion",
        "wood_sound_speed",
    }
)

_RAY_TRACING_EXPORTS = frozenset(
    {
        "AcousticBoundaryKind",
        "AcousticImpulseResponseResult",
        "AcousticPathDim",
        "AcousticRayTracingPlan",
        "AcousticResponseMode",
        "AcousticSampleDim",
        "AcousticSurfaceMaterial",
        "AcousticTraceStatus",
        "iso9613_air_attenuation_np_m",
        "trace_acoustic_impulse_response",
    }
)


def __getattr__(name: str) -> Any:
    with process_numerics():
        if name in _BUBBLY_EXPORTS:
            return import_module(f"{__name__}._bubbly").__dict__[name]
        if name in _RAY_TRACING_EXPORTS:
            return import_module(f"{__name__}._ray_tracing").__dict__[name]
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AcousticBoundaryKind",
    "AcousticImpulseResponseResult",
    "AcousticMedium",
    "AcousticPathDim",
    "AcousticRayTracingPlan",
    "AcousticResponseMode",
    "AcousticSampleDim",
    "AcousticSurfaceMaterial",
    "AcousticTraceStatus",
    "BubblyMediumDispersionEvidence",
    "BubblyMediumDispersionPlan",
    "BubblyMediumDispersionResult",
    "BubblyMediumDispersionStatus",
    "VibroacousticResult",
    "VibroacousticSystem",
    "acoustics_candidate_profiles",
    "bubbly_medium_candidate_profiles",
    "iso9613_air_attenuation_np_m",
    "monopole_pressure",
    "normal_incidence_transmission_loss",
    "solve_bubbly_medium_dispersion",
    "solve_helmholtz",
    "trace_acoustic_impulse_response",
    "vibroacoustic_power",
    "wood_sound_speed",
]
