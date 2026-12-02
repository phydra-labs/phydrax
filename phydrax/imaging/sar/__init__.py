#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable Synthetic Aperture Radar (SAR) imaging and autofocus."""

from ._autofocus import (
    PhaseGradientAutofocusPlan,
    PhaseGradientAutofocusResult,
    regularized_sar_objective,
)
from ._backprojection import (
    SARAcquisitionContract,
    SARAdmissionMode,
    SARBackprojectionEvidence,
    SARBackprojectionPlan,
    SARBackprojectionPolicy,
    SARBackprojectionRoute,
    SARImageAccumulator,
    SPEED_OF_LIGHT_MPS,
)
from ._spectral_sar import PolarFormatSARPlan, RangeMigrationSARPlan


__all__ = [
    "PhaseGradientAutofocusPlan",
    "PhaseGradientAutofocusResult",
    "PolarFormatSARPlan",
    "RangeMigrationSARPlan",
    "SARAcquisitionContract",
    "SARAdmissionMode",
    "SARBackprojectionEvidence",
    "SARBackprojectionPlan",
    "SARBackprojectionPolicy",
    "SARBackprojectionRoute",
    "SARImageAccumulator",
    "SPEED_OF_LIGHT_MPS",
    "regularized_sar_objective",
]
