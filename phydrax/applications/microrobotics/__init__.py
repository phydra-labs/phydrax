#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Microrobotics multiphysics composition, robotic-magnet rigs, and control."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._deferred_exports import deferred_exports


_DEFERRED_EXPORTS = {
    "ArmMagnetTrackingController": "._control",
    "ArmMagnetTrackingResult": "._control",
    "BackgroundVelocityFn": "._assembly",
    "MagneticPhaseRegime": "._step",
    "MagneticResponsePlan": "._assembly",
    "MagneticSource": "._step",
    "MicrorobotBodySpec": "._assembly",
    "MicrorobotCommand": "._step",
    "MicrorobotEnvironmentSpec": "._assembly",
    "MicrorobotPlantAdapter": "._control",
    "MicrorobotPlantParameters": "._control",
    "MicrorobotPlantResetEvidence": "._control",
    "MicrorobotRolloutResult": "._step",
    "MicrorobotSimulationPlan": "._step",
    "MicrorobotState": "._step",
    "MicrorobotStepResult": "._step",
    "MicrorobotValidityThresholds": "._step",
    "MountedPermanentMagnet": "._actuation_rig",
    "ObservationSource": "._control",
    "PhaseTrackingObservation": "._step",
    "PreparedMicrorobotStepper": "._step",
    "PreparedRoboticMagnetRig": "._actuation_rig",
    "RoboticMagnetRigPlan": "._actuation_rig",
    "RolloutStepDim": "._step",
    "StepOutAnalysis": "._control",
    "StepOutAvoidanceController": "._control",
    "StepOutGovernorCommand": "._control",
    "WomersleyBackgroundVelocity": "._assembly",
    "analyze_step_out": "._control",
    "make_womersley_background_velocity": "._assembly",
    "observe_magnetic_phase": "._step",
}


__getattr__, __dir__ = deferred_exports(__name__, globals(), _DEFERRED_EXPORTS)


if TYPE_CHECKING:
    from ._actuation_rig import (
        MountedPermanentMagnet,
        PreparedRoboticMagnetRig,
        RoboticMagnetRigPlan,
    )
    from ._assembly import (
        BackgroundVelocityFn,
        MagneticResponsePlan,
        make_womersley_background_velocity,
        MicrorobotBodySpec,
        MicrorobotEnvironmentSpec,
        WomersleyBackgroundVelocity,
    )
    from ._control import (
        analyze_step_out,
        ArmMagnetTrackingController,
        ArmMagnetTrackingResult,
        MicrorobotPlantAdapter,
        MicrorobotPlantParameters,
        MicrorobotPlantResetEvidence,
        ObservationSource,
        StepOutAnalysis,
        StepOutAvoidanceController,
        StepOutGovernorCommand,
    )
    from ._step import (
        MagneticPhaseRegime,
        MagneticSource,
        MicrorobotCommand,
        MicrorobotRolloutResult,
        MicrorobotSimulationPlan,
        MicrorobotState,
        MicrorobotStepResult,
        MicrorobotValidityThresholds,
        observe_magnetic_phase,
        PhaseTrackingObservation,
        PreparedMicrorobotStepper,
        RolloutStepDim,
    )


__all__ = [
    "ArmMagnetTrackingController",
    "ArmMagnetTrackingResult",
    "BackgroundVelocityFn",
    "MagneticPhaseRegime",
    "MagneticResponsePlan",
    "MagneticSource",
    "MicrorobotBodySpec",
    "MicrorobotCommand",
    "MicrorobotEnvironmentSpec",
    "MicrorobotPlantAdapter",
    "MicrorobotPlantParameters",
    "MicrorobotPlantResetEvidence",
    "MicrorobotRolloutResult",
    "MicrorobotSimulationPlan",
    "MicrorobotState",
    "MicrorobotStepResult",
    "MicrorobotValidityThresholds",
    "MountedPermanentMagnet",
    "ObservationSource",
    "PhaseTrackingObservation",
    "PreparedMicrorobotStepper",
    "PreparedRoboticMagnetRig",
    "RoboticMagnetRigPlan",
    "RolloutStepDim",
    "StepOutAnalysis",
    "StepOutAvoidanceController",
    "StepOutGovernorCommand",
    "WomersleyBackgroundVelocity",
    "analyze_step_out",
    "make_womersley_background_velocity",
    "observe_magnetic_phase",
]
