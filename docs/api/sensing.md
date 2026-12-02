# Multimodal sensing and radar DSP API

`phydrax.sensing` combines differentiable radar waveforms, coherent echo synthesis, a
physically ordered 8-stage RF receiver front end, device-sparse zero-host-sync CFAR,
MTI/STAP clutter suppression, virtual MIMO and array DOA estimation, masked DBSCAN
clustering, and bounded multimodal sensor interchange profiles.

See the [RF Sensing & SAR Guide](../guides_rf_sensing_sar.md) for worked pipelines and
capability boundaries, and [SAR Imaging](imaging/sar.md) for matched forward/adjoint SAR
imaging and autofocus operators.

## Differentiable radar waveforms, timelines, and echo synthesis

::: phydrax.sensing.SPEED_OF_LIGHT_MPS

---

::: phydrax.sensing.LFMSweepDirection

---

::: phydrax.sensing.FMCWRampKind

---

::: phydrax.sensing.PhaseCodeFamily

---

::: phydrax.sensing.RadarTimelineKind

---

::: phydrax.sensing.RadarSynthesisDomain

---

::: phydrax.sensing.RadarMIMOMode

---

::: phydrax.sensing.phase_code_sequence

---

::: phydrax.sensing.AbstractRadarWaveform

---

::: phydrax.sensing.LFMWaveform

---

::: phydrax.sensing.FMCWWaveform

---

::: phydrax.sensing.PhaseCodeWaveform

---

::: phydrax.sensing.SteppedFMWaveform

---

::: phydrax.sensing.OFDMRadarWaveform

---

::: phydrax.sensing.PMCWWaveform

---

::: phydrax.sensing.SampledWaveform

---

::: phydrax.sensing.RadarTimelinePlan

---

::: phydrax.sensing.RadarEchoResult

---

::: phydrax.sensing.RadarEchoSynthesisPlan

## Composable RF receiver front-end chain

::: phydrax.sensing.BOLTZMANN_CONSTANT_J_PER_K

---

::: phydrax.sensing.STCMode

---

::: phydrax.sensing.PhaseNoiseModel

---

::: phydrax.sensing.AnalogFilterKind

---

::: phydrax.sensing.AnalogFilterBand

---

::: phydrax.sensing.AmplifierModelKind

---

::: phydrax.sensing.RFFrontEndStageRank

---

::: phydrax.sensing.SignalDescription

---

::: phydrax.sensing.AbstractRFFrontEndStage

---

::: phydrax.sensing.STCStage

---

::: phydrax.sensing.ThermalNoiseStage

---

::: phydrax.sensing.OscillatorPhaseNoiseStage

---

::: phydrax.sensing.AnalogFilterStage

---

::: phydrax.sensing.AmplifierNonlinearityStage

---

::: phydrax.sensing.IQImbalanceStage

---

::: phydrax.sensing.DCOffsetStage

---

::: phydrax.sensing.ADCQuantizerStage

---

::: phydrax.sensing.RFFrontEndResult

---

::: phydrax.sensing.RFFrontEndChainPlan

## Device-sparse CFAR detection

::: phydrax.sensing.CFARVariant

---

::: phydrax.sensing.CFARBoundary

---

::: phydrax.sensing.CFARThresholdMethod

---

::: phydrax.sensing.CFARStatus

---

::: phydrax.sensing.analytic_cfar_multiplier

---

::: phydrax.sensing.SparseDetectionTable

---

::: phydrax.sensing.CFARPlan

---

::: phydrax.sensing.RangeDopplerCFARCascadePlan

## MTI clutter suppression and STAP

::: phydrax.sensing.MTIMode

---

::: phydrax.sensing.STAPCovarianceMode

---

::: phydrax.sensing.STAPNormalization

---

::: phydrax.sensing.MTIClutterResult

---

::: phydrax.sensing.MTIClutterPlan

---

::: phydrax.sensing.space_time_steering_vector

---

::: phydrax.sensing.STAPResult

---

::: phydrax.sensing.STAPPlan

## Virtual MIMO and device-sparse array DOA

::: phydrax.sensing.MIMOMultiplexing

---

::: phydrax.sensing.DOAMethod

---

::: phydrax.sensing.ula_steering_matrix

---

::: phydrax.sensing.ura_steering_matrix

---

::: phydrax.sensing.VirtualMIMOPlan

---

::: phydrax.sensing.PreparedMVDR

---

::: phydrax.sensing.prepare_mvdr

---

::: phydrax.sensing.EFTSourceCountResult

---

::: phydrax.sensing.estimate_source_count_eft

---

::: phydrax.sensing.SpatialSpectrumResult

---

::: phydrax.sensing.SpatialSpectrumPlan

## Fixed-capacity masked clustering

::: phydrax.sensing.DistanceMetric

---

::: phydrax.sensing.DBSCANStatus

---

::: phydrax.sensing.MaskedDBSCANResult

---

::: phydrax.sensing.MaskedDBSCANPlan

## External multimodal sensing profiles and adapters

::: phydrax.sensing.FMCWWindowKind

---

::: phydrax.sensing.AutomotiveRadarProfile

---

::: phydrax.sensing.CfRadialProvider

---

::: phydrax.sensing.FMCWAcquisition

---

::: phydrax.sensing.fmcw_acquisition_from_waveform

---

::: phydrax.sensing.FMCWTransformPlan

---

::: phydrax.sensing.FMCWTransformResult

---

::: phydrax.sensing.PolarVolumeSupport

---

::: phydrax.sensing.E57Provider

---

::: phydrax.sensing.E57ScanCollection

---

::: phydrax.sensing.E57ScanRecord

---

::: phydrax.sensing.RosMessageKind

---

::: phydrax.sensing.RosMessageRecord

---

::: phydrax.sensing.RosTopicProfile

---

::: phydrax.sensing.RosbagImportPlan

---

::: phydrax.sensing.RosbagImportResult

---

::: phydrax.sensing.BeamformingResult

---

::: phydrax.sensing.DelayAndSumBeamformingPlan

---

::: phydrax.sensing.SonarAcquisition

---

::: phydrax.sensing.SonarWaveformAsset

---

::: phydrax.sensing.XtfSideScanProvider

## Tomography

::: phydrax.imaging.tomography

## MRI

::: phydrax.imaging.mri
