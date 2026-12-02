# Sonar measurements

`SonarAcquisition` binds source and receiver geometry, sound speed, sample clock, frame, and acquisition identity. `SonarWaveformAsset` requires pressure-valued receiver-by-time data.

`DelayAndSumBeamformingPlan` computes bistatic source–point–receiver delays and nonperiodically samples calibrated pressure channels. Beamformed images remain derived products.

`XtfSideScanProvider` reads native XTF sonar pings and skips other packet types,
including bathymetry. It requires a positive pressure calibration in pascals per
stored count. Rows are channel records in file order; receiver positions and the
sample clock must match the resulting array. Short rows are padded and marked
invalid at those samples. The reader does not infer navigation, towfish pose, gain,
or water-column semantics.
