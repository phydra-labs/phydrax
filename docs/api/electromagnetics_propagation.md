# Electromagnetic wave propagation

`phydrax.electromagnetics.propagation` implements differentiable high-frequency coherent
polarized electromagnetic ray tracing, ITU-R P.2040/P.833 dispersive and canopy materials,
Uniform Theory of Diffraction (UTD) edge diffraction, hybrid Gordon/Duffy Physical Optics
(PO), polarized antenna arrays, programmable metasurfaces (RIS), differentiable radio
maps, frozen-topology ray-bulk calibration, and multiscale bridges from Phydrax's
full-wave Maxwell solvers.

See the [High-Frequency Wave Propagation Guide](../guides_wave_propagation.md) for
worked workflows and capability boundaries.

## Materials, roughness, diffuse scattering, and vegetation canopies

::: phydrax.electromagnetics.propagation.SPEED_OF_LIGHT_M_S

---

::: phydrax.electromagnetics.propagation.VACUUM_PERMITTIVITY_F_M

---

::: phydrax.electromagnetics.propagation.VACUUM_PERMEABILITY_H_M

---

::: phydrax.electromagnetics.propagation.VACUUM_IMPEDANCE_OHM

---

::: phydrax.electromagnetics.propagation.ITUMaterialName

---

::: phydrax.electromagnetics.propagation.RoughnessModelKind

---

::: phydrax.electromagnetics.propagation.ScatteringPatternKind

---

::: phydrax.electromagnetics.propagation.RFMaterialSpec

---

::: phydrax.electromagnetics.propagation.builtin_itu_rf_material

---

::: phydrax.electromagnetics.propagation.CanopyVegetationMaterial

---

::: phydrax.electromagnetics.propagation.FresnelSlabCoefficients

---

::: phydrax.electromagnetics.propagation.roughness_attenuation_factor

---

::: phydrax.electromagnetics.propagation.evaluate_fresnel_slab

---

::: phydrax.electromagnetics.propagation.evaluate_scattering_pattern

---

::: phydrax.electromagnetics.propagation.evaluate_diffuse_jones_matrix

## UTD edge diffraction and Physical Optics

::: phydrax.electromagnetics.propagation.UTDFormulation

---

::: phydrax.electromagnetics.propagation.UTDDiffractionResult

---

::: phydrax.electromagnetics.propagation.PhysicalOpticsResult

---

::: phydrax.electromagnetics.propagation.fresnel_transition_function

---

::: phydrax.electromagnetics.propagation.utd_wedge_diffraction_coefficients

---

::: phydrax.electromagnetics.propagation.evaluate_utd_edge_diffraction

---

::: phydrax.electromagnetics.propagation.triangle_po_phase_integral

---

::: phydrax.electromagnetics.propagation.evaluate_physical_optics_triangle

---

::: phydrax.electromagnetics.propagation.evaluate_physical_optics_mesh

## Polarized antennas, arrays, and Maxwell far-field bridge

::: phydrax.electromagnetics.propagation.AntennaPatternKind

---

::: phydrax.electromagnetics.propagation.PolarizationKind

---

::: phydrax.electromagnetics.propagation.PatternFreqDim

---

::: phydrax.electromagnetics.propagation.PatternThetaDim

---

::: phydrax.electromagnetics.propagation.PatternPhiDim

---

::: phydrax.electromagnetics.propagation.PatternSampleDirDim

---

::: phydrax.electromagnetics.propagation.ArrayElementDim

---

::: phydrax.electromagnetics.propagation.spherical_basis_from_direction

---

::: phydrax.electromagnetics.propagation.TabulatedAntennaPattern

---

::: phydrax.electromagnetics.propagation.antenna_pattern_from_maxwell_far_field

---

::: phydrax.electromagnetics.propagation.AntennaPattern

---

::: phydrax.electromagnetics.propagation.AntennaArray

---

::: phydrax.electromagnetics.propagation.PlanarAntennaArray

---

::: phydrax.electromagnetics.propagation.ArbitraryAntennaArray

---

::: phydrax.electromagnetics.propagation.VirtualMIMOArray

## Programmable metasurfaces (RIS) and Fourier-modal (RCWA) bridge

::: phydrax.electromagnetics.propagation.MetasurfaceMode

---

::: phydrax.electromagnetics.propagation.RISPathMode

---

::: phydrax.electromagnetics.propagation.PhaseQuantizationMode

---

::: phydrax.electromagnetics.propagation.MetasurfacePortSide

---

::: phydrax.electromagnetics.propagation.RISCellUDim

---

::: phydrax.electromagnetics.propagation.RISCellVDim

---

::: phydrax.electromagnetics.propagation.MetasurfaceAngleDim

---

::: phydrax.electromagnetics.propagation.MetasurfaceScatteringTable

---

::: phydrax.electromagnetics.propagation.metasurface_table_from_fourier_modal

---

::: phydrax.electromagnetics.propagation.ProgrammableMetasurface

## Propagation scenes and transceiver kinematics

::: phydrax.electromagnetics.propagation.SceneFaceDim

---

::: phydrax.electromagnetics.propagation.euler_rotation_matrix

---

::: phydrax.electromagnetics.propagation.TransceiverPlacement

---

::: phydrax.electromagnetics.propagation.PropagationScene

---

::: phydrax.electromagnetics.propagation.build_propagation_scene

## Coherent polarized field replay and sensing RCS paths

::: phydrax.electromagnetics.propagation.PropagationStatus

---

::: phydrax.electromagnetics.propagation.RxElemDim

---

::: phydrax.electromagnetics.propagation.TxElemDim

---

::: phydrax.electromagnetics.propagation.ChannelPathDim

---

::: phydrax.electromagnetics.propagation.ChannelBounceDim

---

::: phydrax.electromagnetics.propagation.CoherentFieldReplayPlan

---

::: phydrax.electromagnetics.propagation.CoherentChannelPaths

---

::: phydrax.electromagnetics.propagation.replay_coherent_paths

---

::: phydrax.electromagnetics.propagation.trace_coherent_channel

---

::: phydrax.electromagnetics.propagation.concat_channel_paths

---

::: phydrax.electromagnetics.propagation.solve_sensing_rcs_paths

## Differentiable radio maps

::: phydrax.electromagnetics.propagation.RadioMapXDim

---

::: phydrax.electromagnetics.propagation.RadioMapYDim

---

::: phydrax.electromagnetics.propagation.RadioMapCellDim

---

::: phydrax.electromagnetics.propagation.RadioMapTxDim

---

::: phydrax.electromagnetics.propagation.PlanarRadioMapGrid

---

::: phydrax.electromagnetics.propagation.MeshRadioMapSupport

---

::: phydrax.electromagnetics.propagation.RadioMapSupport

---

::: phydrax.electromagnetics.propagation.RadioMapPlan

---

::: phydrax.electromagnetics.propagation.RadioMapResult

---

::: phydrax.electromagnetics.propagation.compute_radio_map

## Ray-bulk frozen-topology material calibration

::: phydrax.electromagnetics.propagation.CalibrationGroupDim

---

::: phydrax.electromagnetics.propagation.CalibrationObservableKind

---

::: phydrax.electromagnetics.propagation.MaterialGroupMapping

---

::: phydrax.electromagnetics.propagation.CalibrationParameterSpec

---

::: phydrax.electromagnetics.propagation.RayBulkCalibrationPlan
