# Synthetic Aperture Radar (SAR) imaging

`phydrax.imaging.sar` provides differentiable matched forward and adjoint SAR operators
(direct-FP64 backprojection, certified two-leg block-Taylor backprojection, NUFFT Polar
Format Algorithm, and NUFFT Range Migration omega-k), functional streaming coherent
accumulation, Phase Gradient Autofocus (PGA), and regularized inverse-imaging objectives.

See the [RF Sensing & SAR Guide](../../guides_rf_sensing_sar.md) for acquisition
geometry conventions, block-Taylor geometric admission bounds, and autofocus workflows.

## Acquisition contract and backprojection

::: phydrax.imaging.sar.SPEED_OF_LIGHT_MPS

---

::: phydrax.imaging.sar.SARBackprojectionRoute

---

::: phydrax.imaging.sar.SARAdmissionMode

---

::: phydrax.imaging.sar.SARAcquisitionContract

---

::: phydrax.imaging.sar.SARBackprojectionPolicy

---

::: phydrax.imaging.sar.SARBackprojectionEvidence

---

::: phydrax.imaging.sar.SARBackprojectionPlan

---

::: phydrax.imaging.sar.SARImageAccumulator

## NUFFT spectral SAR operators

::: phydrax.imaging.sar.PolarFormatSARPlan

---

::: phydrax.imaging.sar.RangeMigrationSARPlan

## Autofocus and regularized objectives

::: phydrax.imaging.sar.PhaseGradientAutofocusPlan

---

::: phydrax.imaging.sar.PhaseGradientAutofocusResult

---

::: phydrax.imaging.sar.regularized_sar_objective
