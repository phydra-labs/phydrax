# LiDAR measurements

Phydrax distinguishes acquisition rays, measured ranges, derived Cartesian points, and reconstructed geometry.

```text
ray support + range returns → Cartesian point product → optional surface reconstruction
```

## Scan assets

`LidarScan` requires a length-valued scalar `MeasurementAsset` on `RaySampleSupport`. Optional intensity and return-index/count channels must share the support and acquisition identity.

A ray support retains normalized direction, origin, bounds, acquisition time, validity, and stable sample identity. Return intensity is detector response, not inferred reflectance.

## Cartesian products

`cartesianize_lidar_scan` evaluates each valid point as origin plus range times normalized direction in the declared spatial frame. No-return samples remain invalid and cannot become points at the sensor origin. Range uncertainty remains an attribute; missing angular uncertainty is not invented.

`LidarPointProduct` records parent scan identity, derivation, source manifests, stable points, and re-bound point attributes.

## Surface prediction

`LidarSurfacePlan` uses the exact dynamic triangle query to produce predicted ranges, hit points, normals, primitive/entity IDs, incidence cosine, uniqueness margins, and capacity evidence. Observed and predicted ranges can enter `MeasurementComparisonPlan` only when quantity, unit, support, and sampling identities agree.

## LAS boundary

`LasPointProvider` reads uncompressed LAS 1.0–1.4 (`.las`) natively with zero
optional dependencies. Compressed LAZ (`.laz`) is refused explicitly and must be
decompressed to uncompressed LAS 1.0–1.4 prior to admission.

LAS stores derived Cartesian point products, not authoritative pulse origins or
time-of-flight. The bounded adapter returns a `LidarPointProduct` and an
`AdapterReport` declaring unavailable raw beam semantics. A coordinate contract is
required explicitly; missing CRS is never guessed.
LAS GPS time tags retain their stored values. The report identifies GPS week
time or adjusted standard GPS time when the file version declares an encoding;
legacy tags have no declared encoding. They are not converted to UTC.
