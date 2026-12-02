# E57 multi-scan admission

`E57Provider` verifies source rights and checksum and enforces source, per-scan,
and collection-wide point limits before decoding scan data. It returns an
`E57ScanCollection` with scan GUIDs, Cartesian points, poses, row/column indices,
and supported intensity and color fields. Geometry, intensity, and color
validity are retained separately; a point attribute is usable only at a valid
Cartesian point.

Each scan remains a separate lineage-bearing point product. Points stay in
scan-local coordinates; poses are retained separately. Cartesian coordinates and
pose translations are converted from metres to the declared length unit.
Embedded image assets can be linked into the same `MeasurementCollection`; the
native reader does not decode embedded images.

E57 usually stores derived Cartesian or spherical products, not authoritative emission rays or time-of-flight. The adapter never claims unavailable raw beam semantics.
