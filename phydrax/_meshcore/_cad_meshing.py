#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""CAD model evaluation, fidelity verification, and native CAD surface/solid meshing."""

from __future__ import annotations

import ctypes
from enum import IntEnum
from typing import Any, NamedTuple

import numpy as np

from ._runtime import (
    _data_pointer,
    _F64,
    _I32,
    _I64,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _P,
    _raise_for_call,
    _real_array,
    _validate_csr_offsets,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
    register_signatures,
)


class _CadModel(ctypes.Structure):
    _fields_ = (
        ("node_count", _I64),
        ("node_kinds", _P),
        ("node_integer_offsets", _P),
        ("node_integers", _P),
        ("node_real_offsets", _P),
        ("node_reals", _P),
        ("corner_count", _I64),
        ("corner_points", _P),
        ("surface_count", _I64),
        ("surface_nodes", _P),
        ("surface_orientations", _P),
        ("surface_periods", _P),
        ("surface_parameter_domains", _P),
        ("curve_count", _I64),
        ("curve_nodes", _P),
        ("curve_corners", _P),
        ("curve_ranges", _P),
        ("loop_count", _I64),
        ("loop_use_offsets", _P),
        ("loop_surfaces", _P),
        ("use_count", _I64),
        ("use_kinds", _P),
        ("use_entities", _P),
        ("use_senses", _P),
        ("use_ranges", _P),
        ("use_pcurve_nodes", _P),
        ("region_count", _I64),
        ("region_surface_offsets", _P),
        ("region_surfaces", _P),
        ("region_orientations", _P),
    )


class CadEntityKind(IntEnum):
    """Entity table addressed by ``cad_geometry_evaluate``."""

    SURFACE = 0
    CURVE = 1
    PCURVE = 2


class CadGeometryQuantity(IntEnum):
    """Values and derivatives (by order) or differential quantities."""

    VALUE = 0
    FIRST_DERIVATIVES = 1
    SECOND_DERIVATIVES = 2
    DIFFERENTIAL = 3


class CadModel(NamedTuple):
    """The flat CAD model of ``phx_mc_cad_model``: a geometry node graph and
    corner, surface, curve, loop, use and region tables (see the C header)."""

    node_kinds: np.ndarray
    node_integer_offsets: np.ndarray
    node_integers: np.ndarray
    node_real_offsets: np.ndarray
    node_reals: np.ndarray
    corner_points: np.ndarray
    surface_nodes: np.ndarray
    surface_orientations: np.ndarray
    surface_periods: np.ndarray
    surface_parameter_domains: np.ndarray
    curve_nodes: np.ndarray
    curve_corners: np.ndarray
    curve_ranges: np.ndarray
    loop_use_offsets: np.ndarray
    loop_surfaces: np.ndarray
    use_kinds: np.ndarray
    use_entities: np.ndarray
    use_senses: np.ndarray
    use_ranges: np.ndarray
    use_pcurve_nodes: np.ndarray
    region_surface_offsets: np.ndarray
    region_surfaces: np.ndarray
    region_orientations: np.ndarray


_CAD_MODEL_DTYPES = (
    np.int32,
    np.int64,
    np.int64,
    np.int64,
    np.float64,
    np.float64,
    np.int32,
    np.int8,
    np.float64,
    np.float64,
    np.int32,
    np.int32,
    np.float64,
    np.int64,
    np.int32,
    np.int8,
    np.int32,
    np.int8,
    np.float64,
    np.int32,
    np.int64,
    np.int32,
    np.int8,
)


def _cad_model_structure(model: CadModel, /) -> tuple[_CadModel, tuple[np.ndarray, ...]]:
    """The native view of ``model`` and the contiguous arrays it points into."""
    if not isinstance(model, CadModel):
        raise TypeError("model must be a CadModel.")
    converted: list[np.ndarray] = []
    for field_name, value, dtype in zip(
        CadModel._fields, model, _CAD_MODEL_DTYPES, strict=True
    ):
        np_dtype = np.dtype(dtype)
        if np.issubdtype(np_dtype, np.floating):
            converted.append(_real_array(value, field_name))
        else:
            converted.append(_native_integer_array(value, field_name, np_dtype))
    arrays = tuple(converted)
    view = CadModel(*arrays)

    if view.node_kinds.ndim != 1:
        raise ValueError("node_kinds must be one-dimensional.")
    node_count = view.node_kinds.shape[0]
    if view.node_integers.ndim != 1:
        raise ValueError("node_integers must be one-dimensional.")
    if view.node_reals.ndim != 1:
        raise ValueError("node_reals must be one-dimensional.")
    _validate_csr_offsets(
        view.node_integer_offsets,
        node_count,
        view.node_integers.size,
        "node_integer_offsets",
    )
    _validate_csr_offsets(
        view.node_real_offsets,
        node_count,
        view.node_reals.size,
        "node_real_offsets",
    )

    if view.corner_points.ndim == 2 and view.corner_points.shape[1] == 3:
        corner_count = view.corner_points.shape[0]
    elif view.corner_points.ndim == 1 and view.corner_points.size % 3 == 0:
        corner_count = view.corner_points.size // 3
    else:
        raise ValueError("corner_points must have shape (corners, 3).")

    if view.surface_nodes.ndim != 1:
        raise ValueError("surface_nodes must be one-dimensional.")
    surface_count = view.surface_nodes.shape[0]
    if view.surface_orientations.shape != (surface_count,):
        raise ValueError("surface_orientations must match surface_nodes.")
    if view.surface_periods.shape != (surface_count, 2):
        raise ValueError("surface_periods must have shape (surfaces, 2).")
    if view.surface_parameter_domains.shape not in (
        (surface_count, 2, 2),
        (surface_count, 4),
    ):
        raise ValueError(
            "surface_parameter_domains must have shape (surfaces, 2, 2) or (surfaces, 4)."
        )

    if view.curve_nodes.ndim != 1:
        raise ValueError("curve_nodes must be one-dimensional.")
    curve_count = view.curve_nodes.shape[0]
    if view.curve_corners.shape != (curve_count, 2):
        raise ValueError("curve_corners must have shape (curves, 2).")
    if view.curve_ranges.shape != (curve_count, 2):
        raise ValueError("curve_ranges must have shape (curves, 2).")

    if view.loop_surfaces.ndim != 1:
        raise ValueError("loop_surfaces must be one-dimensional.")
    loop_count = view.loop_surfaces.shape[0]

    if view.use_kinds.ndim != 1:
        raise ValueError("use_kinds must be one-dimensional.")
    use_count = view.use_kinds.shape[0]
    if (
        view.use_entities.shape != (use_count,)
        or view.use_senses.shape != (use_count,)
        or view.use_ranges.shape != (use_count, 2)
        or view.use_pcurve_nodes.shape != (use_count,)
    ):
        raise ValueError("use arrays must align with use_kinds.")
    _validate_csr_offsets(
        view.loop_use_offsets, loop_count, use_count, "loop_use_offsets"
    )

    if view.region_surfaces.ndim != 1:
        raise ValueError("region_surfaces must be one-dimensional.")
    if view.region_orientations.shape != view.region_surfaces.shape:
        raise ValueError("region_orientations must match region_surfaces.")
    if view.region_surface_offsets.ndim != 1 or view.region_surface_offsets.size < 1:
        raise ValueError("region_surface_offsets must have shape (regions + 1,).")
    region_count = view.region_surface_offsets.shape[0] - 1
    _validate_csr_offsets(
        view.region_surface_offsets,
        region_count,
        view.region_surfaces.size,
        "region_surface_offsets",
    )

    structure = _CadModel(
        node_count=node_count,
        node_kinds=_data_pointer(view.node_kinds),
        node_integer_offsets=_data_pointer(view.node_integer_offsets),
        node_integers=_data_pointer(view.node_integers),
        node_real_offsets=_data_pointer(view.node_real_offsets),
        node_reals=_data_pointer(view.node_reals),
        corner_count=corner_count,
        corner_points=_data_pointer(view.corner_points),
        surface_count=surface_count,
        surface_nodes=_data_pointer(view.surface_nodes),
        surface_orientations=_data_pointer(view.surface_orientations),
        surface_periods=_data_pointer(view.surface_periods),
        surface_parameter_domains=_data_pointer(view.surface_parameter_domains),
        curve_count=curve_count,
        curve_nodes=_data_pointer(view.curve_nodes),
        curve_corners=_data_pointer(view.curve_corners),
        curve_ranges=_data_pointer(view.curve_ranges),
        loop_count=loop_count,
        loop_use_offsets=_data_pointer(view.loop_use_offsets),
        loop_surfaces=_data_pointer(view.loop_surfaces),
        use_count=use_count,
        use_kinds=_data_pointer(view.use_kinds),
        use_entities=_data_pointer(view.use_entities),
        use_senses=_data_pointer(view.use_senses),
        use_ranges=_data_pointer(view.use_ranges),
        use_pcurve_nodes=_data_pointer(view.use_pcurve_nodes),
        region_count=region_count,
        region_surface_offsets=_data_pointer(view.region_surface_offsets),
        region_surfaces=_data_pointer(view.region_surfaces),
        region_orientations=_data_pointer(view.region_orientations),
    )
    return structure, arrays


def cad_geometry_evaluate(
    model: CadModel,
    entity_kind: CadEntityKind,
    entity: int,
    parameters: object,
    quantity: CadGeometryQuantity,
    /,
) -> np.ndarray:
    """Binary64 geometry of one surface, 3D curve or p-curve of ``model``.

    ``parameters`` is ``(n, 2)`` for a surface and ``(n,)`` otherwise. Returns
    ``(n, width)``: the value and its derivatives order by order (surface x,
    Su, Sv, Suu, Suv, Svv; curve C, C', C''), or for ``DIFFERENTIAL`` the first
    fundamental form, unit normal and principal curvatures of a surface (8) or
    the speed and curvature of a curve (2). Floating-point proposals that
    bound nothing; a point outside an entity's evaluation domain is refused.
    """
    kind = CadEntityKind(entity_kind)
    selected = CadGeometryQuantity(quantity)
    inputs = 2 if kind is CadEntityKind.SURFACE else 1
    points = _real_array(parameters, "parameters")
    if (inputs == 2 and (points.ndim != 2 or points.shape[1] != 2)) or (
        inputs == 1 and points.ndim != 1
    ):
        raise ValueError(
            "parameters must have shape (n, 2) for a surface and (n,) otherwise."
        )
    match kind:
        case CadEntityKind.PCURVE:
            outputs = 2
        case CadEntityKind.SURFACE | CadEntityKind.CURVE:
            outputs = 3
    match selected:
        case CadGeometryQuantity.DIFFERENTIAL:
            width = 8 if inputs == 2 else 2
        case _:
            terms = (selected + 1) * (selected + 2) // 2 if inputs == 2 else selected + 1
            width = outputs * terms
    # The native view borrows these contiguous arrays for the call.
    structure, arrays = _cad_model_structure(model)
    count = points.shape[0]
    result = np.empty((count, width), dtype=np.float64)
    status = _load_library()["phx_mc_cad_geometry_evaluate"](
        ctypes.addressof(structure),
        kind,
        entity,
        count,
        points.ctypes.data,
        selected,
        result.ctypes.data,
    )
    del arrays
    _raise_for_call(status, "cad_geometry_evaluate")
    return result


# CAD fidelity verifier.
class CadFidelityMesh(NamedTuple):
    """Finished surface arrays; edge_chord names the V4 chord table or -1."""

    points: np.ndarray
    triangles: np.ndarray
    face_rows: np.ndarray
    uv: np.ndarray
    mesh_triangles: np.ndarray
    chart_to_mesh: np.ndarray
    edge_chord: np.ndarray


class CadFidelityChords(NamedTuple):
    """The same use and chord tables consumed by the chart verifier."""

    use_patch: np.ndarray
    use_range: np.ndarray
    loop_count: int
    chord_use: np.ndarray
    chord_loop: np.ndarray
    chord_uv: np.ndarray
    chord_range: np.ndarray


class CadFidelityResult(NamedTuple):
    """Directed triangle bounds and explicit unresolved/association evidence."""

    status: MeshcoreStatus
    upper: np.ndarray
    item_status: np.ndarray
    reasons: np.ndarray
    subdivisions: np.ndarray
    maximum_upper: float
    findings: np.ndarray


_CAD_FIDELITY_FINDING_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("triangle", np.int64),
        ("edge", np.int64),
        ("other_triangle", np.int64),
        ("other_edge", np.int64),
        ("chord", np.int64),
    ],
    align=True,
)


def _cad_fidelity_array(
    value: np.ndarray, dtype: type[np.generic], name: str, /
) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.dtype(dtype):
        raise TypeError(f"{name} must have dtype {np.dtype(dtype)}.")
    return np.ascontiguousarray(array)


def verify_cad_fidelity(
    model: CadModel,
    coefficient_lower: np.ndarray,
    coefficient_upper: np.ndarray,
    mesh: CadFidelityMesh,
    chords: CadFidelityChords,
    tolerance: float,
    max_depth: int,
    /,
    *,
    triangle_edge_nodes: np.ndarray | None = None,
    triangle_cubic_nodes: np.ndarray | None = None,
) -> CadFidelityResult:
    """Verify bounds conditional on an independently checked chart partition.

    With ``triangle_edge_nodes``, use quadratic triangle traces with the given
    midpoint nodes on chart-local edges (0, 1), (1, 2), and (2, 0). A collapsed
    edge uses the repeated corner as its node.
    Alternatively, ``triangle_cubic_nodes`` gives two nodes per directed edge
    (near the start, then the end), followed by the centroid.
    """
    lower = _cad_fidelity_array(coefficient_lower, np.float64, "coefficient_lower")
    upper = _cad_fidelity_array(coefficient_upper, np.float64, "coefficient_upper")
    points = _cad_fidelity_array(mesh.points, np.float64, "points")
    triangles = _cad_fidelity_array(mesh.triangles, np.int64, "triangles")
    faces = _cad_fidelity_array(mesh.face_rows, np.int32, "face_rows")
    uv = _cad_fidelity_array(mesh.uv, np.float64, "uv")
    mesh_triangles = _cad_fidelity_array(mesh.mesh_triangles, np.int64, "mesh_triangles")
    chart_to_mesh = _cad_fidelity_array(mesh.chart_to_mesh, np.int64, "chart_to_mesh")
    edges = _cad_fidelity_array(mesh.edge_chord, np.int64, "edge_chord")
    use_patch = _cad_fidelity_array(chords.use_patch, np.int64, "use_patch")
    use_range = _cad_fidelity_array(chords.use_range, np.float64, "use_range")
    chord_use = _cad_fidelity_array(chords.chord_use, np.int64, "chord_use")
    chord_loop = _cad_fidelity_array(chords.chord_loop, np.int64, "chord_loop")
    chord_uv = _cad_fidelity_array(chords.chord_uv, np.float64, "chord_uv")
    chord_range = _cad_fidelity_array(chords.chord_range, np.float64, "chord_range")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n, 3).")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (m, 3).")
    count = triangles.shape[0]
    if triangle_edge_nodes is not None and triangle_cubic_nodes is not None:
        raise ValueError("Only one CAD triangle trace bank may be supplied.")
    if triangle_edge_nodes is not None:
        triangle_edge_nodes = _cad_fidelity_array(
            triangle_edge_nodes, np.float64, "triangle_edge_nodes"
        )
        if triangle_edge_nodes.shape != (count, 3, 3):
            raise ValueError("triangle_edge_nodes must have shape (m, 3, 3).")
        if not np.all(np.isfinite(triangle_edge_nodes)):
            raise ValueError("triangle_edge_nodes must be finite.")
    if triangle_cubic_nodes is not None:
        triangle_cubic_nodes = _cad_fidelity_array(
            triangle_cubic_nodes, np.float64, "triangle_cubic_nodes"
        )
        if triangle_cubic_nodes.shape != (count, 7, 3):
            raise ValueError("triangle_cubic_nodes must have shape (m, 7, 3).")
        if not np.all(np.isfinite(triangle_cubic_nodes)):
            raise ValueError("triangle_cubic_nodes must be finite.")
    if faces.shape != (count,) or uv.shape != (count, 3, 2) or edges.shape != (count, 3):
        raise ValueError("face_rows, uv and edge_chord must align with triangles.")
    if mesh_triangles.ndim != 2 or mesh_triangles.shape[1] != 3:
        raise ValueError("mesh_triangles must have shape (k, 3).")
    if chart_to_mesh.shape != (count,):
        raise ValueError("chart_to_mesh must have one entry per chart triangle.")
    if lower.shape != model.node_reals.shape or upper.shape != lower.shape:
        raise ValueError("Coefficient bounds must match the model real bank.")
    if use_patch.ndim != 1 or use_range.shape != (use_patch.size, 2):
        raise ValueError("Use rows and ranges must align.")
    if chord_use.ndim != 1:
        raise ValueError("chord_use must be one-dimensional.")
    chord_count = chord_use.size
    if (
        chord_loop.shape != (chord_count,)
        or chord_uv.shape != (chord_count, 2, 2)
        or chord_range.shape != (chord_count, 2)
    ):
        raise ValueError("Chord rows, UV and ranges must align.")
    structure, arrays = _cad_model_structure(model)
    bounds = np.empty(count, dtype=np.float64)
    statuses = np.empty(count, dtype=np.int32)
    reasons = np.empty(count, dtype=np.int32)
    subdivisions = np.empty(count, dtype=np.int32)
    maximum = ctypes.c_double()
    evidence_count = ctypes.c_int64()
    findings = np.empty(
        7 * count + chord_count + len(mesh_triangles), dtype=_CAD_FIDELITY_FINDING_DTYPE
    )
    status = _load_library()["phx_mc_verify_cad_trace_fidelity"](
        ctypes.addressof(structure),
        lower.size,
        lower.ctypes.data,
        upper.ctypes.data,
        points.shape[0],
        points.ctypes.data,
        count,
        triangles.ctypes.data,
        faces.ctypes.data,
        uv.ctypes.data,
        len(mesh_triangles),
        mesh_triangles.ctypes.data,
        chart_to_mesh.ctypes.data,
        use_patch.size,
        use_patch.ctypes.data,
        use_range.ctypes.data,
        chords.loop_count,
        chord_count,
        chord_use.ctypes.data,
        chord_loop.ctypes.data,
        chord_uv.ctypes.data,
        chord_range.ctypes.data,
        edges.ctypes.data,
        tolerance,
        max_depth,
        count,
        bounds.ctypes.data,
        statuses.ctypes.data,
        reasons.ctypes.data,
        subdivisions.ctypes.data,
        ctypes.addressof(maximum),
        findings.size,
        findings.ctypes.data,
        ctypes.addressof(evidence_count),
        None if triangle_edge_nodes is None else triangle_edge_nodes.ctypes.data,
        None if triangle_cubic_nodes is None else triangle_cubic_nodes.ctypes.data,
    )
    del arrays
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "verify_cad_fidelity")
    return CadFidelityResult(
        MeshcoreStatus(status),
        bounds,
        statuses,
        reasons,
        subdivisions,
        maximum.value,
        findings[: evidence_count.value],
    )


class _CadSurfaceControls(ctypes.Structure):
    _fields_ = (
        ("face_sizes", _P),
        ("face_tolerances", _P),
        ("curve_tolerances", _P),
        ("tolerance_fraction", _F64),
        ("grading", _F64),
        ("minimum_size", _F64),
    )


class _CadSurfaceArrays(ctypes.Structure):
    _fields_ = (
        ("vertex_capacity", _I64),
        ("triangle_capacity", _I64),
        ("sliver_capacity", _I64),
        ("curve_edge_capacity", _I64),
        ("face_capacity", _I64),
        ("curve_capacity", _I64),
        ("parameter_capacity", _I64),
        ("failure_capacity", _I64),
        ("face_failure_capacity", _I64),
        ("points", _P),
        ("vertex_dimensions", _P),
        ("vertex_entities", _P),
        ("vertex_parameters", _P),
        ("triangles", _P),
        ("triangle_patches", _P),
        ("triangle_uv", _P),
        ("triangle_edge_uses", _P),
        ("facet_regions", _P),
        ("sliver_uv", _P),
        ("sliver_patches", _P),
        ("curve_edges", _P),
        ("curve_edge_curves", _P),
        ("curve_edge_parameters", _P),
        ("face_stats", _P),
        ("curve_offsets", _P),
        ("curve_parameters", _P),
        ("curve_sag_splits", _P),
        ("curve_failures", _P),
        ("curve_statistics", _P),
        ("face_failures", _P),
    )


_CAD_FACE_STATS_DTYPE = np.dtype(
    [
        (name, np.int64)
        for name in (
            "metric_evaluations",
            "insertions",
            "unresolved_size",
            "unresolved_angle",
            "encroachment_refusals",
            "nonstar_refusals",
            "outside_refusals",
            "proximity_refusals",
            "unresolved_triangles",
            "excluded_refusals",
            "fixed_triangles_skipped",
            "omitted_pole_points",
            "periodic_corner_gaps",
        )
    ]
    + [("max_periodic_corner_gap_ulps", np.uint64)],
    align=True,
)


_CAD_CURVE_STATS_DTYPE = np.dtype(
    [
        (name, np.int64)
        for name in (
            "first_order_evaluations",
            "second_order_evaluations",
            "sag_evaluations",
            "small_feature_resamples",
            "sag_splits",
            "parameter_count",
            "unresolved_count",
        )
    ],
    align=True,
)


_CAD_CURVE_FAILURE_DTYPE = np.dtype(
    [("curve", np.int32), ("first", np.float64), ("last", np.float64)],
    align=True,
)


_CAD_FACE_FAILURE_DTYPE = np.dtype(
    [
        ("face", np.int32),
        ("loop", np.int32),
        ("use", np.int32),
        ("axis", np.int32),
        ("reason", np.int32),
        ("turns", np.int64),
        ("parameter", np.float64),
        ("triangle", np.int32),
        ("bad_size", np.int32),
        ("bad_angle", np.int32),
        ("refusal_kind", np.int32),
        ("curve", np.int32),
        ("curve_segment", np.int32),
        ("candidate_uv", np.float64, (2,)),
        ("triangle_uv", np.float64, (3, 2)),
        ("segment_parameters", np.float64, (2,)),
    ],
    align=True,
)


class _CadChartArrays(ctypes.Structure):
    _fields_ = (
        ("triangle_capacity", _I64),
        ("use_capacity", _I64),
        ("chord_capacity", _I64),
        ("triangles", _P),
        ("patches", _P),
        ("uv", _P),
        ("chart_to_mesh", _P),
        ("edge_chord", _P),
        ("use_patch", _P),
        ("use_range", _P),
        ("chord_use", _P),
        ("chord_loop", _P),
        ("chord_uv", _P),
        ("chord_range", _P),
    )


class CadChartResult(NamedTuple):
    """Chart partition and physical correspondence, including pole slivers."""

    triangles: np.ndarray
    patches: np.ndarray
    uv: np.ndarray
    chart_to_mesh: np.ndarray
    edge_chord: np.ndarray
    use_patch: np.ndarray
    use_range: np.ndarray
    chord_use: np.ndarray
    chord_loop: np.ndarray
    chord_uv: np.ndarray
    chord_range: np.ndarray


class CadSurfaceResult(NamedTuple):
    """Owned surface candidate and the curve/face construction findings.

    ``initial_face_failures`` contains the ordered findings before the first
    shared-curve retry; it is empty if no retry ran. ``face_failures`` and
    ``face_stats`` describe only the emitted surface. ``curve_statistics``
    counts the initial discretization and the refinement that produced the
    emitted curve bank, not discarded proposals. The solid's curve phase
    time includes work on discarded proposals.
    """

    status: MeshcoreStatus
    points: np.ndarray
    vertex_dimensions: np.ndarray
    vertex_entities: np.ndarray
    vertex_parameters: np.ndarray
    triangles: np.ndarray
    triangle_patches: np.ndarray
    triangle_uv: np.ndarray
    triangle_edge_uses: np.ndarray
    facet_regions: np.ndarray
    sliver_uv: np.ndarray
    sliver_patches: np.ndarray
    curve_edges: np.ndarray
    curve_edge_curves: np.ndarray
    curve_edge_parameters: np.ndarray
    face_stats: np.ndarray
    curve_offsets: np.ndarray
    curve_parameters: np.ndarray
    curve_sag_splits: np.ndarray
    curve_failures: np.ndarray
    curve_statistics: np.ndarray
    face_failures: np.ndarray
    pole_sectors: np.ndarray
    chart: CadChartResult
    initial_face_failures: np.ndarray
    surface_refinement_retries: int


class _CadProximityControl(ctypes.Structure):
    _fields_ = (
        ("source_count", _I64),
        ("source_faces", ctypes.c_void_p),
        ("target_count", _I64),
        ("target_faces", ctypes.c_void_p),
        ("elements_per_gap", _I32),
        ("opposite_normals_only", _I32),
        ("minimum_size", ctypes.c_double),
        ("maximum_size", ctypes.c_double),
    )


class _CadVolumeControls(ctypes.Structure):
    _fields_ = (
        ("radius_edge_bound", ctypes.c_double),
        ("min_dihedral_degrees", ctypes.c_double),
        ("min_relative_determinant", ctypes.c_double),
        ("geometry_order", _I32),
        ("proximity_count", _I64),
        ("proximity_controls", ctypes.c_void_p),
        ("sampled_minimum_scaled_jacobian", ctypes.c_double),
        ("sampled_minimum_determinant_ratio", ctypes.c_double),
        ("max_dihedral_degrees", ctypes.c_double),
    )


class CadProximityControl(NamedTuple):
    """A proximity size control of ``cad_mesh_solid`` over model face rows.

    At a point of a scoped face the size is the local gap to the other
    scope's faces over ``elements_per_gap``, clamped to ``minimum_size`` and
    ``maximum_size`` (``None``: no bound); see ``phx_mc_cad_proximity_control``.
    """

    source_faces: tuple[int, ...]
    target_faces: tuple[int, ...]
    elements_per_gap: int
    minimum_size: float | None = None
    maximum_size: float | None = None
    opposite_normals_only: bool = True


_CAD_QUADRATIC_STATS_FIELDS = (
    "curve_edges",
    "surface_edges",
    "interior_edges",
    "initial_invalid",
    "initial_unresolved",
    "harmonic_nodes",
    "harmonic_repaired_cells",
    "straightened_edges",
    "final_invalid",
    "final_unresolved",
)


_CAD_VOLUME_STATS_DTYPE = np.dtype(
    [
        (name, np.int64)
        for name in (
            "curve_ns",
            "face_ns",
            "assembly_ns",
            "volume_ns",
            "quadratic_ns",
            "recovery_attempts",
            "boundary_splits",
            "refine_inserted",
            "refine_unmet",
            "improve_inserted",
            "improve_collapsed",
            "improve_relocated",
            "unmet_cells",
        )
    ]
    + [
        ("recovery_status", np.int32),
        ("recovery_reason", np.int32),
        ("failure_kind", np.int32),
        ("failure_entity", np.int64),
        (
            "quadratic",
            np.dtype(
                [(name, np.int64) for name in _CAD_QUADRATIC_STATS_FIELDS], align=True
            ),
        ),
        ("failure_measure", np.float64),
        ("unmet_forced_cells", np.int64),
        ("unmet_unforced_cells", np.int64),
        ("unmet_shape_rows", np.int64),
        ("unmet_hard_cells", np.int64),
        ("cubic_ns", np.int64),
        ("unmet_scaled_jacobian_cells", np.int64),
        ("unmet_determinant_ratio_cells", np.int64),
        ("unmet_upper_dihedral_cells", np.int64),
    ],
    align=True,
)


_CAD_BOUNDARY_SPLIT_DTYPE = np.dtype(
    [
        ("reason", np.int32),
        ("entity_kind", np.int32),
        ("entity", np.int64),
        ("vertices", np.int32, (2,)),
        ("vertex", np.int32),
        ("dimension", np.int32),
        ("carrier", np.int32),
        ("parameters", np.float64, (2,)),
    ],
    align=True,
)


class _CadVolumeArrays(ctypes.Structure):
    _fields_ = (
        ("point_capacity", _I64),
        ("tetrahedron_capacity", _I64),
        ("triangle_capacity", _I64),
        ("edge_capacity", _I64),
        ("record_capacity", _I64),
        ("split_capacity", _I64),
        *(
            (name, _P)
            for name in (
                "points",
                "tetrahedra",
                "tetrahedron_regions",
                "boundary_faces",
                "edges",
                "nodes",
                "edge_kinds",
                "edge_entities",
                "cell_edges",
                "cell_decisions",
                "records",
                "splits",
                "stats",
            )
        ),
        ("curve_capacity", _I64),
        ("curve_rim_wedges", _P),
        ("cubic_node_capacity", _I64),
        ("cubic_nodes", _P),
        ("cubic_cell_nodes", _P),
    )


class CadVolumeResult(NamedTuple):
    """Fixed-boundary tetrahedra of a CAD solid and optional curved geometry.

    Points begin with the surface points; cells are right-handed;
    ``boundary_faces[t]`` is the (cell, local face opposite that vertex) of
    surface triangle ``t``. Each curved bank is empty for other orders.
    """

    points: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_regions: np.ndarray
    boundary_faces: np.ndarray
    edges: np.ndarray
    nodes: np.ndarray
    edge_kinds: np.ndarray
    edge_entities: np.ndarray
    cell_edges: np.ndarray
    cell_decisions: np.ndarray
    records: np.ndarray
    splits: np.ndarray
    stats: np.ndarray
    # Per model curve: the smallest true wedge (degrees) between its two
    # faces, written when some unmet cell is not forced, else NaN.
    curve_rim_wedges: np.ndarray
    cubic_nodes: np.ndarray
    cubic_cell_nodes: np.ndarray


class CadSolidResult(NamedTuple):
    """The surface (after any boundary split) and the volume of a CAD solid."""

    status: MeshcoreStatus
    surface: CadSurfaceResult
    volume: CadVolumeResult


# Default share theta of each face's tolerance the construction may use (the
# rest is the fidelity certificate's margin): the largest theta at which every
# row of every measured mesh certified (V3, pole chart switch at latitude
# 0.6230). Measured at tol = kappa_max h^2 / 4 on spheres of radius 0.5 and
# 1.7 and on the quadric fixture, each at the 20 sizes
# h = 0.02 ... 0.25: 0 refused rows at theta 0.8, 0.75 and 0.7; at 0.85 four
# rows refused (radius 1.7, h 0.0229 and 0.25), at 0.9 nine, at 1 over 16000.
# At 0.8 the largest exact sphere sag is 0.8045 tol (the kernel's
# kappa R^2 / 2 omits the exact sag's relative theta h^2 / (8 R^2) term) and
# the quadric's largest certified bound is 0.826 tol.
CAD_TOLERANCE_FRACTION = 0.8


def cad_mesh(
    model: CadModel,
    face_sizes: object,
    face_tolerances: object,
    curve_tolerances: object,
    /,
    *,
    tolerance_fraction: float = CAD_TOLERANCE_FRACTION,
    grading: float = 1.3,
    minimum_size: float = 1e-12,
) -> CadSurfaceResult:
    """Discretize the curves and assemble a native CAD surface candidate."""
    return _cad_mesh(
        model,
        face_sizes,
        face_tolerances,
        curve_tolerances,
        tolerance_fraction,
        grading,
        minimum_size,
        None,
    )[0]


def cad_mesh_solid(
    model: CadModel,
    face_sizes: object,
    face_tolerances: object,
    curve_tolerances: object,
    /,
    *,
    tolerance_fraction: float = CAD_TOLERANCE_FRACTION,
    grading: float = 1.3,
    minimum_size: float = 1e-12,
    radius_edge_bound: float = 2.0,
    min_dihedral_degrees: float = 15.5,
    min_relative_determinant: float = 0.0,
    geometry_order: int = 1,
    proximity_controls: tuple[CadProximityControl, ...] = (),
    sampled_minimum_scaled_jacobian: float = 0.0,
    sampled_minimum_determinant_ratio: float = 0.0,
    maximum_dihedral_degrees: float = 180.0,
) -> CadSolidResult:
    """Curves, faces and the fixed-boundary volume of a CAD solid in one call.

    ``face_sizes`` are the requested edge lengths h; the volume is sized from
    them. ``proximity_controls`` lower the size near thin regions (a first
    surface pass at h is their distance proxy). UNRESOLVED returns the result
    with unmet quality targets, unresolved P2 cells, or no cells when recovery
    still refused after the one boundary split (``volume.stats``).
    The sampled curved targets are claims about the degree-six simplex
    sample sites, not exact map validity or a global shape certificate.
    """
    faces = []
    for control in proximity_controls:
        src = _native_integer_array(
            control.source_faces, "source_faces", np.dtype(np.int32)
        )
        tgt = _native_integer_array(
            control.target_faces, "target_faces", np.dtype(np.int32)
        )
        if src.ndim != 1 or tgt.ndim != 1:
            raise ValueError("proximity_controls face banks must be one-dimensional.")
        faces.append((src, tgt))
    rows = (_CadProximityControl * max(len(faces), 1))(
        *(
            _CadProximityControl(
                source.size,
                _data_pointer(source),
                target.size,
                _data_pointer(target),
                _int32_argument(control.elements_per_gap, "elements_per_gap"),
                int(bool(control.opposite_normals_only)),
                0.0 if control.minimum_size is None else float(control.minimum_size),
                np.inf if control.maximum_size is None else float(control.maximum_size),
            )
            for control, (source, target) in zip(proximity_controls, faces, strict=True)
        )
    )
    controls = _CadVolumeControls(
        radius_edge_bound,
        min_dihedral_degrees,
        min_relative_determinant,
        geometry_order,
        len(faces),
        ctypes.addressof(rows),
        sampled_minimum_scaled_jacobian,
        sampled_minimum_determinant_ratio,
        maximum_dihedral_degrees,
    )
    surface, volume = _cad_mesh(
        model,
        face_sizes,
        face_tolerances,
        curve_tolerances,
        tolerance_fraction,
        grading,
        minimum_size,
        controls,
    )
    if volume is None:
        raise MeshcoreError(surface.status, "cad_mesh_solid: no volume")
    return CadSolidResult(surface.status, surface, volume)


def _cad_volume_export(
    library: Any, handle: ctypes.c_void_p, curve_count: int, /
) -> CadVolumeResult:
    counts = np.empty((7,), dtype=np.int64)
    _raise_for_call(
        library["phx_mc_cad_volume_bank_sizes"](handle, counts.ctypes.data),
        "cad_volume_bank_sizes",
    )
    p, m, t, n, r, s, n3 = (int(c) for c in counts)
    cells = m if n else 0
    banks = (
        np.empty((p, 3), dtype=np.float64),
        np.empty((m, 4), dtype=np.int32),
        np.empty((m,), dtype=np.int32),
        np.empty((t, 2), dtype=np.int32),
        np.empty((n, 2), dtype=np.int32),
        np.empty((n, 3), dtype=np.float64),
        np.empty((n,), dtype=np.int8),
        np.empty((n,), dtype=np.int32),
        np.empty((cells, 6), dtype=np.int64),
        np.empty((cells,), dtype=np.int32),
        np.empty((r, 2), dtype=np.int64),
        np.empty((s,), dtype=_CAD_BOUNDARY_SPLIT_DTYPE),
        np.empty((1,), dtype=_CAD_VOLUME_STATS_DTYPE),
    )
    wedges = np.full((curve_count,), np.nan, dtype=np.float64)
    cubic_nodes = np.empty((n3, 3), dtype=np.float64)
    cubic_cell_nodes = np.empty((m if n3 else 0, 16), dtype=np.int64)
    outputs = _CadVolumeArrays(
        p,
        m,
        t,
        n,
        r,
        s,
        *(a.ctypes.data for a in banks),
        curve_count,
        wedges.ctypes.data,
        n3,
        cubic_nodes.ctypes.data,
        cubic_cell_nodes.ctypes.data,
    )
    _raise_for_call(
        library["phx_mc_cad_export_tetrahedron_banks"](handle, ctypes.addressof(outputs)),
        "cad_export_tetrahedron_banks",
    )
    return CadVolumeResult(*banks, wedges, cubic_nodes, cubic_cell_nodes)


def _cad_surface_refinement(
    library: MeshcoreLibrary, handle: ctypes.c_void_p, /
) -> tuple[np.ndarray, int]:
    count = ctypes.c_int64()
    retries = ctypes.c_int32()
    read = library["phx_mc_cad_surface_refinement"]
    _raise_for_call(
        read(handle, 0, None, ctypes.addressof(count), ctypes.addressof(retries)),
        "cad_surface_refinement",
    )
    if count.value < 0 or retries.value < 0:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "negative CAD surface refinement size"
        )
    findings = np.empty((count.value,), dtype=_CAD_FACE_FAILURE_DTYPE)
    if count.value:
        _raise_for_call(
            read(
                handle,
                count.value,
                findings.ctypes.data,
                ctypes.addressof(count),
                ctypes.addressof(retries),
            ),
            "cad_surface_refinement",
        )
    return findings, retries.value


def _cad_mesh(
    model: CadModel,
    face_sizes: object,
    face_tolerances: object,
    curve_tolerances: object,
    tolerance_fraction: float,
    grading: float,
    minimum_size: float,
    volume: _CadVolumeControls | None,
    /,
) -> tuple[CadSurfaceResult, CadVolumeResult | None]:
    from .._exact_kernels import exact_kernel_parallelism

    sizes = _real_array(face_sizes, "face_sizes")
    tolerances = _real_array(face_tolerances, "face_tolerances")
    curve_tols = _real_array(curve_tolerances, "curve_tolerances")
    if sizes.shape != (model.surface_nodes.size,) or tolerances.shape != sizes.shape:
        raise ValueError("face sizes and tolerances must have one value per face.")
    if curve_tols.shape != (model.curve_nodes.size,):
        raise ValueError("curve tolerances must have one value per curve.")
    structure, retained = _cad_model_structure(model)
    controls = _CadSurfaceControls(
        sizes.ctypes.data,
        tolerances.ctypes.data,
        curve_tols.ctypes.data,
        tolerance_fraction,
        grading,
        minimum_size,
    )
    library = _load_library()
    handle = ctypes.c_void_p()
    parallelism = exact_kernel_parallelism()
    status = MeshcoreStatus(
        library["phx_mc_cad_mesh_surface"](
            ctypes.addressof(structure),
            ctypes.addressof(controls),
            ctypes.addressof(handle),
            parallelism,
        )
        if volume is None
        else library["phx_mc_cad_tetrahedralize_solid"](
            ctypes.addressof(structure),
            ctypes.addressof(controls),
            ctypes.addressof(volume),
            ctypes.addressof(handle),
            parallelism,
        )
    )
    del retained
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "cad_mesh")
    if not handle.value:
        raise MeshcoreError(status, "cad_mesh: no complete candidate")
    try:
        counts = np.empty((9,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_cad_surface_result_sizes"](handle, counts.ctypes.data),
            "cad_surface_result_sizes",
        )
        if (
            status == MeshcoreStatus.UNRESOLVED
            and int(counts[5]) == -1
            and int(counts[6]) == 0
            and np.all(counts[:5] >= 0)
            and np.all(counts[6:] >= 0)
        ):
            raise MeshcoreError(
                MeshcoreStatus.UNRESOLVED, "cad_mesh: unresolved curve discretization"
            )
        if np.any(counts < 0):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "negative CAD surface size"
            )
        v, t, s, e, f, c, p, failures, face_failure_count = counts
        points = np.empty((v, 3), dtype=np.float64)
        dimensions = np.empty((v,), dtype=np.int8)
        entities = np.empty((v,), dtype=np.int32)
        parameters = np.empty((v, 2), dtype=np.float64)
        triangles = np.empty((t, 3), dtype=np.int32)
        patches = np.empty((t,), dtype=np.int32)
        uv = np.empty((t, 3, 2), dtype=np.float64)
        uses = np.empty((t, 3), dtype=np.int32)
        regions = np.empty((t, 2), dtype=np.int32)
        sliver_uv = np.empty((s, 3, 2), dtype=np.float64)
        sliver_patches = np.empty((s,), dtype=np.int32)
        edges = np.empty((e, 2), dtype=np.int32)
        edge_curves = np.empty((e,), dtype=np.int32)
        edge_parameters = np.empty((e, 2), dtype=np.float64)
        face_stats = np.empty((f,), dtype=_CAD_FACE_STATS_DTYPE)
        offsets = np.empty((c + 1,), dtype=np.int64)
        curve_parameters = np.empty((p,), dtype=np.float64)
        splits = np.empty((c,), dtype=np.int64)
        curve_failures = np.empty((failures,), dtype=_CAD_CURVE_FAILURE_DTYPE)
        curve_statistics = np.empty((1,), dtype=_CAD_CURVE_STATS_DTYPE)
        face_failures = np.empty((face_failure_count,), dtype=_CAD_FACE_FAILURE_DTYPE)
        banks = (
            points,
            dimensions,
            entities,
            parameters,
            triangles,
            patches,
            uv,
            uses,
            regions,
            sliver_uv,
            sliver_patches,
            edges,
            edge_curves,
            edge_parameters,
            face_stats,
            offsets,
            curve_parameters,
            splits,
            curve_failures,
            curve_statistics,
            face_failures,
        )
        outputs = _CadSurfaceArrays(
            *(int(n) for n in counts), *(a.ctypes.data for a in banks)
        )
        _raise_for_call(
            library["phx_mc_cad_surface_result_export"](
                handle, ctypes.addressof(outputs)
            ),
            "cad_surface_result_export",
        )
        sector_count = ctypes.c_int64()
        _raise_for_call(
            library["phx_mc_cad_surface_pole_sectors"](
                handle, 0, None, ctypes.addressof(sector_count)
            ),
            "cad_surface_pole_sectors",
        )
        pole_sectors = np.empty((sector_count.value, 4), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_cad_surface_pole_sectors"](
                handle,
                sector_count.value,
                pole_sectors.ctypes.data,
                ctypes.addressof(sector_count),
            ),
            "cad_surface_pole_sectors",
        )
        chart_counts = np.empty((3,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_cad_chart_sizes"](handle, chart_counts.ctypes.data),
            "cad_chart_sizes",
        )
        if np.any(chart_counts < 0):
            raise MeshcoreError(MeshcoreStatus.INTERNAL_ERROR, "negative CAD chart size")
        chart_triangles, chart_uses, chart_chords = chart_counts
        chart_banks = (
            np.empty((chart_triangles, 3), dtype=np.int64),
            np.empty((chart_triangles,), dtype=np.int32),
            np.empty((chart_triangles, 3, 2), dtype=np.float64),
            np.empty((chart_triangles,), dtype=np.int64),
            np.empty((chart_triangles, 3), dtype=np.int64),
            np.empty((chart_uses,), dtype=np.int64),
            np.empty((chart_uses, 2), dtype=np.float64),
            np.empty((chart_chords,), dtype=np.int64),
            np.empty((chart_chords,), dtype=np.int64),
            np.empty((chart_chords, 2, 2), dtype=np.float64),
            np.empty((chart_chords, 2), dtype=np.float64),
        )
        chart_outputs = _CadChartArrays(
            *(int(n) for n in chart_counts), *(a.ctypes.data for a in chart_banks)
        )
        _raise_for_call(
            library["phx_mc_cad_chart_export"](handle, ctypes.addressof(chart_outputs)),
            "cad_chart_export",
        )
        initial_faces, retries = _cad_surface_refinement(library, handle)
        surface = CadSurfaceResult(
            status,
            *banks,
            pole_sectors,
            CadChartResult(*chart_banks),
            initial_faces,
            retries,
        )
        if volume is None:
            return surface, None
        return surface, _cad_volume_export(library, handle, model.curve_nodes.size)
    finally:
        library["phx_mc_cad_surface_result_free"](handle)


register_signatures(
    {
        "phx_mc_cad_geometry_evaluate": (_I32, (_P, _I32, _I64, _I64, _P, _I32, _P)),
        "phx_mc_cad_mesh_surface": (_I32, (_P, _P, _P, _I32)),
        "phx_mc_cad_surface_result_sizes": (_I32, (_P, _P)),
        "phx_mc_cad_surface_result_export": (_I32, (_P, _P)),
        "phx_mc_cad_surface_result_free": (None, (_P,)),
        "phx_mc_cad_surface_pole_sectors": (_I32, (_P, _I64, _P, _P)),
        "phx_mc_cad_surface_refinement": (_I32, (_P, _I64, _P, _P, _P)),
        "phx_mc_cad_chart_sizes": (_I32, (_P, _P)),
        "phx_mc_cad_chart_export": (_I32, (_P, _P)),
        "phx_mc_cad_tetrahedralize_solid": (_I32, (_P, _P, _P, _P, _I32)),
        "phx_mc_cad_volume_bank_sizes": (_I32, (_P, _P)),
        "phx_mc_cad_export_tetrahedron_banks": (_I32, (_P, _P)),
        "phx_mc_verify_cad_trace_fidelity": (
            _I32,
            (
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _F64,
                _I32,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _P,
                _P,
            ),
        ),
    }
)
