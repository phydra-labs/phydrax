#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Surface arrangement, soup repair, closure audit, envelopes, and remeshing."""

from __future__ import annotations

import ctypes
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from ._cad_meshing import _cad_fidelity_array, CadFidelityChords
from ._interval import (
    _interval_box_program,
    _IntervalBoxProgram,
    IntervalBoxProgram,
    IntervalBranchProgram,
)
from ._runtime import (
    _data_pointer,
    _F64,
    _I32,
    _I64,
    _index_array,
    _load_library,
    _native_integer_array,
    _P,
    _points,
    _raise_for_call,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
    register_signatures,
)
from ._topology import VerdictStatus


class _SurfaceReconnectRequest(ctypes.Structure):
    _fields_ = (
        ("vertex_count", _I64),
        ("charts", _P),
        ("points", _P),
        ("normals", _P),
        ("vertex_metrics", _P),
        ("vertex_pole_ids", _P),
        ("triangle_count", _I64),
        ("triangles", _P),
        ("constrained", _P),
        ("insert_count", _I64),
        ("insert_charts", _P),
        ("insert_points", _P),
        ("insert_normals", _P),
        ("insert_metrics", _P),
        ("insert_pole_ids", _P),
        ("insert_spacing", _P),
        ("insert_hints", _P),
        ("insert_edges", _P),
        ("sweep", _I32),
        ("triangle_capacity", _I64),
        ("triangles_out", _P),
        ("constrained_out", _P),
        ("triangle_count_out", _P),
        ("vertex_ids", _P),
        ("item_status", _P),
    )


class _SurfaceEnvelopeCreateRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("faces", _P),
        ("face_count", _I64),
        ("offset", _F64),
        ("spacing", _F64),
        ("certificate_spacing", _F64),
        ("result", _P),
        ("bounds", _P),
    )


class _ZeroSetRemeshRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("value", _IntervalBoxProgram),
        ("tolerance", _F64),
        ("carrier_distance", _F64),
        ("edge_length", _F64),
        ("minimum_angle_degrees", _F64),
        ("result", _P),
        ("counters", _P),
    )


class _ZeroSetCertifyRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("value", _IntervalBoxProgram),
        ("gradient", _IntervalBoxProgram),
        ("value_events", _P),
        ("value_event_count", _I64),
        ("tolerance", _F64),
        ("orientation", _I32),
        ("carrier_vertices", _P),
        ("carrier_vertex_count", _I64),
        ("carrier_triangles", _P),
        ("carrier_triangle_count", _I64),
        ("carrier_boxes", _P),
        ("domain", _P),
        ("edge_length", _F64),
        ("minimum_angle_degrees", _F64),
        ("cover_budget", _I64),
        ("result", _P),
        ("distances", _P),
        ("counters", _P),
    )


class _MeshRemeshRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("tolerance", _F64),
        ("edge_length", _F64),
        ("minimum_angle_degrees", _F64),
        ("result", _P),
        ("counters", _P),
    )


class _MeshCertifyRequest(ctypes.Structure):
    _fields_ = (
        ("source_vertices", _P),
        ("source_vertex_count", _I64),
        ("source_triangles", _P),
        ("source_triangle_count", _I64),
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("tolerance", _F64),
        ("edge_length", _F64),
        ("minimum_angle_degrees", _F64),
        ("result", _P),
        ("distances", _P),
        ("counters", _P),
    )


class _SolidExtractionReport(ctypes.Structure):
    _fields_ = (
        ("patch_count", _I64),
        ("cell_count", _I64),
        ("canceled_coplanar_fragments", _I64),
        ("boundary_edge_count", _I64),
        ("nonmanifold_edge_count", _I64),
        ("nonmanifold_vertex_count", _I64),
        ("split_pinch_vertices", _I64),
        ("used_generalized_winding", _I32),
        ("closed", _I32),
    )


class _SurfaceCleanRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("weld_tolerance", _F64),
        ("t_junction_tolerance", _F64),
        ("min_edge_length", _F64),
        ("min_triangle_area", _F64),
        ("drop_degenerate", _I32),
        ("preserve_embedding", _I32),
    )


class _SurfaceCleanReport(ctypes.Structure):
    _fields_ = (
        ("welded_vertices", _I64),
        ("t_junction_splits", _I64),
        ("collapsed_edges", _I64),
        ("flipped_caps", _I64),
        ("dropped_degenerate_faces", _I64),
        ("dropped_duplicate_faces", _I64),
        ("rejected_fold_welds", _I64),
        ("max_vertex_displacement", _F64),
    )


class _SurfaceHoleFillRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("max_hole_edges", _I64),
        ("max_hole_diameter", _F64),
        ("fair_caps", _I32),
        ("refine_caps", _I32),
        ("check_embedding", _I32),
    )


class _SurfaceHoleFillReport(ctypes.Structure):
    _fields_ = (
        ("filled_hole_count", _I64),
        ("skipped_large_holes", _I64),
        ("added_cap_triangles", _I64),
        ("colliding_cap_triangles", _I64),
        ("remaining_boundary_edges", _I64),
        ("filled_hole_area", _F64),
    )


class _SurfaceOrientRequest(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_count", _I64),
        ("triangles", _P),
        ("triangle_count", _I64),
        ("orient_shells", _I32),
        ("prune_small", _I32),
        ("min_component_faces", _I64),
        ("min_component_area_fraction", _F64),
        ("min_component_volume_fraction", _F64),
    )


class _SurfaceOrientReport(ctypes.Structure):
    _fields_ = (
        ("component_count", _I64),
        ("flipped_face_count", _I64),
        ("cavity_component_count", _I64),
        ("pruned_component_count", _I64),
        ("pruned_face_count", _I64),
    )


class _SurfaceClosureReport(ctypes.Structure):
    _fields_ = (
        ("triangle_count", _I64),
        ("component_count", _I64),
        ("boundary_edges", _I64),
        ("nonmanifold_edges", _I64),
        ("nonmanifold_vertices", _I64),
        ("signed_volume", _F64),
    )


class _LevelSetSplit3DRequest(ctypes.Structure):
    _fields_ = (
        ("point_count", _I64),
        ("points", _P),
        ("values", _P),
        ("cell_count", _I64),
        ("cells", _P),
        ("face_count", _I64),
        ("faces", _P),
        ("edge_count", _I64),
        ("edges", _P),
        ("protected_edges", _P),
        ("output_mode", _I32),
        ("out_point_capacity", _I64),
        ("out_cell_capacity", _I64),
        ("out_points", _P),
        ("out_cells", _P),
        ("out_parents", _P),
        ("out_sources", _P),
        ("out_weights", _P),
        ("out_deviations", _P),
        ("out_point_count", _P),
        ("out_cell_count", _P),
        ("failed_edge", _P),
    )


# Surface embedding (V2) and chart partition (V4) verifiers.
_SURFACE_FINDING_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("first", np.int64),
        ("second", np.int64),
        ("classification", np.int32),
    ],
    align=True,
)


_CHART_FAILURE_DTYPE = np.dtype(
    [("kind", np.int32), ("patch", np.int64), ("row", np.int64), ("other", np.int64)],
    align=True,
)


class _SurfaceEmbeddingVerdict(ctypes.Structure):
    _fields_ = (("status", ctypes.c_int32), ("finding_count", ctypes.c_int64))


class SurfaceFindingKind(IntEnum):
    """Finding kinds of ``verify_surface_embedding``."""

    OUTSIDE_DOMAIN = 1
    DEGENERATE = 2
    EDGE = 3
    VERTEX_LINK = 4
    CONTACT = 5
    EMPTY = 6


class ChartFailureKind(IntEnum):
    """Failure kinds of ``verify_chart_partition``."""

    ORIENTATION = 1
    EDGE = 2
    USE_COVERAGE = 3
    LOOP = 4
    OVERLAP = 5


class SurfaceEmbeddingResult(NamedTuple):
    """Exact embedding verdict of a closed triangle surface and its findings."""

    status: VerdictStatus
    findings: np.ndarray


def verify_surface_embedding(
    points: object, triangles: object, /
) -> SurfaceEmbeddingResult:
    """Certify that ``(m, 3)`` triangles form an embedded edge-manifold surface."""
    point_array = np.ascontiguousarray(points, dtype=np.float64)
    triangle_array = _cad_fidelity_array(np.asarray(triangles), np.int64, "triangles")
    if point_array.ndim != 2 or point_array.shape[1] != 3:
        raise ValueError("points must have shape (n, 3).")
    if triangle_array.ndim != 2 or triangle_array.shape[1] != 3:
        raise ValueError("triangles must have shape (m, 3).")
    capacity = 3 * triangle_array.shape[0] + point_array.shape[0] + 64
    while True:
        findings = np.empty(capacity, dtype=_SURFACE_FINDING_DTYPE)
        verdict = _SurfaceEmbeddingVerdict()
        status = _load_library()["phx_mc_verify_surface_embedding"](
            point_array.shape[0],
            point_array.ctypes.data,
            triangle_array.shape[0],
            triangle_array.ctypes.data,
            capacity,
            findings.ctypes.data,
            ctypes.addressof(verdict),
        )
        if status != MeshcoreStatus.CAPACITY_EXCEEDED:
            break
        capacity *= 2
    _raise_for_call(status, "verify_surface_embedding")
    return SurfaceEmbeddingResult(
        VerdictStatus(verdict.status), findings[: verdict.finding_count]
    )


def verify_chart_partition(
    patch_count: int,
    triangle_patches: np.ndarray,
    triangle_uv: np.ndarray,
    chords: CadFidelityChords,
    /,
) -> np.ndarray:
    """Chart partition failures (orientation, edges, uses, loops, overlap); empty certifies."""
    patches = _cad_fidelity_array(triangle_patches, np.int32, "triangle_patches")
    uv = _cad_fidelity_array(triangle_uv, np.float64, "triangle_uv")
    count = patches.shape[0]
    if patches.shape != (count,) or uv.shape != (count, 3, 2):
        raise ValueError("triangle_patches and triangle_uv must align.")
    use_patch = _cad_fidelity_array(chords.use_patch, np.int64, "use_patch")
    use_range = _cad_fidelity_array(chords.use_range, np.float64, "use_range")
    chord_use = _cad_fidelity_array(chords.chord_use, np.int64, "chord_use")
    chord_loop = _cad_fidelity_array(chords.chord_loop, np.int64, "chord_loop")
    chord_uv = _cad_fidelity_array(chords.chord_uv, np.float64, "chord_uv")
    chord_range = _cad_fidelity_array(chords.chord_range, np.float64, "chord_range")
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
    evidence_count = ctypes.c_int64()
    capacity = 3 * count + chord_count + 16
    while True:
        evidence = np.empty(capacity, dtype=_CHART_FAILURE_DTYPE)
        status = _load_library()["phx_mc_verify_chart_partition"](
            patch_count,
            count,
            _data_pointer(patches),
            _data_pointer(uv),
            use_patch.size,
            _data_pointer(use_patch),
            _data_pointer(use_range),
            chords.loop_count,
            chord_count,
            _data_pointer(chord_use),
            _data_pointer(chord_loop),
            _data_pointer(chord_uv),
            _data_pointer(chord_range),
            capacity,
            evidence.ctypes.data,
            ctypes.addressof(evidence_count),
        )
        if status != MeshcoreStatus.CAPACITY_EXCEEDED:
            break
        capacity = evidence_count.value
    _raise_for_call(status, "verify_chart_partition")
    return evidence[: evidence_count.value]


# The native arrangement ABI leaves own/coincident-operand windings unclassified.
ARRANGEMENT_UNCLASSIFIED = np.iinfo(np.int32).min


class ArrangementClassification(NamedTuple):
    status: MeshcoreStatus
    fragment_components: np.ndarray
    component_windings: np.ndarray


class NativeArrangement(NamedTuple):
    vertices: np.ndarray
    bounds: np.ndarray
    constructions: np.ndarray
    origins: np.ndarray
    fragments: np.ndarray
    fragment_faces: np.ndarray
    contact_edges: np.ndarray
    coplanar: np.ndarray
    locations: np.ndarray
    classification: ArrangementClassification | None


class ArrangementFailure(MeshcoreError):
    def __init__(self, status: MeshcoreStatus, failed_face: int, /) -> None:
        super().__init__(status, f"arrange_triangles: failed face {failed_face}")
        self.failed_face = failed_face


class SurfaceReconnectResult(NamedTuple):
    triangles: np.ndarray
    constrained: np.ndarray
    vertex_ids: np.ndarray
    item_status: np.ndarray
    triangle_count: int


class SurfaceEnvelopeResult(NamedTuple):
    bounds: np.ndarray
    surface_vertices: np.ndarray
    surface_triangles: np.ndarray
    volume_vertices: np.ndarray
    tetrahedra: np.ndarray
    remesh_counters: np.ndarray | None = None


# Periodic kernels also bound lattice (fractional) coordinates by 2**30 so that
# integer image shifts stay exact.
_PERIODIC_RANGE_CONTRACT = (
    "points and lattice entries must be zero or have magnitude in [2**-120, 2**120], "
    "and every fractional (lattice) coordinate must have magnitude at most 2**30."
)


def _surface_envelope_range_contract(
    points: np.ndarray, offset: float, spacing: float, certificate_spacing: float, /
) -> str:
    """State the surface-envelope contract behind a RANGE_ERROR status.

    The kernel certifies the envelope only when ``offset`` strictly exceeds its
    certified error: the grid-cell diameter ``sqrt(3) * spacing``, the source
    covering radius (at most ``certificate_spacing`` plus roundoff) and the
    arithmetic error ``1024 * eps * scale``, where ``scale`` bounds the source
    coordinates and ``offset + spacing``. This recomputes that requirement in
    binary64 to report it; an offset that clears it failed instead because the
    error bound, the distance field or an envelope coordinate left the binary64
    exact-evaluation domain.
    """
    scale = max(offset + spacing, float(np.max(np.abs(points))))
    arithmetic = 1024.0 * float(np.finfo(np.float64).eps) * scale
    required = float(np.sqrt(3.0)) * spacing + certificate_spacing + arithmetic
    if offset <= required:
        return (
            f"offset {offset:.17g} does not dominate the certified envelope error "
            f"~{required:.17g} (sqrt(3) * spacing {np.sqrt(3.0) * spacing:.17g} + "
            f"certificate_spacing {certificate_spacing:.17g} + arithmetic error "
            f"{arithmetic:.3g}); increase the offset or decrease spacing and "
            "certificate_spacing."
        )
    return (
        f"offset {offset:.17g} dominates the nominal envelope error ~{required:.17g}, "
        "but the certified error bound, the sampled distance field or an envelope "
        "coordinate left the exact-evaluation domain (finite, zero or magnitude in "
        "[2**-120, 2**120]); the offset may also fall short of the error once "
        "roundoff is bounded."
    )


def surface_envelope(
    vertices: object,
    triangles: object,
    offset: float,
    spacing: float,
    certificate_spacing: float,
    /,
    *,
    remesh: bool = False,
) -> SurfaceEnvelopeResult:
    """Tetrahedralize an explicit unsigned-distance envelope around a triangle soup.

    ``offset`` is the requested envelope radius. The native kernel returns its
    independent source/envelope deviation, envelope-distance interval, and
    interpolation error in ``bounds``; it refuses when the offset cannot
    dominate those certified errors. This does not infer an interior from an
    unsigned zero set.

    With ``remesh`` the extracted surface is remeshed toward edge length
    ``2 * spacing`` and a 30 degree minimum angle by floating-point
    construction, then certified: every triangle inside the certified band
    ``[bounds[2], bounds[1]]`` and the surface an embedded oriented closed
    2-manifold, refused triangles repaired locally by splits (a triangle left
    refused raises ``MeshcoreError``), and ``bounds[0]`` is recomputed. The
    tetrahedral carrier is then dropped (no tetrahedra; the volume vertices are
    the surface vertices), and ``remesh_counters`` reports the splits,
    collapses, flips, relocations and the triangles below the angle.
    """
    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    faces = np.ascontiguousarray(
        _native_integer_array(triangles, "triangles", np.dtype(np.int64)),
        dtype=np.int64,
    )
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError("triangles must be a nonempty (N, 3) integer array.")
    if points.shape[0] == 0 or np.any(faces < 0) or np.any(faces >= points.shape[0]):
        raise ValueError("triangles must index the supplied source vertices.")
    values = tuple(float(value) for value in (offset, spacing, certificate_spacing))
    if any(not np.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError(
            "offset, spacing, and certificate_spacing must be finite and positive."
        )

    bounds = np.empty((4,), dtype=np.float64)
    handle = ctypes.c_void_p()
    request = _SurfaceEnvelopeCreateRequest(
        points.ctypes.data,
        points.shape[0],
        faces.ctypes.data,
        faces.shape[0],
        values[0],
        values[1],
        values[2],
        ctypes.addressof(handle),
        bounds.ctypes.data,
    )
    library = _load_library()
    status = library["phx_mc_surface_envelope_create"](ctypes.byref(request))
    _raise_for_call(
        status,
        "surface_envelope_create",
        # The certified-error contract is formatted only when it failed.
        contracts={
            MeshcoreStatus.RANGE_ERROR: _surface_envelope_range_contract(points, *values)
        }
        if status == MeshcoreStatus.RANGE_ERROR
        else None,
    )
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "surface_envelope_create returned no owned result handle.",
        )
    try:
        remesh_counters: np.ndarray | None = None
        if remesh:
            remesh_counters = np.zeros((5,), dtype=np.int64)
            _raise_for_call(
                library["phx_mc_surface_envelope_remesh"](
                    handle, bounds.ctypes.data, remesh_counters.ctypes.data
                ),
                "surface_envelope_remesh",
            )
            remesh_counters.setflags(write=False)
        sizes = np.empty((4,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_surface_envelope_sizes"](handle, sizes.ctypes.data),
            "surface_envelope_sizes",
        )
        if np.any(sizes < 0):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "surface_envelope_sizes returned a negative array extent.",
            )
        surface_vertex_count, triangle_count, volume_vertex_count, tetrahedron_count = (
            int(value) for value in sizes.tolist()
        )
        index_limit = int(np.iinfo(np.intp).max)
        if (
            surface_vertex_count > index_limit // 3
            or triangle_count > index_limit // 3
            or volume_vertex_count > index_limit // 3
            or tetrahedron_count > index_limit // 4
        ):
            raise MeshcoreError(
                MeshcoreStatus.RANGE_ERROR,
                "surface_envelope output extents exceed addressable NumPy arrays.",
            )
        surface_vertices = np.empty((surface_vertex_count, 3), dtype=np.float64)
        surface_triangles = np.empty((triangle_count, 3), dtype=np.int64)
        volume_vertices = np.empty((volume_vertex_count, 3), dtype=np.float64)
        tetrahedra = np.empty((tetrahedron_count, 4), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_surface_envelope_arrays"](
                handle,
                surface_vertex_count,
                triangle_count,
                volume_vertex_count,
                tetrahedron_count,
                surface_vertices.ctypes.data,
                surface_triangles.ctypes.data,
                volume_vertices.ctypes.data,
                tetrahedra.ctypes.data,
            ),
            "surface_envelope_arrays",
        )
        if (
            surface_vertices.shape[0] == 0
            or surface_triangles.shape[0] == 0
            or volume_vertices.shape[0] == 0
            or (tetrahedra.shape[0] == 0) != remesh
            or np.any(~np.isfinite(bounds))
            or np.any(~np.isfinite(surface_vertices))
            or np.any(~np.isfinite(volume_vertices))
            or np.any(surface_triangles < 0)
            or np.any(surface_triangles >= surface_vertices.shape[0])
            or np.any(tetrahedra < 0)
            or np.any(tetrahedra >= volume_vertices.shape[0])
        ):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "surface_envelope returned invalid geometry or error evidence.",
            )
        for output in (
            bounds,
            surface_vertices,
            surface_triangles,
            volume_vertices,
            tetrahedra,
        ):
            output.setflags(write=False)
        return SurfaceEnvelopeResult(
            bounds,
            surface_vertices,
            surface_triangles,
            volume_vertices,
            tetrahedra,
            remesh_counters,
        )
    finally:
        library["phx_mc_surface_envelope_free"](handle)


class ZeroSetRemeshResult(NamedTuple):
    vertices: np.ndarray
    triangles: np.ndarray
    orientation: int
    counters: np.ndarray
    """Splits, collapses, flips, relocations, triangles below the minimum angle,
    the orientation, triangles sampled above the tolerance, and 0."""


def zero_set_remesh(
    vertices: object,
    triangles: object,
    value: IntervalBoxProgram,
    tolerance: float,
    carrier_distance: float,
    edge_length: float,
    minimum_angle_degrees: float,
    /,
) -> ZeroSetRemeshResult:
    """Remesh a closed oriented carrier of ``{f = 0}`` by floating point.

    Construction only, proving nothing: splits, collapses, flips and
    tangential relocations toward ``edge_length``, lowered where the zero set
    curves so that a well-shaped triangle stays within ``tolerance``; new and
    moved vertices are projected onto ``{f = 0}``. Input edges turning by more
    than 45 degrees are creases: every input triangle touching a crease vertex
    is kept bitwise. ``orientation`` is the carrier's orientation
    relative to ``grad f``; certify the result with ``zero_set_certify``. A
    vertex further than ``edge_length + carrier_distance`` from the zero set
    raises ``MeshcoreError`` (``UNRESOLVED``). A carrier that is not closed (an
    edge not held by exactly two triangles, in opposite directions) raises
    ``ValueError``.
    """
    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    input_faces = _index_array(triangles, "triangles")
    compact_faces = input_faces.dtype == np.dtype(np.int32)
    faces = (
        np.ascontiguousarray(input_faces)
        if compact_faces
        else _native_integer_array(input_faces, "triangles", np.dtype(np.int64))
    )
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError("triangles must be a nonempty (N, 3) integer array.")
    controls = (tolerance, carrier_distance, edge_length, minimum_angle_degrees)
    if any(not np.isfinite(value_) for value_ in controls) or not (
        tolerance > 0.0
        and carrier_distance >= 0.0
        and edge_length > 0.0
        and 0.0 < minimum_angle_degrees < 60.0
    ):
        raise ValueError(
            "tolerance and edge_length must be positive, carrier_distance nonnegative, "
            "and minimum_angle_degrees in (0, 60)."
        )
    value_view, value_arrays = _interval_box_program(value, 1, "value")
    handle = ctypes.c_void_p()
    counters = np.zeros((8,), dtype=np.int64)
    request = _ZeroSetRemeshRequest(
        points.ctypes.data,
        points.shape[0],
        faces.ctypes.data,
        faces.shape[0],
        value_view,
        float(tolerance),
        float(carrier_distance),
        float(edge_length),
        float(minimum_angle_degrees),
        ctypes.addressof(handle),
        counters.ctypes.data,
    )
    library = _load_library()
    entry = "phx_mc_zero_set_remesh_i32" if compact_faces else "phx_mc_zero_set_remesh"
    status = library[entry](ctypes.byref(request))
    del value_arrays  # kept alive through the native call
    _raise_for_call(status, "zero_set_remesh")
    out_vertices, out_triangles, _ = _take_surface_result(
        library, handle, "zero_set_remesh"
    )
    orientation = int(counters[5])
    if orientation not in (-1, 1):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "zero_set_remesh returned an invalid orientation.",
        )
    counters.setflags(write=False)
    return ZeroSetRemeshResult(out_vertices, out_triangles, orientation, counters)


def _take_surface_result(
    library: MeshcoreLibrary, handle: ctypes.c_void_p, call: str, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copy out and free an owned surface result (read-only arrays).

    Returns the vertices, the triangles and the per-triangle carried flags
    (bool; all false except for triangles a zero-set certificate accepted from
    its carrier by their witness boxes).
    """
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, f"{call} returned no owned result handle."
        )
    try:
        sizes = np.empty((2,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_surface_result_sizes"](handle, sizes.ctypes.data),
            "surface_result_sizes",
        )
        vertex_count, triangle_count = (int(size) for size in sizes.tolist())
        if vertex_count < 3 or triangle_count < 1:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, f"{call} returned an empty surface."
            )
        vertices = np.empty((vertex_count, 3), dtype=np.float64)
        triangles = np.empty((triangle_count, 3), dtype=np.int64)
        carried = np.empty((triangle_count,), dtype=np.uint8)
        _raise_for_call(
            library["phx_mc_surface_result_arrays"](
                handle,
                vertex_count,
                triangle_count,
                vertices.ctypes.data,
                triangles.ctypes.data,
            ),
            "surface_result_arrays",
        )
        _raise_for_call(
            library["phx_mc_surface_result_carried"](
                handle, triangle_count, carried.ctypes.data
            ),
            "surface_result_carried",
        )
    finally:
        library["phx_mc_surface_result_free"](handle)
    if (
        not np.all(np.isfinite(vertices))
        or np.any(triangles < 0)
        or np.any(triangles >= vertex_count)
        or np.any(carried > 1)
    ):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, f"{call} returned invalid geometry."
        )
    flags = carried.astype(np.bool_)
    vertices.setflags(write=False)
    triangles.setflags(write=False)
    flags.setflags(write=False)
    return vertices, triangles, flags


class ZeroSetCertificate(NamedTuple):
    """A surface certified against ``{f = 0}`` both ways, repaired locally.

    ``vertices`` and ``triangles`` are the certified surface: the input unless
    a refused triangle was repaired. ``distance`` bounds the distance from the
    surface to the zero set: the maximum over the proved triangles (each
    within the tolerance) and, for triangles accepted from the carrier, their
    witness box diagonals, which may exceed the tolerance.
    ``reverse_distance`` bounds the distance from every zero of ``f`` in the
    domain to the surface. ``counters`` (read-only int64) are the
    certifications refused for transversality and for distance and the
    triangles refused for embedding, all over every round and carrier
    triangles included, the triangles accepted from the carrier, the repair
    splits, the certification rounds run, the tube triangles refused in its
    last round, the cover leaves left outside by the last cover run (-1 past
    the box tree's level limit, -2 past ``cover_budget``, -3 for a surface
    vertex outside ``domain``), the proof of ``reverse_distance`` (1 tube, 2
    cover; either within ``tolerance``) and the boxes the covers evaluated.
    ``carried`` (read-only
    bool, one per triangle) flags the triangles accepted from the carrier.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    distance: float
    reverse_distance: float
    counters: np.ndarray
    carried: np.ndarray


def zero_set_certify(
    vertices: object,
    triangles: object,
    value: IntervalBranchProgram,
    gradient: IntervalBoxProgram,
    tolerance: float,
    orientation: int,
    carrier_vertices: object,
    carrier_triangles: object,
    carrier_boxes: object,
    domain: object,
    edge_length: float,
    minimum_angle_degrees: float,
    /,
    *,
    cover_budget: int = 1 << 23,
) -> ZeroSetCertificate:
    """Certify a ``zero_set_remesh`` result against ``{f = 0}``, repairing it locally.

    A triangle is certified when interval forms of ``f`` against a certified
    lower bound of ``|grad f|`` bound its distance by ``tolerance``
    (subdividing where needed) and its normal is certified transversal to
    ``grad f`` with ``orientation`` (+1 or -1), or, when that proof fails,
    when it has the corner coordinates, in the same cyclic order, of a carrier
    triangle (``zero_set_remesh`` keeps the carrier's triangles around
    creases, where transversality is not decidable) proved by its witness
    box: ``carrier_boxes`` (one ``(2, 3)`` lower/upper box per carrier
    triangle) must contain the triangle's corners, be proved free of jumps
    by the branch-evidence events of ``value`` (``f`` lowered with them: the
    same program gives the corner signs and every other proof), pass the
    guards of ``value`` over the whole box, and have two
    corners where the interval enclosures of ``f`` have strictly opposite
    signs, so the box holds a zero of ``f``; the triangle is then accepted at
    the box diagonal, and a box failing a check accepts nothing. Every
    certified triangle is also nondegenerate with only legal exact contacts
    with nearby triangles. Refused triangles are repaired: the longest edge
    of each is split at its midpoint projected onto ``{f = 0}`` and only what
    changed is certified again, for at most four rounds. Once a repair is
    needed, every triangle decided in a round must also be proved within
    ``0.8 * tolerance``; one proved only within ``tolerance`` is repaired as
    well (not refused), so the zero set near repaired triangles leaves the
    reverse direction room. A surface that needed no repair but whose tube
    proof bounds the zero set beyond ``tolerance`` is repaired into that band
    once and both directions are decided again. Every enclosure of
    ``f`` or ``grad f`` that a triangle, tube or witness proof reads is over a
    box on which ``value``'s branch evidence reports ``f`` continuous (else
    that proof refuses), and transversality also requires ``f`` smooth there;
    ``gradient`` is still trusted to enclose ``grad f`` (its Clarke gradient
    at kinks) wherever its enclosure is finite.

    The zero set is then bounded against the surface over ``domain`` (a
    ``(2, 3)`` lower/upper box) through the native possible-zero cover of the
    domain, which holds every zero of ``f`` in it: each kept box is accepted
    once an outward bound of its distance to the surface is below a radius
    ``D``. Proof 1 (tube): along segments ``y +- w(y)`` through the surface
    (interpolated vertex normals of length ``edge_length``, adapted) ``f`` is
    proved strictly monotone with one zero and caps clear of the surface by
    ``rho``; the cover at ``D = rho`` puts every zero on such a segment, and
    ``reverse_distance`` is the smaller of the tube's and the cover's bound.
    Proof 2 (cover): when the tube refuses or a leaf is left outside ``rho``,
    the cover alone at ``D = tolerance``. Each cover run evaluates at most
    ``cover_budget`` boxes or is refused. A surface that is not a closed
    oriented 2-manifold raises ``ValueError``; a triangle left refused, or a
    zero set neither proof holds, raises ``MeshcoreError`` (``UNRESOLVED``)
    naming the refusals.
    """
    if orientation not in (-1, 1):
        raise ValueError("orientation must be 1 or -1.")
    controls = (tolerance, edge_length, minimum_angle_degrees)
    if any(not np.isfinite(value_) for value_ in controls) or not (
        tolerance > 0.0 and edge_length > 0.0 and 0.0 < minimum_angle_degrees < 60.0
    ):
        raise ValueError(
            "tolerance and edge_length must be positive, minimum_angle_degrees in (0, 60)."
        )
    if isinstance(cover_budget, bool) or not isinstance(cover_budget, int):
        raise TypeError("cover_budget must be an int.")
    if cover_budget < 1:
        raise ValueError("cover_budget must be positive.")
    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    faces = _native_integer_array(
        _index_array(triangles, "triangles"), "triangles", np.dtype(np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError("triangles must be a nonempty (N, 3) integer array.")
    carrier_points = np.ascontiguousarray(
        _points(carrier_vertices, "carrier_vertices", 3), dtype=np.float64
    )
    carrier_faces = _native_integer_array(
        _index_array(carrier_triangles, "carrier_triangles"),
        "carrier_triangles",
        np.dtype(np.int64),
    )
    if carrier_faces.ndim != 2 or carrier_faces.shape[1] != 3:
        raise ValueError("carrier_triangles must be an (N, 3) integer array.")
    boxes = np.ascontiguousarray(np.asarray(carrier_boxes, dtype=np.float64))
    if boxes.shape != (carrier_faces.shape[0], 2, 3):
        raise ValueError("carrier_boxes must hold one (2, 3) box per carrier triangle.")
    bounds = np.ascontiguousarray(np.asarray(domain, dtype=np.float64))
    if (
        bounds.shape != (2, 3)
        or not np.all(np.isfinite(bounds))
        or not np.all(bounds[0] < bounds[1])
    ):
        raise ValueError("domain must be a finite (2, 3) box with lower < upper.")
    value_view, value_arrays = _interval_box_program(value.program, 1, "value.program")
    gradient_view, gradient_arrays = _interval_box_program(gradient, 3, "gradient")
    events = np.ascontiguousarray(
        _native_integer_array(value.events, "value.events", np.dtype(np.int64))
    )
    if events.ndim != 2 or events.shape[1] != 6:
        raise ValueError("value.events must have shape (rows, 6).")
    handle = ctypes.c_void_p()
    distances = np.zeros((2,), dtype=np.float64)
    counters = np.zeros((10,), dtype=np.int64)
    request = _ZeroSetCertifyRequest(
        points.ctypes.data,
        points.shape[0],
        faces.ctypes.data,
        faces.shape[0],
        value_view,
        gradient_view,
        events.ctypes.data,
        events.shape[0],
        float(tolerance),
        int(orientation),
        carrier_points.ctypes.data,
        carrier_points.shape[0],
        carrier_faces.ctypes.data,
        carrier_faces.shape[0],
        boxes.ctypes.data,
        bounds.ctypes.data,
        float(edge_length),
        float(minimum_angle_degrees),
        int(cover_budget),
        ctypes.addressof(handle),
        distances.ctypes.data,
        counters.ctypes.data,
    )
    library = _load_library()
    status = library["phx_mc_zero_set_certify"](ctypes.byref(request))
    del value_arrays, gradient_arrays  # kept alive through the native call
    if status == MeshcoreStatus.UNRESOLVED:
        outside = int(counters[7])
        cover = (
            f"the zero-set cover exceeded its budget of {int(cover_budget)} boxes"
            if outside == -2
            else "the zero-set cover exceeded the box tree's level limit"
            if outside == -1
            else "a surface vertex lies outside the domain"
            if outside == -3
            else f"{outside} zero-set cover leaves left outside"
        )
        raise MeshcoreError(
            MeshcoreStatus.UNRESOLVED,
            f"zero_set_certify left triangles refused after {int(counters[5])} rounds "
            f"and {int(counters[4])} repair splits ({int(counters[0])} refusals for "
            f"transversality, {int(counters[1])} for distance, {int(counters[2])} for "
            f"embedding; {int(counters[3])} triangles accepted from the carrier; "
            f"{int(counters[6])} tube triangles refused, {cover}).",
        )
    _raise_for_call(status, "zero_set_certify")
    out_vertices, out_triangles, carried = _take_surface_result(
        library, handle, "zero_set_certify"
    )
    certified, reverse = float(distances[0]), float(distances[1])
    if (
        not np.isfinite(certified)
        or certified < 0.0
        or (int(counters[3]) == 0 and certified > tolerance)
        or int(counters[3]) != int(np.count_nonzero(carried))
        or not np.isfinite(reverse)
        or reverse < 0.0
        or int(counters[8]) not in (1, 2)
        or reverse > tolerance
        or (int(counters[8]) == 2 and not reverse < tolerance)
    ):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "zero_set_certify returned invalid distance evidence.",
        )
    counters.setflags(write=False)
    return ZeroSetCertificate(
        out_vertices, out_triangles, certified, reverse, counters, carried
    )


_MESH_SOURCE_CONTRACTS = {
    MeshcoreStatus.INVALID_INPUT: (
        "every surface must be a closed oriented 2-manifold with nondegenerate triangles."
    )
}


class MeshRemeshResult(NamedTuple):
    """A surface constructed from a triangle-mesh source (nothing proved).

    ``counters`` (read-only int64): splits, collapses, flips, relocations,
    triangles below the minimum angle, and triangles whose sampled distance to
    the source exceeds the tolerance.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    counters: np.ndarray


def mesh_remesh(
    vertices: object,
    triangles: object,
    tolerance: float,
    edge_length: float,
    minimum_angle_degrees: float,
    /,
) -> MeshRemeshResult:
    """Remesh a closed oriented triangle mesh with itself as the source.

    Construction only, proving nothing: as ``zero_set_remesh`` with the input
    mesh as the surface (vertices projected to their nearest source point,
    normals and principal curvature estimates interpolated from the source's
    vertices). A source rough at this tolerance (vertex noise) is first
    Taubin-smoothed at a radius of about ``edge_length / 2``, each vertex kept
    within ``tolerance / 2`` of the input, and construction follows that copy;
    certify against the input with ``mesh_certify``. A source that is not a
    closed oriented 2-manifold with nondegenerate triangles raises
    ``ValueError``.
    """
    points, faces = _surface_arrays(vertices, triangles, "vertices", "triangles")
    _check_remesh_controls(tolerance, edge_length, minimum_angle_degrees)
    handle = ctypes.c_void_p()
    counters = np.zeros((6,), dtype=np.int64)
    request = _MeshRemeshRequest(
        points.ctypes.data,
        points.shape[0],
        faces.ctypes.data,
        faces.shape[0],
        float(tolerance),
        float(edge_length),
        float(minimum_angle_degrees),
        ctypes.addressof(handle),
        counters.ctypes.data,
    )
    library = _load_library()
    _raise_for_call(
        library["phx_mc_mesh_remesh"](ctypes.byref(request)),
        "mesh_remesh",
        contracts=_MESH_SOURCE_CONTRACTS,
    )
    out_vertices, out_triangles, _ = _take_surface_result(library, handle, "mesh_remesh")
    counters.setflags(write=False)
    return MeshRemeshResult(out_vertices, out_triangles, counters)


def _surface_arrays(
    vertices: object, triangles: object, vertices_name: str, triangles_name: str, /
) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous float64 (V, 3) vertices and nonempty int64 (T, 3) triangles."""
    points = np.ascontiguousarray(_points(vertices, vertices_name, 3), dtype=np.float64)
    faces = _native_integer_array(
        _index_array(triangles, triangles_name), triangles_name, np.dtype(np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError(f"{triangles_name} must be a nonempty (N, 3) integer array.")
    return points, faces


def _check_remesh_controls(
    tolerance: float, edge_length: float, minimum_angle_degrees: float, /
) -> None:
    controls = (tolerance, edge_length, minimum_angle_degrees)
    if any(not np.isfinite(value_) for value_ in controls) or not (
        tolerance > 0.0 and edge_length > 0.0 and 0.0 < minimum_angle_degrees < 60.0
    ):
        raise ValueError(
            "tolerance and edge_length must be positive, minimum_angle_degrees in (0, 60)."
        )


class MeshCertificate(NamedTuple):
    """A surface certified against its source mesh in both directions.

    ``vertices`` and ``triangles`` are the certified surface: the input unless
    a refused triangle was repaired. ``distances`` (read-only float64) are the
    largest certified bound from the surface to the source and from the source
    to the surface, each within the tolerance. ``counters`` (read-only int64)
    are the certifications refused for distance and the triangles refused for
    embedding, the repair splits and the rounds run, all summed over every
    pass, the source triangles not proved within the tolerance (0 here), and
    the relocations restoring angles after repairs.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    distances: np.ndarray
    counters: np.ndarray


def mesh_certify(
    source_vertices: object,
    source_triangles: object,
    vertices: object,
    triangles: object,
    tolerance: float,
    edge_length: float,
    minimum_angle_degrees: float,
    /,
) -> MeshCertificate:
    """Certify a ``mesh_remesh`` result against its source mesh, repairing it locally.

    Every surface triangle gets an upper bound on the distance from each of
    its points to the source: the source triangles over it (reached across
    edges whose planar images along its normal meet its own) must cover it,
    proved by the winding of their boundary with exact orientation
    predicates, and the bound is the largest gap between the two surfaces
    over the same planar point, taken at the vertices of the overlaps (edge
    crossings within certified offsets, with rounding pads). Refused
    triangles are repaired (longest edge split at its nearest source point,
    flips, at most four rounds) with embedding checked exactly; then every
    source triangle is bounded the same way against the certified surface,
    along the surface's normals, and the surface triangles nearest a refused
    one are split. After any repair, angles are restored by flips and
    relocations and both directions are decided again, for at most three
    further passes. Sources that are not closed oriented 2-manifolds with
    nondegenerate triangles raise ``ValueError``; a refused triangle in
    either direction raises ``MeshcoreError`` (``UNRESOLVED``) naming the
    refusals.
    """
    source_points, source_faces = _surface_arrays(
        source_vertices, source_triangles, "source_vertices", "source_triangles"
    )
    points, faces = _surface_arrays(vertices, triangles, "vertices", "triangles")
    _check_remesh_controls(tolerance, edge_length, minimum_angle_degrees)
    handle = ctypes.c_void_p()
    distances = np.zeros((2,), dtype=np.float64)
    counters = np.zeros((6,), dtype=np.int64)
    request = _MeshCertifyRequest(
        source_points.ctypes.data,
        source_points.shape[0],
        source_faces.ctypes.data,
        source_faces.shape[0],
        points.ctypes.data,
        points.shape[0],
        faces.ctypes.data,
        faces.shape[0],
        float(tolerance),
        float(edge_length),
        float(minimum_angle_degrees),
        ctypes.addressof(handle),
        distances.ctypes.data,
        counters.ctypes.data,
    )
    library = _load_library()
    status = library["phx_mc_mesh_certify"](ctypes.byref(request))
    if status == MeshcoreStatus.UNRESOLVED:
        raise MeshcoreError(
            MeshcoreStatus.UNRESOLVED,
            f"mesh_certify left triangles refused after {int(counters[3])} rounds and "
            f"{int(counters[2])} repair splits ({int(counters[0])} refusals for distance, "
            f"{int(counters[1])} for embedding, {int(counters[4])} source triangles not "
            f"within {tolerance:g}; bounds {distances[0]:.3e} / {distances[1]:.3e}).",
        )
    _raise_for_call(status, "mesh_certify", contracts=_MESH_SOURCE_CONTRACTS)
    out_vertices, out_triangles, _ = _take_surface_result(library, handle, "mesh_certify")
    if not (
        np.all(np.isfinite(distances))
        and np.all(distances >= 0.0)
        and np.all(distances <= tolerance)
        and counters[4] == 0
    ):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "mesh_certify returned invalid distance evidence.",
        )
    distances.setflags(write=False)
    counters.setflags(write=False)
    return MeshCertificate(out_vertices, out_triangles, distances, counters)


class LevelSetSplitResult(NamedTuple):
    status: MeshcoreStatus
    points: np.ndarray
    cells: np.ndarray
    parents: np.ndarray
    sources: np.ndarray
    weights: np.ndarray
    deviations: np.ndarray | None
    failed_edge: int


def arrange_triangles(
    vertices: object,
    triangles: object,
    surfaces: object,
    pairs: object,
    /,
    *,
    classification_operands: int | None = None,
) -> NativeArrangement:
    """Arrange complete broad-phase triangle candidates with exact construction witnesses."""

    points = _points(vertices, "vertices", 3)
    faces = _native_integer_array(triangles, "triangles", np.dtype(np.int64))
    owners = _native_integer_array(surfaces, "surfaces", np.dtype(np.int32))
    candidates = _native_integer_array(pairs, "pairs", np.dtype(np.int64))
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or owners.shape != (faces.shape[0],)
        or candidates.ndim != 2
        or candidates.shape[1] != 2
        or np.any(faces < 0)
        or np.any(faces >= points.shape[0])
        or np.any(candidates < 0)
        or np.any(candidates >= faces.shape[0])
    ):
        raise ValueError("triangle, surface, and pair arrays are misaligned.")
    if classification_operands is not None and (
        isinstance(classification_operands, bool)
        or not isinstance(classification_operands, (int, np.integer))
        or classification_operands <= 0
        or classification_operands > np.iinfo(np.int64).max
    ):
        raise ValueError("classification_operands must be a positive int64 count.")
    library = _load_library()
    handle = ctypes.c_void_p()
    failed_face = np.full((1,), -1, dtype=np.int64)
    status = MeshcoreStatus(
        library["phx_mc_arrange_triangles"](
            points.shape[0],
            points.ctypes.data,
            faces.shape[0],
            faces.ctypes.data,
            owners.ctypes.data,
            candidates.shape[0],
            candidates.ctypes.data,
            failed_face.ctypes.data,
            ctypes.addressof(handle),
        )
    )
    if not handle.value:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "arrange_triangles: missing result"
        )
    try:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        sizes = np.empty((5,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_arrangement_sizes"](handle, sizes.ctypes.data),
            "arrangement_sizes",
        )
        if np.any(sizes < 0):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "negative arrangement size"
            )
        vertex_count, fragment_count, edge_count, coplanar_count, location_count = sizes
        result = NativeArrangement(
            np.empty((vertex_count, 3), dtype=np.float64),
            np.empty((vertex_count,), dtype=np.float64),
            np.empty((vertex_count,), dtype=np.int8),
            np.empty((vertex_count,), dtype=np.int64),
            np.empty((fragment_count, 3), dtype=np.int64),
            np.empty((fragment_count,), dtype=np.int64),
            np.empty((edge_count, 2), dtype=np.int64),
            np.empty((coplanar_count, 3), dtype=np.int64),
            np.empty((location_count, 3), dtype=np.int64),
            None,
        )
        _raise_for_call(
            library["phx_mc_arrangement_export"](
                handle,
                vertex_count,
                fragment_count,
                edge_count,
                coplanar_count,
                location_count,
                result.vertices.ctypes.data,
                result.bounds.ctypes.data,
                result.constructions.ctypes.data,
                result.origins.ctypes.data,
                result.fragments.ctypes.data,
                result.fragment_faces.ctypes.data,
                result.contact_edges.ctypes.data,
                result.coplanar.ctypes.data,
                result.locations.ctypes.data,
            ),
            "arrangement_export",
        )
        if classification_operands is None:
            return result
        failed_face[0] = -1
        classification_status = MeshcoreStatus(
            library["phx_mc_arrangement_classify"](
                handle, classification_operands, failed_face.ctypes.data
            )
        )
        match classification_status:
            case MeshcoreStatus.UNRESOLVED:
                classification = ArrangementClassification(
                    classification_status,
                    np.empty((0,), dtype=np.int64),
                    np.empty((0, classification_operands), dtype=np.int32),
                )
            case MeshcoreStatus.OK:
                classification_sizes = np.empty((2,), dtype=np.int64)
                _raise_for_call(
                    library["phx_mc_arrangement_classification_sizes"](
                        handle, classification_sizes.ctypes.data
                    ),
                    "arrangement_classification_sizes",
                )
                components, operands = classification_sizes
                if components < 0 or operands != classification_operands:
                    raise MeshcoreError(
                        MeshcoreStatus.INTERNAL_ERROR,
                        "arrangement classification reported invalid sizes",
                    )
                fragment_components = np.empty((fragment_count,), dtype=np.int64)
                component_windings = np.empty((components, operands), dtype=np.int32)
                _raise_for_call(
                    library["phx_mc_arrangement_export_classification"](
                        handle,
                        fragment_count,
                        components,
                        operands,
                        fragment_components.ctypes.data,
                        component_windings.ctypes.data,
                    ),
                    "arrangement_export_classification",
                )
                classification = ArrangementClassification(
                    classification_status, fragment_components, component_windings
                )
            case _:
                raise ArrangementFailure(classification_status, int(failed_face[0]))
        return result._replace(classification=classification)
    finally:
        library["phx_mc_arrangement_free"](handle)


class SolidWindingCode(IntEnum):
    """Native solid extraction winding rule selector."""

    NONZERO = 0
    POSITIVE = 1
    EVEN_ODD = 2
    GENERALIZED_HALF = 3


class NativeSolidExtraction(NamedTuple):
    """Watertight or audited solid boundary extracted from a single-soup arrangement."""

    vertices: np.ndarray
    triangles: np.ndarray
    fragment_count: int
    patch_count: int
    cell_count: int
    canceled_coplanar_fragments: int
    boundary_edge_count: int
    nonmanifold_edge_count: int
    nonmanifold_vertex_count: int
    split_pinch_vertices: int
    used_generalized_winding: bool
    closed: bool


class NativeSurfaceClean(NamedTuple):
    """Output surface and evidence from native welding, T-junction split, and cleanup."""

    vertices: np.ndarray
    triangles: np.ndarray
    welded_vertices: int
    t_junction_splits: int
    collapsed_edges: int
    flipped_caps: int
    dropped_degenerate_faces: int
    dropped_duplicate_faces: int
    rejected_fold_welds: int
    max_vertex_displacement: float


class NativeHoleFill(NamedTuple):
    """Output surface and evidence from Liepa DP hole filling and embedding check."""

    vertices: np.ndarray
    triangles: np.ndarray
    filled_hole_count: int
    skipped_large_holes: int
    added_cap_triangles: int
    colliding_cap_triangles: int
    remaining_boundary_edges: int
    filled_hole_area: float


class NativeSurfaceOrient(NamedTuple):
    """Output surface and evidence from shell orientation and debris pruning."""

    vertices: np.ndarray
    triangles: np.ndarray
    component_count: int
    flipped_face_count: int
    cavity_component_count: int
    pruned_component_count: int
    pruned_face_count: int


class NativeSurfaceClosure(NamedTuple):
    """Exact native topological closure and signed-volume audit of a triangle surface."""

    triangle_count: int
    component_count: int
    boundary_edges: int
    nonmanifold_edges: int
    nonmanifold_vertices: int
    signed_volume: float


class NativeSoupStageResult(NamedTuple):
    """Single-pass self-arrangement result, optionally with immediate solid extraction."""

    vertices: np.ndarray
    triangles: np.ndarray
    fragment_count: int
    boundary_edge_count: int
    extracted_solid: bool
    solid_extraction: NativeSolidExtraction | None


def arrange_soup(
    vertices: object,
    triangles: object,
    /,
    *,
    pairs: object | None = None,
) -> NativeArrangement:
    """Arrange one potentially self-intersecting triangle soup over implicit points."""

    points = _points(vertices, "vertices", 3)
    faces = _native_integer_array(triangles, "triangles", np.dtype(np.int64))
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or np.any(faces < 0)
        or np.any(faces >= points.shape[0])
    ):
        raise ValueError("triangle array is misaligned with vertices.")
    pair_count = 0
    pair_ptr = 0
    candidates: np.ndarray | None = None
    if pairs is not None:
        candidates = _native_integer_array(pairs, "pairs", np.dtype(np.int64))
        if (
            candidates.ndim != 2
            or candidates.shape[1] != 2
            or np.any(candidates < 0)
            or np.any(candidates >= faces.shape[0])
        ):
            raise ValueError("candidate pair array is misaligned with triangles.")
        pair_count = candidates.shape[0]
        pair_ptr = candidates.ctypes.data if pair_count > 0 else 0
    library = _load_library()
    handle = ctypes.c_void_p()
    failed_face = np.full((1,), -1, dtype=np.int64)
    status = MeshcoreStatus(
        library["phx_mc_arrange_soup"](
            points.shape[0],
            points.ctypes.data,
            faces.shape[0],
            faces.ctypes.data,
            pair_count,
            pair_ptr,
            failed_face.ctypes.data,
            ctypes.addressof(handle),
        )
    )
    if not handle.value:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        raise MeshcoreError(MeshcoreStatus.INTERNAL_ERROR, "arrange_soup: missing result")
    try:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        sizes = np.empty((5,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_arrangement_sizes"](handle, sizes.ctypes.data),
            "arrangement_sizes",
        )
        vertex_count, fragment_count, edge_count, coplanar_count, location_count = sizes
        result = NativeArrangement(
            np.empty((vertex_count, 3), dtype=np.float64),
            np.empty((vertex_count,), dtype=np.float64),
            np.empty((vertex_count,), dtype=np.int8),
            np.empty((vertex_count,), dtype=np.int64),
            np.empty((fragment_count, 3), dtype=np.int64),
            np.empty((fragment_count,), dtype=np.int64),
            np.empty((edge_count, 2), dtype=np.int64),
            np.empty((coplanar_count, 3), dtype=np.int64),
            np.empty((location_count, 3), dtype=np.int64),
            None,
        )
        _raise_for_call(
            library["phx_mc_arrangement_export"](
                handle,
                vertex_count,
                fragment_count,
                edge_count,
                coplanar_count,
                location_count,
                result.vertices.ctypes.data,
                result.bounds.ctypes.data,
                result.constructions.ctypes.data,
                result.origins.ctypes.data,
                result.fragments.ctypes.data,
                result.fragment_faces.ctypes.data,
                result.contact_edges.ctypes.data,
                result.coplanar.ctypes.data,
                result.locations.ctypes.data,
            ),
            "arrangement_export",
        )
        return result
    finally:
        library["phx_mc_arrangement_free"](handle)


def arrange_soup_extract_solid(
    vertices: object,
    triangles: object,
    /,
    *,
    winding_rule: SolidWindingCode = SolidWindingCode.NONZERO,
    split_nonmanifold_pinches: bool = False,
    pairs: object | None = None,
) -> NativeSolidExtraction:
    """Self-arrange a single triangle soup and extract its solid boundary in one pass."""

    points = _points(vertices, "vertices", 3)
    faces = _native_integer_array(triangles, "triangles", np.dtype(np.int64))
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or np.any(faces < 0)
        or np.any(faces >= points.shape[0])
    ):
        raise ValueError("triangle array is misaligned with vertices.")
    pair_count = 0
    pair_ptr = 0
    if pairs is not None:
        candidates = _native_integer_array(pairs, "pairs", np.dtype(np.int64))
        if (
            candidates.ndim != 2
            or candidates.shape[1] != 2
            or np.any(candidates < 0)
            or np.any(candidates >= faces.shape[0])
        ):
            raise ValueError("candidate pair array is misaligned with triangles.")
        pair_count = candidates.shape[0]
        pair_ptr = candidates.ctypes.data if pair_count > 0 else 0
    library = _load_library()
    arr_handle = ctypes.c_void_p()
    failed_face = np.full((1,), -1, dtype=np.int64)
    status = MeshcoreStatus(
        library["phx_mc_arrange_soup"](
            points.shape[0],
            points.ctypes.data,
            faces.shape[0],
            faces.ctypes.data,
            pair_count,
            pair_ptr,
            failed_face.ctypes.data,
            ctypes.addressof(arr_handle),
        )
    )
    if not arr_handle.value:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "arrange_soup_extract_solid: missing arrangement",
        )
    try:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        sizes = np.empty((5,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_arrangement_sizes"](arr_handle, sizes.ctypes.data),
            "arrangement_sizes",
        )
        fragment_count = int(sizes[1])
        report = _SolidExtractionReport()
        surface_handle = ctypes.c_void_p()
        _raise_for_call(
            library["phx_mc_arrangement_extract_solid"](
                arr_handle,
                int(winding_rule),
                1 if split_nonmanifold_pinches else 0,
                ctypes.byref(report),
                ctypes.addressof(surface_handle),
            ),
            "arrangement_extract_solid",
        )
        out_vertices, out_triangles, _ = _take_surface_result(
            library, surface_handle, "arrangement_extract_solid"
        )
        return NativeSolidExtraction(
            vertices=out_vertices,
            triangles=out_triangles,
            fragment_count=fragment_count,
            patch_count=int(report.patch_count),
            cell_count=int(report.cell_count),
            canceled_coplanar_fragments=int(report.canceled_coplanar_fragments),
            boundary_edge_count=int(report.boundary_edge_count),
            nonmanifold_edge_count=int(report.nonmanifold_edge_count),
            nonmanifold_vertex_count=int(report.nonmanifold_vertex_count),
            split_pinch_vertices=int(report.split_pinch_vertices),
            used_generalized_winding=bool(report.used_generalized_winding),
            closed=bool(report.closed),
        )
    finally:
        library["phx_mc_arrangement_free"](arr_handle)


def surface_weld_and_clean(
    vertices: object,
    triangles: object,
    /,
    *,
    weld_tolerance: float = 0.0,
    t_junction_tolerance: float = 0.0,
    min_edge_length: float = 0.0,
    min_triangle_area: float = 0.0,
    drop_degenerate: bool = False,
    preserve_embedding: bool = True,
) -> NativeSurfaceClean:
    """Weld close vertices with bounded drift, split T-junctions, and clean slivers."""

    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    faces = _native_integer_array(
        _index_array(triangles, "triangles"), "triangles", np.dtype(np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must be an (N, 3) integer array.")
    request = _SurfaceCleanRequest(
        points.ctypes.data if points.shape[0] > 0 else 0,
        points.shape[0],
        faces.ctypes.data if faces.shape[0] > 0 else 0,
        faces.shape[0],
        float(weld_tolerance),
        float(t_junction_tolerance),
        float(min_edge_length),
        float(min_triangle_area),
        1 if drop_degenerate else 0,
        1 if preserve_embedding else 0,
    )
    report = _SurfaceCleanReport()
    handle = ctypes.c_void_p()
    library = _load_library()
    _raise_for_call(
        library["phx_mc_surface_weld_and_clean"](
            ctypes.byref(request), ctypes.byref(report), ctypes.addressof(handle)
        ),
        "surface_weld_and_clean",
    )
    out_vertices, out_triangles, _ = _take_surface_result(
        library, handle, "surface_weld_and_clean"
    )
    return NativeSurfaceClean(
        vertices=out_vertices,
        triangles=out_triangles,
        welded_vertices=int(report.welded_vertices),
        t_junction_splits=int(report.t_junction_splits),
        collapsed_edges=int(report.collapsed_edges),
        flipped_caps=int(report.flipped_caps),
        dropped_degenerate_faces=int(report.dropped_degenerate_faces),
        dropped_duplicate_faces=int(report.dropped_duplicate_faces),
        rejected_fold_welds=int(report.rejected_fold_welds),
        max_vertex_displacement=float(report.max_vertex_displacement),
    )


def surface_fill_holes(
    vertices: object,
    triangles: object,
    /,
    *,
    max_hole_edges: int = 0,
    max_hole_diameter: float = 0.0,
    fair_caps: bool = False,
    refine_caps: bool = False,
    check_embedding: bool = True,
) -> NativeHoleFill:
    """Fill eligible boundary loops via Liepa min-dihedral DP and verify cap contacts."""

    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    faces = _native_integer_array(
        _index_array(triangles, "triangles"), "triangles", np.dtype(np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must be an (N, 3) integer array.")
    request = _SurfaceHoleFillRequest(
        points.ctypes.data if points.shape[0] > 0 else 0,
        points.shape[0],
        faces.ctypes.data if faces.shape[0] > 0 else 0,
        faces.shape[0],
        int(max_hole_edges),
        float(max_hole_diameter),
        1 if fair_caps else 0,
        1 if refine_caps else 0,
        1 if check_embedding else 0,
    )
    report = _SurfaceHoleFillReport()
    handle = ctypes.c_void_p()
    library = _load_library()
    _raise_for_call(
        library["phx_mc_surface_fill_holes"](
            ctypes.byref(request), ctypes.byref(report), ctypes.addressof(handle)
        ),
        "surface_fill_holes",
    )
    out_vertices, out_triangles, _ = _take_surface_result(
        library, handle, "surface_fill_holes"
    )
    return NativeHoleFill(
        vertices=out_vertices,
        triangles=out_triangles,
        filled_hole_count=int(report.filled_hole_count),
        skipped_large_holes=int(report.skipped_large_holes),
        added_cap_triangles=int(report.added_cap_triangles),
        colliding_cap_triangles=int(report.colliding_cap_triangles),
        remaining_boundary_edges=int(report.remaining_boundary_edges),
        filled_hole_area=float(report.filled_hole_area),
    )


def surface_orient_and_prune(
    vertices: object,
    triangles: object,
    /,
    *,
    orient_shells: bool = True,
    prune_small: bool = False,
    min_component_faces: int = 0,
    min_component_area_fraction: float = 0.0,
    min_component_volume_fraction: float = 0.0,
) -> NativeSurfaceOrient:
    """Orient shells with nested-cavity/generalized-winding rules and prune debris."""

    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    faces = _native_integer_array(
        _index_array(triangles, "triangles"), "triangles", np.dtype(np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must be an (N, 3) integer array.")
    request = _SurfaceOrientRequest(
        points.ctypes.data if points.shape[0] > 0 else 0,
        points.shape[0],
        faces.ctypes.data if faces.shape[0] > 0 else 0,
        faces.shape[0],
        1 if orient_shells else 0,
        1 if prune_small else 0,
        int(min_component_faces),
        float(min_component_area_fraction),
        float(min_component_volume_fraction),
    )
    report = _SurfaceOrientReport()
    handle = ctypes.c_void_p()
    library = _load_library()
    _raise_for_call(
        library["phx_mc_surface_orient_and_prune"](
            ctypes.byref(request), ctypes.byref(report), ctypes.addressof(handle)
        ),
        "surface_orient_and_prune",
    )
    out_vertices, out_triangles, _ = _take_surface_result(
        library, handle, "surface_orient_and_prune"
    )
    return NativeSurfaceOrient(
        vertices=out_vertices,
        triangles=out_triangles,
        component_count=int(report.component_count),
        flipped_face_count=int(report.flipped_face_count),
        cavity_component_count=int(report.cavity_component_count),
        pruned_component_count=int(report.pruned_component_count),
        pruned_face_count=int(report.pruned_face_count),
    )


def arrange_soup_or_extract_solid(
    vertices: object,
    triangles: object,
    /,
    *,
    extract_if_closed: bool,
    winding_rule: SolidWindingCode = SolidWindingCode.NONZERO,
    split_nonmanifold_pinches: bool = False,
    pairs: object | None = None,
) -> NativeSoupStageResult:
    """Self-arrange once and extract the solid directly on the same handle if closed."""

    points = _points(vertices, "vertices", 3)
    faces = _native_integer_array(triangles, "triangles", np.dtype(np.int64))
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or np.any(faces < 0)
        or np.any(faces >= points.shape[0])
    ):
        raise ValueError("triangle array is misaligned with vertices.")
    pair_count = 0
    pair_ptr = 0
    candidates: np.ndarray | None = None
    if pairs is not None:
        candidates = _native_integer_array(pairs, "pairs", np.dtype(np.int64))
        if (
            candidates.ndim != 2
            or candidates.shape[1] != 2
            or np.any(candidates < 0)
            or np.any(candidates >= faces.shape[0])
        ):
            raise ValueError("candidate pair array is misaligned with triangles.")
        pair_count = candidates.shape[0]
        pair_ptr = candidates.ctypes.data if pair_count > 0 else 0
    library = _load_library()
    arr_handle = ctypes.c_void_p()
    failed_face = np.full((1,), -1, dtype=np.int64)
    status = MeshcoreStatus(
        library["phx_mc_arrange_soup"](
            points.shape[0],
            points.ctypes.data,
            faces.shape[0],
            faces.ctypes.data,
            pair_count,
            pair_ptr,
            failed_face.ctypes.data,
            ctypes.addressof(arr_handle),
        )
    )
    if not arr_handle.value:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "arrange_soup_or_extract_solid: missing arrangement",
        )
    try:
        if status != MeshcoreStatus.OK:
            raise ArrangementFailure(status, int(failed_face[0]))
        sizes = np.empty((5,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_arrangement_sizes"](arr_handle, sizes.ctypes.data),
            "arrangement_sizes",
        )
        vertex_count, fragment_count, edge_count, coplanar_count, location_count = sizes
        open_edges = np.empty((1,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_arrangement_boundary_edge_count"](
                arr_handle, open_edges.ctypes.data
            ),
            "arrangement_boundary_edge_count",
        )
        boundary_count = int(open_edges[0])
        if extract_if_closed and boundary_count == 0:
            report = _SolidExtractionReport()
            surface_handle = ctypes.c_void_p()
            _raise_for_call(
                library["phx_mc_arrangement_extract_solid"](
                    arr_handle,
                    int(winding_rule),
                    1 if split_nonmanifold_pinches else 0,
                    ctypes.byref(report),
                    ctypes.addressof(surface_handle),
                ),
                "arrangement_extract_solid",
            )
            out_vertices, out_triangles, _ = _take_surface_result(
                library, surface_handle, "arrangement_extract_solid"
            )
            extraction = NativeSolidExtraction(
                vertices=out_vertices,
                triangles=out_triangles,
                fragment_count=int(fragment_count),
                patch_count=int(report.patch_count),
                cell_count=int(report.cell_count),
                canceled_coplanar_fragments=int(report.canceled_coplanar_fragments),
                boundary_edge_count=int(report.boundary_edge_count),
                nonmanifold_edge_count=int(report.nonmanifold_edge_count),
                nonmanifold_vertex_count=int(report.nonmanifold_vertex_count),
                split_pinch_vertices=int(report.split_pinch_vertices),
                used_generalized_winding=bool(report.used_generalized_winding),
                closed=bool(report.closed),
            )
            return NativeSoupStageResult(
                vertices=out_vertices,
                triangles=out_triangles,
                fragment_count=int(fragment_count),
                boundary_edge_count=0,
                extracted_solid=True,
                solid_extraction=extraction,
            )
        out_vertices = np.empty((vertex_count, 3), dtype=np.float64)
        bounds = np.empty((vertex_count,), dtype=np.float64)
        constructions = np.empty((vertex_count,), dtype=np.int8)
        origins = np.empty((vertex_count,), dtype=np.int64)
        fragments = np.empty((fragment_count, 3), dtype=np.int64)
        fragment_faces = np.empty((fragment_count,), dtype=np.int64)
        contact_edges = np.empty((edge_count, 2), dtype=np.int64)
        coplanar = np.empty((coplanar_count, 3), dtype=np.int64)
        locations = np.empty((location_count, 3), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_arrangement_export"](
                arr_handle,
                vertex_count,
                fragment_count,
                edge_count,
                coplanar_count,
                location_count,
                out_vertices.ctypes.data,
                bounds.ctypes.data,
                constructions.ctypes.data,
                origins.ctypes.data,
                fragments.ctypes.data,
                fragment_faces.ctypes.data,
                contact_edges.ctypes.data,
                coplanar.ctypes.data,
                locations.ctypes.data,
            ),
            "arrangement_export",
        )
        return NativeSoupStageResult(
            vertices=out_vertices,
            triangles=fragments,
            fragment_count=int(fragment_count),
            boundary_edge_count=boundary_count,
            extracted_solid=False,
            solid_extraction=None,
        )
    finally:
        library["phx_mc_arrangement_free"](arr_handle)


def surface_closure_audit(
    vertices: object,
    triangles: object,
    /,
) -> NativeSurfaceClosure:
    """Compute exact topological closure, manifoldness, components, and signed volume."""

    points = np.ascontiguousarray(_points(vertices, "vertices", 3), dtype=np.float64)
    faces = _native_integer_array(
        _index_array(triangles, "triangles"), "triangles", np.dtype(np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must be an (N, 3) integer array.")
    report = _SurfaceClosureReport()
    library = _load_library()
    _raise_for_call(
        library["phx_mc_surface_closure_audit"](
            points.shape[0],
            points.ctypes.data if points.shape[0] > 0 else 0,
            faces.shape[0],
            faces.ctypes.data if faces.shape[0] > 0 else 0,
            ctypes.byref(report),
        ),
        "surface_closure_audit",
    )
    return NativeSurfaceClosure(
        triangle_count=int(report.triangle_count),
        component_count=int(report.component_count),
        boundary_edges=int(report.boundary_edges),
        nonmanifold_edges=int(report.nonmanifold_edges),
        nonmanifold_vertices=int(report.nonmanifold_vertices),
        signed_volume=float(report.signed_volume),
    )


register_signatures(
    {
        "phx_mc_verify_surface_embedding": (_I32, (_I64, _P, _I64, _P, _I64, _P, _P)),
        "phx_mc_verify_chart_partition": (
            _I32,
            (_I64, _I64, _P, _P, _I64, _P, _P, _I64, _I64, _P, _P, _P, _P, _I64, _P, _P),
        ),
        "phx_mc_arrange_triangles": (_I32, (_I64, _P, _I64, _P, _P, _I64, _P, _P, _P)),
        "phx_mc_arrangement_sizes": (_I32, (_P, _P)),
        "phx_mc_arrangement_export": (
            _I32,
            (_P, _I64, _I64, _I64, _I64, _I64, *(_P,) * 9),
        ),
        "phx_mc_arrangement_classify": (_I32, (_P, _I64, _P)),
        "phx_mc_arrangement_classification_sizes": (_I32, (_P, _P)),
        "phx_mc_arrangement_export_classification": (
            _I32,
            (_P, _I64, _I64, _I64, _P, _P),
        ),
        "phx_mc_arrangement_free": (None, (_P,)),
        "phx_mc_arrange_soup": (_I32, (_I64, _P, _I64, _P, _I64, _P, _P, _P)),
        "phx_mc_arrangement_extract_solid": (
            _I32,
            (_P, _I32, _I32, ctypes.POINTER(_SolidExtractionReport), _P),
        ),
        "phx_mc_arrangement_boundary_edge_count": (_I32, (_P, _P)),
        "phx_mc_surface_weld_and_clean": (
            _I32,
            (
                ctypes.POINTER(_SurfaceCleanRequest),
                ctypes.POINTER(_SurfaceCleanReport),
                _P,
            ),
        ),
        "phx_mc_surface_fill_holes": (
            _I32,
            (
                ctypes.POINTER(_SurfaceHoleFillRequest),
                ctypes.POINTER(_SurfaceHoleFillReport),
                _P,
            ),
        ),
        "phx_mc_surface_orient_and_prune": (
            _I32,
            (
                ctypes.POINTER(_SurfaceOrientRequest),
                ctypes.POINTER(_SurfaceOrientReport),
                _P,
            ),
        ),
        "phx_mc_surface_closure_audit": (
            _I32,
            (_I64, _P, _I64, _P, ctypes.POINTER(_SurfaceClosureReport)),
        ),
        "phx_mc_surface_reconnect": (
            _I32,
            (ctypes.POINTER(_SurfaceReconnectRequest),),
        ),
        "phx_mc_surface_envelope_create": (
            _I32,
            (ctypes.POINTER(_SurfaceEnvelopeCreateRequest),),
        ),
        "phx_mc_surface_envelope_sizes": (_I32, (_P, _P)),
        "phx_mc_surface_envelope_arrays": (
            _I32,
            (_P, _I64, _I64, _I64, _I64, _P, _P, _P, _P),
        ),
        "phx_mc_surface_envelope_free": (None, (_P,)),
        "phx_mc_surface_envelope_remesh": (_I32, (_P, _P, _P)),
        "phx_mc_zero_set_remesh": (_I32, (ctypes.POINTER(_ZeroSetRemeshRequest),)),
        "phx_mc_zero_set_remesh_i32": (_I32, (ctypes.POINTER(_ZeroSetRemeshRequest),)),
        "phx_mc_zero_set_certify": (_I32, (ctypes.POINTER(_ZeroSetCertifyRequest),)),
        "phx_mc_mesh_remesh": (_I32, (ctypes.POINTER(_MeshRemeshRequest),)),
        "phx_mc_mesh_certify": (_I32, (ctypes.POINTER(_MeshCertifyRequest),)),
        "phx_mc_surface_result_sizes": (_I32, (_P, _P)),
        "phx_mc_surface_result_arrays": (_I32, (_P, _I64, _I64, _P, _P)),
        "phx_mc_surface_result_carried": (_I32, (_P, _I64, _P)),
        "phx_mc_surface_result_free": (None, (_P,)),
        "phx_mc_level_set_split_3d": (_I32, (ctypes.POINTER(_LevelSetSplit3DRequest),)),
    }
)
