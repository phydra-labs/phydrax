#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""3D PLC source preparation, protection, and tetrahedral recovery bindings."""

from __future__ import annotations

import ctypes
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from .._validation import finite_real_scalar
from ._periodic import _periodic_float_bank
from ._runtime import (
    _F64,
    _I32,
    _I64,
    _load_library,
    _native_integer_array,
    _P,
    _points,
    _raise_for_call,
    _real_array,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
    register_signatures,
)


class PlcBoundaryPolicy(IntEnum):
    FIXED = 0
    CONFORMING = 1


class PlcFailureReason(IntEnum):
    NONE = 0
    DUPLICATE_POINT = 1
    INVALID_POLYGON = 2
    INVALID_FACET = 3
    INTERSECTING = 4
    OPEN_BOUNDARY = 5
    INCONSISTENT_REGIONS = 6
    REGION_LEAK = 7
    FIXED_SEGMENT = 8
    FIXED_FACET = 9
    NONREPRESENTABLE = 10
    INVALID_SEED = 14
    OUTSIDE_DOMAIN = 15
    SOURCE_DEVIATION = 17
    STEINER_SUPPRESSION = 18


class PlcEntityKind(IntEnum):
    NONE = 0
    POINT = 1
    POLYGON = 2
    FACET = 3
    EDGE = 4
    REGION = 5
    SEED = 6


class PlcSourceFailure(MeshcoreError):
    """Structured source-preparation refusal with original PLC entities.

    ``suppression_search`` carries the Steiner-suppression evidence up to the
    refusal (for a suppression refusal: the exhausted merged regions).
    """

    def __init__(
        self,
        status: MeshcoreStatus,
        reason: PlcFailureReason,
        first_kind: PlcEntityKind,
        first: int,
        second_kind: PlcEntityKind,
        second: int,
        certified_deviation: float,
        declared_bound: float,
        /,
        *,
        suppression_search: "PlcSuppressionSearch | None" = None,
    ) -> None:
        super().__init__(
            status,
            f"PLC source preparation failed ({reason.name}; "
            f"first={first_kind.name}:{first}; second={second_kind.name}:{second})",
        )
        self.reason = reason
        self.first_kind = first_kind
        self.first = first
        self.second_kind = second_kind
        self.second = second
        self.certified_deviation = certified_deviation
        self.declared_bound = declared_bound
        self.suppression_search = suppression_search


class _Plc3DPrepareSourceRequest(ctypes.Structure):
    _fields_ = (
        ("point_count", _I64),
        ("points", _P),
        ("polygon_count", _I64),
        ("polygon_vertex_count", _I64),
        ("polygon_offsets", _P),
        ("polygon_vertices", _P),
        ("polygon_facets", _P),
        ("facet_count", _I64),
        ("facet_regions", _P),
        ("segment_count", _I64),
        ("segments", _P),
        ("seed_count", _I64),
        ("seeds", _P),
        ("seed_regions", _P),
        ("boundary_policy", _I32),
        ("facet_tolerances", _P),
        ("segment_tolerances", _P),
        ("facet_planes", _P),
        ("facet_plane_tolerances", _P),
        ("search_node_budget", _I64),
        ("search_byte_budget", _I64),
        ("result", _P),
    )


class PlcSuppressionSearch(NamedTuple):
    """Evidence of the exhaustive Steiner-free suppression search.

    The search runs only for wedges that no polynomial fill handles:
    wedges searched and filled, states expanded in total and at most per
    wedge, and the largest searched wedge in cells. Wedges with no fill of
    their own are merged with neighboring cells layer by layer: wedges
    filled that way and the most layers one needed, and wedges whose
    constraint-delimited region was exhausted without a fill with the
    largest such region in cells. Then the gift-wrapped constrained
    Delaunay fills: how many ran and the cells they laid in total and at
    most in one fill (one step per cell), a deterministic work measure.
    Then the declared ``PlcSearchBudget``, the most counted bytes one search
    held and its deepest state (cells placed), and whether a search went over
    the budget with the states, bytes and depth of the first such search when
    it stopped. An over-budget search is inconclusive: the recovery goes on
    to relocation by peeling and refuses ``STEINER_SUPPRESSION`` only if that
    fails too. Last, the inconclusive searches, the points removed by
    relocation by peeling, and those of them after an inconclusive search
    (``PlcSuppressionRoute`` rows give each such point).
    """

    searches: int
    fills: int
    nodes: int
    max_nodes: int
    max_wedge_cells: int
    merges: int
    max_merge_layers: int
    exhausted: int
    max_exhausted_cells: int
    wraps: int
    wrap_cells: int
    max_wrap_cells: int
    node_budget: int
    byte_budget: int
    max_bytes: int
    max_depth: int
    exceeded: int
    exceeded_nodes: int
    exceeded_bytes: int
    exceeded_depth: int
    inconclusive: int
    peeled: int
    peeled_after_inconclusive: int


class PlcSuppressionRouteKind(IntEnum):
    SEARCH = 1
    PEEL = 2
    PEEL_AFTER_INCONCLUSIVE = 3


class PlcSuppressionRoute(NamedTuple):
    """Route that removed one suppressed split point, one row per wedge.

    Recorded for the exhaustive search and for relocation by peeling, in
    removal order: the point (work id, as refusals name it), its witness
    stratum and carrier entity, the route, and the search's states, bytes and
    depth (the filling search; the point's first inconclusive search before
    peeling; zeros for peeling without one). A deterministic function of the
    declared inputs, the search budget included.
    """

    point: int
    stratum: int
    entity: int
    route: PlcSuppressionRouteKind
    states: int
    bytes: int
    depth: int


class PlcSearchBudget(NamedTuple):
    """Declared resource budget of the exhaustive suppression search.

    Deciding whether a cavity has a Steiner-free fill is NP-complete, so the
    search has no structural bound. ``nodes`` bounds the states the searches
    of one recovery expand in total, ``bytes`` the counted bytes one search
    holds (40 per expanded state in chunks of 4096, 4 per memo table slot,
    64 per ranked open side plus 4 per apex; the same on every platform).
    An over-budget search is inconclusive (``PlcSuppressionSearch``): recovery
    goes on to relocation by peeling. It is a plan
    input, never derived from host memory; ``PLC_SEARCH_BUDGET`` is the
    documented default (the native ``PHX_MC_PLC3D_SEARCH_*_DEFAULT``).
    """

    nodes: int
    bytes: int


PLC_SEARCH_BUDGET = PlcSearchBudget(nodes=1 << 24, bytes=1 << 30)


class PlcSourceData(NamedTuple):
    """PLC result; nonempty witnesses index raw carrier rows, not source banks.

    Stratum 1 entities index ``plc_edges``; stratum 2 entities index
    ``input_triangles``. Stratum 0 uses entity ``-1``.
    """

    status: MeshcoreStatus
    points: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_regions: np.ndarray
    faces: np.ndarray
    face_sources: np.ndarray
    face_orientations: np.ndarray
    segments: np.ndarray
    segment_sources: np.ndarray
    protection: np.ndarray
    vertex_dimensions: np.ndarray
    plc_edges: np.ndarray
    input_triangles: np.ndarray
    input_polygons: np.ndarray
    source_strata: np.ndarray
    source_entities: np.ndarray
    source_parameters: np.ndarray
    source_deviations: np.ndarray
    suppression_search: PlcSuppressionSearch
    suppression_routes: tuple[PlcSuppressionRoute, ...] = ()


class NativePlcRecovery:
    """The native result of a PLC recovery, owned for ``TetMesh3D.from_recovery``.

    It holds the recovered mesh's banks and cell adjacency natively, so the
    mesh is adopted from them rather than built from the exported arrays; it
    is released when no recovery or mesh construction refers to it.
    ``preseeded_radius`` is nonzero when recovery adopted interior lattice sites.
    """

    __slots__ = ("_handle", "_library", "preseeded_radius")

    def __init__(
        self,
        library: MeshcoreLibrary,
        handle: ctypes.c_void_p,
        /,
        preseeded_radius: float = 0.0,
    ) -> None:
        self._library = library
        self._handle = handle
        self.preseeded_radius = preseeded_radius

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        library = getattr(self, "_library", None)
        if library is not None and handle is not None and handle.value:
            self._handle = ctypes.c_void_p()
            library["phx_mc_plc3d_free"](handle)

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass


class PlcRecovery3D(NamedTuple):
    """Recovered PLC; witness entities index raw carrier rows by stratum.

    Stratum 1 indexes ``plc_edges`` and stratum 2 indexes ``input_triangles``.
    ``native`` is the native result the arrays were exported from (None when
    the recovery was assembled from arrays), which ``TetMesh3D.from_recovery``
    adopts.
    """

    status: MeshcoreStatus
    points: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_regions: np.ndarray
    faces: np.ndarray
    face_sources: np.ndarray
    face_orientations: np.ndarray
    segments: np.ndarray
    segment_sources: np.ndarray
    protection_radii: np.ndarray
    vertex_dimensions: np.ndarray
    plc_edges: np.ndarray
    input_triangles: np.ndarray
    input_polygons: np.ndarray
    witness_strata: np.ndarray
    witness_entities: np.ndarray
    witness_parameters: np.ndarray
    witness_deviations: np.ndarray
    suppression_search: PlcSuppressionSearch
    suppression_routes: tuple[PlcSuppressionRoute, ...] = ()
    native: NativePlcRecovery | None = None


class _PlcBaseBanks(NamedTuple):
    points: np.ndarray
    offsets: np.ndarray
    polygon_vertices: np.ndarray
    polygon_facets: np.ndarray
    regions: np.ndarray
    segments: np.ndarray
    seeds: np.ndarray
    seed_regions: np.ndarray
    policy: int


class _PlcOptionalBanks(NamedTuple):
    facet_tolerances: np.ndarray | None
    segment_tolerances: np.ndarray | None
    facet_planes: np.ndarray | None
    facet_plane_tolerances: np.ndarray | None
    protected_facets: np.ndarray | None
    budget: tuple[int, int]
    affine_metric: np.ndarray | None


def _validate_plc_base_banks(
    points: object,
    polygon_offsets: object,
    polygon_vertices: object,
    polygon_facets: object,
    facet_regions: object,
    segments: object,
    seeds: object | None,
    seed_regions: object | None,
    boundary_policy: PlcBoundaryPolicy,
    /,
) -> _PlcBaseBanks:
    """Validate and convert core PLC facets, curves, regions, and seeds."""
    point_array = _points(points, "points", 3)
    offsets = _native_integer_array(
        polygon_offsets, "polygon_offsets", np.dtype(np.int64)
    )
    polygon_vertex_array = _native_integer_array(
        polygon_vertices, "polygon_vertices", np.dtype(np.int32)
    )
    polygon_facet_array = _native_integer_array(
        polygon_facets, "polygon_facets", np.dtype(np.int32)
    )
    region_array = _native_integer_array(
        facet_regions, "facet_regions", np.dtype(np.int32)
    )
    segment_array = _native_integer_array(segments, "segments", np.dtype(np.int32))
    if (
        offsets.ndim != 1
        or polygon_facet_array.ndim != 1
        or offsets.shape != (polygon_facet_array.size + 1,)
        or polygon_vertex_array.ndim != 1
        or region_array.ndim != 2
        or region_array.shape[1] != 2
        or segment_array.ndim != 2
        or segment_array.shape[1] != 2
    ):
        raise ValueError(
            "PLC polygon, facet, and segment banks have inconsistent extents."
        )
    seed_array = (
        np.empty((0, 3), dtype=np.float64)
        if seeds is None
        else _points(seeds, "seeds", 3)
    )
    if seeds is None:
        if seed_regions is not None:
            raise ValueError("seed_regions require seeds.")
        seed_region_array = np.empty((0,), dtype=np.int32)
    else:
        if seed_regions is None:
            raise ValueError("seed_regions are required when seeds are supplied.")
        seed_region_array = _native_integer_array(
            seed_regions, "seed_regions", np.dtype(np.int32)
        )
        if seed_region_array.shape != (seed_array.shape[0],):
            raise ValueError("seed_regions must have shape (seed_count,).")
    if not isinstance(boundary_policy, (int, np.integer)) or isinstance(
        boundary_policy, bool
    ):
        raise TypeError("boundary_policy must be a PlcBoundaryPolicy or integer.")
    policy = int(boundary_policy)
    if policy < np.iinfo(np.int32).min or policy > np.iinfo(np.int32).max:
        raise OverflowError("boundary_policy exceeds the native int32 range.")
    return _PlcBaseBanks(
        point_array,
        offsets,
        polygon_vertex_array,
        polygon_facet_array,
        region_array,
        segment_array,
        seed_array,
        seed_region_array,
        policy,
    )


def _validate_plc_optional_banks(
    operation: str,
    facet_count: int,
    segment_count: int,
    facet_tolerances: object | None,
    segment_tolerances: object | None,
    facet_planes: object | None,
    facet_plane_tolerances: object | None,
    protected_facets: object | None,
    search_budget: PlcSearchBudget | None,
    affine_metric: object | None,
    /,
) -> _PlcOptionalBanks:
    """Validate optional PLC facet/curve tolerances, planes, protection, and search budget."""
    facet_tolerance_array = (
        None
        if facet_tolerances is None
        else _real_array(facet_tolerances, "facet_tolerances")
    )
    if facet_tolerance_array is not None and facet_tolerance_array.shape != (
        facet_count,
    ):
        raise ValueError("facet_tolerances must have shape (facet_count,).")
    segment_tolerance_array = (
        None
        if segment_tolerances is None
        else _real_array(segment_tolerances, "segment_tolerances")
    )
    if segment_tolerance_array is not None and segment_tolerance_array.shape != (
        segment_count,
    ):
        raise ValueError("segment_tolerances must have shape (segment_count,).")
    plane_array = (
        None if facet_planes is None else _real_array(facet_planes, "facet_planes")
    )
    if plane_array is not None and plane_array.shape != (facet_count, 3, 3):
        raise ValueError("facet_planes must have shape (facet_count, 3, 3).")
    if facet_plane_tolerances is not None and plane_array is None:
        raise ValueError("facet_plane_tolerances require facet_planes.")
    plane_tolerance_array = (
        None
        if facet_plane_tolerances is None
        else _real_array(facet_plane_tolerances, "facet_plane_tolerances")
    )
    if plane_tolerance_array is not None and plane_tolerance_array.shape != (
        facet_count,
    ):
        raise ValueError("facet_plane_tolerances must have shape (facet_count,).")
    protected_array = None
    if protected_facets is not None:
        if operation != "phx_mc_plc3d_recover":
            raise ValueError("Facet protection applies only to PLC recovery.")
        flags = np.asarray(protected_facets)
        if (
            flags.shape != (facet_count,)
            or flags.dtype.kind not in "biu"
            or np.any(~np.isin(flags, (0, 1)))
        ):
            raise ValueError("protected_facets must contain one boolean flag per facet.")
        protected_array = np.ascontiguousarray(flags, dtype=np.uint8)
    if search_budget is None:
        if operation != "phx_mc_plc3d_prepare_source":
            raise ValueError("PLC recovery requires a declared search budget.")
        budget = (0, 0)
    else:
        if operation == "phx_mc_plc3d_prepare_source":
            raise ValueError("Source preparation runs no suppression search.")
        if not isinstance(search_budget, PlcSearchBudget) or any(
            not isinstance(value, int) or isinstance(value, bool) or not 0 < value < 2**63
            for value in search_budget
        ):
            raise ValueError(
                "search_budget must be a PlcSearchBudget of positive int64 values."
            )
        budget = (search_budget.nodes, search_budget.bytes)
    metric = (
        None
        if affine_metric is None
        else _periodic_float_bank(affine_metric, "affine_metric", (3, 3))
    )
    return _PlcOptionalBanks(
        facet_tolerance_array,
        segment_tolerance_array,
        plane_array,
        plane_tolerance_array,
        protected_array,
        budget,
        metric,
    )


def _export_plc_3d_diagnostics_and_data(
    library: MeshcoreLibrary,
    handle: ctypes.c_void_p,
    code: MeshcoreStatus,
    operation_label: str,
    /,
) -> PlcSourceData:
    """Read PLC failure/suppression diagnostics and export recovered source banks."""
    failure_reason = np.zeros((1,), dtype=np.int32)
    first_kind = np.zeros((1,), dtype=np.int32)
    first = np.zeros((1,), dtype=np.int64)
    second_kind = np.zeros((1,), dtype=np.int32)
    second = np.zeros((1,), dtype=np.int64)
    certified_deviation = np.zeros((1,), dtype=np.float64)
    declared_bound = np.zeros((1,), dtype=np.float64)
    _raise_for_call(
        library["phx_mc_plc3d_failure"](
            handle,
            failure_reason.ctypes.data,
            first_kind.ctypes.data,
            first.ctypes.data,
            second_kind.ctypes.data,
            second.ctypes.data,
            certified_deviation.ctypes.data,
            declared_bound.ctypes.data,
        ),
        "plc3d_failure",
    )
    search = np.zeros((len(PlcSuppressionSearch._fields),), dtype=np.int64)
    _raise_for_call(
        library["phx_mc_plc3d_suppression_search"](handle, search.ctypes.data),
        "plc3d_suppression_search",
    )
    suppression_search = PlcSuppressionSearch(*(int(value) for value in search))
    route_count = np.zeros((1,), dtype=np.int64)
    _raise_for_call(
        library["phx_mc_plc3d_suppression_routes"](
            handle, 0, route_count.ctypes.data, None
        ),
        "plc3d_suppression_routes",
    )
    route_rows = np.zeros(
        (int(route_count[0]), len(PlcSuppressionRoute._fields)), dtype=np.int64
    )
    _raise_for_call(
        library["phx_mc_plc3d_suppression_routes"](
            handle,
            route_rows.shape[0],
            route_count.ctypes.data,
            route_rows.ctypes.data,
        ),
        "plc3d_suppression_routes",
    )
    suppression_routes = tuple(
        PlcSuppressionRoute(
            int(row[0]),
            int(row[1]),
            int(row[2]),
            PlcSuppressionRouteKind(int(row[3])),
            int(row[4]),
            int(row[5]),
            int(row[6]),
        )
        for row in route_rows
    )
    if code != MeshcoreStatus.OK:
        if failure_reason[0] != PlcFailureReason.NONE:
            raise PlcSourceFailure(
                code,
                PlcFailureReason(int(failure_reason[0])),
                PlcEntityKind(int(first_kind[0])),
                int(first[0]),
                PlcEntityKind(int(second_kind[0])),
                int(second[0]),
                float(certified_deviation[0]),
                float(declared_bound[0]),
                suppression_search=suppression_search,
            )
        _raise_for_call(code, operation_label)
    sizes = np.empty((6,), dtype=np.int64)
    _raise_for_call(
        library["phx_mc_plc3d_sizes"](handle, sizes.ctypes.data),
        "plc3d_sizes",
    )
    if np.any(sizes < 0):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "plc3d_sizes: negative result extent",
        )
    point_count, tet_count, face_count, segment_count, edge_count, triangle_count = map(
        int, sizes
    )
    result = PlcSourceData(
        code,
        np.empty((point_count, 3), dtype=np.float64),
        np.empty((tet_count, 4), dtype=np.int32),
        np.empty((tet_count,), dtype=np.int32),
        np.empty((face_count, 3), dtype=np.int32),
        np.empty((face_count,), dtype=np.int32),
        np.empty((face_count,), dtype=np.int8),
        np.empty((segment_count, 2), dtype=np.int32),
        np.empty((segment_count,), dtype=np.int32),
        np.empty((point_count,), dtype=np.float64),
        np.empty((point_count,), dtype=np.int8),
        np.empty((edge_count, 2), dtype=np.int32),
        np.empty((triangle_count, 3), dtype=np.int32),
        np.empty((triangle_count,), dtype=np.int32),
        np.empty((point_count,), dtype=np.int8),
        np.empty((point_count,), dtype=np.int32),
        np.empty((point_count, 2), dtype=np.float64),
        np.empty((point_count,), dtype=np.float64),
        suppression_search,
        suppression_routes,
    )
    _raise_for_call(
        library["phx_mc_plc3d_export"](
            handle,
            point_count,
            tet_count,
            face_count,
            segment_count,
            edge_count,
            triangle_count,
            result.points.ctypes.data,
            result.tetrahedra.ctypes.data,
            result.tetrahedron_regions.ctypes.data,
            result.faces.ctypes.data,
            result.face_sources.ctypes.data,
            result.face_orientations.ctypes.data,
            result.segments.ctypes.data,
            result.segment_sources.ctypes.data,
            result.protection.ctypes.data,
            result.vertex_dimensions.ctypes.data,
            result.plc_edges.ctypes.data,
            result.input_triangles.ctypes.data,
            result.input_polygons.ctypes.data,
        ),
        "plc3d_export",
    )
    _raise_for_call(
        library["phx_mc_plc3d_source_witnesses"](
            handle,
            point_count,
            result.source_strata.ctypes.data,
            result.source_entities.ctypes.data,
            result.source_parameters.ctypes.data,
            result.source_deviations.ctypes.data,
        ),
        "plc3d_source_witnesses",
    )
    return result


def _plc_3d_request(
    operation: str,
    points: object,
    polygon_offsets: object,
    polygon_vertices: object,
    polygon_facets: object,
    facet_regions: object,
    segments: object,
    /,
    *,
    seeds: object | None = None,
    seed_regions: object | None = None,
    boundary_policy: PlcBoundaryPolicy = PlcBoundaryPolicy.CONFORMING,
    facet_tolerances: object | None = None,
    segment_tolerances: object | None = None,
    facet_planes: object | None = None,
    facet_plane_tolerances: object | None = None,
    affine_metric: object | None = None,
    protected_facets: object | None = None,
    uniform_radius: float | None = None,
    search_budget: PlcSearchBudget | None = None,
) -> tuple[PlcSourceData, NativePlcRecovery]:
    """Run native PLC source preparation or full protected tetrahedral recovery.

    Returns the exported result and the native one it was exported from.
    """
    operation_label = (
        "prepare_plc_source"
        if operation == "phx_mc_plc3d_prepare_source"
        else "recover_plc"
    )
    radius = None
    if uniform_radius is not None:
        if operation != "phx_mc_plc3d_recover":
            raise ValueError("uniform_radius applies only to PLC recovery.")
        if affine_metric is not None or protected_facets is not None:
            raise ValueError(
                "uniform_radius cannot be combined with affine_metric or protected_facets."
            )
        radius = finite_real_scalar(uniform_radius, "uniform_radius")
        if radius <= 0.0:
            raise ValueError("uniform_radius must be positive or None.")

    base = _validate_plc_base_banks(
        points,
        polygon_offsets,
        polygon_vertices,
        polygon_facets,
        facet_regions,
        segments,
        seeds,
        seed_regions,
        boundary_policy,
    )
    opt = _validate_plc_optional_banks(
        operation,
        base.regions.shape[0],
        base.segments.shape[0],
        facet_tolerances,
        segment_tolerances,
        facet_planes,
        facet_plane_tolerances,
        protected_facets,
        search_budget,
        affine_metric,
    )

    library = _load_library()
    handle = ctypes.c_void_p()
    request = _Plc3DPrepareSourceRequest(
        base.points.shape[0],
        base.points.ctypes.data,
        base.polygon_facets.size,
        base.polygon_vertices.size,
        base.offsets.ctypes.data,
        base.polygon_vertices.ctypes.data,
        base.polygon_facets.ctypes.data,
        base.regions.shape[0],
        base.regions.ctypes.data,
        base.segments.shape[0],
        base.segments.ctypes.data,
        base.seeds.shape[0],
        base.seeds.ctypes.data,
        base.seed_regions.ctypes.data,
        base.policy,
        None if opt.facet_tolerances is None else opt.facet_tolerances.ctypes.data,
        None if opt.segment_tolerances is None else opt.segment_tolerances.ctypes.data,
        None if opt.facet_planes is None else opt.facet_planes.ctypes.data,
        None
        if opt.facet_plane_tolerances is None
        else opt.facet_plane_tolerances.ctypes.data,
        *opt.budget,
        ctypes.addressof(handle),
    )
    preseeded_radius = 0.0
    if radius is not None:
        from .._exact_kernels import exact_kernel_parallelism

        parallelism = exact_kernel_parallelism()
        if parallelism >= 2**31:
            raise OverflowError("parallelism exceeds the native int32 range.")
        used_radius = _F64()
        code = MeshcoreStatus(
            library["phx_mc_plc3d_recover_uniform_sized"](
                ctypes.byref(request), radius, parallelism, ctypes.byref(used_radius)
            )
        )
        preseeded_radius = used_radius.value
    elif opt.protected_facets is not None:
        code = MeshcoreStatus(
            library["phx_mc_plc3d_recover_protected"](
                ctypes.byref(request),
                opt.protected_facets.ctypes.data,
                None if opt.affine_metric is None else opt.affine_metric.ctypes.data,
            )
        )
    elif opt.affine_metric is None:
        code = MeshcoreStatus(library[operation](ctypes.byref(request)))
    else:
        code = MeshcoreStatus(
            library["phx_mc_plc3d_recover_with_affine_metric"](
                ctypes.byref(request), opt.affine_metric.ctypes.data
            )
        )
    if not handle.value:
        _raise_for_call(code, operation_label)
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            f"{operation_label}: missing result",
        )
    # The handle is owned from here on: released when the owner is dropped,
    # or kept with the recovery for TetMesh3D.from_recovery.
    native = NativePlcRecovery(library, handle, preseeded_radius=preseeded_radius)
    result = _export_plc_3d_diagnostics_and_data(library, handle, code, operation_label)
    return result, native


def prepare_plc_source(
    points: object,
    polygon_offsets: object,
    polygon_vertices: object,
    polygon_facets: object,
    facet_regions: object,
    segments: object,
    /,
    *,
    seeds: object | None = None,
    seed_regions: object | None = None,
    boundary_policy: PlcBoundaryPolicy = PlcBoundaryPolicy.CONFORMING,
    facet_tolerances: object | None = None,
    segment_tolerances: object | None = None,
    facet_planes: object | None = None,
    facet_plane_tolerances: object | None = None,
) -> PlcSourceData:
    """Prepare authored PLC topology without tetrahedral recovery.

    ``facet_planes`` (``(facet_count, 3, 3)``: origin, first axis, second
    axis; an all-NaN row declares none) declares exact facet planes: a
    declared facet's triangles form one group whatever their binary64
    rounding, so its internal edges are not PLC edges, once every vertex is
    admitted (the plane meets the vertex's rounding box or lies within the
    facet's ``facet_plane_tolerances`` entry, default 0); otherwise the facet
    refuses with ``SOURCE_DEVIATION`` naming the vertex and its certified
    distance.
    """

    return _plc_3d_request(
        "phx_mc_plc3d_prepare_source",
        points,
        polygon_offsets,
        polygon_vertices,
        polygon_facets,
        facet_regions,
        segments,
        seeds=seeds,
        seed_regions=seed_regions,
        boundary_policy=boundary_policy,
        facet_tolerances=facet_tolerances,
        segment_tolerances=segment_tolerances,
        facet_planes=facet_planes,
        facet_plane_tolerances=facet_plane_tolerances,
    )[0]


def recover_plc(
    points: object,
    polygon_offsets: object,
    polygon_vertices: object,
    polygon_facets: object,
    facet_regions: object,
    segments: object,
    /,
    *,
    seeds: object | None = None,
    seed_regions: object | None = None,
    boundary_policy: PlcBoundaryPolicy = PlcBoundaryPolicy.CONFORMING,
    facet_tolerances: object | None = None,
    segment_tolerances: object | None = None,
    facet_planes: object | None = None,
    facet_plane_tolerances: object | None = None,
    affine_metric: object | None = None,
    protected_facets: object | None = None,
    search_budget: PlcSearchBudget = PLC_SEARCH_BUDGET,
) -> PlcSourceData:
    """Recover a PLC with witnesses indexed by exported raw carrier banks.

    Stratum 1 entities index ``plc_edges`` and stratum 2 entities index
    ``input_triangles``. Python consumers must resolve these rows through exact
    source identity before constructing a persistent source bank. Declared
    facet planes are as for ``prepare_plc_source``. ``affine_metric`` is an
    optional nonsingular (3, 3) index-to-physical linear map. Coordinates,
    topology and witnesses remain in index space; distances are physical.
    ``protected_facets`` fixes the selected facets and all their incident edges
    while other facets may be conformingly subdivided. ``search_budget`` is the
    declared budget of the exhaustive suppression search (``PlcSearchBudget``).
    """

    return _plc_3d_request(
        "phx_mc_plc3d_recover",
        points,
        polygon_offsets,
        polygon_vertices,
        polygon_facets,
        facet_regions,
        segments,
        seeds=seeds,
        seed_regions=seed_regions,
        boundary_policy=boundary_policy,
        facet_tolerances=facet_tolerances,
        segment_tolerances=segment_tolerances,
        facet_planes=facet_planes,
        facet_plane_tolerances=facet_plane_tolerances,
        affine_metric=affine_metric,
        protected_facets=protected_facets,
        search_budget=search_budget,
    )[0]


def recover_plc_3d(
    points: object,
    polygon_offsets: object,
    polygon_vertices: object,
    polygon_facets: object,
    facet_regions: object,
    /,
    *,
    segments: object | None = None,
    seeds: object | None = None,
    seed_regions: object | None = None,
    boundary_policy: PlcBoundaryPolicy = PlcBoundaryPolicy.CONFORMING,
    facet_tolerances: object | None = None,
    segment_tolerances: object | None = None,
    facet_planes: object | None = None,
    facet_plane_tolerances: object | None = None,
    affine_metric: object | None = None,
    protected_facets: object | None = None,
    uniform_radius: float | None = None,
    search_budget: PlcSearchBudget = PLC_SEARCH_BUDGET,
) -> PlcRecovery3D:
    """Recover a PLC with raw carrier-row witnesses and region labels.

    Stratum 1 entities index ``plc_edges``; stratum 2 entities index
    ``input_triangles``. These are not persistent canonical source-bank rows.
    Declared facet planes are as for ``prepare_plc_source``. ``affine_metric``
    is an optional nonsingular (3, 3) index-to-physical linear map.
    ``uniform_radius`` is a positive finite circumradius target in the input
    coordinate space; it cannot be combined with affine metrics or facet flags.
    ``search_budget`` is as for ``recover_plc``.
    """

    segment_bank = np.empty((0, 2), dtype=np.int32) if segments is None else segments
    recovered, native = _plc_3d_request(
        "phx_mc_plc3d_recover",
        points,
        polygon_offsets,
        polygon_vertices,
        polygon_facets,
        facet_regions,
        segment_bank,
        seeds=seeds,
        seed_regions=seed_regions,
        boundary_policy=boundary_policy,
        facet_tolerances=facet_tolerances,
        segment_tolerances=segment_tolerances,
        facet_planes=facet_planes,
        facet_plane_tolerances=facet_plane_tolerances,
        affine_metric=affine_metric,
        protected_facets=protected_facets,
        uniform_radius=uniform_radius,
        search_budget=search_budget,
    )
    return PlcRecovery3D(
        recovered.status,
        recovered.points,
        recovered.tetrahedra,
        recovered.tetrahedron_regions,
        recovered.faces,
        recovered.face_sources,
        recovered.face_orientations,
        recovered.segments,
        recovered.segment_sources,
        recovered.protection,
        recovered.vertex_dimensions,
        recovered.plc_edges,
        recovered.input_triangles,
        recovered.input_polygons,
        recovered.source_strata,
        recovered.source_entities,
        recovered.source_parameters,
        recovered.source_deviations,
        recovered.suppression_search,
        recovered.suppression_routes,
        native,
    )


register_signatures(
    {
        "phx_mc_plc3d_prepare_source": (
            _I32,
            (ctypes.POINTER(_Plc3DPrepareSourceRequest),),
        ),
        "phx_mc_plc3d_recover": (
            _I32,
            (ctypes.POINTER(_Plc3DPrepareSourceRequest),),
        ),
        "phx_mc_plc3d_recover_uniform_sized": (
            _I32,
            (
                ctypes.POINTER(_Plc3DPrepareSourceRequest),
                _F64,
                _I32,
                ctypes.POINTER(_F64),
            ),
        ),
        "phx_mc_plc3d_recover_with_affine_metric": (
            _I32,
            (ctypes.POINTER(_Plc3DPrepareSourceRequest), _P),
        ),
        "phx_mc_plc3d_recover_protected": (
            _I32,
            (ctypes.POINTER(_Plc3DPrepareSourceRequest), _P, _P),
        ),
        "phx_mc_plc3d_sizes": (_I32, (_P, _P)),
        "phx_mc_plc3d_export": (
            _I32,
            (_P, _I64, _I64, _I64, _I64, _I64, _I64, *(_P,) * 13),
        ),
        "phx_mc_plc3d_source_witnesses": (
            _I32,
            (_P, _I64, _P, _P, _P, _P),
        ),
        "phx_mc_plc3d_failure": (_I32, (_P, *(_P,) * 7)),
        "phx_mc_plc3d_suppression_search": (_I32, (_P, _P)),
        "phx_mc_plc3d_suppression_routes": (_I32, (_P, _I64, _P, _P)),
        "phx_mc_plc3d_free": (None, (_P,)),
    }
)
