#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract tests for meshcore Python/C++ FFI, ABI, and handle lifetimes."""

from __future__ import annotations

import copy
import ctypes
import importlib
import importlib.util
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from phydrax import _bvh_native, _exact_kernels, _meshcore


def _empty_cad_model(real_count: int = 0) -> _meshcore.CadModel:
    return _meshcore.CadModel(
        node_kinds=np.zeros((0,), dtype=np.int32),
        node_integer_offsets=np.zeros((1,), dtype=np.int64),
        node_integers=np.zeros((0,), dtype=np.int64),
        node_real_offsets=np.zeros((1,), dtype=np.int64),
        node_reals=np.zeros((real_count,), dtype=np.float64),
        corner_points=np.zeros((0, 3), dtype=np.float64),
        surface_nodes=np.zeros((0,), dtype=np.int32),
        surface_orientations=np.zeros((0,), dtype=np.int8),
        surface_periods=np.zeros((0, 2), dtype=np.float64),
        surface_parameter_domains=np.zeros((0, 2, 2), dtype=np.float64),
        curve_nodes=np.zeros((0,), dtype=np.int32),
        curve_corners=np.zeros((0, 2), dtype=np.int32),
        curve_ranges=np.zeros((0, 2), dtype=np.float64),
        loop_use_offsets=np.zeros((1,), dtype=np.int64),
        loop_surfaces=np.zeros((0,), dtype=np.int32),
        use_kinds=np.zeros((0,), dtype=np.int8),
        use_entities=np.zeros((0,), dtype=np.int32),
        use_senses=np.zeros((0,), dtype=np.int8),
        use_ranges=np.zeros((0, 2), dtype=np.float64),
        use_pcurve_nodes=np.zeros((0,), dtype=np.int32),
        region_surface_offsets=np.zeros((1,), dtype=np.int64),
        region_surfaces=np.zeros((0,), dtype=np.int32),
        region_orientations=np.zeros((0,), dtype=np.int8),
    )


def _call_from_topology(
    *,
    vertex_points: np.ndarray | None = None,
    edge_vertices: np.ndarray | None = None,
    coedge_senses: np.ndarray | None = None,
    loop_coedge_offsets: np.ndarray | None = None,
    coedge_uv_offsets: np.ndarray | None = None,
    coedge_uv_points: np.ndarray | None = None,
    cad_model: _meshcore.CadModel | None = None,
    parallelism: int | None = None,
) -> _meshcore.NativeBrepSession:
    return _meshcore.NativeBrepSession.from_topology(
        vertex_points=(
            np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float64,
            )
            if vertex_points is None
            else vertex_points
        ),
        edge_vertices=(
            np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
            if edge_vertices is None
            else edge_vertices
        ),
        coedge_edges=np.array([0, 1, 2], dtype=np.int32),
        coedge_senses=(
            np.array([1, 1, 1], dtype=np.int8) if coedge_senses is None else coedge_senses
        ),
        loop_faces=np.array([0], dtype=np.int32),
        loop_coedge_offsets=(
            np.array([0, 3], dtype=np.int64)
            if loop_coedge_offsets is None
            else loop_coedge_offsets
        ),
        loop_is_outer=np.array([1], dtype=np.uint8),
        face_orientations=np.array([1], dtype=np.int8),
        face_loop_offsets=np.array([0, 1], dtype=np.int64),
        coedge_uv_offsets=coedge_uv_offsets,
        coedge_uv_points=coedge_uv_points,
        cad_model=cad_model,
        parallelism=parallelism,
    )


def _fake_library(
    functions: dict[str, object],
) -> _meshcore.MeshcoreLibrary:
    return _meshcore.MeshcoreLibrary(
        ctypes.pythonapi,
        functions,  # ty: ignore[invalid-argument-type]
        Path("/fake/libphydrax_meshcore.so"),
        "0.0.0",
        "deadbeef",
    )


def test_brep_session_create_request_abi_layout() -> None:
    """Verify locked ABI layout for coedge_uv_point_count and cad_model."""
    req_cls = _meshcore._BrepSessionCreateRequest
    assert ctypes.sizeof(req_cls) == 240
    assert req_cls.coedge_uv_point_count.offset == 104
    assert req_cls.cad_model.offset == 232


def test_from_topology_validates_shapes_and_forwards_cad_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate every bank extent and forward uv_count and cad_model."""
    with pytest.raises(ValueError, match="vertex_points"):
        _call_from_topology(vertex_points=np.zeros((3, 2), dtype=np.float64))

    with pytest.raises(ValueError, match="coedge_senses"):
        _call_from_topology(coedge_senses=np.array([1, 1], dtype=np.int8))

    with pytest.raises(ValueError, match="loop_coedge_offsets"):
        _call_from_topology(loop_coedge_offsets=np.array([0, 2], dtype=np.int64))

    with pytest.raises(ValueError, match="coedge_uv_offsets"):
        _call_from_topology(
            coedge_uv_offsets=np.array([0, 2, 4, 10], dtype=np.int64),
            coedge_uv_points=np.zeros((4, 2), dtype=np.float64),
        )

    with pytest.raises(ValueError, match="coedge_uv_offsets"):
        _call_from_topology(coedge_uv_points=np.zeros((2, 2), dtype=np.float64))

    with pytest.raises(TypeError, match="edge_vertices"):
        _call_from_topology(edge_vertices=np.array([[0.5, 1.0], [1.0, 2.0], [2.0, 0.0]]))

    captured: dict[str, int] = {}

    def fake_create(req_ptr: object, out_handle_ptr: object) -> int:
        req = ctypes.cast(
            req_ptr,  # ty: ignore[invalid-argument-type]
            ctypes.POINTER(_meshcore._BrepSessionCreateRequest),
        ).contents
        captured["uv_count"] = int(req.coedge_uv_point_count)
        captured["cad_model"] = int(req.cad_model or 0)
        out = ctypes.cast(
            out_handle_ptr,  # ty: ignore[invalid-argument-type]
            ctypes.POINTER(ctypes.c_void_p),
        )
        out.contents.value = 0x1234
        return int(_meshcore.MeshcoreStatus.OK)

    freed: list[int] = []

    def fake_free(handle: ctypes.c_void_p) -> None:
        freed.append(int(handle.value or 0))

    lib = _fake_library(
        {
            "phx_mc_brep_session_create": fake_create,
            "phx_mc_brep_session_free": fake_free,
        }
    )
    monkeypatch.setattr(_meshcore, "load_meshcore", lambda: lib)

    model = _empty_cad_model()
    session = _call_from_topology(
        coedge_uv_offsets=np.array([0, 2, 2, 4], dtype=np.int64),
        coedge_uv_points=np.zeros((4, 2), dtype=np.float64),
        cad_model=model,
        parallelism=1,
    )
    try:
        assert captured["uv_count"] == 4
        assert captured["cad_model"] != 0
        assert session._cad_model is model
    finally:
        session.close()
    assert freed == [0x1234]


def test_from_face_bboxes_rejects_mismatched_orientations() -> None:
    """Validate face_orientations shape and dtype in from_face_bboxes."""
    boxes = np.zeros((3, 6), dtype=np.float64)
    with pytest.raises(ValueError, match="face_orientations"):
        _meshcore.NativeBrepSession.from_face_bboxes(
            boxes, face_orientations=np.ones((2,), dtype=np.int8)
        )
    with pytest.raises(TypeError, match="face_orientations"):
        _meshcore.NativeBrepSession.from_face_bboxes(
            boxes, face_orientations=np.ones((3,), dtype=np.float64)
        )


def test_cad_model_structure_validates_extents_and_null_empty_pointers() -> None:
    """Reject mismatched CadModel banks and empty offset arrays."""
    valid = _empty_cad_model()
    struct, _arrays = _meshcore._cad_model_structure(valid)
    assert struct.node_count == 0
    assert struct.node_kinds in (None, 0)

    bad_offsets = valid._replace(node_integer_offsets=np.zeros((0,), dtype=np.int64))
    with pytest.raises(ValueError, match="node_integer_offsets"):
        _meshcore._cad_model_structure(bad_offsets)

    bad_surfaces = valid._replace(
        surface_nodes=np.zeros((2,), dtype=np.int32),
        surface_orientations=np.ones((1,), dtype=np.int8),
        surface_periods=np.zeros((2, 2), dtype=np.float64),
        surface_parameter_domains=np.zeros((2, 2, 2), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="surface_orientations"):
        _meshcore._cad_model_structure(bad_surfaces)

    bad_real_end = valid._replace(
        node_kinds=np.zeros((1,), dtype=np.int32),
        node_integer_offsets=np.array([0, 0], dtype=np.int64),
        node_real_offsets=np.array([0, 5], dtype=np.int64),
        node_reals=np.zeros((2,), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="node_real_offsets"):
        _meshcore._cad_model_structure(bad_real_end)


def test_broad_phase_pairs_checks_other_lifetime_self_and_tolerance() -> None:
    """Reject closed other sessions, handle self-pairs, and reject non-finite/negative tolerances."""
    calls: list[tuple[int, int]] = []
    freed: list[int] = []

    def fake_bp(
        a: ctypes.c_void_p,
        b: ctypes.c_void_p,
        _tol: float,
        _workers: int,
        _cap: int,
        _out: int,
        count_ptr: object,
    ) -> int:
        calls.append((int(a.value or 0), int(b.value or 0)))
        out = ctypes.cast(
            count_ptr,  # ty: ignore[invalid-argument-type]
            ctypes.POINTER(ctypes.c_int64),
        )
        out.contents.value = 0
        return int(_meshcore.MeshcoreStatus.OK)

    def fake_free(handle: ctypes.c_void_p) -> None:
        freed.append(int(handle.value or 0))

    lib = _fake_library(
        {
            "phx_mc_brep_session_broad_phase_pairs": fake_bp,
            "phx_mc_brep_session_free": fake_free,
        }
    )
    s1 = _meshcore.NativeBrepSession(ctypes.c_void_p(0x1111), lib)
    s2 = _meshcore.NativeBrepSession(ctypes.c_void_p(0x2222), lib)
    try:
        # other=None passes NULL (self-pairs)
        pairs = s1.broad_phase_pairs(parallelism=1)
        assert pairs.shape == (0, 2)
        assert calls[-1] == (0x1111, 0)

        # other=s1 acquires lock once without deadlock and passes (self, self)
        s1.broad_phase_pairs(s1, parallelism=1)
        assert calls[-1] == (0x1111, 0x1111)

        # Concurrent cross-session queries in opposite orders must not deadlock.
        errors: list[BaseException] = []

        def worker(
            first: _meshcore.NativeBrepSession, second: _meshcore.NativeBrepSession
        ) -> None:
            try:
                for _ in range(25):
                    first.broad_phase_pairs(second, parallelism=1)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=(s1, s2))
        t2 = threading.Thread(target=worker, args=(s2, s1))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors

        # NaN and negative tolerances rejected.
        with pytest.raises(ValueError, match="tolerance"):
            s1.broad_phase_pairs(tolerance=float("nan"), parallelism=1)
        with pytest.raises(ValueError, match="tolerance"):
            s1.broad_phase_pairs(tolerance=-1e-3, parallelism=1)

        # Non-session other rejected with TypeError.
        with pytest.raises(TypeError, match="NativeBrepSession"):
            s1.broad_phase_pairs(object(), parallelism=1)  # ty: ignore[invalid-argument-type]

        # Closed other MUST raise STALE_GENERATION and MUST NOT invoke C with NULL!
        s2.close()
        prev_calls = len(calls)
        with pytest.raises(_meshcore.MeshcoreError) as exc_info:
            s1.broad_phase_pairs(s2, parallelism=1)
        assert exc_info.value.status == _meshcore.MeshcoreStatus.STALE_GENERATION
        assert len(calls) == prev_calls
    finally:
        s1.close()
        s2.close()


def test_brep_session_copy_blocked_and_heal_frees_on_export_error() -> None:
    """Block copy/deepcopy and release healed session handles on export failure."""
    freed_sessions: list[int] = []
    freed_reports: list[int] = []

    def fake_heal(
        _in_h: ctypes.c_void_p,
        _req: object,
        out_h_ptr: object,
        rep_h_ptr: object,
        summary_ptr: object,
    ) -> int:
        ctypes.cast(
            out_h_ptr,  # ty: ignore[invalid-argument-type]
            ctypes.POINTER(ctypes.c_void_p),
        ).contents.value = 0xBEEF
        ctypes.cast(
            rep_h_ptr,  # ty: ignore[invalid-argument-type]
            ctypes.POINTER(ctypes.c_void_p),
        ).contents.value = 0xCAFE
        summary = ctypes.cast(
            summary_ptr,  # ty: ignore[invalid-argument-type]
            ctypes.POINTER(_meshcore._BrepHealSummary),
        ).contents
        summary.succeeded = 1
        summary.vertex_displacement_count = 1
        summary.unhealed_open_edge_count = 0
        summary.reason_length = 4
        return int(_meshcore.MeshcoreStatus.OK)

    def fake_report_export(*_args: object) -> int:
        return int(_meshcore.MeshcoreStatus.INTERNAL_ERROR)

    def fake_session_free(handle: ctypes.c_void_p) -> None:
        freed_sessions.append(int(handle.value or 0))

    def fake_report_free(handle: ctypes.c_void_p) -> None:
        freed_reports.append(int(handle.value or 0))

    lib = _fake_library(
        {
            "phx_mc_brep_session_heal": fake_heal,
            "phx_mc_brep_heal_report_export": fake_report_export,
            "phx_mc_brep_session_free": fake_session_free,
            "phx_mc_brep_heal_report_free": fake_report_free,
        }
    )
    session = _meshcore.NativeBrepSession(ctypes.c_void_p(0x1001), lib)
    try:
        with pytest.raises(TypeError, match="cannot be copied"):
            copy.copy(session)
        with pytest.raises(TypeError, match="cannot be copied"):
            copy.deepcopy(session)

        with pytest.raises(_meshcore.MeshcoreError):
            session.heal(stitch_gaps=True, parallelism=1)
        assert freed_sessions == [0xBEEF]
        assert freed_reports == [0xCAFE]
    finally:
        session.close()
    assert freed_sessions == [0xBEEF, 0x1001]


def test_coeff_bounds_and_blend_sign_validation() -> None:
    """Enforce strict coeff_lo/coeff_hi pairing and sign1/sign2 validation."""
    model = _empty_cad_model(real_count=4)
    lo = np.array([-np.inf, 0.0, 1.0, 2.0], dtype=np.float64)
    hi = np.array([np.inf, 0.0, 1.5, 2.0], dtype=np.float64)
    clo, chi, count = _meshcore._validate_coeff_bounds(model, lo, hi)
    assert clo is not None and chi is not None and count == 4

    # One-sided coeff_lo or coeff_hi must raise ValueError (never silently drop).
    with pytest.raises(ValueError, match="both be provided"):
        _meshcore.cad_intersect_surfaces(
            model,
            0,
            (0.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            0,
            (0.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            coeff_lo=lo,
            coeff_hi=None,
            parallelism=1,
        )
    with pytest.raises(ValueError, match="both be provided"):
        _meshcore.cad_recover_pcurve(
            model,
            0,
            0.0,
            1.0,
            0,
            (0.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            coeff_lo=None,
            coeff_hi=hi,
            parallelism=1,
        )

    # Length mismatch against model.node_reals must raise (never silently truncate).
    with pytest.raises(ValueError, match="length"):
        _meshcore._validate_coeff_bounds(model, lo[:3], hi[:3])
    with pytest.raises(ValueError, match="does not match"):
        _meshcore._validate_coeff_bounds(model, lo, hi[:3])
    with pytest.raises(ValueError, match="coeff_lo <= coeff_hi"):
        _meshcore._validate_coeff_bounds(model, hi + 1.0, lo)

    # sign1/sign2 wrapping int8 (e.g. 256 -> 0) or invalid values must raise!
    for bad_sign in (0, 2, -2, 256, -255):
        with pytest.raises(ValueError, match="sign1 and sign2"):
            _meshcore.cad_trace_blend_ribbon(
                model, 0, 0, sign1=bad_sign, sign2=1, parallelism=1
            )
    with pytest.raises(TypeError, match="sign1"):
        _meshcore.cad_trace_blend_ribbon(model, 0, 0, sign1=True, sign2=1, parallelism=1)


def test_step_parse_native_handles_packed_counts_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surface phx_mc_step_packed_counts status cleanly."""
    for packed_rc in (
        _meshcore.MeshcoreStatus.OK,
        _meshcore.MeshcoreStatus.INVALID_INPUT,
        _meshcore.MeshcoreStatus.ALLOCATION_FAILURE,
    ):

        def fake_parse(
            _buf: int, _n: int, _vg: int, handle_ptr: object, summary_ptr: object
        ) -> int:
            ctypes.cast(
                handle_ptr,  # ty: ignore[invalid-argument-type]
                ctypes.POINTER(ctypes.c_void_p),
            ).contents.value = 0x5555
            summary = ctypes.cast(
                summary_ptr,  # ty: ignore[invalid-argument-type]
                ctypes.POINTER(_meshcore._StepSummary),
            ).contents
            summary.schema = 1
            return int(_meshcore.MeshcoreStatus.OK)

        def fake_type_names(
            _h: ctypes.c_void_p,
            _off_cap: int,
            off_ptr: int,
            _byte_cap: int,
            _bytes_ptr: int,
            total_ptr: object,
        ) -> int:
            ctypes.cast(
                total_ptr,  # ty: ignore[invalid-argument-type]
                ctypes.POINTER(ctypes.c_int64),
            ).contents.value = 0
            if off_ptr:
                ctypes.cast(off_ptr, ctypes.POINTER(ctypes.c_int64))[0] = 0
            return int(_meshcore.MeshcoreStatus.OK)

        def fake_export_ast(*_args: object) -> int:
            return int(_meshcore.MeshcoreStatus.OK)

        def fake_packed_counts(
            _h: ctypes.c_void_p, _out: int, rc: _meshcore.MeshcoreStatus = packed_rc
        ) -> int:
            return int(rc)

        lib = _fake_library(
            {
                "phx_mc_step_parse": fake_parse,
                "phx_mc_step_export_type_names": fake_type_names,
                "phx_mc_step_export_ast": fake_export_ast,
                "phx_mc_step_packed_counts": fake_packed_counts,
                "phx_mc_step_free": lambda _h: None,
            }
        )
        monkeypatch.setattr(_meshcore, "load_meshcore", lambda: lib)
        if packed_rc == _meshcore.MeshcoreStatus.ALLOCATION_FAILURE:
            with pytest.raises(_meshcore.MeshcoreError) as exc_info:
                _meshcore.step_parse_native(b"ISO-10303-21;")
            assert exc_info.value.status == _meshcore.MeshcoreStatus.ALLOCATION_FAILURE
        else:
            ast = _meshcore.step_parse_native(b"ISO-10303-21;")
            assert ast.ok is True
            if packed_rc == _meshcore.MeshcoreStatus.OK:
                assert ast.packed_counts is not None
                assert ast.packed_counts.shape == (10,)
            else:
                assert ast.packed_counts is None


def test_library_location_missing_packaged_binary_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report unavailable when phydrax_meshcore.library_path() raises FileNotFoundError."""
    fake_mod = types.ModuleType("phydrax_meshcore")

    def _raise_missing() -> Path:
        raise FileNotFoundError("libphydrax_meshcore.so missing")

    fake_mod.library_path = _raise_missing  # ty: ignore[unresolved-attribute]
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "phydrax_meshcore" else None,
    )
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_mod)
    location = _meshcore._library_location("")
    assert isinstance(location, str)
    assert "unavailable" in location.lower()


def test_bvh_native_simplices_validates_before_int32_narrowing() -> None:
    """Reject floats, bools, negative, and int64-wrapping indices before int32 narrowing."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )

    with pytest.raises(TypeError, match="integer array"):
        _bvh_native._simplices(verts, np.array([[0.5, 1.0, 2.0]], dtype=np.float64), 3, 1)

    with pytest.raises(TypeError, match="integer array"):
        _bvh_native._simplices(
            verts, np.array([[False, True, True]], dtype=np.bool_), 3, 1
        )

    # 2**32 narrows to 0 in int32, which would have looked like a valid vertex index!
    wrapping = np.array([[1 << 32, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="exceed the vertex array"):
        _bvh_native._simplices(verts, wrapping, 3, 1)

    neg = np.array([[-1, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="non-negative"):
        _bvh_native._simplices(verts, neg, 3, 1)


def test_simplex_blossom_extremes_degree_zero_ignores_wide_corners() -> None:
    """Return degree-0 blossom constants directly regardless of corner bit width."""
    huge = 1 << 4096
    corners = [[[huge, 0, 0], [0, huge, 0], [0, 0, huge]]]
    out = _exact_kernels.simplex_blossom_extremes([[42]], corners, [0], 3)
    assert out == [(42, 42)]


def test_resource_wrappers_idempotent_del_and_source_closes_searches_first() -> None:
    """Close MetricRelocationSearch handles before MetricSource and keep __del__ idempotent."""
    events: list[str] = []

    lib = _fake_library(
        {
            "phx_mc_metric_source_free": lambda _h: events.append("free_source"),
            "phx_mc_metric_relocation_free": lambda _h: events.append("free_search"),
            "phx_mc_plc3d_free": lambda _h: events.append("free_plc"),
            "phx_mc_tet_mesh_free": lambda _h: events.append("free_tet"),
        }
    )

    search = object.__new__(_meshcore.MetricRelocationSearch)
    search._handle = ctypes.c_void_p(0x2001)
    search._library = lib

    source = object.__new__(_meshcore.MetricSource)
    source._handle = ctypes.c_void_p(0x1001)
    source._library = lib
    source._searches = _meshcore.weakref.WeakSet([search])

    source.__del__()
    source.__del__()
    search.__del__()
    assert events == ["free_search", "free_source"]

    plc = _meshcore.NativePlcRecovery(lib, ctypes.c_void_p(0x3001))
    plc.__del__()
    plc.__del__()
    assert events == ["free_search", "free_source", "free_plc"]

    tet = object.__new__(_meshcore.TetMesh3D)
    tet._handle = ctypes.c_void_p(0x4001)
    tet._library = lib
    tet._lock = threading.RLock()
    tet._closed = False
    tet.__del__()
    tet.__del__()
    assert events == ["free_search", "free_source", "free_plc", "free_tet"]


def test_verify_chart_partition_and_metric_adapt_2d_box_validate_shapes() -> None:
    """Reject mismatched chord and 2D-box arrays before C FFI invocation."""
    chords = _meshcore.CadFidelityChords(
        use_patch=np.array([0], dtype=np.int64),
        use_range=np.zeros((2, 2), dtype=np.float64),  # mismatched length
        loop_count=1,
        chord_use=np.zeros((0,), dtype=np.int64),
        chord_loop=np.zeros((0,), dtype=np.int64),
        chord_uv=np.zeros((0, 2, 2), dtype=np.float64),
        chord_range=np.zeros((0, 2), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="Use rows and ranges"):
        _meshcore.verify_chart_partition(
            1,
            np.zeros((1,), dtype=np.int32),
            np.zeros((1, 3, 2), dtype=np.float64),
            chords,
        )

    with pytest.raises(ValueError, match="scalar_metrics"):
        _meshcore.metric_adapt_2d_box(
            np.zeros((3, 2), dtype=np.float64),
            np.ones((2,), dtype=np.float64),  # wrong length
            np.arange(3, dtype=np.uint64),
            np.zeros((3,), dtype=np.int8),
            np.array([[0, 1, 2]], dtype=np.int64),
            np.array([0], dtype=np.uint64),
            np.array([[0, 1]], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int8),
            next_vertex_id=3,
            next_cell_id=1,
            lower=0.7,
        )

    with pytest.raises(OverflowError, match="next_vertex_id"):
        _meshcore.metric_adapt_2d_box(
            np.zeros((3, 2), dtype=np.float64),
            np.ones((3,), dtype=np.float64),
            np.arange(3, dtype=np.uint64),
            np.zeros((3,), dtype=np.int8),
            np.array([[0, 1, 2]], dtype=np.int64),
            np.array([0], dtype=np.uint64),
            np.array([[0, 1]], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int8),
            next_vertex_id=-1,
            next_cell_id=1,
            lower=0.7,
        )


def test_bvh_native_triangle_ray_intersect_contracts() -> None:
    """Verify phx_mc_bvh_query_rays Python wrapper validation and live execution."""
    from phydrax._bvh import BVHBuildPolicy, host_tree_arrays, prepare_bvh

    verts = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    tri_v = verts[tris]
    bvh = prepare_bvh(
        np.min(tri_v, axis=1) - 1e-12,
        np.max(tri_v, axis=1) + 1e-12,
        policy=BVHBuildPolicy(leaf_size=1),
    )
    tree = host_tree_arrays(bvh)
    origins = np.array([[0.0, 0.0, 2.0], [5.0, 5.0, 2.0]], dtype=np.float64)
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    with pytest.raises(ValueError, match="entity_ids"):
        _bvh_native.triangle_ray_intersect(
            tree, verts, tris, origins, directions, entity_ids=np.array([-1, 0])
        )
    with pytest.raises(TypeError, match="any_hit"):
        _bvh_native.triangle_ray_intersect(
            tree,
            verts,
            tris,
            origins,
            directions,
            any_hit=1,  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="max_distances"):
        _bvh_native.triangle_ray_intersect(
            tree, verts, tris, origins, directions, np.array([1.0], dtype=np.float64)
        )
    with pytest.raises(ValueError, match="parallelism"):
        _bvh_native.triangle_ray_intersect(
            tree, verts, tris, origins, directions, parallelism=0
        )

    if not _meshcore.meshcore_available():
        pytest.skip("phydrax-meshcore is not installed")

    hits = _bvh_native.triangle_ray_intersect(
        tree,
        verts,
        tris,
        origins,
        directions,
        np.array([10.0, 10.0], dtype=np.float64),
        entity_ids=np.array([3, 3], dtype=np.int32),
        parallelism=2,
    )
    assert hits.status.tolist() == [0, 1]
    assert int(hits.entity_ids[0]) == 3
    assert int(hits.tie_count[0]) == 2
    assert bool(hits.front_facing[0]) is True
    np.testing.assert_allclose(hits.distances[0], 2.0, atol=1e-12)
    np.testing.assert_allclose(hits.points[0], [0.0, 0.0, 0.0], atol=1e-12)

    any_hits = _bvh_native.triangle_ray_intersect(
        tree,
        verts,
        tris,
        origins,
        directions,
        any_hit=True,
        parallelism=1,
    )
    assert any_hits.status.tolist() == [0, 1]
    np.testing.assert_allclose(any_hits.distances[0], 2.0, atol=1e-12)
