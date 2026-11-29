#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Comprehensive tests for native h5py VTKHDF and CGNS/SIDS mesh codecs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from phydrax._external_resource import ResourceReadError
from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    FiniteElementSpec,
    PolyhedralBlock,
)
from phydrax.discretization._cell_complex import polyhedral_connectivity
from phydrax.discretization._reference_cell import reference_cell_topology
from phydrax.interchange._mesh_cgns import (
    CGNS_HEXA_8,
    CGNS_MIXED,
    CGNS_NFACE_N,
    CGNS_NGON_N,
    CGNS_TETRA_4,
    CgnsBoundaryCondition,
    CgnsGridConnectivity,
    CgnsInteropPolicy,
    CgnsOversetLink,
    CgnsPeriodicTransform,
    CgnsZoneData,
    read_cgns,
    write_cgns,
)
from phydrax.interchange._mesh_vtkhdf import (
    _geometry_element as vtk_geometry_element,
    read_vtkhdf,
    VTK_BIQUADRATIC_QUAD,
    VTK_BIQUADRATIC_QUADRATIC_WEDGE,
    VTK_LAGRANGE_CURVE,
    VTK_LAGRANGE_HEXAHEDRON,
    VTK_LAGRANGE_PYRAMID,
    VTK_LAGRANGE_QUADRILATERAL,
    VTK_LAGRANGE_TETRAHEDRON,
    VTK_LAGRANGE_TRIANGLE,
    VTK_LAGRANGE_WEDGE,
    VTK_POLYGON,
    VTK_POLYHEDRON,
    VTK_QUADRATIC_HEXAHEDRON,
    VTK_QUADRATIC_PYRAMID,
    VTK_QUADRATIC_QUAD,
    VTK_QUADRATIC_WEDGE,
    VTK_TRIQUADRATIC_HEXAHEDRON,
    VTK_TRIQUADRATIC_PYRAMID,
    VtkHdfInteropPolicy,
    VtkHdfTimeStep,
    write_vtkhdf,
)
from phydrax.interchange._report import AdapterStatus
from phydrax.meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
    RegionRole,
)
from phydrax.meshing._scope import MeshingEntityKind, MeshingScope
from phydrax.units import (
    CENTIMETER,
    FOOT,
    INCH,
    KELVIN,
    METER,
    MILLIMETER,
    PASCAL,
    UnitDefinition,
)


# ---------------------------------------------------------------------------
# Mesh & geometry fixture builders
# ---------------------------------------------------------------------------


def _curved_map(ref: np.ndarray, /) -> np.ndarray:
    """Smooth nonlinear quadratic/cubic-visible displacement on [0, 1]^d."""
    pts = np.asarray(ref, dtype=np.float64)
    dim = pts.shape[1]
    if dim == 1:
        x = pts[:, 0]
        return np.column_stack((x + 0.08 * x * (1.0 - x),))
    if dim == 2:
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack(
            (
                x + 0.06 * y * (1.0 - y) + 0.02 * x * y,
                y + 0.05 * x * (1.0 - x),
            )
        )
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return np.column_stack(
        (
            x + 0.04 * y * (1.0 - y) + 0.02 * z * (1.0 - z),
            y + 0.03 * x * (1.0 - x) + 0.015 * x * z,
            z + 0.05 * x * y * (1.0 - z),
        )
    )


def _single_cell_curved_mesh(
    cell_kind: str, order: int, *, serendipity: bool = False
) -> tuple[CellMesh, CellGeometrySpec]:
    topology = reference_cell_topology(cell_kind)
    corners = np.asarray(topology.vertices, dtype=np.float64)
    element = vtk_geometry_element(cell_kind, order, serendipity=serendipity)
    ref_nodes = np.asarray(element.reference_nodes, dtype=np.float64)
    phys_nodes = _curved_map(ref_nodes)
    phys_corners = _curved_map(corners)
    block = CellBlock(
        f"blk_{cell_kind}",
        cell_kind,
        np.arange(corners.shape[0], dtype=np.int32)[None, :],
        global_ids=np.asarray([10], dtype=np.int64),
    )
    mesh = CellMesh(
        phys_corners,
        (block,),
        vertex_global_ids=np.arange(100, 100 + corners.shape[0], dtype=np.int64),
    )
    route = np.arange(ref_nodes.shape[0], dtype=np.int32)[None, :]
    geo = CellGeometrySpec({block.name: element}, {block.name: route}, phys_nodes)
    return mesh, geo


def _two_cell_polyhedral_mesh() -> CellMesh:
    """Two face-sharing pentagonal prisms (5-gon caps + 5 quad sides each)."""
    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    ring_xy = np.column_stack((np.cos(angles), np.sin(angles)))
    coords = np.vstack(
        (
            np.column_stack((ring_xy, np.full((5,), 0.0, dtype=np.float64))),
            np.column_stack((ring_xy, np.full((5,), 1.0, dtype=np.float64))),
            np.column_stack((ring_xy, np.full((5,), 2.0, dtype=np.float64))),
        )
    )
    # Cell 0: rings 0..4 (z=0) and 5..9 (z=1). Outward loops!
    cell0_faces = (
        np.asarray([0, 4, 3, 2, 1], dtype=np.int32),
        np.asarray([5, 6, 7, 8, 9], dtype=np.int32),
        np.asarray([0, 1, 6, 5], dtype=np.int32),
        np.asarray([1, 2, 7, 6], dtype=np.int32),
        np.asarray([2, 3, 8, 7], dtype=np.int32),
        np.asarray([3, 4, 9, 8], dtype=np.int32),
        np.asarray([4, 0, 5, 9], dtype=np.int32),
    )
    # Cell 1: rings 5..9 (z=1) and 10..14 (z=2). Shared face [5,9,8,7,6] is reversed!
    cell1_faces = (
        np.asarray([5, 9, 8, 7, 6], dtype=np.int32),
        np.asarray([10, 11, 12, 13, 14], dtype=np.int32),
        np.asarray([5, 6, 11, 10], dtype=np.int32),
        np.asarray([6, 7, 12, 11], dtype=np.int32),
        np.asarray([7, 8, 13, 12], dtype=np.int32),
        np.asarray([8, 9, 14, 13], dtype=np.int32),
        np.asarray([9, 5, 10, 14], dtype=np.int32),
    )
    vids = np.arange(1000, 1015, dtype=np.int64)
    cids = np.asarray([42, 43], dtype=np.int64)
    conn = polyhedral_connectivity(
        (cell0_faces, cell1_faces),
        coords.shape[0],
        vertex_global_ids=vids,
        cell_global_ids=cids,
    )
    block = PolyhedralBlock(
        "pentagonal_prisms",
        np.asarray([list(range(0, 10)), list(range(5, 15))], dtype=np.int32),
        global_ids=cids,
    )
    return CellMesh(
        coords,
        (block,),
        vertex_global_ids=vids,
        polyhedral_connectivity=conn,
    )


def _two_hex_mesh(
    x_offset: float = 0.0, cell_id_start: int = 10, vertex_id_start: int = 100
) -> CellMesh:
    xs = np.asarray([0.0, 1.0, 2.0], dtype=np.float64) + x_offset
    ys = np.asarray([0.0, 1.0], dtype=np.float64)
    zs = np.asarray([0.0, 1.0], dtype=np.float64)
    pts = np.asarray([(x, y, z) for z in zs for y in ys for x in xs], dtype=np.float64)
    # Vertex index = x_i + 3*y_i + 6*z_i.
    hex0 = [0, 1, 4, 3, 6, 7, 10, 9]
    hex1 = [1, 2, 5, 4, 7, 8, 11, 10]
    block = CellBlock(
        "hexes",
        "hexahedron",
        np.asarray([hex0, hex1], dtype=np.int32),
        global_ids=np.asarray([cell_id_start, cell_id_start + 1], dtype=np.int64),
    )
    return CellMesh(
        pts,
        (block,),
        vertex_global_ids=np.arange(
            vertex_id_start, vertex_id_start + pts.shape[0], dtype=np.int64
        ),
    )


def _mixed_3d_mesh() -> CellMesh:
    """One prism sharing a triangle face with a tetrahedron and a quad face with a pyramid."""
    coords = np.asarray(
        [
            (0.0, 0.0, 0.0),  # 0
            (1.0, 0.0, 0.0),  # 1
            (0.0, 1.0, 0.0),  # 2
            (0.0, 0.0, 1.0),  # 3
            (1.0, 0.0, 1.0),  # 4
            (0.0, 1.0, 1.0),  # 5
            (0.25, 0.25, 2.0),  # 6 (tet apex above top tri 3,4,5)
            (0.5, -1.0, 0.5),  # 7 (pyramid apex on quad face 0,1,4,3)
        ],
        dtype=np.float64,
    )
    prism_block = CellBlock(
        "prisms",
        "prism",
        np.asarray([[0, 1, 2, 3, 4, 5]], dtype=np.int32),
        global_ids=np.asarray([0], dtype=np.int64),
    )
    tet_block = CellBlock(
        "tets",
        "tetrahedron",
        np.asarray([[3, 4, 5, 6]], dtype=np.int32),
        global_ids=np.asarray([1], dtype=np.int64),
    )
    pyr_block = CellBlock(
        "pyramids",
        "pyramid",
        np.asarray([[0, 1, 4, 3, 7]], dtype=np.int32),
        global_ids=np.asarray([2], dtype=np.int64),
    )
    return CellMesh(coords, (prism_block, tet_block, pyr_block))


def _mesh_scope(mesh: CellMesh, dimension: int, ids: np.ndarray) -> MeshingScope:
    eset = mesh.entity_set(dimension)
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        eset.entity_set_id,
        ids,
    )


# ---------------------------------------------------------------------------
# VTKHDF Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cell_kind", "expected_lagrange_type"),
    [
        ("interval", VTK_LAGRANGE_CURVE),
        ("triangle", VTK_LAGRANGE_TRIANGLE),
        ("quadrilateral", VTK_LAGRANGE_QUADRILATERAL),
        ("tetrahedron", VTK_LAGRANGE_TETRAHEDRON),
        ("hexahedron", VTK_LAGRANGE_HEXAHEDRON),
        ("prism", VTK_LAGRANGE_WEDGE),
        ("pyramid", VTK_LAGRANGE_PYRAMID),
    ],
)
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_vtkhdf_arbitrary_order_lagrange_roundtrip(
    tmp_path: Path, cell_kind: str, expected_lagrange_type: int, order: int
) -> None:
    mesh, geo = _single_cell_curved_mesh(cell_kind, order)
    policy = VtkHdfInteropPolicy(use_lagrange_for_quadratic=(order == 2))
    out_path = tmp_path / f"{cell_kind}_p{order}.vtkhdf"

    export = write_vtkhdf(out_path, mesh, policy, geometry=geo)
    assert export.report.status is AdapterStatus.LOSSLESS

    with h5py.File(out_path, "r") as handle:
        root = handle["VTKHDF"]
        assert isinstance(root, h5py.Group)
        assert bytes(root.attrs["Type"]) == b"UnstructuredGrid"
        types_ds = root["Types"]
        assert isinstance(types_ds, h5py.Dataset)
        written_type = int(np.asarray(types_ds[()])[0])
        if order >= 2:
            assert written_type == expected_lagrange_type

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.mesh.mesh_id == mesh.mesh_id
    assert imported.geometry is not None
    assert imported.geometry.geometry_layout_id == geo.geometry_layout_id

    # Verify curved physical mapping evaluates identically at an interior probe point.
    dim = reference_cell_topology(cell_kind).dimension
    probe = np.full((1, 1, dim), 0.25, dtype=np.float64)
    if cell_kind == "pyramid":
        probe = np.asarray([[[0.4, 0.45, 0.3]]], dtype=np.float64)
    expected_pt = geo.evaluate(mesh, np.asarray([10], dtype=np.int64), probe)
    actual_pt = imported.geometry.evaluate(
        imported.mesh, np.asarray([10], dtype=np.int64), probe
    )
    np.testing.assert_allclose(actual_pt, expected_pt, rtol=0.0, atol=1.0e-12)


@pytest.mark.parametrize(
    ("cell_kind", "serendipity", "expected_vtk_type"),
    [
        ("quadrilateral", True, VTK_QUADRATIC_QUAD),
        ("hexahedron", True, VTK_QUADRATIC_HEXAHEDRON),
        ("prism", True, VTK_QUADRATIC_WEDGE),
        ("pyramid", True, VTK_QUADRATIC_PYRAMID),
        ("quadrilateral", False, VTK_BIQUADRATIC_QUAD),
        ("hexahedron", False, VTK_TRIQUADRATIC_HEXAHEDRON),
        ("prism", False, VTK_BIQUADRATIC_QUADRATIC_WEDGE),
        ("pyramid", False, VTK_TRIQUADRATIC_PYRAMID),
    ],
)
def test_vtkhdf_quadratic_and_serendipity_p2_roundtrip(
    tmp_path: Path, cell_kind: str, serendipity: bool, expected_vtk_type: int
) -> None:
    mesh, geo = _single_cell_curved_mesh(cell_kind, 2, serendipity=serendipity)
    policy = VtkHdfInteropPolicy(use_lagrange_for_quadratic=False)
    out_path = tmp_path / f"{cell_kind}_{'ser' if serendipity else 'full'}_p2.vtkhdf"

    write_vtkhdf(out_path, mesh, policy, geometry=geo)
    with h5py.File(out_path, "r") as handle:
        types_ds = handle["VTKHDF"]["Types"]
        assert isinstance(types_ds, h5py.Dataset)
        assert int(np.asarray(types_ds[()])[0]) == expected_vtk_type

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.mesh.mesh_id == mesh.mesh_id
    assert imported.geometry is not None

    # Verify Kronecker delta & partition of unity on serendipity/quadratic elements.
    dim = reference_cell_topology(cell_kind).dimension
    probe = np.full((1, 1, dim), 0.3, dtype=np.float64)
    if cell_kind == "pyramid":
        probe = np.asarray([[[0.42, 0.38, 0.25]]], dtype=np.float64)
    expected_pt = geo.evaluate(mesh, np.asarray([10], dtype=np.int64), probe)
    actual_pt = imported.geometry.evaluate(
        imported.mesh, np.asarray([10], dtype=np.int64), probe
    )
    np.testing.assert_allclose(actual_pt, expected_pt, rtol=0.0, atol=1.0e-12)


@pytest.mark.parametrize("encoding", ["face_stream", "explicit_faces"])
def test_vtkhdf_native_polyhedron_roundtrip(tmp_path: Path, encoding: str) -> None:
    mesh = _two_cell_polyhedral_mesh()
    policy = VtkHdfInteropPolicy(
        polyhedron_encoding="face_stream"
        if encoding == "face_stream"
        else "explicit_faces"
    )
    out_path = tmp_path / f"polyhedra_{encoding}.vtkhdf"

    export = write_vtkhdf(out_path, mesh, policy)
    assert export.report.status is AdapterStatus.LOSSLESS

    with h5py.File(out_path, "r") as handle:
        root = handle["VTKHDF"]
        assert isinstance(root, h5py.Group)
        np.testing.assert_array_equal(np.asarray(root.attrs["Version"]), [2, 3])
        types = np.asarray(root["Types"][()])
        np.testing.assert_array_equal(types, [VTK_POLYHEDRON, VTK_POLYHEDRON])
        if encoding == "explicit_faces":
            assert "FaceOffsets" in root
            assert "FaceConnectivity" in root
            assert "PolyhedronToFaces" in root

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.mesh.mesh_id == mesh.mesh_id
    assert imported.mesh.topology_id == mesh.topology_id


def test_vtkhdf_polygon_roundtrip(tmp_path: Path) -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    coords = np.column_stack((np.cos(angles), np.sin(angles)))
    block = CellBlock(
        "pentagons",
        "polygon",
        np.asarray([[0, 1, 2, 3, 4]], dtype=np.int32),
        global_ids=np.asarray([7], dtype=np.int64),
    )
    mesh = CellMesh(coords, (block,))
    policy = VtkHdfInteropPolicy()
    out_path = tmp_path / "pentagon.vtkhdf"

    write_vtkhdf(out_path, mesh, policy)
    with h5py.File(out_path, "r") as handle:
        np.testing.assert_array_equal(
            np.asarray(handle["VTKHDF"]["Types"][()]), [VTK_POLYGON]
        )

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.mesh.mesh_id == mesh.mesh_id


def test_vtkhdf_multi_partition_distributed_roundtrip(tmp_path: Path) -> None:
    mesh = _two_hex_mesh()
    policy = VtkHdfInteropPolicy()
    vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    cids = np.asarray(mesh.blocks[0].global_ids, dtype=np.int64)
    v_attr = MeshAttribute(
        "temperature",
        MeshAttributeRole.USER,
        _mesh_scope(mesh, 0, vids),
        np.linspace(300.0, 400.0, vids.size, dtype=np.float64),
        unit=KELVIN,
    )
    c_attr = MeshAttribute(
        "pressure",
        MeshAttributeRole.USER,
        _mesh_scope(mesh, 3, cids),
        np.asarray([101325.0, 102500.0], dtype=np.float64),
        unit=PASCAL,
    )
    out_path = tmp_path / "distributed.vtkhdf"

    export = write_vtkhdf(
        out_path,
        mesh,
        policy,
        attributes=(v_attr, c_attr),
        partitions=np.asarray([0, 1], dtype=np.int32),
    )
    assert export.partition_count == 2
    assert export.report.status is AdapterStatus.LOSSLESS

    with h5py.File(out_path, "r") as handle:
        root = handle["VTKHDF"]
        assert isinstance(root, h5py.Group)
        np.testing.assert_array_equal(np.asarray(root["NumberOfPoints"][()]), [8, 8])
        np.testing.assert_array_equal(np.asarray(root["NumberOfCells"][()]), [1, 1])
        np.testing.assert_array_equal(
            np.asarray(root["NumberOfConnectivityIds"][()]), [8, 8]
        )
        # Multi-partition Offsets has len = M + n_parts = 2 + 2 = 4.
        assert np.asarray(root["Offsets"][()]).shape == (4,)

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert len(imported.partitions) == 2
    assert imported.partitions[0].point_count == 8
    assert imported.partitions[1].point_offset == 8
    assert imported.mesh.coordinates.shape == mesh.coordinates.shape
    assert imported.mesh.topology_id == mesh.topology_id
    assert imported.mesh.mesh_id == mesh.mesh_id
    attr_by_name = {item.name: item for item in imported.attributes}
    np.testing.assert_allclose(
        np.asarray(attr_by_name["temperature"].values), np.asarray(v_attr.values)
    )
    np.testing.assert_allclose(
        np.asarray(attr_by_name["pressure"].values), np.asarray(c_attr.values)
    )


def test_vtkhdf_transient_static_topology_steps(tmp_path: Path) -> None:
    mesh = _two_hex_mesh()
    vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    cids = np.asarray(mesh.blocks[0].global_ids, dtype=np.int64)
    steps: list[VtkHdfTimeStep] = []
    for t in (0.0, 0.5, 1.0):
        t_attr = MeshAttribute(
            "temperature",
            MeshAttributeRole.USER,
            _mesh_scope(mesh, 0, vids),
            np.full((vids.size,), 300.0 + 10.0 * t, dtype=np.float64),
            unit=KELVIN,
        )
        p_attr = MeshAttribute(
            "pressure",
            MeshAttributeRole.USER,
            _mesh_scope(mesh, 3, cids),
            np.asarray([1000.0 + 50.0 * t, 2000.0 + 50.0 * t], dtype=np.float64),
            unit=PASCAL,
        )
        steps.append(VtkHdfTimeStep(t, mesh, attributes=(t_attr, p_attr)))

    policy = VtkHdfInteropPolicy()
    out_path = tmp_path / "transient_static.vtkhdf"
    export = write_vtkhdf(out_path, mesh, policy, time_steps=steps)
    assert export.step_count == 3
    assert export.report.status is AdapterStatus.LOSSLESS

    with h5py.File(out_path, "r") as handle:
        steps_grp = handle["VTKHDF"]["Steps"]
        assert isinstance(steps_grp, h5py.Group)
        assert int(steps_grp.attrs["NSteps"]) == 3
        np.testing.assert_allclose(np.asarray(steps_grp["Values"][()]), [0.0, 0.5, 1.0])
        np.testing.assert_array_equal(
            np.asarray(steps_grp["PointOffsets"][()]), [0, 0, 0]
        )
        np.testing.assert_array_equal(
            np.asarray(steps_grp["PointDataOffsets"]["temperature"][()]), [0, 12, 24]
        )

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert len(imported.time_steps) == 3
    for step_in, step_out in zip(steps, imported.time_steps, strict=True):
        assert step_out.time == pytest.approx(step_in.time)
        assert step_out.mesh.mesh_id == mesh.mesh_id
        in_map = {a.name: a for a in step_in.attributes}
        out_map = {a.name: a for a in step_out.attributes}
        for name in ("temperature", "pressure"):
            np.testing.assert_allclose(
                np.asarray(out_map[name].values), np.asarray(in_map[name].values)
            )


def test_vtkhdf_transient_evolving_topology_steps(tmp_path: Path) -> None:
    mesh_t0 = _two_hex_mesh(x_offset=0.0, cell_id_start=10, vertex_id_start=100)
    mesh_t1 = _mixed_3d_mesh()
    cids0 = np.asarray(mesh_t0.blocks[0].global_ids, dtype=np.int64)
    cids1 = np.concatenate(
        tuple(np.asarray(b.global_ids, dtype=np.int64) for b in mesh_t1.blocks)
    )
    step0 = VtkHdfTimeStep(
        0.0,
        mesh_t0,
        attributes=(
            MeshAttribute(
                "density",
                MeshAttributeRole.USER,
                _mesh_scope(mesh_t0, 3, cids0),
                np.asarray([1.1, 1.2], dtype=np.float64),
            ),
        ),
    )
    step1 = VtkHdfTimeStep(
        1.5,
        mesh_t1,
        attributes=(
            MeshAttribute(
                "density",
                MeshAttributeRole.USER,
                _mesh_scope(mesh_t1, 3, cids1),
                np.asarray([2.1, 2.2, 2.3], dtype=np.float64),
            ),
        ),
    )
    policy = VtkHdfInteropPolicy()
    out_path = tmp_path / "transient_evolving.vtkhdf"
    export = write_vtkhdf(out_path, mesh_t0, policy, time_steps=(step0, step1))
    assert export.step_count == 2

    imported = read_vtkhdf(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert len(imported.time_steps) == 2
    assert imported.time_steps[0].mesh.mesh_id == mesh_t0.mesh_id
    assert imported.time_steps[1].mesh.mesh_id == mesh_t1.mesh_id
    assert imported.time_steps[1].time == pytest.approx(1.5)
    np.testing.assert_allclose(
        np.asarray(imported.time_steps[1].attributes[0].values),
        np.asarray([2.1, 2.2, 2.3], dtype=np.float64),
    )


def _write_external_temporal_vtkhdf(path: Path, *, moving: bool) -> None:
    """Independent layout: two unequal partitions, with one shared point ID."""
    geometry_count = 3 if moving else 1
    points = np.asarray(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0],
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
            [-1, -1, 0],
        ],
        dtype=np.float64,
    )
    point_ids = np.asarray([80, 20, 60, 40, 80, 10, 90, 70, 30], dtype=np.int64)
    cell_ids = np.asarray([130, 110, 120], dtype=np.int64)
    with h5py.File(path, "w") as handle:
        root = handle.create_group("VTKHDF")
        root.attrs["Version"] = [2, 1]
        root.attrs["Type"] = np.bytes_("UnstructuredGrid")
        root.create_dataset("NumberOfPoints", data=[4, 5] * geometry_count)
        root.create_dataset("NumberOfCells", data=[1, 2] * geometry_count)
        root.create_dataset("NumberOfConnectivityIds", data=[4, 8] * geometry_count)
        root.create_dataset(
            "Points",
            data=np.concatenate([points + [10 * i, 0, 0] for i in range(geometry_count)]),
        )
        root.create_dataset("Types", data=np.full(3 * geometry_count, 10, np.uint8))
        root.create_dataset("Offsets", data=[0, 4, 0, 4, 8] * geometry_count)
        # Both tetrahedra in partition 1 have positive volume. Their shared
        # face (local points 1, 2, 3) is traversed in opposite directions.
        root.create_dataset(
            "Connectivity", data=[0, 1, 2, 3, 0, 2, 1, 3, 4, 1, 2, 3] * geometry_count
        )
        point_data = root.create_group("PointData")
        cell_data = root.create_group("CellData")
        point_data.create_dataset(
            "phydrax_point_global_ids",
            data=np.concatenate([point_ids + 100 * i for i in range(geometry_count)]),
        )
        cell_data.create_dataset(
            "phydrax_cell_global_ids",
            data=np.concatenate([cell_ids + 200 * i for i in range(geometry_count)]),
        )
        point_rows = np.arange(20, dtype=np.float64)
        velocity = np.column_stack((point_rows, point_rows + 100, -point_rows))
        velocity[:2, :] = np.nan  # Unselected leading rows do not affect field loss.
        point_data.create_dataset("velocity", data=velocity)
        point_data.create_dataset("temperature", data=np.arange(9 * geometry_count))
        cell_rows = np.arange(7, dtype=np.float64)
        cell_data.create_dataset(
            "traction", data=np.column_stack((cell_rows, 50 - cell_rows))
        )
        cell_data.create_dataset("pressure", data=np.arange(3 * geometry_count))
        # Only the middle time step sees the non-finite value.
        cell_data.create_dataset("quality", data=[1.0, 2.0, 3.0, np.nan, 5.0, 6.0])

        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = 3
        steps.create_dataset("Values", data=[0.0, 0.25, 2.5])
        geometry_indices = np.arange(3) if moving else np.zeros(3, dtype=np.int64)
        steps.create_dataset("NumberOfParts", data=[2, 2, 2])
        for name, stride in (
            ("PartOffsets", 2),
            ("PointOffsets", 9),
            ("CellOffsets", 3),
            ("ConnectivityIdOffsets", 12),
        ):
            steps.create_dataset(name, data=stride * geometry_indices)
        steps.create_group("PointDataOffsets").create_dataset(
            "velocity", data=[11, 2, 11]
        )
        cell_offsets = steps.create_group("CellDataOffsets")
        cell_offsets.create_dataset("traction", data=[1, 4, 1])
        cell_offsets.create_dataset("quality", data=[0, 3, 0])


@pytest.mark.parametrize("moving", [False, True], ids=["static", "moving"])
def test_vtkhdf_external_temporal_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moving: bool
) -> None:
    path = tmp_path / "external-temporal.vtkhdf"
    _write_external_temporal_vtkhdf(path, moving=moving)

    selections: dict[str, list[Any]] = {}
    getitem = h5py.Dataset.__getitem__

    def track_selection(dataset: h5py.Dataset, key: Any) -> Any:
        name = dataset.name
        if name.startswith(
            (
                "/VTKHDF/PointData/",
                "/VTKHDF/CellData/",
                "/VTKHDF/Steps/PointDataOffsets/",
                "/VTKHDF/Steps/CellDataOffsets/",
            )
        ):
            selections.setdefault(name.removeprefix("/VTKHDF/"), []).append(key)
        return getitem(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track_selection)
    imported = read_vtkhdf(
        path, VtkHdfInteropPolicy(allow_lossy=True), trusted_root=tmp_path
    )
    assert imported.report.status is AdapterStatus.DECLARED_LOSS
    assert [loss.path for loss in imported.report.losses] == ["CellData.quality"]
    assert [waiver.loss_id for waiver in imported.report.waivers] == [
        imported.report.losses[0].loss_id
    ]
    assert len(imported.time_steps) == 3
    assert imported.mesh.mesh_id == imported.time_steps[0].mesh.mesh_id
    assert [attr.attribute_id for attr in imported.attributes] == [
        attr.attribute_id for attr in imported.time_steps[0].attributes
    ]

    # Mesh IDs follow the first occurrence; PointData dedup selects the last
    # raw tuple for a shared ID, then fields are sorted by scope ID.
    point_ids = np.asarray([80, 20, 60, 40, 10, 90, 70, 30])
    point_rows = np.asarray([5, 1, 8, 3, 2, 7, 4, 6])
    cell_ids = np.asarray([110, 120, 130])
    cell_rows = np.asarray([1, 2, 0])
    for i, step in enumerate(imported.time_steps):
        assert step.time == [0.0, 0.25, 2.5][i]
        assert [(part.point_count, part.cell_count) for part in step.partitions] == [
            (4, 1),
            (5, 2),
        ]
        geometry_index = i if moving else 0
        np.testing.assert_array_equal(
            step.mesh.coordinates[0], [10 * geometry_index, 0, 0]
        )
        np.testing.assert_array_equal(
            step.mesh.vertex_global_ids, point_ids + 100 * geometry_index
        )
        np.testing.assert_array_equal(
            np.sort(np.concatenate([block.global_ids for block in step.mesh.blocks])),
            cell_ids + 200 * geometry_index,
        )
        attrs = {attr.name: attr for attr in step.attributes}
        if i != 1:
            np.testing.assert_array_equal(attrs.pop("quality").values, [2.0, 3.0, 1.0])
        assert set(attrs) == {"temperature", "velocity", "pressure", "traction"}
        for name in ("temperature", "velocity"):
            np.testing.assert_array_equal(
                attrs[name].scope.entity_ids, np.sort(point_ids) + 100 * geometry_index
            )
        for name in ("pressure", "traction"):
            np.testing.assert_array_equal(
                attrs[name].scope.entity_ids, cell_ids + 200 * geometry_index
            )
        rows_v = point_rows + [11, 2, 11][i]
        rows_t = cell_rows + [1, 4, 1][i]
        np.testing.assert_array_equal(
            attrs["velocity"].values, np.column_stack((rows_v, rows_v + 100, -rows_v))
        )
        np.testing.assert_array_equal(
            attrs["traction"].values, np.column_stack((rows_t, 50 - rows_t))
        )
        np.testing.assert_array_equal(
            attrs["temperature"].values, point_rows + 9 * geometry_index
        )
        np.testing.assert_array_equal(
            attrs["pressure"].values, cell_rows + 3 * geometry_index
        )

    assert selections["Steps/PointDataOffsets/velocity"] == [()]
    assert selections["Steps/CellDataOffsets/traction"] == [()]
    assert selections["PointData/velocity"] == [
        (slice(start, start + 9), Ellipsis) for start in [11, 2, 11]
    ]
    assert selections["CellData/traction"] == [
        (slice(start, start + 3), Ellipsis) for start in [1, 4, 1]
    ]
    for fallback_field, id_field, count in (
        ("PointData/temperature", "PointData/phydrax_point_global_ids", 9),
        ("CellData/pressure", "CellData/phydrax_cell_global_ids", 3),
    ):
        geometry_spans = [(slice(i * count, (i + 1) * count), Ellipsis) for i in range(3)]
        assert selections[fallback_field] == (geometry_spans if moving else [()])
        assert selections[id_field] == (
            [geometry_spans[0], *geometry_spans] if moving else [()]
        )


@pytest.mark.parametrize(
    ("dataset_path", "replacement", "diagnostic"),
    [
        (
            "Steps/PointDataOffsets/velocity",
            [11, 2],
            "PointDataOffsets/velocity.*must have shape",
        ),
        (
            "Steps/CellDataOffsets/traction",
            [[1], [4], [1]],
            "CellDataOffsets/traction.*must have shape",
        ),
        (
            "Steps/PointDataOffsets/velocity",
            [11.0, 2.0, 11.0],
            "PointDataOffsets/velocity.*must be integer",
        ),
        (
            "Steps/PointDataOffsets/velocity",
            np.asarray([11, 2**64 - 20, 11], dtype=np.uint64),
            "PointDataOffsets/velocity.*exceeds signed int64 range",
        ),
        (
            "Steps/PointDataOffsets/velocity",
            [-20, 2, 11],
            r"PointData/velocity.*span \[-20, -11\)",
        ),
        (
            "Steps/PointDataOffsets/velocity",
            [12, 2, 11],
            r"PointData/velocity.*span \[12, 21\)",
        ),
        ("PointData/velocity", 0.0, "PointData/velocity.*outside its row extent"),
        ("CellData/pressure", np.arange(8), r"CellData/pressure.*span \[6, 9\)"),
        (
            "PointData/phydrax_point_global_ids",
            np.arange(27.0),
            "PointData/phydrax_point_global_ids.*must be integer",
        ),
        (
            "PointData/phydrax_point_global_ids",
            np.arange(27).reshape(27, 1),
            "PointData/phydrax_point_global_ids.*must be 1D",
        ),
        (
            "CellData/phydrax_cell_global_ids",
            np.arange(2),
            r"CellData/phydrax_cell_global_ids.*span \[0, 3\)",
        ),
        (
            "CellData/phydrax_cell_global_ids",
            np.arange(8),
            r"CellData/phydrax_cell_global_ids.*span \[6, 9\)",
        ),
    ],
)
def test_vtkhdf_external_temporal_malformed_spans(
    tmp_path: Path, dataset_path: str, replacement: Any, diagnostic: str
) -> None:
    path = tmp_path / "external-temporal-invalid.vtkhdf"
    _write_external_temporal_vtkhdf(path, moving=True)
    with h5py.File(path, "r+") as handle:
        root = handle["VTKHDF"]
        del root[dataset_path]
        root.create_dataset(dataset_path, data=replacement)
    with pytest.raises(ResourceReadError, match=diagnostic) as error:
        read_vtkhdf(path, VtkHdfInteropPolicy(), trusted_root=tmp_path)
    assert error.value.reason == "malformed"


@pytest.mark.parametrize("virtual", [False, True], ids=["external-link", "virtual"])
def test_vtkhdf_external_temporal_link_and_virtual_refusal(
    tmp_path: Path, virtual: bool
) -> None:
    path = tmp_path / "external-temporal.vtkhdf"
    source = tmp_path / "external-source.h5"
    _write_external_temporal_vtkhdf(path, moving=True)
    with h5py.File(source, "w") as handle:
        handle.create_dataset("vectors", data=np.zeros((20, 3)))
    with h5py.File(path, "r+") as handle:
        point_data = handle["VTKHDF/PointData"]
        del point_data["velocity"]
        if virtual:
            layout = h5py.VirtualLayout(shape=(20, 3), dtype=np.float64)
            layout[:, :] = h5py.VirtualSource(str(source), "vectors", shape=(20, 3))
            point_data.create_virtual_dataset("velocity", layout)
        else:
            point_data["velocity"] = h5py.ExternalLink(str(source), "/vectors")
    with pytest.raises(
        ResourceReadError, match="virtual datasets|external links"
    ) as error:
        read_vtkhdf(path, VtkHdfInteropPolicy(), trusted_root=tmp_path)
    assert error.value.reason == "policy"


def test_vtkhdf_coordinate_contract_and_organization_lossless_roundtrip(
    tmp_path: Path,
) -> None:
    mesh = _two_hex_mesh()
    contract = SpatialCoordinateContract(
        MILLIMETER,
        length_coordinate_kind="physical",
        coordinate_system="cartesian",
        reference_frame="cad_assembly",
    )
    policy = VtkHdfInteropPolicy(contract)
    cids = np.asarray(mesh.blocks[0].global_ids, dtype=np.int64)
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    zone_fluid = MeshZone(
        "fluid_region",
        MeshZoneRole.REGION,
        _mesh_scope(mesh, 3, cids[:1]),
        material_id="water",
        region_role=RegionRole.FLUID,
    )
    zone_solid = MeshZone(
        "solid_region",
        MeshZoneRole.REGION,
        _mesh_scope(mesh, 3, cids[1:]),
        material_id="copper",
        region_role=RegionRole.SOLID,
    )
    label = MeshLabel("all_cells", _mesh_scope(mesh, 3, cids))
    patch = MeshPatch(
        "wall_patch",
        _mesh_scope(mesh, 2, face_ids[:2]),
        connected=True,
        adjacent_zone_ids=(zone_fluid.zone_id,),
    )
    face_attr = MeshAttribute(
        "heat_flux",
        MeshAttributeRole.USER,
        _mesh_scope(mesh, 2, face_ids[:2]),
        np.asarray([12.5, 18.0], dtype=np.float64),
    )
    out_path = tmp_path / "org.vtkhdf"
    export = write_vtkhdf(
        out_path,
        mesh,
        policy,
        attributes=(face_attr,),
        zones=(zone_fluid, zone_solid),
        labels=(label,),
        patches=(patch,),
    )
    assert export.report.status is AdapterStatus.LOSSLESS

    imported = read_vtkhdf(out_path, VtkHdfInteropPolicy())
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.coordinate_contract.spatial_id == contract.spatial_id
    assert imported.mesh.mesh_id == mesh.mesh_id
    assert tuple(z.zone_id for z in imported.zones) == (
        zone_fluid.zone_id,
        zone_solid.zone_id,
    )
    assert imported.labels[0].label_id == label.label_id
    assert imported.patches[0].patch_id == patch.patch_id
    assert imported.attributes[0].attribute_id == face_attr.attribute_id


def test_vtkhdf_external_file_and_limit_and_corruption_refusal(tmp_path: Path) -> None:
    # 1. Pure external VTKHDF without any Phydrax metadata.
    ext_path = tmp_path / "external.vtkhdf"
    with h5py.File(ext_path, "w") as handle:
        root = handle.create_group("VTKHDF")
        root.attrs["Version"] = np.asarray([2, 1], dtype=np.int64)
        root.attrs["Type"] = np.bytes_(b"UnstructuredGrid")
        root.create_dataset("NumberOfPoints", data=np.asarray([4], dtype=np.int64))
        root.create_dataset("NumberOfCells", data=np.asarray([1], dtype=np.int64))
        root.create_dataset(
            "NumberOfConnectivityIds", data=np.asarray([4], dtype=np.int64)
        )
        root.create_dataset(
            "Points",
            data=np.asarray(
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float64
            ),
        )
        root.create_dataset("Types", data=np.asarray([10], dtype=np.uint8))
        root.create_dataset("Offsets", data=np.asarray([0, 4], dtype=np.int64))
        root.create_dataset("Connectivity", data=np.asarray([0, 1, 2, 3], dtype=np.int64))
        pd = root.create_group("PointData")
        pd.create_dataset("phi", data=np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64))

    imported = read_vtkhdf(ext_path, VtkHdfInteropPolicy(), trusted_root=tmp_path)
    assert imported.report.valid
    assert imported.report.status is AdapterStatus.DECLARED_LOSS
    assert imported.mesh.coordinates.shape == (4, 3)
    assert imported.attributes[0].name == "phi"

    # 2. HDF5 object limit refusal.
    tight_policy = VtkHdfInteropPolicy(maximum_objects=3)
    with pytest.raises(ResourceReadError):
        read_vtkhdf(ext_path, tight_policy, trusted_root=tmp_path)

    # 3. Vertex limit refusal.
    tiny_verts = VtkHdfInteropPolicy(maximum_vertices=2)
    with pytest.raises(ResourceReadError):
        read_vtkhdf(ext_path, tiny_verts, trusted_root=tmp_path)

    # 4. Corrupted non-HDF5 file refusal.
    corrupt_path = tmp_path / "corrupt.vtkhdf"
    corrupt_path.write_bytes(b"not a valid hdf5 file payload at all")
    with pytest.raises(ResourceReadError):
        read_vtkhdf(corrupt_path, VtkHdfInteropPolicy(), trusted_root=tmp_path)

    # 5. Wrong Type attribute refusal.
    wrong_type = tmp_path / "imagedata.vtkhdf"
    with h5py.File(wrong_type, "w") as handle:
        root = handle.create_group("VTKHDF")
        root.attrs["Version"] = np.asarray([2, 1], dtype=np.int64)
        root.attrs["Type"] = np.bytes_(b"ImageData")
    with pytest.raises(ResourceReadError):
        read_vtkhdf(wrong_type, VtkHdfInteropPolicy(), trusted_root=tmp_path)


# ---------------------------------------------------------------------------
# CGNS/SIDS HDF5 Tests
# ---------------------------------------------------------------------------


def test_cgns_multizone_unstructured_bc_periodic_overset_and_solutions(
    tmp_path: Path,
) -> None:
    mesh_a = _two_hex_mesh(x_offset=0.0, cell_id_start=0, vertex_id_start=0)
    mesh_b = _mixed_3d_mesh()

    face_ids_a = np.asarray(mesh_a.entity_set(2).entity_ids, dtype=np.int64)
    vids_a = np.asarray(mesh_a.vertex_global_ids, dtype=np.int64)
    cids_a = np.asarray(mesh_a.blocks[0].global_ids, dtype=np.int64)

    bc_wall = CgnsBoundaryCondition(
        "wall_bottom",
        "BCWall",
        "FaceCenter",
        MeshPatch("wall_bottom", _mesh_scope(mesh_a, 2, face_ids_a[:2])),
    )
    bc_inflow = CgnsBoundaryCondition(
        "inlet_nodes",
        "BCInflow",
        "Vertex",
        MeshPatch("inlet_nodes", _mesh_scope(mesh_a, 0, vids_a[:4])),
    )
    periodic_conn = CgnsGridConnectivity(
        "periodic_x",
        "ZoneA",
        "Abutting",
        "Vertex",
        np.asarray([0, 3, 6, 9], dtype=np.int64),
        np.asarray([2, 5, 8, 11], dtype=np.int64),
        periodic=CgnsPeriodicTransform(
            rotation_center=(0.0, 0.5, 0.5),
            rotation_angle=(0.0, 0.0, 0.0),
            translation=(2.0, 0.0, 0.0),
        ),
    )
    overset_conn = CgnsGridConnectivity(
        "chimera_b_to_a",
        "ZoneA",
        "Overset",
        "CellCenter",
        np.asarray([0, 1], dtype=np.int64),
        np.asarray([0, 1], dtype=np.int64),
        overset=CgnsOversetLink(
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([[0.25, 0.25, 0.5], [0.1, 0.4, 0.5]], dtype=np.float64),
        ),
    )
    abutting_conn = CgnsGridConnectivity(
        "interface_a_b",
        "ZoneB",
        "Abutting1to1",
        "Vertex",
        np.asarray([2, 5], dtype=np.int64),
        np.asarray([0, 2], dtype=np.int64),
    )

    vel_attr = MeshAttribute(
        "velocity",
        MeshAttributeRole.USER,
        _mesh_scope(mesh_a, 0, vids_a),
        np.column_stack(
            (np.ones(vids_a.size), np.zeros(vids_a.size), np.zeros(vids_a.size))
        ),
    )
    press_attr = MeshAttribute(
        "pressure",
        MeshAttributeRole.USER,
        _mesh_scope(mesh_a, 3, cids_a),
        np.asarray([101325.0, 101800.0], dtype=np.float64),
        unit=PASCAL,
    )

    zone_a = CgnsZoneData(
        "ZoneA",
        mesh_a,
        attributes=(vel_attr, press_attr),
        boundary_conditions=(bc_wall, bc_inflow),
        connectivities=(periodic_conn, abutting_conn),
    )
    zone_b = CgnsZoneData(
        "ZoneB",
        mesh_b,
        connectivities=(overset_conn,),
    )

    policy = CgnsInteropPolicy(SpatialCoordinateContract(METER))
    out_path = tmp_path / "multizone.cgns"
    export = write_cgns(out_path, (zone_a, zone_b), policy, base_name="FluidBase")
    assert export.zone_count == 2
    assert export.report.status is AdapterStatus.LOSSLESS

    # Verify official CGNS/HDF5 node conventions directly on disk.
    with h5py.File(out_path, "r") as handle:
        assert bytes(handle.attrs["format"]) == b"IEEE_LITTLE_32"
        ver_grp = handle["CGNSLibraryVersion"]
        assert isinstance(ver_grp, h5py.Group)
        assert bytes(ver_grp.attrs["label"]) == b"CGNSLibraryVersion_t"
        ver_ds = ver_grp[" data"]
        assert isinstance(ver_ds, h5py.Dataset)
        np.testing.assert_allclose(np.asarray(ver_ds[()]), [4.4], rtol=0.0, atol=1.0e-5)

    imported = read_cgns(out_path, policy, trusted_root=tmp_path)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.base_name == "FluidBase"
    assert len(imported.zones) == 2

    za, zb = imported.zones
    assert za.name == "ZoneA"
    assert za.mesh.mesh_id == mesh_a.mesh_id
    assert zb.name == "ZoneB"
    assert zb.mesh.mesh_id == mesh_b.mesh_id

    # Verify boundary conditions -> MeshPatch mapping.
    bcs_by_name = {bc.name: bc for bc in za.boundary_conditions}
    assert bcs_by_name["wall_bottom"].bc_type == "BCWall"
    assert bcs_by_name["wall_bottom"].grid_location == "FaceCenter"
    assert bcs_by_name["wall_bottom"].patch.patch_id == bc_wall.patch.patch_id
    assert bcs_by_name["inlet_nodes"].bc_type == "BCInflow"
    assert bcs_by_name["inlet_nodes"].patch.patch_id == bc_inflow.patch.patch_id

    # Verify periodic, abutting, and overset connectivities.
    conns_a = {c.name: c for c in za.connectivities}
    assert conns_a["periodic_x"].periodic == periodic_conn.periodic
    assert conns_a["interface_a_b"].connectivity_kind == "Abutting1to1"
    assert zb.connectivities[0].connectivity_kind == "Overset"
    assert zb.connectivities[0].overset is not None
    np.testing.assert_allclose(
        np.asarray(zb.connectivities[0].overset.interpolants),
        np.asarray([[0.25, 0.25, 0.5], [0.1, 0.4, 0.5]], dtype=np.float64),
    )

    # Verify FlowSolution vertex and cell attributes.
    attrs_a = {a.name: a for a in za.attributes}
    np.testing.assert_allclose(
        np.asarray(attrs_a["velocity"].values), np.asarray(vel_attr.values)
    )
    np.testing.assert_allclose(
        np.asarray(attrs_a["pressure"].values), np.asarray(press_attr.values)
    )
    assert attrs_a["pressure"].unit == PASCAL


@pytest.mark.parametrize(
    ("cell_kind", "order", "serendipity"),
    [
        ("interval", 1, False),
        ("interval", 2, False),
        ("triangle", 2, False),
        ("triangle", 3, False),
        ("quadrilateral", 2, True),
        ("quadrilateral", 2, False),
        ("quadrilateral", 3, False),
        ("tetrahedron", 2, False),
        ("tetrahedron", 3, False),
        ("hexahedron", 2, True),
        ("hexahedron", 2, False),
        ("hexahedron", 3, False),
        ("prism", 2, True),
        ("prism", 2, False),
        ("prism", 3, False),
        ("pyramid", 2, True),
        ("pyramid", 2, False),
        ("pyramid", 3, False),
    ],
)
def test_cgns_high_order_and_serendipity_roundtrip(
    tmp_path: Path, cell_kind: str, order: int, serendipity: bool
) -> None:
    mesh, geo = _single_cell_curved_mesh(cell_kind, order, serendipity=serendipity)
    zone = CgnsZoneData("CurvedZone", mesh, geometry=geo)
    policy = CgnsInteropPolicy()
    out_path = tmp_path / f"cgns_{cell_kind}_p{order}_{int(serendipity)}.cgns"

    export = write_cgns(out_path, zone, policy)
    assert export.report.status is AdapterStatus.LOSSLESS

    imported = read_cgns(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    out_zone = imported.zones[0]
    assert out_zone.mesh.mesh_id == mesh.mesh_id
    assert out_zone.geometry is not None

    dim = reference_cell_topology(cell_kind).dimension
    probe = np.full((1, 1, dim), 0.3, dtype=np.float64)
    if cell_kind == "pyramid":
        probe = np.asarray([[[0.42, 0.38, 0.25]]], dtype=np.float64)
    expected_pt = geo.evaluate(mesh, np.asarray([10], dtype=np.int64), probe)
    actual_pt = out_zone.geometry.evaluate(
        out_zone.mesh, np.asarray([10], dtype=np.int64), probe
    )
    np.testing.assert_allclose(actual_pt, expected_pt, rtol=0.0, atol=1.0e-12)


def test_cgns_polyhedral_ngon_nface_roundtrip(tmp_path: Path) -> None:
    mesh = _two_cell_polyhedral_mesh()
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    bc_cap = CgnsBoundaryCondition(
        "bottom_cap",
        "BCWall",
        "FaceCenter",
        MeshPatch("bottom_cap", _mesh_scope(mesh, 2, face_ids[:1])),
    )
    zone = CgnsZoneData("PolyZone", mesh, boundary_conditions=(bc_cap,))
    policy = CgnsInteropPolicy()
    out_path = tmp_path / "polyhedra.cgns"

    export = write_cgns(out_path, zone, policy)
    assert export.report.status is AdapterStatus.LOSSLESS

    with h5py.File(out_path, "r") as handle:
        z_grp = handle["Base"]["PolyZone"]
        assert isinstance(z_grp, h5py.Group)
        assert int(np.asarray(z_grp["NGON_Faces"][" data"][()])[0]) == CGNS_NGON_N
        assert int(np.asarray(z_grp["NFACE_Cells"][" data"][()])[0]) == CGNS_NFACE_N
        assert "ElementStartOffset" in z_grp["NGON_Faces"]
        assert "ElementStartOffset" in z_grp["NFACE_Cells"]

    imported = read_cgns(out_path, policy)
    assert imported.report.status is AdapterStatus.LOSSLESS
    out_zone = imported.zones[0]
    assert out_zone.mesh.mesh_id == mesh.mesh_id
    assert out_zone.mesh.topology_id == mesh.topology_id
    assert out_zone.boundary_conditions[0].patch.patch_id == bc_cap.patch.patch_id


@pytest.mark.parametrize(
    ("unit", "expected_cgns_name"),
    [
        (METER, "Meter"),
        (MILLIMETER, "Millimeter"),
        (CENTIMETER, "Centimeter"),
        (FOOT, "Foot"),
        (INCH, "Inch"),
    ],
)
def test_cgns_dimensional_units_mapping(
    tmp_path: Path, unit: UnitDefinition, expected_cgns_name: str
) -> None:
    mesh = _two_hex_mesh()
    zone = CgnsZoneData("UnitZone", mesh)
    contract = SpatialCoordinateContract(unit)
    out_path = tmp_path / f"units_{expected_cgns_name}.cgns"
    write_cgns(out_path, zone, CgnsInteropPolicy(contract))

    # Strip Phydrax UserDefinedData at Base level so DimensionalUnits_t drives import!
    with h5py.File(out_path, "r+") as handle:
        base_grp = handle["Base"]
        assert isinstance(base_grp, h5py.Group)
        del base_grp["PhydraxMetadata"]
        lu_ds = base_grp["DimensionalUnits"]["LengthUnits"][" data"]
        assert isinstance(lu_ds, h5py.Dataset)
        assert (
            np.asarray(lu_ds[()], dtype=np.uint8).tobytes().decode("ascii")
            == expected_cgns_name
        )

    imported = read_cgns(out_path, CgnsInteropPolicy(SpatialCoordinateContract(METER)))
    assert imported.coordinate_contract.length_unit == unit


def test_cgns_mixed_section_external_read_and_limits(tmp_path: Path) -> None:
    """Hand-craft a pure external CGNS 4.x MIXED section with PointRange BC."""
    ext_path = tmp_path / "mixed_external.cgns"

    def _node(
        parent: h5py.Group | h5py.File,
        name: str,
        label: str,
        ctype: str,
        data: np.ndarray | None = None,
    ) -> h5py.Group:
        grp = parent.create_group(name)
        grp.attrs["name"] = np.bytes_(name.encode("ascii"))
        grp.attrs["label"] = np.bytes_(label.encode("ascii"))
        grp.attrs["type"] = np.bytes_(ctype.encode("ascii"))
        grp.attrs["flags"] = np.asarray([1], dtype=np.int32)
        if data is not None:
            grp.create_dataset(" data", data=data)
        return grp

    def _str_node(parent: h5py.Group, name: str, label: str, text: str) -> h5py.Group:
        return _node(
            parent, name, label, "C1", np.frombuffer(text.encode("ascii"), dtype=np.int8)
        )

    with h5py.File(ext_path, "w") as handle:
        _node(
            handle,
            "CGNSLibraryVersion",
            "CGNSLibraryVersion_t",
            "R4",
            np.asarray([4.4], dtype=np.float32),
        )
        base = _node(
            handle, "ExternalBase", "CGNSBase_t", "I4", np.asarray([3, 3], dtype=np.int32)
        )
        zone = _node(
            base, "MixedZone", "Zone_t", "I4", np.asarray([[9, 2, 0]], dtype=np.int32)
        )
        _str_node(zone, "ZoneType", "ZoneType_t", "Unstructured")
        gc = _node(zone, "GridCoordinates", "GridCoordinates_t", "MT")
        pts = np.asarray(
            [
                (0, 0, 0),
                (1, 0, 0),
                (1, 1, 0),
                (0, 1, 0),
                (0, 0, 1),
                (1, 0, 1),
                (1, 1, 1),
                (0, 1, 1),
                (0.5, 0.5, 2.0),
            ],
            dtype=np.float64,
        )
        _node(gc, "CoordinateX", "DataArray_t", "R8", pts[:, 0])
        _node(gc, "CoordinateY", "DataArray_t", "R8", pts[:, 1])
        _node(gc, "CoordinateZ", "DataArray_t", "R8", pts[:, 2])
        # MIXED section: 1 HEXA_8 (verts 1..8) + 1 TETRA_4 (verts 5,6,7,9 -> wait: tetra on top tri 5,6,7 + apex 9).
        mixed = _node(
            zone,
            "MixedCells",
            "Elements_t",
            "I4",
            np.asarray([CGNS_MIXED, 0], dtype=np.int32),
        )
        _node(
            mixed,
            "ElementRange",
            "IndexRange_t",
            "I8",
            np.asarray([1, 2], dtype=np.int64),
        )
        _node(
            mixed,
            "ElementStartOffset",
            "DataArray_t",
            "I8",
            np.asarray([0, 9, 14], dtype=np.int64),
        )
        _node(
            mixed,
            "ElementConnectivity",
            "DataArray_t",
            "I8",
            np.asarray(
                [CGNS_HEXA_8, 1, 2, 3, 4, 5, 6, 7, 8, CGNS_TETRA_4, 5, 6, 7, 9],
                dtype=np.int64,
            ),
        )
        zbc = _node(zone, "ZoneBC", "ZoneBC_t", "MT")
        bc = _str_node(zbc, "BottomVerts", "BC_t", "BCFarfield")
        _str_node(bc, "GridLocation", "GridLocation_t", "Vertex")
        _node(bc, "PointRange", "IndexRange_t", "I8", np.asarray([1, 4], dtype=np.int64))

    imported = read_cgns(ext_path, CgnsInteropPolicy(), trusted_root=tmp_path)
    assert imported.report.valid
    assert imported.report.status is AdapterStatus.DECLARED_LOSS
    out_zone = imported.zones[0]
    assert len(out_zone.mesh.blocks) == 2
    assert out_zone.boundary_conditions[0].bc_type == "BCFarfield"
    assert out_zone.boundary_conditions[0].patch.scope.entity_ids.shape == (4,)

    # HDF5 object limit refusal & malformed refusal.
    with pytest.raises(ResourceReadError):
        read_cgns(ext_path, CgnsInteropPolicy(maximum_objects=4), trusted_root=tmp_path)

    bad_path = tmp_path / "bad.cgns"
    bad_path.write_bytes(b"corrupt cgns payload")
    with pytest.raises(ResourceReadError):
        read_cgns(bad_path, CgnsInteropPolicy(), trusted_root=tmp_path)


def _single_cell_affine_mesh(
    cell_kind: str, order: int, *, serendipity: bool = False
) -> tuple[CellMesh, CellGeometrySpec]:
    topology = reference_cell_topology(cell_kind)
    corners = np.asarray(topology.vertices, dtype=np.float64)
    element = vtk_geometry_element(cell_kind, order, serendipity=serendipity)
    ref_nodes = np.asarray(element.reference_nodes, dtype=np.float64)
    block = CellBlock(
        f"blk_{cell_kind}",
        cell_kind,
        np.arange(corners.shape[0], dtype=np.int32)[None, :],
        global_ids=np.asarray([10], dtype=np.int64),
    )
    mesh = CellMesh(
        corners,
        (block,),
        vertex_global_ids=np.arange(100, 100 + corners.shape[0], dtype=np.int64),
    )
    route = np.arange(ref_nodes.shape[0], dtype=np.int32)[None, :]
    geo = CellGeometrySpec({block.name: element}, {block.name: route}, ref_nodes)
    return mesh, geo


def test_vtkhdf_explicit_partition_sequence_roundtrip(tmp_path: Path) -> None:
    """Explicit Sequence[CellMesh] partitions write independent partition slices."""
    part0 = CellMesh(
        np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
        (
            CellBlock(
                "quads",
                "quadrilateral",
                np.asarray([[0, 1, 2, 3]], dtype=np.int32),
                global_ids=np.asarray([10], dtype=np.int64),
            ),
        ),
        vertex_global_ids=np.asarray([1, 2, 3, 4], dtype=np.int64),
    )
    part1 = CellMesh(
        np.asarray([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]], dtype=np.float64),
        (
            CellBlock(
                "quads",
                "quadrilateral",
                np.asarray([[0, 1, 2, 3]], dtype=np.int32),
                global_ids=np.asarray([20], dtype=np.int64),
            ),
        ),
        vertex_global_ids=np.asarray([2, 5, 6, 3], dtype=np.int64),
    )
    combined = CellMesh(
        np.asarray(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]],
            dtype=np.float64,
        ),
        (
            CellBlock(
                "quads",
                "quadrilateral",
                np.asarray([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.int32),
                global_ids=np.asarray([10, 20], dtype=np.int64),
            ),
        ),
        vertex_global_ids=np.asarray([1, 2, 3, 4, 5, 6], dtype=np.int64),
    )
    policy = VtkHdfInteropPolicy()
    out_path = tmp_path / "explicit_parts.vtkhdf"
    export_res = write_vtkhdf(out_path, combined, policy, partitions=(part0, part1))
    assert export_res.partition_count == 2
    assert export_res.report.status is AdapterStatus.LOSSLESS

    imported = read_vtkhdf(out_path, policy, trusted_root=tmp_path)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert len(imported.partitions) == 2
    assert imported.partitions[0].point_count == 4
    assert imported.partitions[1].point_count == 4
    assert imported.mesh.coordinates.shape[0] == 6
    assert imported.mesh.entity_set(2).count == 2


@pytest.mark.parametrize(
    ("cell_kind", "order"),
    [
        ("interval", 3),
        ("interval", 4),
        ("triangle", 3),
        ("triangle", 4),
        ("quadrilateral", 3),
        ("quadrilateral", 4),
        ("tetrahedron", 3),
        ("tetrahedron", 4),
        ("hexahedron", 3),
        ("prism", 3),
        ("pyramid", 3),
    ],
)
def test_vtkhdf_high_order_affine_mapping_undistorted(
    tmp_path: Path, cell_kind: str, order: int
) -> None:
    """Equispaced P3/P4 VTK_LAGRANGE_* geometry preserves exact affine mapping (no GLL warp)."""
    mesh, geometry = _single_cell_affine_mesh(cell_kind, order, serendipity=False)
    policy = VtkHdfInteropPolicy()
    path = tmp_path / f"affine_{cell_kind}_p{order}.vtkhdf"
    write_vtkhdf(path, mesh, policy, geometry=geometry)
    imported = read_vtkhdf(path, policy, trusted_root=tmp_path)
    assert imported.geometry is not None
    elements, routes, geo_coords = imported.geometry.resolve(imported.mesh)
    elem = elements[0]
    assert isinstance(elem, FiniteElementSpec)
    ref_nodes = np.asarray(elem.reference_nodes, dtype=np.float64)
    route = np.asarray(routes[0][0], dtype=np.int64)
    phys_nodes = np.asarray(geo_coords, dtype=np.float64)[route]

    # Sample interior reference coordinates and verify affine interpolation + constant Jacobian.
    rng = np.random.default_rng(100 + order)
    bary = rng.dirichlet(np.ones(ref_nodes.shape[0]), size=8)
    samples = bary @ ref_nodes
    basis_arr, grads_arr = elem.tabulate(samples)
    basis = np.asarray(basis_arr, dtype=np.float64)
    grads = np.asarray(grads_arr, dtype=np.float64)
    dim = ref_nodes.shape[1]
    # Partition of unity + linear completeness on equispaced P3/P4 basis.
    np.testing.assert_allclose(np.sum(basis, axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(basis @ ref_nodes, samples, atol=1e-10)
    # Kronecker delta at reference nodes.
    eye_vals, _ = elem.tabulate(ref_nodes)
    np.testing.assert_allclose(
        np.asarray(eye_vals, dtype=np.float64), np.eye(ref_nodes.shape[0]), atol=1e-10
    )
    # Physical coordinates on reference cell must match reference nodes (undistorted).
    np.testing.assert_allclose(basis @ phys_nodes, samples, atol=1e-10)
    # Jacobian dX/dxi must equal identity everywhere (zero GLL/Warburton distortion).
    jac = np.einsum("nj,pni->pji", phys_nodes, grads)
    np.testing.assert_allclose(jac, np.broadcast_to(np.eye(dim), jac.shape), atol=1e-9)


@pytest.mark.parametrize("cell_kind", ["quadrilateral", "hexahedron", "prism", "pyramid"])
def test_serendipity_p2_mathematical_properties_and_roundtrip(
    tmp_path: Path, cell_kind: str
) -> None:
    """Serendipity P2 elements satisfy Kronecker delta, partition of unity, and linear completeness."""
    mesh, geometry = _single_cell_affine_mesh(cell_kind, 2, serendipity=True)
    vtk_path = tmp_path / f"serendipity_{cell_kind}.vtkhdf"
    write_vtkhdf(vtk_path, mesh, VtkHdfInteropPolicy(), geometry=geometry)
    vtk_res = read_vtkhdf(vtk_path, VtkHdfInteropPolicy(), trusted_root=tmp_path)
    assert vtk_res.geometry is not None

    cgns_path = tmp_path / f"serendipity_{cell_kind}.cgns"
    write_cgns(
        cgns_path,
        (CgnsZoneData("Zone", mesh, geometry=geometry),),
        CgnsInteropPolicy(),
    )
    cgns_res = read_cgns(cgns_path, CgnsInteropPolicy(), trusted_root=tmp_path)
    assert cgns_res.zones[0].geometry is not None

    for res_mesh, res_geo in (
        (vtk_res.mesh, vtk_res.geometry),
        (cgns_res.zones[0].mesh, cgns_res.zones[0].geometry),
    ):
        elements, routes, geo_coords = res_geo.resolve(res_mesh)
        elem = elements[0]
        assert isinstance(elem, FiniteElementSpec)
        ref_nodes = np.asarray(elem.reference_nodes, dtype=np.float64)
        route = np.asarray(routes[0][0], dtype=np.int64)
        phys_nodes = np.asarray(geo_coords, dtype=np.float64)[route]
        eye_vals, _ = elem.tabulate(ref_nodes)
        np.testing.assert_allclose(
            np.asarray(eye_vals, dtype=np.float64),
            np.eye(ref_nodes.shape[0]),
            atol=1e-11,
        )
        rng = np.random.default_rng(7)
        samples = rng.dirichlet(np.ones(ref_nodes.shape[0]), size=10) @ ref_nodes
        vals_arr, grads_arr = elem.tabulate(samples)
        vals = np.asarray(vals_arr, dtype=np.float64)
        grads = np.asarray(grads_arr, dtype=np.float64)
        dim = ref_nodes.shape[1]
        np.testing.assert_allclose(np.sum(vals, axis=1), 1.0, atol=1e-11)
        np.testing.assert_allclose(vals @ ref_nodes, samples, atol=1e-11)
        np.testing.assert_allclose(vals @ phys_nodes, samples, atol=1e-11)
        jac = np.einsum("nj,pni->pji", phys_nodes, grads)
        np.testing.assert_allclose(
            jac, np.broadcast_to(np.eye(dim), jac.shape), atol=1e-10
        )


def test_cgns_v3_inline_ngon_nface_and_mixed_sections(tmp_path: Path) -> None:
    """External CGNS 3.x inline NGON_n/NFACE_n and inline MIXED (no ElementStartOffset) decode cleanly."""

    def _node(
        parent: h5py.Group,
        name: str,
        label: str,
        ctype: str,
        data: np.ndarray | None = None,
    ) -> h5py.Group:
        grp = parent.create_group(name)
        grp.attrs["name"] = np.bytes_(name.encode("ascii"))
        grp.attrs["label"] = np.bytes_(label.encode("ascii"))
        grp.attrs["type"] = np.bytes_(ctype.encode("ascii"))
        grp.attrs["flags"] = np.asarray([1], dtype=np.int32)
        if data is not None:
            grp.create_dataset(" data", data=data)
        return grp

    def _str_node(parent: h5py.Group, name: str, label: str, text: str) -> h5py.Group:
        return _node(
            parent, name, label, "C1", np.frombuffer(text.encode("ascii"), dtype=np.int8)
        )

    pts = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ],
        dtype=np.float64,
    )

    # 1) CGNS 3.x inline NGON_n + NFACE_n (count-prefixed connectivity without ElementStartOffset).
    ngon_path = tmp_path / "v3_ngon.cgns"
    with h5py.File(ngon_path, "w") as handle:
        _node(
            handle,
            "CGNSLibraryVersion",
            "CGNSLibraryVersion_t",
            "R4",
            np.asarray([3.4], dtype=np.float32),
        )
        base = _node(
            handle, "Base", "CGNSBase_t", "I4", np.asarray([3, 3], dtype=np.int32)
        )
        zone = _node(
            base, "PolyZone", "Zone_t", "I4", np.asarray([[8, 1, 0]], dtype=np.int32)
        )
        _str_node(zone, "ZoneType", "ZoneType_t", "Unstructured")
        gc = _node(zone, "GridCoordinates", "GridCoordinates_t", "MT")
        _node(gc, "CoordinateX", "DataArray_t", "R8", pts[:, 0])
        _node(gc, "CoordinateY", "DataArray_t", "R8", pts[:, 1])
        _node(gc, "CoordinateZ", "DataArray_t", "R8", pts[:, 2])
        ngon = _node(
            zone,
            "Faces",
            "Elements_t",
            "I4",
            np.asarray([CGNS_NGON_N, 0], dtype=np.int32),
        )
        _node(
            ngon, "ElementRange", "IndexRange_t", "I8", np.asarray([1, 6], dtype=np.int64)
        )
        _node(
            ngon,
            "ElementConnectivity",
            "DataArray_t",
            "I8",
            np.asarray(
                [
                    4,
                    1,
                    4,
                    3,
                    2,
                    4,
                    5,
                    6,
                    7,
                    8,
                    4,
                    1,
                    2,
                    6,
                    5,
                    4,
                    2,
                    3,
                    7,
                    6,
                    4,
                    3,
                    4,
                    8,
                    7,
                    4,
                    4,
                    1,
                    5,
                    8,
                ],
                dtype=np.int64,
            ),
        )
        nface = _node(
            zone,
            "Cells",
            "Elements_t",
            "I4",
            np.asarray([CGNS_NFACE_N, 0], dtype=np.int32),
        )
        _node(
            nface,
            "ElementRange",
            "IndexRange_t",
            "I8",
            np.asarray([7, 7], dtype=np.int64),
        )
        _node(
            nface,
            "ElementConnectivity",
            "DataArray_t",
            "I8",
            np.asarray([6, 1, 2, 3, 4, 5, 6], dtype=np.int64),
        )

    res_ngon = read_cgns(ngon_path, CgnsInteropPolicy(), trusted_root=tmp_path)
    assert res_ngon.report.valid
    assert res_ngon.zones[0].mesh.entity_set(3).count == 1
    assert any(isinstance(b, PolyhedralBlock) for b in res_ngon.zones[0].mesh.blocks)

    # 2) CGNS 3.x inline MIXED (no ElementStartOffset).
    mixed_path = tmp_path / "v3_mixed.cgns"
    with h5py.File(mixed_path, "w") as handle:
        _node(
            handle,
            "CGNSLibraryVersion",
            "CGNSLibraryVersion_t",
            "R4",
            np.asarray([3.4], dtype=np.float32),
        )
        base = _node(
            handle, "Base", "CGNSBase_t", "I4", np.asarray([3, 3], dtype=np.int32)
        )
        zone = _node(
            base, "MixZone", "Zone_t", "I4", np.asarray([[8, 1, 0]], dtype=np.int32)
        )
        _str_node(zone, "ZoneType", "ZoneType_t", "Unstructured")
        gc = _node(zone, "GridCoordinates", "GridCoordinates_t", "MT")
        _node(gc, "CoordinateX", "DataArray_t", "R8", pts[:, 0])
        _node(gc, "CoordinateY", "DataArray_t", "R8", pts[:, 1])
        _node(gc, "CoordinateZ", "DataArray_t", "R8", pts[:, 2])
        mixed = _node(
            zone,
            "MixSec",
            "Elements_t",
            "I4",
            np.asarray([CGNS_MIXED, 0], dtype=np.int32),
        )
        _node(
            mixed,
            "ElementRange",
            "IndexRange_t",
            "I8",
            np.asarray([1, 1], dtype=np.int64),
        )
        _node(
            mixed,
            "ElementConnectivity",
            "DataArray_t",
            "I8",
            np.asarray([CGNS_HEXA_8, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64),
        )

    res_mixed = read_cgns(mixed_path, CgnsInteropPolicy(), trusted_root=tmp_path)
    assert res_mixed.report.valid
    assert res_mixed.zones[0].mesh.entity_set(3).count == 1
    assert res_mixed.zones[0].mesh.blocks[0].cell_kind == "hexahedron"
