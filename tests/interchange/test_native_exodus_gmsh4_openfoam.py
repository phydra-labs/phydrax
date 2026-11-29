#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract and round-trip tests for native Exodus II, Gmsh MSH 4.1/2.2, and OpenFOAM codecs."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from phydrax._external_resource import ResourceReadError
from phydrax._hdf5_resource import HDF5Limits
from phydrax._physical import SpatialCoordinateContract
from phydrax._resource_set import ResourceSetReadError
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    PolyhedralBlock,
)
from phydrax.discretization._cell_complex import PolyhedralConnectivity
from phydrax.interchange._mesh_exodus import (
    _exodus_reference_nodes,
    _geometry_element,
    ExodusExportResult,
    ExodusFormatFlavor,
    ExodusImportResult,
    ExodusInteropPolicy,
    ExodusNodeSet,
    ExodusSideSet,
    ExodusTimeStep,
    read_exodus,
    write_exodus,
)
from phydrax.interchange._mesh_gmsh4 import (
    _gmsh_geometry_element,
    _gmsh_reference_nodes,
    GmshEntityClassification,
    GmshExportResult,
    GmshFieldStep,
    GmshImportResult,
    GmshInteropPolicy,
    GmshPartitionedEntity,
    GmshPeriodicLink,
    read_gmsh_msh4,
    write_gmsh_msh4,
)
from phydrax.interchange._mesh_openfoam import (
    OpenFoamBoundaryPatch,
    OpenFoamExportResult,
    OpenFoamFormat,
    OpenFoamImportResult,
    OpenFoamInteropPolicy,
    read_openfoam_polymesh,
    write_openfoam_polymesh,
)
from phydrax.interchange._report import AdapterError, AdapterStatus
from phydrax.meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
)
from phydrax.meshing._scope import MeshingEntityKind, MeshingScope


# ---------------------------------------------------------------------------
# Shared Geometric Fixtures
# ---------------------------------------------------------------------------


def _two_hex_mesh() -> CellMesh:
    """Two unit cubes sharing the x=1 face: [0,1]x[0,1]x[0,1] and [1,2]x[0,1]x[0,1]."""
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
            [2.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    b1 = CellBlock(
        "left_hex",
        "hexahedron",
        np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32),
        global_ids=np.asarray([0], dtype=np.int64),
    )
    b2 = CellBlock(
        "right_hex",
        "hexahedron",
        np.asarray([[1, 8, 9, 2, 5, 10, 11, 6]], dtype=np.int32),
        global_ids=np.asarray([1], dtype=np.int64),
    )
    return CellMesh(coords, (b1, b2))


def _two_tet_mesh() -> CellMesh:
    """Two tetrahedra sharing the face (1, 2, 3)."""
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    tets = np.asarray([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32)
    return CellMesh.from_tetrahedra(coords, tets)


def _voronoi_pentagonal_polyhedral_mesh() -> CellMesh:
    """Two adjacent general polyhedra: a pentagonal prism (10 verts, 7 faces)
    and a hexagonal prism (12 verts, 8 faces) sharing one quad lateral face!
    """
    # Pentagonal prism in z in [0, 1], sharing vertical edge pair (0,1) -> (5,6) with hex prism.
    # Shared lateral quad vertices: (1,0,0), (1,1,0), (1,1,1), (1,0,1) -> indices 0, 1, 5, 6
    # Pentagon bottom (z=0, CCW looking from +z -> bottom face clockwise for outward -z):
    # v0=(1,0,0), v1=(1,1,0), v2=(0.2,1.3,0), v3=(-0.3,0.5,0), v4=(0.2,-0.3,0)
    # Top (z=1): v5..v9
    # Hex bottom (z=0, on x>=1 side, sharing v0=(1,0,0), v1=(1,1,0)):
    # v0=(1,0,0), v10=(1.8,-0.3,0), v11=(2.5,0.2,0), v12=(2.5,0.8,0), v13=(1.8,1.3,0), v1=(1,1,0)
    # Top (z=1): v5, v14, v15, v16, v17, v6
    coords = np.asarray(
        [
            [1.0, 0.0, 0.0],  # 0
            [1.0, 1.0, 0.0],  # 1
            [0.2, 1.3, 0.0],  # 2
            [-0.3, 0.5, 0.0],  # 3
            [0.2, -0.3, 0.0],  # 4
            [1.0, 0.0, 1.0],  # 5
            [1.0, 1.0, 1.0],  # 6
            [0.2, 1.3, 1.0],  # 7
            [-0.3, 0.5, 1.0],  # 8
            [0.2, -0.3, 1.0],  # 9
            [1.8, -0.3, 0.0],  # 10
            [2.5, 0.2, 0.0],  # 11
            [2.5, 0.8, 0.0],  # 12
            [1.8, 1.3, 0.0],  # 13
            [1.8, -0.3, 1.0],  # 14
            [2.5, 0.2, 1.0],  # 15
            [2.5, 0.8, 1.0],  # 16
            [1.8, 1.3, 1.0],  # 17
        ],
        dtype=np.float64,
    )
    # Cell 0: pentagonal prism (outward-oriented faces)
    pent_faces = [
        np.asarray([0, 4, 3, 2, 1], dtype=np.int32),  # bottom (-z)
        np.asarray([5, 6, 7, 8, 9], dtype=np.int32),  # top (+z)
        np.asarray([0, 1, 6, 5], dtype=np.int32),  # shared lateral (+x)
        np.asarray([1, 2, 7, 6], dtype=np.int32),
        np.asarray([2, 3, 8, 7], dtype=np.int32),
        np.asarray([3, 4, 9, 8], dtype=np.int32),
        np.asarray([4, 0, 5, 9], dtype=np.int32),
    ]
    # Cell 1: hexagonal prism (outward-oriented faces; shared face reversed -> -x!)
    hex_faces = [
        np.asarray([0, 1, 13, 12, 11, 10], dtype=np.int32),  # bottom (-z)
        np.asarray([5, 14, 15, 16, 17, 6], dtype=np.int32),  # top (+z)
        np.asarray([0, 5, 6, 1], dtype=np.int32),  # shared lateral (-x, opposite cell 0!)
        np.asarray([0, 10, 14, 5], dtype=np.int32),
        np.asarray([10, 11, 15, 14], dtype=np.int32),
        np.asarray([11, 12, 16, 15], dtype=np.int32),
        np.asarray([12, 13, 17, 16], dtype=np.int32),
        np.asarray([13, 1, 6, 17], dtype=np.int32),
    ]
    return CellMesh.from_polyhedra(coords, [pent_faces, hex_faces], block_name="voronoi")


def _high_order_single_cell(
    cell_kind: str,
    order: int,
    *,
    serendipity: bool = False,
    curved: bool = True,
    use_gmsh_factory: bool = False,
) -> tuple[CellMesh, CellGeometrySpec]:
    """Create a 1-cell curved high-order or serendipity mesh with exact quadratic warp."""
    elem = (
        _gmsh_geometry_element(cell_kind, order, serendipity=serendipity)
        if use_gmsh_factory
        else _geometry_element(cell_kind, order, serendipity=serendipity)
    )
    ref = np.asarray(elem.reference_nodes, dtype=np.float64)
    dim = ref.shape[1]
    # Smooth quadratic map phi(xi) = xi + 0.08 * xi_0 * (1 - xi_0) * e_last
    phys = ref.copy()
    if curved and order >= 2:
        if dim == 1:
            phys[:, 0] = ref[:, 0] + 0.1 * ref[:, 0] * (1.0 - ref[:, 0])
        else:
            phys[:, -1] = ref[:, -1] + 0.08 * ref[:, 0] * (1.0 - ref[:, 0])
    corner_count = len(elem.entity_dofs[0])
    corner_dofs = np.asarray(
        [elem.entity_dofs[0][i][0] for i in range(corner_count)], dtype=np.int32
    )
    mesh = CellMesh(
        phys[corner_dofs],
        (
            CellBlock(
                "cell_0", cell_kind, np.arange(corner_count, dtype=np.int32)[None, :]
            ),
        ),
        vertex_global_ids=np.arange(corner_count, dtype=np.int64) + 1,
    )
    geom = CellGeometrySpec(
        {"cell_0": elem},
        {"cell_0": np.arange(ref.shape[0], dtype=np.int32)[None, :]},
        phys,
    )
    return mesh, geom


def _scope(mesh: CellMesh, dim: int, ids: list[int] | np.ndarray) -> MeshingScope:
    eset = mesh.entity_set(dim)
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dim,
        eset.entity_set_id,
        np.asarray(ids, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# 1. Native Exodus II Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flavor", ["netcdf4", "netcdf3"])
def test_exodus_multiblock_sets_and_transient_roundtrip(
    tmp_path: Path, flavor: ExodusFormatFlavor
) -> None:
    mesh = _two_hex_mesh()
    policy = ExodusInteropPolicy(SpatialCoordinateContract.si())
    # Nodeset on x=0 plane vertices (0, 3, 4, 7)
    ns = ExodusNodeSet(
        10, "inlet_nodes", [0, 3, 4, 7], distribution_factors=[1.0, 1.0, 1.0, 1.0]
    )
    # Sideset on x=0 face (elem 0, Exodus side 4 = (0,4,7,3)) and x=2 face (elem 1, Exodus side 2 = (1,2,6,5))
    ss_inlet = ExodusSideSet(20, "inlet", [0], [4])
    ss_outlet = ExodusSideSet(21, "outlet", [1], [2])

    n_nodes = mesh.coordinates.shape[0]
    t0 = ExodusTimeStep(
        0.0,
        nodal_variables={"temperature": np.linspace(300.0, 311.0, n_nodes)},
        element_variables={
            "pressure": {"left_hex": [101.0], "right_hex": [102.0]},
        },
        global_variables={"kinetic_energy": 1.25},
    )
    t1 = ExodusTimeStep(
        0.5,
        nodal_variables={"temperature": np.linspace(310.0, 321.0, n_nodes)},
        element_variables={
            "pressure": {"left_hex": [105.5], "right_hex": [99.25]},
        },
        global_variables={"kinetic_energy": 2.75},
    )

    out_path = tmp_path / f"two_hex_{flavor}.exo"
    exp = write_exodus(
        out_path,
        mesh,
        policy,
        nodesets=(ns,),
        sidesets=(ss_inlet, ss_outlet),
        time_steps=(t0, t1),
        title="two-hex-transient",
        format_flavor=flavor,
    )
    assert isinstance(exp, ExodusExportResult)
    assert exp.format_flavor == flavor
    assert exp.report.status is AdapterStatus.LOSSLESS

    raw_head = out_path.read_bytes()[:8]
    if flavor == "netcdf4":
        assert raw_head == b"\x89HDF\r\n\x1a\n"
    else:
        assert raw_head[:4] in (b"CDF\x01", b"CDF\x02")

    imp = read_exodus(out_path, policy, trusted_root=tmp_path)
    assert isinstance(imp, ExodusImportResult)
    assert imp.format_flavor == flavor
    assert imp.title == "two-hex-transient"
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert np.allclose(np.asarray(imp.mesh.coordinates), np.asarray(mesh.coordinates))
    assert len(imp.mesh.blocks) == 2
    assert {z.name for z in imp.zones} == {"left_hex", "right_hex"}

    # Nodesets -> MeshLabel
    assert len(imp.nodesets) == 1
    assert imp.nodesets[0].set_id == 10
    assert imp.nodesets[0].name == "inlet_nodes"
    assert np.array_equal(np.asarray(imp.nodesets[0].node_indices), [0, 3, 4, 7])
    assert {lb.name for lb in imp.labels} == {"inlet_nodes"}

    # Sidesets -> MeshPatch
    assert {ss.name for ss in imp.sidesets} == {"inlet", "outlet"}
    assert {p.name for p in imp.patches} == {"inlet", "outlet"}
    assert all(p.scope.entity_dimension == 2 for p in imp.patches)

    # Multi-step transient variables
    assert len(imp.time_steps) == 2
    assert imp.time_steps[0].time == pytest.approx(0.0)
    assert imp.time_steps[1].time == pytest.approx(0.5)
    assert np.allclose(
        np.asarray(dict(imp.time_steps[1].nodal_variables)["temperature"]),
        np.linspace(310.0, 321.0, n_nodes),
    )
    p_step1 = dict(dict(imp.time_steps[1].element_variables)["pressure"])
    assert np.allclose(np.asarray(p_step1["left_hex"]), [105.5])
    assert np.allclose(np.asarray(p_step1["right_hex"]), [99.25])
    assert dict(imp.time_steps[1].global_variables)["kinetic_energy"] == pytest.approx(
        2.75
    )
    assert {a.name for a in imp.attributes} == {"temperature", "pressure"}


@pytest.mark.parametrize(
    ("cell_kind", "order", "serendipity"),
    [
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
        ("pyramid", 2, True),
        ("pyramid", 2, False),
    ],
)
def test_exodus_high_order_and_serendipity_roundtrip(
    tmp_path: Path, cell_kind: str, order: int, serendipity: bool
) -> None:
    mesh, geom = _high_order_single_cell(cell_kind, order, serendipity=serendipity)
    policy = ExodusInteropPolicy()
    out_path = tmp_path / f"ho_{cell_kind}_p{order}_{int(serendipity)}.exo"
    exp = write_exodus(out_path, mesh, policy, geometry=geom, format_flavor="netcdf4")
    assert exp.report.status is AdapterStatus.LOSSLESS

    imp = read_exodus(out_path, policy, trusted_root=tmp_path)
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert np.allclose(np.asarray(imp.geometry.coordinates), np.asarray(geom.coordinates))
    # Verify exact geometric evaluation at interior reference point (zero GLL/Warburton distortion!)
    dim = mesh.topological_dimension
    probe = np.full((1, 1, dim), 0.25 if dim == 3 else 0.3, dtype=np.float64)
    cell_zero = np.asarray([0], dtype=np.int64)
    expected_pt = geom.evaluate(mesh, cell_zero, probe)
    imported_pt = imp.geometry.evaluate(imp.mesh, cell_zero, probe)
    assert np.allclose(imported_pt, expected_pt, atol=1.0e-12)


@pytest.mark.parametrize("flavor", ["netcdf4", "netcdf3"])
def test_exodus_nfaced_polyhedra_roundtrip(
    tmp_path: Path, flavor: ExodusFormatFlavor
) -> None:
    poly_mesh = _voronoi_pentagonal_polyhedral_mesh()
    assert isinstance(poly_mesh.connectivity, PolyhedralConnectivity)
    policy = ExodusInteropPolicy()
    out_path = tmp_path / f"nfaced_{flavor}.exo"
    exp = write_exodus(out_path, poly_mesh, policy, format_flavor=flavor)
    assert exp.report.status is AdapterStatus.LOSSLESS

    imp = read_exodus(out_path, policy, trusted_root=tmp_path)
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert isinstance(imp.mesh.connectivity, PolyhedralConnectivity)
    assert all(isinstance(b, PolyhedralBlock) for b in imp.mesh.blocks)
    assert imp.mesh.connectivity.cell_count == poly_mesh.connectivity.cell_count
    assert imp.mesh.connectivity.face_count == poly_mesh.connectivity.face_count
    assert np.allclose(
        np.asarray(imp.mesh.coordinates), np.asarray(poly_mesh.coordinates)
    )


def test_exodus_legacy_2d_coord_and_patch_label_export(tmp_path: Path) -> None:
    # Write a minimal NetCDF-4 Exodus file using legacy 2D `coord` (num_dim, num_nodes)
    exo_path = tmp_path / "legacy_coord.exo"
    coords = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    with h5py.File(exo_path, "w") as handle:
        handle.attrs["title"] = b"legacy-2d"
        handle.create_dataset("coord", data=coords)
        ds = handle.create_dataset(
            "connect1", data=np.asarray([[1, 2, 3]], dtype=np.int32)
        )
        ds.attrs["elem_type"] = b"TRI3"
    policy = ExodusInteropPolicy()
    imp = read_exodus(exo_path, policy, trusted_root=tmp_path)
    assert imp.mesh.topological_dimension == 2
    assert imp.mesh.coordinates.shape == (3, 2)

    # Export with Phydrax MeshPatch + MeshLabel (converted automatically to sideset/nodeset)
    edge_id = int(np.asarray(imp.mesh.entity_set(1).entity_ids)[0])
    patch = MeshPatch("bottom_edge", _scope(imp.mesh, 1, [edge_id]))
    label = MeshLabel("origin_node", _scope(imp.mesh, 0, [0]))
    out_path = tmp_path / "tri_with_org.exo"
    write_exodus(out_path, imp.mesh, policy, patches=(patch,), labels=(label,))
    imp2 = read_exodus(out_path, policy, trusted_root=tmp_path)
    assert {p.name for p in imp2.patches} == {"bottom_edge"}
    assert {lb.name for lb in imp2.labels} == {"origin_node"}


def test_exodus_limits_and_malformed_refusals(tmp_path: Path) -> None:
    bad_file = tmp_path / "garbage.exo"
    bad_file.write_bytes(b"NOT_A_NETCDF_OR_HDF5_FILE")
    policy = ExodusInteropPolicy()
    with pytest.raises(ResourceReadError) as exc_info:
        read_exodus(bad_file, policy, trusted_root=tmp_path)
    assert exc_info.value.reason == "malformed"

    # Vertex limit refusal
    mesh = _two_hex_mesh()
    valid_path = tmp_path / "valid.exo"
    write_exodus(valid_path, mesh, policy, format_flavor="netcdf4")
    tight = ExodusInteropPolicy(maximum_vertices=4)
    with pytest.raises(ResourceReadError) as exc_lim:
        read_exodus(valid_path, tight, trusted_root=tmp_path)
    assert exc_lim.value.reason == "limit"

    # HDF5Limits refusal on dataset count
    tiny_h5 = ExodusInteropPolicy(
        hdf5_limits=HDF5Limits(
            max_objects=3,
            max_datasets=2,
            max_attributes=32,
            max_attribute_bytes=4096,
            max_rank=3,
            max_axis_length=64,
            max_dataset_elements=1024,
            max_dataset_bytes=8192,
            max_total_dataset_bytes=8192,
            max_dtype_itemsize=64,
        )
    )
    with pytest.raises(ResourceReadError) as exc_h5:
        read_exodus(valid_path, tiny_h5, trusted_root=tmp_path)
    assert exc_h5.value.reason == "limit"

    # NetCDF-3 byte limit refusal
    nc3_path = tmp_path / "valid_nc3.exo"
    write_exodus(nc3_path, mesh, policy, format_flavor="netcdf3")
    tiny_nc3 = ExodusInteropPolicy(maximum_data_bytes=16)
    with pytest.raises(ResourceReadError) as exc_nc3:
        read_exodus(nc3_path, tiny_nc3, trusted_root=tmp_path)
    assert exc_nc3.value.reason == "limit"

    # Verify reference node table consistency
    assert _exodus_reference_nodes("HEX27").shape == (27, 3)


# ---------------------------------------------------------------------------
# 2. Native Gmsh MSH 4.1 & MSH 2.2 Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binary", [False, True])
def test_gmsh4_full_sections_roundtrip(tmp_path: Path, binary: bool) -> None:
    mesh = _two_hex_mesh()
    policy = GmshInteropPolicy()
    zones = (
        MeshZone("left_vol", MeshZoneRole.REGION, _scope(mesh, 3, [0])),
        MeshZone("right_vol", MeshZoneRole.REGION, _scope(mesh, 3, [1])),
    )
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    bnd_mask = np.asarray(mesh.boundary_masks[2], dtype=np.bool_)
    bnd_fids = face_ids[bnd_mask]
    patches = (MeshPatch("outer_wall", _scope(mesh, 2, bnd_fids[:2])),)
    labels = (MeshLabel("corner_pin", _scope(mesh, 0, [0])),)

    entities = (
        GmshEntityClassification(
            0, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), physical_tags=(3,)
        ),
        GmshEntityClassification(
            1, 1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), boundary_tags=(1, -2)
        ),
        GmshEntityClassification(
            2,
            1,
            (0.0, 0.0, 0.0),
            (2.0, 1.0, 1.0),
            physical_tags=(2,),
            boundary_tags=(1, 2, -3, -4),
        ),
        GmshEntityClassification(
            3,
            1,
            (0.0, 0.0, 0.0),
            (2.0, 1.0, 1.0),
            physical_tags=(1,),
            boundary_tags=(1, -2),
        ),
    )
    partitioned = (
        GmshPartitionedEntity(0, 99, -1, 0, (2,), ghost=True),
        GmshPartitionedEntity(
            3,
            10,
            3,
            1,
            (1,),
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            physical_tags=(1,),
            boundary_tags=(1, -2),
        ),
        GmshPartitionedEntity(
            2,
            20,
            2,
            1,
            (1, 2),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            boundary_tags=(1,),
        ),
    )
    affine = np.eye(4, dtype=np.float64)
    affine[0, 3] = 2.0
    periodic = (
        GmshPeriodicLink(
            2,
            2,
            1,
            np.asarray([[9, 1], [10, 4], [11, 5], [12, 8]], dtype=np.int64),
            affine_transform=affine,
        ),
    )
    n_nodes = mesh.coordinates.shape[0]
    node_tags = np.arange(1, n_nodes + 1, dtype=np.int64)
    elem_tags = np.asarray([1, 2], dtype=np.int64)
    fields = (
        GmshFieldStep("phi", "node", 0.0, 0, node_tags, np.linspace(0.0, 1.0, n_nodes)),
        GmshFieldStep(
            "velocity",
            "node",
            0.25,
            1,
            node_tags,
            np.column_stack(
                (
                    np.linspace(1.0, 2.0, n_nodes),
                    np.zeros(n_nodes),
                    np.ones(n_nodes),
                )
            ),
        ),
        GmshFieldStep(
            "stress",
            "element",
            0.25,
            1,
            elem_tags,
            np.tile(np.eye(3, dtype=np.float64).reshape((1, 9)), (2, 1)),
        ),
    )

    out_path = tmp_path / f"full_msh4_{'bin' if binary else 'asc'}.msh"
    exp = write_gmsh_msh4(
        out_path,
        mesh,
        policy,
        zones=zones,
        labels=labels,
        patches=patches,
        entities=entities,
        partitioned_entities=partitioned,
        periodic_links=periodic,
        binary=binary,
        field_steps=fields,
    )
    assert isinstance(exp, GmshExportResult)
    assert exp.mesh_version == "4.1"
    assert exp.binary is binary
    assert exp.report.status is AdapterStatus.LOSSLESS

    imp = read_gmsh_msh4(out_path, policy, trusted_root=tmp_path)
    assert isinstance(imp, GmshImportResult)
    assert imp.mesh_version == "4.1"
    assert imp.binary is binary
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert np.allclose(np.asarray(imp.mesh.coordinates), np.asarray(mesh.coordinates))
    assert len(imp.entities) == len(entities)
    assert imp.entities[1].boundary_tags == (1, -2)
    assert len(imp.partitioned_entities) == len(partitioned)
    assert any(
        pe.ghost and pe.tag == 99 and pe.partitions == (2,)
        for pe in imp.partitioned_entities
    )
    assert any(
        not pe.ghost and pe.dimension == 2 and pe.partitions == (1, 2)
        for pe in imp.partitioned_entities
    )
    assert len(imp.periodic_links) == 1
    assert imp.periodic_links[0].affine_transform is not None
    assert np.allclose(np.asarray(imp.periodic_links[0].affine_transform), affine)
    assert np.array_equal(
        np.asarray(imp.periodic_links[0].node_pairs),
        [[9, 1], [10, 4], [11, 5], [12, 8]],
    )
    assert len(imp.field_steps) == 3
    fmap = {(fs.name, fs.step_index): fs for fs in imp.field_steps}
    assert fmap[("velocity", 1)].component_count == 3
    assert fmap[("stress", 1)].component_count == 9
    assert np.allclose(
        np.asarray(fmap[("stress", 1)].values),
        np.tile(np.eye(3, dtype=np.float64).reshape((1, 9)), (2, 1)),
    )
    assert {a.name for a in imp.attributes} == {"phi", "velocity", "stress"}


@pytest.mark.parametrize("binary", [False, True])
def test_gmsh_msh22_ascii_and_binary_roundtrip(tmp_path: Path, binary: bool) -> None:
    mesh = _two_tet_mesh()
    policy = GmshInteropPolicy()
    zone = MeshZone("domain", MeshZoneRole.REGION, _scope(mesh, 3, [0, 1]))
    attr = MeshAttribute(
        "density",
        MeshAttributeRole.USER,
        _scope(mesh, 3, [0, 1]),
        np.asarray([1.2, 2.4], dtype=np.float64),
    )
    periodic = (
        GmshPeriodicLink(
            1, 2, 1, np.asarray([[2, 1]], dtype=np.int64), affine_transform=np.eye(4)
        ),
    )
    out_path = tmp_path / f"msh22_{'bin' if binary else 'asc'}.msh"
    exp = write_gmsh_msh4(
        out_path,
        mesh,
        policy,
        attributes=(attr,),
        zones=(zone,),
        periodic_links=periodic,
        binary=binary,
        mesh_version="2.2",
    )
    assert exp.mesh_version == "2.2"
    assert exp.report.status is AdapterStatus.LOSSLESS

    imp = read_gmsh_msh4(out_path, policy, trusted_root=tmp_path)
    assert imp.mesh_version == "2.2"
    assert imp.binary is binary
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert np.allclose(np.asarray(imp.mesh.coordinates), np.asarray(mesh.coordinates))
    assert {z.name for z in imp.zones} == {"domain"}
    assert len(imp.periodic_links) == 1
    assert len(imp.attributes) == 1
    assert np.allclose(np.asarray(imp.attributes[0].values), [1.2, 2.4])


@pytest.mark.parametrize(
    ("cell_kind", "order", "serendipity", "binary"),
    [
        ("interval", 3, False, False),
        ("interval", 4, False, True),
        ("triangle", 2, False, False),
        ("triangle", 3, False, True),
        ("triangle", 4, False, False),
        ("quadrilateral", 2, True, False),
        ("quadrilateral", 3, False, True),
        ("quadrilateral", 4, False, False),
        ("tetrahedron", 2, False, True),  # tests Gmsh edge 8/9 swap!
        ("tetrahedron", 3, False, False),
        ("tetrahedron", 4, False, True),
        ("hexahedron", 2, True, False),  # tests Gmsh hex20 edge ordering!
        ("hexahedron", 2, False, True),
        ("hexahedron", 3, False, False),
        ("hexahedron", 4, False, True),
        ("prism", 2, True, False),
        ("prism", 2, False, True),
        ("prism", 3, False, False),
        ("pyramid", 2, True, True),
        ("pyramid", 2, False, False),
        ("pyramid", 3, False, True),
    ],
)
def test_gmsh4_high_order_and_serendipity_roundtrip(
    tmp_path: Path, cell_kind: str, order: int, serendipity: bool, binary: bool
) -> None:
    mesh, geom = _high_order_single_cell(
        cell_kind, order, serendipity=serendipity, use_gmsh_factory=True
    )
    policy = GmshInteropPolicy()
    out_path = tmp_path / f"gmsh_{cell_kind}_p{order}_{int(serendipity)}.msh"
    exp = write_gmsh_msh4(out_path, mesh, policy, geometry=geom, binary=binary)
    assert exp.report.status is AdapterStatus.LOSSLESS

    imp = read_gmsh_msh4(out_path, policy, trusted_root=tmp_path)
    assert imp.report.status is AdapterStatus.LOSSLESS
    dim = mesh.topological_dimension
    probe = np.full((1, 1, dim), 0.22 if dim == 3 else 0.31, dtype=np.float64)
    expected = geom.evaluate(mesh, np.asarray([0], dtype=np.int64), probe)
    actual = imp.geometry.evaluate(imp.mesh, np.asarray([1], dtype=np.int64), probe)[
        ..., : expected.shape[-1]
    ]
    assert np.allclose(actual, expected, atol=1.0e-11)


def test_gmsh4_parametric_nodes_and_refusals(tmp_path: Path) -> None:
    # Parametric $Nodes block in MSH 4.1 ASCII
    msh_text = """$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 3 1 3
2 1 1 3
1
2
3
0 0 0 0.0 0.0
1 0 0 1.0 0.0
0 1 0 0.0 1.0
$EndNodes
$Elements
1 1 1 1
2 1 2 1
1 1 2 3
$EndElements
"""
    p = tmp_path / "param.msh"
    p.write_text(msh_text, encoding="ascii")
    policy = GmshInteropPolicy()
    imp = read_gmsh_msh4(p, policy, trusted_root=tmp_path)
    assert len(imp.parametric_coordinates) == 1
    edim, etag, tags, uv = imp.parametric_coordinates[0]
    assert (edim, etag) == (2, 1)
    assert np.array_equal(np.asarray(tags), [1, 2, 3])
    assert np.allclose(np.asarray(uv), [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    # Malformed refusal
    bad = tmp_path / "bad.msh"
    bad.write_text("$NotFormat\n1\n$EndNotFormat\n", encoding="ascii")
    with pytest.raises(ResourceReadError) as exc_bad:
        read_gmsh_msh4(bad, policy, trusted_root=tmp_path)
    assert exc_bad.value.reason == "malformed"

    # Limit refusal
    with pytest.raises(ResourceReadError) as exc_lim:
        read_gmsh_msh4(p, GmshInteropPolicy(maximum_vertices=2), trusted_root=tmp_path)
    assert exc_lim.value.reason == "limit"

    # Lossy refusal when writing entities to MSH 2.2 with allow_lossy=False
    ent = (GmshEntityClassification(2, 1, (0, 0, 0), (1, 1, 0)),)
    with pytest.raises(AdapterError):
        write_gmsh_msh4(
            tmp_path / "lossy22.msh",
            imp.mesh,
            policy,
            entities=ent,
            mesh_version="2.2",
        )
    # Check exact Gmsh tet10 reference node 8 vs 9 (edge 2-3 then 3-1)
    tet10_ref = _gmsh_reference_nodes(11)
    assert np.allclose(tet10_ref[8], [0.0, 0.5, 0.5])
    assert np.allclose(tet10_ref[9], [0.5, 0.0, 0.5])


# ---------------------------------------------------------------------------
# 3. Native OpenFOAM polyMesh Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("file_format", ["ascii", "binary"])
def test_openfoam_voronoi_polyhedral_roundtrip(
    tmp_path: Path, file_format: OpenFoamFormat
) -> None:
    poly_mesh = _voronoi_pentagonal_polyhedral_mesh()
    policy = OpenFoamInteropPolicy()
    conn = poly_mesh.connectivity
    assert isinstance(conn, PolyhedralConnectivity)
    f_gids = np.asarray(conn.face_global_ids, dtype=np.int64)
    bnd_mask = np.asarray(conn.boundary_faces, dtype=np.bool_)
    bnd_fids = f_gids[bnd_mask]
    # Split boundary faces into 3 patches: wall, cyclic_left, cyclic_right (plus remaining as patch)
    p_wall = MeshPatch("walls", _scope(poly_mesh, 2, bnd_fids[:-4]))
    p_inlet = MeshPatch("inlet", _scope(poly_mesh, 2, bnd_fids[-4:-2]))
    p_cyc_a = MeshPatch("cyc_a", _scope(poly_mesh, 2, [bnd_fids[-2]]))
    p_cyc_b = MeshPatch("cyc_b", _scope(poly_mesh, 2, [bnd_fids[-1]]))

    z_pent = MeshZone("pent_region", MeshZoneRole.REGION, _scope(poly_mesh, 3, [0]))
    z_hex = MeshZone("hex_region", MeshZoneRole.REGION, _scope(poly_mesh, 3, [1]))
    lb_faces = MeshLabel("baffle_faces", _scope(poly_mesh, 2, [f_gids[~bnd_mask][0]]))
    lb_pts = MeshLabel("anchor_pts", _scope(poly_mesh, 0, [0, 5]))
    attr_p = MeshAttribute(
        "p",
        MeshAttributeRole.USER,
        _scope(poly_mesh, 3, [0, 1]),
        np.asarray([101325.0, 101310.5], dtype=np.float64),
    )
    attr_u = MeshAttribute(
        "U",
        MeshAttributeRole.USER,
        _scope(poly_mesh, 3, [0, 1]),
        np.asarray([[1.0, 0.2, -0.1], [1.5, 0.0, 0.3]], dtype=np.float64),
    )

    out_dir = tmp_path / f"voronoi_polyMesh_{file_format}"
    exp = write_openfoam_polymesh(
        out_dir,
        poly_mesh,
        policy,
        patches=(p_wall, p_inlet, p_cyc_a, p_cyc_b),
        zones=(z_pent, z_hex),
        labels=(lb_faces, lb_pts),
        attributes=(attr_p, attr_u),
        patch_types={
            "walls": "wall",
            "inlet": "patch",
            "cyc_a": "cyclic",
            "cyc_b": "cyclic",
        },
        neighbour_patches={"cyc_a": "cyc_b", "cyc_b": "cyc_a"},
        file_format=file_format,
    )
    assert isinstance(exp, OpenFoamExportResult)
    assert exp.file_format == file_format
    assert exp.internal_face_count == 1
    assert exp.total_face_count == conn.face_count
    assert exp.report.status is AdapterStatus.LOSSLESS

    imp = read_openfoam_polymesh(out_dir, policy, trusted_root=tmp_path)
    assert isinstance(imp, OpenFoamImportResult)
    assert imp.file_format == file_format
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert isinstance(imp.mesh.connectivity, PolyhedralConnectivity)
    assert imp.mesh.connectivity.cell_count == 2
    assert imp.mesh.connectivity.face_count == conn.face_count
    assert np.allclose(
        np.asarray(imp.mesh.coordinates), np.asarray(poly_mesh.coordinates)
    )

    # Strict OpenFOAM owner < neighbour invariant
    own = np.asarray(imp.owner)
    nbr = np.asarray(imp.neighbour)
    assert imp.internal_face_count == 1
    assert np.all(own[: imp.internal_face_count] < nbr)

    # Boundary patch types, contiguity, and cyclic neighbourPatch
    bp_map = {bp.name: bp for bp in imp.boundary_patches}
    assert bp_map["walls"].patch_type == "wall"
    assert bp_map["inlet"].patch_type == "patch"
    assert bp_map["cyc_a"].patch_type == "cyclic"
    assert bp_map["cyc_a"].neighbour_patch == "cyc_b"
    assert bp_map["cyc_b"].neighbour_patch == "cyc_a"
    assert {p.name for p in imp.patches} == {"walls", "inlet", "cyc_a", "cyc_b"}
    assert {z.name for z in imp.zones} == {"pent_region", "hex_region"}
    assert {lb.name for lb in imp.labels} == {"baffle_faces", "anchor_pts"}

    # volScalarField & volVectorField attributes
    amap = {a.name: np.asarray(a.values) for a in imp.attributes}
    assert np.allclose(amap["p"], [101325.0, 101310.5])
    assert np.allclose(amap["U"], [[1.0, 0.2, -0.1], [1.5, 0.0, 0.3]])


@pytest.mark.parametrize("mesh_kind", ["tet", "hex"])
@pytest.mark.parametrize("file_format", ["ascii", "binary"])
def test_openfoam_standard_tet_and_hex_export_roundtrip(
    tmp_path: Path, mesh_kind: str, file_format: OpenFoamFormat
) -> None:
    mesh = _two_tet_mesh() if mesh_kind == "tet" else _two_hex_mesh()
    policy = OpenFoamInteropPolicy()
    out_dir = tmp_path / f"of_{mesh_kind}_{file_format}"
    exp = write_openfoam_polymesh(out_dir, mesh, policy, file_format=file_format)
    assert exp.report.status is AdapterStatus.LOSSLESS
    assert exp.internal_face_count == 1

    imp = read_openfoam_polymesh(out_dir, policy, trusted_root=tmp_path)
    assert imp.report.status is AdapterStatus.LOSSLESS
    assert imp.mesh.connectivity.cell_count == 2
    own = np.asarray(imp.owner)
    nbr = np.asarray(imp.neighbour)
    assert np.all(own[: imp.internal_face_count] < nbr)

    # Verify outward geometric normal orientation on internal face (owner -> neighbour)
    pts = np.asarray(imp.mesh.coordinates, dtype=np.float64)
    conn = imp.mesh.connectivity
    assert isinstance(conn, PolyhedralConnectivity)
    # Compute cell centroids from cell vertices
    cv_off = np.asarray(conn.cell_vertex_offsets, dtype=np.int64)
    cv_val = np.asarray(conn.cell_vertex_values, dtype=np.int32)
    c_gids = np.asarray(conn.cell_global_ids, dtype=np.int64)
    centroids = {}
    for row in range(conn.cell_count):
        verts = cv_val[int(cv_off[row]) : int(cv_off[row + 1])]
        centroids[int(c_gids[row])] = np.mean(pts[verts], axis=0)
    # Read back face 0 loop from faces directly via imp.mesh
    # Verify cell 0 -> cell 1 direction matches outward normal of owner's face loop
    cf_off = np.asarray(conn.cell_face_offsets, dtype=np.int64)
    cf_val = np.asarray(conn.cell_face_values, dtype=np.int32)
    cf_sgn = np.asarray(conn.cell_face_sign_values, dtype=np.float64)
    fv_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    fv_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
    row_c0 = int(np.flatnonzero(c_gids == 0)[0])
    for pos in range(int(cf_off[row_c0]), int(cf_off[row_c0 + 1])):
        fi = int(cf_val[pos])
        loop = fv_val[int(fv_off[fi]) : int(fv_off[fi + 1])]
        if cf_sgn[pos] < 0.0:
            loop = loop[::-1]
        face_pts = pts[loop]
        normal = np.cross(face_pts[1] - face_pts[0], face_pts[2] - face_pts[0])
        assert float(np.dot(normal, np.mean(face_pts, axis=0) - centroids[0])) > 0.0


def test_openfoam_comments_uniform_field_and_refusals(tmp_path: Path) -> None:
    # Build a valid case under constant/polyMesh with C/C++ comments and a uniform field
    mesh = _two_tet_mesh()
    policy = OpenFoamInteropPolicy()
    case_dir = tmp_path / "case"
    pm_dir = case_dir / "constant" / "polyMesh"
    write_openfoam_polymesh(pm_dir, mesh, policy, file_format="ascii")
    # Inject C++ and C comments into points
    pts_path = pm_dir / "points"
    pts_path.write_text(
        "// leading comment\n/* block\ncomment */\n"
        + pts_path.read_text(encoding="ascii"),
        encoding="ascii",
    )
    # Add uniform volScalarField
    (case_dir / "0").mkdir(parents=True)
    (case_dir / "0" / "T").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class volScalarField;
    object T;
}
dimensions [0 0 0 1 0 0 0];
internalField uniform 293.15;
boundaryField {}
""",
        encoding="ascii",
    )
    imp = read_openfoam_polymesh(case_dir, policy, trusted_root=tmp_path)
    assert imp.mesh.connectivity.cell_count == 2
    amap = {a.name: np.asarray(a.values) for a in imp.attributes}
    assert np.allclose(amap["T"], [293.15, 293.15])

    # Malformed refusal: owner >= neighbour on internal face
    bad_dir = tmp_path / "bad_owner"
    write_openfoam_polymesh(bad_dir, mesh, policy, file_format="ascii")
    nbr_file = bad_dir / "neighbour"
    nbr_file.write_text(
        nbr_file.read_text(encoding="ascii").replace("\n1\n", "\n0\n"),
        encoding="ascii",
    )
    with pytest.raises(ResourceSetReadError) as exc_own:
        read_openfoam_polymesh(bad_dir, policy, trusted_root=tmp_path)
    assert exc_own.value.reason == "malformed"

    # Resource-set limit refusal
    tight = OpenFoamInteropPolicy(maximum_vertices=2)
    with pytest.raises(ResourceSetReadError) as exc_lim:
        read_openfoam_polymesh(pm_dir, tight, trusted_root=tmp_path)
    assert exc_lim.value.reason == "limit"

    # Verify OpenFoamBoundaryPatch validation
    bp = OpenFoamBoundaryPatch("inlet", "patch", 4, 10)
    assert bp.n_faces == 4 and bp.start_face == 10
