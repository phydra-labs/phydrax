#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract and round-trip tests for native Exodus II, Gmsh MSH 4.1/2.2, and OpenFOAM codecs."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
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
from phydrax.discretization.finite_volume import UnstructuredFiniteVolumePlan
from phydrax.interchange import (
    OpenFoamFiniteVolumeBridge,
    unstructured_fv_plan_from_openfoam,
)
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


def _polygon_area_and_centroid_2d(xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Independent 2D shoelace area and centroid for a simple CCW polygon."""
    x = xy[:, 0]
    y = xy[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    signed_area = 0.5 * float(np.sum(cross))
    area = abs(signed_area)
    cx = float(np.sum((x + x_next) * cross)) / (6.0 * signed_area)
    cy = float(np.sum((y + y_next) * cross)) / (6.0 * signed_area)
    return area, np.asarray([cx, cy], dtype=np.float64)


def _three_cell_mixed_vertex_openfoam_mesh() -> tuple[
    CellMesh, np.ndarray, np.ndarray, dict[str, set[tuple[int, ...]]]
]:
    """Three adjacent convex polyhedra with OpenFOAM cell order (12v, 8v, 10v).

    OpenFOAM cell 0: hexagonal prism (12 vertices)
    OpenFOAM cell 1: rectangular box (8 vertices)
    OpenFOAM cell 2: pentagonal prism (10 vertices)
    """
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
            [3.5, 0.2, 0.0],  # 18
            [3.5, 0.8, 0.0],  # 19
            [3.5, 0.2, 1.0],  # 20
            [3.5, 0.8, 1.0],  # 21
        ],
        dtype=np.float64,
    )
    hex_faces = [
        np.asarray([0, 1, 13, 12, 11, 10], dtype=np.int32),  # bottom (-z)
        np.asarray([5, 14, 15, 16, 17, 6], dtype=np.int32),  # top (+z)
        np.asarray([0, 5, 6, 1], dtype=np.int32),  # shared with pent (-x)
        np.asarray([0, 10, 14, 5], dtype=np.int32),
        np.asarray([10, 11, 15, 14], dtype=np.int32),
        np.asarray([11, 12, 16, 15], dtype=np.int32),  # shared with box (+x)
        np.asarray([12, 13, 17, 16], dtype=np.int32),
        np.asarray([13, 1, 6, 17], dtype=np.int32),
    ]
    box_faces = [
        np.asarray([11, 12, 19, 18], dtype=np.int32),  # bottom (-z)
        np.asarray([15, 20, 21, 16], dtype=np.int32),  # top (+z)
        np.asarray([11, 15, 16, 12], dtype=np.int32),  # shared with hex (-x)
        np.asarray([18, 19, 21, 20], dtype=np.int32),  # outlet (+x)
        np.asarray([11, 18, 20, 15], dtype=np.int32),  # front wall (-y)
        np.asarray([12, 16, 21, 19], dtype=np.int32),  # back wall (+y)
    ]
    pent_faces = [
        np.asarray([0, 4, 3, 2, 1], dtype=np.int32),  # bottom (-z)
        np.asarray([5, 6, 7, 8, 9], dtype=np.int32),  # top (+z)
        np.asarray([0, 1, 6, 5], dtype=np.int32),  # shared with hex (+x)
        np.asarray([1, 2, 7, 6], dtype=np.int32),
        np.asarray([2, 3, 8, 7], dtype=np.int32),  # inlet
        np.asarray([3, 4, 9, 8], dtype=np.int32),  # inlet
        np.asarray([4, 0, 5, 9], dtype=np.int32),
    ]
    mesh = CellMesh.from_polyhedra(
        coords,
        [hex_faces, box_faces, pent_faces],
        block_name="mixed_poly",
        cell_global_ids=np.asarray([0, 1, 2], dtype=np.int64),
    )

    hex_area, hex_c2d = _polygon_area_and_centroid_2d(coords[[0, 10, 11, 12, 13, 1], :2])
    box_area, box_c2d = _polygon_area_and_centroid_2d(coords[[11, 18, 19, 12], :2])
    pent_area, pent_c2d = _polygon_area_and_centroid_2d(coords[[0, 1, 2, 3, 4], :2])
    of_volumes = np.asarray([hex_area, box_area, pent_area], dtype=np.float64)
    of_centroids = np.asarray(
        [
            [hex_c2d[0], hex_c2d[1], 0.5],
            [box_c2d[0], box_c2d[1], 0.5],
            [pent_c2d[0], pent_c2d[1], 0.5],
        ],
        dtype=np.float64,
    )
    patch_vertex_sets = {
        "inlet": {tuple(sorted([2, 3, 8, 7])), tuple(sorted([3, 4, 9, 8]))},
        "outlet": {tuple(sorted([18, 19, 21, 20]))},
        "frontAndBack": {
            tuple(sorted([0, 1, 13, 12, 11, 10])),
            tuple(sorted([5, 14, 15, 16, 17, 6])),
            tuple(sorted([11, 12, 19, 18])),
            tuple(sorted([15, 20, 21, 16])),
            tuple(sorted([0, 4, 3, 2, 1])),
            tuple(sorted([5, 6, 7, 8, 9])),
        },
        "walls": {
            tuple(sorted([0, 10, 14, 5])),
            tuple(sorted([10, 11, 15, 14])),
            tuple(sorted([12, 13, 17, 16])),
            tuple(sorted([13, 1, 6, 17])),
            tuple(sorted([11, 18, 20, 15])),
            tuple(sorted([12, 16, 21, 19])),
            tuple(sorted([1, 2, 7, 6])),
            tuple(sorted([4, 0, 5, 9])),
        },
    }
    return mesh, of_volumes, of_centroids, patch_vertex_sets


def _mesh_patch_by_vertex_sets(
    mesh: CellMesh, patch_vertex_sets: dict[str, set[tuple[int, ...]]]
) -> tuple[MeshPatch, ...]:
    conn = mesh.connectivity
    assert isinstance(conn, PolyhedralConnectivity)
    f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    f_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
    f_gids = np.asarray(conn.face_global_ids, dtype=np.int64)
    bnd = np.asarray(conn.boundary_faces, dtype=np.bool_)
    by_name: dict[str, list[int]] = {name: [] for name in patch_vertex_sets}
    for row in range(conn.face_count):
        if not bnd[row]:
            continue
        key = tuple(sorted(int(v) for v in f_val[int(f_off[row]) : int(f_off[row + 1])]))
        matched = [name for name, keys in patch_vertex_sets.items() if key in keys]
        assert len(matched) == 1
        by_name[matched[0]].append(int(f_gids[row]))
    return tuple(
        MeshPatch(name, _scope(mesh, 2, by_name[name])) for name in patch_vertex_sets
    )


@pytest.mark.parametrize("file_format", ["ascii", "binary"])
def test_openfoam_fv_bridge_mixed_polyhedra_reordering_and_patches(
    tmp_path: Path, file_format: OpenFoamFormat
) -> None:
    mesh, of_volumes, of_centroids, patch_vertex_sets = (
        _three_cell_mixed_vertex_openfoam_mesh()
    )
    policy = OpenFoamInteropPolicy()
    patches = _mesh_patch_by_vertex_sets(mesh, patch_vertex_sets)
    of_pressure = np.asarray([101325.0, 101100.0, 101500.0], dtype=np.float64)
    attr_p = MeshAttribute(
        "p", MeshAttributeRole.USER, _scope(mesh, 3, [0, 1, 2]), of_pressure
    )
    attr_c = MeshAttribute(
        "C_ref", MeshAttributeRole.USER, _scope(mesh, 3, [0, 1, 2]), of_centroids
    )

    out_dir = tmp_path / f"mixed_poly_bridge_{file_format}"
    write_openfoam_polymesh(
        out_dir,
        mesh,
        policy,
        patches=patches,
        attributes=(attr_p, attr_c),
        patch_types={
            "inlet": "patch",
            "outlet": "patch",
            "frontAndBack": "empty",
            "walls": "wall",
        },
        file_format=file_format,
    )
    # Inject an extra_entries key into the OpenFOAM boundary dictionary to verify preservation.
    bnd_path = out_dir / "boundary"
    bnd_text = bnd_path.read_text(encoding="ascii")
    bnd_path.write_text(
        bnd_text.replace(
            "type            wall;",
            "type            wall;\n        inGroups        1(wall);",
        ),
        encoding="ascii",
    )

    imp = read_openfoam_polymesh(out_dir, policy, trusted_root=tmp_path)
    conn = imp.mesh.connectivity
    assert isinstance(conn, PolyhedralConnectivity)
    # Verify non-trivial face_global_ids and non-involution cell_global_ids ([1, 2, 0]).
    assert not np.array_equal(
        np.asarray(conn.face_global_ids, dtype=np.int64),
        np.arange(conn.face_count, dtype=np.int64),
    )
    assert np.array_equal(np.asarray(conn.cell_global_ids, dtype=np.int64), [1, 2, 0])

    bridge = unstructured_fv_plan_from_openfoam(
        imp, field_name="velocity", component_names=("ux", "uy", "uz")
    )
    assert isinstance(bridge, OpenFoamFiniteVolumeBridge)
    assert isinstance(bridge.plan, UnstructuredFiniteVolumePlan)
    assert bridge.plan.field_name == "velocity"
    assert bridge.plan.component_names == ("ux", "uy", "uz")

    # Verify exact non-involution cell permutation maps and int32 dtypes.
    assert bridge.openfoam_cell_to_mesh_cell.dtype == jnp.int32
    assert bridge.mesh_cell_to_openfoam_cell.dtype == jnp.int32
    assert np.array_equal(np.asarray(bridge.mesh_cell_to_openfoam_cell), [1, 2, 0])
    assert np.array_equal(np.asarray(bridge.openfoam_cell_to_mesh_cell), [2, 0, 1])
    assert not np.array_equal(
        np.asarray(bridge.mesh_cell_to_openfoam_cell),
        np.asarray(bridge.openfoam_cell_to_mesh_cell),
    )

    # Verify patch_names and patch_metadata 1-to-1 alignment and preserved metadata.
    assert bridge.plan.patch_names == ("frontAndBack", "inlet", "outlet", "walls")
    assert tuple(bp.name for bp in bridge.patch_metadata) == bridge.plan.patch_names
    bp_by_name = {bp.name: bp for bp in bridge.patch_metadata}
    assert bp_by_name["frontAndBack"].patch_type == "empty"
    assert bp_by_name["inlet"].patch_type == "patch"
    assert bp_by_name["outlet"].patch_type == "patch"
    assert bp_by_name["walls"].patch_type == "wall"
    assert dict(bp_by_name["walls"].extra_entries) == {"inGroups": "1(wall)"}
    assert tuple(bp.n_faces for bp in bridge.patch_metadata) == (6, 2, 1, 8)

    # Prepare FV discretization and verify physical cell & boundary face geometry.
    disc = bridge.plan.prepare()
    assert disc.boundary_patch_names == bridge.plan.patch_names

    mapped_volumes = bridge.map_openfoam_cell_field(of_volumes)
    mapped_centroids = bridge.map_openfoam_cell_field(of_centroids)
    assert np.allclose(
        np.asarray(mapped_volumes), np.asarray(disc.cell_volumes), atol=1e-12
    )
    assert np.allclose(
        np.asarray(mapped_centroids), np.asarray(disc.cell_centers), atol=1e-12
    )
    assert np.allclose(
        np.asarray(bridge.map_mesh_cell_field_to_openfoam(disc.cell_centers)),
        of_centroids,
        atol=1e-12,
    )
    assert np.allclose(
        np.asarray(bridge.map_mesh_cell_field_to_openfoam(disc.cell_volumes)),
        of_volumes,
        atol=1e-12,
    )

    # Verify imported OpenFOAM volScalarField / volVectorField attributes map losslessly.
    attr_map = {a.name: np.asarray(a.values) for a in imp.attributes}
    mesh_p = bridge.map_openfoam_cell_field(attr_map["p"])
    mesh_c = bridge.map_openfoam_cell_field(attr_map["C_ref"])
    assert np.allclose(np.asarray(mesh_p), [101100.0, 101500.0, 101325.0], atol=1e-12)
    assert np.allclose(np.asarray(mesh_c), np.asarray(disc.cell_centers), atol=1e-12)
    assert np.allclose(
        np.asarray(bridge.map_mesh_cell_field_to_openfoam(mesh_p)),
        of_pressure,
        atol=1e-12,
    )
    assert np.allclose(
        np.asarray(bridge.map_mesh_cell_field_to_openfoam(mesh_c)),
        of_centroids,
        atol=1e-12,
    )

    # Verify JIT and AD compatibility of the mapping methods.
    @eqx.filter_jit
    def roundtrip_sum(b: OpenFoamFiniteVolumeBridge, x: jax.Array) -> jax.Array:
        return jnp.sum(
            b.map_mesh_cell_field_to_openfoam(b.map_openfoam_cell_field(x)) ** 2
        )

    grad_p = jax.grad(lambda x: roundtrip_sum(bridge, x))(jnp.asarray(of_pressure))
    assert np.allclose(np.asarray(grad_p), 2.0 * of_pressure, atol=1e-12)

    # Verify exact boundary face centers, areas, and outward normals per patch.
    f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    f_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
    face_centers = np.asarray(disc.face_centers)
    face_measures = np.asarray(disc.face_measures)
    area_vectors = np.asarray(disc.area_vectors)
    owners = np.asarray(disc.owner_cells)
    cell_centers = np.asarray(disc.cell_centers)
    patch_ids = np.asarray(disc.boundary_patch_ids)

    for patch_idx, name in enumerate(bridge.plan.patch_names):
        rows = np.asarray(bridge.plan.patch_faces[patch_idx], dtype=np.int32)
        assert np.array_equal(np.flatnonzero(patch_ids == patch_idx), rows)
        seen_keys = {
            tuple(sorted(int(v) for v in f_val[int(f_off[r]) : int(f_off[r + 1])]))
            for r in rows.tolist()
        }
        assert seen_keys == patch_vertex_sets[name]
        # Every boundary face area vector must point strictly outward from its owner cell.
        for r in rows.tolist():
            outward = float(
                np.dot(area_vectors[r], face_centers[r] - cell_centers[owners[r]])
            )
            assert outward > 0.0

    # Check exact outlet face geometry (x=3.5, y in [0.2, 0.8], z in [0, 1], normal +x).
    outlet_idx = bridge.plan.patch_names.index("outlet")
    outlet_rows = np.asarray(bridge.plan.patch_faces[outlet_idx], dtype=np.int32)
    assert outlet_rows.size == 1
    r_out = int(outlet_rows[0])
    assert np.allclose(face_centers[r_out], [3.5, 0.5, 0.5], atol=1e-12)
    assert face_measures[r_out] == pytest.approx(0.6, abs=1e-12)
    assert np.allclose(
        area_vectors[r_out] / face_measures[r_out], [1.0, 0.0, 0.0], atol=1e-12
    )

    # Check frontAndBack faces lie on z=0 (-z) and z=1 (+z) with total area 2 * sum(volumes).
    fb_idx = bridge.plan.patch_names.index("frontAndBack")
    fb_rows = np.asarray(bridge.plan.patch_faces[fb_idx], dtype=np.int32)
    assert float(np.sum(face_measures[fb_rows])) == pytest.approx(
        2.0 * float(np.sum(of_volumes)), abs=1e-12
    )
    for r in fb_rows.tolist():
        unit_n = area_vectors[r] / face_measures[r]
        expected_n = [0.0, 0.0, -1.0] if face_centers[r, 2] < 0.5 else [0.0, 0.0, 1.0]
        assert np.allclose(unit_n, expected_n, atol=1e-12)

    # Check walls are strictly vertical lateral faces (nz == 0).
    walls_idx = bridge.plan.patch_names.index("walls")
    walls_rows = np.asarray(bridge.plan.patch_faces[walls_idx], dtype=np.int32)
    assert np.allclose(area_vectors[walls_rows, 2], 0.0, atol=1e-12)

    # Check inlet faces sit on x < 0.2 and point strictly toward -x.
    inlet_idx = bridge.plan.patch_names.index("inlet")
    inlet_rows = np.asarray(bridge.plan.patch_faces[inlet_idx], dtype=np.int32)
    assert np.all(face_centers[inlet_rows, 0] < 0.2)
    assert np.all(area_vectors[inlet_rows, 0] < 0.0)


@pytest.mark.parametrize("mesh_kind", ["hex", "tet"])
@pytest.mark.parametrize("file_format", ["ascii", "binary"])
def test_openfoam_fv_bridge_hex_and_tet_roundtrip(
    tmp_path: Path, mesh_kind: str, file_format: OpenFoamFormat
) -> None:
    mesh = _two_hex_mesh() if mesh_kind == "hex" else _two_tet_mesh()
    policy = OpenFoamInteropPolicy()
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    bnd_mask = np.asarray(mesh.boundary_masks[2], dtype=np.bool_)
    bnd_fids = face_ids[bnd_mask]
    patches = (
        MeshPatch("inlet", _scope(mesh, 2, bnd_fids[:1])),
        MeshPatch("outlet", _scope(mesh, 2, bnd_fids[1:2])),
        MeshPatch("walls", _scope(mesh, 2, bnd_fids[2:])),
    )
    out_dir = tmp_path / f"of_bridge_{mesh_kind}_{file_format}"
    write_openfoam_polymesh(
        out_dir,
        mesh,
        policy,
        patches=patches,
        patch_types={"inlet": "patch", "outlet": "patch", "walls": "wall"},
        file_format=file_format,
    )
    imp = read_openfoam_polymesh(out_dir, policy, trusted_root=tmp_path)
    bridge = unstructured_fv_plan_from_openfoam(imp)
    disc = bridge.plan.prepare()

    assert bridge.plan.patch_names == ("inlet", "outlet", "walls")
    assert tuple(bp.patch_type for bp in bridge.patch_metadata) == (
        "patch",
        "patch",
        "wall",
    )
    expected_total_vol = 2.0 if mesh_kind == "hex" else 0.5
    assert float(np.sum(np.asarray(disc.cell_volumes))) == pytest.approx(
        expected_total_vol, abs=1e-12
    )
    expected_of_centroids = (
        np.asarray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], dtype=np.float64)
        if mesh_kind == "hex"
        else np.asarray([[0.25, 0.25, 0.25], [0.5, 0.5, 0.5]], dtype=np.float64)
    )
    assert np.allclose(
        np.asarray(bridge.map_openfoam_cell_field(expected_of_centroids)),
        np.asarray(disc.cell_centers),
        atol=1e-12,
    )
    assert np.allclose(
        np.asarray(bridge.map_mesh_cell_field_to_openfoam(disc.cell_centers)),
        expected_of_centroids,
        atol=1e-12,
    )
    # Scalar and vector field round-trip matches physical centroids.
    scalar_of = np.asarray([10.0, 20.0], dtype=np.float64)
    vec_of = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    assert np.allclose(
        np.asarray(
            bridge.map_mesh_cell_field_to_openfoam(
                bridge.map_openfoam_cell_field(scalar_of)
            )
        ),
        scalar_of,
    )
    assert np.allclose(
        np.asarray(
            bridge.map_mesh_cell_field_to_openfoam(bridge.map_openfoam_cell_field(vec_of))
        ),
        vec_of,
    )


def test_openfoam_fv_bridge_zero_face_patches_and_cyclic_metadata(
    tmp_path: Path,
) -> None:
    mesh = _two_hex_mesh()
    policy = OpenFoamInteropPolicy()
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    bnd_mask = np.asarray(mesh.boundary_masks[2], dtype=np.bool_)
    bnd_fids = face_ids[bnd_mask]
    patches = (
        MeshPatch("walls", _scope(mesh, 2, bnd_fids[:-2])),
        MeshPatch("cyc_a", _scope(mesh, 2, bnd_fids[-2:-1])),
        MeshPatch("cyc_b", _scope(mesh, 2, bnd_fids[-1:])),
    )
    out_dir = tmp_path / "of_zero_face_patches"
    exp = write_openfoam_polymesh(
        out_dir,
        mesh,
        policy,
        patches=patches,
        patch_types={"walls": "wall", "cyc_a": "cyclic", "cyc_b": "cyclic"},
        neighbour_patches={"cyc_a": "cyc_b", "cyc_b": "cyc_a"},
        file_format="ascii",
    )
    # Add two zero-face patches: one between non-empty patches and one at the end.
    bp0, bp1, bp2 = exp.boundary_patches
    mid_start = bp1.start_face
    end_start = exp.total_face_count
    boundary_text = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       polyBoundaryMesh;
    location    "constant/polyMesh";
    object      boundary;
}}

5
(
    {bp0.name}
    {{
        type            {bp0.patch_type};
        nFaces          {bp0.n_faces};
        startFace       {bp0.start_face};
    }}
    empty_mid
    {{
        type            empty;
        nFaces          0;
        startFace       {mid_start};
    }}
    {bp1.name}
    {{
        type            {bp1.patch_type};
        nFaces          {bp1.n_faces};
        startFace       {bp1.start_face};
        neighbourPatch  {bp1.neighbour_patch};
    }}
    {bp2.name}
    {{
        type            {bp2.patch_type};
        nFaces          {bp2.n_faces};
        startFace       {bp2.start_face};
        neighbourPatch  {bp2.neighbour_patch};
    }}
    empty_end
    {{
        type            patch;
        nFaces          0;
        startFace       {end_start};
        inGroups        1(unused);
    }}
)
"""
    (out_dir / "boundary").write_text(boundary_text, encoding="ascii")

    imp = read_openfoam_polymesh(out_dir, policy, trusted_root=tmp_path)
    assert len(imp.boundary_patches) == 5
    # read_openfoam_polymesh only emits MeshPatch objects for non-empty patches.
    assert len(imp.patches) == 3

    bridge = unstructured_fv_plan_from_openfoam(imp)
    bridge_repeat = unstructured_fv_plan_from_openfoam(imp)
    bridge_renamed = unstructured_fv_plan_from_openfoam(imp, field_name="pressure")
    assert bridge.bridge_id == bridge_repeat.bridge_id
    assert bridge.bridge_id != bridge_renamed.bridge_id

    assert bridge.plan.patch_names == (
        "cyc_a",
        "cyc_b",
        "empty_end",
        "empty_mid",
        "walls",
    )
    assert tuple(bp.name for bp in bridge.patch_metadata) == bridge.plan.patch_names
    bp_map = {bp.name: bp for bp in bridge.patch_metadata}
    assert bp_map["empty_mid"].n_faces == 0
    assert bp_map["empty_mid"].patch_type == "empty"
    assert bp_map["empty_mid"].start_face == mid_start
    assert bp_map["empty_end"].n_faces == 0
    assert bp_map["empty_end"].start_face == end_start
    assert dict(bp_map["empty_end"].extra_entries) == {"inGroups": "1(unused)"}
    assert bp_map["cyc_a"].neighbour_patch == "cyc_b"
    assert bp_map["cyc_b"].neighbour_patch == "cyc_a"

    disc = bridge.plan.prepare()
    patch_ids = np.asarray(disc.boundary_patch_ids)
    for idx, bp in enumerate(bridge.patch_metadata):
        assert int(np.sum(patch_ids == idx)) == bp.n_faces


@pytest.fixture(scope="module")
def two_hex_openfoam_import(
    tmp_path_factory: pytest.TempPathFactory,
) -> OpenFoamImportResult:
    mesh = _two_hex_mesh()
    policy = OpenFoamInteropPolicy()
    root = tmp_path_factory.mktemp("of_bridge")
    out_dir = root / "polyMesh"
    write_openfoam_polymesh(out_dir, mesh, policy, file_format="ascii")
    return read_openfoam_polymesh(out_dir, policy, trusted_root=root)


@pytest.fixture(scope="module")
def two_hex_openfoam_bridge(
    two_hex_openfoam_import: OpenFoamImportResult,
) -> OpenFoamFiniteVolumeBridge:
    return unstructured_fv_plan_from_openfoam(two_hex_openfoam_import)


def test_openfoam_fv_bridge_rejects_wrong_object_kinds(
    two_hex_openfoam_bridge: OpenFoamFiniteVolumeBridge,
) -> None:
    bridge = two_hex_openfoam_bridge

    # @checked runtime type enforcement.
    with pytest.raises(TypeError):
        unstructured_fv_plan_from_openfoam("not_an_import_result")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        OpenFoamFiniteVolumeBridge(
            "not_a_plan",  # ty: ignore[invalid-argument-type]
            bridge.patch_metadata,
            bridge.openfoam_cell_to_mesh_cell,
            bridge.mesh_cell_to_openfoam_cell,
        )


def test_openfoam_fv_bridge_rejects_incompatible_cell_field_axes(
    two_hex_openfoam_bridge: OpenFoamFiniteVolumeBridge,
) -> None:
    bridge = two_hex_openfoam_bridge
    # Cell field mapping rejects scalar (0-D) and mismatched leading axis.
    with pytest.raises(ValueError, match="leading axis"):
        bridge.map_openfoam_cell_field(1.0)
    with pytest.raises(ValueError, match="leading axis"):
        bridge.map_openfoam_cell_field(np.zeros((3,), dtype=np.float64))
    with pytest.raises(ValueError, match="leading axis"):
        bridge.map_mesh_cell_field_to_openfoam(np.zeros((3, 3), dtype=np.float64))


def test_openfoam_fv_bridge_rejects_patch_metadata_and_permutation_mismatches(
    two_hex_openfoam_bridge: OpenFoamFiniteVolumeBridge,
) -> None:
    bridge = two_hex_openfoam_bridge
    # Bridge constructor rejects bad metadata and non-inverse permutations.
    with pytest.raises(TypeError, match="OpenFoamBoundaryPatch"):
        OpenFoamFiniteVolumeBridge(
            bridge.plan,
            ("bad_patch",),  # ty: ignore[invalid-argument-type]
            bridge.openfoam_cell_to_mesh_cell,
            bridge.mesh_cell_to_openfoam_cell,
        )
    with pytest.raises(ValueError, match="align"):
        OpenFoamFiniteVolumeBridge(
            bridge.plan,
            (OpenFoamBoundaryPatch("wrong_name", "patch", 10, 1),),
            bridge.openfoam_cell_to_mesh_cell,
            bridge.mesh_cell_to_openfoam_cell,
        )
    with pytest.raises(ValueError, match="face counts"):
        OpenFoamFiniteVolumeBridge(
            bridge.plan,
            (OpenFoamBoundaryPatch("defaultFaces", "patch", 9, 1),),
            bridge.openfoam_cell_to_mesh_cell,
            bridge.mesh_cell_to_openfoam_cell,
        )
    with pytest.raises(TypeError, match="integer dtype"):
        OpenFoamFiniteVolumeBridge(
            bridge.plan,
            bridge.patch_metadata,
            np.asarray([0.0, 1.0], dtype=np.float64),
            np.asarray([0, 1], dtype=np.int32),
        )
    with pytest.raises(ValueError, match="mutually inverse"):
        OpenFoamFiniteVolumeBridge(
            bridge.plan,
            bridge.patch_metadata,
            np.asarray([0, 0], dtype=np.int32),
            np.asarray([0, 1], dtype=np.int32),
        )


def test_openfoam_fv_plan_rejects_inconsistent_boundary_patch_inventory(
    two_hex_openfoam_import: OpenFoamImportResult,
) -> None:
    imp = two_hex_openfoam_import
    # Missing OpenFoamBoundaryPatch metadata for a MeshPatch.
    bad_no_meta = OpenFoamImportResult(
        imp.mesh,
        imp.geometry,
        (),
        imp.patches,
        imp.zones,
        imp.labels,
        imp.attributes,
        np.asarray(imp.owner),
        np.asarray(imp.neighbour),
        imp.file_format,
        imp.report,
    )
    with pytest.raises(ValueError, match="no matching OpenFoamBoundaryPatch"):
        unstructured_fv_plan_from_openfoam(bad_no_meta)

    # Duplicate OpenFoamBoundaryPatch names fail closed.
    bad_dup_bp = OpenFoamImportResult(
        imp.mesh,
        imp.geometry,
        (imp.boundary_patches[0], imp.boundary_patches[0]),
        imp.patches,
        imp.zones,
        imp.labels,
        imp.attributes,
        np.asarray(imp.owner),
        np.asarray(imp.neighbour),
        imp.file_format,
        imp.report,
    )
    with pytest.raises(ValueError, match="Duplicate OpenFOAM boundary patch"):
        unstructured_fv_plan_from_openfoam(bad_dup_bp)

    # Non-zero-face OpenFoamBoundaryPatch missing from result.patches.
    bad_missing_patch = OpenFoamImportResult(
        imp.mesh,
        imp.geometry,
        imp.boundary_patches,
        (),
        imp.zones,
        imp.labels,
        imp.attributes,
        np.asarray(imp.owner),
        np.asarray(imp.neighbour),
        imp.file_format,
        imp.report,
    )
    with pytest.raises(ValueError, match="missing from result.patches"):
        unstructured_fv_plan_from_openfoam(bad_missing_patch)

    # MeshPatch referencing an unknown face global ID fails closed.
    bad_gid_patch = MeshPatch("defaultFaces", _scope(imp.mesh, 2, [999_999]))
    bad_gid_result = OpenFoamImportResult(
        imp.mesh,
        imp.geometry,
        (OpenFoamBoundaryPatch("defaultFaces", "patch", 1, 1),),
        (bad_gid_patch,),
        imp.zones,
        imp.labels,
        imp.attributes,
        np.asarray(imp.owner),
        np.asarray(imp.neighbour),
        imp.file_format,
        imp.report,
    )
    with pytest.raises(ValueError, match="unknown face global ID"):
        unstructured_fv_plan_from_openfoam(bad_gid_result)

    # MeshPatch with wrong entity dimension (cells instead of faces).
    wrong_dim_patch = MeshPatch("defaultFaces", _scope(imp.mesh, 3, [0, 1]))
    bad_dim_result = OpenFoamImportResult(
        imp.mesh,
        imp.geometry,
        imp.boundary_patches,
        (wrong_dim_patch,),
        imp.zones,
        imp.labels,
        imp.attributes,
        np.asarray(imp.owner),
        np.asarray(imp.neighbour),
        imp.file_format,
        imp.report,
    )
    with pytest.raises(ValueError, match="scope does not match"):
        unstructured_fv_plan_from_openfoam(bad_dim_result)


def test_openfoam_fv_plan_rejects_non_volume_mesh_and_non_permutation_cell_ids(
    two_hex_openfoam_import: OpenFoamImportResult,
) -> None:
    imp = two_hex_openfoam_import
    # Non-3D mesh (2D triangle mesh) fails closed.
    tri_mesh = CellMesh(
        np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        (CellBlock("tris", "triangle", np.asarray([[0, 1, 2]], dtype=np.int32)),),
    )
    bad_2d_result = OpenFoamImportResult(
        tri_mesh,
        CellGeometrySpec.affine(tri_mesh),
        (),
        (),
        (),
        (),
        (),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        "ascii",
        imp.report,
    )
    with pytest.raises(ValueError, match="3D polyhedral or tetrahedral"):
        unstructured_fv_plan_from_openfoam(bad_2d_result)

    # Non-permutation cell_global_ids (10, 11 instead of 0, 1) must fail closed.
    tet_mesh = CellMesh.from_tetrahedra(
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        ),
        np.asarray([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32),
        cell_global_ids=np.asarray([10, 11], dtype=np.int64),
    )
    tet_face_ids = np.asarray(tet_mesh.entity_set(2).entity_ids, dtype=np.int64)
    tet_bnd_ids = tet_face_ids[np.asarray(tet_mesh.boundary_masks[2], dtype=np.bool_)]
    bad_cell_gids_result = OpenFoamImportResult(
        tet_mesh,
        CellGeometrySpec.affine(tet_mesh),
        (OpenFoamBoundaryPatch("boundary", "patch", tet_bnd_ids.size, 1),),
        (MeshPatch("boundary", _scope(tet_mesh, 2, tet_bnd_ids)),),
        (),
        (),
        (),
        np.asarray(imp.owner),
        np.asarray(imp.neighbour),
        imp.file_format,
        imp.report,
    )
    with pytest.raises(ValueError, match="permutation of 0..n_cells-1"):
        unstructured_fv_plan_from_openfoam(bad_cell_gids_result)


def test_openfoam_fv_plan_preserves_tetrahedral_patch_ids_and_volume(
    two_hex_openfoam_import: OpenFoamImportResult,
) -> None:
    imp = two_hex_openfoam_import
    # Valid direct TetrahedralConnectivity OpenFoamImportResult with non-identity face_global_ids.
    valid_tet_mesh = _two_tet_mesh()
    valid_tet_fids = np.asarray(valid_tet_mesh.entity_set(2).entity_ids, dtype=np.int64)
    assert not np.array_equal(
        valid_tet_fids, np.arange(valid_tet_fids.size, dtype=np.int64)
    )
    valid_tet_bnd = valid_tet_fids[
        np.asarray(valid_tet_mesh.boundary_masks[2], dtype=np.bool_)
    ]
    tet_result = OpenFoamImportResult(
        valid_tet_mesh,
        CellGeometrySpec.affine(valid_tet_mesh),
        (
            OpenFoamBoundaryPatch("inlet", "patch", 2, 1),
            OpenFoamBoundaryPatch("walls", "wall", valid_tet_bnd.size - 2, 3),
        ),
        (
            MeshPatch("inlet", _scope(valid_tet_mesh, 2, valid_tet_bnd[:2])),
            MeshPatch("walls", _scope(valid_tet_mesh, 2, valid_tet_bnd[2:])),
        ),
        (),
        (),
        (),
        np.zeros((valid_tet_fids.size,), dtype=np.int32),
        np.zeros((1,), dtype=np.int32),
        "ascii",
        imp.report,
    )
    tet_bridge = unstructured_fv_plan_from_openfoam(tet_result)
    assert tet_bridge.plan.patch_names == ("inlet", "walls")
    assert tuple(bp.n_faces for bp in tet_bridge.patch_metadata) == (
        2,
        valid_tet_bnd.size - 2,
    )
    tet_disc = tet_bridge.plan.prepare()
    assert float(np.sum(np.asarray(tet_disc.cell_volumes))) == pytest.approx(
        0.5, abs=1e-12
    )
