#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._mesh_file_profiles import mesh_file_profiles, resolve_mesh_file_profile
from phydrax.discretization._cell_ordering import (
    gmsh_reference_nodes,
    is_serendipity_cell_type,
    lagrange_node_permutation,
    MESHIO_CELL_TYPES,
    meshio_reference_nodes,
    reference_node_permutation,
    SERENDIPITY_CELL_TYPES,
    vtk_lagrange_reference_nodes,
)
from phydrax.discretization._reference_cell import reference_cell_topology


def _policy(
    *, allow_lossy: bool = False, file_profile: str | None = None
) -> phx.meshing.MeshInteropPolicy:
    return phx.meshing.MeshInteropPolicy(
        phx.SpatialCoordinateContract.si(),
        allow_lossy=allow_lossy,
        file_profile=file_profile,
    )


def _scope(
    mesh: phx.discretization.CellMesh, dimension: int, ids: Any = None
) -> phx.meshing.MeshingScope:
    entity_set = mesh.entity_set(dimension)
    return phx.meshing.MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        phx.meshing.MeshingEntityKind.MESH,
        dimension,
        entity_set.entity_set_id,
        entity_set.entity_ids if ids is None else ids,
    )


def test_mesh_file_profiles_include_vtkhdf_and_openfoam_polymesh() -> None:
    profiles = {profile.profile_id: profile for profile in mesh_file_profiles()}
    assert set(profiles) == {
        "cgns",
        "exodus",
        "gmsh",
        "obj",
        "off",
        "openfoam-polymesh",
        "ply",
        "stl",
        "tetgen",
        "vtk",
        "vtkhdf",
        "vtu",
        "xdmf",
    }
    vtkhdf = profiles["vtkhdf"]
    assert vtkhdf.format_name == "vtkhdf"
    assert vtkhdf.extensions == (".vtkhdf",)
    assert vtkhdf.carrier == "single-file"
    assert vtkhdf.readable and vtkhdf.writable
    assert resolve_mesh_file_profile("model.vtkhdf", None, direction="read") == vtkhdf
    assert resolve_mesh_file_profile("model.vtkhdf", None, direction="write") == vtkhdf

    foam = profiles["openfoam-polymesh"]
    assert foam.format_name == "openfoam-polymesh"
    assert foam.extensions == ()
    assert foam.carrier == "resource-set"
    assert foam.readable and foam.writable
    assert (
        resolve_mesh_file_profile("polyMesh", "openfoam-polymesh", direction="read")
        == foam
    )
    assert (
        resolve_mesh_file_profile("polyMesh", "openfoam-polymesh", direction="write")
        == foam
    )


def test_serendipity_and_high_order_cell_types_registered() -> None:
    assert SERENDIPITY_CELL_TYPES == frozenset(
        {"quad8", "hexahedron20", "wedge15", "pyramid13"}
    )
    for name in SERENDIPITY_CELL_TYPES:
        assert is_serendipity_cell_type(name)
        assert name in MESHIO_CELL_TYPES
    for name in (
        "line3",
        "line4",
        "line5",
        "triangle10",
        "triangle15",
        "quad16",
        "quad25",
        "tetra20",
        "tetra35",
        "hexahedron64",
        "hexahedron125",
        "wedge40",
        "pyramid30",
    ):
        assert not is_serendipity_cell_type(name)
        assert name in MESHIO_CELL_TYPES


@pytest.mark.parametrize(
    "cell_kind",
    (
        "interval",
        "triangle",
        "quadrilateral",
        "tetrahedron",
        "hexahedron",
        "prism",
        "pyramid",
    ),
)
@pytest.mark.parametrize("order", (1, 2, 3, 4, 5))
def test_vtk_and_gmsh_reference_nodes_agree_and_match_equispaced_elements(
    cell_kind: str, order: int
) -> None:
    vtk_nodes = vtk_lagrange_reference_nodes(cell_kind, order)
    gmsh_nodes = gmsh_reference_nodes(cell_kind, order)
    topology = reference_cell_topology(cell_kind)
    vertices = np.asarray(topology.vertices, dtype=np.float64)
    np.testing.assert_allclose(vtk_nodes[: vertices.shape[0]], vertices, atol=1.0e-12)
    np.testing.assert_allclose(gmsh_nodes[: vertices.shape[0]], vertices, atol=1.0e-12)
    perm_vg = lagrange_node_permutation(vtk_nodes, gmsh_nodes)
    assert perm_vg.shape == (vtk_nodes.shape[0],)
    assert np.unique(perm_vg).size == vtk_nodes.shape[0]
    np.testing.assert_allclose(vtk_nodes[perm_vg], gmsh_nodes, atol=2.0e-12)

    element = phx.discretization.equispaced_lagrange_element(cell_kind, order)
    perm_el = lagrange_node_permutation(vtk_nodes, element.reference_nodes)
    np.testing.assert_allclose(
        vtk_nodes[perm_el], np.asarray(element.reference_nodes), atol=2.0e-12
    )


def test_gmsh_p2_permutations_match_msh41_standard() -> None:
    expected_maps: dict[str, tuple[str, bool, list[int]]] = {
        "tetra10": ("tetrahedron", False, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]),
        "hexahedron20": (
            "hexahedron",
            True,
            [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                11,
                16,
                9,
                17,
                10,
                18,
                19,
                12,
                15,
                13,
                14,
            ],
        ),
        "wedge15": (
            "prism",
            True,
            [0, 1, 2, 3, 4, 5, 6, 8, 12, 7, 13, 14, 9, 11, 10],
        ),
        "pyramid13": (
            "pyramid",
            True,
            [0, 1, 2, 3, 4, 5, 8, 9, 6, 10, 7, 11, 12],
        ),
    }
    for cell_type, (kind, serendipity, expected_indices) in expected_maps.items():
        vtk_nodes = meshio_reference_nodes(cell_type)
        gmsh_nodes = gmsh_reference_nodes(kind, 2, serendipity=serendipity)
        np.testing.assert_allclose(gmsh_nodes, vtk_nodes[expected_indices], atol=1.0e-12)

    with pytest.raises(ValueError, match="Serendipity"):
        gmsh_reference_nodes("triangle", 2, serendipity=True)
    with pytest.raises(ValueError, match="at least 1"):
        vtk_lagrange_reference_nodes("triangle", 0)
    with pytest.raises(ValueError, match="ambiguous"):
        lagrange_node_permutation(
            np.asarray(((0.0, 0.0), (1.0, 0.0))),
            np.asarray(((0.0, 0.0), (0.5, 0.0))),
        )


@pytest.mark.parametrize(
    ("cell_kind", "expected_dofs", "interior_points"),
    (
        ("quadrilateral", 8, ((0.2, 0.3), (0.75, 0.4), (0.5, 0.5))),
        ("hexahedron", 20, ((0.2, 0.3, 0.4), (0.75, 0.25, 0.8))),
        ("prism", 15, ((0.2, 0.3, 0.4), (0.4, 0.15, 0.85))),
        ("pyramid", 13, ((0.3, 0.4, 0.2), (0.5, 0.5, 0.6), (0.52, 0.48, 0.92))),
    ),
)
def test_serendipity_p2_elements_satisfy_fem_invariants_and_autodiff(
    cell_kind: str, expected_dofs: int, interior_points: tuple[tuple[float, ...], ...]
) -> None:
    element = phx.discretization.serendipity_element(cell_kind, 2)
    assert element is phx.discretization.fem.serendipity_element(cell_kind, 2)
    assert element.family == "Serendipity"
    assert element.degree == 2
    assert element.conformity == "H1"
    assert element.local_dof_count == expected_dofs

    topology = reference_cell_topology(cell_kind)
    assert len(element.entity_dofs[0]) == len(topology.vertices)
    assert len(element.entity_dofs[1]) == len(topology.entities[1])
    nodes = np.asarray(element.reference_nodes, dtype=np.float64)
    vertices = np.asarray(topology.vertices, dtype=np.float64)
    np.testing.assert_allclose(nodes[: vertices.shape[0]], vertices, atol=1.0e-12)
    for edge_index, (first, second) in enumerate(topology.entities[1]):
        edge_dof = element.entity_dofs[1][edge_index][0]
        np.testing.assert_allclose(
            nodes[edge_dof], 0.5 * (vertices[first] + vertices[second]), atol=1.0e-12
        )

    tabulate_jit = jax.jit(lambda pts: element.tabulate(pts))
    nodal_vals, nodal_grads = tabulate_jit(jnp.asarray(nodes))
    np.testing.assert_allclose(
        np.asarray(nodal_vals), np.eye(expected_dofs), atol=1.0e-12
    )
    assert np.all(np.isfinite(np.asarray(nodal_grads)))

    query = jnp.asarray(interior_points, dtype=jnp.float64)
    values, gradients = tabulate_jit(query)
    np.testing.assert_allclose(np.sum(np.asarray(values), axis=-1), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(np.sum(np.asarray(gradients), axis=1), 0.0, atol=1.0e-12)

    dim = nodes.shape[1]
    exponents = [
        e
        for e in (
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (2, 0, 0),
            (1, 1, 0),
            (0, 2, 0),
            (1, 0, 1),
            (0, 1, 1),
            (0, 0, 2),
        )
        if not any(e[dim:])
    ]
    for exponent in exponents:
        exp_arr = np.asarray(exponent[:dim])
        nodal_f = np.prod(nodes**exp_arr, axis=-1)
        exact_f = np.prod(np.asarray(query) ** exp_arr, axis=-1)
        np.testing.assert_allclose(np.asarray(values) @ nodal_f, exact_f, atol=1.0e-12)

    def basis_at_point(point: jax.Array) -> jax.Array:
        return element.tabulate(point[None, :])[0][0]

    for row_index, point in enumerate(query):
        fwd = jax.jacfwd(basis_at_point)(point)
        rev = jax.jacrev(basis_at_point)(point)
        np.testing.assert_allclose(
            np.asarray(gradients[row_index]), np.asarray(fwd), atol=1.0e-11
        )
        np.testing.assert_allclose(
            np.asarray(gradients[row_index]), np.asarray(rev), atol=1.0e-11
        )


def test_pyramid_s2_apex_stability_and_face_compatibility() -> None:
    pyramid = phx.discretization.serendipity_element("pyramid", 2)
    quad = phx.discretization.serendipity_element("quadrilateral", 2)
    tri = phx.discretization.lagrange_element("triangle", 2)

    # Apex and near-apex points must remain finite under jit, jacfwd, and jacrev.
    apex_batch = jnp.asarray(
        (
            (0.5, 0.5, 1.0),
            (0.5, 0.5, 1.0 - 1.0e-14),
            (0.5, 0.5, 1.0 - 1.0e-8),
        ),
        dtype=jnp.float64,
    )
    vals, grads = jax.jit(lambda pts: pyramid.tabulate(pts))(apex_batch)
    assert np.all(np.isfinite(np.asarray(vals)))
    assert np.all(np.isfinite(np.asarray(grads)))
    expected_apex = np.zeros(13, dtype=np.float64)
    expected_apex[4] = 1.0
    np.testing.assert_allclose(np.asarray(vals[0]), expected_apex, atol=1.0e-12)

    def basis_at_point(point: jax.Array) -> jax.Array:
        return pyramid.tabulate(point[None, :])[0][0]

    for point in apex_batch:
        assert np.all(np.isfinite(np.asarray(jax.jacfwd(basis_at_point)(point))))
        assert np.all(np.isfinite(np.asarray(jax.jacrev(basis_at_point)(point))))

    # Base quad face (z = 0) matches quadrilateral S2 exactly.
    q_pts = np.asarray(((0.2, 0.3), (0.7, 0.6), (0.5, 0.5)), dtype=np.float64)
    base_pts = np.column_stack((q_pts, np.zeros(q_pts.shape[0], dtype=np.float64)))
    p_base, _ = pyramid.tabulate(base_pts)
    q_vals, _ = quad.tabulate(q_pts)
    np.testing.assert_allclose(
        np.asarray(p_base)[:, [0, 1, 2, 3, 5, 6, 7, 8]],
        np.asarray(q_vals),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(p_base)[:, [4, 9, 10, 11, 12]], 0.0, atol=1.0e-12
    )

    # Triangular face (0, 1, 4) matches triangle P2 exactly.
    t_pts = np.asarray(((0.2, 0.3), (0.5, 0.2), (0.1, 0.7)), dtype=np.float64)
    vertices = np.asarray(reference_cell_topology("pyramid").vertices, dtype=np.float64)
    l0 = 1.0 - t_pts[:, 0] - t_pts[:, 1]
    face_pts = (
        l0[:, None] * vertices[0]
        + t_pts[:, 0:1] * vertices[1]
        + t_pts[:, 1:2] * vertices[4]
    )
    p_face, _ = pyramid.tabulate(face_pts)
    t_vals, _ = tri.tabulate(t_pts)
    np.testing.assert_allclose(
        np.asarray(p_face)[:, [0, 1, 4, 5, 10, 9]],
        np.asarray(t_vals),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(p_face)[:, [2, 3, 6, 7, 8, 11, 12]], 0.0, atol=1.0e-12
    )


def test_serendipity_element_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="degree 2"):
        phx.discretization.serendipity_element("quadrilateral", 3)
    with pytest.raises(ValueError):
        phx.discretization.serendipity_element("triangle", 2)
    with pytest.raises(TypeError):
        phx.discretization.serendipity_element("quadrilateral", True)


@pytest.mark.parametrize(
    "cell_kind",
    (
        "interval",
        "triangle",
        "quadrilateral",
        "tetrahedron",
        "hexahedron",
        "prism",
        "pyramid",
    ),
)
@pytest.mark.parametrize("order", (3, 4))
def test_equispaced_high_order_elements_reproduce_polynomials_and_autodiff(
    cell_kind: str, order: int
) -> None:
    element = phx.discretization.equispaced_lagrange_element(cell_kind, order)
    nodes = np.asarray(element.reference_nodes, dtype=np.float64)
    vals, grads = jax.jit(lambda pts: element.tabulate(pts))(jnp.asarray(nodes))
    np.testing.assert_allclose(np.asarray(vals), np.eye(nodes.shape[0]), atol=1.0e-10)
    assert np.all(np.isfinite(np.asarray(grads)))

    dim = nodes.shape[1]
    if cell_kind == "pyramid":
        query = jnp.asarray(((0.35, 0.42, 0.25), (0.5, 0.5, 1.0)), dtype=jnp.float64)
        diff_query = query[:1]
    else:
        query = jnp.asarray(
            (tuple(0.18 + 0.05 * i for i in range(dim)),), dtype=jnp.float64
        )
        diff_query = query
    qv, qg = element.tabulate(query)
    np.testing.assert_allclose(np.sum(np.asarray(qv), axis=-1), 1.0, atol=1.0e-10)
    assert np.all(np.isfinite(np.asarray(qg)))

    # Degree-p total-degree polynomial reproduction check.
    def poly(coords: np.ndarray) -> np.ndarray:
        if dim == 1:
            return coords[:, 0] ** order - 0.5 * coords[:, 0] + 1.25
        if dim == 2:
            return (
                coords[:, 0] ** order
                + 0.7 * coords[:, 0] * coords[:, 1] ** (order - 1)
                - 0.3 * coords[:, 1] ** 2
                + 2.0
            )
        return (
            coords[:, 0] ** order
            + 0.4 * coords[:, 0] * coords[:, 1] * coords[:, 2] ** (order - 2)
            - 0.6 * coords[:, 2] ** order
            + 1.5
        )

    np.testing.assert_allclose(
        np.asarray(qv) @ poly(nodes), poly(np.asarray(query)), atol=1.0e-9
    )

    def basis_at_point(point: jax.Array) -> jax.Array:
        return element.tabulate(point[None, :])[0][0]

    fwd = jax.jacfwd(basis_at_point)(diff_query[0])
    rev = jax.jacrev(basis_at_point)(diff_query[0])
    np.testing.assert_allclose(np.asarray(qg[0]), np.asarray(fwd), atol=1.0e-9)
    np.testing.assert_allclose(np.asarray(qg[0]), np.asarray(rev), atol=1.0e-9)


@pytest.mark.parametrize(
    "cell_type",
    (
        "quad8",
        "hexahedron20",
        "wedge15",
        "pyramid13",
        "triangle10",
        "triangle15",
        "quad16",
        "quad25",
        "tetra20",
        "tetra35",
        "hexahedron64",
        "hexahedron125",
        "wedge40",
        "pyramid30",
    ),
)
def test_xdmf_hdf5_roundtrip_high_order_and_serendipity_cells(
    tmp_path: Path, cell_type: str
) -> None:
    kind, order, corners = MESHIO_CELL_TYPES[cell_type]
    points = meshio_reference_nodes(cell_type)
    curved = points.copy()
    curved[corners:, 0] += 0.025
    vertex_ids = np.arange(corners, dtype=np.int64)[::-1] + 50
    mesh = phx.discretization.CellMesh(
        curved[:corners],
        (
            phx.discretization.CellBlock(
                "block",
                kind,
                np.arange(corners, dtype=np.int32)[None, :],
                global_ids=np.asarray((77,), dtype=np.int64),
            ),
        ),
        vertex_global_ids=vertex_ids,
    )
    if is_serendipity_cell_type(cell_type):
        element = phx.discretization.serendipity_element(kind, order)
    else:
        element = phx.discretization.equispaced_lagrange_element(kind, order)
    perm = reference_node_permutation(cell_type, element.reference_nodes)
    geometry = phx.discretization.CellGeometrySpec(
        {"block": element}, {"block": perm[None, :]}, curved
    )
    dim = 2 if kind in ("triangle", "quadrilateral") else 3
    cell_attr = phx.meshing.MeshAttribute(
        "density",
        phx.meshing.MeshAttributeRole.USER,
        _scope(mesh, dim),
        np.asarray((3.25,), dtype=np.float64),
    )
    point_ids = np.concatenate(
        (vertex_ids, np.arange(points.shape[0] - corners, dtype=np.int64) + 500)
    )
    xdmf_path = tmp_path / f"{cell_type}.xdmf"
    policy = _policy(allow_lossy=True)
    exported = phx.meshing.export_cell_mesh(
        xdmf_path,
        mesh,
        geometry,
        policy,
        attributes=(cell_attr,),
        point_global_ids=point_ids,
    )
    assert exported.path == xdmf_path
    assert xdmf_path.exists()
    assert xdmf_path.with_suffix(".h5").exists()

    imported = phx.meshing.import_cell_mesh(xdmf_path, _policy())
    assert imported.report.valid
    assert imported.report.source_format == "xdmf"
    np.testing.assert_allclose(imported.geometry.coordinates, curved, atol=1.0e-12)
    np.testing.assert_array_equal(imported.mesh.vertex_global_ids, vertex_ids)
    np.testing.assert_array_equal(imported.mesh.blocks[0].global_ids, (77,))
    np.testing.assert_array_equal(imported.geometry.geometry_dofs[0], perm[None, :])
    imported_el = imported.geometry.elements[0]
    assert isinstance(imported_el, phx.discretization.FiniteElementSpec)
    assert imported_el.family == element.family
    assert imported_el.degree == order
    assert len(imported.attributes) == 1
    assert imported.attributes[0].name == "density"
    np.testing.assert_allclose(imported.attributes[0].values, (3.25,))


def test_xdmf_directory_resource_set_multiblock_and_location_independent_id(
    tmp_path: Path,
) -> None:
    points = np.asarray(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (2.0, 0.0),
        ),
        dtype=np.float64,
    )
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "tris",
                "triangle",
                np.asarray(((1, 4, 2),), dtype=np.int32),
                global_ids=np.asarray((10,), dtype=np.int64),
            ),
            phx.discretization.CellBlock(
                "quads",
                "quadrilateral",
                np.asarray(((0, 1, 2, 3),), dtype=np.int32),
                global_ids=np.asarray((20,), dtype=np.int64),
            ),
        ),
        vertex_global_ids=np.asarray((100, 101, 102, 103, 104), dtype=np.int64),
    )
    geometry = phx.discretization.CellGeometrySpec.affine(mesh)
    vel = phx.meshing.MeshAttribute(
        "velocity",
        phx.meshing.MeshAttributeRole.USER,
        _scope(mesh, 0),
        np.arange(15, dtype=np.float64).reshape((5, 3)),
    )
    dir_a = tmp_path / "run_a" / "bundle"
    dir_b = tmp_path / "run_b" / "bundle"
    write_policy = _policy(allow_lossy=True, file_profile="xdmf")
    phx.meshing.export_cell_mesh(dir_a, mesh, geometry, write_policy, attributes=(vel,))
    phx.meshing.export_cell_mesh(dir_b, mesh, geometry, write_policy, attributes=(vel,))

    read_policy = _policy(file_profile="xdmf")
    res_a = phx.meshing.import_cell_mesh(dir_a, read_policy)
    res_b = phx.meshing.import_cell_mesh(dir_b, read_policy)
    assert res_a.artifact.source_id == res_b.artifact.source_id
    assert [block.cell_kind for block in res_a.mesh.blocks] == [
        "triangle",
        "quadrilateral",
    ]
    np.testing.assert_allclose(res_a.attributes[0].values, vel.values)


def test_xdmf_temporal_collection_reports_time_step_loss_and_imports_first_step(
    tmp_path: Path,
) -> None:
    h5_path = tmp_path / "series.h5"
    pts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    tris = np.asarray(((0, 1, 2),), dtype=np.int64)
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("/points", data=pts)
        handle.create_dataset("/cells", data=tris)
        handle.create_dataset("/t0/temp", data=np.asarray((10.0, 20.0, 30.0)))
        handle.create_dataset("/t1/temp", data=np.asarray((40.0, 50.0, 60.0)))

    xdmf_path = tmp_path / "series.xdmf"
    xdmf_path.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">
      <Grid Name="step0" GridType="Uniform">
        <Time Value="0.0"/>
        <Topology TopologyType="Triangle" NumberOfElements="1">
          <DataItem Dimensions="1 3" NumberType="Int" Precision="8" Format="HDF">series.h5:/cells</DataItem>
        </Topology>
        <Geometry GeometryType="XY">
          <DataItem Dimensions="3 2" NumberType="Float" Precision="8" Format="HDF">series.h5:/points</DataItem>
        </Geometry>
        <Attribute Name="temperature" AttributeType="Scalar" Center="Node">
          <DataItem Dimensions="3" NumberType="Float" Precision="8" Format="HDF">series.h5:/t0/temp</DataItem>
        </Attribute>
      </Grid>
      <Grid Name="step1" GridType="Uniform">
        <Time Value="1.0"/>
        <Topology Reference="XML">/Xdmf/Domain/Grid[1]/Grid[1]/Topology</Topology>
        <Geometry Reference="XML">/Xdmf/Domain/Grid[1]/Grid[1]/Geometry</Geometry>
        <Attribute Name="temperature" AttributeType="Scalar" Center="Node">
          <DataItem Dimensions="3" NumberType="Float" Precision="8" Format="HDF">series.h5:/t1/temp</DataItem>
        </Attribute>
      </Grid>
    </Grid>
  </Domain>
</Xdmf>
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="temporal_collection"):
        phx.meshing.import_cell_mesh(xdmf_path, _policy())

    imported = phx.meshing.import_cell_mesh(xdmf_path, _policy(allow_lossy=True))
    loss_paths = {loss.path for loss in imported.report.losses}
    assert "temporal_collection" in loss_paths
    assert imported.attributes[0].name == "temperature"
    np.testing.assert_allclose(imported.attributes[0].values, (10.0, 20.0, 30.0))


def test_xdmf_rejects_xxe_and_escaping_hdf5_paths(tmp_path: Path) -> None:
    xxe_path = tmp_path / "xxe.xdmf"
    xxe_path.write_text(
        '<!DOCTYPE foo [<!ENTITY xxe "bad">]><Xdmf Version="3.0"><Domain/></Xdmf>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DTD"):
        phx.meshing.read_mesh_array_artifact(xxe_path, _policy(allow_lossy=True))

    escape_path = tmp_path / "escape.xdmf"
    escape_path.write_text(
        """<Xdmf Version="3.0"><Domain><Grid GridType="Uniform">
        <Topology TopologyType="Triangle" NumberOfElements="1">
          <DataItem Dimensions="1 3" Format="HDF">../outside.h5:/cells</DataItem>
        </Topology>
        <Geometry GeometryType="XY">
          <DataItem Dimensions="3 2" Format="HDF">../outside.h5:/points</DataItem>
        </Geometry>
        </Grid></Domain></Xdmf>""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes"):
        phx.meshing.read_mesh_array_artifact(escape_path, _policy(allow_lossy=True))


def test_tetgen_p1_with_attributes_and_face_markers_roundtrips_cleanly(
    tmp_path: Path,
) -> None:
    node_text = """# TetGen 1-based vertices with 1 attribute and 1 boundary marker
5 3 1 1
1 0.0 0.0 0.0 1.5 10
2 1.0 0.0 0.0 2.5 10
3 0.0 1.0 0.0 3.5 10
4 0.0 0.0 1.0 4.5 20
5 1.0 1.0 1.0 5.5 30
"""
    ele_text = """# Two face-sharing tetrahedra with 1 region attribute
2 4 1
1 1 2 3 4 100.0
2 2 3 4 5 200.0
"""
    face_text = """# Boundary markers on two exterior triangular faces
2 1
1 1 2 3 7
2 2 3 5 9
"""
    (tmp_path / "mesh.node").write_text(node_text, encoding="utf-8")
    (tmp_path / "mesh.ele").write_text(ele_text, encoding="utf-8")
    (tmp_path / "mesh.face").write_text(face_text, encoding="utf-8")

    from_node = phx.meshing.import_cell_mesh(tmp_path / "mesh.node", _policy())
    from_ele = phx.meshing.import_cell_mesh(tmp_path / "mesh.ele", _policy())
    from_dir = phx.meshing.import_cell_mesh(tmp_path, _policy(file_profile="tetgen"))
    assert from_node.artifact.source_id == from_ele.artifact.source_id
    assert from_node.mesh.mesh_id == from_dir.mesh.mesh_id
    assert from_node.mesh.blocks[0].cell_kind == "tetrahedron"
    assert from_node.mesh.blocks[0].vertices.shape == (2, 4)

    attrs = {attr.name: attr for attr in from_node.attributes}
    assert {
        "tetgen:attr1",
        "tetgen:boundary_marker",
        "tetgen:region_attr",
        "tetgen:face_boundary_marker",
    } <= set(attrs)
    np.testing.assert_allclose(attrs["tetgen:attr1"].values, (1.5, 2.5, 3.5, 4.5, 5.5))
    np.testing.assert_array_equal(
        attrs["tetgen:boundary_marker"].values, (10, 10, 10, 20, 30)
    )
    np.testing.assert_allclose(attrs["tetgen:region_attr"].values, (100.0, 200.0))
    assert set(int(v) for v in attrs["tetgen:face_boundary_marker"].values) == {7, 9}
    label_names = {label.name for label in from_node.labels}
    assert {"tetgen:boundary_7", "tetgen:boundary_9"} <= label_names


def test_tetgen_p2_tetra10_preserves_curved_midpoints(tmp_path: Path) -> None:
    points = meshio_reference_nodes("tetra10").copy()
    points[4, 2] = -0.05  # curve midpoint of edge (0, 1)
    node_lines = [f"{points.shape[0]} 3 0 0"]
    for idx, (x, y, z) in enumerate(points):
        node_lines.append(f"{idx} {x:.12f} {y:.12f} {z:.12f}")
    ele_text = "1 10 1\n0 0 1 2 3 4 5 6 7 8 9 42\n"
    (tmp_path / "curved.node").write_text("\n".join(node_lines) + "\n", encoding="utf-8")
    (tmp_path / "curved.ele").write_text(ele_text, encoding="utf-8")

    imported = phx.meshing.import_cell_mesh(tmp_path / "curved.ele", _policy())
    imported_el = imported.geometry.elements[0]
    assert isinstance(imported_el, phx.discretization.FiniteElementSpec)
    assert imported_el.degree == 2
    assert imported.geometry.coordinates.shape == (10, 3)
    np.testing.assert_allclose(imported.geometry.coordinates, points, atol=1.0e-12)
    assert imported.attributes[0].name == "tetgen:region_attr"
    np.testing.assert_allclose(imported.attributes[0].values, (42.0,))


def test_neuroglancer_profile_remains_refused(tmp_path: Path) -> None:
    dummy = tmp_path / "vol.precomputed"
    dummy.mkdir()
    with pytest.raises(ValueError, match="neuroglancer"):
        phx.meshing.read_mesh_array_artifact(
            dummy, _policy(allow_lossy=True, file_profile="neuroglancer")
        )
