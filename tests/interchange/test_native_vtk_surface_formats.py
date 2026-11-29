#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import base64
import struct
import sys
import zlib
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from phydrax.geometry.simplicial import triangle_arrays
from phydrax.interchange._mesh_surface_formats import (
    decode_obj_bytes,
    decode_off_bytes,
    decode_ply_bytes,
    decode_stl_bytes,
    encode_obj_bytes,
    encode_off_bytes,
    encode_ply_bytes,
    encode_stl_bytes,
)
from phydrax.interchange._mesh_table import (
    decode_native_mesh_bytes,
    encode_native_mesh_bytes,
    NativeCellBlock,
    NativeMeshData,
    read_native_mesh_file,
    write_native_mesh_file,
)
from phydrax.interchange._mesh_vtk import (
    CELL_TO_VTK_TYPE,
    decode_vtk_bytes,
    decode_vtu_bytes,
    encode_vtk_bytes,
    encode_vtu_bytes,
)


def _cube_polyhedron_block() -> tuple[np.ndarray, NativeCellBlock]:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    face_stream = np.asarray(
        (
            6,
            4,
            0,
            3,
            2,
            1,
            4,
            4,
            5,
            6,
            7,
            4,
            0,
            1,
            5,
            4,
            4,
            2,
            3,
            7,
            6,
            4,
            0,
            4,
            7,
            3,
            4,
            1,
            2,
            6,
            5,
        ),
        dtype=np.int64,
    )
    block = NativeCellBlock(
        "polyhedron",
        np.arange(8, dtype=np.int64)[None, :],
        faces=face_stream,
        face_offsets=np.asarray((face_stream.size,), dtype=np.int64),
    )
    return points, block


def test_native_mesh_carrier_validation_and_immutability() -> None:
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    block = NativeCellBlock("triangle", np.asarray(((0, 1, 2),), dtype=np.int32))
    mesh = NativeMeshData(
        points=pts,
        cells=(block,),
        point_data={"u": np.asarray((1.0, 2.0, 3.0), dtype=np.float64)},
        cell_data={"mat": (np.asarray((7,), dtype=np.int64),)},
        field_data={"tag": np.asarray((2, 3), dtype=np.int32)},
        info={"origin": "unit-test"},
    )
    assert not mesh.points.flags.writeable
    assert not mesh.cells[0].data.flags.writeable
    assert block.cell_count == 1
    with pytest.raises(ValueError, match="non-empty"):
        NativeCellBlock("", np.asarray(((0, 1, 2),), dtype=np.int32))
    with pytest.raises(TypeError, match="integers"):
        NativeCellBlock("triangle", np.asarray(((0.0, 1.0, 2.0),), dtype=np.float64))
    with pytest.raises(ValueError, match="point count"):
        NativeMeshData(
            points=pts,
            cells=(block,),
            point_data={"bad": np.asarray((1.0, 2.0), dtype=np.float64)},
        )
    with pytest.raises(ValueError, match="one array per cell block"):
        NativeMeshData(
            points=pts,
            cells=(block,),
            cell_data={"bad": ()},
        )


@pytest.mark.parametrize(
    ("binary", "compressed"),
    [(True, True), (True, False), (False, False)],
    ids=("binary-zlib", "binary-raw", "ascii"),
)
def test_vtu_roundtrip_mixed_blocks_fields_and_format_spec(
    binary: bool, compressed: bool
) -> None:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 1.0, 0.0),
        ),
        dtype=np.float64,
    )
    blocks = (
        NativeCellBlock("triangle", np.asarray(((0, 1, 2),), dtype=np.int64)),
        NativeCellBlock("quad", np.asarray(((1, 4, 5, 2),), dtype=np.int64)),
        NativeCellBlock("triangle", np.asarray(((0, 2, 3),), dtype=np.int64)),
    )
    mesh = NativeMeshData(
        points=points,
        cells=blocks,
        point_data={
            "scalar_f64": np.linspace(0.125, 1.375, 6, dtype=np.float64),
            "scalar_f32": np.arange(6, dtype=np.float32) * np.float32(0.5),
            "vec3": np.arange(18, dtype=np.float64).reshape((6, 3)),
            "vec2": np.arange(12, dtype=np.float64).reshape((6, 2)),
            "id_i64": np.arange(100, 106, dtype=np.int64),
            "flag_u8": np.asarray((1, 0, 1, 0, 1, 1), dtype=np.uint8),
        },
        cell_data={
            "zone": (
                np.asarray((10,), dtype=np.int32),
                np.asarray((20,), dtype=np.int32),
                np.asarray((30,), dtype=np.int32),
            ),
            "flux": (
                np.asarray(((1.5, -2.5),), dtype=np.float64),
                np.asarray(((3.25, 4.75),), dtype=np.float64),
                np.asarray(((-0.5, 0.25),), dtype=np.float64),
            ),
        },
        field_data={"domain_id": np.asarray((7, 2), dtype=np.int32)},
    )
    payload = encode_vtu_bytes(mesh, binary=binary, compressed=compressed)
    decoded = decode_vtu_bytes(payload)

    np.testing.assert_array_equal(decoded.points, points)
    assert [b.cell_type for b in decoded.cells] == ["triangle", "quad", "triangle"]
    for orig, got in zip(blocks, decoded.cells, strict=True):
        np.testing.assert_array_equal(got.data, orig.data)
    for name, expected in mesh.point_data.items():
        assert decoded.point_data[name].dtype == expected.dtype
        np.testing.assert_array_equal(decoded.point_data[name], expected)
    for name, expected_blocks in mesh.cell_data.items():
        for exp, got in zip(expected_blocks, decoded.cell_data[name], strict=True):
            assert got.dtype == exp.dtype
            np.testing.assert_array_equal(got, exp)
    np.testing.assert_array_equal(
        decoded.field_data["domain_id"], mesh.field_data["domain_id"]
    )

    # Independently inspect emitted VTU XML structure against the VTK XML spec.
    root = ElementTree.fromstring(payload)
    assert root.tag == "VTKFile"
    assert root.attrib["type"] == "UnstructuredGrid"
    assert root.attrib["byte_order"] == "LittleEndian"
    assert root.attrib["header_type"] == "UInt32"
    if binary and compressed:
        assert root.attrib["compressor"] == "vtkZLibDataCompressor"
    else:
        assert "compressor" not in root.attrib

    piece = root.find("UnstructuredGrid/Piece")
    assert piece is not None
    assert piece.attrib["NumberOfPoints"] == "6"
    assert piece.attrib["NumberOfCells"] == "3"

    expected_fmt = "binary" if binary else "ascii"
    points_arr = piece.find("Points/DataArray")
    assert points_arr is not None
    assert points_arr.attrib["type"] == "Float64"
    assert points_arr.attrib["NumberOfComponents"] == "3"
    assert points_arr.attrib["format"] == expected_fmt

    cell_arrays = {elem.attrib["Name"]: elem for elem in piece.findall("Cells/DataArray")}
    assert set(cell_arrays) == {"connectivity", "offsets", "types"}
    assert cell_arrays["types"].attrib["type"] == "UInt8"

    point_arrays = {
        elem.attrib["Name"]: elem for elem in piece.findall("PointData/DataArray")
    }
    assert set(point_arrays) == set(mesh.point_data)
    assert point_arrays["scalar_f64"].attrib["type"] == "Float64"
    assert point_arrays["scalar_f32"].attrib["type"] == "Float32"
    assert point_arrays["vec3"].attrib["NumberOfComponents"] == "3"
    assert point_arrays["vec2"].attrib["NumberOfComponents"] == "2"
    assert point_arrays["id_i64"].attrib["type"] == "Int64"
    assert point_arrays["flag_u8"].attrib["type"] == "UInt8"

    cell_data_arrays = {
        elem.attrib["Name"]: elem for elem in piece.findall("CellData/DataArray")
    }
    assert set(cell_data_arrays) == {"zone", "flux"}
    assert cell_data_arrays["zone"].attrib["type"] == "Int32"
    assert cell_data_arrays["flux"].attrib["NumberOfComponents"] == "2"

    field_arr = root.find("UnstructuredGrid/FieldData/DataArray")
    assert field_arr is not None
    assert field_arr.attrib["Name"] == "domain_id"
    assert field_arr.attrib["type"] == "Int32"
    assert field_arr.attrib["NumberOfTuples"] == "2"

    if not binary:
        assert [int(tok) for tok in (cell_arrays["types"].text or "").split()] == [
            5,
            9,
            5,
        ]
        assert [int(tok) for tok in (cell_data_arrays["zone"].text or "").split()] == [
            10,
            20,
            30,
        ]


def test_vtu_appended_raw_and_base64_decode() -> None:
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    conn = np.asarray((0, 1, 2), dtype=np.int32)
    offs = np.asarray((3,), dtype=np.int32)
    types = np.asarray((5,), dtype=np.uint8)

    def raw_block(arr: np.ndarray, *, compress: bool) -> bytes:
        raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        if not compress:
            return struct.pack("<I", len(raw)) + raw
        comp = zlib.compress(raw)
        return struct.pack("<IIII", 1, len(raw), len(raw), len(comp)) + comp

    for compress in (False, True):
        blobs = [
            raw_block(points, compress=compress),
            raw_block(conn, compress=compress),
            raw_block(offs, compress=compress),
            raw_block(types, compress=compress),
        ]
        offsets: list[int] = []
        cursor = 0
        for blob in blobs:
            offsets.append(cursor)
            cursor += len(blob)
        comp_attr = ' compressor="vtkZLibDataCompressor"' if compress else ""
        xml = (
            (
                f'<?xml version="1.0"?>'
                f'<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"{comp_attr}>'
                f'<UnstructuredGrid><Piece NumberOfPoints="3" NumberOfCells="1">'
                f'<Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" '
                f'format="appended" offset="{offsets[0]}"/></Points>'
                f"<Cells>"
                f'<DataArray type="Int32" Name="connectivity" format="appended" offset="{offsets[1]}"/>'
                f'<DataArray type="Int32" Name="offsets" format="appended" offset="{offsets[2]}"/>'
                f'<DataArray type="UInt8" Name="types" format="appended" offset="{offsets[3]}"/>'
                f"</Cells></Piece></UnstructuredGrid>"
                f'<AppendedData encoding="raw">_'
            ).encode("ascii")
            + b"".join(blobs)
            + b"</AppendedData></VTKFile>"
        )
        decoded = decode_vtu_bytes(xml)
        np.testing.assert_array_equal(decoded.points, points)
        assert decoded.cells[0].cell_type == "triangle"
        np.testing.assert_array_equal(decoded.cells[0].data, np.asarray(((0, 1, 2),)))

    # Also test base64 AppendedData
    b64_blobs = [
        base64.b64encode(raw_block(a, compress=False))
        for a in (points, conn, offs, types)
    ]
    b64_offsets: list[int] = []
    pos = 0
    for blob in b64_blobs:
        b64_offsets.append(pos)
        pos += len(blob) + 1
    xml_b64 = (
        (
            f'<?xml version="1.0"?>'
            f'<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">'
            f'<UnstructuredGrid><Piece NumberOfPoints="3" NumberOfCells="1">'
            f'<Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" '
            f'format="appended" offset="{b64_offsets[0]}"/></Points>'
            f"<Cells>"
            f'<DataArray type="Int32" Name="connectivity" format="appended" offset="{b64_offsets[1]}"/>'
            f'<DataArray type="Int32" Name="offsets" format="appended" offset="{b64_offsets[2]}"/>'
            f'<DataArray type="UInt8" Name="types" format="appended" offset="{b64_offsets[3]}"/>'
            f"</Cells></Piece></UnstructuredGrid>"
            f'<AppendedData encoding="base64">_'
        ).encode("ascii")
        + b"\n".join(b64_blobs)
        + b"\n</AppendedData></VTKFile>"
    )
    decoded_b64 = decode_vtu_bytes(xml_b64)
    np.testing.assert_array_equal(decoded_b64.points, points)
    np.testing.assert_array_equal(decoded_b64.cells[0].data, np.asarray(((0, 1, 2),)))


@pytest.mark.parametrize(
    ("cell_type", "n_nodes"),
    [
        ("vertex", 1),
        ("line", 2),
        ("triangle", 3),
        ("quad", 4),
        ("tetra", 4),
        ("hexahedron", 8),
        ("wedge", 6),
        ("pyramid", 5),
        ("line3", 3),
        ("triangle6", 6),
        ("quad8", 8),
        ("quad9", 9),
        ("tetra10", 10),
        ("hexahedron20", 20),
        ("hexahedron27", 27),
        ("wedge15", 15),
        ("wedge18", 18),
        ("pyramid13", 13),
        ("pyramid14", 14),
        ("VTK_LAGRANGE_CURVE", 4),
        ("VTK_LAGRANGE_TRIANGLE", 10),
        ("VTK_LAGRANGE_QUADRILATERAL", 16),
        ("VTK_LAGRANGE_TETRAHEDRON", 20),
        ("VTK_LAGRANGE_HEXAHEDRON", 64),
        ("VTK_LAGRANGE_WEDGE", 40),
        ("VTK_LAGRANGE_PYRAMID", 30),
    ],
)
def test_vtu_and_vtk_all_cell_types_roundtrip(cell_type: str, n_nodes: int) -> None:
    points = np.arange(n_nodes * 3, dtype=np.float64).reshape((n_nodes, 3)) * 0.25
    conn = np.arange(n_nodes, dtype=np.int64)[None, :]
    mesh = NativeMeshData(points=points, cells=(NativeCellBlock(cell_type, conn),))

    for profile in ("vtu", "vtk"):
        for binary in (True, False):
            payload = encode_native_mesh_bytes(mesh, profile, binary=binary)
            decoded = decode_native_mesh_bytes(payload, profile)
            np.testing.assert_array_equal(decoded.points, points)
            assert len(decoded.cells) == 1
            assert decoded.cells[0].cell_type == cell_type
            np.testing.assert_array_equal(decoded.cells[0].data, conn)

    # Independently verify VTK cell type ID and connectivity in emitted VTU and VTK.
    expected_vtk_id = CELL_TO_VTK_TYPE[cell_type]
    expected_conn = [0, 2, 1, 3, 5, 4] if cell_type == "wedge" else list(range(n_nodes))
    root = ElementTree.fromstring(encode_vtu_bytes(mesh, binary=False))
    cells_by_name = {
        elem.attrib["Name"]: elem
        for elem in root.findall("UnstructuredGrid/Piece/Cells/DataArray")
    }
    assert (cells_by_name["types"].text or "").strip() == str(expected_vtk_id)
    assert (cells_by_name["offsets"].text or "").strip() == str(n_nodes)
    assert [
        int(tok) for tok in (cells_by_name["connectivity"].text or "").split()
    ] == expected_conn

    vtk_text = encode_vtk_bytes(mesh, binary=False).decode("ascii")
    assert vtk_text.startswith("# vtk DataFile Version 4.2\n")
    assert f"CELLS 1 {n_nodes + 1}\n" in vtk_text
    assert f"CELL_TYPES 1\n{expected_vtk_id}\n" in vtk_text


def test_vtu_and_vtk_polyhedron_standalone_and_mixed() -> None:
    points, poly_block = _cube_polyhedron_block()
    tet_block = NativeCellBlock("tetra", np.asarray(((0, 1, 2, 4),), dtype=np.int64))
    mixed = NativeMeshData(
        points=points,
        cells=(tet_block, poly_block),
        cell_data={
            "cell_id": (
                np.asarray((101,), dtype=np.int64),
                np.asarray((202,), dtype=np.int64),
            )
        },
    )

    for binary in (True, False):
        vtu_payload = encode_vtu_bytes(mixed, binary=binary)
        vtu_decoded = decode_vtu_bytes(vtu_payload)
        assert [b.cell_type for b in vtu_decoded.cells] == ["tetra", "polyhedron"]
        np.testing.assert_array_equal(vtu_decoded.cells[0].data, tet_block.data)
        np.testing.assert_array_equal(vtu_decoded.cells[1].data, poly_block.data)
        assert vtu_decoded.cells[1].faces is not None
        assert poly_block.faces is not None
        np.testing.assert_array_equal(vtu_decoded.cells[1].faces, poly_block.faces)
        assert vtu_decoded.cells[1].face_offsets is not None
        assert poly_block.face_offsets is not None
        np.testing.assert_array_equal(
            vtu_decoded.cells[1].face_offsets, poly_block.face_offsets
        )
        np.testing.assert_array_equal(vtu_decoded.cell_data["cell_id"][0], [101])
        np.testing.assert_array_equal(vtu_decoded.cell_data["cell_id"][1], [202])

        vtk_payload = encode_vtk_bytes(mixed, binary=binary)
        vtk_decoded = decode_vtk_bytes(vtk_payload)
        assert [b.cell_type for b in vtk_decoded.cells] == ["tetra", "polyhedron"]
        assert vtk_decoded.cells[1].faces is not None
        np.testing.assert_array_equal(vtk_decoded.cells[1].faces, poly_block.faces)

    # Independently verify standalone VTK_POLYHEDRON (42) structure in VTU and VTK.
    standalone = NativeMeshData(points=points, cells=(poly_block,))
    assert poly_block.faces is not None
    vtu_root = ElementTree.fromstring(encode_vtu_bytes(standalone, binary=False))
    poly_arrays = {
        elem.attrib["Name"]: elem
        for elem in vtu_root.findall("UnstructuredGrid/Piece/Cells/DataArray")
    }
    assert set(poly_arrays) == {
        "connectivity",
        "offsets",
        "types",
        "faces",
        "faceoffsets",
    }
    assert (poly_arrays["types"].text or "").strip() == "42"
    assert (poly_arrays["offsets"].text or "").strip() == "8"
    assert (poly_arrays["faceoffsets"].text or "").strip() == str(poly_block.faces.size)
    assert [
        int(tok) for tok in (poly_arrays["faces"].text or "").split()
    ] == poly_block.faces.tolist()

    vtk_text = encode_vtk_bytes(standalone, binary=False).decode("ascii")
    assert f"CELLS 1 {poly_block.faces.size + 1}\n" in vtk_text
    assert "CELL_TYPES 1\n42\n" in vtk_text


@pytest.mark.parametrize("binary", [True, False], ids=("binary", "ascii"))
def test_vtk_legacy_roundtrip_tensors_field_data_and_format_spec(
    binary: bool,
) -> None:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    mesh = NativeMeshData(
        points=points,
        cells=(
            NativeCellBlock("wedge", np.asarray(((0, 1, 2, 3, 4, 5),), dtype=np.int64)),
        ),
        point_data={
            "pressure": np.linspace(1.0, 6.0, 6, dtype=np.float64),
            "velocity": np.arange(18, dtype=np.float32).reshape((6, 3)),
            "stress": np.arange(54, dtype=np.float64).reshape((6, 3, 3)),
            "global_id": np.arange(10, 16, dtype=np.int64),
        },
        cell_data={"material": (np.asarray((42,), dtype=np.int32),)},
        field_data={"meta": np.asarray((3, 9), dtype=np.int32)},
    )
    payload = encode_vtk_bytes(mesh, binary=binary)
    decoded = decode_vtk_bytes(payload)

    np.testing.assert_array_equal(decoded.points, points)
    assert decoded.cells[0].cell_type == "wedge"
    np.testing.assert_array_equal(decoded.cells[0].data, mesh.cells[0].data)
    for name, expected in mesh.point_data.items():
        assert decoded.point_data[name].dtype == expected.dtype
        np.testing.assert_array_equal(decoded.point_data[name], expected)
    np.testing.assert_array_equal(decoded.cell_data["material"][0], [42])
    np.testing.assert_array_equal(decoded.field_data["meta"], [3, 9])

    # Independently inspect emitted VTK Legacy 4.2 header, mode, and section layout.
    header_lines = payload.split(b"\n", 4)[:4]
    assert header_lines[0] == b"# vtk DataFile Version 4.2"
    assert header_lines[2] == (b"BINARY" if binary else b"ASCII")
    assert header_lines[3] == b"DATASET UNSTRUCTURED_GRID"
    assert b"FIELD FieldData 1\nmeta 1 2 int\n" in payload
    assert b"POINTS 6 double\n" in payload
    assert b"CELLS 1 7\n" in payload
    assert b"CELL_TYPES 1\n" in payload
    assert b"POINT_DATA 6\n" in payload
    assert b"TENSORS stress double\n" in payload
    assert b"CELL_DATA 1\n" in payload
    if binary:
        assert b"CELL_TYPES 1\n" + struct.pack(">i", 13) + b"\n" in payload
    else:
        assert b"CELLS 1 7\n6 0 2 1 3 5 4\n" in payload
        assert b"CELL_TYPES 1\n13\n" in payload


def test_vtk_legacy_reads_polydata_and_version_5_1() -> None:
    polydata = (
        "# vtk DataFile Version 4.2\n"
        "polydata sample\n"
        "ASCII\n"
        "DATASET POLYDATA\n"
        "POINTS 4 double\n"
        "0 0 0 1 0 0 1 1 0 0 1 0\n"
        "VERTICES 1 2\n"
        "1 0\n"
        "POLYGONS 2 8\n"
        "3 0 1 2\n"
        "3 0 2 3\n"
        "POINT_DATA 4\n"
        "SCALARS phi double 1\n"
        "LOOKUP_TABLE default\n"
        "1.0 2.0 3.0 4.0\n"
        "VECTORS vel double\n"
        "1 0 0 0 1 0 0 0 1 1 1 1\n"
    ).encode("ascii")
    decoded = decode_vtk_bytes(polydata)
    assert [b.cell_type for b in decoded.cells] == ["vertex", "triangle"]
    assert decoded.cells[1].data.shape == (2, 3)
    np.testing.assert_array_equal(decoded.point_data["phi"], [1.0, 2.0, 3.0, 4.0])
    assert decoded.point_data["vel"].shape == (4, 3)

    # Read self-contained hand-constructed VTK 5.1 BINARY and ASCII fixtures.
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    u_vals = np.asarray((1.0, 2.0, 3.0), dtype=np.float64)
    vtk51_binary = b"".join(
        (
            b"# vtk DataFile Version 5.1\n",
            b"vtk 5.1 binary sample\n",
            b"BINARY\n",
            b"DATASET UNSTRUCTURED_GRID\n",
            b"POINTS 3 double\n",
            pts.astype(">f8").tobytes(),
            b"\n",
            b"CELLS 2 3\n",
            b"OFFSETS vtktypeint64\n",
            np.asarray((0, 3), dtype=">i8").tobytes(),
            b"\n",
            b"CONNECTIVITY vtktypeint64\n",
            np.asarray((0, 1, 2), dtype=">i8").tobytes(),
            b"\n",
            b"CELL_TYPES 1\n",
            np.asarray((5,), dtype=">i4").tobytes(),
            b"\n",
            b"POINT_DATA 3\n",
            b"SCALARS u double 1\n",
            b"LOOKUP_TABLE default\n",
            u_vals.astype(">f8").tobytes(),
            b"\n",
        )
    )
    decoded_51_bin = decode_vtk_bytes(vtk51_binary)
    np.testing.assert_array_equal(decoded_51_bin.points, pts)
    assert decoded_51_bin.cells[0].cell_type == "triangle"
    np.testing.assert_array_equal(decoded_51_bin.cells[0].data, [[0, 1, 2]])
    np.testing.assert_array_equal(decoded_51_bin.point_data["u"], u_vals)

    vtk51_ascii = (
        "# vtk DataFile Version 5.1\n"
        "vtk 5.1 ascii sample\n"
        "ASCII\n"
        "DATASET UNSTRUCTURED_GRID\n"
        "POINTS 3 double\n"
        "0 0 0 1 0 0 0 1 0\n"
        "CELLS 2 3\n"
        "OFFSETS vtktypeint64\n"
        "0 3\n"
        "CONNECTIVITY vtktypeint64\n"
        "0 1 2\n"
        "CELL_TYPES 1\n"
        "5\n"
        "POINT_DATA 3\n"
        "SCALARS u double 1\n"
        "LOOKUP_TABLE default\n"
        "1.0 2.0 3.0\n"
    ).encode("ascii")
    decoded_51_asc = decode_vtk_bytes(vtk51_ascii)
    np.testing.assert_array_equal(decoded_51_asc.points, pts)
    assert decoded_51_asc.cells[0].cell_type == "triangle"
    np.testing.assert_array_equal(decoded_51_asc.cells[0].data, [[0, 1, 2]])
    np.testing.assert_array_equal(decoded_51_asc.point_data["u"], u_vals)


@pytest.mark.parametrize("binary", [False, True], ids=("ascii", "binary"))
def test_stl_roundtrip_and_format_spec(binary: bool) -> None:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)), dtype=np.int64)
    mesh = NativeMeshData(points=points, cells=(NativeCellBlock("triangle", faces),))
    payload = encode_stl_bytes(mesh, binary=binary)
    decoded = decode_stl_bytes(payload)

    assert decoded.cells[0].cell_type == "triangle"
    assert decoded.cells[0].data.shape == (4, 3)
    assert decoded.points.shape == (4, 3)
    np.testing.assert_allclose(
        np.sort(decoded.points, axis=0), np.sort(points, axis=0), atol=1e-6
    )

    # Independently verify emitted STL payload against ASCII/binary STL spec.
    if binary:
        assert len(payload) == 84 + 50 * 4
        assert struct.unpack_from("<I", payload, 80)[0] == 4
        # Classic edge case: binary STL whose 80-byte header begins with b"solid "
        tricky = b"solid tricky binary header".ljust(80, b"\x00") + payload[80:]
        tricky_decoded = decode_stl_bytes(tricky)
        assert tricky_decoded.info["stl_binary"] is True
        assert tricky_decoded.cells[0].data.shape == (4, 3)
    else:
        lines = [
            line.strip() for line in payload.decode("ascii").splitlines() if line.strip()
        ]
        assert lines[0].startswith("solid ")
        assert lines[-1].startswith("endsolid")
        assert sum(line.startswith("facet normal ") for line in lines) == 4
        assert sum(line == "outer loop" for line in lines) == 4
        assert sum(line.startswith("vertex ") for line in lines) == 12
        assert sum(line == "endfacet" for line in lines) == 4


def test_obj_roundtrip_indices_groups_and_format_spec() -> None:
    obj_text = (
        "# comment\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 1 1 0\n"
        "v 0 1 0\n"
        "v 2 0.5 0\n"
        "vn 0 0 1\n"
        "vt 0 0\n"
        "g front\n"
        "f 1/1/1 2/1/1 3/1/1\n"
        "f -5//1 -3//1 -2//1\n"
        "o wing\n"
        "f 2 5 3 4\n"
    ).encode("utf-8")
    decoded = decode_obj_bytes(obj_text)
    assert [b.cell_type for b in decoded.cells] == ["triangle", "quad"]
    np.testing.assert_array_equal(decoded.cells[0].data, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(decoded.cells[1].data, [[1, 4, 2, 3]])
    assert "front" in decoded.cell_sets
    assert "wing" in decoded.cell_sets
    np.testing.assert_array_equal(decoded.cell_sets["front"][0], [0, 1])
    np.testing.assert_array_equal(decoded.cell_sets["wing"][1], [0])

    reencoded = encode_obj_bytes(decoded)
    redecoded = decode_obj_bytes(reencoded)
    np.testing.assert_array_equal(redecoded.points, decoded.points)
    assert [b.cell_type for b in redecoded.cells] == ["triangle", "quad"]
    np.testing.assert_array_equal(redecoded.cell_sets["front"][0], [0, 1])
    np.testing.assert_array_equal(redecoded.cell_sets["wing"][1], [0])

    # Independently inspect emitted Wavefront OBJ text records (1-based indices & groups).
    obj_lines = [
        line.strip()
        for line in reencoded.decode("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    vertex_lines = [line for line in obj_lines if line.startswith("v ")]
    group_lines = [line for line in obj_lines if line.startswith("g ")]
    face_lines = [line for line in obj_lines if line.startswith("f ")]
    assert len(vertex_lines) == 5
    assert group_lines == ["g front", "g wing"]
    assert face_lines == ["f 1 2 3", "f 1 3 4", "f 2 5 3 4"]


def test_off_roundtrip_and_format_spec() -> None:
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=np.float64,
    )
    mesh = NativeMeshData(
        points=points,
        cells=(
            NativeCellBlock(
                "triangle", np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
            ),
        ),
    )
    payload = encode_off_bytes(mesh)
    decoded = decode_off_bytes(payload)
    np.testing.assert_array_equal(decoded.points, points)
    np.testing.assert_array_equal(decoded.cells[0].data, [[0, 1, 2], [0, 2, 3]])

    # Also test inline header and COFF extra color columns
    coff = (
        "COFF 3 1 0\n"
        "# vertex colors ignored cleanly\n"
        "0 0 0 255 0 0 255\n"
        "1 0 0 0 255 0 255\n"
        "0 1 0 0 0 255 255\n"
        "3 0 1 2 128 128 128\n"
    ).encode("utf-8")
    coff_decoded = decode_off_bytes(coff)
    assert coff_decoded.points.shape == (3, 3)
    np.testing.assert_array_equal(coff_decoded.cells[0].data, [[0, 1, 2]])

    # Independently verify Geomview OFF header, counts, and face lines.
    off_lines = payload.decode("utf-8").splitlines()
    assert off_lines[0] == "OFF"
    assert off_lines[1] == "4 2 0"
    assert len(off_lines) == 2 + 4 + 2
    assert off_lines[6:] == ["3 0 1 2", "3 0 2 3"]


@pytest.mark.parametrize("binary", [True, False], ids=("binary", "ascii"))
def test_ply_roundtrip_and_format_spec(binary: bool) -> None:
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=np.float64,
    )
    mesh = NativeMeshData(
        points=points,
        cells=(
            NativeCellBlock(
                "triangle", np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
            ),
        ),
        point_data={"temp": np.asarray((10.5, 20.25, 30.75, 40.0), dtype=np.float64)},
        cell_data={"region": (np.asarray((1, 2), dtype=np.int32),)},
    )
    payload = encode_ply_bytes(mesh, binary=binary)
    decoded = decode_ply_bytes(payload)
    np.testing.assert_array_equal(decoded.points, points)
    np.testing.assert_array_equal(decoded.cells[0].data, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(decoded.point_data["temp"], mesh.point_data["temp"])
    np.testing.assert_array_equal(decoded.cell_data["region"][0], [1, 2])

    # Independently verify Stanford PLY header grammar and exact payload structure.
    header_end = payload.index(b"end_header\n") + len(b"end_header\n")
    header_lines = payload[:header_end].decode("ascii").splitlines()
    assert header_lines[0] == "ply"
    assert header_lines[1] == (
        "format binary_little_endian 1.0" if binary else "format ascii 1.0"
    )
    assert "element vertex 4" in header_lines
    assert "property double x" in header_lines
    assert "property double y" in header_lines
    assert "property double z" in header_lines
    assert "property double temp" in header_lines
    assert "element face 2" in header_lines
    assert "property list uchar int vertex_indices" in header_lines
    assert "property int region" in header_lines
    assert header_lines[-1] == "end_header"
    body = payload[header_end:]
    if binary:
        # 4 vertices * (3 + 1) float64 + 2 faces * (1 uint8 + 3 int32 + 1 int32)
        assert len(body) == 4 * 32 + 2 * (1 + 12 + 4)
    else:
        body_lines = [line for line in body.decode("ascii").splitlines() if line.strip()]
        assert len(body_lines) == 6
        assert body_lines[4] == "3 0 1 2 1"
        assert body_lines[5] == "3 0 2 3 2"


@pytest.mark.parametrize("extension", [".stl", ".obj", ".off", ".ply", ".vtk", ".vtu"])
def test_native_file_helpers_and_simplicial_triangle_arrays(
    tmp_path: Path, extension: str
) -> None:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)), dtype=np.int64)
    mesh = NativeMeshData(points=points, cells=(NativeCellBlock("triangle", faces),))
    path = tmp_path / f"tetra{extension}"
    write_native_mesh_file(path, mesh)
    loaded = read_native_mesh_file(path)
    assert loaded.cells[0].cell_type == "triangle"

    verts_from_file, faces_from_file = triangle_arrays(path)
    verts_from_native, faces_from_native = triangle_arrays(mesh)
    np.testing.assert_allclose(verts_from_file, verts_from_native, atol=1e-12)
    np.testing.assert_array_equal(faces_from_file, faces_from_native)


def test_marker_flow_vtk_output_uses_native_vtu_codec(tmp_path: Path) -> None:
    import jax.numpy as jnp

    import phydrax as phx

    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0))))
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=("rho",)
    ).prepare()
    output = phx.solver.MarkerFlowOutputPlan(
        tmp_path / "marker-flow.h5", discretization, jnp.asarray([0, 1])
    )
    output.initialize(discretization)
    positions = jnp.asarray(((0.25, 0.5), (0.75, 0.25)))
    forces = jnp.asarray(((1.0, -0.5), (0.25, 0.75)))
    output.write_snapshot(
        discretization,
        0.1,
        3,
        positions,
        eulerian_fields={"pressure": jnp.ones(discretization.cell_shape)},
        marker_fields={"force": forces},
        write_vtk=True,
    )
    markers_vtu = tmp_path / "marker-flow-markers-0000000003.vtu"
    eulerian_vtu = tmp_path / "marker-flow-eulerian-0000000003.vtu"
    assert markers_vtu.exists()
    assert eulerian_vtu.exists()

    markers_raw = markers_vtu.read_bytes()
    decoded = decode_vtu_bytes(markers_raw)
    assert decoded.cells[0].cell_type == "vertex"
    np.testing.assert_array_equal(decoded.points[:, :2], np.asarray(positions))
    np.testing.assert_array_equal(decoded.point_data["force"], np.asarray(forces))

    markers_root = ElementTree.fromstring(markers_raw)
    assert markers_root.tag == "VTKFile"
    assert markers_root.attrib["type"] == "UnstructuredGrid"
    markers_piece = markers_root.find("UnstructuredGrid/Piece")
    assert markers_piece is not None
    assert markers_piece.attrib["NumberOfPoints"] == "2"
    assert markers_piece.attrib["NumberOfCells"] == "2"
    force_arr = markers_piece.find("PointData/DataArray[@Name='force']")
    assert force_arr is not None
    assert force_arr.attrib["NumberOfComponents"] == "2"

    eulerian_decoded = decode_vtu_bytes(eulerian_vtu.read_bytes())
    assert eulerian_decoded.cells[0].cell_type == "vertex"
    assert "pressure" in eulerian_decoded.point_data
    np.testing.assert_array_equal(
        eulerian_decoded.point_data["pressure"],
        np.ones((16,), dtype=np.float64),
    )


def test_native_vtk_and_surface_codecs_succeed_without_external_mesh_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "meshio", None)
    with pytest.raises(ModuleNotFoundError):
        __import__("meshio")

    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)), dtype=np.int64)
    mesh = NativeMeshData(points=points, cells=(NativeCellBlock("triangle", faces),))

    for profile, extension, modes in (
        ("vtu", ".vtu", (True, False)),
        ("vtk", ".vtk", (True, False)),
        ("stl", ".stl", (False, True)),
        ("obj", ".obj", (False,)),
        ("off", ".off", (False,)),
        ("ply", ".ply", (True, False)),
    ):
        for binary in modes:
            payload = encode_native_mesh_bytes(mesh, profile, binary=binary)
            decoded = decode_native_mesh_bytes(payload, profile)
            assert decoded.cells[0].cell_type == "triangle"
            assert decoded.cells[0].data.shape == (4, 3)

            path = tmp_path / f"native-{'bin' if binary else 'asc'}{extension}"
            write_native_mesh_file(path, mesh, file_profile=profile, binary=binary)
            loaded = read_native_mesh_file(path, file_profile=profile)
            assert loaded.cells[0].cell_type == "triangle"
            assert loaded.cells[0].data.shape == (4, 3)
