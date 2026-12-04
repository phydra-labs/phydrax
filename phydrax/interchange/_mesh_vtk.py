#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Zero-dependency native VTK Legacy and VTU XML mesh codecs."""

from __future__ import annotations

import base64
import lzma
import re
import zlib
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal
from xml.etree import ElementTree
from xml.sax.saxutils import escape

import numpy as np

from .._meshcore import _codecs as _native_codecs
from ._mesh_table import NativeCellBlock, NativeMeshData


_NP_TO_IO_DTYPE: Mapping[str, _native_codecs.MeshIoDType] = MappingProxyType(
    {
        "int8": _native_codecs.MeshIoDType.INT8,
        "uint8": _native_codecs.MeshIoDType.UINT8,
        "int16": _native_codecs.MeshIoDType.INT16,
        "uint16": _native_codecs.MeshIoDType.UINT16,
        "int32": _native_codecs.MeshIoDType.INT32,
        "uint32": _native_codecs.MeshIoDType.UINT32,
        "int64": _native_codecs.MeshIoDType.INT64,
        "uint64": _native_codecs.MeshIoDType.UINT64,
        "float32": _native_codecs.MeshIoDType.FLOAT32,
        "float64": _native_codecs.MeshIoDType.FLOAT64,
    }
)


VTK_TYPE_TO_CELL: Mapping[int, str] = MappingProxyType(
    {
        0: "empty",
        1: "vertex",
        3: "line",
        5: "triangle",
        7: "polygon",
        8: "pixel",
        9: "quad",
        10: "tetra",
        12: "hexahedron",
        13: "wedge",
        14: "pyramid",
        15: "penta_prism",
        16: "hexa_prism",
        21: "line3",
        22: "triangle6",
        23: "quad8",
        24: "tetra10",
        25: "hexahedron20",
        26: "wedge15",
        27: "pyramid13",
        28: "quad9",
        29: "hexahedron27",
        30: "quad6",
        31: "wedge12",
        32: "wedge18",
        33: "hexahedron24",
        34: "triangle7",
        35: "line4",
        37: "pyramid14",
        42: "polyhedron",
        68: "VTK_LAGRANGE_CURVE",
        69: "VTK_LAGRANGE_TRIANGLE",
        70: "VTK_LAGRANGE_QUADRILATERAL",
        71: "VTK_LAGRANGE_TETRAHEDRON",
        72: "VTK_LAGRANGE_HEXAHEDRON",
        73: "VTK_LAGRANGE_WEDGE",
        74: "VTK_LAGRANGE_PYRAMID",
        75: "VTK_BEZIER_CURVE",
        76: "VTK_BEZIER_TRIANGLE",
        77: "VTK_BEZIER_QUADRILATERAL",
        78: "VTK_BEZIER_TETRAHEDRON",
        79: "VTK_BEZIER_HEXAHEDRON",
        80: "VTK_BEZIER_WEDGE",
        81: "VTK_BEZIER_PYRAMID",
    }
)
CELL_TO_VTK_TYPE: Mapping[str, int] = MappingProxyType(
    {name: vtk_id for vtk_id, name in VTK_TYPE_TO_CELL.items()}
)

_WEDGE_PERMUTATION = np.asarray((0, 2, 1, 3, 5, 4), dtype=np.int64)

_VTU_TO_NUMPY: Mapping[str, np.dtype[Any]] = MappingProxyType(
    {
        "Int8": np.dtype(np.int8),
        "Int16": np.dtype(np.int16),
        "Int32": np.dtype(np.int32),
        "Int64": np.dtype(np.int64),
        "UInt8": np.dtype(np.uint8),
        "UInt16": np.dtype(np.uint16),
        "UInt32": np.dtype(np.uint32),
        "UInt64": np.dtype(np.uint64),
        "Float32": np.dtype(np.float32),
        "Float64": np.dtype(np.float64),
    }
)
_NUMPY_TO_VTU: Mapping[str, str] = MappingProxyType(
    {
        "int8": "Int8",
        "int16": "Int16",
        "int32": "Int32",
        "int64": "Int64",
        "uint8": "UInt8",
        "uint16": "UInt16",
        "uint32": "UInt32",
        "uint64": "UInt64",
        "float32": "Float32",
        "float64": "Float64",
    }
)

_LEGACY_TO_NUMPY: Mapping[str, np.dtype[Any]] = MappingProxyType(
    {
        "bit": np.dtype(np.uint8),
        "char": np.dtype(np.int8),
        "unsigned_char": np.dtype(np.uint8),
        "short": np.dtype(np.int16),
        "unsigned_short": np.dtype(np.uint16),
        "int": np.dtype(np.int32),
        "unsigned_int": np.dtype(np.uint32),
        "long": np.dtype(np.int64),
        "unsigned_long": np.dtype(np.uint64),
        "vtktypeint64": np.dtype(np.int64),
        "vtktypeuint64": np.dtype(np.uint64),
        "vtkidtype": np.dtype(np.int64),
        "float": np.dtype(np.float32),
        "double": np.dtype(np.float64),
    }
)
_NUMPY_TO_LEGACY: Mapping[str, str] = MappingProxyType(
    {
        "int8": "char",
        "uint8": "unsigned_char",
        "int16": "short",
        "uint16": "unsigned_short",
        "int32": "int",
        "uint32": "unsigned_int",
        "int64": "long",
        "uint64": "unsigned_long",
        "float32": "float",
        "float64": "double",
    }
)

_APPENDED_RE = re.compile(
    rb"<AppendedData\b([^>]*)>(.*?)</AppendedData>",
    re.DOTALL,
)
_ZLIB_BLOCK_SIZE = 32768


def _points_3d(points: np.ndarray, /) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] not in (1, 2, 3):
        raise ValueError(
            "VTK/VTU point coordinates must have 1, 2, or 3 spatial dimensions."
        )
    if points.shape[1] == 3:
        return np.ascontiguousarray(points)
    padded = np.zeros((points.shape[0], 3), dtype=points.dtype)
    padded[:, : points.shape[1]] = points
    return padded


def _vtk_type_for_cell(cell_type: str, /) -> int:
    if cell_type in CELL_TO_VTK_TYPE:
        return CELL_TO_VTK_TYPE[cell_type]
    if cell_type.startswith("polyhedron"):
        return 42
    if cell_type.startswith("polygon"):
        return 7
    raise ValueError(f"Unsupported VTK cell type {cell_type!r}.")


def _prepare_numeric_array(array: np.ndarray, /) -> np.ndarray:
    if array.dtype == np.dtype(np.bool_):
        return np.ascontiguousarray(array.astype(np.uint8))
    return np.ascontiguousarray(array)


def _permute_wedge(data: np.ndarray, /) -> np.ndarray:
    if data.ndim == 2 and data.shape[1] == 6:
        return data[:, _WEDGE_PERMUTATION]
    return data


def _unique_polyhedron_vertices(face_stream: np.ndarray, /) -> np.ndarray:
    if face_stream.size == 0:
        return np.zeros((0,), dtype=np.int64)
    n_faces = int(face_stream[0])
    cursor = 1
    seen: set[int] = set()
    ordered: list[int] = []
    for _ in range(n_faces):
        if cursor >= face_stream.size:
            raise ValueError("Truncated VTK polyhedron face stream.")
        k = int(face_stream[cursor])
        cursor += 1
        if cursor + k > face_stream.size:
            raise ValueError("Truncated VTK polyhedron face vertex indices.")
        for vertex in face_stream[cursor : cursor + k]:
            vid = int(vertex)
            if vid not in seen:
                seen.add(vid)
                ordered.append(vid)
        cursor += k
    return np.asarray(ordered, dtype=np.int64)


def _extract_block_connectivity(
    block: NativeCellBlock, /
) -> tuple[np.ndarray | list[np.ndarray], list[np.ndarray] | None]:
    vtk_type = _vtk_type_for_cell(block.cell_type)
    if vtk_type == 42:
        if block.faces is None or block.face_offsets is None:
            raise ValueError(
                "Polyhedron cell blocks require faces and face_offsets for VTK/VTU encoding."
            )
        face_streams: list[np.ndarray] = []
        vertex_lists: list[np.ndarray] = []
        start_f = 0
        start_v = 0
        for idx, end_f in enumerate(block.face_offsets):
            stop_f = int(end_f)
            stream = np.asarray(block.faces[start_f:stop_f], dtype=np.int64)
            face_streams.append(stream)
            start_f = stop_f
            if block.offsets is not None:
                stop_v = int(block.offsets[idx])
                vertex_lists.append(
                    np.asarray(block.data[start_v:stop_v], dtype=np.int64)
                )
                start_v = stop_v
            elif block.data.ndim == 2 and block.data.shape[0] == block.cell_count:
                vertex_lists.append(np.asarray(block.data[idx], dtype=np.int64))
            else:
                vertex_lists.append(_unique_polyhedron_vertices(stream))
        return vertex_lists, face_streams
    if block.offsets is not None:
        cells: list[np.ndarray] = []
        start = 0
        for end in block.offsets:
            stop = int(end)
            cells.append(np.asarray(block.data[start:stop], dtype=np.int64))
            start = stop
        return cells, None
    data = _permute_wedge(block.data) if vtk_type == 13 else block.data
    return np.ascontiguousarray(data, dtype=np.int64), None


def _build_cell_blocks(
    connectivity: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
    faces: np.ndarray | None,
    face_offsets: np.ndarray | None,
    /,
) -> tuple[tuple[NativeCellBlock, ...], tuple[tuple[int, int], ...]]:
    n_cells = types.shape[0]
    if n_cells == 0:
        return (), ()
    starts = np.empty((n_cells,), dtype=np.int64)
    starts[0] = 0
    if n_cells > 1:
        starts[1:] = offsets[:-1]
    counts = offsets - starts
    if n_cells > 1:
        type_change = types[1:] != types[:-1]
        count_change = (counts[1:] != counts[:-1]) & (types[:-1] != 42)
        breaks = np.flatnonzero(type_change | count_change) + 1
        run_starts = np.concatenate((np.asarray([0], dtype=np.int64), breaks))
        run_ends = np.concatenate((breaks, np.asarray([n_cells], dtype=np.int64)))
    else:
        run_starts = np.asarray([0], dtype=np.int64)
        run_ends = np.asarray([n_cells], dtype=np.int64)
    blocks: list[NativeCellBlock] = []
    spans: list[tuple[int, int]] = []
    face_cursor = 0
    for start_raw, end_raw in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
        index = int(start_raw)
        end = int(end_raw)
        vtk_type = int(types[index])
        cell_type = VTK_TYPE_TO_CELL.get(vtk_type)
        if cell_type is None:
            raise ValueError(f"Unsupported VTK cell type ID {vtk_type}.")
        if vtk_type == 42:
            block, face_cursor = _decode_polyhedron_run(
                connectivity,
                starts,
                offsets,
                faces,
                face_offsets,
                index,
                end,
                face_cursor,
            )
            blocks.append(block)
            spans.append((index, end))
            continue
        width = int(counts[index])
        run_conn = connectivity[int(starts[index]) : int(offsets[end - 1])]
        matrix = np.asarray(run_conn, dtype=np.int64).reshape((end - index, width))
        if vtk_type == 13:
            matrix = _permute_wedge(matrix)
        blocks.append(NativeCellBlock(cell_type, matrix))
        spans.append((index, end))
    return tuple(blocks), tuple(spans)


def _decode_polyhedron_run(
    connectivity: np.ndarray,
    starts: np.ndarray,
    offsets: np.ndarray,
    faces: np.ndarray | None,
    face_offsets: np.ndarray | None,
    start_cell: int,
    end_cell: int,
    face_cursor: int,
    /,
) -> tuple[NativeCellBlock, int]:
    if faces is None or face_offsets is None:
        raise ValueError("VTK_POLYHEDRON requires faces and faceoffsets arrays.")
    local_faces: list[np.ndarray] = []
    local_face_offsets: list[int] = []
    running_face = 0
    cursor = face_cursor
    for cell_idx in range(start_cell, end_cell):
        stop_f = int(face_offsets[cell_idx])
        if stop_f < cursor or stop_f > faces.size:
            raise ValueError("Invalid VTK polyhedron faceoffset.")
        chunk = np.asarray(faces[cursor:stop_f], dtype=np.int64)
        local_faces.append(chunk)
        running_face += chunk.size
        local_face_offsets.append(running_face)
        cursor = stop_f
    conn_start = int(starts[start_cell])
    conn_end = int(offsets[end_cell - 1])
    local_conn = np.asarray(connectivity[conn_start:conn_end], dtype=np.int64)
    local_offsets = np.asarray(offsets[start_cell:end_cell], dtype=np.int64) - conn_start
    widths = np.diff(local_offsets, prepend=0)
    faces_flat = (
        np.concatenate(local_faces) if local_faces else np.zeros((0,), dtype=np.int64)
    )
    foff_arr = np.asarray(local_face_offsets, dtype=np.int64)
    if widths.size > 0 and np.all(widths == widths[0]):
        matrix = local_conn.reshape((end_cell - start_cell, int(widths[0])))
        return (
            NativeCellBlock(
                "polyhedron", matrix, faces=faces_flat, face_offsets=foff_arr
            ),
            cursor,
        )
    return (
        NativeCellBlock(
            "polyhedron",
            local_conn,
            offsets=local_offsets,
            faces=faces_flat,
            face_offsets=foff_arr,
        ),
        cursor,
    )


# ---------------------------------------------------------------------------
# VTU XML Codec
# ---------------------------------------------------------------------------


def _split_vtu_appended(raw: bytes, /) -> tuple[bytes, bytes | None, str]:
    match = _APPENDED_RE.search(raw)
    if match is None:
        return raw, None, "raw"
    attrs = match.group(1).decode("ascii", errors="replace")
    enc_match = re.search(r'encoding\s*=\s*["\']([^"\']+)["\']', attrs)
    encoding = enc_match.group(1).strip().lower() if enc_match else "base64"
    body = match.group(2)
    underscore = body.find(b"_")
    if underscore == -1:
        raise ValueError("VTU AppendedData section is missing leading '_' marker.")
    appended = body[underscore + 1 :]
    cleaned_xml = raw[: match.start()] + raw[match.end() :]
    return cleaned_xml, appended, encoding


def _decode_vtk_base64_chunks(text: str, /) -> tuple[bytes, bytes | None]:
    cleaned = "".join(text.split())
    if not cleaned:
        return b"", None
    pad = cleaned.find("=")
    if pad != -1:
        end = pad
        while end < len(cleaned) and cleaned[end] == "=":
            end += 1
        if end < len(cleaned):
            return base64.b64decode(cleaned[:end]), base64.b64decode(cleaned[end:])
    return base64.b64decode(cleaned), None


def _decompress_vtu_blocks(
    header: np.ndarray,
    compressed_bytes: bytes,
    compressor: str,
    /,
) -> bytes:
    num_blocks = int(header[0])
    if num_blocks == 0:
        return b""
    if header.size < 3 + num_blocks:
        raise ValueError("Truncated VTU compressed block header.")
    comp_sizes = header[3 : 3 + num_blocks]
    decompress = zlib.decompress if "zlib" in compressor.lower() else lzma.decompress
    chunks: list[bytes] = []
    pos = 0
    for size_val in comp_sizes:
        size = int(size_val)
        if pos + size > len(compressed_bytes):
            raise ValueError("Truncated VTU compressed block payload.")
        chunks.append(decompress(compressed_bytes[pos : pos + size]))
        pos += size
    return b"".join(chunks)


def _decode_vtu_binary_payload(
    first: bytes,
    second: bytes | None,
    header_dtype: np.dtype[Any],
    compressor: str | None,
    /,
) -> bytes:
    header_itemsize = header_dtype.itemsize
    if not first and second is None:
        return b""
    if compressor is None:
        if second is not None:
            nbytes = int(np.frombuffer(first[:header_itemsize], dtype=header_dtype)[0])
            return second[:nbytes]
        if len(first) < header_itemsize:
            raise ValueError("Truncated VTU binary array header.")
        nbytes = int(np.frombuffer(first[:header_itemsize], dtype=header_dtype)[0])
        return first[header_itemsize : header_itemsize + nbytes]
    if second is not None:
        header = np.frombuffer(first, dtype=header_dtype)
        return _decompress_vtu_blocks(header, second, compressor)
    if len(first) < 3 * header_itemsize:
        raise ValueError("Truncated VTU compressed array header.")
    num_blocks = int(np.frombuffer(first[:header_itemsize], dtype=header_dtype)[0])
    header_bytes = (3 + num_blocks) * header_itemsize
    if len(first) < header_bytes:
        raise ValueError("Truncated VTU compressed header table.")
    header = np.frombuffer(first[:header_bytes], dtype=header_dtype)
    return _decompress_vtu_blocks(header, first[header_bytes:], compressor)


def _decode_vtu_appended_slice(
    appended: bytes,
    encoding: str,
    offset: int,
    header_dtype: np.dtype[Any],
    compressor: str | None,
    /,
) -> bytes:
    if offset < 0 or offset > len(appended):
        raise ValueError(f"VTU appended offset {offset} is out of bounds.")
    if encoding == "raw":
        return _decode_vtu_binary_payload(
            appended[offset:], None, header_dtype, compressor
        )
    if encoding == "base64":
        chunk_text = appended[offset:].decode("ascii", errors="strict")
        first_line = chunk_text.split()[0] if chunk_text.strip() else ""
        first, second = _decode_vtk_base64_chunks(first_line)
        return _decode_vtu_binary_payload(first, second, header_dtype, compressor)
    raise ValueError(f"Unsupported VTU AppendedData encoding {encoding!r}.")


def _decode_vtu_data_array(
    element: ElementTree.Element,
    byte_order: Literal["<", ">"],
    header_dtype: np.dtype[Any],
    compressor: str | None,
    appended: bytes | None,
    appended_encoding: str,
    /,
) -> np.ndarray:
    vtu_type = element.attrib.get("type", "")
    base_dtype = _VTU_TO_NUMPY.get(vtu_type)
    if base_dtype is None:
        raise ValueError(f"Unsupported VTU DataArray type {vtu_type!r}.")
    fmt = element.attrib.get("format", "ascii").strip().lower()
    if fmt == "ascii":
        text = (element.text or "").strip()
        array = (
            np.fromstring(text, dtype=base_dtype, sep=" ")
            if text
            else np.zeros((0,), dtype=base_dtype)
        )
    elif fmt == "binary":
        first, second = _decode_vtk_base64_chunks(element.text or "")
        raw_bytes = _decode_vtu_binary_payload(first, second, header_dtype, compressor)
        ordered_dtype = base_dtype.newbyteorder(byte_order)
        array = np.frombuffer(raw_bytes, dtype=ordered_dtype).astype(
            base_dtype, copy=True
        )
    elif fmt == "appended":
        if appended is None:
            raise ValueError("VTU references appended data without <AppendedData>.")
        offset = int(element.attrib["offset"])
        raw_bytes = _decode_vtu_appended_slice(
            appended, appended_encoding, offset, header_dtype, compressor
        )
        ordered_dtype = base_dtype.newbyteorder(byte_order)
        array = np.frombuffer(raw_bytes, dtype=ordered_dtype).astype(
            base_dtype, copy=True
        )
    else:
        raise ValueError(f"Unsupported VTU DataArray format {fmt!r}.")
    n_comp = int(element.attrib.get("NumberOfComponents", "1"))
    if n_comp > 1:
        if array.size % n_comp != 0:
            raise ValueError("VTU DataArray size is not divisible by NumberOfComponents.")
        return array.reshape((-1, n_comp))
    return array


def _parse_vtu_structure(
    xml_bytes: bytes, /
) -> tuple[
    ElementTree.Element,
    ElementTree.Element,
    Literal["<", ">"],
    np.dtype[Any],
    str | None,
]:
    try:
        root = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as error:
        raise ValueError(f"Malformed VTU XML payload: {error}") from error
    if root.tag != "VTKFile" or root.attrib.get("type") != "UnstructuredGrid":
        raise ValueError("VTU file must declare <VTKFile type='UnstructuredGrid'>.")
    order_attr = root.attrib.get("byte_order", "LittleEndian")
    byte_order: Literal["<", ">"] = "<" if order_attr == "LittleEndian" else ">"
    hdr_name = root.attrib.get("header_type", "UInt32")
    hdr_base = _VTU_TO_NUMPY.get(hdr_name)
    if hdr_base is None:
        raise ValueError(f"Unsupported VTU header_type {hdr_name!r}.")
    header_dtype = hdr_base.newbyteorder(byte_order)
    compressor = root.attrib.get("compressor") or None
    grid = root.find("UnstructuredGrid")
    if grid is None:
        raise ValueError("VTU file is missing <UnstructuredGrid>.")
    piece = grid.find("Piece")
    if piece is None:
        raise ValueError("VTU file is missing <Piece>.")
    return grid, piece, byte_order, header_dtype, compressor


def _read_vtu_named_arrays(
    parent: ElementTree.Element | None,
    read_array: Callable[[ElementTree.Element], np.ndarray],
    /,
) -> dict[str, np.ndarray]:
    if parent is None:
        return {}
    result: dict[str, np.ndarray] = {}
    for arr in parent.findall("DataArray"):
        name = arr.attrib.get("Name")
        if name:
            result[name] = read_array(arr)
    return result


def decode_vtu_bytes(data: bytes, /) -> NativeMeshData:
    """Decode VTK XML UnstructuredGrid (`.vtu`) bytes into `NativeMeshData`."""

    xml_bytes, appended, appended_encoding = _split_vtu_appended(data)
    grid, piece, byte_order, header_dtype, compressor = _parse_vtu_structure(xml_bytes)

    def read_array(elem: ElementTree.Element) -> np.ndarray:
        return _decode_vtu_data_array(
            elem, byte_order, header_dtype, compressor, appended, appended_encoding
        )

    points_elem = piece.find("Points/DataArray")
    if points_elem is None:
        raise ValueError("VTU file is missing <Points><DataArray>.")
    points_raw = read_array(points_elem)
    n_points = int(piece.attrib.get("NumberOfPoints", str(points_raw.shape[0])))
    points = (
        points_raw.reshape((n_points, 3))
        if n_points
        else np.zeros((0, 3), dtype=points_raw.dtype)
    )

    cells_elem = piece.find("Cells")
    if cells_elem is None:
        raise ValueError("VTU file is missing <Cells>.")
    cell_arrays = _read_vtu_named_arrays(cells_elem, read_array)
    empty = np.zeros((0,), dtype=np.int64)
    types = np.asarray(cell_arrays.get("types", empty), dtype=np.int64)
    offsets = np.asarray(cell_arrays.get("offsets", empty), dtype=np.int64)
    connectivity = np.asarray(cell_arrays.get("connectivity", empty), dtype=np.int64)
    blocks, spans = _build_cell_blocks(
        connectivity,
        offsets,
        types,
        cell_arrays.get("faces"),
        cell_arrays.get("faceoffsets"),
    )

    point_data = _read_vtu_named_arrays(piece.find("PointData"), read_array)
    raw_cell_data = _read_vtu_named_arrays(piece.find("CellData"), read_array)
    cell_data = {
        name: tuple(full[start:stop] for start, stop in spans)
        for name, full in raw_cell_data.items()
    }
    field_data = {
        **_read_vtu_named_arrays(grid.find("FieldData"), read_array),
        **_read_vtu_named_arrays(piece.find("FieldData"), read_array),
    }

    return NativeMeshData(
        points=points,
        cells=blocks,
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
    )


def _encode_vtu_array_body(
    array: np.ndarray,
    *,
    binary: bool,
    compressed: bool,
    header_dtype: np.dtype[Any],
) -> str:
    prepared = _prepare_numeric_array(array)
    if not binary:
        flat = prepared.reshape((-1,))
        if flat.size == 0:
            return ""
        io_code = _NP_TO_IO_DTYPE.get(prepared.dtype.name)
        if io_code is not None:
            native_bytes = _native_codecs.vtk_format_ascii_array(flat, io_code)
            if native_bytes is not None:
                return native_bytes.rstrip(b"\n").decode("ascii")
        if prepared.dtype.kind == "f":
            return " ".join(f"{float(value):.17g}" for value in flat)
        return " ".join(str(int(value)) for value in flat)
    le_bytes = prepared.astype(prepared.dtype.newbyteorder("<"), copy=False).tobytes()
    if not compressed:
        header = np.asarray([len(le_bytes)], dtype=header_dtype).tobytes()
        return base64.b64encode(header).decode("ascii") + base64.b64encode(
            le_bytes
        ).decode("ascii")
    if not le_bytes:
        header = np.asarray([0, _ZLIB_BLOCK_SIZE, 0], dtype=header_dtype).tobytes()
        return base64.b64encode(header).decode("ascii")
    chunks = [
        le_bytes[i : i + _ZLIB_BLOCK_SIZE]
        for i in range(0, len(le_bytes), _ZLIB_BLOCK_SIZE)
    ]
    compressed_chunks = [zlib.compress(chunk) for chunk in chunks]
    header_values = [
        len(chunks),
        _ZLIB_BLOCK_SIZE,
        len(chunks[-1]),
        *(len(chunk) for chunk in compressed_chunks),
    ]
    header = np.asarray(header_values, dtype=header_dtype).tobytes()
    payload = b"".join(compressed_chunks)
    return base64.b64encode(header).decode("ascii") + base64.b64encode(payload).decode(
        "ascii"
    )


def _vtu_data_array_xml(
    name: str,
    array: np.ndarray,
    *,
    binary: bool,
    compressed: bool,
    header_dtype: np.dtype[Any],
    include_tuples: bool = False,
) -> str:
    prepared = _prepare_numeric_array(array)
    vtu_type = _NUMPY_TO_VTU.get(prepared.dtype.name)
    if vtu_type is None:
        raise ValueError(f"Unsupported VTU array dtype {prepared.dtype.name!r}.")
    attrs = [f'type="{vtu_type}"', f'Name="{escape(name)}"']
    if prepared.ndim >= 2:
        n_comp = int(np.prod(prepared.shape[1:]))
        if n_comp > 1 or name == "Points":
            attrs.append(f'NumberOfComponents="{n_comp}"')
    if include_tuples:
        attrs.append(f'NumberOfTuples="{prepared.shape[0]}"')
    fmt = "binary" if binary else "ascii"
    attrs.append(f'format="{fmt}"')
    body = _encode_vtu_array_body(
        prepared, binary=binary, compressed=compressed, header_dtype=header_dtype
    )
    return f"<DataArray {' '.join(attrs)}>\n{body}\n</DataArray>"


def _assemble_vtu_cells(
    cells: Sequence[NativeCellBlock], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    conn_parts: list[np.ndarray] = []
    offset_parts: list[np.ndarray] = []
    type_parts: list[np.ndarray] = []
    has_polyhedron = any(_vtk_type_for_cell(b.cell_type) == 42 for b in cells)
    face_parts: list[np.ndarray] = []
    face_offset_parts: list[np.ndarray] = []
    running_conn = 0
    running_faces = 0
    for block in cells:
        vtk_type = _vtk_type_for_cell(block.cell_type)
        vertices_or_mat, face_streams = _extract_block_connectivity(block)
        if isinstance(vertices_or_mat, np.ndarray):
            n_cells, arity = vertices_or_mat.shape
            if n_cells:
                conn_parts.append(vertices_or_mat.reshape(-1))
                offset_parts.append(
                    running_conn + np.arange(1, n_cells + 1, dtype=np.int64) * arity
                )
                running_conn += n_cells * arity
                type_parts.append(np.full((n_cells,), vtk_type, dtype=np.uint8))
                if has_polyhedron:
                    face_offset_parts.append(np.full((n_cells,), -1, dtype=np.int64))
            continue
        if not vertices_or_mat:
            continue
        local_offsets: list[int] = []
        local_face_offsets: list[int] = []
        for idx, vertices in enumerate(vertices_or_mat):
            conn_parts.append(vertices)
            running_conn += vertices.size
            local_offsets.append(running_conn)
            if has_polyhedron:
                if face_streams is not None:
                    stream = face_streams[idx]
                    face_parts.append(stream)
                    running_faces += stream.size
                    local_face_offsets.append(running_faces)
                else:
                    local_face_offsets.append(-1)
        offset_parts.append(np.asarray(local_offsets, dtype=np.int64))
        type_parts.append(np.full((len(vertices_or_mat),), vtk_type, dtype=np.uint8))
        if has_polyhedron:
            face_offset_parts.append(np.asarray(local_face_offsets, dtype=np.int64))
    connectivity = (
        np.concatenate(conn_parts) if conn_parts else np.zeros((0,), dtype=np.int64)
    )
    offsets = (
        np.concatenate(offset_parts) if offset_parts else np.zeros((0,), dtype=np.int64)
    )
    types = np.concatenate(type_parts) if type_parts else np.zeros((0,), dtype=np.uint8)
    if not has_polyhedron:
        return connectivity, offsets, types, None, None
    faces = np.concatenate(face_parts) if face_parts else np.zeros((0,), dtype=np.int64)
    face_offsets = (
        np.concatenate(face_offset_parts)
        if face_offset_parts
        else np.zeros((0,), dtype=np.int64)
    )
    return connectivity, offsets, types, faces, face_offsets


def encode_vtu_bytes(
    mesh: NativeMeshData,
    /,
    *,
    binary: bool = True,
    compressed: bool = True,
) -> bytes:
    """Encode `NativeMeshData` into VTK XML UnstructuredGrid (`.vtu`) bytes."""

    points = _points_3d(mesh.points)
    connectivity, offsets, types, faces, face_offsets = _assemble_vtu_cells(mesh.cells)
    use_compressed = binary and compressed
    header_dtype = np.dtype("<u4")
    header_attrs = [
        'type="UnstructuredGrid"',
        'version="0.1"',
        'byte_order="LittleEndian"',
        'header_type="UInt32"',
    ]
    if use_compressed:
        header_attrs.append('compressor="vtkZLibDataCompressor"')

    def array_xml(name: str, arr: np.ndarray, *, include_tuples: bool = False) -> str:
        return _vtu_data_array_xml(
            name,
            arr,
            binary=binary,
            compressed=use_compressed,
            header_dtype=header_dtype,
            include_tuples=include_tuples,
        )

    lines = [
        '<?xml version="1.0"?>',
        f"<VTKFile {' '.join(header_attrs)}>",
        "<UnstructuredGrid>",
    ]
    if mesh.field_data:
        lines.append("<FieldData>")
        for name, arr in mesh.field_data.items():
            lines.append(array_xml(name, arr, include_tuples=True))
        lines.append("</FieldData>")
    lines.extend(
        [
            f'<Piece NumberOfPoints="{points.shape[0]}" NumberOfCells="{types.shape[0]}">',
            "<Points>",
            array_xml("Points", points),
            "</Points>",
            "<Cells>",
            array_xml("connectivity", connectivity),
            array_xml("offsets", offsets),
            array_xml("types", types),
        ]
    )
    if faces is not None and face_offsets is not None:
        lines.append(array_xml("faces", faces))
        lines.append(array_xml("faceoffsets", face_offsets))
    lines.append("</Cells>")
    if mesh.point_data:
        lines.append("<PointData>")
        for name, arr in mesh.point_data.items():
            lines.append(array_xml(name, arr))
        lines.append("</PointData>")
    if mesh.cell_data:
        lines.append("<CellData>")
        for name, block_arrays in mesh.cell_data.items():
            if block_arrays:
                lines.append(array_xml(name, np.concatenate(block_arrays, axis=0)))
        lines.append("</CellData>")
    lines.extend(["</Piece>", "</UnstructuredGrid>", "</VTKFile>", ""])
    return "\n".join(lines).encode("utf-8")


# ---------------------------------------------------------------------------
# VTK Legacy Codec (4.2 and 5.1, ASCII and BINARY)
# ---------------------------------------------------------------------------


class _LegacyVtkCursor:
    """Byte-accurate cursor for ASCII and big-endian BINARY VTK Legacy files."""

    __slots__ = ("binary", "data", "pos")

    def __init__(self, data: bytes, pos: int, binary: bool) -> None:
        self.data = data
        self.pos = pos
        self.binary = binary

    def next_line(self) -> str | None:
        length = len(self.data)
        while self.pos < length:
            newline = self.data.find(b"\n", self.pos)
            if newline == -1:
                line = self.data[self.pos :]
                self.pos = length
            else:
                line = self.data[self.pos : newline]
                self.pos = newline + 1
            text = line.decode("ascii", errors="replace").strip()
            if text:
                return text
        return None

    def peek_line(self) -> str | None:
        saved = self.pos
        line = self.next_line()
        self.pos = saved
        return line

    def read_values(self, count: int, dtype_name: str) -> np.ndarray:
        key = dtype_name.strip().lower()
        dtype = _LEGACY_TO_NUMPY.get(key)
        if dtype is None:
            raise ValueError(f"Unsupported VTK legacy data type {dtype_name!r}.")
        if count == 0:
            return np.zeros((0,), dtype=dtype)
        if not self.binary:
            return self._read_ascii_values(count, dtype)
        if key == "bit":
            nbytes = (count + 7) // 8
            if self.pos + nbytes > len(self.data):
                raise ValueError("Truncated VTK legacy binary bit array.")
            packed = np.frombuffer(
                self.data, dtype=np.uint8, count=nbytes, offset=self.pos
            )
            self.pos += nbytes
            self._skip_trailing_newline()
            return np.unpackbits(packed)[:count].copy()
        be_dtype = dtype.newbyteorder(">")
        nbytes = count * be_dtype.itemsize
        if self.pos + nbytes > len(self.data):
            raise ValueError("Truncated VTK legacy binary payload.")
        result = np.frombuffer(
            self.data, dtype=be_dtype, count=count, offset=self.pos
        ).astype(dtype, copy=True)
        self.pos += nbytes
        self._skip_trailing_newline()
        return result

    def _skip_trailing_newline(self) -> None:
        if self.pos < len(self.data) and self.data[self.pos : self.pos + 1] == b"\r":
            self.pos += 1
        if self.pos < len(self.data) and self.data[self.pos : self.pos + 1] == b"\n":
            self.pos += 1

    def _read_ascii_values(self, count: int, dtype: np.dtype[Any]) -> np.ndarray:
        io_code = _NP_TO_IO_DTYPE.get(dtype.name)
        if io_code is not None:
            native = _native_codecs.vtk_parse_ascii_array(
                self.data, self.pos, count, io_code, dtype
            )
            if native is not None:
                arr, next_pos = native
                self.pos = next_pos
                return arr

        tokens: list[str] = []
        while len(tokens) < count:
            line = self.next_line()
            if line is None:
                raise ValueError("Unexpected EOF while reading ASCII VTK legacy array.")
            tokens.extend(line.split())
        if len(tokens) > count:
            raise ValueError("Unexpected extra tokens in ASCII VTK legacy array.")
        return np.asarray(tokens, dtype=dtype)


def _read_legacy_cell_list(
    cursor: _LegacyVtkCursor, n_entries: int, total_size: int, /
) -> tuple[np.ndarray, np.ndarray]:
    peek = cursor.peek_line()
    if peek is not None and peek.upper().startswith("OFFSETS"):
        off_parts = (cursor.next_line() or "").split()
        offsets_full = cursor.read_values(n_entries, off_parts[1]).astype(
            np.int64, copy=False
        )
        conn_line = cursor.next_line()
        if conn_line is None or not conn_line.upper().startswith("CONNECTIVITY"):
            raise ValueError("VTK 5.1 CELLS block missing CONNECTIVITY section.")
        conn_parts = conn_line.split()
        connectivity = cursor.read_values(total_size, conn_parts[1]).astype(
            np.int64, copy=False
        )
        return connectivity, offsets_full[1:]
    raw = cursor.read_values(total_size, "int").astype(np.int64, copy=False)
    if n_entries == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    if raw.size > 0:
        first_k = int(raw[0])
        stride = first_k + 1
        if first_k >= 0 and n_entries * stride == raw.size:
            matrix = raw.reshape((n_entries, stride))
            if np.all(matrix[:, 0] == first_k):
                connectivity = np.ascontiguousarray(matrix[:, 1:]).reshape(-1)
                offsets = np.arange(1, n_entries + 1, dtype=np.int64) * first_k
                return connectivity, offsets
    native_split = _native_codecs.vtk_split_legacy_cells(n_entries, raw)
    if native_split is not None:
        return native_split[0], native_split[1]

    conn_list: list[np.ndarray] = []
    offsets_list: list[int] = []
    pos = 0
    running = 0
    for _ in range(n_entries):
        if pos >= raw.size:
            raise ValueError("Truncated VTK legacy CELLS array.")
        k = int(raw[pos])
        pos += 1
        if pos + k > raw.size:
            raise ValueError("Truncated VTK legacy cell vertex list.")
        conn_list.append(raw[pos : pos + k])
        pos += k
        running += k
        offsets_list.append(running)
    connectivity = (
        np.concatenate(conn_list) if conn_list else np.zeros((0,), dtype=np.int64)
    )
    return connectivity, np.asarray(offsets_list, dtype=np.int64)


def _decode_legacy_unstructured_cells(
    connectivity: np.ndarray, offsets: np.ndarray, types: np.ndarray, /
) -> tuple[tuple[NativeCellBlock, ...], tuple[tuple[int, int], ...]]:
    has_poly = bool(np.any(types == 42))
    if not has_poly:
        return _build_cell_blocks(connectivity, offsets, types, None, None)
    # In VTK legacy, polyhedron cells store their face stream directly in CELLS.
    n_cells = types.shape[0]
    starts = np.empty((n_cells,), dtype=np.int64)
    starts[0] = 0
    if n_cells > 1:
        starts[1:] = offsets[:-1]
    is_poly = types == 42
    if n_cells > 1:
        breaks = np.flatnonzero(is_poly[1:] != is_poly[:-1]) + 1
        run_starts = np.concatenate((np.asarray([0], dtype=np.int64), breaks))
        run_ends = np.concatenate((breaks, np.asarray([n_cells], dtype=np.int64)))
    else:
        run_starts = np.asarray([0], dtype=np.int64)
        run_ends = np.asarray([n_cells], dtype=np.int64)
    new_conn: list[np.ndarray] = []
    new_offset_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    face_offset_parts: list[np.ndarray] = []
    running_c = 0
    running_f = 0
    for start_raw, end_raw in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
        r_start = int(start_raw)
        r_end = int(end_raw)
        if not bool(is_poly[r_start]):
            conn_start = int(starts[r_start])
            conn_end = int(offsets[r_end - 1])
            chunk = connectivity[conn_start:conn_end]
            new_conn.append(chunk)
            new_offset_parts.append(running_c + (offsets[r_start:r_end] - conn_start))
            running_c += chunk.size
            face_offset_parts.append(np.full((r_end - r_start,), -1, dtype=np.int64))
            continue
        if _native_codecs.mesh_io_available("phx_mc_vtk_decode_polyhedron_streams"):
            conn_start = int(starts[r_start])
            conn_end = int(offsets[r_end - 1])
            run_data = connectivity[conn_start:conn_end]
            run_offs = np.empty((r_end - r_start + 1,), dtype=np.int64)
            run_offs[0] = 0
            run_offs[1:] = offsets[r_start:r_end] - conn_start
            native_poly = _native_codecs.vtk_decode_polyhedron_streams(
                run_offs, run_data, strict_min_faces=False
            )
            if (
                native_poly is not None
                and native_poly.error_kind is _native_codecs.MeshIoErrorKind.NONE
            ):
                new_conn.append(native_poly.unique_vertices)
                new_offset_parts.append(running_c + native_poly.cell_unique_offsets[1:])
                running_c += int(native_poly.unique_vertices.size)
                face_parts.append(run_data)
                face_offset_parts.append(running_f + run_offs[1:])
                running_f += int(run_data.size)
                continue
        poly_conn_offsets: list[int] = []
        poly_face_offsets: list[int] = []
        for i in range(r_start, r_end):
            chunk = connectivity[int(starts[i]) : int(offsets[i])]
            verts = _unique_polyhedron_vertices(chunk)
            new_conn.append(verts)
            running_c += verts.size
            poly_conn_offsets.append(running_c)
            face_parts.append(chunk)
            running_f += chunk.size
            poly_face_offsets.append(running_f)
        new_offset_parts.append(np.asarray(poly_conn_offsets, dtype=np.int64))
        face_offset_parts.append(np.asarray(poly_face_offsets, dtype=np.int64))
    return _build_cell_blocks(
        np.concatenate(new_conn) if new_conn else np.zeros((0,), dtype=np.int64),
        np.concatenate(new_offset_parts)
        if new_offset_parts
        else np.zeros((0,), dtype=np.int64),
        types,
        np.concatenate(face_parts) if face_parts else np.zeros((0,), dtype=np.int64),
        np.concatenate(face_offset_parts)
        if face_offset_parts
        else np.zeros((0,), dtype=np.int64),
    )


def _read_legacy_field_section(
    cursor: _LegacyVtkCursor, num_arrays: int, target: dict[str, np.ndarray], /
) -> None:
    for _ in range(num_arrays):
        header = cursor.next_line()
        while header is not None and header.upper().startswith(
            ("METADATA", "INFORMATION", "NAME ", "DATA ")
        ):
            header = cursor.next_line()
        if header is None:
            raise ValueError("Unexpected EOF in VTK legacy FIELD section.")
        parts = header.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed VTK legacy FIELD array header {header!r}.")
        arr_name = parts[0]
        n_comp = int(parts[1])
        n_tuples = int(parts[2])
        dtype_name = parts[3]
        values = cursor.read_values(n_comp * n_tuples, dtype_name)
        target[arr_name] = values.reshape((n_tuples, n_comp)) if n_comp > 1 else values


def _read_legacy_attribute_item(
    cursor: _LegacyVtkCursor,
    parts: list[str],
    count: int,
    target: dict[str, np.ndarray],
    /,
) -> bool:
    keyword = parts[0].upper()
    if keyword == "SCALARS":
        name, dtype_name = parts[1], parts[2]
        n_comp = int(parts[3]) if len(parts) >= 4 else 1
        peek = cursor.peek_line()
        if peek is not None and peek.upper().startswith("LOOKUP_TABLE"):
            cursor.next_line()
        values = cursor.read_values(count * n_comp, dtype_name)
        target[name] = values.reshape((count, n_comp)) if n_comp > 1 else values
        return True
    if keyword in ("VECTORS", "NORMALS"):
        name, dtype_name = parts[1], parts[2]
        target[name] = cursor.read_values(count * 3, dtype_name).reshape((count, 3))
        return True
    if keyword == "TENSORS":
        name, dtype_name = parts[1], parts[2]
        target[name] = cursor.read_values(count * 9, dtype_name).reshape((count, 3, 3))
        return True
    if keyword in ("TCOORDS", "TEXTURE_COORDINATES"):
        name, dim, dtype_name = parts[1], int(parts[2]), parts[3]
        target[name] = cursor.read_values(count * dim, dtype_name).reshape((count, dim))
        return True
    if keyword == "COLOR_SCALARS":
        name, n_comp = parts[1], int(parts[2])
        dtype_name = "unsigned_char" if cursor.binary else "float"
        values = cursor.read_values(count * n_comp, dtype_name)
        target[name] = values.reshape((count, n_comp)) if n_comp > 1 else values
        return True
    if keyword == "FIELD":
        _read_legacy_field_section(cursor, int(parts[2]), target)
        return True
    if keyword == "LOOKUP_TABLE":
        n_entries = int(parts[2])
        dtype_name = "unsigned_char" if cursor.binary else "float"
        cursor.read_values(n_entries * 4, dtype_name)
        return True
    return False


def _append_polydata_section(
    keyword: str,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    conn_out: list[np.ndarray],
    offsets_out: list[int],
    types_out: list[int],
    running: int,
    /,
) -> int:
    start = 0
    for end_val in offsets:
        stop = int(end_val)
        entry = connectivity[start:stop]
        start = stop
        k = entry.size
        if keyword == "VERTICES":
            for vid in entry:
                conn_out.append(np.asarray([int(vid)], dtype=np.int64))
                running += 1
                offsets_out.append(running)
                types_out.append(1)
        elif keyword == "LINES":
            for idx in range(max(k - 1, 0)):
                conn_out.append(entry[idx : idx + 2])
                running += 2
                offsets_out.append(running)
                types_out.append(3)
        elif keyword == "POLYGONS":
            vtk_type = 5 if k == 3 else 9 if k == 4 else 7
            conn_out.append(entry)
            running += k
            offsets_out.append(running)
            types_out.append(vtk_type)
        elif keyword == "TRIANGLE_STRIPS":
            for idx in range(max(k - 2, 0)):
                tri = (
                    entry[idx : idx + 3]
                    if idx % 2 == 0
                    else np.asarray(
                        [entry[idx + 1], entry[idx], entry[idx + 2]], dtype=np.int64
                    )
                )
                conn_out.append(tri)
                running += 3
                offsets_out.append(running)
                types_out.append(5)
    return running


def _parse_legacy_header(data: bytes, /) -> tuple[_LegacyVtkCursor, str]:
    pos = 0
    lines: list[str] = []
    for _ in range(3):
        newline = data.find(b"\n", pos)
        if newline == -1:
            raise ValueError("Truncated VTK legacy header.")
        lines.append(data[pos:newline].decode("ascii", errors="replace").strip())
        pos = newline + 1
    if not lines[0].lower().startswith("# vtk datafile version"):
        raise ValueError("File does not start with VTK legacy header.")
    mode = lines[2].upper()
    if mode not in ("ASCII", "BINARY"):
        raise ValueError(f"Unsupported VTK legacy encoding mode {lines[2]!r}.")
    cursor = _LegacyVtkCursor(data, pos, binary=(mode == "BINARY"))
    dataset_line = cursor.next_line()
    if dataset_line is None or not dataset_line.upper().startswith("DATASET"):
        raise ValueError("VTK legacy file is missing DATASET declaration.")
    dataset = dataset_line.split()[1].upper()
    if dataset not in ("UNSTRUCTURED_GRID", "POLYDATA"):
        raise ValueError(f"Unsupported VTK legacy dataset {dataset!r}.")
    return cursor, dataset


def _dispatch_legacy_attribute(
    cursor: _LegacyVtkCursor,
    parts: list[str],
    section: str | None,
    section_count: int,
    point_data: dict[str, np.ndarray],
    cell_data_flat: dict[str, np.ndarray],
    field_data: dict[str, np.ndarray],
    /,
) -> None:
    keyword = parts[0].upper()
    if section is None and keyword == "FIELD":
        _read_legacy_field_section(cursor, int(parts[2]), field_data)
        return
    if section == "point":
        if not _read_legacy_attribute_item(cursor, parts, section_count, point_data):
            raise ValueError(f"Unsupported VTK legacy POINT_DATA token {keyword!r}.")
        return
    if section == "cell":
        if not _read_legacy_attribute_item(cursor, parts, section_count, cell_data_flat):
            raise ValueError(f"Unsupported VTK legacy CELL_DATA token {keyword!r}.")
        return
    if keyword in ("METADATA", "INFORMATION", "NAME", "DATA"):
        return
    raise ValueError(f"Unsupported VTK legacy section {keyword!r}.")


def decode_vtk_bytes(data: bytes, /) -> NativeMeshData:
    """Decode VTK Legacy (`.vtk`) ASCII or BINARY bytes into `NativeMeshData`."""

    cursor, dataset = _parse_legacy_header(data)
    points = np.zeros((0, 3), dtype=np.float64)
    raw_conn = np.zeros((0,), dtype=np.int64)
    raw_offsets = np.zeros((0,), dtype=np.int64)
    raw_types = np.zeros((0,), dtype=np.int64)
    poly_conn: list[np.ndarray] = []
    poly_offsets: list[int] = []
    poly_types: list[int] = []
    poly_running = 0
    point_data: dict[str, np.ndarray] = {}
    cell_data_flat: dict[str, np.ndarray] = {}
    field_data: dict[str, np.ndarray] = {}
    section: str | None = None
    section_count = 0

    while (line := cursor.next_line()) is not None:
        parts = line.split()
        keyword = parts[0].upper()
        if keyword == "POINTS":
            n_points = int(parts[1])
            points = cursor.read_values(n_points * 3, parts[2]).reshape((n_points, 3))
            section = None
        elif keyword == "CELLS":
            raw_conn, raw_offsets = _read_legacy_cell_list(
                cursor, int(parts[1]), int(parts[2])
            )
            section = None
        elif keyword == "CELL_TYPES":
            raw_types = cursor.read_values(int(parts[1]), "int").astype(
                np.int64, copy=False
            )
            section = None
        elif keyword in ("VERTICES", "LINES", "POLYGONS", "TRIANGLE_STRIPS"):
            c_part, o_part = _read_legacy_cell_list(cursor, int(parts[1]), int(parts[2]))
            poly_running = _append_polydata_section(
                keyword, c_part, o_part, poly_conn, poly_offsets, poly_types, poly_running
            )
            section = None
        elif keyword == "POINT_DATA":
            section, section_count = "point", int(parts[1])
        elif keyword == "CELL_DATA":
            section, section_count = "cell", int(parts[1])
        else:
            _dispatch_legacy_attribute(
                cursor,
                parts,
                section,
                section_count,
                point_data,
                cell_data_flat,
                field_data,
            )

    if dataset == "POLYDATA":
        raw_conn = (
            np.concatenate(poly_conn) if poly_conn else np.zeros((0,), dtype=np.int64)
        )
        raw_offsets = np.asarray(poly_offsets, dtype=np.int64)
        raw_types = np.asarray(poly_types, dtype=np.int64)
    blocks, spans = _decode_legacy_unstructured_cells(raw_conn, raw_offsets, raw_types)
    cell_data = {
        name: tuple(values[start:stop] for start, stop in spans)
        for name, values in cell_data_flat.items()
    }
    return NativeMeshData(
        points=points,
        cells=blocks,
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
    )


def _encode_legacy_values(array: np.ndarray, *, binary: bool) -> bytes:
    prepared = _prepare_numeric_array(array)
    if binary:
        return (
            prepared.astype(prepared.dtype.newbyteorder(">"), copy=False).tobytes()
            + b"\n"
        )
    flat = prepared.reshape((-1,))
    io_code = _NP_TO_IO_DTYPE.get(prepared.dtype.name)
    if io_code is not None:
        native_bytes = _native_codecs.vtk_format_ascii_array(flat, io_code)
        if native_bytes is not None:
            return native_bytes if native_bytes.endswith(b"\n") else native_bytes + b"\n"
    if prepared.dtype.kind == "f":
        return (" ".join(f"{float(v):.17g}" for v in flat) + "\n").encode("ascii")
    return (" ".join(str(int(v)) for v in flat) + "\n").encode("ascii")


def _legacy_dtype_name(array: np.ndarray, /) -> str:
    prepared = _prepare_numeric_array(array)
    name = _NUMPY_TO_LEGACY.get(prepared.dtype.name)
    if name is None:
        raise ValueError(f"Unsupported VTK legacy array dtype {prepared.dtype.name!r}.")
    return name


def _encode_legacy_attributes(
    arrays: Mapping[str, np.ndarray], *, binary: bool
) -> list[bytes]:
    out: list[bytes] = []
    field_items: list[tuple[str, np.ndarray]] = []
    tensor_items: list[tuple[str, np.ndarray]] = []
    for name, value in arrays.items():
        prepared = _prepare_numeric_array(value)
        if prepared.ndim == 3 and prepared.shape[1:] == (3, 3):
            tensor_items.append((name, prepared))
        else:
            field_items.append((name, prepared))
    if field_items:
        out.append(f"FIELD FieldData {len(field_items)}\n".encode("ascii"))
        for name, arr in field_items:
            n_tuples = arr.shape[0]
            n_comp = 1 if arr.ndim == 1 else int(np.prod(arr.shape[1:]))
            dtype_name = _legacy_dtype_name(arr)
            out.append(f"{name} {n_comp} {n_tuples} {dtype_name}\n".encode("ascii"))
            out.append(_encode_legacy_values(arr, binary=binary))
    for name, arr in tensor_items:
        dtype_name = _legacy_dtype_name(arr)
        out.append(f"TENSORS {name} {dtype_name}\n".encode("ascii"))
        out.append(_encode_legacy_values(arr, binary=binary))
    return out


def encode_vtk_bytes(mesh: NativeMeshData, /, *, binary: bool = True) -> bytes:
    """Encode `NativeMeshData` into VTK Legacy 4.2 (`.vtk`) bytes."""

    points = _points_3d(mesh.points)
    chunks: list[bytes] = [
        b"# vtk DataFile Version 4.2\n",
        b"phydrax native vtk\n",
        b"BINARY\n" if binary else b"ASCII\n",
        b"DATASET UNSTRUCTURED_GRID\n",
    ]
    if mesh.field_data:
        chunks.append(f"FIELD FieldData {len(mesh.field_data)}\n".encode("ascii"))
        for name, arr in mesh.field_data.items():
            prepared = _prepare_numeric_array(arr)
            n_tuples = prepared.shape[0] if prepared.ndim >= 1 else 1
            n_comp = 1 if prepared.ndim <= 1 else int(np.prod(prepared.shape[1:]))
            dtype_name = _legacy_dtype_name(prepared)
            chunks.append(f"{name} {n_comp} {n_tuples} {dtype_name}\n".encode("ascii"))
            chunks.append(_encode_legacy_values(prepared, binary=binary))

    pts_dtype = _legacy_dtype_name(points)
    chunks.append(f"POINTS {points.shape[0]} {pts_dtype}\n".encode("ascii"))
    chunks.append(_encode_legacy_values(points, binary=binary))

    cell_records: list[np.ndarray] = []
    cell_type_parts: list[np.ndarray] = []
    n_cells = 0
    for block in mesh.cells:
        vtk_type = _vtk_type_for_cell(block.cell_type)
        vertices_or_mat, face_streams = _extract_block_connectivity(block)
        if face_streams is not None:
            entries: list[np.ndarray] = face_streams
        elif isinstance(vertices_or_mat, np.ndarray):
            block_cells, arity = vertices_or_mat.shape
            if block_cells:
                records = np.empty((block_cells, arity + 1), dtype=np.int32)
                records[:, 0] = arity
                records[:, 1:] = vertices_or_mat
                cell_records.append(records.reshape(-1))
                cell_type_parts.append(np.full((block_cells,), vtk_type, dtype=np.int32))
                n_cells += block_cells
            continue
        else:
            entries = vertices_or_mat
        for entry in entries:
            record = np.empty((entry.size + 1,), dtype=np.int32)
            record[0] = entry.size
            record[1:] = entry.astype(np.int32, copy=False)
            cell_records.append(record)
        if entries:
            cell_type_parts.append(np.full((len(entries),), vtk_type, dtype=np.int32))
            n_cells += len(entries)
    flat_cells = (
        np.concatenate(cell_records) if cell_records else np.zeros((0,), dtype=np.int32)
    )
    chunks.append(f"CELLS {n_cells} {flat_cells.size}\n".encode("ascii"))
    chunks.append(_encode_legacy_values(flat_cells, binary=binary))
    types_arr = (
        np.concatenate(cell_type_parts)
        if cell_type_parts
        else np.zeros((0,), dtype=np.int32)
    )
    chunks.append(f"CELL_TYPES {n_cells}\n".encode("ascii"))
    chunks.append(_encode_legacy_values(types_arr, binary=binary))

    if mesh.point_data:
        chunks.append(f"POINT_DATA {points.shape[0]}\n".encode("ascii"))
        chunks.extend(_encode_legacy_attributes(mesh.point_data, binary=binary))
    if mesh.cell_data:
        flat_cell_data = {
            name: np.concatenate(block_arrays, axis=0)
            for name, block_arrays in mesh.cell_data.items()
            if block_arrays
        }
        if flat_cell_data:
            chunks.append(f"CELL_DATA {n_cells}\n".encode("ascii"))
            chunks.extend(_encode_legacy_attributes(flat_cell_data, binary=binary))
    return b"".join(chunks)


__all__ = [
    "CELL_TO_VTK_TYPE",
    "VTK_TYPE_TO_CELL",
    "decode_vtk_bytes",
    "decode_vtu_bytes",
    "encode_vtk_bytes",
    "encode_vtu_bytes",
]
