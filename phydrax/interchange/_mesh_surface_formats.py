#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Zero-dependency native STL, OBJ, OFF, and PLY surface mesh codecs."""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from .._meshcore import _codecs as _native_codecs
from ._mesh_table import NativeCellBlock, NativeMeshData


_SURF_CELL_KIND_NAMES: Mapping[int, str] = MappingProxyType(
    {
        int(_native_codecs.SurfaceCellKind.VERTEX): "vertex",
        int(_native_codecs.SurfaceCellKind.LINE): "line",
        int(_native_codecs.SurfaceCellKind.TRIANGLE): "triangle",
        int(_native_codecs.SurfaceCellKind.QUAD): "quad",
        int(_native_codecs.SurfaceCellKind.POLYGON): "polygon",
    }
)

_PLY_TO_IO_DTYPE: Mapping[str, _native_codecs.MeshIoDType] = MappingProxyType(
    {
        "char": _native_codecs.MeshIoDType.INT8,
        "int8": _native_codecs.MeshIoDType.INT8,
        "uchar": _native_codecs.MeshIoDType.UINT8,
        "uint8": _native_codecs.MeshIoDType.UINT8,
        "short": _native_codecs.MeshIoDType.INT16,
        "int16": _native_codecs.MeshIoDType.INT16,
        "ushort": _native_codecs.MeshIoDType.UINT16,
        "uint16": _native_codecs.MeshIoDType.UINT16,
        "int": _native_codecs.MeshIoDType.INT32,
        "int32": _native_codecs.MeshIoDType.INT32,
        "uint": _native_codecs.MeshIoDType.UINT32,
        "uint32": _native_codecs.MeshIoDType.UINT32,
        "float": _native_codecs.MeshIoDType.FLOAT32,
        "float32": _native_codecs.MeshIoDType.FLOAT32,
        "double": _native_codecs.MeshIoDType.FLOAT64,
        "float64": _native_codecs.MeshIoDType.FLOAT64,
    }
)


def _blocks_from_native_surface(
    native: _native_codecs.NativeSurfaceIoResult, /
) -> tuple[tuple[NativeCellBlock, ...], tuple[tuple[int, int], ...]]:
    blocks: list[NativeCellBlock] = []
    spans: list[tuple[int, int]] = []
    for row in native.blocks:
        kind = _SURF_CELL_KIND_NAMES[int(row["cell_kind"])]
        width = int(row["width"])
        count = int(row["cell_count"])
        idx_off = int(row["index_offset"])
        gstart = int(row["global_cell_start"])
        mat = native.cell_indices[idx_off : idx_off + count * width].reshape(
            (count, width)
        )
        blocks.append(NativeCellBlock(kind, mat.copy()))
        spans.append((gstart, gstart + count))
    return tuple(blocks), tuple(spans)


_BINARY_STL_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)

_PLY_TO_NUMPY: Mapping[str, np.dtype[Any]] = MappingProxyType(
    {
        "char": np.dtype(np.int8),
        "int8": np.dtype(np.int8),
        "uchar": np.dtype(np.uint8),
        "uint8": np.dtype(np.uint8),
        "short": np.dtype(np.int16),
        "int16": np.dtype(np.int16),
        "ushort": np.dtype(np.uint16),
        "uint16": np.dtype(np.uint16),
        "int": np.dtype(np.int32),
        "int32": np.dtype(np.int32),
        "uint": np.dtype(np.uint32),
        "uint32": np.dtype(np.uint32),
        "float": np.dtype(np.float32),
        "float32": np.dtype(np.float32),
        "double": np.dtype(np.float64),
        "float64": np.dtype(np.float64),
    }
)
_NUMPY_TO_PLY: Mapping[str, str] = MappingProxyType(
    {
        "int8": "char",
        "uint8": "uchar",
        "int16": "short",
        "uint16": "ushort",
        "int32": "int",
        "uint32": "uint",
        "float32": "float",
        "float64": "double",
    }
)


def _points_3d(points: np.ndarray, /) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("Surface mesh coordinates must have shape (n, 2) or (n, 3).")
    if points.shape[1] == 3:
        return np.ascontiguousarray(points)
    padded = np.zeros((points.shape[0], 3), dtype=points.dtype)
    padded[:, :2] = points
    return padded


def _polygon_cell_type(vertex_count: int, /) -> str:
    if vertex_count == 3:
        return "triangle"
    if vertex_count == 4:
        return "quad"
    return "polygon"


def _group_polygon_faces(
    faces: Sequence[Sequence[int]], /
) -> tuple[tuple[NativeCellBlock, ...], tuple[tuple[int, int], ...]]:
    if not faces:
        return (), ()
    blocks: list[NativeCellBlock] = []
    spans: list[tuple[int, int]] = []
    index = 0
    total = len(faces)
    while index < total:
        width = len(faces[index])
        cell_type = _polygon_cell_type(width)
        end = index + 1
        while end < total and len(faces[end]) == width:
            end += 1
        matrix = np.asarray(faces[index:end], dtype=np.int64)
        blocks.append(NativeCellBlock(cell_type, matrix))
        spans.append((index, end))
        index = end
    return tuple(blocks), tuple(spans)


def _extract_polygon_rows(cells: Sequence[NativeCellBlock], /) -> list[list[int]]:
    rows: list[list[int]] = []
    for block in cells:
        if block.cell_type not in ("triangle", "quad", "polygon"):
            raise ValueError(
                f"Surface format does not support cell type {block.cell_type!r}."
            )
        if block.offsets is not None:
            start = 0
            for end_val in block.offsets:
                stop = int(end_val)
                rows.append([int(v) for v in block.data[start:stop]])
                start = stop
        else:
            for row in block.data:
                rows.append([int(v) for v in row])
    return rows


# ---------------------------------------------------------------------------
# STL Codec (ASCII and Binary)
# ---------------------------------------------------------------------------


def _is_binary_stl(data: bytes, /) -> bool:
    if len(data) < 84:
        return False
    tri_count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * tri_count:
        return False
    head = data[:1024].lstrip().lower()
    tail = data[-1024:].lower()
    if head.startswith(b"solid") and b"facet" in head and b"endsolid" in tail:
        return False
    return True


def _deduplicate_triangle_soup(
    raw_vertices: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    if raw_vertices.shape[0] == 0:
        return np.zeros((0, 3), dtype=raw_vertices.dtype), np.zeros(
            (0, 3), dtype=np.int64
        )
    unique_pts, first_indices, inverse = np.unique(
        raw_vertices, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first_indices, kind="stable")
    inv_order = np.empty(order.shape[0], dtype=np.int64)
    inv_order[order] = np.arange(order.shape[0], dtype=np.int64)
    ordered_pts = np.ascontiguousarray(unique_pts[order])
    triangles = inv_order[inverse].reshape((-1, 3))
    return ordered_pts, triangles


def _decode_binary_stl(data: bytes, /) -> NativeMeshData:
    header = data[:80].split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
    tri_count = struct.unpack_from("<I", data, 80)[0]
    records = np.frombuffer(data, dtype=_BINARY_STL_DTYPE, count=tri_count, offset=84)
    raw_tris = np.stack((records["v0"], records["v1"], records["v2"]), axis=1)
    native = _native_codecs.stl_deduplicate_f32(raw_tris)
    if native is not None:
        if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
            raise ValueError(native.error_message or "Malformed binary STL payload.")
        blocks, _ = _blocks_from_native_surface(native)
        points = native.points
    else:
        raw_verts = raw_tris.reshape((tri_count * 3, 3))
        points, triangles = _deduplicate_triangle_soup(raw_verts)
        blocks = (NativeCellBlock("triangle", triangles),) if triangles.shape[0] else ()
    info: dict[str, Any] = {"stl_binary": True}
    if header:
        info["header"] = header
    return NativeMeshData(points=points, cells=blocks, info=info)


def _decode_ascii_stl(data: bytes, /) -> NativeMeshData:
    native = _native_codecs.stl_decode_ascii(data)
    if native is not None:
        if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
            raise ValueError(native.error_message or "Malformed ASCII STL payload.")
        blocks, _ = _blocks_from_native_surface(native)
        info_native: dict[str, Any] = {"stl_binary": False}
        if native.solid_name:
            info_native["solid_name"] = native.solid_name
        return NativeMeshData(points=native.points, cells=blocks, info=info_native)

    text = data.decode("utf-8", errors="strict")
    vertices: list[tuple[float, float, float]] = []
    solid_name = ""
    in_facet = False
    facet_verts = 0
    saw_solid = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("solid"):
            saw_solid = True
            solid_name = line[5:].strip()
        elif lower.startswith("facet"):
            in_facet = True
            facet_verts = 0
        elif lower.startswith("vertex"):
            if not in_facet:
                raise ValueError("STL vertex appeared outside facet block.")
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed ASCII STL vertex line {line!r}.")
            coords = (float(parts[1]), float(parts[2]), float(parts[3]))
            if not all(np.isfinite(coords)):
                raise ValueError("ASCII STL contains non-finite vertex coordinates.")
            vertices.append(coords)
            facet_verts += 1
        elif lower.startswith("endfacet"):
            if not in_facet or facet_verts != 3:
                raise ValueError("ASCII STL facet must contain exactly 3 vertices.")
            in_facet = False
    if not saw_solid or in_facet:
        raise ValueError("Malformed ASCII STL payload.")
    raw_verts = np.asarray(vertices, dtype=np.float64).reshape((-1, 3))
    points, triangles = _deduplicate_triangle_soup(raw_verts)
    blocks = (NativeCellBlock("triangle", triangles),) if triangles.shape[0] else ()
    info: dict[str, Any] = {"stl_binary": False}
    if solid_name:
        info["solid_name"] = solid_name
    return NativeMeshData(points=points, cells=blocks, info=info)


def decode_stl_bytes(data: bytes, /) -> NativeMeshData:
    """Decode ASCII or binary STL bytes into `NativeMeshData`."""

    if _is_binary_stl(data):
        return _decode_binary_stl(data)
    return _decode_ascii_stl(data)


def _triangle_normals(points: np.ndarray, triangles: np.ndarray, /) -> np.ndarray:
    if triangles.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v0 = points[triangles[:, 0]].astype(np.float64, copy=False)
    v1 = points[triangles[:, 1]].astype(np.float64, copy=False)
    v2 = points[triangles[:, 2]].astype(np.float64, copy=False)
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.where(norms > 0.0, cross / safe, 0.0)


def encode_stl_bytes(mesh: NativeMeshData, /, *, binary: bool = False) -> bytes:
    """Encode triangle `NativeMeshData` into ASCII (default) or binary STL bytes."""

    points = _points_3d(mesh.points)
    tri_blocks: list[np.ndarray] = []
    for block in mesh.cells:
        if block.cell_type != "triangle":
            raise ValueError("STL format supports only triangle cells.")
        tri_blocks.append(block.data)
    triangles = (
        np.concatenate(tri_blocks, axis=0)
        if tri_blocks
        else np.zeros((0, 3), dtype=np.int64)
    )
    if binary:
        normals = _triangle_normals(points, triangles)
        header = b"phydrax native binary stl".ljust(80, b"\x00")[:80]
        count = struct.pack("<I", triangles.shape[0])
        records = np.zeros((triangles.shape[0],), dtype=_BINARY_STL_DTYPE)
        if triangles.shape[0]:
            pts32 = points.astype(np.float32, copy=False)
            records["normal"] = normals.astype(np.float32, copy=False)
            records["v0"] = pts32[triangles[:, 0]]
            records["v1"] = pts32[triangles[:, 1]]
            records["v2"] = pts32[triangles[:, 2]]
        return header + count + records.tobytes()
    native_ascii = _native_codecs.stl_encode_ascii(points, triangles)
    if native_ascii is not None:
        return native_ascii
    normals = _triangle_normals(points, triangles)
    lines = ["solid phydrax"]
    pts64 = points.astype(np.float64, copy=False)
    for idx, tri in enumerate(triangles):
        nx, ny, nz = normals[idx]
        lines.append(f"  facet normal {nx:.17g} {ny:.17g} {nz:.17g}")
        lines.append("    outer loop")
        for vid in tri:
            x, y, z = pts64[int(vid)]
            lines.append(f"      vertex {x:.17g} {y:.17g} {z:.17g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid phydrax")
    return ("\n".join(lines) + "\n").encode("ascii")


# ---------------------------------------------------------------------------
# Wavefront OBJ Codec
# ---------------------------------------------------------------------------


def _resolve_obj_index(token: str, vertex_count: int, /) -> int:
    head = token.split("/", 1)[0]
    raw = int(head)
    if raw == 0:
        raise ValueError("Wavefront OBJ vertex index 0 is invalid.")
    resolved = raw - 1 if raw > 0 else vertex_count + raw
    if resolved < 0 or resolved >= vertex_count:
        raise ValueError(f"Wavefront OBJ vertex index {raw} is out of range.")
    return resolved


def _iter_obj_lines(text: str, /) -> list[str]:
    merged: list[str] = []
    buffer = ""
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.endswith("\\"):
            buffer = f"{buffer} {stripped[:-1]}".strip()
            continue
        merged.append(f"{buffer} {stripped}".strip() if buffer else stripped)
        buffer = ""
    if buffer:
        merged.append(buffer)
    return merged


def _group_obj_cells(
    cells_raw: Sequence[tuple[str, list[int], tuple[str, ...]]], /
) -> tuple[tuple[NativeCellBlock, ...], dict[str, tuple[np.ndarray, ...]]]:
    blocks: list[NativeCellBlock] = []
    group_hits: dict[str, list[list[int]]] = {}
    index = 0
    while index < len(cells_raw):
        cell_type, first_row, _ = cells_raw[index]
        width = len(first_row)
        end = index + 1
        while (
            end < len(cells_raw)
            and cells_raw[end][0] == cell_type
            and len(cells_raw[end][1]) == width
        ):
            end += 1
        block_idx = len(blocks)
        for hits in group_hits.values():
            hits.append([])
        matrix = np.asarray([cells_raw[i][1] for i in range(index, end)], dtype=np.int64)
        blocks.append(NativeCellBlock(cell_type, matrix))
        for local_idx, raw_idx in enumerate(range(index, end)):
            for grp in cells_raw[raw_idx][2]:
                if grp not in group_hits:
                    group_hits[grp] = [[] for _ in range(block_idx + 1)]
                group_hits[grp][block_idx].append(local_idx)
        index = end
    cell_sets = {
        grp: tuple(np.asarray(items, dtype=np.int64) for items in per_block)
        for grp, per_block in group_hits.items()
    }
    return tuple(blocks), cell_sets


def decode_obj_bytes(data: bytes, /) -> NativeMeshData:
    """Decode Wavefront OBJ bytes into `NativeMeshData`."""

    native = _native_codecs.obj_decode(data)
    if native is not None:
        if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
            raise ValueError(native.error_message or "Malformed Wavefront OBJ payload.")
        blocks, _ = _blocks_from_native_surface(native)
        n_blocks = len(blocks)
        cell_sets_native: dict[str, tuple[np.ndarray, ...]] = {}
        for grp_name, entries in native.groups:
            per_block: list[list[int]] = [[] for _ in range(n_blocks)]
            for b_idx, l_idx in entries.tolist():
                per_block[b_idx].append(l_idx)
            cell_sets_native[grp_name] = tuple(
                np.asarray(items, dtype=np.int64) for items in per_block
            )
        return NativeMeshData(
            points=native.points, cells=blocks, cell_sets=cell_sets_native
        )

    text = data.decode("utf-8", errors="strict")
    vertices: list[tuple[float, float, float]] = []
    cells_raw: list[tuple[str, list[int], tuple[str, ...]]] = []
    active_groups: tuple[str, ...] = ()

    for line in _iter_obj_lines(text):
        parts = line.split()
        tag = parts[0]
        if tag == "v":
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex line {line!r}.")
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag in ("g", "o"):
            active_groups = tuple(parts[1:]) if len(parts) > 1 else ()
        elif tag == "f":
            if len(parts) < 4:
                raise ValueError(f"OBJ face requires at least 3 vertices: {line!r}.")
            indices = [_resolve_obj_index(tok, len(vertices)) for tok in parts[1:]]
            cells_raw.append((_polygon_cell_type(len(indices)), indices, active_groups))
        elif tag == "l":
            indices = [_resolve_obj_index(tok, len(vertices)) for tok in parts[1:]]
            for idx in range(len(indices) - 1):
                cells_raw.append(
                    ("line", [indices[idx], indices[idx + 1]], active_groups)
                )
        elif tag == "p":
            for tok in parts[1:]:
                cells_raw.append(
                    ("vertex", [_resolve_obj_index(tok, len(vertices))], active_groups)
                )

    points = (
        np.asarray(vertices, dtype=np.float64)
        if vertices
        else np.zeros((0, 3), dtype=np.float64)
    )
    blocks, cell_sets = _group_obj_cells(cells_raw)
    return NativeMeshData(points=points, cells=blocks, cell_sets=cell_sets)


def _obj_group_lookup(mesh: NativeMeshData, /) -> dict[tuple[int, int], list[str]]:
    lookup: dict[tuple[int, int], list[str]] = {}
    for group_name, per_block in mesh.cell_sets.items():
        for block_idx, indices in enumerate(per_block):
            for cell_idx in indices:
                lookup.setdefault((block_idx, int(cell_idx)), []).append(group_name)
    return lookup


def encode_obj_bytes(mesh: NativeMeshData, /) -> bytes:
    """Encode `NativeMeshData` into Wavefront OBJ bytes."""

    points = _points_3d(mesh.points).astype(np.float64, copy=False)
    group_lookup = _obj_group_lookup(mesh)
    if _native_codecs.mesh_io_available("phx_mc_obj_encode"):
        prefixes: list[int] = []
        offsets: list[int] = [0]
        verts_flat: list[int] = []
        g_cell_idx: list[int] = []
        g_lines: list[bytes] = []
        cur_grp: tuple[str, ...] = ()
        for block_idx, block in enumerate(mesh.cells):
            if block.cell_type in ("triangle", "quad", "polygon"):
                p_code = 0
                rows = _extract_polygon_rows((block,))
            elif block.cell_type == "line":
                p_code = 1
                rows = [[int(v) for v in row] for row in block.data]
            elif block.cell_type == "vertex":
                p_code = 2
                rows = [[int(v) for v in row] for row in block.data]
            else:
                raise ValueError(
                    f"Wavefront OBJ does not support cell type {block.cell_type!r}."
                )
            for cell_idx, row in enumerate(rows):
                desired = tuple(group_lookup.get((block_idx, cell_idx), ()))
                if desired != cur_grp:
                    if desired:
                        g_cell_idx.append(len(prefixes))
                        g_lines.append(" ".join(desired).encode("utf-8"))
                    cur_grp = desired
                prefixes.append(p_code)
                verts_flat.extend(row)
                offsets.append(len(verts_flat))
        native_obj = _native_codecs.obj_encode(
            points,
            np.asarray(prefixes, dtype=np.int32),
            np.asarray(offsets, dtype=np.int64),
            np.asarray(verts_flat, dtype=np.int64),
            np.asarray(g_cell_idx, dtype=np.int64),
            g_lines,
        )
        if native_obj is not None:
            return native_obj

    lines = ["# phydrax native obj"]
    for x, y, z in points:
        lines.append(f"v {x:.17g} {y:.17g} {z:.17g}")
    current_group: tuple[str, ...] = ()
    for block_idx, block in enumerate(mesh.cells):
        if block.cell_type in ("triangle", "quad", "polygon"):
            prefix = "f"
        elif block.cell_type == "line":
            prefix = "l"
        elif block.cell_type == "vertex":
            prefix = "p"
        else:
            raise ValueError(
                f"Wavefront OBJ does not support cell type {block.cell_type!r}."
            )
        rows = (
            _extract_polygon_rows((block,))
            if prefix == "f"
            else [[int(v) for v in row] for row in block.data]
        )
        for cell_idx, row in enumerate(rows):
            desired = tuple(group_lookup.get((block_idx, cell_idx), ()))
            if desired != current_group:
                if desired:
                    lines.append("g " + " ".join(desired))
                current_group = desired
            tokens = " ".join(str(v + 1) for v in row)
            lines.append(f"{prefix} {tokens}")
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Geomview OFF Codec
# ---------------------------------------------------------------------------


def decode_off_bytes(data: bytes, /) -> NativeMeshData:
    """Decode Geomview OFF bytes into `NativeMeshData`."""

    native = _native_codecs.off_decode(data)
    if native is not None:
        if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
            raise ValueError(native.error_message or "Malformed Geomview OFF payload.")
        blocks, _ = _blocks_from_native_surface(native)
        return NativeMeshData(points=native.points, cells=blocks)

    lines = [
        line.split("#", 1)[0].strip()
        for line in data.decode("utf-8", errors="strict").splitlines()
    ]
    non_empty = [line for line in lines if line]
    if not non_empty:
        raise ValueError("Empty OFF payload.")
    header_parts = non_empty[0].split()
    header_tag = header_parts[0].upper()
    if not header_tag.endswith("OFF"):
        raise ValueError(f"Invalid OFF header {header_parts[0]!r}.")
    cursor = 1
    if len(header_parts) >= 4:
        n_verts, n_faces = int(header_parts[1]), int(header_parts[2])
    else:
        if cursor >= len(non_empty):
            raise ValueError("Truncated OFF count line.")
        counts = non_empty[cursor].split()
        cursor += 1
        if len(counts) < 2:
            raise ValueError("Malformed OFF vertex/face count line.")
        n_verts, n_faces = int(counts[0]), int(counts[1])
    if cursor + n_verts + n_faces > len(non_empty):
        raise ValueError("Truncated OFF vertex or face records.")
    vertices: list[tuple[float, float, float]] = []
    for line in non_empty[cursor : cursor + n_verts]:
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Malformed OFF vertex record {line!r}.")
        vertices.append((float(parts[0]), float(parts[1]), float(parts[2])))
    cursor += n_verts
    faces: list[list[int]] = []
    for line in non_empty[cursor : cursor + n_faces]:
        parts = line.split()
        k = int(parts[0])
        if k < 3 or len(parts) < 1 + k:
            raise ValueError(f"Malformed OFF face record {line!r}.")
        face = [int(tok) for tok in parts[1 : 1 + k]]
        if any(v < 0 or v >= n_verts for v in face):
            raise ValueError("OFF face contains out-of-range vertex index.")
        faces.append(face)
    points = (
        np.asarray(vertices, dtype=np.float64)
        if vertices
        else np.zeros((0, 3), dtype=np.float64)
    )
    blocks, _ = _group_polygon_faces(faces)
    return NativeMeshData(points=points, cells=blocks)


def encode_off_bytes(mesh: NativeMeshData, /) -> bytes:
    """Encode polygonal `NativeMeshData` into Geomview OFF bytes."""

    points = _points_3d(mesh.points).astype(np.float64, copy=False)
    faces = _extract_polygon_rows(mesh.cells)
    if _native_codecs.mesh_io_available("phx_mc_off_encode"):
        f_offs = np.empty((len(faces) + 1,), dtype=np.int64)
        f_offs[0] = 0
        f_verts: list[int] = []
        for idx, face in enumerate(faces):
            f_verts.extend(face)
            f_offs[idx + 1] = len(f_verts)
        native_off = _native_codecs.off_encode(
            points, f_offs, np.asarray(f_verts, dtype=np.int64)
        )
        if native_off is not None:
            return native_off

    lines = ["OFF", f"{points.shape[0]} {len(faces)} 0"]
    for x, y, z in points:
        lines.append(f"{x:.17g} {y:.17g} {z:.17g}")
    for face in faces:
        lines.append(f"{len(face)} " + " ".join(str(v) for v in face))
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Stanford PLY Codec (ASCII and Binary Little/Big Endian)
# ---------------------------------------------------------------------------


type _PlyProperty = tuple[str, str, str | None, str | None]
type _PlyElementSpec = tuple[str, int, list[_PlyProperty]]


def _parse_ply_header(data: bytes, /) -> tuple[str, list[_PlyElementSpec], int]:
    pos = 0
    length = len(data)
    header_lines: list[str] = []
    while pos < length:
        newline = data.find(b"\n", pos)
        if newline == -1:
            raise ValueError("PLY header is missing 'end_header'.")
        line = data[pos:newline].decode("ascii", errors="strict").strip()
        pos = newline + 1
        if line == "end_header":
            break
        if line and not line.startswith(("comment", "obj_info")):
            header_lines.append(line)
    else:
        raise ValueError("PLY header is missing 'end_header'.")
    if not header_lines or header_lines[0] != "ply":
        raise ValueError("PLY payload must begin with 'ply'.")
    fmt = ""
    elements: list[_PlyElementSpec] = []
    for line in header_lines[1:]:
        parts = line.split()
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            elements.append((parts[1], int(parts[2]), []))
        elif parts[0] == "property":
            if not elements:
                raise ValueError("PLY property declared before element.")
            if parts[1] == "list":
                elements[-1][2].append((parts[4], "list", parts[2], parts[3]))
            else:
                elements[-1][2].append((parts[2], "scalar", parts[1], None))
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"Unsupported PLY format {fmt!r}.")
    return fmt, elements, pos


def _ply_dtype(name: str, endian: Literal["<", ">"], /) -> np.dtype[Any]:
    base = _PLY_TO_NUMPY.get(name)
    if base is None:
        raise ValueError(f"Unsupported PLY property type {name!r}.")
    return base.newbyteorder(endian)


def _decode_ply_vertices_binary(
    data: bytes,
    pos: int,
    count: int,
    props: Sequence[_PlyProperty],
    endian: Literal["<", ">"],
    /,
) -> tuple[np.ndarray, dict[str, np.ndarray], int]:
    fields = [
        (name, _ply_dtype(stype or "", endian))
        for name, kind, stype, _ in props
        if kind == "scalar"
    ]
    if len(fields) != len(props):
        raise ValueError("PLY vertex element must contain scalar properties.")
    rec_dtype = np.dtype(fields)
    nbytes = count * rec_dtype.itemsize
    if pos + nbytes > len(data):
        raise ValueError("Truncated binary PLY vertex block.")
    records = np.frombuffer(data, dtype=rec_dtype, count=count, offset=pos)
    field_names = rec_dtype.names or ()
    coord_names = [n for n in ("x", "y", "z") if n in field_names]
    if len(coord_names) < 2:
        raise ValueError("PLY vertex element must define x and y coordinates.")
    coord_dtype = np.result_type(
        *(records[n].dtype.newbyteorder("=") for n in coord_names)
    )
    points = np.column_stack([records[n].astype(coord_dtype) for n in coord_names])
    point_data: dict[str, np.ndarray] = {}
    for name, _, _, _ in props:
        if name not in coord_names:
            native = records[name].dtype.newbyteorder("=")
            point_data[name] = records[name].astype(native, copy=True)
    return points, point_data, pos + nbytes


def _try_decode_ply_faces_native(
    data: bytes,
    pos: int,
    count: int,
    props: Sequence[_PlyProperty],
    *,
    binary: bool,
    big_endian: bool,
) -> (
    tuple[
        tuple[NativeCellBlock, ...],
        tuple[tuple[int, int], ...],
        dict[str, np.ndarray],
        int,
    ]
    | None
):
    prop_kinds: list[int] = []
    prop_t1: list[int] = []
    prop_t2: list[int] = []
    scalar_props: list[tuple[str, np.dtype[Any]]] = []
    target_list_prop = -1
    for idx, (prop_name, kind, t1, t2) in enumerate(props):
        io1 = _PLY_TO_IO_DTYPE.get(t1 or "")
        if io1 is None:
            return None
        if kind == "list":
            io2 = _PLY_TO_IO_DTYPE.get(t2 or "")
            if io2 is None:
                return None
            prop_kinds.append(1)
            prop_t1.append(int(io1))
            prop_t2.append(int(io2))
            if target_list_prop < 0 and prop_name in ("vertex_indices", "vertex_index"):
                target_list_prop = idx
        else:
            prop_kinds.append(0)
            prop_t1.append(int(io1))
            prop_t2.append(0)
            scalar_props.append((prop_name, _PLY_TO_NUMPY[t1 or "double"]))
    decoded = _native_codecs.ply_decode_faces(
        data,
        pos,
        binary=binary,
        big_endian=big_endian,
        face_count=count,
        prop_kinds=prop_kinds,
        prop_type1=prop_t1,
        prop_type2=prop_t2,
        target_list_prop=target_list_prop,
    )
    if decoded is None:
        return None
    native, next_pos = decoded
    if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
        raise ValueError(native.error_message or "Malformed PLY face element.")
    blocks, spans = _blocks_from_native_surface(native)
    scalars_out: dict[str, np.ndarray] = {}
    for col_i, (sname, dt) in enumerate(scalar_props):
        scalars_out[sname] = native.scalars[col_i].astype(dt, copy=False)
    return blocks, spans, scalars_out, next_pos


def _decode_ply_binary_elements(
    data: bytes,
    pos: int,
    elements: Sequence[_PlyElementSpec],
    endian: Literal["<", ">"],
    /,
) -> NativeMeshData:
    points = np.zeros((0, 3), dtype=np.float64)
    point_data: dict[str, np.ndarray] = {}
    faces: list[list[int]] = []
    face_scalars: dict[str, list[Any]] = {}
    native_face_blocks: list[NativeCellBlock] = []
    native_face_spans: list[tuple[int, int]] = []
    native_face_scalars: dict[str, list[np.ndarray]] = {}
    use_native_faces = False
    edges: list[list[int]] = []
    for elem_name, count, props in elements:
        if elem_name == "vertex":
            points, point_data, pos = _decode_ply_vertices_binary(
                data, pos, count, props, endian
            )
            continue
        if elem_name == "face":
            native_res = _try_decode_ply_faces_native(
                data,
                pos,
                count,
                props,
                binary=True,
                big_endian=(endian == ">"),
            )
            if native_res is not None:
                f_blocks, f_spans, f_scalars, pos = native_res
                base = sum(b.data.shape[0] for b in native_face_blocks)
                native_face_blocks.extend(f_blocks)
                native_face_spans.extend((s + base, e + base) for s, e in f_spans)
                for sname, sarr in f_scalars.items():
                    native_face_scalars.setdefault(sname, []).append(sarr)
                use_native_faces = True
                continue
            for _ in range(count):
                for prop_name, kind, t1, t2 in props:
                    if kind == "list":
                        c_dt = _ply_dtype(t1 or "", endian)
                        v_dt = _ply_dtype(t2 or "", endian)
                        k = int(np.frombuffer(data, dtype=c_dt, count=1, offset=pos)[0])
                        pos += c_dt.itemsize
                        vals = np.frombuffer(data, dtype=v_dt, count=k, offset=pos)
                        pos += k * v_dt.itemsize
                        if prop_name in ("vertex_indices", "vertex_index"):
                            faces.append([int(v) for v in vals])
                    else:
                        s_dt = _ply_dtype(t1 or "", endian)
                        val = np.frombuffer(data, dtype=s_dt, count=1, offset=pos)[0]
                        pos += s_dt.itemsize
                        face_scalars.setdefault(prop_name, []).append(val.item())
            continue
        for _ in range(count):
            row_vals: dict[str, int] = {}
            for prop_name, kind, t1, t2 in props:
                if kind == "list":
                    c_dt = _ply_dtype(t1 or "", endian)
                    v_dt = _ply_dtype(t2 or "", endian)
                    k = int(np.frombuffer(data, dtype=c_dt, count=1, offset=pos)[0])
                    pos += c_dt.itemsize + k * v_dt.itemsize
                else:
                    s_dt = _ply_dtype(t1 or "", endian)
                    val = np.frombuffer(data, dtype=s_dt, count=1, offset=pos)[0]
                    pos += s_dt.itemsize
                    if elem_name == "edge" and prop_name in ("vertex1", "vertex2"):
                        row_vals[prop_name] = int(val)
            if elem_name == "edge" and "vertex1" in row_vals and "vertex2" in row_vals:
                edges.append([row_vals["vertex1"], row_vals["vertex2"]])
    if use_native_faces and not faces:
        blocks = list(native_face_blocks)
        cell_data: dict[str, tuple[np.ndarray, ...]] = {}
        if edges:
            blocks.append(NativeCellBlock("line", np.asarray(edges, dtype=np.int64)))
        if native_face_scalars and not edges:
            for name, parts in native_face_scalars.items():
                full = np.concatenate(parts) if len(parts) > 1 else parts[0]
                cell_data[name] = tuple(
                    full[start:stop] for start, stop in native_face_spans
                )
        return NativeMeshData(
            points=points,
            cells=tuple(blocks),
            point_data=point_data,
            cell_data=cell_data,
        )
    return _assemble_ply_mesh(points, point_data, faces, face_scalars, edges, elements)


def _decode_ply_ascii_native(
    data: bytes, pos: int, elements: Sequence[_PlyElementSpec], /
) -> NativeMeshData | None:
    if not all(elem_name in ("vertex", "face") for elem_name, _, _ in elements):
        return None
    if not _native_codecs.mesh_io_available("phx_mc_ply_decode_ascii_vertices"):
        return None
    points = np.zeros((0, 3), dtype=np.float64)
    point_data: dict[str, np.ndarray] = {}
    face_blocks: list[NativeCellBlock] = []
    face_spans: list[tuple[int, int]] = []
    face_scalars: dict[str, list[np.ndarray]] = {}
    cursor = pos
    for elem_name, count, props in elements:
        if elem_name == "vertex":
            if any(kind != "scalar" for _, kind, _, _ in props):
                return None
            decoded_v = _native_codecs.ply_decode_ascii_vertices(
                data, cursor, count, len(props)
            )
            if decoded_v is None:
                return None
            table, cursor = decoded_v
            prop_pos = {name: i for i, (name, _, _, _) in enumerate(props)}
            coord_names = [n for n in ("x", "y", "z") if n in prop_pos]
            coord_dtypes = [
                _PLY_TO_NUMPY[stype or "double"]
                for name, _, stype, _ in props
                if name in coord_names
            ]
            coord_dtype = np.result_type(*coord_dtypes)
            points = np.column_stack(
                [table[:, prop_pos[n]].astype(coord_dtype) for n in coord_names]
            )
            for col_i, (name, _, stype, _) in enumerate(props):
                if name not in coord_names:
                    point_data[name] = table[:, col_i].astype(
                        _PLY_TO_NUMPY[stype or "double"]
                    )
        else:
            native_f = _try_decode_ply_faces_native(
                data, cursor, count, props, binary=False, big_endian=False
            )
            if native_f is None:
                return None
            f_blocks, f_spans, f_scalars, cursor = native_f
            base = sum(b.data.shape[0] for b in face_blocks)
            face_blocks.extend(f_blocks)
            face_spans.extend((s + base, e + base) for s, e in f_spans)
            for sname, sarr in f_scalars.items():
                face_scalars.setdefault(sname, []).append(sarr)
    cell_data: dict[str, tuple[np.ndarray, ...]] = {}
    for name, parts in face_scalars.items():
        full = np.concatenate(parts) if len(parts) > 1 else parts[0]
        cell_data[name] = tuple(full[start:stop] for start, stop in face_spans)
    return NativeMeshData(
        points=points,
        cells=tuple(face_blocks),
        point_data=point_data,
        cell_data=cell_data,
    )


def _decode_ply_ascii_elements(
    data: bytes, pos: int, elements: Sequence[_PlyElementSpec], /
) -> NativeMeshData:
    native_mesh = _decode_ply_ascii_native(data, pos, elements)
    if native_mesh is not None:
        return native_mesh

    lines = [
        line.strip()
        for line in data[pos:].decode("utf-8", errors="strict").splitlines()
        if line.strip()
    ]
    line_idx = 0
    points = np.zeros((0, 3), dtype=np.float64)
    point_data: dict[str, np.ndarray] = {}
    faces: list[list[int]] = []
    face_scalars: dict[str, list[Any]] = {}
    edges: list[list[int]] = []
    for elem_name, count, props in elements:
        if elem_name == "vertex":
            cols: dict[str, list[str]] = {name: [] for name, _, _, _ in props}
            for line in lines[line_idx : line_idx + count]:
                toks = line.split()
                for col_i, (name, _, _, _) in enumerate(props):
                    cols[name].append(toks[col_i])
            line_idx += count
            coord_names = [n for n in ("x", "y", "z") if n in cols]
            coord_dtypes = [
                _PLY_TO_NUMPY[stype or "double"]
                for name, _, stype, _ in props
                if name in coord_names
            ]
            coord_dtype = np.result_type(*coord_dtypes)
            points = np.column_stack(
                [np.asarray(cols[n], dtype=coord_dtype) for n in coord_names]
            )
            for name, _, stype, _ in props:
                if name not in coord_names:
                    point_data[name] = np.asarray(
                        cols[name], dtype=_PLY_TO_NUMPY[stype or "double"]
                    )
        elif elem_name == "face":
            for line in lines[line_idx : line_idx + count]:
                toks = line.split()
                t_idx = 0
                for prop_name, kind, t1, _ in props:
                    if kind == "list":
                        k = int(toks[t_idx])
                        t_idx += 1
                        vals = [int(v) for v in toks[t_idx : t_idx + k]]
                        t_idx += k
                        if prop_name in ("vertex_indices", "vertex_index"):
                            faces.append(vals)
                    else:
                        dt = _PLY_TO_NUMPY[t1 or "double"]
                        face_scalars.setdefault(prop_name, []).append(
                            np.asarray(toks[t_idx], dtype=dt).item()
                        )
                        t_idx += 1
            line_idx += count
        elif elem_name == "edge":
            prop_idx = {name: idx for idx, (name, _, _, _) in enumerate(props)}
            for line in lines[line_idx : line_idx + count]:
                toks = line.split()
                if "vertex1" in prop_idx and "vertex2" in prop_idx:
                    edges.append(
                        [int(toks[prop_idx["vertex1"]]), int(toks[prop_idx["vertex2"]])]
                    )
            line_idx += count
        else:
            line_idx += count
    return _assemble_ply_mesh(points, point_data, faces, face_scalars, edges, elements)


def _assemble_ply_mesh(
    points: np.ndarray,
    point_data: dict[str, np.ndarray],
    faces: list[list[int]],
    face_scalars: dict[str, list[Any]],
    edges: list[list[int]],
    elements: Sequence[_PlyElementSpec],
    /,
) -> NativeMeshData:
    blocks_list, spans = _group_polygon_faces(faces)
    blocks = list(blocks_list)
    face_prop_dtypes = {
        name: _PLY_TO_NUMPY[t1 or "double"]
        for elem_name, _, props in elements
        if elem_name == "face"
        for name, kind, t1, _ in props
        if kind == "scalar"
    }
    cell_data: dict[str, tuple[np.ndarray, ...]] = {}
    if edges:
        blocks.append(NativeCellBlock("line", np.asarray(edges, dtype=np.int64)))
    if face_scalars and not edges:
        for name, values in face_scalars.items():
            full = np.asarray(values, dtype=face_prop_dtypes.get(name, np.float64))
            cell_data[name] = tuple(full[start:stop] for start, stop in spans)
    return NativeMeshData(
        points=points,
        cells=tuple(blocks),
        point_data=point_data,
        cell_data=cell_data,
    )


def decode_ply_bytes(data: bytes, /) -> NativeMeshData:
    """Decode ASCII or binary Stanford PLY bytes into `NativeMeshData`."""

    fmt, elements, pos = _parse_ply_header(data)
    if fmt == "ascii":
        return _decode_ply_ascii_elements(data, pos, elements)
    endian: Literal["<", ">"] = "<" if fmt == "binary_little_endian" else ">"
    return _decode_ply_binary_elements(data, pos, elements, endian)


def _ply_scalar_fields(
    arrays: Mapping[str, np.ndarray], /
) -> list[tuple[str, np.ndarray, str]]:
    fields: list[tuple[str, np.ndarray, str]] = []
    for name, arr in arrays.items():
        if arr.ndim != 1:
            continue
        prepared = arr.astype(np.uint8) if arr.dtype == np.dtype(np.bool_) else arr
        ply_t = _NUMPY_TO_PLY.get(prepared.dtype.name)
        if ply_t is not None:
            fields.append((name, prepared, ply_t))
    return fields


def _encode_ply_ascii_body(
    pts_out: np.ndarray,
    faces: Sequence[Sequence[int]],
    scalar_point_fields: Sequence[tuple[str, np.ndarray, str]],
    scalar_face_fields: Sequence[tuple[str, np.ndarray, str]],
    /,
) -> bytes:
    body_lines: list[str] = []
    for idx in range(pts_out.shape[0]):
        row = [f"{float(pts_out[idx, j]):.17g}" for j in range(3)]
        for _, arr, _ in scalar_point_fields:
            val = arr[idx]
            row.append(f"{float(val):.17g}" if arr.dtype.kind == "f" else str(int(val)))
        body_lines.append(" ".join(row))
    for idx, face in enumerate(faces):
        row = [str(len(face)), *(str(v) for v in face)]
        for _, arr, _ in scalar_face_fields:
            val = arr[idx]
            row.append(f"{float(val):.17g}" if arr.dtype.kind == "f" else str(int(val)))
        body_lines.append(" ".join(row))
    return ("\n".join(body_lines) + "\n").encode("ascii") if body_lines else b""


def _encode_ply_binary_body(
    pts_out: np.ndarray,
    coord_np: type[np.float32] | type[np.float64],
    faces: Sequence[Sequence[int]],
    scalar_point_fields: Sequence[tuple[str, np.ndarray, str]],
    scalar_face_fields: Sequence[tuple[str, np.ndarray, str]],
    /,
) -> bytes:
    v_fields: list[tuple[str, np.dtype[Any]]] = [
        ("x", np.dtype(coord_np).newbyteorder("<")),
        ("y", np.dtype(coord_np).newbyteorder("<")),
        ("z", np.dtype(coord_np).newbyteorder("<")),
        *((name, arr.dtype.newbyteorder("<")) for name, arr, _ in scalar_point_fields),
    ]
    v_rec = np.empty((pts_out.shape[0],), dtype=np.dtype(v_fields))
    if pts_out.shape[0]:
        v_rec["x"] = pts_out[:, 0]
        v_rec["y"] = pts_out[:, 1]
        v_rec["z"] = pts_out[:, 2]
        for name, arr, _ in scalar_point_fields:
            v_rec[name] = arr
    chunks = [v_rec.tobytes()]
    for idx, face in enumerate(faces):
        chunks.append(struct.pack("<B", len(face)))
        chunks.append(np.asarray(face, dtype="<i4").tobytes())
        for _, arr, _ in scalar_face_fields:
            chunks.append(
                arr[idx : idx + 1].astype(arr.dtype.newbyteorder("<")).tobytes()
            )
    return b"".join(chunks)


def encode_ply_bytes(mesh: NativeMeshData, /, *, binary: bool = True) -> bytes:
    """Encode `NativeMeshData` into Stanford PLY bytes."""

    points = _points_3d(mesh.points)
    coord_ply = "float" if points.dtype == np.dtype(np.float32) else "double"
    coord_np: type[np.float32] | type[np.float64] = (
        np.float32 if coord_ply == "float" else np.float64
    )
    pts_out = points.astype(coord_np, copy=False)
    faces = _extract_polygon_rows(mesh.cells)
    scalar_point_fields = _ply_scalar_fields(mesh.point_data)
    flat_cell_arrays = (
        {
            name: np.concatenate(block_arrs, axis=0)
            for name, block_arrs in mesh.cell_data.items()
            if block_arrs
        }
        if faces
        else {}
    )
    scalar_face_fields = _ply_scalar_fields(flat_cell_arrays)

    fmt_line = "format binary_little_endian 1.0" if binary else "format ascii 1.0"
    header = [
        "ply",
        fmt_line,
        "comment phydrax native ply",
        f"element vertex {pts_out.shape[0]}",
        f"property {coord_ply} x",
        f"property {coord_ply} y",
        f"property {coord_ply} z",
        *(f"property {ply_t} {name}" for name, _, ply_t in scalar_point_fields),
    ]
    if faces:
        header.extend(
            [
                f"element face {len(faces)}",
                "property list uchar int vertex_indices",
                *(f"property {ply_t} {name}" for name, _, ply_t in scalar_face_fields),
            ]
        )
    header.append("end_header")
    header_bytes = ("\n".join(header) + "\n").encode("ascii")
    if not binary:
        return header_bytes + _encode_ply_ascii_body(
            pts_out, faces, scalar_point_fields, scalar_face_fields
        )
    return header_bytes + _encode_ply_binary_body(
        pts_out, coord_np, faces, scalar_point_fields, scalar_face_fields
    )


__all__ = [
    "decode_obj_bytes",
    "decode_off_bytes",
    "decode_ply_bytes",
    "decode_stl_bytes",
    "encode_obj_bytes",
    "encode_off_bytes",
    "encode_ply_bytes",
    "encode_stl_bytes",
]
