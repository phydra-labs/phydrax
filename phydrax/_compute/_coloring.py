#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 1 unified CSR and hypergraph coloring kernels."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import numpy.typing as npt

from ._runtime import (
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    compute_available,
    ComputeLibrary,
    ComputeStatus,
    register_signatures,
)


_COLORING_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_color_distance2_bipartite": (
        _I32,
        (_I64, _I64, _I64, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_validate_ordinary_coloring": (
        _I32,
        (_I64, _I64, _I64, _P, _P, _P, _I32, ctypes.POINTER(_I32)),
    ),
    "phx_compute_validate_symmetric_coloring": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, _I32, _I32, ctypes.POINTER(_I32)),
    ),
    "phx_compute_color_symmetric_star": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_color_hypergraph_natural": (
        _I32,
        (_I64, _I64, _P, _P, _I32, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_hex_checkerboard_parity": (
        _I32,
        (_I64, _P, _P),
    ),
    "phx_compute_color_hypergraph_degree": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_color_incremental_markers": (
        _I32,
        (
            _I64,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _I32,
            _I64,
            _I64,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_color_periodic_seams": (
        _I32,
        (_I32, _P, _P, _P, _I64, _P, _P, _P),
    ),
    "phx_compute_color_directed_pairs": (
        _I32,
        (
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I64),
        ),
    ),
}

register_signatures(_COLORING_SIGNATURES)


def _fn(library: ComputeLibrary, name: str, /) -> Any:
    """Resolve a coloring C ABI symbol, lazily binding if loaded before import."""
    functions: Any = library._functions
    existing = functions.get(name)
    if existing is not None:
        return existing
    restype, argtypes = _COLORING_SIGNATURES[name]
    function: Any = library._library[name]
    function.restype = restype
    function.argtypes = argtypes
    functions[name] = function
    return function


def coloring_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the coloring ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _fn(library, "phx_compute_color_distance2_bipartite")
    except AttributeError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


def color_distance2_bipartite(
    num_vertices: int,
    num_groups: int,
    group_indices: npt.NDArray[np.int64],
    vertex_indices: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int32], int]:
    """Greedy LDF distance-2 coloring on a bipartite group-vertex pattern."""
    library = _load_library()
    groups_c = np.ascontiguousarray(group_indices, dtype=np.int64)
    vertices_c = np.ascontiguousarray(vertex_indices, dtype=np.int64)
    out_colors = np.empty((num_vertices,), dtype=np.int32)
    out_num_colors = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_distance2_bipartite")(
            num_vertices,
            num_groups,
            groups_c.size,
            _ptr(groups_c),
            _ptr(vertices_c),
            _ptr(out_colors),
            ctypes.byref(out_num_colors),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_distance2_bipartite")
    return out_colors, out_num_colors.value


def validate_ordinary_coloring(
    num_vertices: int,
    num_groups: int,
    group_indices: npt.NDArray[np.int64],
    vertex_indices: npt.NDArray[np.int64],
    colors: npt.NDArray[np.int32],
    num_colors: int,
) -> bool:
    """Validate an ordinary distance-2 coloring in O(nnz + G + C)."""
    library = _load_library()
    groups_c = np.ascontiguousarray(group_indices, dtype=np.int64)
    vertices_c = np.ascontiguousarray(vertex_indices, dtype=np.int64)
    colors_c = np.ascontiguousarray(colors, dtype=np.int32)
    out_valid = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_validate_ordinary_coloring")(
            num_vertices,
            num_groups,
            groups_c.size,
            _ptr(groups_c),
            _ptr(vertices_c),
            _ptr(colors_c),
            num_colors,
            ctypes.byref(out_valid),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_validate_ordinary_coloring")
    return out_valid.value != 0


def validate_symmetric_coloring(
    num_vertices: int,
    rows: npt.NDArray[np.int64],
    cols: npt.NDArray[np.int64],
    colors: npt.NDArray[np.int32],
    gather_colors: npt.NDArray[np.int32],
    gather_elements: npt.NDArray[np.int32],
    num_colors: int,
    *,
    is_rev: bool,
) -> int:
    """Validate a symmetric direct/transposed coloring in O(nnz + N + C).

    Returns 0 when valid, 1 when extraction does not address an endpoint color
    at the opposite endpoint, or 2 when an unresolved seed collision exists.
    """
    library = _load_library()
    rows_c = np.ascontiguousarray(rows, dtype=np.int64)
    cols_c = np.ascontiguousarray(cols, dtype=np.int64)
    colors_c = np.ascontiguousarray(colors, dtype=np.int32)
    gcolors_c = np.ascontiguousarray(gather_colors, dtype=np.int32)
    gelems_c = np.ascontiguousarray(gather_elements, dtype=np.int32)
    out_error = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_validate_symmetric_coloring")(
            num_vertices,
            rows_c.size,
            _ptr(rows_c),
            _ptr(cols_c),
            _ptr(colors_c),
            _ptr(gcolors_c),
            _ptr(gelems_c),
            num_colors,
            1 if is_rev else 0,
            ctypes.byref(out_error),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_validate_symmetric_coloring")
    return out_error.value


def color_symmetric_star(
    num_vertices: int,
    rows: npt.NDArray[np.int64],
    cols: npt.NDArray[np.int64],
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    int,
]:
    """ColPack-style LDF symmetric star coloring with direct/transposed recovery."""
    library = _load_library()
    rows_c = np.ascontiguousarray(rows, dtype=np.int64)
    cols_c = np.ascontiguousarray(cols, dtype=np.int64)
    nnz = rows_c.size
    out_colors = np.empty((num_vertices,), dtype=np.int32)
    out_gather_colors = np.empty((nnz,), dtype=np.int32)
    out_gather_elements = np.empty((nnz,), dtype=np.int32)
    out_num_colors = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_symmetric_star")(
            num_vertices,
            nnz,
            _ptr(rows_c),
            _ptr(cols_c),
            _ptr(out_colors),
            _ptr(out_gather_colors),
            _ptr(out_gather_elements),
            ctypes.byref(out_num_colors),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_symmetric_star")
    return (
        out_colors,
        out_gather_colors,
        out_gather_elements,
        out_num_colors.value,
    )


def color_hypergraph_natural(
    num_items: int,
    num_resources: int,
    item_offsets: npt.NDArray[np.int64],
    item_resources: npt.NDArray[np.int32],
    *,
    max_colors: int = -1,
) -> tuple[npt.NDArray[np.int32], int]:
    """Natural-order first-fit hypergraph conflict coloring."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(item_offsets, dtype=np.int64)
    resources_c = np.ascontiguousarray(item_resources, dtype=np.int32)
    out_colors = np.empty((num_items,), dtype=np.int32)
    out_num_colors = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_hypergraph_natural")(
            num_items,
            num_resources,
            _ptr(offsets_c),
            _ptr(resources_c),
            max_colors,
            _ptr(out_colors),
            ctypes.byref(out_num_colors),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_hypergraph_natural")
    return out_colors, out_num_colors.value


def hex_checkerboard_parity(
    hexahedra: npt.NDArray[np.int32],
) -> npt.NDArray[np.bool_]:
    """BFS 2-coloring of face-adjacent hexahedra."""
    library = _load_library()
    hex_c = np.ascontiguousarray(hexahedra, dtype=np.int32)
    hex_count = hex_c.shape[0]
    out_u8 = np.empty((hex_count,), dtype=np.uint8)
    status = ComputeStatus(
        _fn(library, "phx_compute_hex_checkerboard_parity")(
            hex_count,
            _ptr(hex_c),
            _ptr(out_u8),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_hex_checkerboard_parity")
    return out_u8.astype(np.bool_)


def color_hypergraph_degree(
    num_items: int,
    num_resources: int,
    item_offsets: npt.NDArray[np.int64],
    item_resources: npt.NDArray[np.int32],
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int64],
    int,
]:
    """Degree-ordered hypergraph conflict coloring packed by color."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(item_offsets, dtype=np.int64)
    resources_c = np.ascontiguousarray(item_resources, dtype=np.int32)
    out_colors = np.empty((num_items,), dtype=np.int32)
    out_order = np.empty((num_items,), dtype=np.int32)
    out_offsets = np.empty((num_items + 1,), dtype=np.int64)
    out_num_colors = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_hypergraph_degree")(
            num_items,
            num_resources,
            _ptr(offsets_c),
            _ptr(resources_c),
            _ptr(out_colors),
            _ptr(out_order),
            _ptr(out_offsets),
            ctypes.byref(out_num_colors),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_hypergraph_degree")
    num_colors = out_num_colors.value
    return out_colors, out_order, out_offsets[: num_colors + 1].copy(), num_colors


def color_incremental_markers(
    slot_ids: npt.NDArray[np.int64],
    initial_colors: npt.NDArray[np.int32],
    pair_first: npt.NDArray[np.int32],
    pair_second: npt.NDArray[np.int32],
    *,
    marker_capacity: int,
    atmosphere_id: int,
    merge_keep: npt.NDArray[np.int64],
    merge_absorb: npt.NDArray[np.int64],
    exempt_first: npt.NDArray[np.int64],
    exempt_second: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int32], bool]:
    """Merge-pinned incremental conflict recoloring for multi-marker bubbles."""
    library = _load_library()
    ids_c = np.ascontiguousarray(slot_ids, dtype=np.int64)
    colors_c = np.ascontiguousarray(initial_colors, dtype=np.int32)
    p0_c = np.ascontiguousarray(pair_first, dtype=np.int32)
    p1_c = np.ascontiguousarray(pair_second, dtype=np.int32)
    mk_c = np.ascontiguousarray(merge_keep, dtype=np.int64)
    ma_c = np.ascontiguousarray(merge_absorb, dtype=np.int64)
    e0_c = np.ascontiguousarray(exempt_first, dtype=np.int64)
    e1_c = np.ascontiguousarray(exempt_second, dtype=np.int64)
    out_colors = np.empty((ids_c.size,), dtype=np.int32)
    out_feasible = _I32(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_incremental_markers")(
            ids_c.size,
            _ptr(ids_c),
            _ptr(colors_c),
            p0_c.size,
            _ptr(p0_c),
            _ptr(p1_c),
            marker_capacity,
            atmosphere_id,
            mk_c.size,
            _ptr(mk_c),
            _ptr(ma_c),
            e0_c.size,
            _ptr(e0_c),
            _ptr(e1_c),
            _ptr(out_colors),
            ctypes.byref(out_feasible),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_incremental_markers")
    return out_colors, out_feasible.value != 0


def color_periodic_seams(
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[bool, ...],
    seam_mask: npt.NDArray[np.bool_],
    diff_offsets: npt.NDArray[np.int32],
    base_colors: npt.NDArray[np.int32],
) -> npt.NDArray[np.int32]:
    """Greedy periodic seam recoloring on an N-D structured grid."""
    library = _load_library()
    shape_c = np.asarray(grid_shape, dtype=np.int64)
    periodic_c = np.asarray(periodic_axes, dtype=np.uint8)
    seam_c = np.ascontiguousarray(seam_mask, dtype=np.uint8)
    diffs_c = np.ascontiguousarray(diff_offsets, dtype=np.int32)
    base_c = np.ascontiguousarray(base_colors, dtype=np.int32)
    out_colors = np.empty(grid_shape, dtype=np.int32)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_periodic_seams")(
            len(grid_shape),
            _ptr(shape_c),
            _ptr(periodic_c),
            _ptr(seam_c),
            diffs_c.shape[0],
            _ptr(diffs_c),
            _ptr(base_c),
            _ptr(out_colors),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_periodic_seams")
    return out_colors


def color_directed_pairs(
    sources: npt.NDArray[np.int64],
    targets: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Greedy bipartite edge coloring of directed (source, target) pairs into phases."""
    library = _load_library()
    src_c = np.ascontiguousarray(sources, dtype=np.int64)
    dst_c = np.ascontiguousarray(targets, dtype=np.int64)
    n = src_c.size
    out_sources = np.empty((n,), dtype=np.int64)
    out_targets = np.empty((n,), dtype=np.int64)
    out_offsets = np.empty((n + 1,), dtype=np.int64)
    out_num_phases = _I64(0)
    out_unique_count = _I64(0)
    status = ComputeStatus(
        _fn(library, "phx_compute_color_directed_pairs")(
            n,
            _ptr(src_c),
            _ptr(dst_c),
            _ptr(out_sources),
            _ptr(out_targets),
            _ptr(out_offsets),
            ctypes.byref(out_num_phases),
            ctypes.byref(out_unique_count),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_color_directed_pairs")
    unique_count = out_unique_count.value
    num_phases = out_num_phases.value
    return (
        out_sources[:unique_count].copy(),
        out_targets[:unique_count].copy(),
        out_offsets[: num_phases + 1].copy(),
    )
