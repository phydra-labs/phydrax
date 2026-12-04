#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 3 crystallography and CSP kernels."""

from __future__ import annotations

import ctypes
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._runtime import (
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    compute_available,
    ComputeStatus,
    ComputeUnavailableError,
    register_signatures,
)


_F64 = ctypes.c_double
_U8 = ctypes.c_uint8
_U32 = ctypes.c_uint32


class _PhxCrystalGraphView(ctypes.Structure):
    """Mirror of ``struct phx_crystal_graph_view`` in ``phx_domain_cpu.h``."""

    _fields_ = (
        ("n_nodes", _I32),
        ("label_width", _I32),
        ("node_labels", _P),
        ("adj_offsets", _P),
        ("adj_neighbors", _P),
        ("adj_edge_labels", _P),
        ("n_tetrahedral", _I32),
        ("tet_centers", _P),
        ("tet_signs", _P),
        ("n_double_bonds", _I32),
        ("db_a", _P),
        ("db_b", _P),
        ("db_c", _P),
        ("db_d", _P),
        ("db_signs", _P),
    )


_CRYSTAL_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_crystal_niggli_reduce": (
        _I32,
        (
            _P,
            _F64,
            _I32,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_F64),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_U8),
            ctypes.POINTER(_U8),
        ),
    ),
    "phx_compute_crystal_enumerate_sublattices": (
        _I32,
        (_I64, _I64, _P, ctypes.POINTER(_I64)),
    ),
    "phx_compute_crystal_enumerate_bases": (
        _I32,
        (
            _P,
            _P,
            _F64,
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_U32),
        ),
    ),
    "phx_compute_crystal_match_threshold": (
        _I32,
        (
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _F64,
            ctypes.POINTER(_U8),
            ctypes.POINTER(_U8),
            _P,
            _P,
        ),
    ),
    "phx_compute_crystal_refine_colors": (
        _I32,
        (_I64, _P, _I64, _I64, _P, _P, _P, _P, _P),
    ),
    "phx_compute_crystal_correspond": (
        _I32,
        (
            ctypes.POINTER(_PhxCrystalGraphView),
            ctypes.POINTER(_PhxCrystalGraphView),
            _I32,
            _I32,
            _I32,
            _I32,
            _I64,
            _P,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I64),
        ),
    ),
    "phx_compute_crystal_kekule_match": (
        _I32,
        (_I32, _I32, _P, _P, _P, _I32, _P, _P, _I64, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_crystal_ring_through": (
        _I32,
        (_I32, _P, _P, _I32, _P, _I32, ctypes.POINTER(_I32)),
    ),
    "phx_compute_crystal_close_affine_group": (
        _I32,
        (_I32, _I64, _P, _P, _I32, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_crystal_wyckoff_stabilizer": (
        _I32,
        (_I32, _I64, _P, _P, _I64, _P, _I32, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_crystal_wyckoff_cosets": (
        _I32,
        (_I32, _I64, _P, _P, _I32, _P, _P, ctypes.POINTER(_I32)),
    ),
}

register_signatures(_CRYSTAL_SIGNATURES)


def crystal_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the crystal ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _ = library["phx_compute_crystal_niggli_reduce"]
    except ComputeUnavailableError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


def _require_real(array: Any, name: str, /) -> None:
    if np.iscomplexobj(array):
        raise TypeError(f"{name} must be real-valued, not complex.")


_CORRESPOND_INITIAL_BUDGET_BYTES = 4 * 1024 * 1024


class NativeNiggliOutput(NamedTuple):
    """Native Krivy-Gruber Niggli reduction output."""

    transform: npt.NDArray[np.int64]
    vectors: npt.NDArray[np.float64]
    metric: npt.NDArray[np.float64]
    iterations: int
    eps: float
    det: int
    conditions_satisfied: bool
    reduced: bool


class NativeEnumerateBasesOutput(NamedTuple):
    """Native unimodular integer basis enumeration output."""

    matrices: npt.NDArray[np.int64]
    residuals: npt.NDArray[np.float64]
    lattice_vectors: int
    basis_checks: int
    exhausted_mask: int


class NativeMatchThresholdOutput(NamedTuple):
    """Native periodic threshold linear assignment output."""

    feasible: bool
    unique: bool
    mapping: npt.NDArray[np.int64]
    displacement: npt.NDArray[np.float64]


class CrystalGraphBuffers(NamedTuple):
    """Host contiguous arrays for one labeled molecular graph."""

    node_labels: npt.NDArray[np.int64]
    adj_offsets: npt.NDArray[np.int32]
    adj_neighbors: npt.NDArray[np.int32]
    adj_edge_labels: npt.NDArray[np.int32]
    tet_centers: npt.NDArray[np.int32]
    tet_signs: npt.NDArray[np.int32]
    db_a: npt.NDArray[np.int32]
    db_b: npt.NDArray[np.int32]
    db_c: npt.NDArray[np.int32]
    db_d: npt.NDArray[np.int32]
    db_signs: npt.NDArray[np.int32]


class NativeCorrespondOutput(NamedTuple):
    """Native bitset stereo VF2 correspondence search output."""

    mappings: npt.NDArray[np.int32]
    status: int
    nodes_visited: int


def niggli_reduce(
    cell_vectors: npt.NDArray[np.float64],
    *,
    relative_tolerance: float,
    maximum_iterations: int,
) -> NativeNiggliOutput:
    """Run Krivy-Gruber Niggli reduction via the native CPU C ABI."""
    library = _load_library()
    _require_real(cell_vectors, "cell_vectors")
    vec_c = np.ascontiguousarray(cell_vectors, dtype=np.float64)
    if vec_c.shape != (3, 3):
        raise ValueError("cell_vectors must have shape (3, 3).")
    out_transform = np.empty((3, 3), dtype=np.int64)
    out_vectors = np.empty((3, 3), dtype=np.float64)
    out_metric = np.empty((3, 3), dtype=np.float64)
    out_iterations = _I32(0)
    out_eps = _F64(0.0)
    out_det = _I64(0)
    out_cond = _U8(0)
    out_reduced = _U8(0)
    status = ComputeStatus(
        library["phx_compute_crystal_niggli_reduce"](
            _ptr(vec_c),
            relative_tolerance,
            maximum_iterations,
            _ptr(out_transform),
            _ptr(out_vectors),
            _ptr(out_metric),
            ctypes.byref(out_iterations),
            ctypes.byref(out_eps),
            ctypes.byref(out_det),
            ctypes.byref(out_cond),
            ctypes.byref(out_reduced),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_niggli_reduce")
    return NativeNiggliOutput(
        transform=out_transform,
        vectors=out_vectors,
        metric=out_metric,
        iterations=out_iterations.value,
        eps=out_eps.value,
        det=out_det.value,
        conditions_satisfied=bool(out_cond.value),
        reduced=bool(out_reduced.value),
    )


def enumerate_sublattices(
    index: int,
    *,
    maximum_count: int,
) -> tuple[npt.NDArray[np.int64] | None, int]:
    """Enumerate column-HNF sublattices; returns ``(None, count)`` on capacity overflow."""
    library = _load_library()
    if maximum_count < 0:
        raise ValueError("maximum_count must be nonnegative.")
    # Phase 1: query exact count without allocating an unbounded maximum_count buffer.
    out_count = _I64(0)
    probe_status = ComputeStatus(
        library["phx_compute_crystal_enumerate_sublattices"](
            index,
            0,
            0,
            ctypes.byref(out_count),
        )
    )
    if probe_status not in (ComputeStatus.OK, ComputeStatus.CAPACITY_EXCEEDED):
        _raise_for_call(probe_status, "phx_compute_crystal_enumerate_sublattices")
    count = out_count.value
    if count > maximum_count:
        return None, count
    out_transforms = np.empty((count, 3, 3), dtype=np.int64)
    status = ComputeStatus(
        library["phx_compute_crystal_enumerate_sublattices"](
            index,
            count,
            _ptr(out_transforms),
            ctypes.byref(out_count),
        )
    )
    if status is ComputeStatus.CAPACITY_EXCEEDED:
        return None, out_count.value
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_enumerate_sublattices")
    return out_transforms, out_count.value


def enumerate_bases(
    left_vectors: npt.NDArray[np.float64],
    right_vectors: npt.NDArray[np.float64],
    *,
    lattice_tolerance: float,
    max_lattice_vectors: int,
    max_basis_checks: int,
    max_bases: int,
) -> NativeEnumerateBasesOutput:
    """Enumerate unimodular integer bases of ``left_vectors`` matching ``right_vectors``."""
    library = _load_library()
    _require_real(left_vectors, "left_vectors")
    _require_real(right_vectors, "right_vectors")
    left_c = np.ascontiguousarray(left_vectors, dtype=np.float64)
    right_c = np.ascontiguousarray(right_vectors, dtype=np.float64)
    if left_c.shape != (3, 3) or right_c.shape != (3, 3):
        raise ValueError("left_vectors and right_vectors must have shape (3, 3).")
    if max_bases < 1:
        raise ValueError("max_bases must be >= 1.")
    cap = min(max_bases, 4096)
    while True:
        out_matrices = np.empty((cap, 3, 3), dtype=np.int64)
        out_residuals = np.empty((cap,), dtype=np.float64)
        out_found = _I64(0)
        out_lat_vecs = _I64(0)
        out_checks = _I64(0)
        out_mask = _U32(0)
        status = ComputeStatus(
            library["phx_compute_crystal_enumerate_bases"](
                _ptr(left_c),
                _ptr(right_c),
                lattice_tolerance,
                max_lattice_vectors,
                max_basis_checks,
                cap,
                _ptr(out_matrices),
                _ptr(out_residuals),
                ctypes.byref(out_found),
                ctypes.byref(out_lat_vecs),
                ctypes.byref(out_checks),
                ctypes.byref(out_mask),
            )
        )
        if status is not ComputeStatus.OK:
            _raise_for_call(status, "phx_compute_crystal_enumerate_bases")
        if out_mask.value == 4 and cap < max_bases:
            cap = min(max_bases, cap * 2)
            continue
        found = out_found.value
        return NativeEnumerateBasesOutput(
            matrices=out_matrices[:found].copy(),
            residuals=out_residuals[:found].copy(),
            lattice_vectors=out_lat_vecs.value,
            basis_checks=out_checks.value,
            exhausted_mask=out_mask.value,
        )


def match_threshold(
    vectors: npt.NDArray[np.float64],
    left_frac: npt.NDArray[np.float64],
    left_species: npt.NDArray[np.int64],
    right_frac: npt.NDArray[np.float64],
    right_species: npt.NDArray[np.int64],
    shift: npt.NDArray[np.float64],
    *,
    threshold: float,
) -> NativeMatchThresholdOutput:
    """Solve species-preserving periodic threshold linear assignment via LAPJV."""
    library = _load_library()
    _require_real(vectors, "vectors")
    _require_real(left_frac, "left_frac")
    _require_real(right_frac, "right_frac")
    _require_real(shift, "shift")
    vec_c = np.ascontiguousarray(vectors, dtype=np.float64)
    lf_c = np.ascontiguousarray(left_frac, dtype=np.float64)
    ls_c = np.ascontiguousarray(left_species, dtype=np.int64)
    rf_c = np.ascontiguousarray(right_frac, dtype=np.float64)
    rs_c = np.ascontiguousarray(right_species, dtype=np.int64)
    sh_c = np.ascontiguousarray(shift, dtype=np.float64)
    if vec_c.shape != (3, 3):
        raise ValueError("vectors must have shape (3, 3).")
    if sh_c.shape != (3,):
        raise ValueError("shift must have shape (3,).")
    if lf_c.ndim != 2 or lf_c.shape[1] != 3:
        raise ValueError("left_frac must have shape (n_atoms, 3).")
    n_atoms = lf_c.shape[0]
    if rf_c.shape != (n_atoms, 3):
        raise ValueError(f"right_frac must have shape {(n_atoms, 3)}.")
    if ls_c.shape != (n_atoms,) or rs_c.shape != (n_atoms,):
        raise ValueError(f"left_species and right_species must have shape {(n_atoms,)}.")
    out_feasible = _U8(0)
    out_unique = _U8(0)
    out_mapping = np.empty((n_atoms,), dtype=np.int64)
    out_disp = np.empty((n_atoms, 3), dtype=np.float64)
    status = ComputeStatus(
        library["phx_compute_crystal_match_threshold"](
            n_atoms,
            _ptr(vec_c),
            _ptr(lf_c),
            _ptr(ls_c),
            _ptr(rf_c),
            _ptr(rs_c),
            _ptr(sh_c),
            threshold,
            ctypes.byref(out_feasible),
            ctypes.byref(out_unique),
            _ptr(out_mapping),
            _ptr(out_disp),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_match_threshold")
    return NativeMatchThresholdOutput(
        feasible=bool(out_feasible.value),
        unique=bool(out_unique.value),
        mapping=out_mapping,
        displacement=out_disp,
    )


def refine_colors(
    graph_node_offsets: npt.NDArray[np.int64],
    node_labels: npt.NDArray[np.int64],
    adj_offsets: npt.NDArray[np.int64],
    adj_neighbors: npt.NDArray[np.int32],
    adj_edge_labels: npt.NDArray[np.int32],
) -> npt.NDArray[np.int32]:
    """Run joint 1-WL color refinement over one or more labeled molecular graphs."""
    library = _load_library()
    goff_c = np.ascontiguousarray(graph_node_offsets, dtype=np.int64)
    labels_c = np.ascontiguousarray(node_labels, dtype=np.int64)
    aoff_c = np.ascontiguousarray(adj_offsets, dtype=np.int64)
    anbr_c = np.ascontiguousarray(adj_neighbors, dtype=np.int32)
    ael_c = np.ascontiguousarray(adj_edge_labels, dtype=np.int32)
    if goff_c.ndim != 1 or goff_c.size < 1:
        raise ValueError("graph_node_offsets must be a non-empty 1D array.")
    if labels_c.ndim != 2:
        raise ValueError(
            "node_labels must be a 2D array of shape (total_nodes, label_width)."
        )
    num_graphs = goff_c.size - 1
    total_nodes, label_width = labels_c.shape
    if aoff_c.shape != (total_nodes + 1,):
        raise ValueError(f"adj_offsets must have shape {(total_nodes + 1,)}.")
    if anbr_c.ndim != 1 or ael_c.shape != anbr_c.shape:
        raise ValueError("adj_neighbors and adj_edge_labels must be matching 1D arrays.")
    out_colors = np.empty((total_nodes,), dtype=np.int32)
    status = ComputeStatus(
        library["phx_compute_crystal_refine_colors"](
            num_graphs,
            _ptr(goff_c),
            total_nodes,
            label_width,
            _ptr(labels_c),
            _ptr(aoff_c),
            _ptr(anbr_c),
            _ptr(ael_c),
            _ptr(out_colors),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_refine_colors")
    return out_colors


def _graph_view(buf: CrystalGraphBuffers, /) -> _PhxCrystalGraphView:
    if buf.node_labels.ndim != 2:
        raise ValueError(
            "node_labels must be a 2D array of shape (n_nodes, label_width)."
        )
    n_nodes, label_width = buf.node_labels.shape
    if buf.adj_offsets.shape != (n_nodes + 1,):
        raise ValueError(f"adj_offsets must have shape {(n_nodes + 1,)}.")
    if (
        buf.adj_neighbors.ndim != 1
        or buf.adj_edge_labels.shape != buf.adj_neighbors.shape
    ):
        raise ValueError("adj_neighbors and adj_edge_labels must be matching 1D arrays.")
    if buf.tet_centers.ndim != 1 or buf.tet_signs.shape != buf.tet_centers.shape:
        raise ValueError("tet_centers and tet_signs must be matching 1D arrays.")
    if buf.db_signs.ndim != 1 or any(
        arr.shape != buf.db_signs.shape
        for arr in (buf.db_a, buf.db_b, buf.db_c, buf.db_d)
    ):
        raise ValueError("Double-bond stereo arrays must be matching 1D arrays.")
    return _PhxCrystalGraphView(
        n_nodes=n_nodes,
        label_width=label_width,
        node_labels=_ptr(buf.node_labels),
        adj_offsets=_ptr(buf.adj_offsets),
        adj_neighbors=_ptr(buf.adj_neighbors),
        adj_edge_labels=_ptr(buf.adj_edge_labels),
        n_tetrahedral=buf.tet_centers.size,
        tet_centers=_ptr(buf.tet_centers),
        tet_signs=_ptr(buf.tet_signs),
        n_double_bonds=buf.db_signs.size,
        db_a=_ptr(buf.db_a),
        db_b=_ptr(buf.db_b),
        db_c=_ptr(buf.db_c),
        db_d=_ptr(buf.db_d),
        db_signs=_ptr(buf.db_signs),
    )


def correspond(
    source: CrystalGraphBuffers,
    target: CrystalGraphBuffers,
    *,
    fixed_src: int,
    fixed_dst: int,
    mirror: bool,
    max_mappings: int,
    max_nodes: int,
) -> NativeCorrespondOutput:
    """Run bounded bitset stereo VF2 isomorphism / automorphism search."""
    library = _load_library()
    if max_mappings < 1:
        raise ValueError("max_mappings must be >= 1.")
    src_view = _graph_view(source)
    dst_view = _graph_view(target)
    n_nodes = source.node_labels.shape[0]
    row_bytes = max(n_nodes * 4, 1)
    cap = min(
        max_mappings,
        max(min(64, max_mappings), _CORRESPOND_INITIAL_BUDGET_BYTES // row_bytes),
    )
    while True:
        out_mappings = np.empty((cap, n_nodes), dtype=np.int32)
        out_num = _I32(0)
        out_status = _I32(0)
        out_visited = _I64(0)
        status = ComputeStatus(
            library["phx_compute_crystal_correspond"](
                ctypes.byref(src_view),
                ctypes.byref(dst_view),
                fixed_src,
                fixed_dst,
                1 if mirror else 0,
                cap,
                max_nodes,
                _ptr(out_mappings),
                ctypes.byref(out_num),
                ctypes.byref(out_status),
                ctypes.byref(out_visited),
            )
        )
        if status is not ComputeStatus.OK:
            _raise_for_call(status, "phx_compute_crystal_correspond")
        if out_status.value == 2 and cap < max_mappings:
            cap = min(max_mappings, max(cap + 1, cap * 2))
            continue
        num = out_num.value
        return NativeCorrespondOutput(
            mappings=out_mappings[:num].copy(),
            status=out_status.value,
            nodes_visited=out_visited.value,
        )


def kekule_match(
    n_atoms: int,
    bond_u: npt.NDArray[np.int32],
    bond_v: npt.NDArray[np.int32],
    bond_orders: npt.NDArray[np.int32],
    required_atoms: npt.NDArray[np.int32],
    flexible_mask: npt.NDArray[np.bool_],
    *,
    max_nodes: int,
) -> tuple[npt.NDArray[np.bool_], int]:
    """Run bounded deterministic Kekule matching for aromatic bonds."""
    library = _load_library()
    u_c = np.ascontiguousarray(bond_u, dtype=np.int32)
    v_c = np.ascontiguousarray(bond_v, dtype=np.int32)
    o_c = np.ascontiguousarray(bond_orders, dtype=np.int32)
    req_c = np.ascontiguousarray(required_atoms, dtype=np.int32)
    flex_c = np.ascontiguousarray(flexible_mask, dtype=np.uint8)
    if u_c.ndim != 1 or v_c.shape != u_c.shape or o_c.shape != u_c.shape:
        raise ValueError("bond_u, bond_v, and bond_orders must be matching 1D arrays.")
    if req_c.ndim != 1:
        raise ValueError("required_atoms must be a 1D array.")
    if flex_c.shape != (n_atoms,):
        raise ValueError(f"flexible_mask must have shape {(n_atoms,)}.")
    n_bonds = u_c.size
    out_doubled = np.zeros((n_bonds,), dtype=np.uint8)
    out_status = _I32(0)
    status = ComputeStatus(
        library["phx_compute_crystal_kekule_match"](
            n_atoms,
            n_bonds,
            _ptr(u_c),
            _ptr(v_c),
            _ptr(o_c),
            req_c.size,
            _ptr(req_c),
            _ptr(flex_c),
            max_nodes,
            _ptr(out_doubled),
            ctypes.byref(out_status),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_kekule_match")
    return out_doubled.astype(np.bool_), out_status.value


def ring_through(
    n_atoms: int,
    adj_offsets: npt.NDArray[np.int32],
    adj_neighbors: npt.NDArray[np.int32],
    path: npt.NDArray[np.int32],
    *,
    limit: int,
) -> int:
    """Find the shortest ring through ``path`` up to ``limit`` (-1 if none)."""
    library = _load_library()
    off_c = np.ascontiguousarray(adj_offsets, dtype=np.int32)
    nbr_c = np.ascontiguousarray(adj_neighbors, dtype=np.int32)
    path_c = np.ascontiguousarray(path, dtype=np.int32)
    if off_c.shape != (n_atoms + 1,):
        raise ValueError(f"adj_offsets must have shape {(n_atoms + 1,)}.")
    if nbr_c.ndim != 1 or path_c.ndim != 1:
        raise ValueError("adj_neighbors and path must be 1D arrays.")
    out_size = _I32(0)
    status = ComputeStatus(
        library["phx_compute_crystal_ring_through"](
            n_atoms,
            _ptr(off_c),
            _ptr(nbr_c),
            path_c.size,
            _ptr(path_c),
            limit,
            ctypes.byref(out_size),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_ring_through")
    return out_size.value


def close_affine_group(
    common_denom: int,
    gen_rotations: npt.NDArray[np.int64],
    gen_trans_num: npt.NDArray[np.int64],
    *,
    maximum_order: int,
) -> tuple[npt.NDArray[np.int64] | None, npt.NDArray[np.int64] | None, ComputeStatus]:
    """Close an affine space-group mod Z^3 in checked int64/int128 arithmetic."""
    library = _load_library()
    rot_c = np.ascontiguousarray(gen_rotations, dtype=np.int64)
    tr_c = np.ascontiguousarray(gen_trans_num, dtype=np.int64)
    if rot_c.ndim != 3 or rot_c.shape[1:] != (3, 3):
        raise ValueError("gen_rotations must have shape (n_generators, 3, 3).")
    n_gen = rot_c.shape[0]
    if tr_c.shape != (n_gen, 3):
        raise ValueError(f"gen_trans_num must have shape {(n_gen, 3)}.")
    if maximum_order < 1:
        raise ValueError("maximum_order must be >= 1.")
    cap = min(maximum_order, 1024)
    while True:
        out_rot = np.empty((cap, 3, 3), dtype=np.int64)
        out_tr = np.empty((cap, 3), dtype=np.int64)
        out_order = _I32(0)
        status = ComputeStatus(
            library["phx_compute_crystal_close_affine_group"](
                n_gen,
                common_denom,
                _ptr(rot_c),
                _ptr(tr_c),
                cap,
                _ptr(out_rot),
                _ptr(out_tr),
                ctypes.byref(out_order),
            )
        )
        if status is ComputeStatus.CAPACITY_EXCEEDED and cap < maximum_order:
            cap = min(maximum_order, cap * 2)
            continue
        if status in (ComputeStatus.CAPACITY_EXCEEDED, ComputeStatus.INDEX_RANGE_ERROR):
            return None, None, status
        if status is not ComputeStatus.OK:
            _raise_for_call(status, "phx_compute_crystal_close_affine_group")
        order = out_order.value
        return out_rot[:order].copy(), out_tr[:order].copy(), status


def wyckoff_stabilizer(
    op_denom: int,
    op_rotations: npt.NDArray[np.int64],
    op_trans_num: npt.NDArray[np.int64],
    point_denom: int,
    point_num: npt.NDArray[np.int64],
    dirs: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int32] | None, npt.NDArray[np.int64] | None, ComputeStatus]:
    """Compute Wyckoff site stabilizer indices and integer shifts."""
    library = _load_library()
    rot_c = np.ascontiguousarray(op_rotations, dtype=np.int64)
    tr_c = np.ascontiguousarray(op_trans_num, dtype=np.int64)
    pt_c = np.ascontiguousarray(point_num, dtype=np.int64)
    dirs_c = np.ascontiguousarray(dirs, dtype=np.int64)
    if rot_c.ndim != 3 or rot_c.shape[1:] != (3, 3):
        raise ValueError("op_rotations must have shape (n_ops, 3, 3).")
    n_ops = rot_c.shape[0]
    if tr_c.shape != (n_ops, 3):
        raise ValueError(f"op_trans_num must have shape {(n_ops, 3)}.")
    if pt_c.shape != (3,):
        raise ValueError("point_num must have shape (3,).")
    if dirs_c.ndim != 2 or dirs_c.shape[1] != 3:
        raise ValueError("dirs must have shape (n_dirs, 3).")
    n_dirs = dirs_c.shape[0]
    out_idx = np.empty((n_ops,), dtype=np.int32)
    out_shifts = np.empty((n_ops, 3), dtype=np.int64)
    out_count = _I32(0)
    status = ComputeStatus(
        library["phx_compute_crystal_wyckoff_stabilizer"](
            n_ops,
            op_denom,
            _ptr(rot_c),
            _ptr(tr_c),
            point_denom,
            _ptr(pt_c),
            n_dirs,
            _ptr(dirs_c),
            _ptr(out_idx),
            _ptr(out_shifts),
            ctypes.byref(out_count),
        )
    )
    if status is ComputeStatus.INDEX_RANGE_ERROR:
        return None, None, status
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_wyckoff_stabilizer")
    count = out_count.value
    return out_idx[:count].copy(), out_shifts[:count].copy(), status


def wyckoff_cosets(
    op_denom: int,
    op_rotations: npt.NDArray[np.int64],
    op_trans_num: npt.NDArray[np.int64],
    stab_indices: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.int32] | None, ComputeStatus]:
    """Compute canonical left coset representatives for a Wyckoff site stabilizer."""
    library = _load_library()
    rot_c = np.ascontiguousarray(op_rotations, dtype=np.int64)
    tr_c = np.ascontiguousarray(op_trans_num, dtype=np.int64)
    st_c = np.ascontiguousarray(stab_indices, dtype=np.int32)
    if rot_c.ndim != 3 or rot_c.shape[1:] != (3, 3):
        raise ValueError("op_rotations must have shape (n_ops, 3, 3).")
    n_ops = rot_c.shape[0]
    if tr_c.shape != (n_ops, 3):
        raise ValueError(f"op_trans_num must have shape {(n_ops, 3)}.")
    if st_c.ndim != 1:
        raise ValueError("stab_indices must be a 1D array.")
    out_reps = np.empty((n_ops,), dtype=np.int32)
    out_count = _I32(0)
    status = ComputeStatus(
        library["phx_compute_crystal_wyckoff_cosets"](
            n_ops,
            op_denom,
            _ptr(rot_c),
            _ptr(tr_c),
            st_c.size,
            _ptr(st_c),
            _ptr(out_reps),
            ctypes.byref(out_count),
        )
    )
    if status is ComputeStatus.INDEX_RANGE_ERROR:
        return None, status
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_crystal_wyckoff_cosets")
    count = out_count.value
    return out_reps[:count].copy(), status


__all__ = [
    "CrystalGraphBuffers",
    "NativeCorrespondOutput",
    "NativeEnumerateBasesOutput",
    "NativeMatchThresholdOutput",
    "NativeNiggliOutput",
    "close_affine_group",
    "correspond",
    "crystal_compute_available",
    "enumerate_bases",
    "enumerate_sublattices",
    "kekule_match",
    "match_threshold",
    "niggli_reduce",
    "refine_colors",
    "ring_through",
    "wyckoff_cosets",
    "wyckoff_stabilizer",
]
