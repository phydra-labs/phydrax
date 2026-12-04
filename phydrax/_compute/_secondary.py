#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 3 games, chaos diagnostics, streaming I/O, and HEP packing."""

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

CHAOS_METRIC_CODES: dict[str, int] = {
    "euclidean": 0,
    "supremum": 1,
}


class _PhxHepPackInputs(ctypes.Structure):
    """Mirror of ``struct phx_hep_pack_inputs`` in ``phx_domain_cpu.h``."""

    _fields_ = (
        ("n_admitted_events", _I64),
        ("event_capacity", _I64),
        ("particle_capacity", _I64),
        ("vertex_capacity", _I64),
        ("event_particle_offsets", _P),
        ("event_vertex_offsets", _P),
        ("in_particle_ids", _P),
        ("in_pdg_ids", _P),
        ("in_roles", _P),
        ("in_provider_status", _P),
        ("in_momenta", _P),
        ("in_rest_energies", _P),
        ("in_color_flow", _P),
        ("in_prod_vtx_id", _P),
        ("in_end_vtx_id", _P),
        ("in_vertex_ids", _P),
        ("in_vertex_pos", _P),
        ("in_vtx_incoming_offsets", _P),
        ("in_vtx_incoming_ids", _P),
    )


class _PhxHepPackOutputs(ctypes.Structure):
    """Mirror of ``struct phx_hep_pack_outputs`` in ``phx_domain_cpu.h``."""

    _fields_ = (
        ("particle_ids", _P),
        ("pdg_ids", _P),
        ("roles", _P),
        ("provider_status", _P),
        ("momenta", _P),
        ("rest_energies", _P),
        ("particle_active", _P),
        ("mother_indices", _P),
        ("prod_vtx_indices", _P),
        ("end_vtx_indices", _P),
        ("color_flow", _P),
        ("vertices", _P),
        ("vertex_ids", _P),
        ("vertex_active", _P),
        ("overflow", _P),
        ("event_statuses", _P),
    )


_SECONDARY_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_common_info_stage_eval": (
        _I32,
        (
            _I32,
            _I32,
            _I32,
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _F64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_compute_master_eq_solve": (
        _I32,
        (
            _I32,
            _I32,
            _I32,
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_chaos_rqa": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _I32,
            _I32,
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_compute_chaos_corr_sum": (
        _I32,
        (_I64, _I64, _I64, _I32, _I32, _I64, _P, _P, _P, _P, _P),
    ),
    "phx_compute_parse_wannier90_hr_header": (
        _I32,
        (
            _P,
            _I64,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_parse_wannier90_hr_body": (
        _I32,
        (_P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_parse_wannier90_mmn_header": (
        _I32,
        (
            _P,
            _I64,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_parse_wannier90_mmn_body": (
        _I32,
        (_P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_cif_tokenize": (
        _I32,
        (_P, _I64, _I64, _P, _P, _P, ctypes.POINTER(_I64), ctypes.POINTER(_I32)),
    ),
    "phx_compute_cif_expand": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I64),
        ),
    ),
    "phx_compute_parse_extxyz_coords": (
        _I32,
        (_P, _I64, _I64, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_hep_pack_events": (
        _I32,
        (ctypes.POINTER(_PhxHepPackInputs), ctypes.POINTER(_PhxHepPackOutputs)),
    ),
}

register_signatures(_SECONDARY_SIGNATURES)


def secondary_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the secondary ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _ = library["phx_compute_chaos_rqa"]
    except ComputeUnavailableError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


def _bytes_view(payload: bytes, /) -> npt.NDArray[np.uint8]:
    return np.frombuffer(payload, dtype=np.uint8)


class NativeCommonInfoStageOutput(NamedTuple):
    """Native common-information game backward stage evaluation output."""

    q_values: npt.NDArray[np.float64]
    expected_costs: npt.NDArray[np.float64]
    cond_costs_flat: npt.NDArray[np.float64]
    inc_gains_flat: npt.NDArray[np.float64]
    priv_probs_flat: npt.NDArray[np.float64]
    bayes_consistency: npt.NDArray[np.float64]
    nash: npt.NDArray[np.bool_]
    bayes_consistent: npt.NDArray[np.bool_]
    q_finite: bool


class NativeMasterEquationOutput(NamedTuple):
    """Native finite-state multinomial master equation solution."""

    values: npt.NDArray[np.float64]
    action_values: npt.NDArray[np.float64]
    selectors: npt.NDArray[np.int32]
    law_transitions: npt.NDArray[np.float64]
    law_simplex_residuals: npt.NDArray[np.float64]
    status: int


class NativeChaosRqaOutput(NamedTuple):
    """Native tiled RQA output."""

    recurrence: npt.NDArray[np.bool_]
    eligible: npt.NDArray[np.bool_]
    distances: npt.NDArray[np.float64]
    scalars: npt.NDArray[np.float64]
    diagonal_histogram: npt.NDArray[np.int32]
    vertical_histogram: npt.NDArray[np.int32]
    valid: npt.NDArray[np.bool_]
    status: npt.NDArray[np.int32]


class NativeCifExpandOutput(NamedTuple):
    """Native CIF minimum-image symmetry expansion output."""

    expanded_frac: npt.NDArray[np.float64]
    site_indices: npt.NDArray[np.int64]
    op_indices: npt.NDArray[np.int64]
    multiplicities: npt.NDArray[np.int32]
    error_site: int


class NativeHepPackOutput(NamedTuple):
    """Native ragged HEP event packing output."""

    particle_ids: npt.NDArray[np.int64]
    pdg_ids: npt.NDArray[np.int32]
    roles: npt.NDArray[np.int32]
    provider_status: npt.NDArray[np.int32]
    momenta: npt.NDArray[np.float64]
    rest_energies: npt.NDArray[np.float64]
    particle_active: npt.NDArray[np.bool_]
    mother_indices: npt.NDArray[np.int32]
    prod_vtx_indices: npt.NDArray[np.int32]
    end_vtx_indices: npt.NDArray[np.int32]
    color_flow: npt.NDArray[np.int32]
    vertices: npt.NDArray[np.float64]
    vertex_ids: npt.NDArray[np.int64]
    vertex_active: npt.NDArray[np.bool_]
    overflow: npt.NDArray[np.bool_]
    event_statuses: npt.NDArray[np.int32]


def common_info_stage_eval(
    type_counts: npt.NDArray[np.int32],
    action_counts: npt.NDArray[np.int32],
    joint_types: npt.NDArray[np.int32],
    belief: npt.NDArray[np.float64],
    next_beliefs: npt.NDArray[np.float64],
    stage_cost_slice: npt.NDArray[np.float64],
    next_values: npt.NDArray[np.float64],
    type_trans_slice: npt.NDArray[np.float64],
    obs_trans_slice: npt.NDArray[np.float64],
    flat_prescriptions: npt.NDArray[np.int32],
    prescription_offsets: npt.NDArray[np.int32],
    profile_actions: npt.NDArray[np.int32],
    *,
    incentive_tol: float,
    bayes_tol: float,
) -> NativeCommonInfoStageOutput:
    """Evaluate backward Q-values and candidate pure prescription equilibria."""
    library = _load_library()
    tc_c = np.ascontiguousarray(type_counts, dtype=np.int32)
    ac_c = np.ascontiguousarray(action_counts, dtype=np.int32)
    jt_c = np.ascontiguousarray(joint_types, dtype=np.int32)
    b_c = np.ascontiguousarray(belief, dtype=np.float64)
    nb_c = np.ascontiguousarray(next_beliefs, dtype=np.float64)
    sc_c = np.ascontiguousarray(stage_cost_slice, dtype=np.float64)
    nv_c = np.ascontiguousarray(next_values, dtype=np.float64)
    tt_c = np.ascontiguousarray(type_trans_slice, dtype=np.float64)
    ot_c = np.ascontiguousarray(obs_trans_slice, dtype=np.float64)
    fp_c = np.ascontiguousarray(flat_prescriptions, dtype=np.int32)
    po_c = np.ascontiguousarray(prescription_offsets, dtype=np.int32)
    pa_c = np.ascontiguousarray(profile_actions, dtype=np.int32)

    num_players = tc_c.size
    num_common_states = nv_c.shape[0]
    num_joint_types = jt_c.shape[0]
    num_joint_actions = sc_c.shape[1]
    candidate_count = pa_c.shape[0]
    total_types = int(np.sum(tc_c))
    total_type_actions = int(np.sum(tc_c * ac_c))

    out_q = np.empty((num_joint_types, num_joint_actions, num_players), dtype=np.float64)
    out_exp = np.empty((candidate_count, num_players), dtype=np.float64)
    out_cond = np.empty((candidate_count * total_types,), dtype=np.float64)
    out_inc = np.empty((candidate_count * total_type_actions,), dtype=np.float64)
    out_priv = np.empty((total_types,), dtype=np.float64)
    out_bc = np.empty((candidate_count, num_common_states), dtype=np.float64)
    out_nash_u8 = np.empty((candidate_count,), dtype=np.uint8)
    out_bcon_u8 = np.empty((candidate_count,), dtype=np.uint8)
    out_qfin_u8 = np.zeros((1,), dtype=np.uint8)

    status = ComputeStatus(
        library["phx_compute_common_info_stage_eval"](
            num_players,
            num_common_states,
            num_joint_types,
            num_joint_actions,
            candidate_count,
            _ptr(tc_c),
            _ptr(ac_c),
            _ptr(jt_c),
            _ptr(b_c),
            _ptr(nb_c),
            _ptr(sc_c),
            _ptr(nv_c),
            _ptr(tt_c),
            _ptr(ot_c),
            _ptr(fp_c),
            _ptr(po_c),
            _ptr(pa_c),
            incentive_tol,
            bayes_tol,
            _ptr(out_q),
            _ptr(out_exp),
            _ptr(out_cond),
            _ptr(out_inc),
            _ptr(out_priv),
            _ptr(out_bc),
            _ptr(out_nash_u8),
            _ptr(out_bcon_u8),
            _ptr(out_qfin_u8),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_common_info_stage_eval")
    return NativeCommonInfoStageOutput(
        q_values=out_q,
        expected_costs=out_exp,
        cond_costs_flat=out_cond,
        inc_gains_flat=out_inc,
        priv_probs_flat=out_priv,
        bayes_consistency=out_bc,
        nash=out_nash_u8.astype(np.bool_),
        bayes_consistent=out_bcon_u8.astype(np.bool_),
        q_finite=bool(out_qfin_u8[0]),
    )


def master_eq_solve(
    horizon: int,
    population_size: int,
    lattice_counts: npt.NDArray[np.int32],
    terminal_values: npt.NDArray[np.float64],
    running_costs: npt.NDArray[np.float64],
    physical_transitions: npt.NDArray[np.float64],
    *,
    probability_tolerance: float,
) -> NativeMasterEquationOutput:
    """Solve finite-state finite-population multinomial master equation backward."""
    library = _load_library()
    lc_c = np.ascontiguousarray(lattice_counts, dtype=np.int32)
    tv_c = np.ascontiguousarray(terminal_values, dtype=np.float64)
    rc_c = np.ascontiguousarray(running_costs, dtype=np.float64)
    pt_c = np.ascontiguousarray(physical_transitions, dtype=np.float64)
    num_laws, num_states = lc_c.shape
    num_actions = rc_c.shape[3]

    out_values = np.full((horizon + 1, num_states, num_laws), np.nan, dtype=np.float64)
    out_av = np.full(
        (horizon, num_states, num_laws, num_actions), np.nan, dtype=np.float64
    )
    out_sel = np.full((horizon, num_states, num_laws), -1, dtype=np.int32)
    out_lt = np.full((horizon, num_laws, num_laws), np.nan, dtype=np.float64)
    out_lres = np.full((horizon, num_laws), np.nan, dtype=np.float64)
    out_status = _I32(0)

    status = ComputeStatus(
        library["phx_compute_master_eq_solve"](
            horizon,
            num_states,
            num_actions,
            num_laws,
            population_size,
            _ptr(lc_c),
            _ptr(tv_c),
            _ptr(rc_c),
            _ptr(pt_c),
            probability_tolerance,
            _ptr(out_values),
            _ptr(out_av),
            _ptr(out_sel),
            _ptr(out_lt),
            _ptr(out_lres),
            ctypes.byref(out_status),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_master_eq_solve")
    return NativeMasterEquationOutput(
        values=out_values,
        action_values=out_av,
        selectors=out_sel,
        law_transitions=out_lt,
        law_simplex_residuals=out_lres,
        status=out_status.value,
    )


def chaos_rqa(
    states: npt.NDArray[np.float64],
    sample_valid: npt.NDArray[np.bool_],
    radii: npt.NDArray[np.float64],
    *,
    metric: str,
    theiler_window: int,
    min_diag_len: int,
    min_vert_len: int,
) -> NativeChaosRqaOutput:
    """Compute tiled Recurrence Quantification Analysis (RQA) across cases."""
    library = _load_library()
    st_c = np.ascontiguousarray(states, dtype=np.float64)
    sv_c = np.ascontiguousarray(sample_valid, dtype=np.uint8)
    rad_c = np.ascontiguousarray(radii, dtype=np.float64)
    case_count, n_samples, state_dim = st_c.shape

    rec_u8 = np.empty((case_count, n_samples, n_samples), dtype=np.uint8)
    elg_u8 = np.empty((case_count, n_samples, n_samples), dtype=np.uint8)
    dists = np.empty((case_count, n_samples, n_samples), dtype=np.float64)
    scalars = np.empty((case_count, 10), dtype=np.float64)
    dhist = np.empty((case_count, n_samples + 1), dtype=np.int32)
    vhist = np.empty((case_count, n_samples + 1), dtype=np.int32)
    valid_u8 = np.empty((case_count,), dtype=np.uint8)
    statuses = np.empty((case_count,), dtype=np.int32)

    status = ComputeStatus(
        library["phx_compute_chaos_rqa"](
            case_count,
            n_samples,
            state_dim,
            CHAOS_METRIC_CODES[metric],
            theiler_window,
            min_diag_len,
            min_vert_len,
            _ptr(st_c),
            _ptr(sv_c),
            _ptr(rad_c),
            _ptr(rec_u8),
            _ptr(elg_u8),
            _ptr(dists),
            _ptr(scalars),
            _ptr(dhist),
            _ptr(vhist),
            _ptr(valid_u8),
            _ptr(statuses),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_chaos_rqa")
    return NativeChaosRqaOutput(
        recurrence=rec_u8.astype(np.bool_),
        eligible=elg_u8.astype(np.bool_),
        distances=dists,
        scalars=scalars,
        diagonal_histogram=dhist,
        vertical_histogram=vhist,
        valid=valid_u8.astype(np.bool_),
        status=statuses,
    )


def chaos_corr_sum(
    states: npt.NDArray[np.float64],
    sample_valid: npt.NDArray[np.bool_],
    radii: npt.NDArray[np.float64],
    *,
    metric: str,
    theiler_window: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Compute tiled O(1)-RAM Grassberger-Procaccia correlation sums across cases."""
    library = _load_library()
    st_c = np.ascontiguousarray(states, dtype=np.float64)
    sv_c = np.ascontiguousarray(sample_valid, dtype=np.uint8)
    rad_c = np.ascontiguousarray(radii, dtype=np.float64)
    case_count, n_samples, state_dim = st_c.shape
    n_radii = rad_c.size

    pair_counts = np.empty((case_count,), dtype=np.int64)
    corr_sum = np.empty((case_count, n_radii), dtype=np.float64)
    status = ComputeStatus(
        library["phx_compute_chaos_corr_sum"](
            case_count,
            n_samples,
            state_dim,
            CHAOS_METRIC_CODES[metric],
            theiler_window,
            n_radii,
            _ptr(st_c),
            _ptr(sv_c),
            _ptr(rad_c),
            _ptr(pair_counts),
            _ptr(corr_sum),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_chaos_corr_sum")
    return pair_counts, corr_sum


def parse_wannier90_hr_header(payload: bytes, /) -> tuple[int, int, int, int]:
    """Parse Wannier90 ``*_hr.dat`` header; returns ``(orbitals, translations, offset, err)``."""
    library = _load_library()
    buf = _bytes_view(payload)
    norb = _I32(0)
    ntr = _I32(0)
    boff = _I64(0)
    err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_parse_wannier90_hr_header"](
            _ptr(buf),
            buf.size,
            ctypes.byref(norb),
            ctypes.byref(ntr),
            ctypes.byref(boff),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_parse_wannier90_hr_header")
    return norb.value, ntr.value, boff.value, err.value


def parse_wannier90_hr_body(
    payload: bytes,
    *,
    body_offset: int,
    orbital_count: int,
    translation_count: int,
    cell_rank: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.complex128], int]:
    """Parse Wannier90 ``*_hr.dat`` degeneracies, translations, and Hamiltonian blocks."""
    library = _load_library()
    buf = _bytes_view(payload)
    degeneracies = np.empty((translation_count,), dtype=np.int32)
    translations = np.empty((translation_count, 3), dtype=np.int32)
    blocks = np.empty(
        (translation_count, orbital_count, orbital_count), dtype=np.complex128
    )
    err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_parse_wannier90_hr_body"](
            _ptr(buf),
            buf.size,
            body_offset,
            orbital_count,
            translation_count,
            cell_rank,
            _ptr(degeneracies),
            _ptr(translations),
            _ptr(blocks),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_parse_wannier90_hr_body")
    return degeneracies, translations, blocks, err.value


def parse_wannier90_mmn_header(payload: bytes, /) -> tuple[int, int, int, int, int]:
    """Parse Wannier90 ``*.mmn`` header; returns ``(bands, points, neighbors, offset, err)``."""
    library = _load_library()
    buf = _bytes_view(payload)
    nband = _I32(0)
    npt = _I32(0)
    nnbr = _I32(0)
    boff = _I64(0)
    err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_parse_wannier90_mmn_header"](
            _ptr(buf),
            buf.size,
            ctypes.byref(nband),
            ctypes.byref(npt),
            ctypes.byref(nnbr),
            ctypes.byref(boff),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_parse_wannier90_mmn_header")
    return nband.value, npt.value, nnbr.value, boff.value, err.value


def parse_wannier90_mmn_body(
    payload: bytes,
    *,
    body_offset: int,
    band_count: int,
    cell_rank: int,
    edge_sources: npt.NDArray[np.int32],
    edge_targets: npt.NDArray[np.int32],
    edge_shifts: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.complex128], int]:
    """Parse Wannier90 ``*.mmn`` overlap matrices aligned to connectivity edges."""
    library = _load_library()
    buf = _bytes_view(payload)
    src_c = np.ascontiguousarray(edge_sources, dtype=np.int32)
    dst_c = np.ascontiguousarray(edge_targets, dtype=np.int32)
    sh_c = np.ascontiguousarray(edge_shifts, dtype=np.int32)
    edge_count = src_c.size
    overlaps = np.empty((edge_count, band_count, band_count), dtype=np.complex128)
    err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_parse_wannier90_mmn_body"](
            _ptr(buf),
            buf.size,
            body_offset,
            band_count,
            edge_count,
            cell_rank,
            _ptr(src_c),
            _ptr(dst_c),
            _ptr(sh_c),
            _ptr(overlaps),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_parse_wannier90_mmn_body")
    return overlaps, err.value


def cif_tokenize(
    payload: bytes, /
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.uint8], int]:
    """Two-pass streaming CIF 1.1 tokenizer returning ``(starts, ends, quoted, err)``."""
    library = _load_library()
    buf = _bytes_view(payload)
    count = _I64(0)
    err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_cif_tokenize"](
            _ptr(buf),
            buf.size,
            0,
            0,
            0,
            0,
            ctypes.byref(count),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_cif_tokenize")
    if err.value != 0 or count.value == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.uint8),
            err.value,
        )
    n_tok = count.value
    starts = np.empty((n_tok,), dtype=np.int64)
    ends = np.empty((n_tok,), dtype=np.int64)
    quoted = np.empty((n_tok,), dtype=np.uint8)
    status = ComputeStatus(
        library["phx_compute_cif_tokenize"](
            _ptr(buf),
            buf.size,
            n_tok,
            _ptr(starts),
            _ptr(ends),
            _ptr(quoted),
            ctypes.byref(count),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_cif_tokenize")
    return starts, ends, quoted, err.value


def cif_expand(
    site_frac: npt.NDArray[np.float64],
    op_rotations: npt.NDArray[np.float64],
    op_translations: npt.NDArray[np.float64],
    cell_vectors: npt.NDArray[np.float64],
    *,
    tolerance: float,
) -> NativeCifExpandOutput:
    """Expand CIF asymmetric-unit sites under symmetry with special-position merging."""
    library = _load_library()
    sf_c = np.ascontiguousarray(site_frac, dtype=np.float64)
    rot_c = np.ascontiguousarray(op_rotations, dtype=np.float64)
    tr_c = np.ascontiguousarray(op_translations, dtype=np.float64)
    cell_c = np.ascontiguousarray(cell_vectors, dtype=np.float64)
    n_sites = sf_c.shape[0]
    n_ops = rot_c.shape[0]
    max_exp = max(n_sites * n_ops, 1)
    out_frac = np.empty((max_exp, 3), dtype=np.float64)
    out_site_idx = np.empty((max_exp,), dtype=np.int64)
    out_op_idx = np.empty((max_exp,), dtype=np.int64)
    out_mult = np.empty((n_sites,), dtype=np.int32)
    out_total = _I64(0)
    out_err_site = _I64(-1)
    status = ComputeStatus(
        library["phx_compute_cif_expand"](
            n_sites,
            n_ops,
            _ptr(sf_c),
            _ptr(rot_c),
            _ptr(tr_c),
            _ptr(cell_c),
            tolerance,
            _ptr(out_frac),
            _ptr(out_site_idx),
            _ptr(out_op_idx),
            _ptr(out_mult),
            ctypes.byref(out_total),
            ctypes.byref(out_err_site),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_cif_expand")
    total = out_total.value
    return NativeCifExpandOutput(
        expanded_frac=out_frac[:total].copy(),
        site_indices=out_site_idx[:total].copy(),
        op_indices=out_op_idx[:total].copy(),
        multiplicities=out_mult,
        error_site=out_err_site.value,
    )


def parse_extxyz_coords(
    payload: bytes, count: int, /
) -> tuple[npt.NDArray[np.float64], int]:
    """Parse ``count`` ExtendedXYZ lines of ``<species> x y z ...`` into float64 coordinates."""
    library = _load_library()
    buf = _bytes_view(payload)
    out_pos = np.empty((count, 3), dtype=np.float64)
    err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_parse_extxyz_coords"](
            _ptr(buf),
            buf.size,
            count,
            _ptr(out_pos),
            ctypes.byref(err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_parse_extxyz_coords")
    return out_pos, err.value


def hep_pack_events(
    *,
    n_admitted_events: int,
    event_capacity: int,
    particle_capacity: int,
    vertex_capacity: int,
    event_particle_offsets: npt.NDArray[np.int64],
    event_vertex_offsets: npt.NDArray[np.int64],
    in_particle_ids: npt.NDArray[np.int64],
    in_pdg_ids: npt.NDArray[np.int32],
    in_roles: npt.NDArray[np.int32],
    in_provider_status: npt.NDArray[np.int32],
    in_momenta: npt.NDArray[np.float64],
    in_rest_energies: npt.NDArray[np.float64],
    in_color_flow: npt.NDArray[np.int32],
    in_prod_vtx_id: npt.NDArray[np.int64],
    in_end_vtx_id: npt.NDArray[np.int64],
    in_vertex_ids: npt.NDArray[np.int64],
    in_vertex_pos: npt.NDArray[np.float64],
    in_vtx_incoming_offsets: npt.NDArray[np.int64],
    in_vtx_incoming_ids: npt.NDArray[np.int64],
) -> NativeHepPackOutput:
    """Pack ragged host HEP events into fixed-capacity arrays."""
    library = _load_library()
    ep_off = np.ascontiguousarray(event_particle_offsets, dtype=np.int64)
    ev_off = np.ascontiguousarray(event_vertex_offsets, dtype=np.int64)
    p_ids = np.ascontiguousarray(in_particle_ids, dtype=np.int64)
    p_pdg = np.ascontiguousarray(in_pdg_ids, dtype=np.int32)
    p_roles = np.ascontiguousarray(in_roles, dtype=np.int32)
    p_pstat = np.ascontiguousarray(in_provider_status, dtype=np.int32)
    p_mom = np.ascontiguousarray(in_momenta, dtype=np.float64)
    p_rest = np.ascontiguousarray(in_rest_energies, dtype=np.float64)
    p_cf = np.ascontiguousarray(in_color_flow, dtype=np.int32)
    p_pv = np.ascontiguousarray(in_prod_vtx_id, dtype=np.int64)
    p_ev = np.ascontiguousarray(in_end_vtx_id, dtype=np.int64)
    v_ids = np.ascontiguousarray(in_vertex_ids, dtype=np.int64)
    v_pos = np.ascontiguousarray(in_vertex_pos, dtype=np.float64)
    vi_off = np.ascontiguousarray(in_vtx_incoming_offsets, dtype=np.int64)
    vi_ids = np.ascontiguousarray(in_vtx_incoming_ids, dtype=np.int64)

    inputs = _PhxHepPackInputs(
        n_admitted_events=n_admitted_events,
        event_capacity=event_capacity,
        particle_capacity=particle_capacity,
        vertex_capacity=vertex_capacity,
        event_particle_offsets=_ptr(ep_off),
        event_vertex_offsets=_ptr(ev_off),
        in_particle_ids=_ptr(p_ids),
        in_pdg_ids=_ptr(p_pdg),
        in_roles=_ptr(p_roles),
        in_provider_status=_ptr(p_pstat),
        in_momenta=_ptr(p_mom),
        in_rest_energies=_ptr(p_rest),
        in_color_flow=_ptr(p_cf),
        in_prod_vtx_id=_ptr(p_pv),
        in_end_vtx_id=_ptr(p_ev),
        in_vertex_ids=_ptr(v_ids),
        in_vertex_pos=_ptr(v_pos),
        in_vtx_incoming_offsets=_ptr(vi_off),
        in_vtx_incoming_ids=_ptr(vi_ids),
    )

    out_pids = np.zeros((event_capacity, particle_capacity), dtype=np.int64)
    out_pdg = np.zeros((event_capacity, particle_capacity), dtype=np.int32)
    out_roles = np.zeros((event_capacity, particle_capacity), dtype=np.int32)
    out_pstat = np.zeros((event_capacity, particle_capacity), dtype=np.int32)
    out_mom = np.zeros((event_capacity, particle_capacity, 4), dtype=np.float64)
    out_rest = np.zeros((event_capacity, particle_capacity), dtype=np.float64)
    out_pact = np.zeros((event_capacity, particle_capacity), dtype=np.uint8)
    out_moth = np.full((event_capacity, particle_capacity, 2), -1, dtype=np.int32)
    out_pv = np.full((event_capacity, particle_capacity), -1, dtype=np.int32)
    out_ev = np.full((event_capacity, particle_capacity), -1, dtype=np.int32)
    out_cf = np.zeros((event_capacity, particle_capacity, 2), dtype=np.int32)
    out_vpos = np.zeros((event_capacity, vertex_capacity, 4), dtype=np.float64)
    out_vids = np.zeros((event_capacity, vertex_capacity), dtype=np.int64)
    out_vact = np.zeros((event_capacity, vertex_capacity), dtype=np.uint8)
    out_over = np.zeros((event_capacity,), dtype=np.uint8)
    out_stat = np.zeros((event_capacity,), dtype=np.int32)

    outputs = _PhxHepPackOutputs(
        particle_ids=_ptr(out_pids),
        pdg_ids=_ptr(out_pdg),
        roles=_ptr(out_roles),
        provider_status=_ptr(out_pstat),
        momenta=_ptr(out_mom),
        rest_energies=_ptr(out_rest),
        particle_active=_ptr(out_pact),
        mother_indices=_ptr(out_moth),
        prod_vtx_indices=_ptr(out_pv),
        end_vtx_indices=_ptr(out_ev),
        color_flow=_ptr(out_cf),
        vertices=_ptr(out_vpos),
        vertex_ids=_ptr(out_vids),
        vertex_active=_ptr(out_vact),
        overflow=_ptr(out_over),
        event_statuses=_ptr(out_stat),
    )

    status = ComputeStatus(
        library["phx_compute_hep_pack_events"](
            ctypes.byref(inputs), ctypes.byref(outputs)
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_hep_pack_events")
    return NativeHepPackOutput(
        particle_ids=out_pids,
        pdg_ids=out_pdg,
        roles=out_roles,
        provider_status=out_pstat,
        momenta=out_mom,
        rest_energies=out_rest,
        particle_active=out_pact.astype(np.bool_),
        mother_indices=out_moth,
        prod_vtx_indices=out_pv,
        end_vtx_indices=out_ev,
        color_flow=out_cf,
        vertices=out_vpos,
        vertex_ids=out_vids,
        vertex_active=out_vact.astype(np.bool_),
        overflow=out_over.astype(np.bool_),
        event_statuses=out_stat,
    )


__all__ = [
    "CHAOS_METRIC_CODES",
    "NativeChaosRqaOutput",
    "NativeCifExpandOutput",
    "NativeCommonInfoStageOutput",
    "NativeHepPackOutput",
    "NativeMasterEquationOutput",
    "chaos_corr_sum",
    "chaos_rqa",
    "cif_expand",
    "cif_tokenize",
    "common_info_stage_eval",
    "hep_pack_events",
    "master_eq_solve",
    "parse_extxyz_coords",
    "parse_wannier90_hr_body",
    "parse_wannier90_hr_header",
    "parse_wannier90_mmn_body",
    "parse_wannier90_mmn_header",
    "secondary_compute_available",
]
