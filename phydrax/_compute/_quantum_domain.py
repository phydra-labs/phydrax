#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 3 FCI/CASCI, 3-phonon RTA, and lattice symmetry."""

from __future__ import annotations

import ctypes
import math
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

_QUANTUM_DOMAIN_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_fci_build_hamiltonian": (
        _I32,
        (_I32, _I32, _I32, _I32, _F64, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_fci_matvec": (
        _I32,
        (_I32, _I32, _I32, _I32, _F64, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_fci_davidson": (
        _I32,
        (
            _I32,
            _I32,
            _I32,
            _I32,
            _F64,
            _P,
            _P,
            _P,
            _P,
            _I32,
            _F64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_compute_phonon_rta_scatter": (
        _I32,
        (
            _I64,
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _F64,
            _I32,
            _P,
            _P,
            ctypes.POINTER(_F64),
            ctypes.POINTER(_F64),
        ),
    ),
    "phx_compute_phonon_ifc3_vertices": (
        _I32,
        (_I64, _I64, _I64, _I64, _I32, _P, _P, _P, _P, _P, _P, _P, _I32, _P, _P),
    ),
    "phx_compute_lattice_generator_table": (
        _I32,
        (_I64, _I32, _P, _P, _P, _P, _P, _I32, _P, _P, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_lattice_group_closure": (
        _I32,
        (
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _F64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_lattice_orbit_projector": (
        _I32,
        (
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _F64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_lattice_product_table": (
        _I32,
        (_I64, _I32, _P, _P, _F64, _P, ctypes.POINTER(_I32)),
    ),
    "phx_compute_lattice_irrep_cocycle": (
        _I32,
        (
            _I32,
            _I32,
            _P,
            _P,
            _P,
            _I32,
            _F64,
            _P,
            ctypes.POINTER(_F64),
            ctypes.POINTER(_F64),
            ctypes.POINTER(_F64),
            ctypes.POINTER(_I32),
        ),
    ),
    "phx_compute_lattice_gram_schmidt": (
        _I32,
        (_I64, _I32, _P, _F64, _P, _P, ctypes.POINTER(_I32)),
    ),
}

register_signatures(_QUANTUM_DOMAIN_SIGNATURES)


def quantum_domain_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the quantum domain ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _ = library["phx_compute_fci_build_hamiltonian"]
    except ComputeUnavailableError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


class NativeFciDavidsonOutput(NamedTuple):
    """Native matrix-free Davidson eigensolver output."""

    energies: npt.NDArray[np.float64]
    eigenvectors: np.ndarray
    residuals: npt.NDArray[np.float64]
    converged: bool
    determinant_bits: npt.NDArray[np.uint64]


class NativePhononRtaOutput(NamedTuple):
    """Native 3-phonon RTA scattering rate output."""

    decay_rates: npt.NDArray[np.float64]
    coalescence_rates: npt.NDArray[np.float64]
    balance_numerator: float
    balance_denominator: float


class NativeLatticeClosureOutput(NamedTuple):
    """Native finite symmetry group closure output."""

    perms: npt.NDArray[np.int32]
    phases: npt.NDArray[np.complex128]
    chars: npt.NDArray[np.complex128]
    word_parent: npt.NDArray[np.int32]
    word_gen: npt.NDArray[np.int32]
    group_order: int
    error_code: int


class NativeLatticeOrbitOutput(NamedTuple):
    """Native orbit sector projector output."""

    raw_to_orbit: npt.NDArray[np.int32]
    embedding: npt.NDArray[np.complex128]
    rep_raw_indices: npt.NDArray[np.int32]
    orbit_sizes: npt.NDArray[np.int32]
    orbit_dim: int
    error_code: int


class NativeLatticeCocycleOutput(NamedTuple):
    """Native corepresentation cocycle verification output."""

    cocycle: npt.NDArray[np.complex128]
    max_residual: float
    max_modulus_error: float
    cocycle_residual: float
    error_code: int


def fci_build_hamiltonian(
    n_spatial: int,
    n_alpha: int,
    n_beta: int,
    core_energy: float,
    one: np.ndarray,
    two: np.ndarray,
) -> tuple[np.ndarray, npt.NDArray[np.uint64]]:
    """Build dense Hermitian FCI/CASCI Hamiltonian directly from active-space integrals."""
    library = _load_library()
    is_complex = np.iscomplexobj(one) or np.iscomplexobj(two)
    one_r = np.ascontiguousarray(np.real(one), dtype=np.float64)
    one_i = np.ascontiguousarray(np.imag(one), dtype=np.float64) if is_complex else None
    two_r = np.ascontiguousarray(np.real(two), dtype=np.float64)
    two_i = np.ascontiguousarray(np.imag(two), dtype=np.float64) if is_complex else None
    dim = math.comb(n_spatial, n_alpha) * math.comb(n_spatial, n_beta)
    h_r = np.empty((dim, dim), dtype=np.float64)
    h_i = np.empty((dim, dim), dtype=np.float64) if is_complex else None
    det_bits = np.empty((dim,), dtype=np.uint64)
    status = ComputeStatus(
        library["phx_compute_fci_build_hamiltonian"](
            n_spatial,
            n_alpha,
            n_beta,
            1 if is_complex else 0,
            core_energy,
            _ptr(one_r),
            0 if one_i is None else _ptr(one_i),
            _ptr(two_r),
            0 if two_i is None else _ptr(two_i),
            _ptr(h_r),
            0 if h_i is None else _ptr(h_i),
            _ptr(det_bits),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_fci_build_hamiltonian")
    ham: np.ndarray = h_r + 1j * h_i if h_i is not None else h_r
    return ham, det_bits


def fci_matvec(
    n_spatial: int,
    n_alpha: int,
    n_beta: int,
    core_energy: float,
    one: np.ndarray,
    two: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """Apply matrix-free Knowles-Handy / Slater-Condon FCI Hamiltonian to a vector."""
    library = _load_library()
    is_complex = np.iscomplexobj(one) or np.iscomplexobj(two) or np.iscomplexobj(vector)
    one_r = np.ascontiguousarray(np.real(one), dtype=np.float64)
    one_i = np.ascontiguousarray(np.imag(one), dtype=np.float64) if is_complex else None
    two_r = np.ascontiguousarray(np.real(two), dtype=np.float64)
    two_i = np.ascontiguousarray(np.imag(two), dtype=np.float64) if is_complex else None
    c_r = np.ascontiguousarray(np.real(vector), dtype=np.float64)
    c_i = np.ascontiguousarray(np.imag(vector), dtype=np.float64) if is_complex else None
    dim = c_r.size
    hc_r = np.empty((dim,), dtype=np.float64)
    hc_i = np.empty((dim,), dtype=np.float64) if is_complex else None
    status = ComputeStatus(
        library["phx_compute_fci_matvec"](
            n_spatial,
            n_alpha,
            n_beta,
            1 if is_complex else 0,
            core_energy,
            _ptr(one_r),
            0 if one_i is None else _ptr(one_i),
            _ptr(two_r),
            0 if two_i is None else _ptr(two_i),
            _ptr(c_r),
            0 if c_i is None else _ptr(c_i),
            _ptr(hc_r),
            0 if hc_i is None else _ptr(hc_i),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_fci_matvec")
    return hc_r + 1j * hc_i if hc_i is not None else hc_r


def fci_davidson(
    n_spatial: int,
    n_alpha: int,
    n_beta: int,
    core_energy: float,
    one: np.ndarray,
    two: np.ndarray,
    *,
    root_count: int,
    residual_tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> NativeFciDavidsonOutput:
    """Solve lowest FCI eigenstates using native matrix-free Davidson."""
    library = _load_library()
    is_complex = np.iscomplexobj(one) or np.iscomplexobj(two)
    one_r = np.ascontiguousarray(np.real(one), dtype=np.float64)
    one_i = np.ascontiguousarray(np.imag(one), dtype=np.float64) if is_complex else None
    two_r = np.ascontiguousarray(np.real(two), dtype=np.float64)
    two_i = np.ascontiguousarray(np.imag(two), dtype=np.float64) if is_complex else None
    dim = math.comb(n_spatial, n_alpha) * math.comb(n_spatial, n_beta)
    energies = np.empty((root_count,), dtype=np.float64)
    vecs_r = np.empty((dim, root_count), dtype=np.float64)
    vecs_i = np.empty((dim, root_count), dtype=np.float64) if is_complex else None
    residuals = np.empty((root_count,), dtype=np.float64)
    converged_u8 = np.zeros((1,), dtype=np.uint8)
    det_bits = np.empty((dim,), dtype=np.uint64)
    status = ComputeStatus(
        library["phx_compute_fci_davidson"](
            n_spatial,
            n_alpha,
            n_beta,
            1 if is_complex else 0,
            core_energy,
            _ptr(one_r),
            0 if one_i is None else _ptr(one_i),
            _ptr(two_r),
            0 if two_i is None else _ptr(two_i),
            root_count,
            residual_tolerance,
            max_iterations,
            _ptr(energies),
            _ptr(vecs_r),
            0 if vecs_i is None else _ptr(vecs_i),
            _ptr(residuals),
            _ptr(converged_u8),
            _ptr(det_bits),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_fci_davidson")
    vecs: np.ndarray = vecs_r + 1j * vecs_i if vecs_i is not None else vecs_r
    return NativeFciDavidsonOutput(
        energies=energies,
        eigenvectors=vecs,
        residuals=residuals,
        converged=bool(converged_u8[0]),
        determinant_bits=det_bits,
    )


def phonon_rta_scatter(
    mesh_shape: npt.NDArray[np.int32],
    qpoint_indices: npt.NDArray[np.int32],
    qpoint_weights: npt.NDArray[np.float64],
    frequencies: npt.NDArray[np.float64],
    decay_vertices: npt.NDArray[np.complex128],
    coalescence_vertices: npt.NDArray[np.complex128],
    *,
    beta_hbar: float,
    broadening: float,
    parallelism: int = 1,
) -> NativePhononRtaOutput:
    """Compute 3-phonon RTA decay and coalescence scattering rates via worker pool."""
    library = _load_library()
    shape_c = np.ascontiguousarray(mesh_shape, dtype=np.int32)
    qidx_c = np.ascontiguousarray(qpoint_indices, dtype=np.int32)
    qw_c = np.ascontiguousarray(qpoint_weights, dtype=np.float64)
    freq_c = np.ascontiguousarray(frequencies, dtype=np.float64)
    dec_c = np.ascontiguousarray(decay_vertices, dtype=np.complex128)
    coal_c = np.ascontiguousarray(coalescence_vertices, dtype=np.complex128)
    qpoints, branches = freq_c.shape
    out_decay = np.empty((qpoints, branches), dtype=np.float64)
    out_coal = np.empty((qpoints, branches), dtype=np.float64)
    bal_num = _F64(0.0)
    bal_den = _F64(0.0)
    status = ComputeStatus(
        library["phx_compute_phonon_rta_scatter"](
            qpoints,
            branches,
            shape_c.size,
            _ptr(shape_c),
            _ptr(qidx_c),
            _ptr(qw_c),
            _ptr(freq_c),
            _ptr(dec_c),
            _ptr(coal_c),
            beta_hbar,
            broadening,
            parallelism,
            _ptr(out_decay),
            _ptr(out_coal),
            ctypes.byref(bal_num),
            ctypes.byref(bal_den),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_phonon_rta_scatter")
    return NativePhononRtaOutput(
        decay_rates=out_decay,
        coalescence_rates=out_coal,
        balance_numerator=bal_num.value,
        balance_denominator=bal_den.value,
    )


def phonon_ifc3_vertices(
    mesh_shape: npt.NDArray[np.int32],
    qpoint_indices: npt.NDArray[np.int32],
    fractional_q: npt.NDArray[np.float64],
    modes: npt.NDArray[np.complex128],
    atom_triplets: npt.NDArray[np.int32],
    translations: npt.NDArray[np.float64],
    ifc3_values: npt.NDArray[np.float64],
    *,
    parallelism: int = 1,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Transform real-space IFC3 tensors to 3-phonon mode vertices in parallel."""
    library = _load_library()
    shape_c = np.ascontiguousarray(mesh_shape, dtype=np.int32)
    qidx_c = np.ascontiguousarray(qpoint_indices, dtype=np.int32)
    fq_c = np.ascontiguousarray(fractional_q, dtype=np.float64)
    modes_c = np.ascontiguousarray(modes, dtype=np.complex128)
    trips_c = np.ascontiguousarray(atom_triplets, dtype=np.int32)
    trans_c = np.ascontiguousarray(translations, dtype=np.float64)
    vals_c = np.ascontiguousarray(ifc3_values, dtype=np.float64)
    qpoints, atom_count, _, branches = modes_c.shape
    n_triplets = trips_c.shape[0]
    out_decay = np.empty(
        (qpoints, branches, qpoints, branches, branches), dtype=np.complex128
    )
    out_coal = np.empty(
        (qpoints, branches, qpoints, branches, branches), dtype=np.complex128
    )
    status = ComputeStatus(
        library["phx_compute_phonon_ifc3_vertices"](
            qpoints,
            branches,
            atom_count,
            n_triplets,
            shape_c.size,
            _ptr(shape_c),
            _ptr(qidx_c),
            _ptr(fq_c),
            _ptr(modes_c),
            _ptr(trips_c),
            _ptr(trans_c),
            _ptr(vals_c),
            parallelism,
            _ptr(out_decay),
            _ptr(out_coal),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_phonon_ifc3_vertices")
    return out_decay, out_coal


def lattice_generator_table(
    coordinates: npt.NDArray[np.int32],
    site_perm: npt.NDArray[np.int32],
    local_map_offsets: npt.NDArray[np.int32],
    local_maps: npt.NDArray[np.int32],
    local_phases: npt.NDArray[np.complex128],
    fermionic_sites: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.complex128], int]:
    """Build hash-indexed monomial generator permutation and phase table."""
    library = _load_library()
    coords_c = np.ascontiguousarray(coordinates, dtype=np.int32)
    sperm_c = np.ascontiguousarray(site_perm, dtype=np.int32)
    loff_c = np.ascontiguousarray(local_map_offsets, dtype=np.int32)
    lmap_c = np.ascontiguousarray(local_maps, dtype=np.int32)
    lph_c = np.ascontiguousarray(local_phases, dtype=np.complex128)
    ferm_c = np.ascontiguousarray(fermionic_sites, dtype=np.int32)
    dim, n_sites = coords_c.shape
    out_perm = np.empty((dim,), dtype=np.int32)
    out_phases = np.empty((dim,), dtype=np.complex128)
    err_code = _I32(0)
    status = ComputeStatus(
        library["phx_compute_lattice_generator_table"](
            dim,
            n_sites,
            _ptr(coords_c),
            _ptr(sperm_c),
            _ptr(loff_c),
            _ptr(lmap_c),
            _ptr(lph_c),
            ferm_c.size,
            _ptr(ferm_c),
            _ptr(out_perm),
            _ptr(out_phases),
            ctypes.byref(err_code),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_lattice_generator_table")
    return out_perm, out_phases, err_code.value


def lattice_group_closure(
    gen_perms: npt.NDArray[np.int32],
    gen_phases: npt.NDArray[np.complex128],
    gen_chars: npt.NDArray[np.complex128],
    *,
    tolerance: float,
    max_group_order: int,
) -> NativeLatticeClosureOutput:
    """Close a finite monomial symmetry group via hash-indexed BFS."""
    library = _load_library()
    gp_c = np.ascontiguousarray(gen_perms, dtype=np.int32)
    gph_c = np.ascontiguousarray(gen_phases, dtype=np.complex128)
    gc_c = np.ascontiguousarray(gen_chars, dtype=np.complex128)
    n_gen, dim = gp_c.shape
    out_perms = np.empty((max_group_order, dim), dtype=np.int32)
    out_phases = np.empty((max_group_order, dim), dtype=np.complex128)
    out_chars = np.empty((max_group_order,), dtype=np.complex128)
    out_parent = np.empty((max_group_order,), dtype=np.int32)
    out_gen = np.empty((max_group_order,), dtype=np.int32)
    out_order = _I32(0)
    out_err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_lattice_group_closure"](
            dim,
            n_gen,
            _ptr(gp_c),
            _ptr(gph_c),
            _ptr(gc_c),
            tolerance,
            max_group_order,
            _ptr(out_perms),
            _ptr(out_phases),
            _ptr(out_chars),
            _ptr(out_parent),
            _ptr(out_gen),
            ctypes.byref(out_order),
            ctypes.byref(out_err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_lattice_group_closure")
    order = out_order.value
    return NativeLatticeClosureOutput(
        perms=out_perms[:order].copy(),
        phases=out_phases[:order].copy(),
        chars=out_chars[:order].copy(),
        word_parent=out_parent[:order].copy(),
        word_gen=out_gen[:order].copy(),
        group_order=order,
        error_code=out_err.value,
    )


def lattice_orbit_projector(
    perms: npt.NDArray[np.int32],
    phases: npt.NDArray[np.complex128],
    chars: npt.NDArray[np.complex128],
    *,
    tolerance: float,
    max_orbit_dim: int,
) -> NativeLatticeOrbitOutput:
    """Build sparse orbit sector projector from closed symmetry group action."""
    library = _load_library()
    p_c = np.ascontiguousarray(perms, dtype=np.int32)
    ph_c = np.ascontiguousarray(phases, dtype=np.complex128)
    ch_c = np.ascontiguousarray(chars, dtype=np.complex128)
    group_order, dim = p_c.shape
    out_r2o = np.empty((dim,), dtype=np.int32)
    out_emb = np.empty((dim,), dtype=np.complex128)
    cap = min(max_orbit_dim, dim)
    out_reps = np.empty((cap,), dtype=np.int32)
    out_sizes = np.empty((cap,), dtype=np.int32)
    out_odim = _I32(0)
    out_err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_lattice_orbit_projector"](
            dim,
            group_order,
            _ptr(p_c),
            _ptr(ph_c),
            _ptr(ch_c),
            tolerance,
            max_orbit_dim,
            _ptr(out_r2o),
            _ptr(out_emb),
            _ptr(out_reps),
            _ptr(out_sizes),
            ctypes.byref(out_odim),
            ctypes.byref(out_err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_lattice_orbit_projector")
    odim = out_odim.value
    return NativeLatticeOrbitOutput(
        raw_to_orbit=out_r2o,
        embedding=out_emb,
        rep_raw_indices=out_reps[:odim].copy(),
        orbit_sizes=out_sizes[:odim].copy(),
        orbit_dim=odim,
        error_code=out_err.value,
    )


def lattice_product_table(
    perms: npt.NDArray[np.int32],
    phases: npt.NDArray[np.complex128],
    *,
    tolerance: float,
) -> tuple[npt.NDArray[np.int32], bool]:
    """Compute hash-indexed multiplication table of a closed monomial action."""
    library = _load_library()
    p_c = np.ascontiguousarray(perms, dtype=np.int32)
    ph_c = np.ascontiguousarray(phases, dtype=np.complex128)
    group_order, dim = p_c.shape
    out_table = np.empty((group_order, group_order), dtype=np.int32)
    out_ok = _I32(0)
    status = ComputeStatus(
        library["phx_compute_lattice_product_table"](
            dim,
            group_order,
            _ptr(p_c),
            _ptr(ph_c),
            tolerance,
            _ptr(out_table),
            ctypes.byref(out_ok),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_lattice_product_table")
    return out_table, bool(out_ok.value)


def lattice_irrep_cocycle(
    mult_table: npt.NDArray[np.int32],
    matrices: npt.NDArray[np.complex128],
    antiunitary_flags: npt.NDArray[np.bool_],
    *,
    is_projective: bool,
    tolerance: float,
) -> NativeLatticeCocycleOutput:
    """Verify twisted linear/projective corepresentation cocycle identities."""
    library = _load_library()
    mt_c = np.ascontiguousarray(mult_table, dtype=np.int32)
    mat_c = np.ascontiguousarray(matrices, dtype=np.complex128)
    anti_c = np.ascontiguousarray(antiunitary_flags, dtype=np.uint8)
    group_order, irrep_dim, _ = mat_c.shape
    out_cocycle = np.empty((group_order, group_order), dtype=np.complex128)
    out_max_res = _F64(0.0)
    out_max_mod = _F64(0.0)
    out_coc_res = _F64(0.0)
    out_err = _I32(0)
    status = ComputeStatus(
        library["phx_compute_lattice_irrep_cocycle"](
            group_order,
            irrep_dim,
            _ptr(mt_c),
            _ptr(mat_c),
            _ptr(anti_c),
            1 if is_projective else 0,
            tolerance,
            _ptr(out_cocycle),
            ctypes.byref(out_max_res),
            ctypes.byref(out_max_mod),
            ctypes.byref(out_coc_res),
            ctypes.byref(out_err),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_lattice_irrep_cocycle")
    return NativeLatticeCocycleOutput(
        cocycle=out_cocycle,
        max_residual=out_max_res.value,
        max_modulus_error=out_max_mod.value,
        cocycle_residual=out_coc_res.value,
        error_code=out_err.value,
    )


def lattice_gram_schmidt(
    projector: npt.NDArray[np.complex128],
    *,
    multiplicity: int,
    tolerance: float,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.int32], int]:
    """Deterministic column-pivoted Gram-Schmidt with positive-real gauge."""
    library = _load_library()
    proj_c = np.ascontiguousarray(projector, dtype=np.complex128)
    dim = proj_c.shape[0]
    out_seeds = np.empty((dim, multiplicity), dtype=np.complex128)
    out_pivots = np.empty((multiplicity,), dtype=np.int32)
    out_found = _I32(0)
    status = ComputeStatus(
        library["phx_compute_lattice_gram_schmidt"](
            dim,
            multiplicity,
            _ptr(proj_c),
            tolerance,
            _ptr(out_seeds),
            _ptr(out_pivots),
            ctypes.byref(out_found),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_lattice_gram_schmidt")
    found = out_found.value
    return out_seeds[:, :found].copy(), out_pivots[:found].copy(), found


__all__ = [
    "NativeFciDavidsonOutput",
    "NativeLatticeClosureOutput",
    "NativeLatticeCocycleOutput",
    "NativeLatticeOrbitOutput",
    "NativePhononRtaOutput",
    "fci_build_hamiltonian",
    "fci_davidson",
    "fci_matvec",
    "lattice_generator_table",
    "lattice_gram_schmidt",
    "lattice_group_closure",
    "lattice_irrep_cocycle",
    "lattice_orbit_projector",
    "lattice_product_table",
    "phonon_ifc3_vertices",
    "phonon_rta_scatter",
    "quantum_domain_compute_available",
]
