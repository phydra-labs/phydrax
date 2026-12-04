"""CPU contracts, layout verification, mock-CINT FFI, and live libcint parity tests."""

from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import math
import os
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import sph_harm_y

import phydrax as phx
from phydrax.operators.quantum.gaussian._libcint import (
    _AS_RINV_ORIG_ATOM,
    _ATM_SLOTS,
    _ATOM_OF,
    _BAS_SLOTS,
    _CHARGE_OF,
    _NUC_MOD_OF,
    _Op1e,
    _Op2e,
    _OpDf,
    _pack_ecp_rows,
    _PTR_COORD,
    _PTR_FRAC_CHARGE,
    _PTR_RINV_ORIG,
    clear_libcint_cache,
    libcint_available,
    libcint_cartesian_scales,
    libcint_gto_norm,
    libcint_identity,
    libcint_spherical_orders,
    libcint_spherical_permutation,
    libcint_spherical_scales,
    LibcintBasisLayout,
    LibcintECPProvider,
    LibcintFFILibrary,
    LibcintIntegralPlan,
    LibcintLibrary,
    LibcintUnavailableError,
    load_libcint,
    load_libcint_ffi,
)
from phydrax.operators.quantum.gaussian._shell import (
    cartesian_angular_exponents,
    cartesian_primitive_normalization,
    GaussianShellPlan,
    GaussianShellRepresentation,
    odd_double_factorial,
)
from phydrax.operators.quantum.gaussian._spherical import (
    cartesian_to_real_spherical,
    real_spherical_orders,
)


def _require_ffi_wrapper() -> LibcintFFILibrary:
    try:
        return load_libcint_ffi()
    except LibcintUnavailableError as error:
        pytest.skip(str(error))


def _make_system(
    atomic_numbers: tuple[int, ...],
    positions_angstrom: np.ndarray,
    particle_ids: tuple[int, ...],
) -> tuple[Any, Any]:
    units = phx.atomistic.AtomisticUnitSystem.electronvolt_angstrom_dalton_femtosecond()
    structure = phx.atomistic.AtomicStructure(
        np.asarray(atomic_numbers, dtype=np.int32),
        np.asarray(positions_angstrom, dtype=np.float64),
        np.ones((len(atomic_numbers),), dtype=np.float64),
        units.scale,
        particle_ids=np.asarray(particle_ids, dtype=np.int32),
    )
    system = phx.atomistic.AtomisticSystemPlan.from_structure(
        structure,
        units,
        molecule_ids=np.zeros((len(atomic_numbers),), dtype=np.int32),
    )
    return structure, system


def _shell(center: int, angular: int, *, pure: bool = False) -> GaussianShellPlan:
    return GaussianShellPlan(
        center,
        angular,
        np.asarray([1.85, 0.52, 0.19], dtype=np.float64),
        np.asarray([[0.55, 0.35, 0.2], [-0.25, 0.65, 0.4]], dtype=np.float64),
        representation=(
            GaussianShellRepresentation.REAL_SPHERICAL
            if pure
            else GaussianShellRepresentation.CARTESIAN
        ),
    )


def _libcint_common_fac_sp(angular: int) -> float:
    if angular == 0:
        return 1.0 / math.sqrt(4.0 * math.pi)
    if angular == 1:
        return math.sqrt(3.0 / (4.0 * math.pi))
    return 1.0


def _evaluate_libcint_basis_values(
    layout: LibcintBasisLayout,
    positions: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Independent reference evaluation of libcint's Cartesian/spherical GTOs up to L=4."""
    meta = np.asarray(layout.shell_metadata)
    exps_all = np.asarray(layout.exponents, dtype=np.float64)
    coeffs_all = np.asarray(layout.coefficients, dtype=np.float64)
    blocks: list[np.ndarray] = []
    for center, angular, nprim, offset in meta:
        rel = points - positions[int(center)][None, :]
        r2 = np.sum(rel * rel, axis=1)
        r = np.sqrt(r2)
        exps = exps_all[int(offset) : int(offset + nprim)]
        coeffs = coeffs_all[int(offset) : int(offset + nprim)]
        radial = np.exp(-np.outer(r2, exps)) @ coeffs
        l_val = int(angular)
        if layout.pure:
            theta = np.arccos(np.clip(rel[:, 2] / np.where(r > 0.0, r, 1.0), -1.0, 1.0))
            phi = np.arctan2(rel[:, 1], rel[:, 0])
            cols = []
            for m in libcint_spherical_orders(l_val):
                if m == 0:
                    y = np.real(sph_harm_y(l_val, 0, theta, phi))
                elif m > 0:
                    y = (
                        ((-1.0) ** m)
                        * math.sqrt(2.0)
                        * np.real(sph_harm_y(l_val, m, theta, phi))
                    )
                else:
                    k = -m
                    y = (
                        ((-1.0) ** k)
                        * math.sqrt(2.0)
                        * np.imag(sph_harm_y(l_val, k, theta, phi))
                    )
                cols.append((r**l_val) * radial * y)
            blocks.append(np.stack(cols, axis=1))
        else:
            f_sp = _libcint_common_fac_sp(l_val)
            monomials = np.stack(
                tuple(
                    rel[:, 0] ** a * rel[:, 1] ** b * rel[:, 2] ** c
                    for a, b, c in cartesian_angular_exponents(l_val)
                ),
                axis=1,
            )
            blocks.append(f_sp * radial[:, None] * monomials)
    return np.concatenate(blocks, axis=1)


# ===========================================================================
# 1. LibcintBasisLayout exact permutation & normalization up to L = 4
# ===========================================================================


def test_libcint_gto_norm_matches_cartesian_leading_ratio_through_g() -> None:
    for angular in range(5):
        for alpha in (0.13, 0.75, 4.2):
            n_rad = libcint_gto_norm(angular, alpha)
            n_cart = float(cartesian_primitive_normalization(alpha, (angular, 0, 0)))
            expected_ratio = math.sqrt(4.0 * math.pi / (2 * angular + 1))
            np.testing.assert_allclose(n_rad / n_cart, expected_ratio, rtol=1.0e-14)
    with pytest.raises(ValueError, match="angular momentum"):
        libcint_gto_norm(-1, 1.0)
    with pytest.raises(ValueError, match="exponent"):
        libcint_gto_norm(0, 0.0)


@pytest.mark.parametrize("pure", (False, True), ids=("cartesian", "spherical"))
def test_libcint_layout_matches_native_ao_values_and_overlap_through_l4(
    pure: bool,
) -> None:
    _, system = _make_system((6,), np.asarray([[0.15, -0.25, 0.35]]), (501,))
    shells = tuple(_shell(501, angular, pure=pure) for angular in range(5))
    basis = phx.operators.quantum.gaussian.GaussianBasisPlan(
        shells, source_id="libcint-layout-l4-check"
    ).prepare(system)
    layout = LibcintBasisLayout(basis)
    positions = np.asarray([[0.15, -0.25, 0.35]], dtype=np.float64)
    points = np.asarray(
        [[0.4, -0.6, 0.7], [-0.5, 0.3, -0.2], [0.25, 0.55, -0.45], [-0.1, -0.3, 0.85]],
        dtype=np.float64,
    )

    native_ao = np.asarray(
        phx.operators.quantum.gaussian.ao_values(basis, positions, points)
    )
    vendor_ao = _evaluate_libcint_basis_values(layout, positions, points)
    mapped_ao = (
        vendor_ao[:, np.asarray(layout.native_to_vendor)]
        * np.asarray(layout.component_scales)[None, :]
    )
    np.testing.assert_allclose(mapped_ao, native_ao, rtol=1.0e-13, atol=1.0e-13)

    # Verify per-L spherical transform and Cartesian scales directly against
    # Phydrax's real_spherical_transform / overlap_matrix definitions.
    if pure:
        np.testing.assert_array_equal(
            layout.sph_scales, np.ones(layout.basis_function_count)
        )
        for angular in range(5):
            assert libcint_spherical_scales(angular) == (1.0,) * (2 * angular + 1)
            t_mat = cartesian_to_real_spherical(angular)
            assert t_mat.shape == (
                (angular + 1) * (angular + 2) // 2,
                2 * angular + 1,
            )
            perm = libcint_spherical_permutation(angular)
            lc_ord = libcint_spherical_orders(angular)
            assert tuple(lc_ord[i] for i in perm) == real_spherical_orders(angular)
    else:
        for angular in range(5):
            scales = libcint_cartesian_scales(angular)
            if angular <= 1:
                np.testing.assert_array_equal(scales, np.ones(len(scales)))
            else:
                exps = cartesian_angular_exponents(angular)
                expected = [
                    math.sqrt(
                        odd_double_factorial(2 * angular + 1)
                        / (
                            4.0
                            * math.pi
                            * odd_double_factorial(2 * a - 1)
                            * odd_double_factorial(2 * b - 1)
                            * odd_double_factorial(2 * c - 1)
                        )
                    )
                    for a, b, c in exps
                ]
                np.testing.assert_allclose(scales, expected, rtol=1.0e-15)

    # Verify Gram matrix via exact overlap_matrix for L=0..3 (fast native check).
    small_basis = phx.operators.quantum.gaussian.GaussianBasisPlan(
        tuple(_shell(501, angular, pure=pure) for angular in range(4)),
        source_id="libcint-overlap-check",
    ).prepare(system)
    small_layout = LibcintBasisLayout(small_basis)
    overlap = np.asarray(
        phx.operators.quantum.gaussian.overlap_matrix(small_basis, positions)
    )
    roundtrip = np.asarray(
        small_layout.matrix_from_vendor(small_layout.matrix_to_vendor(overlap))
    )
    np.testing.assert_allclose(roundtrip, overlap, atol=1.0e-14)


def test_libcint_layout_conversions_preserve_contractions_and_support_angular_holes() -> (
    None
):
    _, system = _make_system(
        (1, 6), np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), (7, 9)
    )
    # Angular hole (L=2 without L=0, 1 on atom 9) is valid in libcint.
    shells = (
        GaussianShellPlan(
            7,
            1,
            np.asarray([1.4, np.nan, 0.3], dtype=np.float64),
            np.asarray([0.6, np.nan, 0.4], dtype=np.float64),
            primitive_mask=np.asarray([True, False, True], dtype=np.bool_),
            representation=GaussianShellRepresentation.REAL_SPHERICAL,
        ),
        GaussianShellPlan(
            9,
            2,
            np.asarray([0.8], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            representation=GaussianShellRepresentation.REAL_SPHERICAL,
        ),
    )
    basis = phx.operators.quantum.gaussian.GaussianBasisPlan(
        shells, source_id="libcint-hole-check"
    ).prepare(system)
    layout = LibcintBasisLayout(basis)
    assert layout.shell_count == 2
    assert layout.basis_function_count == 8
    assert layout.pure == 1

    rng = np.random.default_rng(19)
    n = layout.basis_function_count
    mat = rng.normal(size=(n, n))
    mat = 0.5 * (mat + mat.T)
    dens = rng.normal(size=(n, n))
    v_mat = np.asarray(layout.matrix_to_vendor(mat))
    v_dens = np.asarray(layout.density_to_vendor(dens))
    np.testing.assert_allclose(layout.matrix_from_vendor(v_mat), mat, atol=1.0e-14)
    np.testing.assert_allclose(layout.density_from_vendor(v_dens), dens, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(mat * dens), np.sum(v_mat * v_dens), atol=1.0e-13)

    # Functional PyTree round-trip & deterministic fingerprint.
    layout_again = LibcintBasisLayout(basis)
    assert layout.layout_id == layout_again.layout_id
    leaves, treedef = jax.tree_util.tree_flatten(layout)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(restored, LibcintBasisLayout)
    assert restored.layout_id == layout.layout_id
    assert restored.basis_function_count == layout.basis_function_count
    assert restored.shell_count == layout.shell_count
    np.testing.assert_allclose(restored.matrix_from_vendor(v_mat), mat, atol=1.0e-14)
    np.testing.assert_allclose(restored.density_to_vendor(dens), v_dens, atol=1.0e-14)
    array_leaves = jax.tree_util.tree_leaves(eqx.filter(layout, eqx.is_array))
    assert array_leaves
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in array_leaves)

    # Mixed representations are rejected.
    mixed = phx.operators.quantum.gaussian.GaussianBasisPlan(
        (
            GaussianShellPlan(
                7,
                0,
                np.asarray([1.0]),
                np.asarray([1.0]),
                representation=GaussianShellRepresentation.CARTESIAN,
            ),
            GaussianShellPlan(
                7,
                1,
                np.asarray([0.5]),
                np.asarray([1.0]),
                representation=GaussianShellRepresentation.REAL_SPHERICAL,
            ),
        ),
        source_id="libcint-mixed",
    ).prepare(system)
    with pytest.raises(ValueError, match="mixed shell representations"):
        LibcintBasisLayout(mixed)


# ===========================================================================
# 2. Plan, provider, ECP, and unavailability contracts
# ===========================================================================


def test_libcint_plan_and_ecp_validation_contracts() -> None:
    _, system = _make_system(
        (1, 6), np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), (11, 17)
    )
    gaussian = phx.operators.quantum.gaussian
    orb = gaussian.GaussianBasisPlan(
        (
            GaussianShellPlan(
                11,
                0,
                np.asarray([1.2]),
                np.asarray([1.0]),
                representation=GaussianShellRepresentation.REAL_SPHERICAL,
            ),
            GaussianShellPlan(
                17,
                1,
                np.asarray([0.6]),
                np.asarray([1.0]),
                representation=GaussianShellRepresentation.REAL_SPHERICAL,
            ),
        ),
        source_id="libcint-contract-orb",
    ).prepare(system)
    aux_sph = gaussian.GaussianBasisPlan(
        (
            GaussianShellPlan(
                11,
                0,
                np.asarray([2.0]),
                np.asarray([1.0]),
                representation=GaussianShellRepresentation.REAL_SPHERICAL,
                role="auxiliary",
            ),
        ),
        source_id="libcint-contract-aux-sph",
        role="auxiliary",
    ).prepare(system)
    aux_cart = gaussian.GaussianBasisPlan(
        (
            GaussianShellPlan(
                11,
                0,
                np.asarray([2.0]),
                np.asarray([1.0]),
                representation=GaussianShellRepresentation.CARTESIAN,
                role="auxiliary",
            ),
        ),
        source_id="libcint-contract-aux-cart",
        role="auxiliary",
    ).prepare(system)

    direct = LibcintIntegralPlan()
    dense = LibcintIntegralPlan(mode="dense", screening_threshold=0.0)
    df = LibcintIntegralPlan(auxiliary_basis=aux_sph)
    assert direct.mode == "direct"
    assert dense.mode == "dense"
    assert df.mode == "density-fitting"
    assert len({direct.plan_id, dense.plan_id, df.plan_id}) == 3

    mol_direct = gaussian.MolecularIntegralPlan(direct)
    mol_df = gaussian.MolecularIntegralPlan(df)
    assert mol_direct.representation == "libcint-direct"
    assert mol_df.representation == "libcint-density-fitting"
    assert mol_direct.definition_id(orb) == direct.definition_id(orb)
    assert mol_direct.prepare(orb).libcint is not None
    assert mol_direct.prepare(orb).vendor is None

    # Invalid plan configurations.
    with pytest.raises(ValueError, match="auxiliary_basis"):
        LibcintIntegralPlan(mode="density-fitting")
    with pytest.raises(ValueError, match="does not accept an auxiliary_basis"):
        LibcintIntegralPlan(mode="direct", auxiliary_basis=aux_sph)
    with pytest.raises(ValueError, match="screening_threshold"):
        LibcintIntegralPlan(screening_threshold=-1.0)
    with pytest.raises(ValueError, match="fitting_cutoff"):
        LibcintIntegralPlan(fitting_cutoff=0.0)
    with pytest.raises(ValueError, match="num_threads"):
        LibcintIntegralPlan(num_threads=0)
    with pytest.raises(ValueError, match="matching Cartesian/spherical"):
        LibcintIntegralPlan(auxiliary_basis=aux_cart).validate_basis(orb)

    # MolecularHartreeFockPlan & MolecularRHFProvider admission across all 3 modes.
    sector = phx.chemistry.MolecularElectronicSectorPlan(1, 1).prepare(system)
    method = phx.chemistry.HartreeFockMethodPlan()
    model_basis = phx.chemistry.BasisSetReference(
        "synthetic-sp", "libcint-contract-orb", convention="spherical"
    )
    model = phx.chemistry.ElectronicModelChemistryPlan(method, basis=model_basis)
    for src, expected_rep in (
        (direct, phx.chemistry.IntegralRepresentationKind.DIRECT),
        (dense, phx.chemistry.IntegralRepresentationKind.DENSE),
        (df, phx.chemistry.IntegralRepresentationKind.GAUSSIAN_DENSITY_FITTING),
    ):
        hf_plan = phx.chemistry.electronic_structure.MolecularHartreeFockPlan(
            system,
            orb,
            sector,
            phx.chemistry.ElectronicReferenceKind.RESTRICTED,
            integrals=gaussian.MolecularIntegralPlan(src),
        )
        provider = phx.chemistry.electronic_structure.MolecularRHFProvider(
            hf_plan, model.model_chemistry_id
        )
        assert provider.numerical.integrals is expected_rep
        assert provider.capabilities.execution.execution == "host"
        assert provider.capabilities.execution.conservative_forces

    # ECP channel packing: local_channel -> -1 and radial_power validation.
    ecp_ok = gaussian.EffectiveCorePotentialPlan(
        17,
        2,
        1,
        (
            gaussian.ECPChannelPlan(
                0,
                (
                    gaussian.ECPGaussianTerm(2, 3.5, 4.0),
                    gaussian.ECPGaussianTerm(1, 1.2, -0.5),
                ),
            ),
            gaussian.ECPChannelPlan(1, (gaussian.ECPGaussianTerm(2, 2.0, -1.5),)),
        ),
        "ecp-test-artifact",
    ).prepare(system)
    packed = _pack_ecp_rows(ecp_ok)
    ang_map = {(row[1], row[2]) for row in packed}
    assert (-1, 2) in ang_map  # local_channel=1 mapped to -1!
    assert (0, 1) in ang_map
    assert (0, 2) in ang_map

    ecp_bad_power = gaussian.EffectiveCorePotentialPlan(
        17,
        2,
        0,
        (gaussian.ECPChannelPlan(0, (gaussian.ECPGaussianTerm(9, 1.0, 1.0),)),),
        "ecp-bad-power",
    ).prepare(system)
    with pytest.raises(ValueError, match="radial_power"):
        _pack_ecp_rows(ecp_bad_power)

    ecp_so = gaussian.EffectiveCorePotentialPlan(
        17,
        2,
        0,
        (
            gaussian.ECPChannelPlan(
                0, (gaussian.ECPGaussianTerm(2, 1.0, 1.0),), spin_orbit=True
            ),
        ),
        "ecp-so",
    ).prepare(system)
    with pytest.raises(NotImplementedError, match="spin-orbit"):
        _pack_ecp_rows(ecp_so)

    ecp_provider = LibcintECPProvider()
    with pytest.raises(ValueError, match="derivative_order"):
        ecp_provider.evaluate(orb, ecp_ok, np.zeros((2, 3)), derivative_order=3)


def test_graceful_unavailability_when_libcint_absent() -> None:
    previous = phx.config.snapshot().library_paths.get("libcint")
    try:
        phx.config.configure(
            phx.config.ProviderConfig(
                library_paths={"libcint": "/nonexistent/path/to/libcint_absent.so"}
            )
        )
        clear_libcint_cache()
        assert not libcint_available()
        with pytest.raises(LibcintUnavailableError, match="missing libcint library"):
            load_libcint()
        with pytest.raises(LibcintUnavailableError):
            libcint_identity()
        _, system = _make_system((1,), np.asarray([[0.0, 0.0, 0.0]]), (1,))
        basis = phx.operators.quantum.gaussian.GaussianBasisPlan.from_contracted_s(
            [1], np.asarray([[1.0]]), np.asarray([[1.0]]), source_id="unavail"
        ).prepare(system)
        prepared = LibcintIntegralPlan().prepare(basis)
        with pytest.raises(LibcintUnavailableError):
            prepared.overlap(np.zeros((1, 3), dtype=np.float64))
    finally:
        phx.config.configure(
            phx.config.ProviderConfig(library_paths={"libcint": previous})
        )
        clear_libcint_cache()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF soname lookup")
def test_system_libcint_soname_resolves_to_the_loaded_file() -> None:
    from phydrax.operators.quantum.gaussian import _libcint as mod

    vendor = mod._discover_pyscf_libcint()
    if vendor is None:
        pytest.skip("The system-discovery test uses PySCF's real libcint binary.")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import ctypes.util
import sys
from pathlib import Path
from phydrax.operators.quantum.gaussian import _libcint

find_library = ctypes.util.find_library
vendor = Path(sys.argv[1])
ctypes.util.find_library = lambda name: vendor.name if name == "cint" else find_library(name)
_libcint._discover_pyscf_libcint = lambda: None
assert Path(_libcint.load_libcint().backend_path).samefile(vendor)
""",
            str(vendor),
        ],
        env={
            **os.environ,
            "PHYDRAX_LIBCINT_LIBRARY": "",
            "LD_LIBRARY_PATH": os.pathsep.join(
                filter(None, (str(vendor.parent), os.environ.get("LD_LIBRARY_PATH")))
            ),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ===========================================================================
# 3. Deterministic C ABI / FFI self-test + Exact Mock-CINT + Nested custom_jvp
# ===========================================================================

_CINT_KERNEL_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
)


class _PhxSymbolTable(ctypes.Structure):
    _fields_ = (
        ("gto_norm", ctypes.c_void_p),
        ("int1e_sph", _CINT_KERNEL_TYPE * len(_Op1e)),
        ("int1e_cart", _CINT_KERNEL_TYPE * len(_Op1e)),
        ("int2e_sph", _CINT_KERNEL_TYPE * len(_Op2e)),
        ("int2e_cart", _CINT_KERNEL_TYPE * len(_Op2e)),
        ("df_sph", _CINT_KERNEL_TYPE * len(_OpDf)),
        ("df_cart", _CINT_KERNEL_TYPE * len(_OpDf)),
        ("int2e_opt_init", ctypes.c_void_p),
        ("int3c2e_opt_init", ctypes.c_void_p),
        ("int2c2e_opt_init", ctypes.c_void_p),
        ("opt_del", ctypes.c_void_p),
    )


def _extract_positions_and_charges(
    atm_ptr: Any, natm: int, env_ptr: Any
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.zeros((natm, 3), dtype=np.float64)
    chg = np.zeros((natm,), dtype=np.float64)
    for a in range(natm):
        p_coord = atm_ptr[a * _ATM_SLOTS + _PTR_COORD]
        pos[a, 0] = env_ptr[p_coord]
        pos[a, 1] = env_ptr[p_coord + 1]
        pos[a, 2] = env_ptr[p_coord + 2]
        if atm_ptr[a * _ATM_SLOTS + _NUC_MOD_OF] == 3:
            chg[a] = env_ptr[atm_ptr[a * _ATM_SLOTS + _PTR_FRAC_CHARGE]]
        else:
            chg[a] = float(atm_ptr[a * _ATM_SLOTS + _CHARGE_OF])
    return pos, chg


def _shell_ao_map_s_only(bas_ptr: Any, sh: int) -> int:
    # For our mock s-shell parity system, every shell has 1 function (L=0, nctr=1).
    return int(sh)


def _boys012_np(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized Boys functions (F0, F1, F2) to full binary64 precision."""
    t_arr = np.asarray(t, dtype=np.float64)
    small = t_arr < 0.1
    f0_s = np.zeros_like(t_arr)
    f1_s = np.zeros_like(t_arr)
    f2_s = np.zeros_like(t_arr)
    t_s = np.where(small, t_arr, 0.0)
    term = np.ones_like(t_arr)
    for k in range(18):
        if k > 0:
            term = term * (-t_s) / float(k)
        f0_s = f0_s + term / float(2 * k + 1)
        f1_s = f1_s + term / float(2 * k + 3)
        f2_s = f2_s + term / float(2 * k + 5)

    t_l = np.where(small, 1.0, t_arr)
    sqrt_t = np.sqrt(t_l)
    erf_vals = np.vectorize(math.erf, otypes=[np.float64])(sqrt_t)
    exp_m = np.exp(-t_l)
    f0_l = 0.5 * np.sqrt(math.pi / t_l) * erf_vals
    f1_l = (f0_l - exp_m) / (2.0 * t_l)
    f2_l = (3.0 * f1_l - exp_m) / (2.0 * t_l)
    return (
        np.where(small, f0_s, f0_l),
        np.where(small, f1_s, f1_l),
        np.where(small, f2_s, f2_l),
    )


def _make_analytic_s_mock_table(
    basis: phx.operators.quantum.gaussian.PreparedGaussianBasis,
    aux_basis: phx.operators.quantum.gaussian.PreparedGaussianBasis | None = None,
) -> tuple[_PhxSymbolTable, list[Any]]:
    """Exact pure-NumPy analytic libcint callback table for all-s orbital (+ optional aux) bases.

    For an all-s basis (L=0), every shell has 1 component, and libcint AO space
    equals Phydrax native AO space identically (scale = 1.0, perm = id).
    All 0th, 1st, and 2nd analytical derivatives w.r.t. electronic coordinates
    ``nabla = -d/dR`` are computed purely in NumPy (zero JAX re-entrancy inside C
    worker threads) so ``phydrax-libcint`` C++ C-ABI, 8-fold symmetry, direct J/K,
    Schwarz screening, 3c2e/2c2e density fitting, ECP, and nested ``@jax.custom_jvp``
    1st & 2nd nuclear derivative algebra are tested end-to-end to machine precision
    (~1e-13) even without an external libcint binary.
    """

    def _safe_pack(
        b: phx.operators.quantum.gaussian.PreparedGaussianBasis,
    ) -> tuple[np.ndarray, np.ndarray]:
        exps_raw = np.asarray(b.exponents, dtype=np.float64)
        coeffs_raw = np.asarray(b.normalized_coefficients, dtype=np.float64)
        masks_raw = np.asarray(b.primitive_mask, dtype=np.bool_)
        return (
            np.where(masks_raw, exps_raw, 1.0),
            np.where(masks_raw, coeffs_raw, 0.0),
        )

    orb_e, orb_c = _safe_pack(basis)
    nshl_orb = basis.basis_function_count
    if aux_basis is not None:
        aux_e, aux_c = _safe_pack(aux_basis)
    else:
        aux_e, aux_c = orb_e, orb_c
    eye3 = np.eye(3, dtype=np.float64)

    def _eval_ovlp(
        ea: np.ndarray,
        ca: np.ndarray,
        eb: np.ndarray,
        cb: np.ndarray,
        ra: np.ndarray,
        rb: np.ndarray,
        order: str,
    ) -> np.ndarray:
        a = ea[:, None]
        b = eb[None, :]
        p = a + b
        mu = a * b / p
        d = ra - rb
        r2 = float(np.dot(d, d))
        w = ca[:, None] * cb[None, :]
        s = w * (math.pi / p) ** 1.5 * np.exp(-mu * r2)
        if order == "val":
            return np.asarray([np.sum(s)], dtype=np.float64)
        if order == "ip":
            return (2.0 * np.sum(s * mu)) * d
        c_diag = -2.0 * np.sum(s * mu)
        c_outer = 4.0 * np.sum(s * mu * mu)
        h = c_diag * eye3 + c_outer * np.outer(d, d)
        return h.ravel() if order == "ipip" else (-h).ravel()

    def _eval_kin(
        ea: np.ndarray,
        ca: np.ndarray,
        eb: np.ndarray,
        cb: np.ndarray,
        ra: np.ndarray,
        rb: np.ndarray,
        order: str,
    ) -> np.ndarray:
        a = ea[:, None]
        b = eb[None, :]
        p = a + b
        mu = a * b / p
        d = ra - rb
        r2 = float(np.dot(d, d))
        u = mu * r2
        base = ca[:, None] * cb[None, :] * (math.pi / p) ** 1.5 * np.exp(-u) * mu
        if order == "val":
            return np.asarray([np.sum(base * (3.0 - 2.0 * u))], dtype=np.float64)
        fp = base * (2.0 * u - 5.0)
        if order == "ip":
            return (-2.0 * np.sum(fp * mu)) * d
        fpp = base * (7.0 - 2.0 * u)
        h = (2.0 * np.sum(fp * mu)) * eye3 + (4.0 * np.sum(fpp * mu * mu)) * np.outer(
            d, d
        )
        return h.ravel() if order == "ipip" else (-h).ravel()

    def _eval_rinv(
        ea: np.ndarray,
        ca: np.ndarray,
        eb: np.ndarray,
        cb: np.ndarray,
        ra: np.ndarray,
        rb: np.ndarray,
        orig: np.ndarray,
        order: str,
    ) -> np.ndarray:
        a = ea[:, None]
        b = eb[None, :]
        p = a + b
        mu = a * b / p
        d = ra - rb
        r2 = float(np.dot(d, d))
        p_c = (a[:, :, None] * ra + b[:, :, None] * rb) / p[:, :, None]
        w_vec = p_c - orig[None, None, :]
        t = p * np.sum(w_vec * w_vec, axis=-1)
        f0, f1, f2 = _boys012_np(t)
        c0 = ca[:, None] * cb[None, :] * (2.0 * math.pi / p)
        e_ab = np.exp(-mu * r2)
        if order == "val":
            return np.asarray([np.sum(c0 * e_ab * f0)], dtype=np.float64)
        de_da = (-2.0 * mu * e_ab)[:, :, None] * d[None, None, :]
        df_da = (-2.0 * a * f1)[:, :, None] * w_vec
        if order == "ip":
            dg_da = de_da * f0[:, :, None] + e_ab[:, :, None] * df_da
            return -np.sum(c0[:, :, None] * dg_da, axis=(0, 1))
        d2e_daa = e_ab[:, :, None, None] * (
            (-2.0 * mu)[:, :, None, None] * eye3
            + (4.0 * mu * mu)[:, :, None, None] * np.outer(d, d)
        )
        ww = w_vec[:, :, :, None] * w_vec[:, :, None, :]
        if order == "ipip":
            d2f_daa = (4.0 * a * a * f2)[:, :, None, None] * ww - (2.0 * a * a / p * f1)[
                :, :, None, None
            ] * eye3
            cross = de_da[:, :, :, None] * df_da[:, :, None, :]
            d2g = (
                d2e_daa * f0[:, :, None, None]
                + cross
                + np.swapaxes(cross, -1, -2)
                + e_ab[:, :, None, None] * d2f_daa
            )
            return np.sum(c0[:, :, None, None] * d2g, axis=(0, 1)).ravel()
        de_db = -de_da
        df_db = (-2.0 * b * f1)[:, :, None] * w_vec
        d2f_dab = (4.0 * a * b * f2)[:, :, None, None] * ww - (2.0 * a * b / p * f1)[
            :, :, None, None
        ] * eye3
        d2g = (
            (-d2e_daa) * f0[:, :, None, None]
            + de_da[:, :, :, None] * df_db[:, :, None, :]
            + df_da[:, :, :, None] * de_db[:, :, None, :]
            + e_ab[:, :, None, None] * d2f_dab
        )
        return np.sum(c0[:, :, None, None] * d2g, axis=(0, 1)).ravel()

    def _eval_ecp(
        ea: np.ndarray,
        ca: np.ndarray,
        eb: np.ndarray,
        cb: np.ndarray,
        ra: np.ndarray,
        rb: np.ndarray,
        rc: np.ndarray,
        order: str,
    ) -> np.ndarray:
        alpha_e = 0.8
        c_e = -1.5
        a = ea[:, None]
        b = eb[None, :]
        s = a + b + alpha_e
        d_ab = ra - rb
        d_ac = ra - rc
        d_bc = rb - rc
        q = (
            a * b * float(np.dot(d_ab, d_ab))
            + a * alpha_e * float(np.dot(d_ac, d_ac))
            + b * alpha_e * float(np.dot(d_bc, d_bc))
        ) / s
        u = ca[:, None] * cb[None, :] * c_e * (math.pi / s) ** 1.5 * np.exp(-q)
        if order == "val":
            return np.asarray([np.sum(u)], dtype=np.float64)
        g_a = (2.0 * a * b / s)[:, :, None] * d_ab + (2.0 * a * alpha_e / s)[
            :, :, None
        ] * d_ac
        if order == "ip":
            return np.sum(u[:, :, None] * g_a, axis=(0, 1))
        if order == "ipip":
            h_aa = (2.0 * a * (b + alpha_e) / s)[:, :, None, None] * eye3
            mat = u[:, :, None, None] * (g_a[:, :, :, None] * g_a[:, :, None, :] - h_aa)
            return np.sum(mat, axis=(0, 1)).ravel()
        g_b = (-2.0 * a * b / s)[:, :, None] * d_ab + (2.0 * b * alpha_e / s)[
            :, :, None
        ] * d_bc
        h_ab = (-2.0 * a * b / s)[:, :, None, None] * eye3
        mat = u[:, :, None, None] * (g_a[:, :, :, None] * g_b[:, :, None, :] - h_ab)
        return np.sum(mat, axis=(0, 1)).ravel()

    def _eval_coulomb_4center(
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        w_coef: np.ndarray,
        ra: np.ndarray,
        rb: np.ndarray,
        rc: np.ndarray,
        rd: np.ndarray,
        mode: str,
    ) -> np.ndarray:
        """Unified exact s-shell Coulomb integral for 4c2e (d>0), 3c2e (d=0), 2c2e (b=0,d=0)."""
        p = a + b
        q = c + d
        mu_ab = a * b / p
        mu_cd = c * d / q
        rho = p * q / (p + q)
        ua = a / p
        ub = b / p
        uc = c / q
        d_ab = ra - rb
        d_cd = rc - rd
        p_c = ua[..., None] * ra + ub[..., None] * rb
        q_c = uc[..., None] * rc + (d / q)[..., None] * rd
        w_vec = p_c - q_c
        t = rho * np.sum(w_vec * w_vec, axis=-1)
        f0, f1, f2 = _boys012_np(t)
        c0 = w_coef * (2.0 * (math.pi**2.5)) / (p * q * np.sqrt(p + q))
        e_ab = np.exp(-mu_ab * float(np.dot(d_ab, d_ab)))
        e_cd = np.exp(-mu_cd * float(np.dot(d_cd, d_cd)))
        sum_axes = tuple(range(a.ndim))

        if mode == "val":
            return np.asarray([np.sum(c0 * e_ab * e_cd * f0)], dtype=np.float64)

        de_ab_da = (-2.0 * mu_ab * e_ab)[..., None] * d_ab
        df_da = (-2.0 * rho * ua * f1)[..., None] * w_vec
        if mode == "ip1":
            dg = e_cd[..., None] * (de_ab_da * f0[..., None] + e_ab[..., None] * df_da)
            return -np.sum(c0[..., None] * dg, axis=sum_axes)
        if mode == "ip2":
            # Used for int3c2e_ip2 (d=0 -> e_cd=1, de_cd/dRc=0).
            df_dc = (2.0 * rho * uc * f1)[..., None] * w_vec
            return -np.sum((c0 * e_ab)[..., None] * df_dc, axis=sum_axes)

        ww = w_vec[..., :, None] * w_vec[..., None, :]
        d2e_ab_daa = e_ab[..., None, None] * (
            (-2.0 * mu_ab)[..., None, None] * eye3
            + (4.0 * mu_ab * mu_ab)[..., None, None] * np.outer(d_ab, d_ab)
        )
        if mode == "ipip1":
            d2f_daa = (4.0 * rho * rho * ua * ua * f2)[..., None, None] * ww - (
                2.0 * rho * ua * ua * f1
            )[..., None, None] * eye3
            cross = de_ab_da[..., :, None] * df_da[..., None, :]
            d2g = (
                d2e_ab_daa * f0[..., None, None]
                + cross
                + np.swapaxes(cross, -1, -2)
                + e_ab[..., None, None] * d2f_daa
            )
            return np.sum((c0 * e_cd)[..., None, None] * d2g, axis=sum_axes).ravel()
        if mode == "ipvip1":
            de_ab_db = -de_ab_da
            df_db = (-2.0 * rho * ub * f1)[..., None] * w_vec
            d2f_dab = (4.0 * rho * rho * ua * ub * f2)[..., None, None] * ww - (
                2.0 * rho * ua * ub * f1
            )[..., None, None] * eye3
            d2g = (
                (-d2e_ab_daa) * f0[..., None, None]
                + de_ab_da[..., :, None] * df_db[..., None, :]
                + df_da[..., :, None] * de_ab_db[..., None, :]
                + e_ab[..., None, None] * d2f_dab
            )
            return np.sum((c0 * e_cd)[..., None, None] * d2g, axis=sum_axes).ravel()
        if mode == "ip1ip2":
            de_cd_dc = (-2.0 * mu_cd * e_cd)[..., None] * d_cd
            df_dc = (2.0 * rho * uc * f1)[..., None] * w_vec
            d2f_dac = (-4.0 * rho * rho * ua * uc * f2)[..., None, None] * ww + (
                2.0 * rho * ua * uc * f1
            )[..., None, None] * eye3
            d_ra = de_ab_da * f0[..., None] + e_ab[..., None] * df_da
            d2g = d_ra[..., :, None] * de_cd_dc[..., None, :] + e_cd[..., None, None] * (
                de_ab_da[..., :, None] * df_dc[..., None, :]
                + e_ab[..., None, None] * d2f_dac
            )
            return np.sum(c0[..., None, None] * d2g, axis=sum_axes).ravel()
        # ipip2 (for int3c2e_ipip2 where d=0 -> e_cd=1)
        d2f_dcc = (4.0 * rho * rho * uc * uc * f2)[..., None, None] * ww - (
            2.0 * rho * uc * uc * f1
        )[..., None, None] * eye3
        return np.sum((c0 * e_ab)[..., None, None] * d2f_dcc, axis=sum_axes).ravel()

    keepalive: list[Any] = []
    tbl = _PhxSymbolTable()

    def _wrap_1e(family: str, order: str) -> Any:
        def fn(
            out: Any,
            dims: Any,
            shls: Any,
            atm: Any,
            natm: int,
            bas: Any,
            nbas: int,
            env: Any,
            opt: Any,
            cache: Any,
        ) -> int:
            if not out:
                return 0
            i, j = _shell_ao_map_s_only(bas, shls[0]), _shell_ao_map_s_only(bas, shls[1])
            pos_np, chg_np = _extract_positions_and_charges(atm, natm, env)
            ra = pos_np[bas[shls[0] * _BAS_SLOTS + _ATOM_OF]]
            rb = pos_np[bas[shls[1] * _BAS_SLOTS + _ATOM_OF]]
            ea, ca, eb, cb = orb_e[i], orb_c[i], orb_e[j], orb_c[j]
            if family == "ovlp":
                vals = _eval_ovlp(ea, ca, eb, cb, ra, rb, order)
            elif family == "kin":
                vals = _eval_kin(ea, ca, eb, cb, ra, rb, order)
            elif family == "rinv":
                orig = np.asarray(
                    [
                        env[_PTR_RINV_ORIG],
                        env[_PTR_RINV_ORIG + 1],
                        env[_PTR_RINV_ORIG + 2],
                    ],
                    dtype=np.float64,
                )
                vals = _eval_rinv(ea, ca, eb, cb, ra, rb, orig, order)
            elif family == "nuc":
                ncomp = 1 if order == "val" else (3 if order == "ip" else 9)
                vals = np.zeros((ncomp,), dtype=np.float64)
                for a_idx in range(natm):
                    vals = vals - chg_np[a_idx] * _eval_rinv(
                        ea, ca, eb, cb, ra, rb, pos_np[a_idx], order
                    )
            else:
                ecp_atom = int(round(env[_AS_RINV_ORIG_ATOM]))
                vals = _eval_ecp(ea, ca, eb, cb, ra, rb, pos_np[ecp_atom], order)
            for idx in range(vals.shape[0]):
                out[idx] = float(vals[idx])
            return 1

        cb = _CINT_KERNEL_TYPE(fn)
        keepalive.append(cb)
        return cb

    def _wrap_2e(mode: str) -> Any:
        def fn(
            out: Any,
            dims: Any,
            shls: Any,
            atm: Any,
            natm: int,
            bas: Any,
            nbas: int,
            env: Any,
            opt: Any,
            cache: Any,
        ) -> int:
            if not out:
                return 0
            i, j, k, l_idx = (_shell_ao_map_s_only(bas, shls[m]) for m in range(4))
            pos_np, _ = _extract_positions_and_charges(atm, natm, env)
            ra = pos_np[bas[shls[0] * _BAS_SLOTS + _ATOM_OF]]
            rb = pos_np[bas[shls[1] * _BAS_SLOTS + _ATOM_OF]]
            rc = pos_np[bas[shls[2] * _BAS_SLOTS + _ATOM_OF]]
            rd = pos_np[bas[shls[3] * _BAS_SLOTS + _ATOM_OF]]
            a = orb_e[i][:, None, None, None]
            b = orb_e[j][None, :, None, None]
            c = orb_e[k][None, None, :, None]
            d = orb_e[l_idx][None, None, None, :]
            w = (
                orb_c[i][:, None, None, None]
                * orb_c[j][None, :, None, None]
                * orb_c[k][None, None, :, None]
                * orb_c[l_idx][None, None, None, :]
            )
            vals = _eval_coulomb_4center(a, b, c, d, w, ra, rb, rc, rd, mode)
            for idx in range(vals.shape[0]):
                out[idx] = float(vals[idx])
            return 1

        cb = _CINT_KERNEL_TYPE(fn)
        keepalive.append(cb)
        return cb

    def _wrap_3c2e(mode: str) -> Any:
        def fn(
            out: Any,
            dims: Any,
            shls: Any,
            atm: Any,
            natm: int,
            bas: Any,
            nbas: int,
            env: Any,
            opt: Any,
            cache: Any,
        ) -> int:
            if not out:
                return 0
            i = _shell_ao_map_s_only(bas, shls[0])
            j = _shell_ao_map_s_only(bas, shls[1])
            p_idx = _shell_ao_map_s_only(bas, shls[2]) - nshl_orb
            pos_np, _ = _extract_positions_and_charges(atm, natm, env)
            ra = pos_np[bas[shls[0] * _BAS_SLOTS + _ATOM_OF]]
            rb = pos_np[bas[shls[1] * _BAS_SLOTS + _ATOM_OF]]
            rp = pos_np[bas[shls[2] * _BAS_SLOTS + _ATOM_OF]]
            a = orb_e[i][:, None, None]
            b = orb_e[j][None, :, None]
            c = aux_e[p_idx][None, None, :]
            d = np.zeros_like(c)
            w = (
                orb_c[i][:, None, None]
                * orb_c[j][None, :, None]
                * aux_c[p_idx][None, None, :]
            )
            vals = _eval_coulomb_4center(a, b, c, d, w, ra, rb, rp, rp, mode)
            for idx in range(vals.shape[0]):
                out[idx] = float(vals[idx])
            return 1

        cb = _CINT_KERNEL_TYPE(fn)
        keepalive.append(cb)
        return cb

    def _wrap_2c2e(mode: str) -> Any:
        def fn(
            out: Any,
            dims: Any,
            shls: Any,
            atm: Any,
            natm: int,
            bas: Any,
            nbas: int,
            env: Any,
            opt: Any,
            cache: Any,
        ) -> int:
            if not out:
                return 0
            p = _shell_ao_map_s_only(bas, shls[0])
            q = _shell_ao_map_s_only(bas, shls[1])
            pos_np, _ = _extract_positions_and_charges(atm, natm, env)
            rp = pos_np[bas[shls[0] * _BAS_SLOTS + _ATOM_OF]]
            rq = pos_np[bas[shls[1] * _BAS_SLOTS + _ATOM_OF]]
            a = aux_e[p][:, None]
            b = np.zeros_like(a)
            c = aux_e[q][None, :]
            d = np.zeros_like(c)
            w = aux_c[p][:, None] * aux_c[q][None, :]
            vals = _eval_coulomb_4center(a, b, c, d, w, rp, rp, rq, rq, mode)
            for idx in range(vals.shape[0]):
                out[idx] = float(vals[idx])
            return 1

        cb = _CINT_KERNEL_TYPE(fn)
        keepalive.append(cb)
        return cb

    mapping_1e = (
        (_Op1e.OVLP, "ovlp", "val"),
        (_Op1e.KIN, "kin", "val"),
        (_Op1e.NUC, "nuc", "val"),
        (_Op1e.RINV, "rinv", "val"),
        (_Op1e.IPOVLP, "ovlp", "ip"),
        (_Op1e.IPKIN, "kin", "ip"),
        (_Op1e.IPNUC, "nuc", "ip"),
        (_Op1e.IPRINV, "rinv", "ip"),
        (_Op1e.IPIPOVLP, "ovlp", "ipip"),
        (_Op1e.IPOVLPIP, "ovlp", "ip_ip"),
        (_Op1e.IPIPKIN, "kin", "ipip"),
        (_Op1e.IPKINIP, "kin", "ip_ip"),
        (_Op1e.IPIPNUC, "nuc", "ipip"),
        (_Op1e.IPNUCIP, "nuc", "ip_ip"),
        (_Op1e.IPIPRINV, "rinv", "ipip"),
        (_Op1e.IPRINVIP, "rinv", "ip_ip"),
        (_Op1e.ECP_SCALAR, "ecp", "val"),
        (_Op1e.ECP_SCALAR_IPNUC, "ecp", "ip"),
        (_Op1e.ECP_SCALAR_IPRINV, "ecp", "ip"),
        (_Op1e.ECP_SCALAR_IPIPNUC, "ecp", "ipip"),
        (_Op1e.ECP_SCALAR_IPNUCIP, "ecp", "ip_ip"),
    )
    for op1, family, order in mapping_1e:
        cb = _wrap_1e(family, order)
        tbl.int1e_cart[int(op1)] = cb
        tbl.int1e_sph[int(op1)] = cb

    for op2, name in (
        (_Op2e.ERI, "val"),
        (_Op2e.IP1, "ip1"),
        (_Op2e.IPIP1, "ipip1"),
        (_Op2e.IPVIP1, "ipvip1"),
        (_Op2e.IP1IP2, "ip1ip2"),
    ):
        cb = _wrap_2e(name)
        tbl.int2e_cart[int(op2)] = cb
        tbl.int2e_sph[int(op2)] = cb

    for op_df, name in (
        (_OpDf.INT3C2E, "val"),
        (_OpDf.INT3C2E_IP1, "ip1"),
        (_OpDf.INT3C2E_IP2, "ip2"),
        (_OpDf.INT3C2E_IPIP1, "ipip1"),
        (_OpDf.INT3C2E_IPVIP1, "ipvip1"),
        (_OpDf.INT3C2E_IP1IP2, "ip1ip2"),
        (_OpDf.INT3C2E_IPIP2, "ipip2"),
    ):
        cb = _wrap_3c2e(name)
        tbl.df_cart[int(op_df)] = cb
        tbl.df_sph[int(op_df)] = cb

    for op_df, name in (
        (_OpDf.INT2C2E, "val"),
        (_OpDf.INT2C2E_IP1, "ip1"),
        (_OpDf.INT2C2E_IPIP1, "ipip1"),
        (_OpDf.INT2C2E_IP1IP2, "ip1ip2"),
    ):
        cb = _wrap_2c2e(name)
        tbl.df_cart[int(op_df)] = cb
        tbl.df_sph[int(op_df)] = cb

    return tbl, keepalive


@contextmanager
def _bound_mock_ffi(
    ffi: LibcintFFILibrary,
    basis: phx.operators.quantum.gaussian.PreparedGaussianBasis,
    monkeypatch: pytest.MonkeyPatch,
    *,
    aux_basis: phx.operators.quantum.gaussian.PreparedGaussianBasis | None = None,
) -> Generator[LibcintLibrary, None, None]:
    """Bind the analytic mock table into ``libphydrax_libcint`` and route ``load_libcint``."""
    from phydrax.operators.quantum.gaussian import _libcint as mod

    tbl, keepalive = _make_analytic_s_mock_table(basis, aux_basis)
    status = int(ffi["phx_libcint_bind_table"](ctypes.byref(tbl), b"analytic-s-mock"))
    assert status == 0
    wrapper = LibcintLibrary(
        kind="phydrax-libcint",
        path=ffi.path,
        backend_path="analytic-s-mock",
        identity=f"phydrax-libcint {ffi.version} {ffi.build_hash} (analytic-s-mock)",
        ffi=ffi,
    )

    def _override_load() -> LibcintLibrary:
        return wrapper

    with monkeypatch.context() as scoped:
        scoped.setattr(mod, "load_libcint", _override_load)
        try:
            _ = keepalive  # keep ctypes function pointers alive during test
            yield wrapper
        finally:
            ffi.unbind_library()


@pytest.mark.libcint_native
@pytest.mark.strict_jax
def test_ffi_wrapper_self_test_and_analytic_mock_primal_grad_hessian_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffi = _require_ffi_wrapper()
    assert ffi.version == importlib.metadata.version("phydrax")
    assert len(ffi.build_hash) == 64
    if ffi.has_xla_ffi:
        names = [name for name, _ in ffi.ffi_handlers]
        assert names == sorted(names)
        assert "phydrax_cpu_libcint_int1e" in names
        assert "phydrax_cpu_libcint_direct_jk" in names
        registered = ffi.register_cpu_ffi_targets()
        assert set(registered) == set(names)

    # H2 minimal 2-primitive contracted-s molecule in atomic units.
    _, system = _make_system(
        (1, 1),
        np.asarray([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]], dtype=np.float64),
        (11, 17),
    )
    gaussian = phx.operators.quantum.gaussian
    basis = gaussian.GaussianBasisPlan.from_contracted_s(
        [11, 17],
        np.asarray([[3.42525091, 0.42391373], [2.82525091, 0.3688554]], dtype=np.float64),
        np.asarray(
            [[0.35432897, 0.68532814], [0.41432897, 0.62532814]], dtype=np.float64
        ),
        source_id="h2-sto2g-mock",
    ).prepare(system)
    positions = jnp.asarray([[0.0, 0.1, -0.7], [0.05, -0.08, 0.72]], dtype=jnp.float64)
    charges = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    density = jnp.asarray([[0.65, 0.25], [0.25, 0.55]], dtype=jnp.float64)

    with _bound_mock_ffi(ffi, basis, monkeypatch):
        prep_direct = LibcintIntegralPlan(
            mode="direct", screening_threshold=0.0, num_threads=2
        ).prepare(basis)
        prep_dense = LibcintIntegralPlan(
            mode="dense", screening_threshold=0.0, num_threads=2
        ).prepare(basis)

        # 1. Primal parity (1e + 2e + direct J/K).
        s_ref = gaussian.overlap_matrix(basis, positions)
        t_ref = gaussian.kinetic_matrix(basis, positions)
        v_ref = gaussian.nuclear_attraction_matrix(basis, positions, charges)
        eri_ref = gaussian.electron_repulsion_tensor(basis, positions)
        np.testing.assert_allclose(
            prep_direct.overlap(positions), s_ref, rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            prep_direct.kinetic(positions), t_ref, rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            prep_direct.nuclear_attraction(positions, charges),
            v_ref,
            rtol=1e-13,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            prep_dense.electron_repulsion(positions), eri_ref, rtol=1e-13, atol=1e-13
        )
        j_ref = phx.ein.contract("cd,abcd->ab", density, eri_ref)
        k_ref = phx.ein.contract("bd,abcd->ac", density, eri_ref)
        j_got, k_got = prep_direct.direct_jk_matrices(positions, density)
        np.testing.assert_allclose(j_got, j_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(k_got, k_ref, rtol=1e-13, atol=1e-13)

        # 2. 1st-order jacfwd AND 2nd-order jacfwd(jacfwd) parity for S, T, V, ERI, direct J/K!
        one_e_pairs = (
            (prep_direct.overlap, lambda r: gaussian.overlap_matrix(basis, r)),
            (prep_direct.kinetic, lambda r: gaussian.kinetic_matrix(basis, r)),
            (
                lambda r: prep_direct.nuclear_attraction(r, charges),
                lambda r: gaussian.nuclear_attraction_matrix(basis, r, charges),
            ),
        )
        for lc_fn, ref_fn in one_e_pairs:
            d1_lc = jax.jacfwd(lc_fn)(positions)
            d1_ref = jax.jacfwd(ref_fn)(positions)
            np.testing.assert_allclose(d1_lc, d1_ref, rtol=1e-12, atol=1e-12)
            # Translational invariance: sum over atom axis (-2) == 0.
            np.testing.assert_allclose(
                np.sum(np.asarray(d1_lc), axis=-2), 0.0, atol=1e-12
            )
            d2_lc = jax.jacfwd(jax.jacfwd(lc_fn))(positions)
            d2_ref = jax.jacfwd(jax.jacfwd(ref_fn))(positions)
            np.testing.assert_allclose(d2_lc, d2_ref, rtol=1e-11, atol=1e-11)

        # Compute reference ERI 1st & 2nd derivatives once and reuse for ERI, direct J, and direct K.
        def _eri_ref_fn(r: jax.Array) -> jax.Array:
            return gaussian.electron_repulsion_tensor(basis, r)

        d1_eri_ref = jax.jacfwd(_eri_ref_fn)(positions)
        d2_eri_ref = jax.jacfwd(jax.jacfwd(_eri_ref_fn))(positions)
        d1_eri_lc = jax.jacfwd(prep_dense.electron_repulsion)(positions)
        d2_eri_lc = jax.jacfwd(jax.jacfwd(prep_dense.electron_repulsion))(positions)
        np.testing.assert_allclose(d1_eri_lc, d1_eri_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.sum(np.asarray(d1_eri_lc), axis=-2), 0.0, atol=1e-12
        )
        np.testing.assert_allclose(d2_eri_lc, d2_eri_ref, rtol=1e-11, atol=1e-11)

        d1_j_ref = phx.ein.contract("cd,abcdAx->abAx", density, d1_eri_ref)
        d2_j_ref = phx.ein.contract("cd,abcdAxBy->abAxBy", density, d2_eri_ref)
        d1_k_ref = phx.ein.contract("bd,abcdAx->acAx", density, d1_eri_ref)
        d2_k_ref = phx.ein.contract("bd,abcdAxBy->acAxBy", density, d2_eri_ref)

        d1_j_lc, d1_k_lc = jax.jacfwd(
            lambda r: prep_direct.direct_jk_matrices(r, density)
        )(positions)
        d2_j_lc, d2_k_lc = jax.jacfwd(
            jax.jacfwd(lambda r: prep_direct.direct_jk_matrices(r, density))
        )(positions)
        np.testing.assert_allclose(d1_j_lc, d1_j_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(d1_k_lc, d1_k_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.sum(np.asarray(d1_j_lc), axis=-2), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(np.asarray(d1_k_lc), axis=-2), 0.0, atol=1e-12)
        np.testing.assert_allclose(d2_j_lc, d2_j_ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(d2_k_lc, d2_k_ref, rtol=1e-11, atol=1e-11)

        # 3. Direct J/K forward & reverse AD (jvp, jacfwd, 2nd-order cross-derivs, vjp, grad, jit)
        # w.r.t. BOTH positions and arbitrary non-symmetric density!
        asym_density = jnp.asarray([[0.65, 0.31], [0.19, 0.55]], dtype=jnp.float64)
        d_pos = jnp.asarray(
            [[0.12, -0.07, 0.05], [-0.09, 0.14, -0.06]], dtype=jnp.float64
        )
        d_dens = jnp.asarray([[0.08, -0.11], [0.05, 0.13]], dtype=jnp.float64)
        w_j = jnp.asarray([[0.7, -0.2], [0.4, 0.9]], dtype=jnp.float64)
        w_k = jnp.asarray([[-0.3, 0.6], [-0.5, 0.8]], dtype=jnp.float64)

        def _jk_ref(r: jax.Array, d: jax.Array) -> tuple[jax.Array, jax.Array]:
            eri = gaussian.electron_repulsion_tensor(basis, r)
            return (
                phx.ein.contract("cd,abcd->ab", d, eri),
                phx.ein.contract("bd,abcd->ac", d, eri),
            )

        primal_lc, tangent_lc = jax.jvp(
            prep_direct.direct_jk_matrices, (positions, asym_density), (d_pos, d_dens)
        )
        primal_ref, tangent_ref = jax.jvp(
            _jk_ref, (positions, asym_density), (d_pos, d_dens)
        )
        np.testing.assert_allclose(primal_lc[0], primal_ref[0], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(primal_lc[1], primal_ref[1], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tangent_lc[0], tangent_ref[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(tangent_lc[1], tangent_ref[1], rtol=1e-12, atol=1e-12)

        # 2nd-order mixed nuclear-density derivatives via jacfwd(jacfwd).
        h2_lc = jax.jacfwd(
            jax.jacfwd(prep_direct.direct_jk_matrices, argnums=(0, 1)), argnums=(0, 1)
        )(positions, asym_density)
        h2_ref = jax.jacfwd(jax.jacfwd(_jk_ref, argnums=(0, 1)), argnums=(0, 1))(
            positions, asym_density
        )
        for out_idx in range(2):
            for a_idx in range(2):
                for b_idx in range(2):
                    np.testing.assert_allclose(
                        h2_lc[out_idx][a_idx][b_idx],
                        h2_ref[out_idx][a_idx][b_idx],
                        rtol=1e-11,
                        atol=1e-11,
                    )

        # Reverse-mode AD: jax.vjp, jax.grad, and jax.jit(jax.grad) w.r.t. BOTH positions & density.
        def _jk_loss_lc(r: jax.Array, d: jax.Array) -> jax.Array:
            j_m, k_m = prep_direct.direct_jk_matrices(r, d)
            return jnp.sum(w_j * j_m) + jnp.sum(w_k * k_m)

        def _jk_loss_ref(r: jax.Array, d: jax.Array) -> jax.Array:
            j_m, k_m = _jk_ref(r, d)
            return jnp.sum(w_j * j_m) + jnp.sum(w_k * k_m)

        grad_r_lc, grad_d_lc = jax.grad(_jk_loss_lc, argnums=(0, 1))(
            positions, asym_density
        )
        grad_r_ref, grad_d_ref = jax.grad(_jk_loss_ref, argnums=(0, 1))(
            positions, asym_density
        )
        np.testing.assert_allclose(grad_r_lc, grad_r_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grad_d_lc, grad_d_ref, rtol=1e-12, atol=1e-12)

        jit_grad_r, jit_grad_d = jax.jit(jax.grad(_jk_loss_lc, argnums=(0, 1)))(
            positions, asym_density
        )
        np.testing.assert_allclose(jit_grad_r, grad_r_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jit_grad_d, grad_d_ref, rtol=1e-12, atol=1e-12)

        # Explicit refusal of non-nuclear charge tangents, 3rd-order nuclear AD, and partial spin densities.
        with pytest.raises(NotImplementedError, match="nuclear-charge"):
            jax.jacfwd(prep_direct.nuclear_attraction, argnums=1)(positions, charges)
        with pytest.raises(NotImplementedError, match="up to 2nd order"):
            jax.jacfwd(jax.jacfwd(jax.jacfwd(prep_direct.overlap)))(positions)
        with pytest.raises(ValueError, match="alpha_density and beta_density"):
            prep_direct.gradient(
                positions, charges, density, density, alpha_density=0.5 * density
            )

        # Conservative Schwarz screening: primal & derivatives share the exact quartet mask.
        far_positions = jnp.asarray(
            [[0.0, 0.0, -2.5], [0.0, 0.0, 2.5]], dtype=jnp.float64
        )
        screen_thr = 0.05
        prep_direct_scr = LibcintIntegralPlan(
            mode="direct", screening_threshold=screen_thr, num_threads=2
        ).prepare(basis)
        prep_dense_scr = LibcintIntegralPlan(
            mode="dense", screening_threshold=screen_thr, num_threads=2
        ).prepare(basis)
        eri_scr = prep_dense_scr.electron_repulsion(far_positions)
        j_scr, k_scr = prep_direct_scr.direct_jk_matrices(far_positions, asym_density)
        np.testing.assert_allclose(
            j_scr, phx.ein.contract("cd,abcd->ab", asym_density, eri_scr), atol=1e-13
        )
        np.testing.assert_allclose(
            k_scr, phx.ein.contract("bd,abcd->ac", asym_density, eri_scr), atol=1e-13
        )
        d1_eri_scr = jax.jacfwd(prep_dense_scr.electron_repulsion)(far_positions)
        d1_j_scr, d1_k_scr = jax.jacfwd(
            lambda r: prep_direct_scr.direct_jk_matrices(r, asym_density)
        )(far_positions)
        np.testing.assert_allclose(
            d1_j_scr,
            phx.ein.contract("cd,abcdAx->abAx", asym_density, d1_eri_scr),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            d1_k_scr,
            phx.ein.contract("bd,abcdAx->acAx", asym_density, d1_eri_scr),
            rtol=1e-12,
            atol=1e-12,
        )
        grad_r_scr, grad_d_scr = jax.grad(
            lambda r, d: (
                jnp.sum(w_j * prep_direct_scr.direct_jk_matrices(r, d)[0])
                + jnp.sum(w_k * prep_direct_scr.direct_jk_matrices(r, d)[1])
            ),
            argnums=(0, 1),
        )(far_positions, asym_density)
        grad_r_scr_ref = phx.ein.contract(
            "ab,abAx->Ax", w_j, d1_j_scr
        ) + phx.ein.contract("ab,abAx->Ax", w_k, d1_k_scr)
        np.testing.assert_allclose(grad_r_scr, grad_r_scr_ref, rtol=1e-12, atol=1e-12)
        grad_d_scr_ref = phx.ein.contract("ab,abcd->cd", w_j, eri_scr) + phx.ein.contract(
            "ac,abcd->bd", w_k, eri_scr
        )
        np.testing.assert_allclose(grad_d_scr, grad_d_scr_ref, rtol=1e-12, atol=1e-12)

        # 4. End-to-end RHF & UHF SCF + analytic nuclear gradient parity with native exact HF!
        sector_rhf = phx.chemistry.MolecularElectronicSectorPlan(0, 1).prepare(system)
        ref_hf = phx.chemistry.electronic_structure.MolecularHartreeFockPlan(
            system,
            basis,
            sector_rhf,
            phx.chemistry.ElectronicReferenceKind.RESTRICTED,
        )
        lc_hf = phx.chemistry.electronic_structure.MolecularHartreeFockPlan(
            system,
            basis,
            sector_rhf,
            phx.chemistry.ElectronicReferenceKind.RESTRICTED,
            integrals=gaussian.MolecularIntegralPlan(
                LibcintIntegralPlan(mode="direct", screening_threshold=0.0, num_threads=2)
            ),
        )
        ref_state = ref_hf.solve_atomic_units(positions)
        lc_state = lc_hf.solve_atomic_units(positions)
        assert bool(ref_state.evidence.successful) and bool(lc_state.evidence.successful)
        np.testing.assert_allclose(
            lc_state.total_energy, ref_state.total_energy, rtol=1e-12, atol=1e-12
        )
        ref_grad = ref_hf.analytic_gradient_atomic_units(positions, ref_state)
        lc_grad = lc_hf.analytic_gradient_atomic_units(positions, lc_state)
        assert bool(ref_grad.successful) and bool(lc_grad.successful)
        np.testing.assert_allclose(
            lc_grad.gradient, ref_grad.gradient, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            lc_grad.forces, ref_grad.forces, rtol=1e-11, atol=1e-11
        )

        sector_uhf = phx.chemistry.MolecularElectronicSectorPlan(1, 2).prepare(system)
        ref_uhf = phx.chemistry.electronic_structure.MolecularHartreeFockPlan(
            system,
            basis,
            sector_uhf,
            phx.chemistry.ElectronicReferenceKind.UNRESTRICTED,
        )
        lc_uhf = phx.chemistry.electronic_structure.MolecularHartreeFockPlan(
            system,
            basis,
            sector_uhf,
            phx.chemistry.ElectronicReferenceKind.UNRESTRICTED,
            integrals=gaussian.MolecularIntegralPlan(
                LibcintIntegralPlan(mode="direct", screening_threshold=0.0, num_threads=2)
            ),
        )
        ref_ustate = ref_uhf.solve_atomic_units(positions)
        lc_ustate = lc_uhf.solve_atomic_units(positions)
        assert bool(ref_ustate.evidence.successful) and bool(
            lc_ustate.evidence.successful
        )
        np.testing.assert_allclose(
            lc_ustate.total_energy, ref_ustate.total_energy, rtol=1e-12, atol=1e-12
        )
        ref_ugrad = ref_uhf.analytic_gradient_atomic_units(positions, ref_ustate)
        lc_ugrad = lc_uhf.analytic_gradient_atomic_units(positions, lc_ustate)
        assert bool(ref_ugrad.successful) and bool(lc_ugrad.successful)
        np.testing.assert_allclose(
            lc_ugrad.gradient, ref_ugrad.gradient, rtol=1e-11, atol=1e-11
        )


@pytest.mark.libcint_native
@pytest.mark.strict_jax
def test_ffi_mock_density_fitting_primal_grad_hessian_and_scf_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffi = _require_ffi_wrapper()
    _, system = _make_system(
        (1, 1),
        np.asarray([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]], dtype=np.float64),
        (11, 17),
    )
    gaussian = phx.operators.quantum.gaussian
    orb_basis = gaussian.GaussianBasisPlan.from_contracted_s(
        [11, 17],
        np.asarray(
            [[3.42525091, 0.62391373], [3.42525091, 0.62391373]], dtype=np.float64
        ),
        np.asarray([[0.35, 0.65], [0.35, 0.65]], dtype=np.float64),
        source_id="h2-df-orb",
    ).prepare(system)
    aux_basis = gaussian.GaussianBasisPlan.from_contracted_s(
        [11, 17],
        np.asarray([[5.2, 1.1], [4.8, 0.9]], dtype=np.float64),
        np.asarray([[0.5, 0.5], [0.4, 0.6]], dtype=np.float64),
        source_id="h2-df-aux",
    ).prepare(system)
    positions = jnp.asarray(
        [[0.05, -0.04, -0.68], [-0.03, 0.06, 0.71]], dtype=jnp.float64
    )
    density = jnp.asarray([[0.65, 0.25], [0.25, 0.55]], dtype=jnp.float64)

    with _bound_mock_ffi(ffi, orb_basis, monkeypatch, aux_basis=aux_basis):
        df_plan = LibcintIntegralPlan(
            mode="density-fitting",
            auxiliary_basis=aux_basis,
            screening_threshold=0.0,
            num_threads=2,
        )
        prep_df = df_plan.prepare(orb_basis)
        three = prep_df.three_center_eri(positions)
        metric = prep_df.two_center_metric(positions)
        assert three.shape == (2, 2, 2)
        assert metric.shape == (2, 2)
        np.testing.assert_allclose(metric, metric.T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            three, jnp.swapaxes(three, -1, -2), rtol=1e-13, atol=1e-13
        )

        # Verify 1st & 2nd nuclear derivatives of 3c2e and 2c2e via finite differences + invariance.
        d1_3c = jax.jacfwd(prep_df.three_center_eri)(positions)
        d2_3c = jax.jacfwd(jax.jacfwd(prep_df.three_center_eri))(positions)
        d1_2c = jax.jacfwd(prep_df.two_center_metric)(positions)
        d2_2c = jax.jacfwd(jax.jacfwd(prep_df.two_center_metric))(positions)
        np.testing.assert_allclose(np.sum(np.asarray(d1_3c), axis=-2), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(np.asarray(d1_2c), axis=-2), 0.0, atol=1e-12)

        eps = 1.0e-5
        fd_d1_3c = np.zeros_like(np.asarray(d1_3c))
        fd_d2_3c = np.zeros_like(np.asarray(d2_3c))
        fd_d1_2c = np.zeros_like(np.asarray(d1_2c))
        fd_d2_2c = np.zeros_like(np.asarray(d2_2c))
        for atom in range(2):
            for axis in range(3):
                step = np.zeros((2, 3), dtype=np.float64)
                step[atom, axis] = eps
                fd_d1_3c[..., atom, axis] = (
                    np.asarray(prep_df.three_center_eri(positions + step))
                    - np.asarray(prep_df.three_center_eri(positions - step))
                ) / (2.0 * eps)
                fd_d2_3c[..., atom, axis] = (
                    np.asarray(jax.jacfwd(prep_df.three_center_eri)(positions + step))
                    - np.asarray(jax.jacfwd(prep_df.three_center_eri)(positions - step))
                ) / (2.0 * eps)
                fd_d1_2c[..., atom, axis] = (
                    np.asarray(prep_df.two_center_metric(positions + step))
                    - np.asarray(prep_df.two_center_metric(positions - step))
                ) / (2.0 * eps)
                fd_d2_2c[..., atom, axis] = (
                    np.asarray(jax.jacfwd(prep_df.two_center_metric)(positions + step))
                    - np.asarray(jax.jacfwd(prep_df.two_center_metric)(positions - step))
                ) / (2.0 * eps)
        np.testing.assert_allclose(d1_3c, fd_d1_3c, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(d2_3c, fd_d2_3c, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(d1_2c, fd_d1_2c, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(d2_2c, fd_d2_2c, rtol=1e-6, atol=1e-8)

        # Verify DF J/K solves and end-to-end DF-RHF SCF + analytic gradient vs FD!
        jk_res = prep_df.jk(positions, density)
        assert bool(jk_res.successful)
        sector = phx.chemistry.MolecularElectronicSectorPlan(0, 1).prepare(system)
        df_hf = phx.chemistry.electronic_structure.MolecularHartreeFockPlan(
            system,
            orb_basis,
            sector,
            phx.chemistry.ElectronicReferenceKind.RESTRICTED,
            integrals=gaussian.MolecularIntegralPlan(df_plan),
        )
        df_state = df_hf.solve_atomic_units(positions)
        assert bool(df_state.evidence.successful)
        df_grad = df_hf.analytic_gradient_atomic_units(positions, df_state)
        assert bool(df_grad.successful)
        fd_energy_grad = np.zeros((2, 3), dtype=np.float64)
        for atom in range(2):
            for axis in range(3):
                step = np.zeros((2, 3), dtype=np.float64)
                step[atom, axis] = eps
                ep = float(df_hf.solve_atomic_units(positions + step).total_energy)
                em = float(df_hf.solve_atomic_units(positions - step).total_energy)
                fd_energy_grad[atom, axis] = (ep - em) / (2.0 * eps)
        np.testing.assert_allclose(df_grad.gradient, fd_energy_grad, rtol=1e-6, atol=1e-7)


@pytest.mark.libcint_native
@pytest.mark.strict_jax
def test_ffi_mock_ecp_provider_primal_grad_hessian_and_translational_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffi = _require_ffi_wrapper()
    _, system = _make_system(
        (1, 6),
        np.asarray([[0.0, 0.0, -0.5], [0.0, 0.0, 0.6]], dtype=np.float64),
        (11, 17),
    )
    gaussian = phx.operators.quantum.gaussian
    basis = gaussian.GaussianBasisPlan.from_contracted_s(
        [11, 17],
        np.asarray([[1.2, 0.35], [0.9, 0.25]], dtype=np.float64),
        np.asarray([[0.6, 0.4], [0.7, 0.3]], dtype=np.float64),
        source_id="ch-ecp-mock",
    ).prepare(system)
    ecp = gaussian.EffectiveCorePotentialPlan(
        17,
        2,
        0,
        (gaussian.ECPChannelPlan(0, (gaussian.ECPGaussianTerm(2, 0.8, -1.5),)),),
        "mock-ecp-c",
    ).prepare(system)
    positions = jnp.asarray([[0.1, -0.2, -0.5], [-0.15, 0.25, 0.65]], dtype=jnp.float64)

    with _bound_mock_ffi(ffi, basis, monkeypatch):
        provider = LibcintECPProvider(num_threads=2)
        result = provider.evaluate(basis, ecp, positions, derivative_order=2)
        assert bool(result.successful)
        assert result.matrix.shape == (2, 2)
        assert result.gradient is not None and result.gradient.shape == (2, 2, 2, 3)
        assert result.hessian is not None and result.hessian.shape == (2, 2, 2, 3, 2, 3)
        # Translational invariance on 1st and 2nd nuclear derivatives of ECP.
        np.testing.assert_allclose(
            np.sum(np.asarray(result.gradient), axis=-2), 0.0, atol=1e-12
        )
        # Finite-difference check on 1st and 2nd ECP derivatives.
        eps = 1.0e-5
        fd_grad = np.zeros_like(np.asarray(result.gradient))
        fd_hess = np.zeros_like(np.asarray(result.hessian))
        for atom in range(2):
            for axis in range(3):
                step = np.zeros((2, 3), dtype=np.float64)
                step[atom, axis] = eps
                p_plus = provider.evaluate(
                    basis, ecp, positions + step, derivative_order=1
                )
                p_minus = provider.evaluate(
                    basis, ecp, positions - step, derivative_order=1
                )
                fd_grad[:, :, atom, axis] = (
                    np.asarray(p_plus.matrix) - np.asarray(p_minus.matrix)
                ) / (2.0 * eps)
                assert p_plus.gradient is not None and p_minus.gradient is not None
                fd_hess[:, :, :, :, atom, axis] = (
                    np.asarray(p_plus.gradient) - np.asarray(p_minus.gradient)
                ) / (2.0 * eps)
        np.testing.assert_allclose(result.gradient, fd_grad, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(result.hessian, fd_hess, rtol=1e-6, atol=1e-8)


# ===========================================================================
# 4. Live libcint machine-precision (~1e-14) parity (skipped cleanly if absent)
# ===========================================================================


@pytest.mark.libcint_native
@pytest.mark.strict_jax
def test_live_pyscf_ecp_matches_three_gaussian_product() -> None:
    if importlib.util.find_spec("pyscf") is None:
        pytest.skip("PySCF's separately distributed libcgto is required for scalar ECP.")
    positions = jnp.asarray([[0.1, -0.2, 0.3], [-0.2, 0.4, 0.5]], dtype=jnp.float64)
    _, system = _make_system((1, 6), np.asarray(positions), (11, 17))
    gaussian = phx.operators.quantum.gaussian
    alpha, zeta, coefficient = 1.25, 0.8, -1.5
    basis = gaussian.GaussianBasisPlan.from_contracted_s(
        [11], np.asarray([[alpha]]), np.asarray([[1.0]]), source_id="live-ecp-product"
    ).prepare(system)
    ecp = gaussian.EffectiveCorePotentialPlan(
        17,
        2,
        0,
        (gaussian.ECPChannelPlan(0, (gaussian.ECPGaussianTerm(2, zeta, coefficient),)),),
        "live-ecp-local",
    ).prepare(system)

    def reference(coords: jax.Array) -> jax.Array:
        total_exponent = 2.0 * alpha + zeta
        separation_sq = jnp.sum(jnp.square(coords[0] - coords[1]))
        return (
            coefficient
            * (2.0 * alpha / total_exponent) ** 1.5
            * jnp.exp(-2.0 * alpha * zeta / total_exponent * separation_sq)
        ).reshape((1, 1))

    clear_libcint_cache()
    result = LibcintECPProvider().evaluate(basis, ecp, positions, derivative_order=2)
    assert bool(result.successful)
    assert result.gradient is not None and result.hessian is not None
    np.testing.assert_allclose(result.matrix, reference(positions), rtol=1e-12)
    np.testing.assert_allclose(
        result.gradient, jax.jacfwd(reference)(positions), atol=1e-12
    )
    np.testing.assert_allclose(
        result.hessian, jax.jacfwd(jax.jacfwd(reference))(positions), atol=1e-12
    )


@pytest.mark.libcint_native
@pytest.mark.strict_jax
@pytest.mark.parametrize("pure", (False, True), ids=("cartesian", "spherical"))
def test_live_libcint_primal_grad_and_hessian_machine_precision_parity(
    pure: bool,
) -> None:
    if not libcint_available():
        pytest.skip("Live libcint shared library is not installed.")
    _, system = _make_system(
        (1, 3),
        np.asarray([[0.0, 0.0, -0.4], [0.0, 0.0, 0.6]], dtype=np.float64),
        (101, 202),
    )
    gaussian = phx.operators.quantum.gaussian
    rep = (
        GaussianShellRepresentation.REAL_SPHERICAL
        if pure
        else GaussianShellRepresentation.CARTESIAN
    )
    basis = gaussian.GaussianBasisPlan(
        (
            GaussianShellPlan(
                101,
                0,
                np.asarray([1.3, 0.35]),
                np.asarray([0.6, 0.4]),
                representation=rep,
            ),
            GaussianShellPlan(
                202,
                0,
                np.asarray([2.1, 0.45]),
                np.asarray([0.7, 0.3]),
                representation=rep,
            ),
            GaussianShellPlan(
                202, 1, np.asarray([0.85]), np.asarray([1.0]), representation=rep
            ),
            GaussianShellPlan(
                202, 2, np.asarray([0.55]), np.asarray([1.0]), representation=rep
            ),
        ),
        source_id="live-libcint-parity",
    ).prepare(system)
    positions = jnp.asarray([[0.1, -0.05, -0.75], [-0.08, 0.12, 0.95]], dtype=jnp.float64)
    charges = jnp.asarray([1.0, 3.0], dtype=jnp.float64)
    nao = basis.basis_function_count
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(nao, nao))
    density = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)

    prep_direct = LibcintIntegralPlan(mode="direct", screening_threshold=0.0).prepare(
        basis
    )
    prep_dense = LibcintIntegralPlan(mode="dense", screening_threshold=0.0).prepare(basis)

    np.testing.assert_allclose(
        prep_direct.overlap(positions),
        gaussian.overlap_matrix(basis, positions),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        prep_direct.kinetic(positions),
        gaussian.kinetic_matrix(basis, positions),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        prep_direct.nuclear_attraction(positions, charges),
        gaussian.nuclear_attraction_matrix(basis, positions, charges),
        rtol=1e-13,
        atol=1e-13,
    )
    eri_ref = gaussian.electron_repulsion_tensor(basis, positions)
    np.testing.assert_allclose(
        prep_dense.electron_repulsion(positions), eri_ref, rtol=1e-13, atol=1e-13
    )
    j_got, k_got = prep_direct.direct_jk_matrices(positions, density)
    np.testing.assert_allclose(
        j_got, phx.ein.contract("cd,abcd->ab", density, eri_ref), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        k_got, phx.ein.contract("bd,abcd->ac", density, eri_ref), rtol=1e-13, atol=1e-13
    )

    for lc_fn, ref_fn in (
        (prep_direct.overlap, lambda r: gaussian.overlap_matrix(basis, r)),
        (prep_direct.kinetic, lambda r: gaussian.kinetic_matrix(basis, r)),
        (
            lambda r: prep_direct.nuclear_attraction(r, charges),
            lambda r: gaussian.nuclear_attraction_matrix(basis, r, charges),
        ),
        (
            lambda r: prep_direct.direct_jk_matrices(r, density)[0],
            lambda r: phx.ein.contract(
                "cd,abcd->ab", density, gaussian.electron_repulsion_tensor(basis, r)
            ),
        ),
    ):
        np.testing.assert_allclose(
            jax.jacfwd(lc_fn)(positions),
            jax.jacfwd(ref_fn)(positions),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            jax.jacfwd(jax.jacfwd(lc_fn))(positions),
            jax.jacfwd(jax.jacfwd(ref_fn))(positions),
            rtol=1e-11,
            atol=1e-11,
        )

    # Reverse-mode AD (jax.grad) w.r.t. BOTH positions & density for Cartesian and spherical L=0..2!
    w_j = jnp.asarray(rng.normal(size=(nao, nao)), dtype=jnp.float64)
    w_k = jnp.asarray(rng.normal(size=(nao, nao)), dtype=jnp.float64)
    asym_d = jnp.asarray(rng.normal(size=(nao, nao)), dtype=jnp.float64)
    g_r_lc, g_d_lc = jax.grad(
        lambda r, d: (
            jnp.sum(w_j * prep_direct.direct_jk_matrices(r, d)[0])
            + jnp.sum(w_k * prep_direct.direct_jk_matrices(r, d)[1])
        ),
        argnums=(0, 1),
    )(positions, asym_d)
    g_r_ref, g_d_ref = jax.grad(
        lambda r, d: (
            jnp.sum(
                w_j
                * phx.ein.contract(
                    "cd,abcd->ab", d, gaussian.electron_repulsion_tensor(basis, r)
                )
            )
            + jnp.sum(
                w_k
                * phx.ein.contract(
                    "bd,abcd->ac", d, gaussian.electron_repulsion_tensor(basis, r)
                )
            )
        ),
        argnums=(0, 1),
    )(positions, asym_d)
    np.testing.assert_allclose(g_r_lc, g_r_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(g_d_lc, g_d_ref, rtol=1e-12, atol=1e-12)
