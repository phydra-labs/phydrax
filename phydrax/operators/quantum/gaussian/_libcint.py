#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""CPU molecular Gaussian integrals, ECP, DF, and 1st/2nd nuclear derivatives via libcint.

Basis Convention Derivation (Phydrax <-> libcint)
-------------------------------------------------
1. **Radial primitive normalization (`CINTgto_norm`)**:
   libcint defines its radial primitive normalization constant for angular
   momentum :math:`L` and exponent :math:`\\alpha` as

   .. math::
       N_{\\mathrm{rad}}(L, \\alpha)
       = \\mathrm{CINTgto\\_norm}(L, \\alpha)
       = \\sqrt{\\frac{2^{2L+3}(L+1)!(2\\alpha)^{L+3/2}}{(2L+2)!\\sqrt{\\pi}}}
       = \\left(\\frac{2\\alpha}{\\pi}\\right)^{3/4}
         \\sqrt{\\frac{(4\\alpha)^L \\cdot 4\\pi}{(2L+1)!!}},

   satisfying :math:`\\int_0^\\infty (N_{\\mathrm{rad}}(L, \\alpha) r^L e^{-\\alpha r^2})^2 r^2 dr = 1`.
   Phydrax's leading Cartesian primitive normalization is
   :math:`N^{\\mathrm{cart}}_{(L,0,0)}(\\alpha) = (2\\alpha/\\pi)^{3/4} \\sqrt{(4\\alpha)^L / (2L-1)!!}`.
   Their ratio is independent of :math:`\\alpha`:

   .. math::
       \\frac{N_{\\mathrm{rad}}(L, \\alpha)}{N^{\\mathrm{cart}}_{(L,0,0)}(\\alpha)}
       = \\sqrt{\\frac{4\\pi (2L-1)!!}{(2L+1)!!}}
       = \\sqrt{\\frac{4\\pi}{2L+1}}.

   Setting ``env`` contraction coefficients to
   :math:`c^{\\mathrm{env}}_p = \\sqrt{4\\pi / (2L+1)} \\, c^{\\mathrm{phx}}_{(L,0,0), p}`
   produces an exact radially unit-normalized contracted shell
   :math:`\\int_0^\\infty R_L(r)^2 r^2 dr = 1` matching PySCF/libcint verbatim.

2. **Cartesian normalization (`cart_scales`)**:
   Both Phydrax (``cartesian_angular_exponents(L)``) and libcint use CCA
   lexicographic order (descending :math:`a`, then :math:`b`, with :math:`a+b+c=L`).
   Internally, libcint multiplies shell integrals by ``CINTcommon_fac_sp(L)``:
   :math:`f_{\\mathrm{sp}}(0) = 1/\\sqrt{4\\pi}`,
   :math:`f_{\\mathrm{sp}}(1) = \\sqrt{3/(4\\pi)}`, and
   :math:`f_{\\mathrm{sp}}(L \\ge 2) = 1`.
   Comparing :math:`\\phi^{\\mathrm{phx}}_{(a,b,c)}` against
   :math:`\\phi^{\\mathrm{libcint,cart}}_{(a,b,c)}` yields exact per-component
   diagonal scales

   .. math::
       s^{\\mathrm{cart}}_{L,(a,b,c)} =
       \\begin{cases}
         1 & L \\in \\{0, 1\\}, \\\\
         \\sqrt{\\dfrac{(2L+1)!!}{4\\pi (2a-1)!!(2b-1)!!(2c-1)!!}} & L \\ge 2.
       \\end{cases}

3. **Real spherical harmonics (`sph_perm`, `sph_scales`)**:
   Both Phydrax (``_spherical.py``) and libcint (``src/cart2sph.c``) use
   orthonormal Condon--Shortley-free Racah real solid harmonics with positive
   leading signs (``sph_scales = +1.0`` for all :math:`L, m`).
   Their ordering differs:
   - Phydrax: ``real_spherical_orders(L) = (0, +1, -1, +2, -2, ..., +L, -L)``.
   - libcint: ``(0,)`` for :math:`L=0`; ``(+1, -1, 0)`` (:math:`p_x, p_y, p_z`)
     for :math:`L=1`; and ``(-L, -L+1, ..., 0, ..., +L)`` for :math:`L \\ge 2`.
   Hence :math:`\\phi^{\\mathrm{phx,sph}}_{L,i} = \\phi^{\\mathrm{libcint,sph}}_{L,\\pi_L(i)}`
   with exact permutation ``sph_perm[L] = (0,)`` (:math:`L=0`), ``(2, 0, 1)``
   (:math:`L=1`), and ``tuple(m + L for m in real_spherical_orders(L))``
   (:math:`L \\ge 2`).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import hashlib
import importlib
import importlib.metadata
import importlib.util
import math
import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any, final, Literal, NoReturn, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import ShapedArray, Tracer
from jax.extend import core as ext_core
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike

from ...._config_environment import LIBRARY_ENVIRONMENT
from ...._config_state import library_input
from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ....ein import contract
from ....linalg import (
    DenseLinearOperator,
    DenseSVD,
    LeastSquaresProblem,
    LinearSolvePolicy,
    OperatorProperties,
    RankPolicy,
    solve,
)
from ....typing import parse
from ._basis import PreparedGaussianBasis
from ._ecp import (
    AbstractECPIntegralProvider,
    ECPIntegralEvaluation,
    PreparedECP,
)
from ._integrals import nuclear_repulsion_energy
from ._shell import (
    cartesian_angular_exponents,
    GaussianShellRepresentation,
    odd_double_factorial,
)
from ._spherical import real_spherical_orders


if TYPE_CHECKING:
    from ._provider import MolecularJKResult, MolecularOneElectronResult


LibcintIntegralMode: TypeAlias = Literal["direct", "dense", "density-fitting"]

# libcint atm/bas/env layout constants (mirroring phx_libcint.h and cint_const.h).
_CHARGE_OF = 0
_PTR_COORD = 1
_NUC_MOD_OF = 2
_PTR_FRAC_CHARGE = 4
_ATM_SLOTS = 6
_POINT_NUC = 1
_FRAC_CHARGE_NUC = 3

_ATOM_OF = 0
_ANG_OF = 1
_NPRIM_OF = 2
_NCTR_OF = 3
_RADI_POWER = 3
_PTR_EXP = 5
_PTR_COEFF = 6
_BAS_SLOTS = 8

_PTR_RINV_ORIG = 4
_AS_RINV_ORIG_ATOM = 17
_AS_ECPBAS_OFFSET = 18
_AS_NECPBAS = 19
_PTR_ENV_START = 20

_MAX_ECP_RADIAL_POWER = 8

_CAT_INT1E = 0
_CAT_INT2E = 1
_CAT_DF = 2


class _Op1e(IntEnum):
    OVLP = 0
    KIN = 1
    NUC = 2
    RINV = 3
    IPOVLP = 4
    IPKIN = 5
    IPNUC = 6
    IPRINV = 7
    IPIPOVLP = 8
    IPOVLPIP = 9
    IPIPKIN = 10
    IPKINIP = 11
    IPIPNUC = 12
    IPNUCIP = 13
    IPIPRINV = 14
    IPRINVIP = 15
    ECP_SCALAR = 16
    ECP_SCALAR_IPNUC = 17
    ECP_SCALAR_IPRINV = 18
    ECP_SCALAR_IPIPNUC = 19
    ECP_SCALAR_IPNUCIP = 20
    ECP_SCALAR_IPIPRINV = 21
    ECP_SCALAR_IPRINVIP = 22


class _Op2e(IntEnum):
    ERI = 0
    IP1 = 1
    IPIP1 = 2
    IP1IP2 = 3
    IPVIP1 = 4


class _OpDf(IntEnum):
    INT3C2E = 0
    INT3C2E_IP1 = 1
    INT3C2E_IP2 = 2
    INT3C2E_IPIP1 = 3
    INT3C2E_IPVIP1 = 4
    INT3C2E_IP1IP2 = 5
    INT3C2E_IPIP2 = 6
    INT2C2E = 7
    INT2C2E_IP1 = 8
    INT2C2E_IP2 = 9
    INT2C2E_IPIP1 = 10
    INT2C2E_IP1IP2 = 11


_INT1E_NAMES: dict[_Op1e, str] = {
    _Op1e.OVLP: "int1e_ovlp",
    _Op1e.KIN: "int1e_kin",
    _Op1e.NUC: "int1e_nuc",
    _Op1e.RINV: "int1e_rinv",
    _Op1e.IPOVLP: "int1e_ipovlp",
    _Op1e.IPKIN: "int1e_ipkin",
    _Op1e.IPNUC: "int1e_ipnuc",
    _Op1e.IPRINV: "int1e_iprinv",
    _Op1e.IPIPOVLP: "int1e_ipipovlp",
    _Op1e.IPOVLPIP: "int1e_ipovlpip",
    _Op1e.IPIPKIN: "int1e_ipipkin",
    _Op1e.IPKINIP: "int1e_ipkinip",
    _Op1e.IPIPNUC: "int1e_ipipnuc",
    _Op1e.IPNUCIP: "int1e_ipnucip",
    _Op1e.IPIPRINV: "int1e_ipiprinv",
    _Op1e.IPRINVIP: "int1e_iprinvip",
    _Op1e.ECP_SCALAR: "ECPscalar",
    _Op1e.ECP_SCALAR_IPNUC: "ECPscalar_ipnuc",
    _Op1e.ECP_SCALAR_IPRINV: "ECPscalar_iprinv",
    _Op1e.ECP_SCALAR_IPIPNUC: "ECPscalar_ipipnuc",
    _Op1e.ECP_SCALAR_IPNUCIP: "ECPscalar_ipnucip",
    _Op1e.ECP_SCALAR_IPIPRINV: "ECPscalar_ipiprinv",
    _Op1e.ECP_SCALAR_IPRINVIP: "ECPscalar_iprinvip",
}

_INT1E_COMPS: dict[_Op1e, int] = {
    op: (
        1
        if op in (_Op1e.OVLP, _Op1e.KIN, _Op1e.NUC, _Op1e.RINV, _Op1e.ECP_SCALAR)
        else 3
        if op
        in (
            _Op1e.IPOVLP,
            _Op1e.IPKIN,
            _Op1e.IPNUC,
            _Op1e.IPRINV,
            _Op1e.ECP_SCALAR_IPNUC,
            _Op1e.ECP_SCALAR_IPRINV,
        )
        else 9
    )
    for op in _Op1e
}

_INT2E_NAMES: dict[_Op2e, str] = {
    _Op2e.ERI: "int2e",
    _Op2e.IP1: "int2e_ip1",
    _Op2e.IPIP1: "int2e_ipip1",
    _Op2e.IP1IP2: "int2e_ip1ip2",
    _Op2e.IPVIP1: "int2e_ipvip1",
}

_INT2E_COMPS: dict[_Op2e, int] = {
    _Op2e.ERI: 1,
    _Op2e.IP1: 3,
    _Op2e.IPIP1: 9,
    _Op2e.IP1IP2: 9,
    _Op2e.IPVIP1: 9,
}

_DF_NAMES: dict[_OpDf, str] = {
    _OpDf.INT3C2E: "int3c2e",
    _OpDf.INT3C2E_IP1: "int3c2e_ip1",
    _OpDf.INT3C2E_IP2: "int3c2e_ip2",
    _OpDf.INT3C2E_IPIP1: "int3c2e_ipip1",
    _OpDf.INT3C2E_IPVIP1: "int3c2e_ipvip1",
    _OpDf.INT3C2E_IP1IP2: "int3c2e_ip1ip2",
    _OpDf.INT3C2E_IPIP2: "int3c2e_ipip2",
    _OpDf.INT2C2E: "int2c2e",
    _OpDf.INT2C2E_IP1: "int2c2e_ip1",
    _OpDf.INT2C2E_IP2: "int2c2e_ip2",
    _OpDf.INT2C2E_IPIP1: "int2c2e_ipip1",
    _OpDf.INT2C2E_IP1IP2: "int2c2e_ip1ip2",
}

_DF_COMPS: dict[_OpDf, int] = {
    _OpDf.INT3C2E: 1,
    _OpDf.INT3C2E_IP1: 3,
    _OpDf.INT3C2E_IP2: 3,
    _OpDf.INT3C2E_IPIP1: 9,
    _OpDf.INT3C2E_IPVIP1: 9,
    _OpDf.INT3C2E_IP1IP2: 9,
    _OpDf.INT3C2E_IPIP2: 9,
    _OpDf.INT2C2E: 1,
    _OpDf.INT2C2E_IP1: 3,
    _OpDf.INT2C2E_IP2: 3,
    _OpDf.INT2C2E_IPIP1: 9,
    _OpDf.INT2C2E_IP1IP2: 9,
}


class LibcintUnavailableError(ImportError):
    """The libcint backend or phydrax-libcint wrapper is not available."""


class LibcintStatus(IntEnum):
    """Call status codes of the ``phydrax-libcint`` C ABI."""

    OK = 0
    INVALID_ARGUMENT = 1
    NONFINITE_INPUT = 2
    RANGE_ERROR = 3
    INVALID_INPUT = 4
    NOT_BOUND = 5
    SYMBOL_MISSING = 6
    LOAD_FAILURE = 7
    ALLOCATION_FAILURE = 8
    INDEX_RANGE_ERROR = 9
    INTERNAL_ERROR = 10


class LibcintError(RuntimeError):
    """The libcint C ABI refused a call for resource, symbol, or internal reasons."""

    def __init__(self, status: LibcintStatus, message: str, /) -> None:
        super().__init__(f"{message} (libcint status {status.name})")
        self.status = status


_P = ctypes.c_void_p
_I32 = ctypes.c_int32
_I64 = ctypes.c_int64
_F64 = ctypes.c_double
_CSTR = ctypes.c_char_p

_FFI_SIGNATURES: Mapping[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_libcint_version": (_CSTR, ()),
    "phx_libcint_build_hash": (_CSTR, ()),
    "phx_libcint_self_test": (_I32, (ctypes.POINTER(_I32),)),
    "phx_libcint_has_xla_ffi": (_I32, ()),
    "phx_libcint_ffi_handler_count": (_I64, ()),
    "phx_libcint_ffi_handler_name": (_CSTR, (_I64,)),
    "phx_libcint_ffi_handler_ptr": (_P, (_I64,)),
    "phx_libcint_bind_library": (_I32, (_CSTR,)),
    "phx_libcint_bind_table": (_I32, (_P, _CSTR)),
    "phx_libcint_unbind_library": (_I32, ()),
    "phx_libcint_is_bound": (_I32, ()),
    "phx_libcint_bound_path": (_CSTR, ()),
    "phx_libcint_has_symbol": (_I32, (_I32, _I32, _I32)),
    "phx_libcint_gto_norm": (_I32, (_I32, _F64, ctypes.POINTER(_F64))),
    "phx_libcint_component_count": (_I32, (_I32, _I32)),
    "phx_libcint_int1e": (
        _I32,
        (_I32, _I32, _P, _I32, _P, _I32, _I32, _P, _I64, _I32, _P, _I64),
    ),
    "phx_libcint_schwarz_bounds": (
        _I32,
        (_I32, _P, _I32, _P, _I32, _P, _I64, _I32, _P, _I64),
    ),
    "phx_libcint_int2e": (
        _I32,
        (_I32, _I32, _P, _I32, _P, _I32, _P, _I64, _F64, _I32, _P, _I64),
    ),
    "phx_libcint_direct_jk": (
        _I32,
        (
            _I32,
            _P,
            _I32,
            _P,
            _I32,
            _P,
            _I64,
            _P,
            _I32,
            _F64,
            _I32,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_libcint_direct_jk_jvp1": (
        _I32,
        (_I32, _P, _I32, _P, _I32, _P, _I64, _P, _I32, _P, _F64, _I32, _P, _P),
    ),
    "phx_libcint_direct_jk_jvp2": (
        _I32,
        (_I32, _P, _I32, _P, _I32, _P, _I64, _P, _I32, _P, _P, _F64, _I32, _P, _P),
    ),
    "phx_libcint_direct_jk_vjp": (
        _I32,
        (_I32, _P, _I32, _P, _I32, _P, _I64, _P, _P, _P, _I32, _F64, _I32, _P),
    ),
    "phx_libcint_int3c2e": (
        _I32,
        (_I32, _I32, _P, _I32, _P, _I32, _I32, _P, _I64, _I32, _P, _I64),
    ),
    "phx_libcint_int2c2e": (
        _I32,
        (_I32, _I32, _P, _I32, _P, _I32, _P, _I64, _I32, _P, _I64),
    ),
}

_FFI_REGISTER_LOCK = threading.Lock()
_REGISTERED_FFI_TARGETS: dict[str, int] = {}


def _raise_for_status(status: int, operation: str, /) -> None:
    code = LibcintStatus(status)
    match code:
        case LibcintStatus.OK:
            return
        case LibcintStatus.NONFINITE_INPUT:
            raise ValueError(f"{operation}: inputs must be finite.")
        case (
            LibcintStatus.INVALID_ARGUMENT
            | LibcintStatus.INVALID_INPUT
            | LibcintStatus.RANGE_ERROR
        ):
            raise ValueError(f"{operation}: invalid input ({code.name}).")
        case LibcintStatus.INDEX_RANGE_ERROR:
            raise OverflowError(f"{operation}: native index range exceeded.")
        case LibcintStatus.NOT_BOUND:
            raise LibcintUnavailableError(
                f"{operation}: no underlying libcint shared library is bound."
            )
        case LibcintStatus.SYMBOL_MISSING:
            raise NotImplementedError(
                f"{operation}: the bound libcint library does not export this integral symbol."
            )
        case _:
            raise LibcintError(code, f"{operation}: native libcint call failed")


def _identity_text(
    function: Callable[[], object], symbol: str, path: Path, /
) -> tuple[str | None, str | None]:
    raw = function()
    if not isinstance(raw, bytes):
        return None, f"libcint wrapper {str(path)!r} returned null from {symbol}."
    try:
        value = raw.decode("ascii")
    except UnicodeDecodeError:
        return None, f"libcint wrapper {str(path)!r} returned non-ASCII {symbol}."
    if not value:
        return None, f"libcint wrapper {str(path)!r} returned an empty {symbol}."
    return value, None


def _shared_lib_suffixes() -> tuple[str, ...]:
    match sys.platform:
        case "darwin":
            return (".dylib", ".so")
        case "win32":
            return (".dll",)
        case _:
            return (".so",)


def _discover_pyscf_libcint() -> Path | None:
    """Locate ``pyscf``'s bundled ``libcint`` without importing ``pyscf``."""
    spec = importlib.util.find_spec("pyscf")
    if spec is None or not spec.submodule_search_locations:
        return None
    suffixes = _shared_lib_suffixes()
    for root in spec.submodule_search_locations:
        lib_dir = Path(root) / "lib"
        for directory in (lib_dir / "deps" / "lib", lib_dir / "deps" / "lib64", lib_dir):
            if not directory.is_dir():
                continue
            candidates = sorted(
                path
                for path in directory.iterdir()
                if path.is_file()
                and path.name.startswith(("libcint", "cint"))
                and any(
                    path.name.endswith(suffix) or f"{suffix}." in path.name
                    for suffix in suffixes
                )
            )
            if candidates:
                return candidates[0]
    return None


def _discover_packaged_ffi() -> Path | None:
    if importlib.util.find_spec("phydrax_libcint") is None:
        return None
    try:
        path = Path(importlib.import_module("phydrax_libcint").library_path())
    except (ImportError, OSError, AttributeError):
        return None
    return path if path.is_file() else None


def _discover_system_libcint() -> Path | None:
    found = ctypes.util.find_library("cint")
    if found is None:
        return None
    path = Path(found)
    if path.is_absolute() or sys.platform == "win32":
        return path.absolute() if path.is_file() else None

    # POSIX find_library may return only a soname. Let the loader resolve it,
    # then ask for the actual image so hashing and adjacent-library lookup use
    # the same file as the C ABI wrapper.
    class _DlInfo(ctypes.Structure):
        _fields_ = [
            ("dli_fname", ctypes.c_char_p),
            ("dli_fbase", _P),
            ("dli_sname", ctypes.c_char_p),
            ("dli_saddr", _P),
        ]

    try:
        library = ctypes.CDLL(found)
        address = ctypes.cast(library["int1e_ovlp_sph"], _P)
        dladdr = ctypes.CDLL(ctypes.util.find_library("dl")).dladdr
    except (AttributeError, OSError):
        return None
    dladdr.argtypes = (_P, ctypes.POINTER(_DlInfo))
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if dladdr(address, ctypes.byref(info)) == 0 or not info.dli_fname:
        return None
    resolved = Path(os.fsdecode(info.dli_fname)).absolute()
    return resolved if resolved.is_file() else None


def _discover_raw_libcint(sibling_dir: Path | None = None, /) -> Path | None:
    suffixes = _shared_lib_suffixes()
    if sibling_dir is not None and sibling_dir.is_dir():
        for name in ("libcint", "cint"):
            for suffix in suffixes:
                candidate = sibling_dir / f"{name}{suffix}"
                if candidate.is_file():
                    return candidate
    return _discover_pyscf_libcint() or _discover_system_libcint()


def _discover_sibling_libcgto(libcint_path: Path, /) -> Path | None:
    """Locate PySCF's ``libcgto`` for separately distributed ECP kernels."""
    parent = libcint_path.parent
    directories = (parent,)
    if parent.name in ("lib", "lib64") and parent.parent.name == "deps":
        directories += (parent.parent.parent,)
    for directory in directories:
        for name in ("libcgto", "cgto"):
            for suffix in _shared_lib_suffixes():
                candidate = directory / f"{name}{suffix}"
                if candidate.is_file():
                    return candidate
        if directory.is_dir():
            candidates = sorted(
                path
                for path in directory.iterdir()
                if path.is_file()
                and path.name.startswith(("libcgto", "cgto"))
                and any(f"{suffix}." in path.name for suffix in _shared_lib_suffixes())
            )
            if candidates:
                return candidates[0]
    return None


def _load_sibling_ecp_cdll(libcint_path: Path, /) -> ctypes.CDLL | None:
    cgto_path = _discover_sibling_libcgto(libcint_path)
    if cgto_path is None:
        return None
    try:
        return ctypes.CDLL(str(cgto_path))
    except OSError:
        return None


def _file_sha256(path: Path, /) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@final
class LibcintFFILibrary:
    """Loaded ``libphydrax_libcint`` C ABI wrapper library."""

    __slots__ = (
        "_functions",
        "_library",
        "build_hash",
        "ffi_handlers",
        "has_xla_ffi",
        "path",
        "version",
    )

    def __init__(
        self,
        library: ctypes.CDLL,
        functions: Mapping[str, Callable[..., Any]],
        path: Path,
        version: str,
        build_hash: str,
        *,
        has_xla_ffi: bool,
        ffi_handlers: tuple[tuple[str, int], ...],
    ) -> None:
        self._library = library
        self._functions = functions
        self.path = path
        self.version = version
        self.build_hash = build_hash
        self.has_xla_ffi = has_xla_ffi
        self.ffi_handlers = ffi_handlers

    def __getitem__(self, name: str, /) -> Any:
        return self._functions[name]

    @property
    def is_bound(self) -> bool:
        return bool(self._functions["phx_libcint_is_bound"]())

    @property
    def bound_path(self) -> str:
        raw = self._functions["phx_libcint_bound_path"]()
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else ""

    def bind_library(self, path: Path | str, /) -> None:
        status = int(
            self._functions["phx_libcint_bind_library"](str(path).encode("utf-8"))
        )
        _raise_for_status(status, "phx_libcint_bind_library")

    def unbind_library(self) -> None:
        status = int(self._functions["phx_libcint_unbind_library"]())
        _raise_for_status(status, "phx_libcint_unbind_library")

    def has_symbol(self, category: int, op_code: int, is_sph: bool, /) -> bool:
        return bool(
            self._functions["phx_libcint_has_symbol"](
                category, op_code, 1 if is_sph else 0
            )
        )

    def register_cpu_ffi_targets(self) -> tuple[str, ...]:
        if not self.has_xla_ffi or not self.ffi_handlers:
            return ()
        import jax.ffi

        with _FFI_REGISTER_LOCK:
            for name, pointer in self.ffi_handlers:
                if _REGISTERED_FFI_TARGETS.get(name) == pointer:
                    continue
                jax.ffi.register_ffi_target(
                    name,
                    jax.ffi.pycapsule(ctypes.c_void_p(pointer)),
                    platform="cpu",
                )
                _REGISTERED_FFI_TARGETS[name] = pointer
        return tuple(name for name, _ in self.ffi_handlers)


def _bind_ffi_wrapper(library: ctypes.CDLL, path: Path, /) -> LibcintFFILibrary | str:
    functions: dict[str, Any] = {}
    missing: list[str] = []
    for name, (restype, argtypes) in _FFI_SIGNATURES.items():
        try:
            fn = library[name]
        except AttributeError:
            missing.append(name)
            continue
        fn.restype = restype
        fn.argtypes = argtypes
        functions[name] = fn
    if missing:
        return (
            f"phydrax-libcint library {str(path)!r} lacks C ABI symbols "
            f"{', '.join(missing)}."
        )
    version, error = _identity_text(
        functions["phx_libcint_version"], "phx_libcint_version", path
    )
    if error is not None or version is None:
        return error or f"phydrax-libcint {str(path)!r} returned an invalid version."
    build_hash, error = _identity_text(
        functions["phx_libcint_build_hash"], "phx_libcint_build_hash", path
    )
    if error is not None or build_hash is None:
        return error or f"phydrax-libcint {str(path)!r} returned an invalid build hash."
    if len(build_hash) != 64 or any(c not in "0123456789abcdef" for c in build_hash):
        return f"phydrax-libcint {str(path)!r} returned an invalid build hash."
    try:
        required = importlib.metadata.version("phydrax")
    except importlib.metadata.PackageNotFoundError:
        return (
            "The phydrax-libcint release cannot be verified: phydrax distribution "
            "metadata is not installed."
        )
    if version != required:
        return (
            f"phydrax-libcint library {str(path)!r} is release {version}, "
            f"but phydrax {required} requires phydrax-libcint=={required}."
        )
    failed_check = _I32(0)
    if functions["phx_libcint_self_test"](ctypes.byref(failed_check)):
        return (
            f"phydrax-libcint library {str(path)!r} failed deterministic FP64 "
            f"self-test check {failed_check.value}."
        )
    has_xla_ffi = bool(functions["phx_libcint_has_xla_ffi"]())
    count = int(functions["phx_libcint_ffi_handler_count"]())
    handlers: list[tuple[str, int]] = []
    for index in range(max(count, 0)):
        raw_name = functions["phx_libcint_ffi_handler_name"](index)
        raw_ptr = functions["phx_libcint_ffi_handler_ptr"](index)
        if isinstance(raw_name, bytes) and raw_ptr:
            handlers.append((raw_name.decode("ascii"), int(raw_ptr)))
    return LibcintFFILibrary(
        library,
        functions,
        path,
        version,
        build_hash,
        has_xla_ffi=has_xla_ffi,
        ffi_handlers=tuple(handlers),
    )


def load_libcint_ffi(path: Path | str | None = None, /) -> LibcintFFILibrary:
    """Load the ``phydrax-libcint`` C ABI wrapper directly (even before binding libcint)."""
    target: Path | None
    if path is not None:
        target = Path(path)
    else:
        configured = (library_input("libcint") or "").strip()
        target = Path(configured) if configured else _discover_packaged_ffi()
    if target is None or not target.is_file():
        raise LibcintUnavailableError(
            "phydrax-libcint wrapper library was not found; install 'phydrax-libcint' "
            f"or set {LIBRARY_ENVIRONMENT['libcint']}."
        )
    try:
        cdll = ctypes.CDLL(str(target))
    except OSError as error:
        raise LibcintUnavailableError(
            f"phydrax-libcint library {str(target)!r} cannot be loaded: {error}"
        ) from error
    bound = _bind_ffi_wrapper(cdll, target)
    if isinstance(bound, str):
        raise LibcintUnavailableError(bound)
    return bound


def _shell_ao_offsets(
    bas: np.ndarray, nbas: int, is_sph: bool, /
) -> tuple[np.ndarray, np.ndarray, int]:
    offsets = np.empty((nbas,), dtype=np.int32)
    dims = np.empty((nbas,), dtype=np.int32)
    total = 0
    for s in range(nbas):
        ang = int(bas[s, _ANG_OF])
        nctr = int(bas[s, _NCTR_OF])
        dim = (2 * ang + 1 if is_sph else (ang + 1) * (ang + 2) // 2) * nctr
        offsets[s] = total
        dims[s] = dim
        total += dim
    return offsets, dims, total


@final
class LibcintLibrary:
    """Unified runtime handle backed by either ``phydrax-libcint`` or raw ``libcint``."""

    __slots__ = (
        "_ffi",
        "_raw",
        "_raw_cache",
        "_raw_ecp",
        "backend_path",
        "identity",
        "kind",
        "path",
    )

    def __init__(
        self,
        *,
        kind: Literal["phydrax-libcint", "libcint"],
        path: Path,
        backend_path: str,
        identity: str,
        ffi: LibcintFFILibrary | None = None,
        raw: ctypes.CDLL | None = None,
        raw_ecp: ctypes.CDLL | None = None,
    ) -> None:
        self.kind = kind
        self.path = path
        self.backend_path = backend_path
        self.identity = identity
        self._ffi = ffi
        self._raw = raw
        self._raw_ecp = raw_ecp
        self._raw_cache: dict[str, Any] = {}

    @property
    def ffi(self) -> LibcintFFILibrary | None:
        return self._ffi

    def _raw_symbol(self, name: str, /) -> Any:
        if name in self._raw_cache:
            return self._raw_cache[name]
        if self._raw is None:
            return None
        fn: Any = None
        try:
            fn = self._raw[name]
        except AttributeError:
            if name.startswith("ECPscalar") and self._raw_ecp is not None:
                try:
                    fn = self._raw_ecp[name]
                except AttributeError:
                    fn = None
        if fn is None:
            self._raw_cache[name] = None
            return None
        fn.restype = _I32
        fn.argtypes = (_P, _P, _P, _P, _I32, _P, _I32, _P, _P, _P)
        self._raw_cache[name] = fn
        return fn

    def has_1e(self, op: _Op1e, is_sph: bool, /) -> bool:
        if self._ffi is not None:
            return self._ffi.has_symbol(_CAT_INT1E, int(op), is_sph)
        suffix = "_sph" if is_sph else "_cart"
        return self._raw_symbol(f"{_INT1E_NAMES[op]}{suffix}") is not None

    def has_2e(self, op: _Op2e, is_sph: bool, /) -> bool:
        if self._ffi is not None:
            return self._ffi.has_symbol(_CAT_INT2E, int(op), is_sph)
        suffix = "_sph" if is_sph else "_cart"
        return self._raw_symbol(f"{_INT2E_NAMES[op]}{suffix}") is not None

    def has_df(self, op: _OpDf, is_sph: bool, /) -> bool:
        if self._ffi is not None:
            return self._ffi.has_symbol(_CAT_DF, int(op), is_sph)
        suffix = "_sph" if is_sph else "_cart"
        return self._raw_symbol(f"{_DF_NAMES[op]}{suffix}") is not None

    def int1e(
        self,
        op: _Op1e,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        nbas_ao: int,
        env: np.ndarray,
        nao: int,
        *,
        num_threads: int = 1,
    ) -> np.ndarray:
        ncomp = _INT1E_COMPS[op]
        out_shape = (nao, nao) if ncomp == 1 else (ncomp, nao, nao)
        out = np.zeros(out_shape, dtype=np.float64)
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            status = int(
                self._ffi["phx_libcint_int1e"](
                    int(op),
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    nbas_ao,
                    env_c.ctypes.data,
                    env_c.size,
                    num_threads,
                    out.ctypes.data,
                    out.size,
                )
            )
            _raise_for_status(status, _INT1E_NAMES[op])
            return out
        return self._raw_int1e(op, is_sph, atm_c, bas_c, nbas_ao, env_c, nao)

    def _raw_int1e(
        self,
        op: _Op1e,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        nbas_ao: int,
        env: np.ndarray,
        nao: int,
    ) -> np.ndarray:
        suffix = "_sph" if is_sph else "_cart"
        fn = self._raw_symbol(f"{_INT1E_NAMES[op]}{suffix}")
        if fn is None:
            raise NotImplementedError(
                f"libcint library does not export {_INT1E_NAMES[op]}{suffix}."
            )
        ncomp = _INT1E_COMPS[op]
        symmetric = op in (
            _Op1e.OVLP,
            _Op1e.KIN,
            _Op1e.NUC,
            _Op1e.RINV,
            _Op1e.ECP_SCALAR,
        )
        offsets, dims, _ = _shell_ao_offsets(bas, nbas_ao, is_sph)
        out = np.zeros((ncomp, nao, nao), dtype=np.float64)
        shls = np.zeros((2,), dtype=np.int32)
        dim_arr = np.zeros((2,), dtype=np.int32)
        max_dim = int(np.max(dims)) if dims.size else 1
        buf = np.empty((ncomp * max_dim * max_dim,), dtype=np.float64)
        for i in range(nbas_ao):
            j_start = i if symmetric else 0
            for j in range(j_start, nbas_ao):
                di, dj = int(dims[i]), int(dims[j])
                oi, oj = int(offsets[i]), int(offsets[j])
                shls[0], shls[1] = i, j
                dim_arr[0], dim_arr[1] = di, dj
                nz = int(
                    fn(
                        buf.ctypes.data,
                        dim_arr.ctypes.data,
                        shls.ctypes.data,
                        atm.ctypes.data,
                        atm.shape[0],
                        bas.ctypes.data,
                        nbas_ao,
                        env.ctypes.data,
                        None,
                        None,
                    )
                )
                if nz == 0:
                    continue
                block = (
                    buf[: ncomp * di * dj].reshape((ncomp, dj, di)).transpose((0, 2, 1))
                )
                out[:, oi : oi + di, oj : oj + dj] = block
                if symmetric and i != j:
                    out[:, oj : oj + dj, oi : oi + di] = block.transpose((0, 2, 1))
        return out[0] if ncomp == 1 else out

    def int2e(
        self,
        op: _Op2e,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        nao: int,
        *,
        screening_threshold: float = 0.0,
        num_threads: int = 1,
    ) -> np.ndarray:
        ncomp = _INT2E_COMPS[op]
        out_shape = (nao, nao, nao, nao) if ncomp == 1 else (ncomp, nao, nao, nao, nao)
        out = np.zeros(out_shape, dtype=np.float64)
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            status = int(
                self._ffi["phx_libcint_int2e"](
                    int(op),
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    env_c.ctypes.data,
                    env_c.size,
                    screening_threshold,
                    num_threads,
                    out.ctypes.data,
                    out.size,
                )
            )
            _raise_for_status(status, _INT2E_NAMES[op])
            return out
        return self._raw_int2e(
            op,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        )

    def _raw_schwarz_bounds(
        self,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        dims: np.ndarray,
    ) -> np.ndarray:
        suffix = "_sph" if is_sph else "_cart"
        eri_fn = self._raw_symbol(f"{_INT2E_NAMES[_Op2e.ERI]}{suffix}")
        if eri_fn is None:
            raise NotImplementedError(
                f"libcint library does not export {_INT2E_NAMES[_Op2e.ERI]}{suffix}."
            )
        nbas = bas.shape[0]
        bounds = np.zeros((nbas, nbas), dtype=np.float64)
        shls = np.zeros((4,), dtype=np.int32)
        dim_arr = np.zeros((4,), dtype=np.int32)
        max_dim = int(np.max(dims)) if dims.size else 1
        buf = np.empty((max_dim**4,), dtype=np.float64)
        for i in range(nbas):
            di = int(dims[i])
            for j in range(i, nbas):
                dj = int(dims[j])
                shls[0], shls[1], shls[2], shls[3] = i, j, i, j
                dim_arr[0], dim_arr[1], dim_arr[2], dim_arr[3] = di, dj, di, dj
                nz = int(
                    eri_fn(
                        buf.ctypes.data,
                        dim_arr.ctypes.data,
                        shls.ctypes.data,
                        atm.ctypes.data,
                        atm.shape[0],
                        bas.ctypes.data,
                        nbas,
                        env.ctypes.data,
                        None,
                        None,
                    )
                )
                if nz == 0:
                    continue
                block = (
                    buf[: di * dj * di * dj]
                    .reshape((dj, di, dj, di))
                    .transpose((3, 2, 1, 0))
                )
                idx_i = np.arange(di, dtype=np.intp)
                idx_j = np.arange(dj, dtype=np.intp)
                diag = block[
                    idx_i[:, None], idx_j[None, :], idx_i[:, None], idx_j[None, :]
                ]
                qij = float(np.sqrt(np.max(np.abs(diag))))
                bounds[i, j] = qij
                bounds[j, i] = qij
        return bounds

    def _raw_int2e(
        self,
        op: _Op2e,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        nao: int,
        *,
        screening_threshold: float = 0.0,
    ) -> np.ndarray:
        suffix = "_sph" if is_sph else "_cart"
        fn = self._raw_symbol(f"{_INT2E_NAMES[op]}{suffix}")
        if fn is None:
            raise NotImplementedError(
                f"libcint library does not export {_INT2E_NAMES[op]}{suffix}."
            )
        ncomp = _INT2E_COMPS[op]
        nbas = bas.shape[0]
        offsets, dims, _ = _shell_ao_offsets(bas, nbas, is_sph)
        use_schwarz = screening_threshold > 0.0
        schwarz = (
            self._raw_schwarz_bounds(is_sph, atm, bas, env, dims) if use_schwarz else None
        )
        out = np.zeros((ncomp, nao, nao, nao, nao), dtype=np.float64)
        shls = np.zeros((4,), dtype=np.int32)
        dim_arr = np.zeros((4,), dtype=np.int32)
        max_dim = int(np.max(dims)) if dims.size else 1
        buf = np.empty((ncomp * max_dim**4,), dtype=np.float64)
        sym_kl = op is not _Op2e.IP1IP2
        for i in range(nbas):
            for j in range(nbas):
                qij = float(schwarz[i, j]) if schwarz is not None else 0.0
                for k in range(nbas):
                    l_start = k if sym_kl else 0
                    for l_idx in range(l_start, nbas):
                        if (
                            schwarz is not None
                            and qij * float(schwarz[k, l_idx]) < screening_threshold
                        ):
                            continue
                        di, dj, dk, dl = (
                            int(dims[i]),
                            int(dims[j]),
                            int(dims[k]),
                            int(dims[l_idx]),
                        )
                        oi, oj, ok, ol = (
                            int(offsets[i]),
                            int(offsets[j]),
                            int(offsets[k]),
                            int(offsets[l_idx]),
                        )
                        shls[0], shls[1], shls[2], shls[3] = i, j, k, l_idx
                        dim_arr[0], dim_arr[1], dim_arr[2], dim_arr[3] = di, dj, dk, dl
                        nz = int(
                            fn(
                                buf.ctypes.data,
                                dim_arr.ctypes.data,
                                shls.ctypes.data,
                                atm.ctypes.data,
                                atm.shape[0],
                                bas.ctypes.data,
                                nbas,
                                env.ctypes.data,
                                None,
                                None,
                            )
                        )
                        if nz == 0:
                            continue
                        block = (
                            buf[: ncomp * di * dj * dk * dl]
                            .reshape((ncomp, dl, dk, dj, di))
                            .transpose((0, 4, 3, 2, 1))
                        )
                        out[:, oi : oi + di, oj : oj + dj, ok : ok + dk, ol : ol + dl] = (
                            block
                        )
                        if sym_kl and k != l_idx:
                            out[
                                :, oi : oi + di, oj : oj + dj, ol : ol + dl, ok : ok + dk
                            ] = block.transpose((0, 1, 2, 4, 3))
        return out[0] if ncomp == 1 else out

    def direct_jk(
        self,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        density: np.ndarray,
        *,
        screening_threshold: float = 0.0,
        num_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        dens = np.ascontiguousarray(density, dtype=np.float64)
        nao = dens.shape[0]
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            out_j = np.zeros((nao, nao), dtype=np.float64)
            out_k = np.zeros((nao, nao), dtype=np.float64)
            retained = _I64(0)
            screened = _I64(0)
            status = int(
                self._ffi["phx_libcint_direct_jk"](
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    env_c.ctypes.data,
                    env_c.size,
                    dens.ctypes.data,
                    nao,
                    screening_threshold,
                    num_threads,
                    out_j.ctypes.data,
                    out_k.ctypes.data,
                    ctypes.byref(retained),
                    ctypes.byref(screened),
                )
            )
            _raise_for_status(status, "direct_jk")
            return out_j, out_k
        eri = self._raw_int2e(
            _Op2e.ERI,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        )
        j_mat = np.ascontiguousarray(
            np.einsum("cd,abcd->ab", dens, eri, optimize=True), dtype=np.float64
        )
        k_mat = np.ascontiguousarray(
            np.einsum("bd,abcd->ac", dens, eri, optimize=True), dtype=np.float64
        )
        return j_mat, k_mat

    def direct_jk_jvp1(
        self,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        density: np.ndarray,
        d_positions: np.ndarray,
        ao_centers: np.ndarray,
        *,
        screening_threshold: float = 0.0,
        num_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        dens = np.ascontiguousarray(density, dtype=np.float64)
        dpos = np.ascontiguousarray(d_positions, dtype=np.float64)
        nao = dens.shape[0]
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            out_dj = np.zeros((nao, nao), dtype=np.float64)
            out_dk = np.zeros((nao, nao), dtype=np.float64)
            status = int(
                self._ffi["phx_libcint_direct_jk_jvp1"](
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    env_c.ctypes.data,
                    env_c.size,
                    dens.ctypes.data,
                    nao,
                    dpos.ctypes.data,
                    screening_threshold,
                    num_threads,
                    out_dj.ctypes.data,
                    out_dk.ctypes.data,
                )
            )
            _raise_for_status(status, "direct_jk_jvp1")
            return out_dj, out_dk
        ip1 = self._raw_int2e(
            _Op2e.IP1,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        )
        dr_ao = np.asarray(dpos[ao_centers], dtype=np.float64)
        d_eri = -(
            np.einsum("ax,xabcd->abcd", dr_ao, ip1, optimize=True)
            + np.einsum("bx,xbacd->abcd", dr_ao, ip1, optimize=True)
            + np.einsum("cx,xcdab->abcd", dr_ao, ip1, optimize=True)
            + np.einsum("dx,xdcab->abcd", dr_ao, ip1, optimize=True)
        )
        return (
            np.ascontiguousarray(
                np.einsum("cd,abcd->ab", dens, d_eri, optimize=True), dtype=np.float64
            ),
            np.ascontiguousarray(
                np.einsum("bd,abcd->ac", dens, d_eri, optimize=True), dtype=np.float64
            ),
        )

    def direct_jk_jvp2(
        self,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        density: np.ndarray,
        d_positions_1: np.ndarray,
        d_positions_2: np.ndarray,
        ao_centers: np.ndarray,
        *,
        screening_threshold: float = 0.0,
        num_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        dens = np.ascontiguousarray(density, dtype=np.float64)
        dpos1 = np.ascontiguousarray(d_positions_1, dtype=np.float64)
        dpos2 = np.ascontiguousarray(d_positions_2, dtype=np.float64)
        nao = dens.shape[0]
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            out_ddj = np.zeros((nao, nao), dtype=np.float64)
            out_ddk = np.zeros((nao, nao), dtype=np.float64)
            status = int(
                self._ffi["phx_libcint_direct_jk_jvp2"](
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    env_c.ctypes.data,
                    env_c.size,
                    dens.ctypes.data,
                    nao,
                    dpos1.ctypes.data,
                    dpos2.ctypes.data,
                    screening_threshold,
                    num_threads,
                    out_ddj.ctypes.data,
                    out_ddk.ctypes.data,
                )
            )
            _raise_for_status(status, "direct_jk_jvp2")
            return out_ddj, out_ddk
        ipip1 = self._raw_int2e(
            _Op2e.IPIP1,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        ).reshape((3, 3, nao, nao, nao, nao))
        ipvip1 = self._raw_int2e(
            _Op2e.IPVIP1,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        ).reshape((3, 3, nao, nao, nao, nao))
        ip1ip2 = self._raw_int2e(
            _Op2e.IP1IP2,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        ).reshape((3, 3, nao, nao, nao, nao))
        dr1 = np.asarray(dpos1[ao_centers], dtype=np.float64)
        dr2 = np.asarray(dpos2[ao_centers], dtype=np.float64)
        d_ip1 = -(
            np.einsum("ay,xyabcd->xabcd", dr2, ipip1, optimize=True)
            + np.einsum("by,xyabcd->xabcd", dr2, ipvip1, optimize=True)
            + np.einsum("cy,xyabcd->xabcd", dr2, ip1ip2, optimize=True)
            + np.einsum("dy,xyabdc->xabcd", dr2, ip1ip2, optimize=True)
        )
        dd_eri = -(
            np.einsum("ax,xabcd->abcd", dr1, d_ip1, optimize=True)
            + np.einsum("bx,xbacd->abcd", dr1, d_ip1, optimize=True)
            + np.einsum("cx,xcdab->abcd", dr1, d_ip1, optimize=True)
            + np.einsum("dx,xdcab->abcd", dr1, d_ip1, optimize=True)
        )
        return (
            np.ascontiguousarray(
                np.einsum("cd,abcd->ab", dens, dd_eri, optimize=True), dtype=np.float64
            ),
            np.ascontiguousarray(
                np.einsum("bd,abcd->ac", dens, dd_eri, optimize=True), dtype=np.float64
            ),
        )

    def direct_jk_vjp(
        self,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        density: np.ndarray,
        cotangent_j: np.ndarray,
        cotangent_k: np.ndarray,
        ao_centers: np.ndarray,
        *,
        screening_threshold: float = 0.0,
        num_threads: int = 1,
    ) -> np.ndarray:
        dens = np.ascontiguousarray(density, dtype=np.float64)
        ct_j = np.ascontiguousarray(cotangent_j, dtype=np.float64)
        ct_k = np.ascontiguousarray(cotangent_k, dtype=np.float64)
        nao = dens.shape[0]
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        natm = atm_c.shape[0]
        if self._ffi is not None:
            out_grad = np.zeros((natm, 3), dtype=np.float64)
            status = int(
                self._ffi["phx_libcint_direct_jk_vjp"](
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    natm,
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    env_c.ctypes.data,
                    env_c.size,
                    dens.ctypes.data,
                    ct_j.ctypes.data,
                    ct_k.ctypes.data,
                    nao,
                    screening_threshold,
                    num_threads,
                    out_grad.ctypes.data,
                )
            )
            _raise_for_status(status, "direct_jk_vjp")
            return out_grad
        ip1 = self._raw_int2e(
            _Op2e.IP1,
            is_sph,
            atm_c,
            bas_c,
            env_c,
            nao,
            screening_threshold=screening_threshold,
        )
        j_sym = ct_j + ct_j.T
        d_sym = dens + dens.T
        g_ao = -(
            np.einsum("xabcd,ab,cd->ax", ip1, j_sym, dens, optimize=True)
            + np.einsum("xabcd,cd,ab->ax", ip1, ct_j, d_sym, optimize=True)
            + np.einsum("xabcd,ac,bd->ax", ip1, ct_k, dens, optimize=True)
            + np.einsum("xabcd,bc,ad->ax", ip1, ct_k, dens, optimize=True)
            + np.einsum("xabcd,ca,db->ax", ip1, ct_k, dens, optimize=True)
            + np.einsum("xabcd,cb,da->ax", ip1, ct_k, dens, optimize=True)
        )
        grad = np.zeros((natm, 3), dtype=np.float64)
        np.add.at(grad, ao_centers, g_ao)
        return np.ascontiguousarray(grad, dtype=np.float64)

    def int3c2e(
        self,
        op: _OpDf,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        nbas_orb: int,
        nbas_aux: int,
        env: np.ndarray,
        nao: int,
        naux: int,
        *,
        num_threads: int = 1,
    ) -> np.ndarray:
        ncomp = _DF_COMPS[op]
        out_shape = (naux, nao, nao) if ncomp == 1 else (ncomp, naux, nao, nao)
        out = np.zeros(out_shape, dtype=np.float64)
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            status = int(
                self._ffi["phx_libcint_int3c2e"](
                    int(op),
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    nbas_orb,
                    nbas_aux,
                    env_c.ctypes.data,
                    env_c.size,
                    num_threads,
                    out.ctypes.data,
                    out.size,
                )
            )
            _raise_for_status(status, _DF_NAMES[op])
            return out
        return self._raw_int3c2e(
            op, is_sph, atm_c, bas_c, nbas_orb, nbas_aux, env_c, nao, naux
        )

    def _raw_int3c2e(
        self,
        op: _OpDf,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        nbas_orb: int,
        nbas_aux: int,
        env: np.ndarray,
        nao: int,
        naux: int,
    ) -> np.ndarray:
        suffix = "_sph" if is_sph else "_cart"
        fn = self._raw_symbol(f"{_DF_NAMES[op]}{suffix}")
        if fn is None:
            raise NotImplementedError(
                f"libcint library does not export {_DF_NAMES[op]}{suffix}."
            )
        ncomp = _DF_COMPS[op]
        nbas_total = nbas_orb + nbas_aux
        offsets, dims, _ = _shell_ao_offsets(bas, nbas_total, is_sph)
        out = np.zeros((ncomp, naux, nao, nao), dtype=np.float64)
        shls = np.zeros((3,), dtype=np.int32)
        dim_arr = np.zeros((3,), dtype=np.int32)
        max_dim = int(np.max(dims)) if dims.size else 1
        buf = np.empty((ncomp * max_dim**3,), dtype=np.float64)
        sym_ij = op in (_OpDf.INT3C2E, _OpDf.INT3C2E_IP2, _OpDf.INT3C2E_IPIP2)
        for k in range(nbas_aux):
            ks = nbas_orb + k
            dk = int(dims[ks])
            ok = int(offsets[ks]) - nao
            for i in range(nbas_orb):
                j_start = i if sym_ij else 0
                for j in range(j_start, nbas_orb):
                    di, dj = int(dims[i]), int(dims[j])
                    oi, oj = int(offsets[i]), int(offsets[j])
                    shls[0], shls[1], shls[2] = i, j, ks
                    dim_arr[0], dim_arr[1], dim_arr[2] = di, dj, dk
                    nz = int(
                        fn(
                            buf.ctypes.data,
                            dim_arr.ctypes.data,
                            shls.ctypes.data,
                            atm.ctypes.data,
                            atm.shape[0],
                            bas.ctypes.data,
                            nbas_total,
                            env.ctypes.data,
                            None,
                            None,
                        )
                    )
                    if nz == 0:
                        continue
                    block = (
                        buf[: ncomp * di * dj * dk]
                        .reshape((ncomp, dk, dj, di))
                        .transpose((0, 1, 3, 2))
                    )
                    out[:, ok : ok + dk, oi : oi + di, oj : oj + dj] = block
                    if sym_ij and i != j:
                        out[:, ok : ok + dk, oj : oj + dj, oi : oi + di] = (
                            block.transpose((0, 1, 3, 2))
                        )
        return out[0] if ncomp == 1 else out

    def int2c2e(
        self,
        op: _OpDf,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        naux: int,
        *,
        num_threads: int = 1,
    ) -> np.ndarray:
        ncomp = _DF_COMPS[op]
        out_shape = (naux, naux) if ncomp == 1 else (ncomp, naux, naux)
        out = np.zeros(out_shape, dtype=np.float64)
        atm_c = np.ascontiguousarray(atm, dtype=np.int32)
        bas_c = np.ascontiguousarray(bas, dtype=np.int32)
        env_c = np.ascontiguousarray(env, dtype=np.float64)
        if self._ffi is not None:
            status = int(
                self._ffi["phx_libcint_int2c2e"](
                    int(op),
                    1 if is_sph else 0,
                    atm_c.ctypes.data,
                    atm_c.shape[0],
                    bas_c.ctypes.data,
                    bas_c.shape[0],
                    env_c.ctypes.data,
                    env_c.size,
                    num_threads,
                    out.ctypes.data,
                    out.size,
                )
            )
            _raise_for_status(status, _DF_NAMES[op])
            return out
        return self._raw_int2c2e(op, is_sph, atm_c, bas_c, env_c, naux)

    def _raw_int2c2e(
        self,
        op: _OpDf,
        is_sph: bool,
        atm: np.ndarray,
        bas: np.ndarray,
        env: np.ndarray,
        naux: int,
    ) -> np.ndarray:
        suffix = "_sph" if is_sph else "_cart"
        fn = self._raw_symbol(f"{_DF_NAMES[op]}{suffix}")
        if fn is None:
            raise NotImplementedError(
                f"libcint library does not export {_DF_NAMES[op]}{suffix}."
            )
        ncomp = _DF_COMPS[op]
        nbas = bas.shape[0]
        offsets, dims, _ = _shell_ao_offsets(bas, nbas, is_sph)
        out = np.zeros((ncomp, naux, naux), dtype=np.float64)
        shls = np.zeros((2,), dtype=np.int32)
        dim_arr = np.zeros((2,), dtype=np.int32)
        max_dim = int(np.max(dims)) if dims.size else 1
        buf = np.empty((ncomp * max_dim * max_dim,), dtype=np.float64)
        symmetric = op is _OpDf.INT2C2E
        for i in range(nbas):
            j_start = i if symmetric else 0
            for j in range(j_start, nbas):
                di, dj = int(dims[i]), int(dims[j])
                oi, oj = int(offsets[i]), int(offsets[j])
                shls[0], shls[1] = i, j
                dim_arr[0], dim_arr[1] = di, dj
                nz = int(
                    fn(
                        buf.ctypes.data,
                        dim_arr.ctypes.data,
                        shls.ctypes.data,
                        atm.ctypes.data,
                        atm.shape[0],
                        bas.ctypes.data,
                        nbas,
                        env.ctypes.data,
                        None,
                        None,
                    )
                )
                if nz == 0:
                    continue
                block = (
                    buf[: ncomp * di * dj].reshape((ncomp, dj, di)).transpose((0, 2, 1))
                )
                out[:, oi : oi + di, oj : oj + dj] = block
                if symmetric and i != j:
                    out[:, oj : oj + dj, oi : oi + di] = block.transpose((0, 2, 1))
        return out[0] if ncomp == 1 else out


def _is_raw_libcint(cdll: ctypes.CDLL, /) -> bool:
    for symbol in ("int1e_ovlp_sph", "int1e_ovlp_cart", "int2e_sph", "int2e_cart"):
        try:
            _ = cdll[symbol]
        except AttributeError:
            return False
    return True


def _is_phx_wrapper(cdll: ctypes.CDLL, /) -> bool:
    try:
        _ = cdll["phx_libcint_version"]
    except AttributeError:
        return False
    return True


def _wrap_ffi_with_backend(
    ffi: LibcintFFILibrary, raw_override: Path | None = None, /
) -> LibcintLibrary | str:
    if raw_override is not None:
        try:
            ffi.bind_library(raw_override)
        except (LibcintUnavailableError, LibcintError, ValueError) as error:
            return f"Failed to bind libcint {str(raw_override)!r} into phydrax-libcint: {error}"
    elif not ffi.is_bound:
        discovered = _discover_raw_libcint(ffi.path.parent)
        if discovered is not None:
            try:
                ffi.bind_library(discovered)
            except (LibcintUnavailableError, LibcintError, ValueError) as error:
                return f"Failed to bind discovered libcint {str(discovered)!r}: {error}"
    if not ffi.is_bound:
        return (
            "phydrax-libcint wrapper is loaded, but no underlying BSD-2 libcint "
            f"shared library was found; set {LIBRARY_ENVIRONMENT['libcint']} to "
            "libcint or install pyscf / libcint."
        )
    backend = ffi.bound_path
    return LibcintLibrary(
        kind="phydrax-libcint",
        path=ffi.path,
        backend_path=backend,
        identity=f"phydrax-libcint {ffi.version} {ffi.build_hash} ({backend})",
        ffi=ffi,
    )


@functools.cache
def _resolve_libcint(configured: str, /) -> LibcintLibrary | str:
    env_key = LIBRARY_ENVIRONMENT["libcint"]
    if configured:
        path = Path(configured)
        if not path.is_file():
            return f"{env_key} names a missing libcint library: {configured!r}."
        try:
            cdll = ctypes.CDLL(str(path))
        except OSError as error:
            return f"libcint library {str(path)!r} cannot be loaded: {error}"
        if _is_phx_wrapper(cdll):
            ffi = _bind_ffi_wrapper(cdll, path)
            if isinstance(ffi, str):
                return ffi
            return _wrap_ffi_with_backend(ffi)
        if _is_raw_libcint(cdll):
            packaged = _discover_packaged_ffi()
            if packaged is not None:
                try:
                    ffi = load_libcint_ffi(packaged)
                except LibcintUnavailableError:
                    ffi = None
                if ffi is not None:
                    wrapped = _wrap_ffi_with_backend(ffi, path)
                    if isinstance(wrapped, LibcintLibrary):
                        return wrapped
            return LibcintLibrary(
                kind="libcint",
                path=path,
                backend_path=str(path),
                identity=f"libcint {_file_sha256(path)}",
                raw=cdll,
                raw_ecp=_load_sibling_ecp_cdll(path),
            )
        return (
            f"{env_key}={configured!r} is neither a phydrax-libcint wrapper "
            "nor a compatible libcint shared library."
        )

    packaged = _discover_packaged_ffi()
    if packaged is not None:
        try:
            ffi = load_libcint_ffi(packaged)
        except LibcintUnavailableError as error:
            return str(error)
        return _wrap_ffi_with_backend(ffi)

    raw_path = _discover_raw_libcint()
    if raw_path is None:
        return (
            "The libcint backend is unavailable: install 'phydrax-libcint' "
            f"(with a BSD-2 libcint library or PySCF) or set {env_key}."
        )
    try:
        cdll = ctypes.CDLL(str(raw_path))
    except OSError as error:
        return f"libcint library {str(raw_path)!r} cannot be loaded: {error}"
    if not _is_raw_libcint(cdll):
        return f"Discovered library {str(raw_path)!r} lacks required libcint symbols."
    return LibcintLibrary(
        kind="libcint",
        path=raw_path,
        backend_path=str(raw_path),
        identity=f"libcint {_file_sha256(raw_path)}",
        raw=cdll,
        raw_ecp=_load_sibling_ecp_cdll(raw_path),
    )


def clear_libcint_cache() -> None:
    """Clear the cached libcint library resolution (primarily for tests)."""
    _resolve_libcint.cache_clear()


def _current_libcint() -> LibcintLibrary | str:
    return _resolve_libcint((library_input("libcint") or "").strip())


def libcint_available() -> bool:
    """Whether a working libcint integral backend can be loaded."""
    return not isinstance(_current_libcint(), str)


def load_libcint() -> LibcintLibrary:
    """Return the loaded libcint library or raise :class:`LibcintUnavailableError`."""
    resolved = _current_libcint()
    if isinstance(resolved, str):
        raise LibcintUnavailableError(resolved)
    return resolved


def libcint_identity() -> str:
    """Canonical identity of the loaded libcint backend."""
    return load_libcint().identity


# ===========================================================================
# Exact analytical Phydrax <-> libcint basis convention helpers & layout
# ===========================================================================


def libcint_gto_norm(angular_momentum: int, exponent: float, /) -> float:
    """Exact libcint radial primitive normalization ``CINTgto_norm(L, alpha)``."""
    angular = int(angular_momentum)
    alpha = float(exponent)
    if angular < 0 or angular > 16:
        raise ValueError("Gaussian angular momentum must lie in [0, 16].")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("Gaussian exponent must be finite and positive.")
    log_num = math.log(2.0) + (angular + 1.5) * math.log(2.0 * alpha)
    log_den = math.lgamma(angular + 1.5)
    return math.exp(0.5 * (log_num - log_den))


def libcint_cartesian_scales(angular_momentum: int, /) -> tuple[float, ...]:
    """Exact diagonal scales mapping libcint Cartesian AOs to Phydrax CCA AOs.

    Satisfies ``phi_phydrax_cart[k] = scale[k] * phi_libcint_cart[k]`` when
    libcint ``env`` stores radially unit-normalized coefficients.
    """
    angular = int(angular_momentum)
    if angular < 0 or angular > 16:
        raise ValueError("Gaussian angular momentum must lie in [0, 16].")
    exponents = cartesian_angular_exponents(angular)
    if angular <= 1:
        return tuple(1.0 for _ in exponents)
    numerator = odd_double_factorial(2 * angular + 1)
    return tuple(
        math.sqrt(
            numerator
            / (
                4.0
                * math.pi
                * odd_double_factorial(2 * a - 1)
                * odd_double_factorial(2 * b - 1)
                * odd_double_factorial(2 * c - 1)
            )
        )
        for a, b, c in exponents
    )


def libcint_spherical_orders(angular_momentum: int, /) -> tuple[int, ...]:
    """Magnetic quantum numbers ``m`` in libcint spherical component order."""
    angular = int(angular_momentum)
    if angular < 0 or angular > 16:
        raise ValueError("Gaussian angular momentum must lie in [0, 16].")
    if angular == 0:
        return (0,)
    if angular == 1:
        return (1, -1, 0)
    return tuple(range(-angular, angular + 1))


def libcint_spherical_permutation(angular_momentum: int, /) -> tuple[int, ...]:
    """Per-L permutation ``perm[native_idx] = libcint_idx`` for spherical AOs."""
    angular = int(angular_momentum)
    lc_orders = libcint_spherical_orders(angular)
    return tuple(lc_orders.index(order) for order in real_spherical_orders(angular))


def libcint_spherical_scales(angular_momentum: int, /) -> tuple[float, ...]:
    """Signed per-L spherical scales (all ``+1.0`` for Condon--Shortley-free Racah)."""
    angular = int(angular_momentum)
    if angular < 0 or angular > 16:
        raise ValueError("Gaussian angular momentum must lie in [0, 16].")
    return tuple(1.0 for _ in range(2 * angular + 1))


def _build_libcint_arrays_host(
    positions: np.ndarray,
    charges: np.ndarray,
    bas_template: np.ndarray,
    exponents: np.ndarray,
    coefficients: np.ndarray,
    /,
    *,
    aux_bas_template: np.ndarray | None = None,
    aux_exponents: np.ndarray | None = None,
    aux_coefficients: np.ndarray | None = None,
    ecp_rows: tuple[tuple[int, int, int, np.ndarray, np.ndarray], ...] = (),
    rinv_origin: np.ndarray | None = None,
    rinv_atom: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack host ``(atm, bas, env)`` arrays purely in NumPy (safe inside pure_callback)."""
    pos = np.asarray(positions, dtype=np.float64)
    chg = np.asarray(charges, dtype=np.float64)
    natm = pos.shape[0]
    atm = np.zeros((natm, _ATM_SLOTS), dtype=np.int32)
    env_parts: list[np.ndarray] = [np.zeros((_PTR_ENV_START,), dtype=np.float64)]
    env_cursor = _PTR_ENV_START

    if rinv_origin is not None:
        env_parts[0][_PTR_RINV_ORIG : _PTR_RINV_ORIG + 3] = np.asarray(
            rinv_origin, dtype=np.float64
        )
    if rinv_atom is not None:
        env_parts[0][_AS_RINV_ORIG_ATOM] = float(rinv_atom)

    for a in range(natm):
        z_val = float(chg[a])
        atm[a, _PTR_COORD] = env_cursor
        env_parts.append(pos[a])
        env_cursor += 3
        rounded = round(z_val)
        if z_val >= 0.0 and abs(z_val - rounded) <= 1.0e-12:
            atm[a, _CHARGE_OF] = int(rounded)
            atm[a, _NUC_MOD_OF] = _POINT_NUC
        else:
            atm[a, _CHARGE_OF] = 0
            atm[a, _NUC_MOD_OF] = _FRAC_CHARGE_NUC
            atm[a, _PTR_FRAC_CHARGE] = env_cursor
            env_parts.append(np.asarray([z_val], dtype=np.float64))
            env_cursor += 1

    def append_block(
        bas_t: np.ndarray, exp_arr: np.ndarray, coeff_arr: np.ndarray
    ) -> np.ndarray:
        nonlocal env_cursor
        bas_local = np.asarray(bas_t, dtype=np.int32).copy()
        exps = np.asarray(exp_arr, dtype=np.float64)
        coeffs = np.asarray(coeff_arr, dtype=np.float64)
        exp_base = env_cursor
        env_parts.append(exps)
        env_cursor += exps.size
        coeff_base = env_cursor
        env_parts.append(coeffs)
        env_cursor += coeffs.size
        bas_local[:, _PTR_EXP] += exp_base
        bas_local[:, _PTR_COEFF] += coeff_base
        return bas_local

    primary_bas = append_block(bas_template, exponents, coefficients)
    bas_blocks: list[np.ndarray] = [primary_bas]
    if (
        aux_bas_template is not None
        and aux_exponents is not None
        and aux_coefficients is not None
    ):
        bas_blocks.append(append_block(aux_bas_template, aux_exponents, aux_coefficients))

    if ecp_rows:
        ecp_bas = np.zeros((len(ecp_rows), _BAS_SLOTS), dtype=np.int32)
        for idx, (atom_idx, ang_val, r_power, e_vec, c_vec) in enumerate(ecp_rows):
            ecp_bas[idx, _ATOM_OF] = atom_idx
            ecp_bas[idx, _ANG_OF] = ang_val
            ecp_bas[idx, _NPRIM_OF] = e_vec.size
            ecp_bas[idx, _RADI_POWER] = r_power
            ecp_bas[idx, _PTR_EXP] = env_cursor
            env_parts.append(e_vec)
            env_cursor += e_vec.size
            ecp_bas[idx, _PTR_COEFF] = env_cursor
            env_parts.append(c_vec)
            env_cursor += c_vec.size
        env_parts[0][_AS_ECPBAS_OFFSET] = float(primary_bas.shape[0])
        env_parts[0][_AS_NECPBAS] = float(len(ecp_rows))
        bas_blocks.append(ecp_bas)

    bas = np.ascontiguousarray(np.concatenate(bas_blocks, axis=0), dtype=np.int32)
    env = np.ascontiguousarray(np.concatenate(env_parts, axis=0), dtype=np.float64)
    return atm, bas, env


class LibcintBasisLayout(StrictModule, NonTrainableState):
    """Packed libcint ``bas``/``env`` buffers plus exact sparse AO conversion.

    ``phi_native[n] = component_scales[n] * phi_vendor[native_to_vendor[n]]``.
    Matrix quantities are covariant; densities are contravariant, preserving
    ``tr(D M)``.
    """

    bas_template: Array
    exponents: Array
    coefficients: Array
    shell_metadata: Array
    shell_native_offsets: Array
    shell_vendor_offsets: Array
    center_indices: Array
    ao_center_indices: Array
    vendor_ao_center_indices: Array
    vendor_to_native: Array
    native_to_vendor: Array
    component_scales: Array
    cart_scales: Array
    sph_perm: Array
    sph_scales: Array
    pure: int = eqx.field(static=True)
    auxiliary: bool = eqx.field(static=True)
    maximum_angular_momentum: int = eqx.field(static=True)
    basis_id: str = eqx.field(static=True)
    layout_id: str = eqx.field(static=True)

    def __init__(
        self,
        basis: PreparedGaussianBasis,
        /,
        *,
        auxiliary: bool = False,
    ) -> None:
        if not isinstance(basis, PreparedGaussianBasis):
            raise TypeError("LibcintBasisLayout requires PreparedGaussianBasis.")
        shells = basis.plan.shells
        representations = {shell.representation for shell in shells}
        if len(representations) != 1:
            raise ValueError("libcint does not support mixed shell representations.")
        pure = int(shells[0].representation is GaussianShellRepresentation.REAL_SPHERICAL)

        centers = np.asarray(basis.center_indices)
        prepared_coefficients = np.asarray(
            basis.normalized_coefficients, dtype=np.float64
        )
        prepared_exponents = np.asarray(basis.exponents, dtype=np.float64)

        bas_rows: list[tuple[int, int, int, int, int, int, int, int]] = []
        metadata: list[tuple[int, int, int, int]] = []
        native_offsets: list[int] = []
        vendor_offsets: list[int] = []
        exponent_parts: list[np.ndarray] = []
        coefficient_parts: list[np.ndarray] = []
        ao_centers_native: list[int] = []
        ao_centers_vendor: list[int] = []
        native_to_vendor_list: list[int] = []
        scales_list: list[float] = []
        cart_scales_list: list[float] = []
        sph_perm_list: list[int] = []
        sph_scales_list: list[float] = []
        unique_centers: set[int] = set()

        cartesian_offset = 0
        ao_offset = 0
        primitive_offset = 0

        for shell in shells:
            center = int(centers[cartesian_offset])
            angular = shell.angular_momentum
            unique_centers.add(center)
            active = np.flatnonzero(np.asarray(shell.primitive_mask))
            if active.size == 0:
                raise ValueError(
                    "libcint shells must have at least one active primitive."
                )
            radial_factor = math.sqrt(4.0 * math.pi / (2 * angular + 1))
            if pure:
                perm = libcint_spherical_permutation(angular)
                s_scales = libcint_spherical_scales(angular)
                c_scales = tuple(1.0 for _ in range(shell.component_count))
                comp_scales = s_scales
            else:
                perm = tuple(range(shell.component_count))
                s_scales = tuple(1.0 for _ in range(shell.component_count))
                c_scales = libcint_cartesian_scales(angular)
                comp_scales = c_scales
            for _ in range(shell.contraction_count):
                # Leading Cartesian (L, 0, 0) row holds normalized contraction coeffs;
                # multiplying by sqrt(4*pi/(2L+1)) produces libcint's radial normalization.
                exp_vec = prepared_exponents[cartesian_offset, active]
                coeff_vec = (
                    radial_factor * prepared_coefficients[cartesian_offset, active]
                )
                nprim = active.size
                bas_rows.append(
                    (center, angular, nprim, 1, 0, primitive_offset, primitive_offset, 0)
                )
                metadata.append((center, angular, nprim, primitive_offset))
                native_offsets.append(ao_offset)
                vendor_offsets.append(ao_offset)
                exponent_parts.append(exp_vec)
                coefficient_parts.append(coeff_vec)
                ao_centers_native.extend([center] * shell.component_count)
                ao_centers_vendor.extend([center] * shell.component_count)
                native_to_vendor_list.extend(ao_offset + idx for idx in perm)
                sph_perm_list.extend(ao_offset + idx for idx in perm)
                scales_list.extend(comp_scales)
                cart_scales_list.extend(c_scales)
                sph_scales_list.extend(s_scales)
                cartesian_offset += shell.cartesian_component_count
                ao_offset += shell.component_count
                primitive_offset += nprim

        if max(primitive_offset, ao_offset, *unique_centers) > np.iinfo(np.int32).max:
            raise ValueError("libcint packed layout exceeds int32 indexing capacity.")

        native_to_vendor_arr = np.asarray(native_to_vendor_list, dtype=np.int32)
        vendor_to_native_arr = np.asarray(
            np.argsort(native_to_vendor_arr), dtype=np.int32
        )
        arrays = {
            "bas_template": np.asarray(bas_rows, dtype=np.int32),
            "exponents": np.asarray(np.concatenate(exponent_parts), dtype=np.float64),
            "coefficients": np.asarray(
                np.concatenate(coefficient_parts), dtype=np.float64
            ),
            "shell_metadata": np.asarray(metadata, dtype=np.int32),
            "shell_native_offsets": np.asarray(native_offsets, dtype=np.int32),
            "shell_vendor_offsets": np.asarray(vendor_offsets, dtype=np.int32),
            "center_indices": np.asarray(sorted(unique_centers), dtype=np.int32),
            "ao_center_indices": np.asarray(ao_centers_native, dtype=np.int32),
            "vendor_ao_center_indices": np.asarray(ao_centers_vendor, dtype=np.int32),
            "vendor_to_native": vendor_to_native_arr,
            "native_to_vendor": native_to_vendor_arr,
            "component_scales": np.asarray(scales_list, dtype=np.float64),
            "cart_scales": np.asarray(cart_scales_list, dtype=np.float64),
            "sph_perm": np.asarray(sph_perm_list, dtype=np.int32),
            "sph_scales": np.asarray(sph_scales_list, dtype=np.float64),
        }
        self.bas_template = jnp.asarray(arrays["bas_template"], dtype=jnp.int32)
        self.exponents = jnp.asarray(arrays["exponents"], dtype=jnp.float64)
        self.coefficients = jnp.asarray(arrays["coefficients"], dtype=jnp.float64)
        self.shell_metadata = jnp.asarray(arrays["shell_metadata"], dtype=jnp.int32)
        self.shell_native_offsets = jnp.asarray(
            arrays["shell_native_offsets"], dtype=jnp.int32
        )
        self.shell_vendor_offsets = jnp.asarray(
            arrays["shell_vendor_offsets"], dtype=jnp.int32
        )
        self.center_indices = jnp.asarray(arrays["center_indices"], dtype=jnp.int32)
        self.ao_center_indices = jnp.asarray(arrays["ao_center_indices"], dtype=jnp.int32)
        self.vendor_ao_center_indices = jnp.asarray(
            arrays["vendor_ao_center_indices"], dtype=jnp.int32
        )
        self.vendor_to_native = jnp.asarray(arrays["vendor_to_native"], dtype=jnp.int32)
        self.native_to_vendor = jnp.asarray(arrays["native_to_vendor"], dtype=jnp.int32)
        self.component_scales = jnp.asarray(arrays["component_scales"], dtype=jnp.float64)
        self.cart_scales = jnp.asarray(arrays["cart_scales"], dtype=jnp.float64)
        self.sph_perm = jnp.asarray(arrays["sph_perm"], dtype=jnp.int32)
        self.sph_scales = jnp.asarray(arrays["sph_scales"], dtype=jnp.float64)
        self.pure = pure
        self.auxiliary = bool(auxiliary)
        self.maximum_angular_momentum = basis.maximum_angular_momentum
        self.basis_id = basis.prepared_id
        self.layout_id = canonical_fingerprint(
            {
                "kind": "libcint-basis-layout",
                "basis": basis.prepared_id,
                "pure": pure,
                "auxiliary": bool(auxiliary),
                "arrays": array_tree_fingerprint(arrays),
            }
        )

    @property
    def basis_function_count(self) -> int:
        return self.native_to_vendor.size

    @property
    def shell_count(self) -> int:
        return self.shell_metadata.shape[0]

    def _matrix(self, values: ArrayLike, /) -> Array:
        matrix = jnp.asarray(values, dtype=jnp.float64)
        if matrix.ndim < 2 or matrix.shape[-2:] != (
            self.basis_function_count,
            self.basis_function_count,
        ):
            raise ValueError("libcint AO matrix must have trailing shape (nao, nao).")
        return matrix

    def matrix_from_vendor(self, values: ArrayLike, /) -> Array:
        """Convert covariant S/T/V/ECP/J/K (or AO derivatives) from libcint to native."""
        matrix = self._matrix(values)
        indices = self.native_to_vendor
        native = jnp.take(jnp.take(matrix, indices, axis=-2), indices, axis=-1)
        scales = self.component_scales
        lead = (1,) * (native.ndim - 2)
        nao = self.basis_function_count
        return native * scales.reshape((*lead, nao, 1)) * scales.reshape((*lead, 1, nao))

    def matrix_to_vendor(self, values: ArrayLike, /) -> Array:
        """Inverse covariant conversion from native to libcint AOs."""
        matrix = self._matrix(values)
        indices = self.vendor_to_native
        vendor = jnp.take(jnp.take(matrix, indices, axis=-2), indices, axis=-1)
        scales = self.component_scales[indices]
        lead = (1,) * (vendor.ndim - 2)
        nao = self.basis_function_count
        return vendor / scales.reshape((*lead, nao, 1)) / scales.reshape((*lead, 1, nao))

    def density_to_vendor(self, values: ArrayLike, /) -> Array:
        """Convert contravariant density D from native to libcint, preserving tr(D M)."""
        matrix = self._matrix(values)
        indices = self.vendor_to_native
        vendor = jnp.take(jnp.take(matrix, indices, axis=-2), indices, axis=-1)
        scales = self.component_scales[indices]
        lead = (1,) * (vendor.ndim - 2)
        nao = self.basis_function_count
        return vendor * scales.reshape((*lead, nao, 1)) * scales.reshape((*lead, 1, nao))

    def density_from_vendor(self, values: ArrayLike, /) -> Array:
        """Inverse contravariant density conversion from libcint to native."""
        matrix = self._matrix(values)
        indices = self.native_to_vendor
        native = jnp.take(jnp.take(matrix, indices, axis=-2), indices, axis=-1)
        scales = self.component_scales
        lead = (1,) * (native.ndim - 2)
        nao = self.basis_function_count
        return native / scales.reshape((*lead, nao, 1)) / scales.reshape((*lead, 1, nao))

    def eri_from_vendor(self, values: ArrayLike, /) -> Array:
        """Convert covariant 4-index ERI tensor ``(..., nao, nao, nao, nao)`` to native."""
        tensor = jnp.asarray(values, dtype=jnp.float64)
        nao = self.basis_function_count
        if tensor.ndim < 4 or tensor.shape[-4:] != (nao, nao, nao, nao):
            raise ValueError("libcint ERI tensor must have trailing shape (nao,)*4.")
        idx = self.native_to_vendor
        native = jnp.take(
            jnp.take(
                jnp.take(jnp.take(tensor, idx, axis=-4), idx, axis=-3), idx, axis=-2
            ),
            idx,
            axis=-1,
        )
        s = self.component_scales
        lead = (1,) * (native.ndim - 4)
        return (
            native
            * s.reshape((*lead, nao, 1, 1, 1))
            * s.reshape((*lead, 1, nao, 1, 1))
            * s.reshape((*lead, 1, 1, nao, 1))
            * s.reshape((*lead, 1, 1, 1, nao))
        )

    def three_center_from_vendor(
        self, values: ArrayLike, auxiliary_layout: LibcintBasisLayout, /
    ) -> Array:
        """Convert covariant 3-center tensor ``(..., naux, nao, nao)`` to native."""
        tensor = jnp.asarray(values, dtype=jnp.float64)
        naux = auxiliary_layout.basis_function_count
        nao = self.basis_function_count
        if tensor.ndim < 3 or tensor.shape[-3:] != (naux, nao, nao):
            raise ValueError(
                "libcint 3-center tensor must have trailing shape (naux, nao, nao)."
            )
        aux_idx = auxiliary_layout.native_to_vendor
        orb_idx = self.native_to_vendor
        native = jnp.take(
            jnp.take(jnp.take(tensor, aux_idx, axis=-3), orb_idx, axis=-2),
            orb_idx,
            axis=-1,
        )
        s_aux = auxiliary_layout.component_scales
        s_orb = self.component_scales
        lead = (1,) * (native.ndim - 3)
        return (
            native
            * s_aux.reshape((*lead, naux, 1, 1))
            * s_orb.reshape((*lead, 1, nao, 1))
            * s_orb.reshape((*lead, 1, 1, nao))
        )

    def build_libcint_arrays(
        self,
        positions: np.ndarray,
        charges: np.ndarray,
        /,
        *,
        auxiliary_layout: LibcintBasisLayout | None = None,
        ecp_rows: tuple[tuple[int, int, int, np.ndarray, np.ndarray], ...] = (),
        rinv_origin: np.ndarray | None = None,
        rinv_atom: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pack host ``(atm, bas, env)`` arrays for one libcint call."""
        return _build_libcint_arrays_host(
            positions,
            charges,
            np.asarray(self.bas_template, dtype=np.int32),
            np.asarray(self.exponents, dtype=np.float64),
            np.asarray(self.coefficients, dtype=np.float64),
            aux_bas_template=(
                None
                if auxiliary_layout is None
                else np.asarray(auxiliary_layout.bas_template, dtype=np.int32)
            ),
            aux_exponents=(
                None
                if auxiliary_layout is None
                else np.asarray(auxiliary_layout.exponents, dtype=np.float64)
            ),
            aux_coefficients=(
                None
                if auxiliary_layout is None
                else np.asarray(auxiliary_layout.coefficients, dtype=np.float64)
            ),
            ecp_rows=ecp_rows,
            rinv_origin=rinv_origin,
            rinv_atom=rinv_atom,
        )


# ===========================================================================
# Validation & AD tangent helpers
# ===========================================================================


def _fp64_checked(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype != jnp.float64:
        raise ValueError(
            f"libcint {name} requires real FP64 arrays and jax_enable_x64=True."
        )
    return array


def _validate_geometry(
    layout: LibcintBasisLayout, positions: Array, charges: Array | None = None, /
) -> None:
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("libcint nuclear positions must have shape (atoms, 3).")
    last_center = int(np.max(np.asarray(layout.center_indices)))
    if positions.shape[0] <= last_center:
        raise ValueError("libcint geometry does not contain every bound basis center.")
    if charges is not None and charges.shape != positions.shape[:1]:
        raise ValueError("libcint nuclear charges must have shape (atoms,).")


def _reject_nonzero_tangent(tangent: object, label: str, /) -> None:
    if isinstance(tangent, jax.custom_derivatives.SymbolicZero):
        return
    if isinstance(tangent, Tracer):
        raise NotImplementedError(
            f"libcint {label} tangents are unsupported; only nuclear-coordinate "
            "tangents are supported."
        )
    if bool(jnp.any(jnp.asarray(tangent) != 0.0)):
        raise NotImplementedError(
            f"libcint {label} tangents are unsupported; only nuclear-coordinate "
            "tangents are supported."
        )


def _third_order_refused(*_args: object) -> NoReturn:
    raise NotImplementedError(
        "libcint supports analytic nuclear derivatives up to 2nd order only."
    )


# ===========================================================================
# Differentiable libcint kernels (primal + 1st & 2nd order nested custom_jvp)
# ===========================================================================


def _make_one_body_kernel(
    layout: LibcintBasisLayout,
    op0: _Op1e,
    op_ip: _Op1e,
    op_ipip: _Op1e,
    op_ip_ip: _Op1e,
    num_threads: int,
) -> Callable[[Array], Array]:
    lib = load_libcint()
    nao = layout.basis_function_count
    nbas = layout.shell_count
    is_sph = bool(layout.pure)
    ao_centers = layout.ao_center_indices
    bas_t = layout.bas_template
    exps = layout.exponents
    coeffs = layout.coefficients

    def _call_op(op: _Op1e, pos: Array) -> Array:
        ncomp = _INT1E_COMPS[op]
        out_shape = (nao, nao) if ncomp == 1 else (ncomp, nao, nao)

        def cb(
            pos_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> np.ndarray:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np, zeros, bas_host, exp_host, coeff_host
            )
            raw = lib.int1e(
                op,
                is_sph,
                atm,
                bas,
                nbas,
                env,
                nao,
                num_threads=num_threads,
            )
            return np.ascontiguousarray(raw, dtype=np.float64)

        raw_vendor = jax.pure_callback(
            cb,
            jax.ShapeDtypeStruct(out_shape, jnp.float64),
            pos,
            bas_t,
            exps,
            coeffs,
            vmap_method="sequential",
        )
        return layout.matrix_from_vendor(raw_vendor)

    @jax.custom_jvp
    def _eval2(pos: Array) -> tuple[Array, Array]:
        ipip = _call_op(op_ipip, pos).reshape((3, 3, nao, nao))
        ip_ip = _call_op(op_ip_ip, pos).reshape((3, 3, nao, nao))
        return ipip, ip_ip

    _eval2.defjvp(_third_order_refused, symbolic_zeros=True)

    @jax.custom_jvp
    def _eval1(pos: Array) -> Array:
        return _call_op(op_ip, pos)

    def _eval1_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr2,) = tangents
        primal = _eval1(pos)
        if isinstance(dr2, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ipip, ip_ip = _eval2(pos)
        dr2_ao = dr2[ao_centers]
        d_ip = -(
            contract("ae,deab->dab", dr2_ao, ipip)
            + contract("be,deab->dab", dr2_ao, ip_ip)
        )
        return primal, d_ip

    _eval1.defjvp(_eval1_jvp, symbolic_zeros=True)

    @jax.custom_jvp
    def kernel(pos: Array) -> Array:
        return _call_op(op0, pos)

    def _kernel_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr,) = tangents
        primal = kernel(pos)
        if isinstance(dr, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ip = _eval1(pos)
        dr_ao = dr[ao_centers]
        tangent = -(contract("ad,dab->ab", dr_ao, ip) + contract("bd,dba->ab", dr_ao, ip))
        return primal, tangent

    kernel.defjvp(_kernel_jvp, symbolic_zeros=True)
    return kernel


def _make_nuclear_attraction_kernel(
    layout: LibcintBasisLayout,
    natm: int,
    num_threads: int,
) -> Callable[[Array, Array], Array]:
    lib = load_libcint()
    nao = layout.basis_function_count
    nbas = layout.shell_count
    is_sph = bool(layout.pure)
    ao_centers = layout.ao_center_indices
    bas_t = layout.bas_template
    exps = layout.exponents
    coeffs = layout.coefficients

    def _eval0(pos: Array, charges: Array) -> Array:
        def cb(
            pos_host: np.ndarray,
            chg_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> np.ndarray:
            atm, bas, env = _build_libcint_arrays_host(
                pos_host, chg_host, bas_host, exp_host, coeff_host
            )
            raw = lib.int1e(
                _Op1e.NUC,
                is_sph,
                atm,
                bas,
                nbas,
                env,
                nao,
                num_threads=num_threads,
            )
            return np.ascontiguousarray(raw, dtype=np.float64)

        raw_vendor = jax.pure_callback(
            cb,
            jax.ShapeDtypeStruct((nao, nao), jnp.float64),
            pos,
            charges,
            bas_t,
            exps,
            coeffs,
            vmap_method="sequential",
        )
        return layout.matrix_from_vendor(raw_vendor)

    @jax.custom_jvp
    def _eval2(pos: Array, charges: Array) -> tuple[Array, Array, Array, Array]:
        def cb(
            pos_host: np.ndarray,
            chg_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            chg_np = np.asarray(chg_host, dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np, chg_np, bas_host, exp_host, coeff_host
            )
            v_ipip = np.ascontiguousarray(
                lib.int1e(
                    _Op1e.IPIPNUC,
                    is_sph,
                    atm,
                    bas,
                    nbas,
                    env,
                    nao,
                    num_threads=num_threads,
                ),
                dtype=np.float64,
            ).reshape((3, 3, nao, nao))
            v_ip_ip = np.ascontiguousarray(
                lib.int1e(
                    _Op1e.IPNUCIP,
                    is_sph,
                    atm,
                    bas,
                    nbas,
                    env,
                    nao,
                    num_threads=num_threads,
                ),
                dtype=np.float64,
            ).reshape((3, 3, nao, nao))
            r_ipip = np.zeros((natm, 3, 3, nao, nao), dtype=np.float64)
            r_ip_ip = np.zeros((natm, 3, 3, nao, nao), dtype=np.float64)
            for atom_k in range(natm):
                if chg_np[atom_k] == 0.0:
                    continue
                atm_k, bas_k, env_k = _build_libcint_arrays_host(
                    pos_np,
                    chg_np,
                    bas_host,
                    exp_host,
                    coeff_host,
                    rinv_origin=pos_np[atom_k],
                )
                r_ipip[atom_k] = np.ascontiguousarray(
                    lib.int1e(
                        _Op1e.IPIPRINV,
                        is_sph,
                        atm_k,
                        bas_k,
                        nbas,
                        env_k,
                        nao,
                        num_threads=num_threads,
                    ),
                    dtype=np.float64,
                ).reshape((3, 3, nao, nao))
                r_ip_ip[atom_k] = np.ascontiguousarray(
                    lib.int1e(
                        _Op1e.IPRINVIP,
                        is_sph,
                        atm_k,
                        bas_k,
                        nbas,
                        env_k,
                        nao,
                        num_threads=num_threads,
                    ),
                    dtype=np.float64,
                ).reshape((3, 3, nao, nao))
            return v_ipip, v_ip_ip, r_ipip, r_ip_ip

        shapes = (
            jax.ShapeDtypeStruct((3, 3, nao, nao), jnp.float64),
            jax.ShapeDtypeStruct((3, 3, nao, nao), jnp.float64),
            jax.ShapeDtypeStruct((natm, 3, 3, nao, nao), jnp.float64),
            jax.ShapeDtypeStruct((natm, 3, 3, nao, nao), jnp.float64),
        )
        v_ipip_v, v_ip_ip_v, r_ipip_v, r_ip_ip_v = jax.pure_callback(
            cb,
            shapes,
            pos,
            charges,
            bas_t,
            exps,
            coeffs,
            vmap_method="sequential",
        )
        return (
            layout.matrix_from_vendor(v_ipip_v),
            layout.matrix_from_vendor(v_ip_ip_v),
            layout.matrix_from_vendor(r_ipip_v),
            layout.matrix_from_vendor(r_ip_ip_v),
        )

    _eval2.defjvp(_third_order_refused, symbolic_zeros=True)

    @jax.custom_jvp
    def _eval1(pos: Array, charges: Array) -> tuple[Array, Array]:
        def cb(
            pos_host: np.ndarray,
            chg_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            chg_np = np.asarray(chg_host, dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np, chg_np, bas_host, exp_host, coeff_host
            )
            v_ip = np.ascontiguousarray(
                lib.int1e(
                    _Op1e.IPNUC,
                    is_sph,
                    atm,
                    bas,
                    nbas,
                    env,
                    nao,
                    num_threads=num_threads,
                ),
                dtype=np.float64,
            )
            r_ip = np.zeros((natm, 3, nao, nao), dtype=np.float64)
            for atom_k in range(natm):
                if chg_np[atom_k] == 0.0:
                    continue
                atm_k, bas_k, env_k = _build_libcint_arrays_host(
                    pos_np,
                    chg_np,
                    bas_host,
                    exp_host,
                    coeff_host,
                    rinv_origin=pos_np[atom_k],
                )
                r_ip[atom_k] = np.ascontiguousarray(
                    lib.int1e(
                        _Op1e.IPRINV,
                        is_sph,
                        atm_k,
                        bas_k,
                        nbas,
                        env_k,
                        nao,
                        num_threads=num_threads,
                    ),
                    dtype=np.float64,
                )
            return v_ip, r_ip

        shapes = (
            jax.ShapeDtypeStruct((3, nao, nao), jnp.float64),
            jax.ShapeDtypeStruct((natm, 3, nao, nao), jnp.float64),
        )
        v_ip_v, r_ip_v = jax.pure_callback(
            cb,
            shapes,
            pos,
            charges,
            bas_t,
            exps,
            coeffs,
            vmap_method="sequential",
        )
        return layout.matrix_from_vendor(v_ip_v), layout.matrix_from_vendor(r_ip_v)

    def _eval1_jvp(
        primals: tuple[Array, Array], tangents: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        pos, charges = primals
        dr2, dz2 = tangents
        _reject_nonzero_tangent(dz2, "nuclear-charge")
        primal = _eval1(pos, charges)
        if isinstance(dr2, jax.custom_derivatives.SymbolicZero):
            return primal, (jnp.zeros_like(primal[0]), jnp.zeros_like(primal[1]))
        v_ipip, v_ip_ip, r_ipip, r_ip_ip = _eval2(pos, charges)
        dr2_ao = dr2[ao_centers]
        # Translational invariance on ipnuc = <nabla phi_a | sum_K (-Z_K / r_K) | phi_b>:
        d_ipnuc = (
            -contract("ae,deab->dab", dr2_ao, v_ipip)
            - contract("be,deab->dab", dr2_ao, v_ip_ip)
            - contract("K,Ke,Kdeab->dab", charges, dr2, r_ipip + r_ip_ip)
        )
        # Translational invariance on iprinv[K] = <nabla phi_a | +1 / r_K | phi_b>:
        d_iprinv = (
            -contract("ae,Kdeab->Kdab", dr2_ao, r_ipip)
            - contract("be,Kdeab->Kdab", dr2_ao, r_ip_ip)
            + contract("Ke,Kdeab->Kdab", dr2, r_ipip + r_ip_ip)
        )
        return primal, (d_ipnuc, d_iprinv)

    _eval1.defjvp(_eval1_jvp, symbolic_zeros=True)

    @jax.custom_jvp
    def kernel(pos: Array, charges: Array) -> Array:
        return _eval0(pos, charges)

    def _kernel_jvp(
        primals: tuple[Array, Array], tangents: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        pos, charges = primals
        dr, dz = tangents
        _reject_nonzero_tangent(dz, "nuclear-charge")
        primal = kernel(pos, charges)
        if isinstance(dr, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        v_ip, r_ip = _eval1(pos, charges)
        dr_ao = dr[ao_centers]
        basis_term = -(
            contract("ad,dab->ab", dr_ao, v_ip) + contract("bd,dba->ab", dr_ao, v_ip)
        )
        operator_term = -(
            contract("K,Kd,Kdab->ab", charges, dr, r_ip)
            + contract("K,Kd,Kdba->ab", charges, dr, r_ip)
        )
        return primal, basis_term + operator_term

    kernel.defjvp(_kernel_jvp, symbolic_zeros=True)
    return kernel


def _make_eri_kernel(
    layout: LibcintBasisLayout,
    screening_threshold: float,
    num_threads: int,
) -> Callable[[Array], Array]:
    lib = load_libcint()
    nao = layout.basis_function_count
    is_sph = bool(layout.pure)
    ao_centers = layout.ao_center_indices
    bas_t = layout.bas_template
    exps = layout.exponents
    coeffs = layout.coefficients

    def _call_op(op: _Op2e, pos: Array, screen: float) -> Array:
        ncomp = _INT2E_COMPS[op]
        out_shape = (nao, nao, nao, nao) if ncomp == 1 else (ncomp, nao, nao, nao, nao)

        def cb(
            pos_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> np.ndarray:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np, zeros, bas_host, exp_host, coeff_host
            )
            raw = lib.int2e(
                op,
                is_sph,
                atm,
                bas,
                env,
                nao,
                screening_threshold=screen,
                num_threads=num_threads,
            )
            return np.ascontiguousarray(raw, dtype=np.float64)

        raw_vendor = jax.pure_callback(
            cb,
            jax.ShapeDtypeStruct(out_shape, jnp.float64),
            pos,
            bas_t,
            exps,
            coeffs,
            vmap_method="sequential",
        )
        return layout.eri_from_vendor(raw_vendor)

    @jax.custom_jvp
    def _eval2(pos: Array) -> tuple[Array, Array, Array]:
        ipip1 = _call_op(_Op2e.IPIP1, pos, screening_threshold).reshape(
            (3, 3, nao, nao, nao, nao)
        )
        ipvip1 = _call_op(_Op2e.IPVIP1, pos, screening_threshold).reshape(
            (3, 3, nao, nao, nao, nao)
        )
        ip1ip2 = _call_op(_Op2e.IP1IP2, pos, screening_threshold).reshape(
            (3, 3, nao, nao, nao, nao)
        )
        return ipip1, ipvip1, ip1ip2

    _eval2.defjvp(_third_order_refused, symbolic_zeros=True)

    @jax.custom_jvp
    def _eval1(pos: Array) -> Array:
        return _call_op(_Op2e.IP1, pos, screening_threshold)

    def _eval1_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr2,) = tangents
        primal = _eval1(pos)
        if isinstance(dr2, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ipip1, ipvip1, ip1ip2 = _eval2(pos)
        dr2_ao = dr2[ao_centers]
        d_ip1 = -(
            contract("ay,xyabcd->xabcd", dr2_ao, ipip1)
            + contract("by,xyabcd->xabcd", dr2_ao, ipvip1)
            + contract("cy,xyabcd->xabcd", dr2_ao, ip1ip2)
            + contract("dy,xyabdc->xabcd", dr2_ao, ip1ip2)
        )
        return primal, d_ip1

    _eval1.defjvp(_eval1_jvp, symbolic_zeros=True)

    @jax.custom_jvp
    def kernel(pos: Array) -> Array:
        return _call_op(_Op2e.ERI, pos, screening_threshold)

    def _kernel_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr,) = tangents
        primal = kernel(pos)
        if isinstance(dr, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ip1 = _eval1(pos)
        dr_ao = dr[ao_centers]
        tangent = -(
            contract("ax,xabcd->abcd", dr_ao, ip1)
            + contract("bx,xbacd->abcd", dr_ao, ip1)
            + contract("cx,xcdab->abcd", dr_ao, ip1)
            + contract("dx,xdcab->abcd", dr_ao, ip1)
        )
        return primal, tangent

    kernel.defjvp(_kernel_jvp, symbolic_zeros=True)
    return kernel


_direct_jk_p = ext_core.Primitive("phydrax_libcint_direct_jk")
_direct_jk_p.multiple_results = True
_direct_jk_jvp1_p = ext_core.Primitive("phydrax_libcint_direct_jk_jvp1")
_direct_jk_jvp1_p.multiple_results = True


def _direct_jk_impl(
    pos: Array,
    dens_v: Array,
    bas_t: Array,
    exps: Array,
    coeffs: Array,
    vao_centers: Array,
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[Array, Array]:
    del vao_centers
    pair_shape = (
        jax.ShapeDtypeStruct((nao, nao), jnp.float64),
        jax.ShapeDtypeStruct((nao, nao), jnp.float64),
    )

    def cb(
        pos_host: np.ndarray,
        dens_host: np.ndarray,
        bas_host: np.ndarray,
        exp_host: np.ndarray,
        coeff_host: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos_np = np.asarray(pos_host, dtype=np.float64)
        zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
        atm, bas, env = _build_libcint_arrays_host(
            pos_np, zeros, bas_host, exp_host, coeff_host
        )
        j_v, k_v = lib.direct_jk(
            is_sph,
            atm,
            bas,
            env,
            np.asarray(dens_host, dtype=np.float64),
            screening_threshold=screening_threshold,
            num_threads=num_threads,
        )
        return (
            np.ascontiguousarray(j_v, dtype=np.float64),
            np.ascontiguousarray(k_v, dtype=np.float64),
        )

    out_j, out_k = jax.pure_callback(
        cb,
        pair_shape,
        pos,
        dens_v,
        bas_t,
        exps,
        coeffs,
        vmap_method="sequential",
    )
    return out_j, out_k


def _direct_jk_jvp1_impl(
    pos: Array,
    dens_v: Array,
    dr1: Array,
    bas_t: Array,
    exps: Array,
    coeffs: Array,
    vao_centers: Array,
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[Array, Array]:
    pair_shape = (
        jax.ShapeDtypeStruct((nao, nao), jnp.float64),
        jax.ShapeDtypeStruct((nao, nao), jnp.float64),
    )

    def cb(
        pos_host: np.ndarray,
        dens_host: np.ndarray,
        dr1_host: np.ndarray,
        bas_host: np.ndarray,
        exp_host: np.ndarray,
        coeff_host: np.ndarray,
        vao_host: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos_np = np.asarray(pos_host, dtype=np.float64)
        zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
        atm, bas, env = _build_libcint_arrays_host(
            pos_np, zeros, bas_host, exp_host, coeff_host
        )
        dj_v, dk_v = lib.direct_jk_jvp1(
            is_sph,
            atm,
            bas,
            env,
            np.asarray(dens_host, dtype=np.float64),
            np.asarray(dr1_host, dtype=np.float64),
            np.asarray(vao_host, dtype=np.int32),
            screening_threshold=screening_threshold,
            num_threads=num_threads,
        )
        return (
            np.ascontiguousarray(dj_v, dtype=np.float64),
            np.ascontiguousarray(dk_v, dtype=np.float64),
        )

    out_dj, out_dk = jax.pure_callback(
        cb,
        pair_shape,
        pos,
        dens_v,
        dr1,
        bas_t,
        exps,
        coeffs,
        vao_centers,
        vmap_method="sequential",
    )
    return out_dj, out_dk


def _direct_jk_vjp_call(
    pos: Array,
    dens_v: Array,
    ct_j: Array,
    ct_k: Array,
    bas_t: Array,
    exps: Array,
    coeffs: Array,
    vao_centers: Array,
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    screening_threshold: float,
    num_threads: int,
) -> Array:
    def cb(
        pos_host: np.ndarray,
        dens_host: np.ndarray,
        ct_j_host: np.ndarray,
        ct_k_host: np.ndarray,
        bas_host: np.ndarray,
        exp_host: np.ndarray,
        coeff_host: np.ndarray,
        vao_host: np.ndarray,
    ) -> np.ndarray:
        pos_np = np.asarray(pos_host, dtype=np.float64)
        zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
        atm, bas, env = _build_libcint_arrays_host(
            pos_np, zeros, bas_host, exp_host, coeff_host
        )
        grad_pos = lib.direct_jk_vjp(
            is_sph,
            atm,
            bas,
            env,
            np.asarray(dens_host, dtype=np.float64),
            np.asarray(ct_j_host, dtype=np.float64),
            np.asarray(ct_k_host, dtype=np.float64),
            np.asarray(vao_host, dtype=np.int32),
            screening_threshold=screening_threshold,
            num_threads=num_threads,
        )
        return np.ascontiguousarray(grad_pos, dtype=np.float64)

    return jax.pure_callback(
        cb,
        jax.ShapeDtypeStruct(pos.shape, jnp.float64),
        pos,
        dens_v,
        ct_j,
        ct_k,
        bas_t,
        exps,
        coeffs,
        vao_centers,
        vmap_method="sequential",
    )


def _direct_jk_eval2_vendor(
    pos: Array,
    dens_v: Array,
    dr1: Array,
    dr2: Array,
    bas_t: Array,
    exps: Array,
    coeffs: Array,
    vao_centers: Array,
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[Array, Array]:
    pair_shape = (
        jax.ShapeDtypeStruct((nao, nao), jnp.float64),
        jax.ShapeDtypeStruct((nao, nao), jnp.float64),
    )

    @jax.custom_jvp
    def _eval2(p_: Array, d_: Array, r1_: Array, r2_: Array) -> tuple[Array, Array]:
        def cb(
            pos_host: np.ndarray,
            dens_host: np.ndarray,
            dr1_host: np.ndarray,
            dr2_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
            vao_host: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np, zeros, bas_host, exp_host, coeff_host
            )
            ddj_v, ddk_v = lib.direct_jk_jvp2(
                is_sph,
                atm,
                bas,
                env,
                np.asarray(dens_host, dtype=np.float64),
                np.asarray(dr1_host, dtype=np.float64),
                np.asarray(dr2_host, dtype=np.float64),
                np.asarray(vao_host, dtype=np.int32),
                screening_threshold=screening_threshold,
                num_threads=num_threads,
            )
            return (
                np.ascontiguousarray(ddj_v, dtype=np.float64),
                np.ascontiguousarray(ddk_v, dtype=np.float64),
            )

        out_ddj, out_ddk = jax.pure_callback(
            cb,
            pair_shape,
            p_,
            d_,
            r1_,
            r2_,
            bas_t,
            exps,
            coeffs,
            vao_centers,
            vmap_method="sequential",
        )
        return out_ddj, out_ddk

    def _eval2_jvp(
        primals: tuple[Array, Array, Array, Array],
        tangents: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        p_, d_, r1_, r2_ = primals
        dr3_, dd3_, ddr1_, ddr2_ = tangents
        if not isinstance(dr3_, jax.custom_derivatives.SymbolicZero):
            _third_order_refused()
        primal = _eval2(p_, d_, r1_, r2_)
        tj = jnp.zeros_like(primal[0])
        tk = jnp.zeros_like(primal[1])
        if not isinstance(dd3_, jax.custom_derivatives.SymbolicZero):
            aj, ak = _eval2(p_, dd3_, r1_, r2_)
            tj, tk = tj + aj, tk + ak
        if not isinstance(ddr1_, jax.custom_derivatives.SymbolicZero):
            bj, bk = _eval2(p_, d_, ddr1_, r2_)
            tj, tk = tj + bj, tk + bk
        if not isinstance(ddr2_, jax.custom_derivatives.SymbolicZero):
            cj, ck = _eval2(p_, d_, r1_, ddr2_)
            tj, tk = tj + cj, tk + ck
        return primal, (tj, tk)

    _eval2.defjvp(_eval2_jvp, symbolic_zeros=True)
    return _eval2(pos, dens_v, dr1, dr2)


def _direct_jk_abstract(
    *_args: Any, nao: int, **_params: Any
) -> tuple[ShapedArray, ShapedArray]:
    aval = ShapedArray((nao, nao), jnp.float64)
    return aval, aval


def _sequential_pair_batch(
    primitive: ext_core.Primitive,
    args: Sequence[Any],
    bdims: Sequence[int | None],
    params: Mapping[str, Any],
) -> tuple[tuple[Array, Array], tuple[int, int]]:
    batched_pairs = [(idx, dim) for idx, dim in enumerate(bdims) if dim is not None]
    if not batched_pairs:
        raise RuntimeError("Direct J/K batching rule requires at least one batched axis.")
    moved = tuple(jnp.moveaxis(args[idx], dim, 0) for idx, dim in batched_pairs)

    def step(slices: tuple[Array, ...]) -> tuple[Array, Array]:
        call_args = list(args)
        for (idx, _), sl in zip(batched_pairs, slices, strict=True):
            call_args[idx] = sl
        out_j, out_k = primitive.bind(*call_args, **params)
        return out_j, out_k

    out_j, out_k = jax.lax.map(step, moved)
    return (out_j, out_k), (0, 0)


def _direct_jk_jvp(
    primals: Sequence[Any],
    tangents: Sequence[Any],
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[tuple[Array, Array], tuple[Any, Any]]:
    pos, dens_v, bas_t, exps, coeffs, vao_centers = primals
    dpos, ddens_v, _dbas, _dexp, _dcoeff, _dvao = tangents
    params: dict[str, Any] = {
        "lib": lib,
        "is_sph": is_sph,
        "nao": nao,
        "screening_threshold": screening_threshold,
        "num_threads": num_threads,
    }
    primal_j, primal_k = _direct_jk_p.bind(
        pos, dens_v, bas_t, exps, coeffs, vao_centers, **params
    )
    pos_zero = type(dpos) is ad.Zero
    dens_zero = type(ddens_v) is ad.Zero
    if pos_zero and dens_zero:
        return (
            (primal_j, primal_k),
            (
                ad.Zero.from_primal_value(primal_j),
                ad.Zero.from_primal_value(primal_k),
            ),
        )
    tj: Array | None = None
    tk: Array | None = None
    if not pos_zero:
        pj, pk = _direct_jk_jvp1_p.bind(
            pos, dens_v, dpos, bas_t, exps, coeffs, vao_centers, **params
        )
        tj, tk = pj, pk
    if not dens_zero:
        dj, dk = _direct_jk_p.bind(
            pos, ddens_v, bas_t, exps, coeffs, vao_centers, **params
        )
        tj = dj if tj is None else tj + dj
        tk = dk if tk is None else tk + dk
    if tj is None or tk is None:
        raise RuntimeError("Direct J/K JVP produced no active tangent.")
    return (primal_j, primal_k), (tj, tk)


def _direct_jk_transpose(
    cotangents: Sequence[Any],
    pos: Any,
    dens_v: Any,
    bas_t: Any,
    exps: Any,
    coeffs: Any,
    vao_centers: Any,
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[Any, ...]:
    if not ad.is_undefined_primal(dens_v):
        raise NotImplementedError(
            "Direct J/K primitive transpose is defined only with respect to density."
        )
    ct_j, ct_k = cotangents
    j_zero = type(ct_j) is ad.Zero
    k_zero = type(ct_k) is ad.Zero
    if j_zero and k_zero:
        return (None, ad.Zero(dens_v.aval), None, None, None, None)
    params: dict[str, Any] = {
        "lib": lib,
        "is_sph": is_sph,
        "nao": nao,
        "screening_threshold": screening_threshold,
        "num_threads": num_threads,
    }
    out_d: Array | None = None
    if not j_zero:
        j_adj, _ = _direct_jk_p.bind(
            pos, ct_j, bas_t, exps, coeffs, vao_centers, **params
        )
        out_d = j_adj
    if not k_zero:
        _, k_adj = _direct_jk_p.bind(
            pos, ct_k, bas_t, exps, coeffs, vao_centers, **params
        )
        out_d = k_adj if out_d is None else out_d + k_adj
    return (None, out_d, None, None, None, None)


def _direct_jk_jvp1_jvp(
    primals: Sequence[Any],
    tangents: Sequence[Any],
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[tuple[Array, Array], tuple[Any, Any]]:
    pos, dens_v, dr1, bas_t, exps, coeffs, vao_centers = primals
    dr2, ddens_v, ddr1, _dbas, _dexp, _dcoeff, _dvao = tangents
    params: dict[str, Any] = {
        "lib": lib,
        "is_sph": is_sph,
        "nao": nao,
        "screening_threshold": screening_threshold,
        "num_threads": num_threads,
    }
    primal_j, primal_k = _direct_jk_jvp1_p.bind(
        pos, dens_v, dr1, bas_t, exps, coeffs, vao_centers, **params
    )
    dr2_zero = type(dr2) is ad.Zero
    dens_zero = type(ddens_v) is ad.Zero
    ddr1_zero = type(ddr1) is ad.Zero
    if dr2_zero and dens_zero and ddr1_zero:
        return (
            (primal_j, primal_k),
            (
                ad.Zero.from_primal_value(primal_j),
                ad.Zero.from_primal_value(primal_k),
            ),
        )
    tj = jnp.zeros_like(primal_j)
    tk = jnp.zeros_like(primal_k)
    if not dr2_zero:
        aj, ak = _direct_jk_eval2_vendor(
            pos, dens_v, dr1, dr2, bas_t, exps, coeffs, vao_centers, **params
        )
        tj, tk = tj + aj, tk + ak
    if not dens_zero:
        bj, bk = _direct_jk_jvp1_p.bind(
            pos, ddens_v, dr1, bas_t, exps, coeffs, vao_centers, **params
        )
        tj, tk = tj + bj, tk + bk
    if not ddr1_zero:
        cj, ck = _direct_jk_jvp1_p.bind(
            pos, dens_v, ddr1, bas_t, exps, coeffs, vao_centers, **params
        )
        tj, tk = tj + cj, tk + ck
    return (primal_j, primal_k), (tj, tk)


def _direct_jk_jvp1_transpose(
    cotangents: Sequence[Any],
    pos: Any,
    dens_v: Any,
    dr1: Any,
    bas_t: Any,
    exps: Any,
    coeffs: Any,
    vao_centers: Any,
    *,
    lib: LibcintLibrary,
    is_sph: bool,
    nao: int,
    screening_threshold: float,
    num_threads: int,
) -> tuple[Any, ...]:
    ct_j, ct_k = cotangents
    j_zero = type(ct_j) is ad.Zero
    k_zero = type(ct_k) is ad.Zero
    if ad.is_undefined_primal(dr1):
        if j_zero and k_zero:
            return (None, None, ad.Zero(dr1.aval), None, None, None, None)
        ct_j_arr = jnp.zeros((nao, nao), dtype=jnp.float64) if j_zero else ct_j
        ct_k_arr = jnp.zeros((nao, nao), dtype=jnp.float64) if k_zero else ct_k
        grad_pos = _direct_jk_vjp_call(
            pos,
            dens_v,
            ct_j_arr,
            ct_k_arr,
            bas_t,
            exps,
            coeffs,
            vao_centers,
            lib=lib,
            is_sph=is_sph,
            screening_threshold=screening_threshold,
            num_threads=num_threads,
        )
        return (None, None, grad_pos, None, None, None, None)
    if ad.is_undefined_primal(dens_v):
        if j_zero and k_zero:
            return (None, ad.Zero(dens_v.aval), None, None, None, None, None)
        params: dict[str, Any] = {
            "lib": lib,
            "is_sph": is_sph,
            "nao": nao,
            "screening_threshold": screening_threshold,
            "num_threads": num_threads,
        }
        out_d: Array | None = None
        if not j_zero:
            j_adj, _ = _direct_jk_jvp1_p.bind(
                pos, ct_j, dr1, bas_t, exps, coeffs, vao_centers, **params
            )
            out_d = j_adj
        if not k_zero:
            _, k_adj = _direct_jk_jvp1_p.bind(
                pos, ct_k, dr1, bas_t, exps, coeffs, vao_centers, **params
            )
            out_d = k_adj if out_d is None else out_d + k_adj
        return (None, out_d, None, None, None, None, None)
    raise NotImplementedError(
        "Direct J/K JVP1 transpose requires an undefined primal in positions or density."
    )


_direct_jk_p.def_impl(_direct_jk_impl)
_direct_jk_p.def_abstract_eval(_direct_jk_abstract)
mlir.register_lowering(
    _direct_jk_p, mlir.lower_fun(_direct_jk_impl, multiple_results=True)
)
ad.primitive_jvps[_direct_jk_p] = _direct_jk_jvp
ad.primitive_transposes[_direct_jk_p] = _direct_jk_transpose
batching.primitive_batchers[_direct_jk_p] = lambda args, bdims, **params: (
    _sequential_pair_batch(_direct_jk_p, args, bdims, params)
)

_direct_jk_jvp1_p.def_impl(_direct_jk_jvp1_impl)
_direct_jk_jvp1_p.def_abstract_eval(_direct_jk_abstract)
mlir.register_lowering(
    _direct_jk_jvp1_p, mlir.lower_fun(_direct_jk_jvp1_impl, multiple_results=True)
)
ad.primitive_jvps[_direct_jk_jvp1_p] = _direct_jk_jvp1_jvp
ad.primitive_transposes[_direct_jk_jvp1_p] = _direct_jk_jvp1_transpose
batching.primitive_batchers[_direct_jk_jvp1_p] = lambda args, bdims, **params: (
    _sequential_pair_batch(_direct_jk_jvp1_p, args, bdims, params)
)


def _make_direct_jk_kernel(
    layout: LibcintBasisLayout,
    screening_threshold: float,
    num_threads: int,
) -> Callable[[Array, Array], tuple[Array, Array]]:
    lib = load_libcint()
    nao = layout.basis_function_count
    is_sph = bool(layout.pure)
    bas_t = layout.bas_template
    exps = layout.exponents
    coeffs = layout.coefficients
    vao_centers = layout.vendor_ao_center_indices

    def kernel(pos: Array, density: Array) -> tuple[Array, Array]:
        d_vendor = layout.density_to_vendor(density)
        j_v, k_v = _direct_jk_p.bind(
            pos,
            d_vendor,
            bas_t,
            exps,
            coeffs,
            vao_centers,
            lib=lib,
            is_sph=is_sph,
            nao=nao,
            screening_threshold=screening_threshold,
            num_threads=num_threads,
        )
        return layout.matrix_from_vendor(j_v), layout.matrix_from_vendor(k_v)

    return kernel


def _make_three_center_kernel(
    orbital_layout: LibcintBasisLayout,
    auxiliary_layout: LibcintBasisLayout,
    num_threads: int,
) -> Callable[[Array], Array]:
    lib = load_libcint()
    nao = orbital_layout.basis_function_count
    naux = auxiliary_layout.basis_function_count
    nbas_orb = orbital_layout.shell_count
    nbas_aux = auxiliary_layout.shell_count
    is_sph = bool(orbital_layout.pure)
    orb_centers = orbital_layout.ao_center_indices
    aux_centers = auxiliary_layout.ao_center_indices
    orb_bas = orbital_layout.bas_template
    orb_exp = orbital_layout.exponents
    orb_coeff = orbital_layout.coefficients
    aux_bas = auxiliary_layout.bas_template
    aux_exp = auxiliary_layout.exponents
    aux_coeff = auxiliary_layout.coefficients

    def _call_op(op: _OpDf, pos: Array) -> Array:
        ncomp = _DF_COMPS[op]
        out_shape = (naux, nao, nao) if ncomp == 1 else (ncomp, naux, nao, nao)

        def cb(
            pos_host: np.ndarray,
            orb_bas_host: np.ndarray,
            orb_exp_host: np.ndarray,
            orb_coeff_host: np.ndarray,
            aux_bas_host: np.ndarray,
            aux_exp_host: np.ndarray,
            aux_coeff_host: np.ndarray,
        ) -> np.ndarray:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np,
                zeros,
                orb_bas_host,
                orb_exp_host,
                orb_coeff_host,
                aux_bas_template=aux_bas_host,
                aux_exponents=aux_exp_host,
                aux_coefficients=aux_coeff_host,
            )
            raw = lib.int3c2e(
                op,
                is_sph,
                atm,
                bas,
                nbas_orb,
                nbas_aux,
                env,
                nao,
                naux,
                num_threads=num_threads,
            )
            return np.ascontiguousarray(raw, dtype=np.float64)

        raw_vendor = jax.pure_callback(
            cb,
            jax.ShapeDtypeStruct(out_shape, jnp.float64),
            pos,
            orb_bas,
            orb_exp,
            orb_coeff,
            aux_bas,
            aux_exp,
            aux_coeff,
            vmap_method="sequential",
        )
        return orbital_layout.three_center_from_vendor(raw_vendor, auxiliary_layout)

    @jax.custom_jvp
    def _eval2(pos: Array) -> tuple[Array, Array, Array, Array]:
        ipip1 = _call_op(_OpDf.INT3C2E_IPIP1, pos).reshape((3, 3, naux, nao, nao))
        ipvip1 = _call_op(_OpDf.INT3C2E_IPVIP1, pos).reshape((3, 3, naux, nao, nao))
        ip1ip2 = _call_op(_OpDf.INT3C2E_IP1IP2, pos).reshape((3, 3, naux, nao, nao))
        ipip2 = _call_op(_OpDf.INT3C2E_IPIP2, pos).reshape((3, 3, naux, nao, nao))
        return ipip1, ipvip1, ip1ip2, ipip2

    _eval2.defjvp(_third_order_refused, symbolic_zeros=True)

    @jax.custom_jvp
    def _eval1(pos: Array) -> tuple[Array, Array]:
        return _call_op(_OpDf.INT3C2E_IP1, pos), _call_op(_OpDf.INT3C2E_IP2, pos)

    def _eval1_jvp(
        primals: tuple[Array], tangents: tuple[Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        (pos,) = primals
        (dr2,) = tangents
        primal = _eval1(pos)
        if isinstance(dr2, jax.custom_derivatives.SymbolicZero):
            return primal, (jnp.zeros_like(primal[0]), jnp.zeros_like(primal[1]))
        ipip1, ipvip1, ip1ip2, ipip2 = _eval2(pos)
        dr2_orb = dr2[orb_centers]
        dr2_aux = dr2[aux_centers]
        d_ip1 = -(
            contract("ay,xyPab->xPab", dr2_orb, ipip1)
            + contract("by,xyPab->xPab", dr2_orb, ipvip1)
            + contract("Py,xyPab->xPab", dr2_aux, ip1ip2)
        )
        d_ip2 = -(
            contract("ay,yxPab->xPab", dr2_orb, ip1ip2)
            + contract("by,yxPba->xPab", dr2_orb, ip1ip2)
            + contract("Py,xyPab->xPab", dr2_aux, ipip2)
        )
        return primal, (d_ip1, d_ip2)

    _eval1.defjvp(_eval1_jvp, symbolic_zeros=True)

    @jax.custom_jvp
    def kernel(pos: Array) -> Array:
        return _call_op(_OpDf.INT3C2E, pos)

    def _kernel_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr,) = tangents
        primal = kernel(pos)
        if isinstance(dr, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ip1, ip2 = _eval1(pos)
        dr_orb = dr[orb_centers]
        dr_aux = dr[aux_centers]
        tangent = -(
            contract("ax,xPab->Pab", dr_orb, ip1)
            + contract("bx,xPba->Pab", dr_orb, ip1)
            + contract("Px,xPab->Pab", dr_aux, ip2)
        )
        return primal, tangent

    kernel.defjvp(_kernel_jvp, symbolic_zeros=True)
    return kernel


def _make_two_center_kernel(
    auxiliary_layout: LibcintBasisLayout,
    num_threads: int,
) -> Callable[[Array], Array]:
    lib = load_libcint()
    naux = auxiliary_layout.basis_function_count
    is_sph = bool(auxiliary_layout.pure)
    aux_centers = auxiliary_layout.ao_center_indices
    aux_bas = auxiliary_layout.bas_template
    aux_exp = auxiliary_layout.exponents
    aux_coeff = auxiliary_layout.coefficients

    def _call_op(op: _OpDf, pos: Array) -> Array:
        ncomp = _DF_COMPS[op]
        out_shape = (naux, naux) if ncomp == 1 else (ncomp, naux, naux)

        def cb(
            pos_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> np.ndarray:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np, zeros, bas_host, exp_host, coeff_host
            )
            raw = lib.int2c2e(op, is_sph, atm, bas, env, naux, num_threads=num_threads)
            return np.ascontiguousarray(raw, dtype=np.float64)

        raw_vendor = jax.pure_callback(
            cb,
            jax.ShapeDtypeStruct(out_shape, jnp.float64),
            pos,
            aux_bas,
            aux_exp,
            aux_coeff,
            vmap_method="sequential",
        )
        return auxiliary_layout.matrix_from_vendor(raw_vendor)

    @jax.custom_jvp
    def _eval2(pos: Array) -> tuple[Array, Array]:
        ipip1 = _call_op(_OpDf.INT2C2E_IPIP1, pos).reshape((3, 3, naux, naux))
        ip1ip2 = _call_op(_OpDf.INT2C2E_IP1IP2, pos).reshape((3, 3, naux, naux))
        return ipip1, ip1ip2

    _eval2.defjvp(_third_order_refused, symbolic_zeros=True)

    @jax.custom_jvp
    def _eval1(pos: Array) -> Array:
        return _call_op(_OpDf.INT2C2E_IP1, pos)

    def _eval1_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr2,) = tangents
        primal = _eval1(pos)
        if isinstance(dr2, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ipip1, ip1ip2 = _eval2(pos)
        dr2_aux = dr2[aux_centers]
        d_ip1 = -(
            contract("Py,xyPQ->xPQ", dr2_aux, ipip1)
            + contract("Qy,xyPQ->xPQ", dr2_aux, ip1ip2)
        )
        return primal, d_ip1

    _eval1.defjvp(_eval1_jvp, symbolic_zeros=True)

    @jax.custom_jvp
    def kernel(pos: Array) -> Array:
        return _call_op(_OpDf.INT2C2E, pos)

    def _kernel_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr,) = tangents
        primal = kernel(pos)
        if isinstance(dr, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ip1 = _eval1(pos)
        dr_aux = dr[aux_centers]
        tangent = -(
            contract("Px,xPQ->PQ", dr_aux, ip1) + contract("Qx,xQP->PQ", dr_aux, ip1)
        )
        return primal, tangent

    kernel.defjvp(_kernel_jvp, symbolic_zeros=True)
    return kernel


# ===========================================================================
# LibcintIntegralPlan & PreparedLibcintIntegrals
# ===========================================================================


class LibcintIntegralPlan(StrictModule, NonTrainableState):
    """Explicit CPU FP64 molecular integral plan backed by BSD-2 ``libcint``.

    Supports three explicit representations:
    - ``"direct"``: Schwarz-screened integral-direct J/K (default when no auxiliary basis).
    - ``"dense"``: 8-fold symmetric dense 4-index ERI tensor.
    - ``"density-fitting"``: 3c2e/2c2e density fitting with an explicit auxiliary basis.
    """

    mode: LibcintIntegralMode = eqx.field(static=True)
    auxiliary_basis: PreparedGaussianBasis | None
    screening_threshold: float = eqx.field(static=True)
    fitting_cutoff: float = eqx.field(static=True)
    num_threads: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: LibcintIntegralMode | None = None,
        auxiliary_basis: PreparedGaussianBasis | None = None,
        screening_threshold: float = 1.0e-14,
        fitting_cutoff: float = 1.0e-12,
        num_threads: int = 1,
    ) -> None:
        if auxiliary_basis is not None and not isinstance(
            auxiliary_basis, PreparedGaussianBasis
        ):
            raise TypeError(
                "libcint auxiliary_basis must be PreparedGaussianBasis or None."
            )
        selected: LibcintIntegralMode = (
            "density-fitting"
            if mode is None and auxiliary_basis is not None
            else "direct"
            if mode is None
            else parse(mode, LibcintIntegralMode, "mode")
        )
        if selected == "density-fitting" and auxiliary_basis is None:
            raise ValueError(
                "libcint density-fitting mode requires an explicit auxiliary_basis."
            )
        if selected != "density-fitting" and auxiliary_basis is not None:
            raise ValueError(
                f"libcint {selected!r} mode does not accept an auxiliary_basis."
            )
        screening = float(screening_threshold)
        cutoff = float(fitting_cutoff)
        if not math.isfinite(screening) or screening < 0.0:
            raise ValueError(
                "libcint screening_threshold must be finite and nonnegative."
            )
        if not math.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError("libcint fitting_cutoff must be finite and positive.")
        if (
            isinstance(num_threads, bool)
            or not isinstance(num_threads, int)
            or num_threads <= 0
        ):
            raise ValueError("libcint num_threads must be a positive integer.")

        self.mode = selected
        self.auxiliary_basis = auxiliary_basis
        self.screening_threshold = screening
        self.fitting_cutoff = cutoff
        self.num_threads = num_threads
        self.plan_id = self._identity()

    def _identity(self) -> str:
        return canonical_fingerprint(
            {
                "kind": "libcint-integral-plan",
                "mode": self.mode,
                "auxiliary_basis": (
                    None
                    if self.auxiliary_basis is None
                    else self.auxiliary_basis.prepared_id
                ),
                "screening_threshold": self.screening_threshold,
                "fitting_cutoff": self.fitting_cutoff,
                "num_threads": self.num_threads,
            }
        )

    def validate_basis(self, basis: PreparedGaussianBasis, /) -> None:
        if not isinstance(basis, PreparedGaussianBasis):
            raise TypeError("libcint requires a prepared Gaussian orbital basis.")
        orbital = LibcintBasisLayout(basis)
        if self.auxiliary_basis is not None:
            if basis.system_id != self.auxiliary_basis.system_id:
                raise ValueError(
                    "libcint orbital and auxiliary bases belong to different systems."
                )
            auxiliary = LibcintBasisLayout(self.auxiliary_basis, auxiliary=True)
            if orbital.pure != auxiliary.pure:
                raise ValueError(
                    "libcint density fitting requires matching Cartesian/spherical "
                    "representations for orbital and auxiliary bases."
                )

    def prepare(self, basis: PreparedGaussianBasis, /) -> PreparedLibcintIntegrals:
        return PreparedLibcintIntegrals(self, basis)

    def definition_id(self, basis: PreparedGaussianBasis, /) -> str:
        return self.prepare(basis).definition_id

    def one_electron(
        self, basis: PreparedGaussianBasis, positions: ArrayLike, charges: ArrayLike, /
    ) -> MolecularOneElectronResult:
        return self.prepare(basis).one_electron(positions, charges)

    def dense_tensor(
        self, basis: PreparedGaussianBasis, positions: ArrayLike, /
    ) -> Array | None:
        return self.prepare(basis).dense_tensor(positions)

    def jk(
        self,
        basis: PreparedGaussianBasis,
        positions: ArrayLike,
        density: ArrayLike,
        dense: Array | None = None,
        /,
    ) -> MolecularJKResult:
        return self.prepare(basis).jk(positions, density, dense)


def _libcint_definition_id(
    plan: LibcintIntegralPlan,
    basis: PreparedGaussianBasis,
    orbital_layout: LibcintBasisLayout,
    auxiliary_layout: LibcintBasisLayout | None,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "libcint-molecular-integral-definition",
            "basis": basis.prepared_id,
            "policy": plan._identity(),
            "orbital_layout": orbital_layout.layout_id,
            "auxiliary_layout": (
                None if auxiliary_layout is None else auxiliary_layout.layout_id
            ),
            "representation": (
                orbital_layout.pure,
                None if auxiliary_layout is None else auxiliary_layout.pure,
            ),
            "arrays": array_tree_fingerprint(
                (plan, basis, orbital_layout, auxiliary_layout)
            ),
        }
    )


class PreparedLibcintIntegrals(StrictModule, NonTrainableState):
    """Basis-bound differentiable CPU molecular integrals powered by ``libcint``."""

    plan: LibcintIntegralPlan
    basis: PreparedGaussianBasis
    orbital_layout: LibcintBasisLayout
    auxiliary_layout: LibcintBasisLayout | None
    definition_id: str = eqx.field(static=True)

    def __init__(
        self, plan: LibcintIntegralPlan, basis: PreparedGaussianBasis, /
    ) -> None:
        if not isinstance(plan, LibcintIntegralPlan) or not isinstance(
            basis, PreparedGaussianBasis
        ):
            raise TypeError(
                "PreparedLibcintIntegrals requires LibcintIntegralPlan and PreparedGaussianBasis."
            )
        plan.validate_basis(basis)
        orbital = LibcintBasisLayout(basis)
        auxiliary = (
            None
            if plan.auxiliary_basis is None
            else LibcintBasisLayout(plan.auxiliary_basis, auxiliary=True)
        )
        definition = _libcint_definition_id(plan, basis, orbital, auxiliary)
        self.plan = plan
        self.basis = basis
        self.orbital_layout = orbital
        self.auxiliary_layout = auxiliary
        self.definition_id = definition

    def validate_definition(self) -> None:
        actual = _libcint_definition_id(
            self.plan, self.basis, self.orbital_layout, self.auxiliary_layout
        )
        if actual != self.definition_id or self.plan._identity() != self.plan.plan_id:
            raise ValueError(
                "Prepared libcint integral definition changed; prepare the basis/policy again."
            )

    def overlap(self, positions: ArrayLike, /) -> Array:
        pos = _fp64_checked(positions, "positions")
        _validate_geometry(self.orbital_layout, pos)
        kernel = _make_one_body_kernel(
            self.orbital_layout,
            _Op1e.OVLP,
            _Op1e.IPOVLP,
            _Op1e.IPIPOVLP,
            _Op1e.IPOVLPIP,
            self.plan.num_threads,
        )
        return kernel(pos)

    def kinetic(self, positions: ArrayLike, /) -> Array:
        pos = _fp64_checked(positions, "positions")
        _validate_geometry(self.orbital_layout, pos)
        kernel = _make_one_body_kernel(
            self.orbital_layout,
            _Op1e.KIN,
            _Op1e.IPKIN,
            _Op1e.IPIPKIN,
            _Op1e.IPKINIP,
            self.plan.num_threads,
        )
        return kernel(pos)

    def nuclear_attraction(self, positions: ArrayLike, charges: ArrayLike, /) -> Array:
        pos = _fp64_checked(positions, "positions")
        chg = _fp64_checked(charges, "nuclear charges")
        _validate_geometry(self.orbital_layout, pos, chg)
        kernel = _make_nuclear_attraction_kernel(
            self.orbital_layout, pos.shape[0], self.plan.num_threads
        )
        return kernel(pos, chg)

    def electron_repulsion(self, positions: ArrayLike, /) -> Array:
        pos = _fp64_checked(positions, "positions")
        _validate_geometry(self.orbital_layout, pos)
        kernel = _make_eri_kernel(
            self.orbital_layout, self.plan.screening_threshold, self.plan.num_threads
        )
        return kernel(pos)

    def three_center_eri(self, positions: ArrayLike, /) -> Array:
        if self.auxiliary_layout is None:
            raise ValueError(
                "three_center_eri requires a density-fitting LibcintIntegralPlan."
            )
        pos = _fp64_checked(positions, "positions")
        _validate_geometry(self.orbital_layout, pos)
        _validate_geometry(self.auxiliary_layout, pos)
        kernel = _make_three_center_kernel(
            self.orbital_layout, self.auxiliary_layout, self.plan.num_threads
        )
        return kernel(pos)

    def two_center_metric(self, positions: ArrayLike, /) -> Array:
        if self.auxiliary_layout is None:
            raise ValueError(
                "two_center_metric requires a density-fitting LibcintIntegralPlan."
            )
        pos = _fp64_checked(positions, "positions")
        _validate_geometry(self.auxiliary_layout, pos)
        kernel = _make_two_center_kernel(self.auxiliary_layout, self.plan.num_threads)
        return kernel(pos)

    def _df_jk(self, positions: Array, density: Array, /) -> tuple[Array, Array, Array]:
        metric = self.two_center_metric(positions)
        three = self.three_center_eri(positions)
        nao = self.orbital_layout.basis_function_count
        naux = metric.shape[0]
        sym_metric = 0.5 * (metric + metric.T)
        operator = DenseLinearOperator(
            sym_metric,
            properties=OperatorProperties(
                self_adjoint=True, evidence={"self_adjoint": "construction"}
            ),
        )
        policy = LinearSolvePolicy(
            DenseSVD(),
            rank=RankPolicy(
                relative_cutoff=self.plan.fitting_cutoff,
                absolute_cutoff=self.plan.fitting_cutoff,
                require_full_rank=False,
            ),
        )
        # Coulomb: q_P = sum_{cd} (P|cd) D_{cd}, solve M c = q, J_{ab} = sum_P (P|ab) c_P.
        q_vec = contract("Pcd,cd->P", three, density)
        j_solve = solve(LeastSquaresProblem(operator), q_vec, policy=policy)
        coulomb = contract("Pab,P->ab", three, j_solve.value)

        # Exchange: T_{Q, a, d} = sum_b (Q|a b) D_{b d}, solve M U = T, K_{a c} = sum_{P, d} U_{P, a, d} (P|c d).
        t_mat = contract("Qab,bd->Qad", three, density).reshape((naux, nao * nao))
        k_solve = solve(LeastSquaresProblem(operator), t_mat, policy=policy)
        u_ten = k_solve.value.reshape((naux, nao, nao))
        exchange = contract("Pad,Pcd->ac", u_ten, three)
        successful = (
            jnp.all(j_solve.successful)
            & jnp.all(k_solve.successful)
            & jnp.all(jnp.isfinite(coulomb))
            & jnp.all(jnp.isfinite(exchange))
        )
        return coulomb, exchange, successful

    def one_electron(
        self, positions: ArrayLike, charges: ArrayLike, /
    ) -> MolecularOneElectronResult:
        from ._provider import MolecularOneElectronResult

        pos = _fp64_checked(positions, "positions")
        chg = _fp64_checked(charges, "nuclear charges")
        overlap = self.overlap(pos)
        kinetic = self.kinetic(pos)
        attraction = self.nuclear_attraction(pos, chg)
        core = kinetic + attraction
        nuclear = nuclear_repulsion_energy(pos, chg)
        return MolecularOneElectronResult(
            overlap,
            core,
            nuclear,
            jnp.all(jnp.isfinite(overlap))
            & jnp.all(jnp.isfinite(core))
            & jnp.isfinite(nuclear),
            self.definition_id,
            pos,
            kinetic,
            attraction,
        )

    def dense_tensor(self, positions: ArrayLike, /) -> Array | None:
        if self.plan.mode == "dense":
            return self.electron_repulsion(positions)
        return None

    def direct_jk_matrices(
        self, positions: ArrayLike, density: ArrayLike, /
    ) -> tuple[Array, Array]:
        pos = _fp64_checked(positions, "positions")
        dens = _fp64_checked(density, "density")
        _validate_geometry(self.orbital_layout, pos)
        nao = self.orbital_layout.basis_function_count
        if dens.shape != (nao, nao):
            raise ValueError("libcint density must have shape (nao, nao).")
        kernel = _make_direct_jk_kernel(
            self.orbital_layout, self.plan.screening_threshold, self.plan.num_threads
        )
        return kernel(pos, dens)

    def jk(
        self,
        positions: ArrayLike,
        density: ArrayLike,
        dense: Array | None = None,
        /,
    ) -> MolecularJKResult:
        from ._provider import MolecularJKResult

        pos = _fp64_checked(positions, "positions")
        dens = _fp64_checked(density, "density")
        _validate_geometry(self.orbital_layout, pos)
        nao = self.orbital_layout.basis_function_count
        if dens.shape != (nao, nao):
            raise ValueError("libcint density must have shape (nao, nao).")
        match self.plan.mode:
            case "direct":
                coulomb, exchange = self.direct_jk_matrices(pos, dens)
                successful = jnp.all(jnp.isfinite(coulomb)) & jnp.all(
                    jnp.isfinite(exchange)
                )
            case "dense":
                eri = (
                    self.electron_repulsion(pos) if dense is None else jnp.asarray(dense)
                )
                coulomb = contract("cd,abcd->ab", dens, eri)
                exchange = contract("bd,abcd->ac", dens, eri)
                successful = jnp.all(jnp.isfinite(coulomb)) & jnp.all(
                    jnp.isfinite(exchange)
                )
            case "density-fitting":
                coulomb, exchange, successful = self._df_jk(pos, dens)
            case _:
                raise ValueError(f"Unknown libcint integral mode {self.plan.mode!r}.")
        return MolecularJKResult(coulomb, exchange, successful, self.definition_id, pos)

    def gradient(
        self,
        positions: ArrayLike,
        charges: ArrayLike,
        density: ArrayLike,
        energy_weighted_density: ArrayLike,
        /,
        *,
        alpha_density: ArrayLike | None = None,
        beta_density: ArrayLike | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        """Contracted analytic 1st nuclear gradients ``(one, two, pulay, successful)``."""
        pos = _fp64_checked(positions, "positions")
        chg = _fp64_checked(charges, "nuclear charges")
        dens = _fp64_checked(density, "density")
        weighted = _fp64_checked(energy_weighted_density, "Pulay density")
        _validate_geometry(self.orbital_layout, pos, chg)

        def one_energy(coord: Array) -> Array:
            core = self.kinetic(coord) + self.nuclear_attraction(coord, chg)
            return contract("ab,ab->", dens, core)

        def pulay_energy(coord: Array) -> Array:
            return -contract("ab,ab->", weighted, self.overlap(coord))

        if (alpha_density is None) != (beta_density is None):
            raise ValueError(
                "libcint gradient requires both alpha_density and beta_density, or neither."
            )

        if alpha_density is not None and beta_density is not None:
            alpha = _fp64_checked(alpha_density, "alpha density")
            beta = _fp64_checked(beta_density, "beta density")

            def two_energy(coord: Array) -> tuple[Array, Array]:
                res_a = self.jk(coord, alpha)
                res_b = self.jk(coord, beta)
                coulomb = res_a.coulomb + res_b.coulomb
                energy = (
                    0.5 * contract("ab,ab->", dens, coulomb)
                    - 0.5 * contract("ab,ab->", alpha, res_a.exchange)
                    - 0.5 * contract("ab,ab->", beta, res_b.exchange)
                )
                return energy, res_a.successful & res_b.successful

        else:

            def two_energy(coord: Array) -> tuple[Array, Array]:
                res = self.jk(coord, dens)
                energy = 0.5 * contract("ab,ab->", dens, res.coulomb - 0.5 * res.exchange)
                return energy, res.successful

        one = jax.jacfwd(one_energy)(pos)
        two, two_successful = jax.jacfwd(two_energy, has_aux=True)(pos)
        pulay = jax.jacfwd(pulay_energy)(pos)
        successful = (
            two_successful
            & jnp.all(jnp.isfinite(one))
            & jnp.all(jnp.isfinite(two))
            & jnp.all(jnp.isfinite(pulay))
        )
        return one, two, pulay, successful


# ===========================================================================
# LibcintECPProvider (maps local_channel -> ang=-1 and validates radial_power)
# ===========================================================================


def _pack_ecp_rows(
    ecp: PreparedECP, /
) -> tuple[tuple[int, int, int, np.ndarray, np.ndarray], ...]:
    """Translate ``PreparedECP`` into libcint ``ecpbas`` row tuples.

    Maps ``ecp.plan.local_channel`` to ``angular_momentum = -1`` (libcint's
    local-channel convention) and validates ``radial_power`` bounds and scalar
    ECP support.
    """
    rows: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for channel in ecp.plan.channels:
        if channel.spin_orbit:
            raise NotImplementedError(
                "LibcintECPProvider supports scalar ECP channels (ECPscalar) only; "
                "spin-orbit ECP channels are not supported."
            )
        lc_ang = (
            -1
            if channel.angular_momentum == ecp.plan.local_channel
            else channel.angular_momentum
        )
        grouped: dict[int, tuple[list[float], list[float]]] = {}
        for term in channel.terms:
            power = term.radial_power
            if power < 0 or power > _MAX_ECP_RADIAL_POWER:
                raise ValueError(
                    f"libcint ECP radial_power must lie in [0, {_MAX_ECP_RADIAL_POWER}]; "
                    f"got {power}."
                )
            exps, coeffs = grouped.setdefault(power, ([], []))
            exps.append(term.exponent)
            coeffs.append(term.coefficient)
        for power in sorted(grouped):
            exps, coeffs = grouped[power]
            rows.append(
                (
                    ecp.center_index,
                    lc_ang,
                    power,
                    np.asarray(exps, dtype=np.float64),
                    np.asarray(coeffs, dtype=np.float64),
                )
            )
    return tuple(rows)


def _make_ecp_kernel(
    layout: LibcintBasisLayout,
    ecp: PreparedECP,
    ecp_rows: tuple[tuple[int, int, int, np.ndarray, np.ndarray], ...],
    num_threads: int,
) -> Callable[[Array], Array]:
    lib = load_libcint()
    nao = layout.basis_function_count
    nbas = layout.shell_count
    is_sph = bool(layout.pure)
    ao_centers = layout.ao_center_indices
    ecp_center = ecp.center_index
    bas_t = layout.bas_template
    exps = layout.exponents
    coeffs = layout.coefficients

    def _call_op(op: _Op1e, pos: Array) -> Array:
        if not lib.has_1e(op, is_sph):
            raise LibcintUnavailableError(
                f"Scalar ECP evaluation requires {_INT1E_NAMES[op]} from PySCF's "
                "libcgto shared library in addition to libcint. Install phydrax[chemistry] "
                "or place a compatible libcgto library next to libcint."
            )
        ncomp = _INT1E_COMPS[op]
        out_shape = (nao, nao) if ncomp == 1 else (ncomp, nao, nao)

        def cb(
            pos_host: np.ndarray,
            bas_host: np.ndarray,
            exp_host: np.ndarray,
            coeff_host: np.ndarray,
        ) -> np.ndarray:
            pos_np = np.asarray(pos_host, dtype=np.float64)
            zeros = np.zeros((pos_np.shape[0],), dtype=np.float64)
            atm, bas, env = _build_libcint_arrays_host(
                pos_np,
                zeros,
                bas_host,
                exp_host,
                coeff_host,
                ecp_rows=ecp_rows,
                rinv_atom=ecp_center,
            )
            raw = lib.int1e(
                op,
                is_sph,
                atm,
                bas,
                nbas,
                env,
                nao,
                num_threads=num_threads,
            )
            return np.ascontiguousarray(raw, dtype=np.float64)

        raw_vendor = jax.pure_callback(
            cb,
            jax.ShapeDtypeStruct(out_shape, jnp.float64),
            pos,
            bas_t,
            exps,
            coeffs,
            vmap_method="sequential",
        )
        return layout.matrix_from_vendor(raw_vendor)

    @jax.custom_jvp
    def _eval2(pos: Array) -> tuple[Array, Array]:
        ipip = _call_op(_Op1e.ECP_SCALAR_IPIPNUC, pos).reshape((3, 3, nao, nao))
        ip_ip = _call_op(_Op1e.ECP_SCALAR_IPNUCIP, pos).reshape((3, 3, nao, nao))
        return ipip, ip_ip

    _eval2.defjvp(_third_order_refused, symbolic_zeros=True)

    @jax.custom_jvp
    def _eval1(pos: Array) -> Array:
        return _call_op(_Op1e.ECP_SCALAR_IPNUC, pos)

    def _eval1_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr2,) = tangents
        primal = _eval1(pos)
        if isinstance(dr2, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ipip, ip_ip = _eval2(pos)
        rel_dr2 = dr2[ao_centers] - dr2[ecp_center][None, :]
        d_ip = -(
            contract("ae,deab->dab", rel_dr2, ipip)
            + contract("be,deab->dab", rel_dr2, ip_ip)
        )
        return primal, d_ip

    _eval1.defjvp(_eval1_jvp, symbolic_zeros=True)

    @jax.custom_jvp
    def kernel(pos: Array) -> Array:
        return _call_op(_Op1e.ECP_SCALAR, pos)

    def _kernel_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (pos,) = primals
        (dr,) = tangents
        primal = kernel(pos)
        if isinstance(dr, jax.custom_derivatives.SymbolicZero):
            return primal, jnp.zeros_like(primal)
        ip = _eval1(pos)
        rel_dr = dr[ao_centers] - dr[ecp_center][None, :]
        tangent = -(
            contract("ad,dab->ab", rel_dr, ip) + contract("bd,dba->ab", rel_dr, ip)
        )
        return primal, tangent

    kernel.defjvp(_kernel_jvp, symbolic_zeros=True)
    return kernel


class LibcintECPProvider(AbstractECPIntegralProvider):
    """Scalar ECP integrals from PySCF's ``libcgto`` with a compatible libcint."""

    num_threads: int = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(self, *, num_threads: int = 1) -> None:
        if (
            isinstance(num_threads, bool)
            or not isinstance(num_threads, int)
            or num_threads <= 0
        ):
            raise ValueError("LibcintECPProvider num_threads must be a positive integer.")
        self.num_threads = num_threads
        self.provider_id = canonical_fingerprint(
            {"kind": "libcint-ecp-provider", "num_threads": num_threads}
        )

    def matrix(
        self,
        basis: PreparedGaussianBasis,
        ecp: PreparedECP,
        positions: ArrayLike,
        /,
    ) -> Array:
        """Differentiable scalar ECP matrix ``(nao, nao)`` supporting 1st/2nd nuclear JVP."""
        if not isinstance(basis, PreparedGaussianBasis):
            raise TypeError("basis must be PreparedGaussianBasis.")
        if not isinstance(ecp, PreparedECP):
            raise TypeError("ecp must be PreparedECP.")
        if basis.system_id != ecp.system_id:
            raise ValueError("ECP and Gaussian basis belong to different systems.")
        pos = _fp64_checked(positions, "positions")
        layout = LibcintBasisLayout(basis)
        _validate_geometry(layout, pos)
        if ecp.center_index >= pos.shape[0]:
            raise ValueError("ECP center index exceeds nuclear position count.")
        ecp_rows = _pack_ecp_rows(ecp)
        kernel = _make_ecp_kernel(layout, ecp, ecp_rows, self.num_threads)
        return kernel(pos)

    def evaluate(
        self,
        basis: PreparedGaussianBasis,
        ecp: PreparedECP,
        positions: ArrayLike,
        /,
        *,
        derivative_order: int = 0,
    ) -> ECPIntegralEvaluation:
        if isinstance(derivative_order, bool) or not isinstance(derivative_order, int):
            raise TypeError("derivative_order must be an integer in {0, 1, 2}.")
        if derivative_order not in (0, 1, 2):
            raise ValueError("LibcintECPProvider supports derivative_order in {0, 1, 2}.")
        pos = _fp64_checked(positions, "positions")
        mat = self.matrix(basis, ecp, pos)
        gradient: Array | None = None
        hessian: Array | None = None
        if derivative_order >= 1:
            gradient = jax.jacfwd(lambda coord: self.matrix(basis, ecp, coord))(pos)
        if derivative_order == 2:
            hessian = jax.jacfwd(
                jax.jacfwd(lambda coord: self.matrix(basis, ecp, coord))
            )(pos)
        successful = (
            jnp.all(jnp.isfinite(mat))
            & (
                jnp.asarray(True, dtype=jnp.bool_)
                if gradient is None
                else jnp.all(jnp.isfinite(gradient))
            )
            & (
                jnp.asarray(True, dtype=jnp.bool_)
                if hessian is None
                else jnp.all(jnp.isfinite(hessian))
            )
        )
        return ECPIntegralEvaluation(mat, gradient, hessian, successful, self.provider_id)


__all__ = [
    "LibcintBasisLayout",
    "LibcintECPProvider",
    "LibcintError",
    "LibcintFFILibrary",
    "LibcintIntegralMode",
    "LibcintIntegralPlan",
    "LibcintLibrary",
    "LibcintStatus",
    "LibcintUnavailableError",
    "PreparedLibcintIntegrals",
    "clear_libcint_cache",
    "libcint_available",
    "libcint_cartesian_scales",
    "libcint_gto_norm",
    "libcint_identity",
    "libcint_spherical_orders",
    "libcint_spherical_permutation",
    "libcint_spherical_scales",
    "load_libcint",
    "load_libcint_ffi",
]
