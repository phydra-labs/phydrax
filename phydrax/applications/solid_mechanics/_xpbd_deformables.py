#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable substepped XPBD tetrahedral FEM and discrete-shell cloth.

This module provides compliance-regularized substepped Extended Position-Based
Dynamics (XPBD) solvers for volumetric tetrahedral solids and discrete-shell
membranes/cloth. Capability identifiers explicitly distinguish these solvers
from implicit Newmark finite-element dynamics.

Key numerical features:
- Volumetric tetrahedral XPBD supporting co-rotational ARAP and rest-volume-
  scaled Stable Neo-Hookean elasticity, smooth through ``det(F) <= 0`` inversion
  via ``signed_polar_rotation3`` and ``cofactor3x3`` from ``phydrax.linalg``,
  and smooth up to the exact incompressible limit ``poisson_ratio == 0.5``.
- Host graph-coloring into conflict-free partitions with vertex-duplication
  averaging, register-local 5-tet and 6-tet hexahedral voxel partitions, damped
  Jacobi overflow, Rayleigh damping, linear-blend velocity averaging, optional
  Cauchy stress evaluation, and ``checkpointed_scan`` differentiability.
- Discrete-shell cloth XPBD supporting both isotropic and true orthotropic
  anisotropic membrane stiffness ``(E_warp, E_weft, G_shear, nu_warp_weft)``,
  2-manifold hinge extraction with explicit non-manifold edge handling, greedy
  edge-matched shared triangle-pair graph coloring, ``signed_polar_rotation2``,
  Grinspun/Bridson dihedral hinge bending, momentum-conserving velocity-space
  damping, and 3-bit edge-ownership VT + EE self-collision projection.
"""

from __future__ import annotations

from collections import deque
from enum import IntFlag
from math import isfinite, sqrt
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._admissibility import (
    AdmissibilityHeader,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    evaluate_regime_watch,
    reason_bits_where,
    RegimeWatchSpec,
    safe_norm,
    switch_clip,
    switch_where,
    SwitchDeclaration,
    ValidityReport,
)
from ..._compute._coloring import (
    color_hypergraph_natural,
    coloring_compute_available,
    hex_checkerboard_parity,
)
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._checkpointed_scan import checkpointed_scan, CheckpointedScanMode
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._element_filter import (
    pack_element_filter_keys,
    PreparedDeformableElementFilter,
)
from ...linalg import (
    cofactor3x3,
    signed_polar_rotation2,
    signed_polar_rotation3,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...typing import checked, Dim, Float, Int32, parse, Scalar, UInt8


XPBD_TETRAHEDRAL_CAPABILITY_ID: str = (
    "solid-mechanics.xpbd-tetrahedral-substepped-compliance"
)
XPBD_SHELL_CLOTH_CAPABILITY_ID: str = (
    "solid-mechanics.xpbd-discrete-shell-cloth-substepped-compliance"
)

type XPBDTetConstitutiveKind = Literal["co-rotational-arap", "neo-hookean"]
type XPBDTetTopologyKind = Literal["conforming-tet", "voxel-hex-5tet", "voxel-hex-6tet"]
type VelocityAveragingMode = Literal["none", "linear-blend"]
type NonManifoldEdgePolicy = Literal["skip-hinge", "dominant-pair"]

_SOLVE2 = SmallLinearSolvePlan(2)
_SOLVE3 = SmallLinearSolvePlan(3)

_TETS_6_PER_HEX: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 3, 7),
    (0, 3, 2, 7),
    (0, 2, 6, 7),
    (0, 6, 4, 7),
    (0, 4, 5, 7),
    (0, 5, 1, 7),
)
_TETS_5_PER_HEX_EVEN: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 6, 5),
    (1, 0, 5, 3),
    (2, 0, 3, 6),
    (4, 0, 6, 5),
    (7, 3, 5, 6),
)
_TETS_5_PER_HEX_ODD: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 4, 7),
    (0, 1, 2, 4),
    (3, 2, 1, 7),
    (5, 1, 4, 7),
    (6, 4, 2, 7),
)


class XPBDAdmissibilityReason(IntFlag):
    """Domain-specific admissibility reason bits for XPBD deformables."""

    NONE = 0
    INVERTED_ELEMENT = 1 << (DOMAIN_REASON_SHIFT + 0)
    DEGENERATE_ELEMENT = 1 << (DOMAIN_REASON_SHIFT + 1)
    CONSTRAINT_RESIDUAL_EXCESS = 1 << (DOMAIN_REASON_SHIFT + 2)


XPBD_TET_SWITCH_DECLARATIONS: tuple[SwitchDeclaration, ...] = (
    SwitchDeclaration(
        "xpbd_tet.velocity_averaging_gate",
        "velocity-magnitude comparison ||v_pred||^2 < ||v_post||^2",
        smoothness="kink",
        route_note="LinearBlendVelocityAveraging attenuates overshoot only.",
    ),
    SwitchDeclaration(
        "xpbd_tet.arap_nonzero_strain",
        "ARAP Frobenius norm ||F - R||_F > eps",
        smoothness="kink",
        route_note="Avoids 0/0 normalization at exact zero strain.",
    ),
)

XPBD_CLOTH_SWITCH_DECLARATIONS: tuple[SwitchDeclaration, ...] = (
    SwitchDeclaration(
        "xpbd_cloth.hinge_angle_clamp",
        "dihedral angle deviation clamped to [-pi/2, pi/2]",
        smoothness="kink",
        route_note="Prevents hinge fold instability at extreme dihedral jumps.",
    ),
    SwitchDeclaration(
        "xpbd_cloth.self_collision_penetration",
        "unilateral gap distance - contact_thickness < 0",
        smoothness="kink",
        route_note="Unilateral VT/EE contact projection activates only on overlap.",
    ),
)

_MIN_DET_WATCH = RegimeWatchSpec(
    "xpbd_min_determinant",
    "Minimum element Jacobian determinant or area ratio remains positive.",
    "gt",
    lower=0.0,
    severity="warning",
    remediation="Increase substeps or reduce step size if inversion persists.",
)
_MAX_RESIDUAL_WATCH = RegimeWatchSpec(
    "xpbd_max_constraint_residual",
    "Maximum element constraint residual remains finite and bounded.",
    "le",
    upper=1.0e2,
    severity="warning",
    remediation="Increase solver_iterations or substeps.",
)


class TetVertexDim(Dim, minimum=1):
    """Vertices of an XPBD tetrahedral solid."""


class TetElementDim(Dim, minimum=1):
    """Tetrahedra of an XPBD tetrahedral solid."""


class ClothVertexDim(Dim, minimum=1):
    """Vertices of an XPBD discrete-shell cloth."""


class ClothTriDim(Dim, minimum=1):
    """Triangles of an XPBD discrete-shell cloth."""


class ClothEdgeDim(Dim, minimum=1):
    """Unique undirected edges of an XPBD discrete-shell cloth."""


# ---------------------------------------------------------------------------
# Shared host/traced validation & graph coloring helpers
# ---------------------------------------------------------------------------


def _scalar_real(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.shape != ():
        raise ValueError(f"{name} must be a real scalar.")
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or jnp.issubdtype(
        array.dtype, jnp.bool_
    ):
        raise TypeError(f"{name} must be a real numerical scalar.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    if isinstance(array, Tracer):
        return eqx.error_if(
            array, ~jnp.isfinite(array), f"{name} must be a finite scalar."
        )
    if not bool(jnp.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar.")
    return array


def _validate_admissible[T](values: T, invalid: Array, message: str, /) -> T:
    if isinstance(invalid, Tracer):
        return eqx.error_if(values, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return values


def _validate_positions_host(value: ArrayLike, name: str, /) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1:] != (3,) or raw.shape[0] < 1:
        raise ValueError(f"{name} must have shape (vertex_count, 3) and be nonempty.")
    if not np.issubdtype(raw.dtype, np.floating):
        raise TypeError(f"{name} must contain real floating-point coordinates.")
    coords = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"{name} must contain finite coordinates.")
    return coords


def _validate_fixed_mask_host(
    fixed_mask: ArrayLike | None, vertex_count: int, /
) -> np.ndarray:
    if fixed_mask is None:
        return np.zeros((vertex_count,), dtype=np.bool_)
    raw = np.asarray(fixed_mask)
    if raw.shape != (vertex_count,) or not np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"fixed_mask must be a bool array of shape ({vertex_count},).")
    return np.asarray(raw, dtype=np.bool_)


def _validate_positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _greedy_element_color_partitions(
    elements: np.ndarray,
    vertex_count: int,
    max_color_partitions: int,
    /,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Graph-color elements into vertex-disjoint partitions plus Jacobi overflow."""
    elem_count = elements.shape[0]
    if elem_count == 0:
        return (
            (),
            np.zeros((0,), dtype=np.int32),
            np.zeros((vertex_count,), dtype=np.float64),
        )
    if max_color_partitions == 0:
        overflow = np.arange(elem_count, dtype=np.int32)
        counts = np.zeros((vertex_count,), dtype=np.float64)
        np.add.at(counts, elements.reshape((-1,)), 1.0)
        return (), overflow, counts

    if coloring_compute_available():
        elem_c = np.ascontiguousarray(elements, dtype=np.int32)
        arity = elem_c.shape[1]
        offsets = np.arange(0, elem_count * arity + 1, arity, dtype=np.int64)
        colors, num_colors = color_hypergraph_natural(
            elem_count,
            vertex_count,
            offsets,
            elem_c.reshape((-1,)),
            max_colors=max_color_partitions,
        )
        buckets_native: list[list[int]] = [[] for _ in range(num_colors)]
        overflow_native: list[int] = []
        for elem_idx, color in enumerate(colors.tolist()):
            if color >= 0:
                buckets_native[color].append(elem_idx)
            else:
                overflow_native.append(elem_idx)
        partitions = tuple(
            np.asarray(bucket, dtype=np.int32) for bucket in buckets_native if bucket
        )
        overflow = np.asarray(overflow_native, dtype=np.int32)
        overflow_counts = np.zeros((vertex_count,), dtype=np.float64)
        if overflow.size > 0:
            np.add.at(overflow_counts, elements[overflow].reshape((-1,)), 1.0)
        return partitions, overflow, overflow_counts

    vertex_colors: list[set[int]] = [set() for _ in range(vertex_count)]
    buckets: list[list[int]] = [[] for _ in range(max_color_partitions)]
    overflow_list: list[int] = []
    for elem_idx in range(elem_count):
        verts = elements[elem_idx].tolist()
        assigned = -1
        for color in range(max_color_partitions):
            if all(color not in vertex_colors[v] for v in verts):
                assigned = color
                break
        if assigned >= 0:
            buckets[assigned].append(elem_idx)
            for v in verts:
                vertex_colors[v].add(assigned)
        else:
            overflow_list.append(elem_idx)

    partitions = tuple(np.asarray(bucket, dtype=np.int32) for bucket in buckets if bucket)
    overflow = np.asarray(overflow_list, dtype=np.int32)
    overflow_counts = np.zeros((vertex_count,), dtype=np.float64)
    if overflow.size > 0:
        np.add.at(overflow_counts, elements[overflow].reshape((-1,)), 1.0)
    return partitions, overflow, overflow_counts


def _infer_hex_checkerboard_parity(hexahedra: np.ndarray, /) -> np.ndarray:
    """Two-color face-adjacent hexahedra so 5-tet face diagonals conform."""
    if coloring_compute_available():
        return hex_checkerboard_parity(np.asarray(hexahedra, dtype=np.int32))
    hex_count = hexahedra.shape[0]
    local_faces = (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 4, 5),
        (2, 3, 6, 7),
        (0, 2, 4, 6),
        (1, 3, 5, 7),
    )
    face_owners: dict[tuple[int, int, int, int], list[int]] = {}
    for h_idx, corners in enumerate(hexahedra.tolist()):
        for f in local_faces:
            key = tuple(
                sorted(
                    (
                        int(corners[f[0]]),
                        int(corners[f[1]]),
                        int(corners[f[2]]),
                        int(corners[f[3]]),
                    )
                )
            )
            face_owners.setdefault((key[0], key[1], key[2], key[3]), []).append(h_idx)

    neighbors: list[list[int]] = [[] for _ in range(hex_count)]
    for owners in face_owners.values():
        if len(owners) == 2:
            a, b = owners
            neighbors[a].append(b)
            neighbors[b].append(a)

    parity = np.full((hex_count,), -1, dtype=np.int32)
    for start in range(hex_count):
        if parity[start] != -1:
            continue
        parity[start] = 0
        queue: deque[int] = deque([start])
        while queue:
            curr = queue.popleft()
            next_p = 1 - int(parity[curr])
            for nb in neighbors[curr]:
                if parity[nb] == -1:
                    parity[nb] = next_p
                    queue.append(nb)
    return parity.astype(np.bool_)


def _build_tet_rest_geometry_host(
    positions: np.ndarray,
    tetrahedra: np.ndarray,
    /,
    *,
    allow_flip: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute positively oriented tets, rest ``Q^{-1}``, and rest volumes."""
    tets = tetrahedra.copy()
    tet_count = tets.shape[0]
    qinv = np.empty((tet_count, 3, 3), dtype=np.float64)
    volumes = np.empty((tet_count,), dtype=np.float64)
    for idx in range(tet_count):
        v0, v1, v2, v3 = (int(v) for v in tets[idx].tolist())
        dm = np.stack(
            (
                positions[v1] - positions[v0],
                positions[v2] - positions[v0],
                positions[v3] - positions[v0],
            ),
            axis=1,
        )
        det = float(np.linalg.det(dm))
        if allow_flip and det < 0.0:
            tets[idx, 2], tets[idx, 3] = v3, v2
            dm = np.stack(
                (
                    positions[v1] - positions[v0],
                    positions[v3] - positions[v0],
                    positions[v2] - positions[v0],
                ),
                axis=1,
            )
            det = -det
        if not isfinite(det) or det <= 1.0e-15:
            raise ValueError(
                f"Rest-pose tetrahedron {idx} is degenerate or negatively oriented "
                f"(det={det})."
            )
        volumes[idx] = det / 6.0
        qinv[idx] = np.linalg.solve(dm, np.eye(3, dtype=np.float64))
    return tets, qinv, volumes


# ---------------------------------------------------------------------------
# Tetrahedral XPBD Data Structures & Kernels
# ---------------------------------------------------------------------------


@final
class CauchyStressState(StrictModule):
    """Per-tetrahedron Cauchy stress tensor, von Mises stress, and volume ratio."""

    __strict_contract__ = True

    stress: Float[TetElementDim, Literal[3], Literal[3]]
    von_mises: Float[TetElementDim]
    hydrostatic_pressure: Float[TetElementDim]
    jacobian_determinant: Float[TetElementDim]


@final
class XPBDTetrahedralMaterial(StrictModule, NonTrainableState):
    """Constitutive parameters for compliance-regularized substepped XPBD solids."""

    __strict_contract__ = True

    young_modulus: Float[Scalar]
    poisson_ratio: Float[Scalar]
    density: Float[Scalar]
    rayleigh_damping: Float[Scalar]
    linear_damping: Float[Scalar]
    constitutive: XPBDTetConstitutiveKind = eqx.field(static=True)
    material_id: str = eqx.field(static=True)

    def __init__(
        self,
        young_modulus: ArrayLike,
        poisson_ratio: ArrayLike,
        density: ArrayLike,
        /,
        *,
        constitutive: XPBDTetConstitutiveKind = "co-rotational-arap",
        rayleigh_damping: ArrayLike = 0.0,
        linear_damping: ArrayLike = 0.0,
        material_id: str | None = None,
    ) -> None:
        kind = parse(constitutive, XPBDTetConstitutiveKind, "constitutive")
        young = _scalar_real(young_modulus, "young_modulus")
        nu = _scalar_real(poisson_ratio, "poisson_ratio")
        rho = _scalar_real(density, "density")
        rayleigh = _scalar_real(rayleigh_damping, "rayleigh_damping")
        lin_damp = _scalar_real(linear_damping, "linear_damping")
        dtype = jnp.result_type(young, nu, rho, rayleigh, lin_damp)
        young = young.astype(dtype)
        nu = nu.astype(dtype)
        rho = rho.astype(dtype)
        rayleigh = rayleigh.astype(dtype)
        lin_damp = lin_damp.astype(dtype)

        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        young, nu, rho, rayleigh, lin_damp = _validate_admissible(
            (young, nu, rho, rayleigh, lin_damp),
            (young <= zero)
            | (nu < zero)
            | (nu > half)
            | (rho <= zero)
            | (rayleigh < zero)
            | (lin_damp < zero),
            "XPBDTetrahedralMaterial requires E > 0, 0 <= nu <= 0.5, density > 0, "
            "and nonnegative damping.",
        )

        traced = any(
            isinstance(leaf, Tracer) for leaf in (young, nu, rho, rayleigh, lin_damp)
        )
        if material_id is not None:
            resolved = str(material_id)
            if not resolved:
                raise ValueError("material_id must be nonempty or None.")
        elif traced:
            resolved = canonical_fingerprint(
                {
                    "kind": "xpbd-tetrahedral-material-traced",
                    "constitutive": kind,
                    "dtype": str(dtype),
                }
            )
        else:
            resolved = canonical_fingerprint(
                {
                    "kind": "xpbd-tetrahedral-material",
                    "constitutive": kind,
                    "young_modulus": float(np.asarray(young)),
                    "poisson_ratio": float(np.asarray(nu)),
                    "density": float(np.asarray(rho)),
                    "rayleigh_damping": float(np.asarray(rayleigh)),
                    "linear_damping": float(np.asarray(lin_damp)),
                }
            )

        self.young_modulus = young
        self.poisson_ratio = nu
        self.density = rho
        self.rayleigh_damping = rayleigh
        self.linear_damping = lin_damp
        self.constitutive = kind
        self.material_id = resolved


@final
class XPBDTetrahedralState(StrictModule):
    """Dynamic state of a substepped XPBD tetrahedral solid."""

    positions: Array
    velocities: Array
    multipliers: Array
    stress: CauchyStressState | None
    step_index: Array


@final
class XPBDDeformableEvidence(StrictModule):
    """Truthful admissibility and convergence evidence for XPBD deformables."""

    capability_id: str = eqx.field(static=True)
    substeps: int = eqx.field(static=True)
    solver_iterations: int = eqx.field(static=True)
    max_constraint_residual: Array
    min_determinant: Array
    inverted_element_count: Array
    kinetic_energy: Array
    elastic_potential_energy: Array
    finite: Array
    admissibility: AdmissibilityHeader
    validity_report: ValidityReport


@final
class XPBDTetrahedralPlan(StrictModule, NonTrainableState):
    """Immutable host specification for a substepped XPBD tetrahedral solid."""

    rest_positions: Array
    elements: Array
    material: XPBDTetrahedralMaterial
    fixed_mask: Array
    topology: XPBDTetTopologyKind = eqx.field(static=True)
    substeps: int = eqx.field(static=True)
    solver_iterations: int = eqx.field(static=True)
    max_color_partitions: int = eqx.field(static=True)
    jacobi_damping: float = eqx.field(static=True)
    velocity_averaging: VelocityAveragingMode = eqx.field(static=True)
    enable_stress_output: bool = eqx.field(static=True)
    vertex_duplication_averaging: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        rest_positions: ArrayLike,
        elements: ArrayLike,
        material: XPBDTetrahedralMaterial,
        /,
        *,
        topology: XPBDTetTopologyKind = "conforming-tet",
        fixed_mask: ArrayLike | None = None,
        substeps: int = 4,
        solver_iterations: int = 4,
        max_color_partitions: int = 16,
        jacobi_damping: float = 0.85,
        velocity_averaging: VelocityAveragingMode = "none",
        enable_stress_output: bool = False,
        vertex_duplication_averaging: bool = False,
        plan_id: str | None = None,
    ) -> None:
        topo_kind = parse(topology, XPBDTetTopologyKind, "topology")
        vel_avg = parse(velocity_averaging, VelocityAveragingMode, "velocity_averaging")
        coords = _validate_positions_host(rest_positions, "rest_positions")
        vertex_count = coords.shape[0]
        arity = 4 if topo_kind == "conforming-tet" else 8
        raw_elems = np.asarray(elements)
        if (
            raw_elems.ndim != 2
            or raw_elems.shape[1:] != (arity,)
            or raw_elems.shape[0] < 1
        ):
            raise ValueError(
                f"elements for topology={topo_kind!r} must have shape (count, {arity})."
            )
        if np.issubdtype(raw_elems.dtype, np.bool_) or not np.issubdtype(
            raw_elems.dtype, np.integer
        ):
            raise TypeError("elements must contain integer vertex indices.")
        elem_arr = np.asarray(raw_elems, dtype=np.int32)
        if np.any(elem_arr < 0) or np.any(elem_arr >= vertex_count):
            raise ValueError("elements contain out-of-range vertex indices.")
        if np.any(np.diff(np.sort(elem_arr, axis=1), axis=1) == 0):
            raise ValueError("elements cannot repeat vertices within one cell.")

        fixed = _validate_fixed_mask_host(fixed_mask, vertex_count)
        n_sub = _validate_positive_int(substeps, "substeps", minimum=1)
        n_iter = _validate_positive_int(solver_iterations, "solver_iterations", minimum=1)
        max_colors = _validate_positive_int(
            max_color_partitions, "max_color_partitions", minimum=0
        )
        j_damp = float(jacobi_damping)
        if not isfinite(j_damp) or not (0.0 < j_damp <= 1.0):
            raise ValueError("jacobi_damping must lie in (0, 1].")
        if not isinstance(enable_stress_output, bool):
            raise TypeError("enable_stress_output must be a bool.")
        if not isinstance(vertex_duplication_averaging, bool):
            raise TypeError("vertex_duplication_averaging must be a bool.")

        dtype = material.young_modulus.dtype
        generated = canonical_fingerprint(
            {
                "kind": "xpbd-tetrahedral-plan",
                "capability": XPBD_TETRAHEDRAL_CAPABILITY_ID,
                "topology": topo_kind,
                "rest_positions": array_tree_fingerprint(coords),
                "elements": array_tree_fingerprint(elem_arr),
                "material": material.material_id,
                "fixed_mask": array_tree_fingerprint(fixed),
                "substeps": n_sub,
                "solver_iterations": n_iter,
                "max_color_partitions": max_colors,
                "jacobi_damping": j_damp.hex(),
                "velocity_averaging": vel_avg,
                "enable_stress_output": enable_stress_output,
                "vertex_duplication_averaging": vertex_duplication_averaging,
            }
        )
        resolved = generated if plan_id is None else str(plan_id)
        if not resolved:
            raise ValueError("plan_id must be nonempty or None.")

        self.rest_positions = jnp.asarray(coords, dtype=dtype)
        self.elements = jnp.asarray(elem_arr, dtype=jnp.int32)
        self.material = material
        self.fixed_mask = jnp.asarray(fixed, dtype=jnp.bool_)
        self.topology = topo_kind
        self.substeps = n_sub
        self.solver_iterations = n_iter
        self.max_color_partitions = max_colors
        self.jacobi_damping = j_damp
        self.velocity_averaging = vel_avg
        self.enable_stress_output = enable_stress_output
        self.vertex_duplication_averaging = vertex_duplication_averaging
        self.plan_id = resolved

    def prepare(self) -> PreparedXPBDTetrahedral:
        """Prepare rest geometry, graph-colored partitions, and voxel subdivisions."""
        return PreparedXPBDTetrahedral(self)


def _solve_2x2_spd(
    a00: Array,
    a01: Array,
    a11: Array,
    b0: Array,
    b1: Array,
    /,
) -> tuple[Array, Array]:
    """Solve symmetric 2x2 linear system via ``phydrax.linalg.solve_small_linear``."""
    mat = jnp.stack(
        (jnp.stack((a00, a01), axis=-1), jnp.stack((a01, a11), axis=-1)), axis=-2
    )
    rhs = jnp.stack((b0, b1), axis=-1)
    solved = solve_small_linear(_SOLVE2, mat, rhs)
    zero = jnp.zeros_like(b0)
    x0 = jnp.where(solved.successful, solved.value[0], zero)
    x1 = jnp.where(solved.successful, solved.value[1], zero)
    return x0, x1


def _tet_gradients_from_dCdF(dCdF: Array, qinv: Array, /) -> Array:
    """Map ``dC/dF (3, 3)`` to nodal gradients ``(4, 3)`` via ``dC/dF @ Q^{-T}``."""
    cols = dCdF @ qinv.T
    g1 = cols[:, 0]
    g2 = cols[:, 1]
    g3 = cols[:, 2]
    g0 = -(g1 + g2 + g3)
    return jnp.stack((g0, g1, g2, g3), axis=0)


def _tet_grad_matrix(qinv: Array, /) -> Array:
    """Build ``G (4, 3)`` mapping nodal values ``p (4, 3)`` to ``F = p.T @ G``."""
    g0 = -(qinv[0] + qinv[1] + qinv[2])
    return jnp.concatenate((g0[None, :], qinv), axis=0)


def _solve_single_tet_arap_xpbd(
    p_tet: Array,
    v_tet: Array,
    w_tet: Array,
    qinv: Array,
    rest_volume: Array,
    lambda_prev: Array,
    dt: Array,
    young: Array,
    nu: Array,
    rayleigh: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Exact coupled 2x2 XPBD co-rotational ARAP projection on one tetrahedron."""
    dtype = p_tet.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    dt2 = dt * dt
    inv_dt = one / dt
    mu = young / (two * (one + nu))

    ds = jnp.stack(
        (p_tet[1] - p_tet[0], p_tet[2] - p_tet[0], p_tet[3] - p_tet[0]), axis=1
    )
    deformation = ds @ qinv
    cof = cofactor3x3(deformation)
    det_f = jnp.sum(deformation[:, 0] * cof[:, 0])
    grad_h = _tet_gradients_from_dCdF(cof, qinv)

    gamma = rayleigh * inv_dt
    damp_scale = one + gamma

    rotation = signed_polar_rotation3(deformation).value
    diff = deformation - rotation
    c_d = safe_norm(diff.reshape((-1,)), axis=-1)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    active_d = c_d > eps
    safe_cd = switch_where(
        "xpbd_tet.arap_nonzero_strain",
        active_d,
        c_d,
        one,
        indicator=c_d - eps,
    )
    dCd_dF = jnp.where(active_d, diff / safe_cd, jnp.zeros_like(diff))
    grad_d = _tet_gradients_from_dCdF(dCd_dF, qinv)
    alpha_d = one / (two * mu * rest_volume * dt2)

    has_vol = nu > zero
    safe_nu = jnp.where(has_vol, nu, jnp.asarray(0.25, dtype=dtype))
    # Exact volumetric compliance: vanishes smoothly at nu == 0.5!
    alpha_h = ((one + safe_nu) * (one - two * safe_nu)) / (
        young * safe_nu * rest_volume * dt2
    )
    c_h = det_f - one

    a_dd = jnp.sum(w_tet * jnp.sum(grad_d * grad_d, axis=-1))
    a_hh = jnp.sum(w_tet * jnp.sum(grad_h * grad_h, axis=-1))
    a_dh = jnp.sum(w_tet * jnp.sum(grad_d * grad_h, axis=-1))
    cdot_d = jnp.sum(grad_d * v_tet)
    cdot_h = jnp.sum(grad_h * v_tet)

    rhs_d = -(c_d + alpha_d * lambda_prev[0] + rayleigh * cdot_d)
    rhs_h = -(c_h + alpha_h * lambda_prev[1] + rayleigh * cdot_h)

    dl_d_2, dl_h_2 = _solve_2x2_spd(
        damp_scale * a_dd + alpha_d,
        damp_scale * a_dh,
        damp_scale * a_hh + alpha_h,
        rhs_d,
        rhs_h,
    )
    denom_1 = damp_scale * a_dd + alpha_d
    safe_denom_1 = domain_guard(denom_1 > zero, denom_1, one)
    dl_d_1 = jnp.where(denom_1 > zero, rhs_d / safe_denom_1, zero)

    dl_d = jnp.where(has_vol, dl_d_2, dl_d_1)
    dl_h = jnp.where(has_vol, dl_h_2, zero)

    delta_p = w_tet[:, None] * (dl_d * grad_d + dl_h * grad_h)
    new_lambda = jnp.stack((lambda_prev[0] + dl_d, lambda_prev[1] + dl_h), axis=0)
    residual = jnp.maximum(
        jnp.abs(c_d + alpha_d * new_lambda[0]),
        jnp.where(has_vol, jnp.abs(c_h + alpha_h * new_lambda[1]), zero),
    )
    return delta_p, new_lambda, residual


def _solve_single_tet_neo_hookean_primal_dual(
    p_tet: Array,
    v_tet: Array,
    w_tet: Array,
    qinv: Array,
    rest_volume: Array,
    lambda_prev: Array,
    tau_prev: Array,
    dt: Array,
    young: Array,
    nu: Array,
    rayleigh: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Primal-dual Stable Neo-Hookean XPBD projection preserving exact rest & stiffness.

    Solves the coupled primal impulse-stress equation
    ``tau = -mu * V * dt^2 * F + lam_H * cof(F)`` together with the hydrostatic
    compliance equation ``(det(F) - gamma_rest) + alpha_H * lam_H = 0`` via a
    strictly SPD ``3x3`` Schur elimination smooth through ``det(F) <= 0`` and
    ``nu == 0.5``. Tracking ``tau_prev`` guarantees exact primal consistency
    ``M (x - x_pred) = sum_e G_e tau_e^T`` with zero rest-stress drift.
    """
    dtype = p_tet.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    one_half = jnp.asarray(1.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    dt2 = dt * dt
    inv_dt = one / dt
    mu = young / (two * (one + nu))
    c_dev = mu * rest_volume * dt2

    g_mat = _tet_grad_matrix(qinv)
    deformation = p_tet.T @ g_mat
    f_dot = v_tet.T @ g_mat
    cof = cofactor3x3(deformation)
    det_f = jnp.sum(deformation[:, 0] * cof[:, 0])

    # Smooth, zero-torque, rigid-rotation-invariant Green-Lagrange Rayleigh damping.
    e_dot = half * (deformation.T @ f_dot + f_dot.T @ deformation)
    f_norm_sq = jnp.sum(deformation * deformation)
    smooth_scale = jnp.sqrt(one + jnp.square(f_norm_sq / three)) / jnp.sqrt(two)
    tau_damp = -two * c_dev * rayleigh * (deformation @ e_dot) / smooth_scale

    gamma_rest = two * (one - nu)
    c_h = det_f - gamma_rest
    alpha_h = (one - two * nu) / c_dev
    lam_h = lambda_prev[1]
    r_tau = -tau_prev - c_dev * deformation + lam_h * cof + tau_damp
    cdot_h = jnp.sum(cof * f_dot)
    r_h = -(c_h + alpha_h * lam_h + rayleigh * cdot_h)

    m_g = g_mat.T @ (w_tet[:, None] * g_mat)
    eye3 = jnp.eye(3, dtype=dtype)
    a_mat = eye3 + c_dev * (one_half + two * rayleigh * inv_dt) * m_g
    rhs_mat = jnp.concatenate((cof.T, r_tau.T), axis=1)
    solved = solve_small_linear(_SOLVE3, a_mat, rhs_mat)
    sol_val = jnp.where(solved.successful, solved.value, jnp.zeros_like(rhs_mat))
    x_cof = sol_val[:, :3].T
    x_r = sol_val[:, 3:].T

    damp_h = one + rayleigh * inv_dt
    denom_h = damp_h * jnp.sum(cof * (x_cof @ m_g)) + alpha_h
    active_h = denom_h > zero
    safe_denom_h = domain_guard(active_h, denom_h, one)
    dl_h = jnp.where(
        active_h,
        (r_h - damp_h * jnp.sum(cof * (x_r @ m_g))) / safe_denom_h,
        zero,
    )
    dtau = x_r + dl_h * x_cof
    delta_p = w_tet[:, None] * (g_mat @ dtau.T)

    new_tau = tau_prev + dtau
    new_lam_h = lam_h + dl_h
    f_new = deformation + dtau @ m_g
    c_d_new = safe_norm(f_new.reshape((-1,)), axis=-1)
    new_lam_d = -c_dev * c_d_new
    new_lambda = jnp.stack((new_lam_d, new_lam_h), axis=0)

    cof_new = cofactor3x3(f_new)
    det_new = jnp.sum(f_new[:, 0] * cof_new[:, 0])
    primal_res = safe_norm(
        (new_tau + c_dev * f_new - new_lam_h * cof_new).reshape((-1,)), axis=-1
    ) / domain_guard(c_dev > zero, c_dev, one)
    dual_res = jnp.abs((det_new - gamma_rest) + alpha_h * new_lam_h)
    residual = jnp.maximum(primal_res, dual_res)
    return delta_p, new_lambda, new_tau, residual


def _solve_single_tet_xpbd(
    p_tet: Array,
    v_tet: Array,
    w_tet: Array,
    qinv: Array,
    rest_volume: Array,
    lambda_prev: Array,
    tau_prev: Array,
    dt: Array,
    young: Array,
    nu: Array,
    rayleigh: Array,
    constitutive: XPBDTetConstitutiveKind,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Dispatch single-tetrahedron XPBD projection by constitutive law."""
    match constitutive:
        case "co-rotational-arap":
            dp, new_lam, res = _solve_single_tet_arap_xpbd(
                p_tet,
                v_tet,
                w_tet,
                qinv,
                rest_volume,
                lambda_prev,
                dt,
                young,
                nu,
                rayleigh,
            )
            return dp, new_lam, tau_prev, res
        case "neo-hookean":
            return _solve_single_tet_neo_hookean_primal_dual(
                p_tet,
                v_tet,
                w_tet,
                qinv,
                rest_volume,
                lambda_prev,
                tau_prev,
                dt,
                young,
                nu,
                rayleigh,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _solve_one_hex_voxel(
    p_hex: Array,
    v_hex: Array,
    w_hex: Array,
    local_tets: Array,
    qinv_sub: Array,
    vol_sub: Array,
    lam_sub: Array,
    tau_sub: Array,
    dt: Array,
    young: Array,
    nu: Array,
    rayleigh: Array,
    constitutive: XPBDTetConstitutiveKind,
    subtet_count: int,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Register-local sequential projection of all 5 or 6 subtets inside one hex."""
    inv_dt = jnp.asarray(1.0, dtype=p_hex.dtype) / dt
    p_cur = p_hex
    v_cur = v_hex
    new_lams: list[Array] = []
    new_taus: list[Array] = []
    max_res = jnp.asarray(0.0, dtype=p_hex.dtype)
    for s_idx in range(subtet_count):
        inds = local_tets[s_idx]
        dp, lam_new, tau_new, res = _solve_single_tet_xpbd(
            p_cur[inds],
            v_cur[inds],
            w_hex[inds],
            qinv_sub[s_idx],
            vol_sub[s_idx],
            lam_sub[s_idx],
            tau_sub[s_idx],
            dt,
            young,
            nu,
            rayleigh,
            constitutive,
        )
        p_cur = p_cur.at[inds].add(dp)
        v_cur = v_cur.at[inds].add(dp * inv_dt)
        new_lams.append(lam_new)
        new_taus.append(tau_new)
        max_res = jnp.maximum(max_res, res)
    return (
        p_cur - p_hex,
        jnp.stack(new_lams, axis=0),
        jnp.stack(new_taus, axis=0),
        max_res,
        v_cur - v_hex,
    )


def _evaluate_tet_energy_and_det(
    positions: Array,
    tetrahedra: Array,
    qinv: Array,
    rest_volume: Array,
    young: Array,
    nu: Array,
    constitutive: XPBDTetConstitutiveKind,
    /,
) -> tuple[Array, Array, Array]:
    """Compute total elastic potential energy, min det(F), and inverted count."""
    dtype = positions.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    mu = young / (two * (one + nu))

    def per_tet(tet: Array, qi: Array, vol: Array) -> tuple[Array, Array]:
        p = positions[tet]
        ds = jnp.stack((p[1] - p[0], p[2] - p[0], p[3] - p[0]), axis=1)
        deformation = ds @ qi
        cof = cofactor3x3(deformation)
        det_f = jnp.sum(deformation[:, 0] * cof[:, 0])
        incomp = (one - two * nu) <= jnp.asarray(1.0e-12, dtype=dtype)
        safe_one_minus_2nu = jnp.where(incomp, one, one - two * nu)
        lam = jnp.where(incomp, zero, young * nu / ((one + nu) * safe_one_minus_2nu))
        match constitutive:
            case "co-rotational-arap":
                rot = signed_polar_rotation3(deformation).value
                diff = deformation - rot
                e_d = mu * jnp.sum(diff * diff)
                e_h = half * lam * (det_f - one) ** 2
                return vol * (e_d + e_h), det_f
            case "neo-hookean":
                lam_eff = jnp.where(incomp, zero, mu / safe_one_minus_2nu)
                gamma_rest = two * (one - nu)
                e_d = (
                    half
                    * mu
                    * (jnp.sum(deformation * deformation) - jnp.asarray(3.0, dtype=dtype))
                )
                e_h = half * lam_eff * (det_f - gamma_rest) ** 2
                e_zero = half * lam_eff * (one - gamma_rest) ** 2
                return vol * jnp.maximum(e_d + e_h - e_zero, zero), det_f
            case _ as unreachable:
                assert_never(unreachable)

    energies, dets = jax.vmap(per_tet)(tetrahedra, qinv, rest_volume)
    inverted = jnp.sum(dets <= zero, dtype=jnp.int32)
    return jnp.sum(energies), jnp.min(dets), inverted


def _linear_blend_velocity_averaging(
    v_post: Array,
    v_pred: Array,
    solver_iterations: int,
    /,
) -> Array:
    """Apply LinearBlendVelocityAveraging when post-solve speed exceeds predicted speed."""
    dtype = v_post.dtype
    scale = jnp.asarray(min(0.9, 2.0 / sqrt(max(solver_iterations, 1))), dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    v_pred_sq = jnp.sum(v_pred * v_pred, axis=-1)
    v_post_sq = jnp.sum(v_post * v_post, axis=-1)
    attenuate = v_pred_sq < v_post_sq
    blended = scale * v_post + (one - scale) * v_pred
    return switch_where(
        "xpbd_tet.velocity_averaging_gate",
        attenuate[:, None],
        blended,
        v_post,
        indicator=v_post_sq - v_pred_sq,
    )


def _build_xpbd_evidence(
    capability_id: str,
    model_id: str,
    substeps: int,
    solver_iterations: int,
    max_residual: Array,
    min_det: Array,
    inverted_count: Array,
    kinetic_energy: Array,
    potential_energy: Array,
    positions: Array,
    velocities: Array,
    /,
) -> XPBDDeformableEvidence:
    dtype = positions.dtype
    finite = (
        jnp.all(jnp.isfinite(positions))
        & jnp.all(jnp.isfinite(velocities))
        & jnp.isfinite(max_residual)
        & jnp.isfinite(min_det)
        & jnp.isfinite(kinetic_energy)
        & jnp.isfinite(potential_energy)
    )
    det_watch = evaluate_regime_watch(_MIN_DET_WATCH, min_det)
    res_watch = evaluate_regime_watch(_MAX_RESIDUAL_WATCH, max_residual)
    reasons = reason_bits_where(
        inverted_count == jnp.asarray(0, dtype=jnp.int32),
        int(XPBDAdmissibilityReason.INVERTED_ELEMENT),
    ) | reason_bits_where(
        res_watch.within_regime,
        int(XPBDAdmissibilityReason.CONSTRAINT_RESIDUAL_EXCESS),
    )
    margin = jnp.where(
        finite,
        jnp.minimum(min_det, res_watch.margin),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    admissibility = AdmissibilityHeader(
        margin,
        reasons,
        model_id,
        f"{model_id}:xpbd-step-admissibility",
    )
    report = ValidityReport(
        model_id,
        (det_watch, res_watch),
        admissibility,
        declared_assumptions=(
            "Compliance-regularized substepped XPBD time integration.",
            "Lumped nodal mass and constant-strain simplicial elements.",
        ),
        neglected_terms=(
            "Global implicit Newmark-beta monolithic tangent assembly.",
            "Second-order temporal accuracy beyond substepped backward Euler.",
        ),
    )
    return XPBDDeformableEvidence(
        capability_id=capability_id,
        substeps=substeps,
        solver_iterations=solver_iterations,
        max_constraint_residual=max_residual,
        min_determinant=min_det,
        inverted_element_count=inverted_count,
        kinetic_energy=kinetic_energy,
        elastic_potential_energy=potential_energy,
        finite=finite,
        admissibility=admissibility,
        validity_report=report,
    )


def _prepare_tet_topology_host(
    plan: XPBDTetrahedralPlan,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
]:
    coords = np.asarray(plan.rest_positions, dtype=np.float64)
    elems = np.asarray(plan.elements, dtype=np.int32)
    vertex_count = coords.shape[0]
    match plan.topology:
        case "conforming-tet":
            tets, qinv, vols = _build_tet_rest_geometry_host(
                coords, elems, allow_flip=False
            )
            eff_max = (
                0 if plan.vertex_duplication_averaging else plan.max_color_partitions
            )
            parts, ov, ov_counts = _greedy_element_color_partitions(
                tets, vertex_count, eff_max
            )
            nodal_vol = np.zeros((vertex_count,), dtype=np.float64)
            np.add.at(nodal_vol, tets.reshape((-1,)), np.repeat(vols / 4.0, 4))
            if np.any(nodal_vol <= 0.0):
                raise ValueError(
                    "Every tetrahedral mesh vertex must belong to at least one tet."
                )
            empty_hex = np.zeros((0, 8), dtype=np.int32)
            empty_sub_l = np.zeros((0, 1, 4), dtype=np.int32)
            empty_sub_q = np.zeros((0, 1, 3, 3), dtype=np.float64)
            empty_sub_v = np.zeros((0, 1), dtype=np.float64)
            empty_idx = np.zeros((0,), dtype=np.int32)
            return (
                tets,
                qinv,
                vols,
                nodal_vol,
                parts,
                ov,
                ov_counts,
                empty_hex,
                empty_sub_l,
                empty_sub_q,
                empty_sub_v,
                empty_idx,
                (),
                empty_idx,
                np.zeros((vertex_count,), dtype=np.float64),
            )
        case "voxel-hex-5tet" | "voxel-hex-6tet":
            hex_count = elems.shape[0]
            sub_count = 5 if plan.topology == "voxel-hex-5tet" else 6
            parities = (
                _infer_hex_checkerboard_parity(elems)
                if sub_count == 5
                else np.zeros((hex_count,), dtype=np.bool_)
            )
            sub_local = np.empty((hex_count, sub_count, 4), dtype=np.int32)
            all_tets = np.empty((hex_count * sub_count, 4), dtype=np.int32)
            for h_idx in range(hex_count):
                template = (
                    _TETS_6_PER_HEX
                    if sub_count == 6
                    else (
                        _TETS_5_PER_HEX_ODD
                        if bool(parities[h_idx])
                        else _TETS_5_PER_HEX_EVEN
                    )
                )
                corners = elems[h_idx]
                for s_idx, loc in enumerate(template):
                    sub_local[h_idx, s_idx] = loc
                    all_tets[h_idx * sub_count + s_idx] = corners[list(loc)]
            tets, qinv, vols = _build_tet_rest_geometry_host(
                coords, all_tets, allow_flip=True
            )
            for h_idx in range(hex_count):
                corners = elems[h_idx]
                for s_idx in range(sub_count):
                    g_tet = tets[h_idx * sub_count + s_idx]
                    sub_local[h_idx, s_idx] = [
                        int(np.flatnonzero(corners == v)[0]) for v in g_tet.tolist()
                    ]
            sub_qinv = qinv.reshape((hex_count, sub_count, 3, 3))
            sub_vols = vols.reshape((hex_count, sub_count))
            nodal_vol = np.zeros((vertex_count,), dtype=np.float64)
            np.add.at(nodal_vol, tets.reshape((-1,)), np.repeat(vols / 4.0, 4))
            if np.any(nodal_vol <= 0.0):
                raise ValueError(
                    "Every voxel vertex must belong to at least one hexahedron."
                )
            eff_max = (
                0 if plan.vertex_duplication_averaging else plan.max_color_partitions
            )
            h_parts, h_ov, h_ov_counts = _greedy_element_color_partitions(
                elems, vertex_count, eff_max
            )
            return (
                tets,
                qinv,
                vols,
                nodal_vol,
                (),
                np.zeros((0,), dtype=np.int32),
                np.zeros((vertex_count,), dtype=np.float64),
                elems,
                sub_local,
                sub_qinv,
                sub_vols,
                np.arange(hex_count, dtype=np.int32),
                h_parts,
                h_ov,
                h_ov_counts,
            )
        case _ as unreachable:
            assert_never(unreachable)


@final
class PreparedXPBDTetrahedral(StrictModule, NonTrainableState):
    """Prepared substepped XPBD tetrahedral FEM solid."""

    plan: XPBDTetrahedralPlan
    rest_positions: Array
    tetrahedra: Array
    rest_shape_inverse: Array
    rest_volume: Array
    nodal_reference_volume: Array
    fixed_mask: Array
    color_partitions: tuple[Array, ...]
    overflow_elements: Array
    overflow_copy_counts: Array
    hexahedra: Array
    hex_subtet_local: Array
    hex_subtet_qinv: Array
    hex_subtet_volume: Array
    hex_color_partitions: tuple[Array, ...]
    hex_overflow_elements: Array
    hex_overflow_copy_counts: Array
    vertex_count: int = eqx.field(static=True)
    tet_count: int = eqx.field(static=True)
    hex_count: int = eqx.field(static=True)
    subtets_per_hex: int = eqx.field(static=True)
    color_partition_count: int = eqx.field(static=True)
    overflow_count: int = eqx.field(static=True)
    capability_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: XPBDTetrahedralPlan, /) -> None:
        (
            tets,
            qinv,
            vols,
            nodal_vol,
            parts,
            ov,
            ov_counts,
            hexes,
            sub_local,
            sub_qinv,
            sub_vols,
            _,
            h_parts,
            h_ov,
            h_ov_counts,
        ) = _prepare_tet_topology_host(plan)
        dtype = plan.rest_positions.dtype
        is_hex = plan.topology != "conforming-tet"
        color_count = len(h_parts) if is_hex else len(parts)
        ov_count = h_ov.shape[0] if is_hex else ov.shape[0]
        sub_per_hex = 0 if not is_hex else (5 if plan.topology == "voxel-hex-5tet" else 6)

        self.plan = plan
        self.rest_positions = plan.rest_positions
        self.tetrahedra = jnp.asarray(tets, dtype=jnp.int32)
        self.rest_shape_inverse = jnp.asarray(qinv, dtype=dtype)
        self.rest_volume = jnp.asarray(vols, dtype=dtype)
        self.nodal_reference_volume = jnp.asarray(nodal_vol, dtype=dtype)
        self.fixed_mask = plan.fixed_mask
        self.color_partitions = tuple(jnp.asarray(p, dtype=jnp.int32) for p in parts)
        self.overflow_elements = jnp.asarray(ov, dtype=jnp.int32)
        self.overflow_copy_counts = jnp.asarray(ov_counts, dtype=dtype)
        self.hexahedra = jnp.asarray(hexes, dtype=jnp.int32)
        self.hex_subtet_local = jnp.asarray(sub_local, dtype=jnp.int32)
        self.hex_subtet_qinv = jnp.asarray(sub_qinv, dtype=dtype)
        self.hex_subtet_volume = jnp.asarray(sub_vols, dtype=dtype)
        self.hex_color_partitions = tuple(
            jnp.asarray(p, dtype=jnp.int32) for p in h_parts
        )
        self.hex_overflow_elements = jnp.asarray(h_ov, dtype=jnp.int32)
        self.hex_overflow_copy_counts = jnp.asarray(h_ov_counts, dtype=dtype)
        self.vertex_count = plan.rest_positions.shape[0]
        self.tet_count = tets.shape[0]
        self.hex_count = hexes.shape[0]
        self.subtets_per_hex = sub_per_hex
        self.color_partition_count = color_count
        self.overflow_count = ov_count
        self.capability_id = XPBD_TETRAHEDRAL_CAPABILITY_ID
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-xpbd-tetrahedral",
                "capability": XPBD_TETRAHEDRAL_CAPABILITY_ID,
                "plan": plan.plan_id,
                "tetrahedra": array_tree_fingerprint(tets),
                "rest_volume": array_tree_fingerprint(vols),
            }
        )

    def nodal_masses(
        self, *, material: XPBDTetrahedralMaterial | None = None
    ) -> tuple[Array, Array]:
        """Return dynamic ``(nodal_mass, inverse_mass)`` for the given material."""
        mat = self.plan.material if material is None else material
        dtype = mat.density.dtype
        mass = mat.density * self.nodal_reference_volume.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        inv_mass = jnp.where(self.fixed_mask, zero, one / mass)
        return mass, inv_mass

    def initial_state(
        self,
        *,
        positions: ArrayLike | None = None,
        velocities: ArrayLike | None = None,
    ) -> XPBDTetrahedralState:
        """Create a canonical initial ``XPBDTetrahedralState``."""
        dtype = self.rest_positions.dtype
        pos = (
            self.rest_positions
            if positions is None
            else jnp.asarray(positions, dtype=dtype)
        )
        vel = (
            jnp.zeros_like(pos)
            if velocities is None
            else jnp.asarray(velocities, dtype=dtype)
        )
        if pos.shape != (self.vertex_count, 3) or vel.shape != (self.vertex_count, 3):
            raise ValueError(
                "positions and velocities must have shape (vertex_count, 3)."
            )
        vel = jnp.where(self.fixed_mask[:, None], jnp.asarray(0.0, dtype=dtype), vel)
        lams = jnp.zeros((self.tet_count, 2), dtype=dtype)
        stress = (
            self.evaluate_cauchy_stress(pos) if self.plan.enable_stress_output else None
        )
        return XPBDTetrahedralState(
            positions=pos,
            velocities=vel,
            multipliers=lams,
            stress=stress,
            step_index=jnp.asarray(0, dtype=jnp.int32),
        )

    def evaluate_cauchy_stress(
        self,
        positions: ArrayLike,
        /,
        *,
        material: XPBDTetrahedralMaterial | None = None,
        multipliers: ArrayLike | None = None,
        dt: ArrayLike | None = None,
    ) -> CauchyStressState:
        """Evaluate per-tetrahedron Cauchy stress tensor and von Mises invariant."""
        mat = self.plan.material if material is None else material
        pos = jnp.asarray(positions)
        dtype = jnp.result_type(pos.dtype, mat.young_modulus.dtype)
        pos = pos.astype(dtype)
        young = mat.young_modulus.astype(dtype)
        nu = mat.poisson_ratio.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        three = jnp.asarray(3.0, dtype=dtype)
        mu = young / (two * (one + nu))
        incomp = (one - two * nu) <= jnp.asarray(1.0e-12, dtype=dtype)
        safe_1m2nu = jnp.where(incomp, one, one - two * nu)
        lam_lame = jnp.where(incomp, zero, young * nu / ((one + nu) * safe_1m2nu))
        eye3 = jnp.eye(3, dtype=dtype)
        has_lam = multipliers is not None and dt is not None
        lams = (
            jnp.asarray(multipliers, dtype=dtype)
            if multipliers is not None
            else jnp.zeros((self.tet_count, 2), dtype=dtype)
        )
        dt_val = jnp.asarray(1.0 if dt is None else dt, dtype=dtype)
        dt2 = dt_val * dt_val

        def per_tet(
            tet: Array, qi: Array, vol: Array, lam_row: Array
        ) -> tuple[Array, Array, Array, Array]:
            p = pos[tet]
            ds = jnp.stack((p[1] - p[0], p[2] - p[0], p[3] - p[0]), axis=1)
            deformation = ds @ qi
            cof = cofactor3x3(deformation)
            det_f = jnp.sum(deformation[:, 0] * cof[:, 0])
            match mat.constitutive:
                case "co-rotational-arap":
                    rot = signed_polar_rotation3(deformation).value
                    stretch = 0.5 * (rot.T @ deformation + deformation.T @ rot) - eye3
                    tr_e = jnp.trace(stretch)
                    incomp_p_arap = -lam_row[1] / (vol * dt2) if has_lam else zero
                    p_hydro = jnp.where(incomp, incomp_p_arap, lam_lame * tr_e)
                    sigma_rot = two * mu * stretch + p_hydro * eye3
                    sigma = rot @ sigma_rot @ rot.T
                case "neo-hookean":
                    lam_eff = jnp.where(incomp, zero, mu / safe_1m2nu)
                    gamma_rest = two * (one - nu)
                    incomp_p_nh = -lam_row[1] / (vol * dt2) if has_lam else -mu
                    p_hydro = jnp.where(
                        incomp,
                        incomp_p_nh,
                        lam_eff * (det_f - gamma_rest),
                    )
                    pk1 = mu * deformation + p_hydro * cof
                    pos_j = det_f > jnp.asarray(1.0e-8, dtype=dtype)
                    safe_j = domain_guard(pos_j, det_f, one)
                    sigma = (pk1 @ deformation.T) / safe_j
                case _ as unreachable:
                    assert_never(unreachable)
            sigma = jnp.asarray(0.5, dtype=dtype) * (sigma + sigma.T)
            mean_stress = jnp.trace(sigma) / three
            dev = sigma - mean_stress * eye3
            vm = jnp.sqrt(jnp.asarray(1.5, dtype=dtype)) * safe_norm(
                dev.reshape((-1,)), axis=-1
            )
            return sigma, vm, -mean_stress, det_f

        stress, vm, pressure, dets = jax.vmap(per_tet)(
            self.tetrahedra,
            self.rest_shape_inverse.astype(dtype),
            self.rest_volume.astype(dtype),
            lams,
        )
        return CauchyStressState(
            stress=stress,
            von_mises=vm,
            hydrostatic_pressure=pressure,
            jacobian_determinant=dets,
        )

    def _solve_conforming_iteration(
        self,
        positions: Array,
        velocities: Array,
        inv_mass: Array,
        multipliers: Array,
        tau_prev: Array,
        dt: Array,
        young: Array,
        nu: Array,
        rayleigh: Array,
        constitutive: XPBDTetConstitutiveKind,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = positions.dtype
        inv_dt = jnp.asarray(1.0, dtype=dtype) / dt
        pos = positions
        vel = velocities
        lams = multipliers
        tau = tau_prev
        max_res = jnp.asarray(0.0, dtype=dtype)
        qinv_all = self.rest_shape_inverse.astype(dtype)
        vol_all = self.rest_volume.astype(dtype)

        for part in self.color_partitions:
            part_tets = self.tetrahedra[part]
            dp, lam_new, tau_new, res = jax.vmap(
                lambda tet, qi, vol, l_prev, t_prev: _solve_single_tet_xpbd(
                    pos[tet],
                    vel[tet],
                    inv_mass[tet],
                    qi,
                    vol,
                    l_prev,
                    t_prev,
                    dt,
                    young,
                    nu,
                    rayleigh,
                    constitutive,
                )
            )(part_tets, qinv_all[part], vol_all[part], lams[part], tau[part])
            pos = pos.at[part_tets].add(dp)
            vel = vel.at[part_tets].add(dp * inv_dt)
            lams = lams.at[part].set(lam_new)
            if constitutive == "neo-hookean":
                tau = tau.at[part].set(tau_new)
            max_res = jnp.maximum(max_res, jnp.max(res))

        if self.overflow_count > 0:
            ov = self.overflow_elements
            ov_tets = self.tetrahedra[ov]
            counts = self.overflow_copy_counts.astype(dtype)
            active = counts > jnp.asarray(0.0, dtype=dtype)
            safe_counts = domain_guard(active, counts, jnp.ones_like(counts))
            w_split = safe_counts * inv_mass
            dp_ov, lam_ov, tau_ov, res_ov = jax.vmap(
                lambda tet, qi, vol, l_prev, t_prev: _solve_single_tet_xpbd(
                    pos[tet],
                    vel[tet],
                    w_split[tet],
                    qi,
                    vol,
                    l_prev,
                    t_prev,
                    dt,
                    young,
                    nu,
                    rayleigh,
                    constitutive,
                )
            )(ov_tets, qinv_all[ov], vol_all[ov], lams[ov], tau[ov])
            accum = jnp.zeros_like(pos).at[ov_tets].add(dp_ov)
            omega = jnp.asarray(self.plan.jacobi_damping, dtype=dtype)
            avg_dp = jnp.where(
                active[:, None],
                (omega / safe_counts[:, None]) * accum,
                jnp.zeros_like(accum),
            )
            pos = pos + avg_dp
            vel = vel + avg_dp * inv_dt
            lams = lams.at[ov].set(lams[ov] + omega * (lam_ov - lams[ov]))
            if constitutive == "neo-hookean":
                tau = tau.at[ov].set(tau[ov] + omega * (tau_ov - tau[ov]))
            max_res = jnp.maximum(max_res, jnp.max(res_ov))
        return pos, vel, lams, tau, max_res

    def _solve_hex_iteration(
        self,
        positions: Array,
        velocities: Array,
        inv_mass: Array,
        multipliers: Array,
        tau_prev: Array,
        dt: Array,
        young: Array,
        nu: Array,
        rayleigh: Array,
        constitutive: XPBDTetConstitutiveKind,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = positions.dtype
        inv_dt = jnp.asarray(1.0, dtype=dtype) / dt
        pos = positions
        vel = velocities
        sub_count = self.subtets_per_hex
        lams_hex = multipliers.reshape((self.hex_count, sub_count, 2))
        tau_hex = tau_prev.reshape((self.hex_count, sub_count, 3, 3))
        qinv_hex = self.hex_subtet_qinv.astype(dtype)
        vol_hex = self.hex_subtet_volume.astype(dtype)
        max_res = jnp.asarray(0.0, dtype=dtype)

        for part in self.hex_color_partitions:
            part_hex = self.hexahedra[part]
            dp_hex, lam_new, tau_new, res, dv_hex = jax.vmap(
                lambda h_verts, loc, qi, vol, l_prev, t_prev: _solve_one_hex_voxel(
                    pos[h_verts],
                    vel[h_verts],
                    inv_mass[h_verts],
                    loc,
                    qi,
                    vol,
                    l_prev,
                    t_prev,
                    dt,
                    young,
                    nu,
                    rayleigh,
                    constitutive,
                    sub_count,
                )
            )(
                part_hex,
                self.hex_subtet_local[part],
                qinv_hex[part],
                vol_hex[part],
                lams_hex[part],
                tau_hex[part],
            )
            pos = pos.at[part_hex].add(dp_hex)
            vel = vel.at[part_hex].add(dv_hex)
            lams_hex = lams_hex.at[part].set(lam_new)
            if constitutive == "neo-hookean":
                tau_hex = tau_hex.at[part].set(tau_new)
            max_res = jnp.maximum(max_res, jnp.max(res))

        if self.overflow_count > 0:
            ov = self.hex_overflow_elements
            ov_hex = self.hexahedra[ov]
            counts = self.hex_overflow_copy_counts.astype(dtype)
            active = counts > jnp.asarray(0.0, dtype=dtype)
            safe_counts = domain_guard(active, counts, jnp.ones_like(counts))
            w_split = safe_counts * inv_mass
            dp_ov, lam_ov, tau_ov, res_ov, _ = jax.vmap(
                lambda h_verts, loc, qi, vol, l_prev, t_prev: _solve_one_hex_voxel(
                    pos[h_verts],
                    vel[h_verts],
                    w_split[h_verts],
                    loc,
                    qi,
                    vol,
                    l_prev,
                    t_prev,
                    dt,
                    young,
                    nu,
                    rayleigh,
                    constitutive,
                    sub_count,
                )
            )(
                ov_hex,
                self.hex_subtet_local[ov],
                qinv_hex[ov],
                vol_hex[ov],
                lams_hex[ov],
                tau_hex[ov],
            )
            accum = jnp.zeros_like(pos).at[ov_hex].add(dp_ov)
            omega = jnp.asarray(self.plan.jacobi_damping, dtype=dtype)
            avg_dp = jnp.where(
                active[:, None],
                (omega / safe_counts[:, None]) * accum,
                jnp.zeros_like(accum),
            )
            pos = pos + avg_dp
            vel = vel + avg_dp * inv_dt
            lams_hex = lams_hex.at[ov].set(lams_hex[ov] + omega * (lam_ov - lams_hex[ov]))
            if constitutive == "neo-hookean":
                tau_hex = tau_hex.at[ov].set(tau_hex[ov] + omega * (tau_ov - tau_hex[ov]))
            max_res = jnp.maximum(max_res, jnp.max(res_ov))
        return (
            pos,
            vel,
            lams_hex.reshape((self.tet_count, 2)),
            tau_hex.reshape((self.tet_count, 3, 3)),
            max_res,
        )

    def _substep(
        self,
        positions: Array,
        velocities: Array,
        dt_sub: Array,
        ext_accel: Array,
        ext_forces: Array,
        mat: XPBDTetrahedralMaterial,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        dtype = positions.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        _, inv_mass = self.nodal_masses(material=mat)
        inv_mass = inv_mass.astype(dtype)
        young = mat.young_modulus.astype(dtype)
        nu = mat.poisson_ratio.astype(dtype)
        rayleigh = mat.rayleigh_damping.astype(dtype)
        lin_damp = mat.linear_damping.astype(dtype)
        mobile = (~self.fixed_mask)[:, None]

        accel = ext_accel + inv_mass[:, None] * ext_forces
        damp_factor = jnp.maximum(one - lin_damp * dt_sub, zero)
        vel_pred = jnp.where(mobile, velocities * damp_factor + dt_sub * accel, zero)
        pos_pred = positions + dt_sub * vel_pred
        lams_init = jnp.zeros((self.tet_count, 2), dtype=dtype)
        tau_init = jnp.zeros((self.tet_count, 3, 3), dtype=dtype)

        def iter_body(
            _: Array, carry: tuple[Array, Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array, Array]:
            p_c, v_c, l_c, t_c, _ = carry
            if self.plan.topology == "conforming-tet":
                return self._solve_conforming_iteration(
                    p_c,
                    v_c,
                    inv_mass,
                    l_c,
                    t_c,
                    dt_sub,
                    young,
                    nu,
                    rayleigh,
                    mat.constitutive,
                )
            return self._solve_hex_iteration(
                p_c,
                v_c,
                inv_mass,
                l_c,
                t_c,
                dt_sub,
                young,
                nu,
                rayleigh,
                mat.constitutive,
            )

        pos_new, _, lams_final, _, max_res = jax.lax.fori_loop(
            0,
            self.plan.solver_iterations,
            iter_body,
            (pos_pred, vel_pred, lams_init, tau_init, zero),
        )
        pos_new = jnp.where(mobile, pos_new, positions)
        v_pos = jnp.where(mobile, (pos_new - positions) / dt_sub, zero)
        match self.plan.velocity_averaging:
            case "none":
                vel_new = v_pos
            case "linear-blend":
                vel_new = jnp.where(
                    mobile,
                    _linear_blend_velocity_averaging(
                        v_pos, vel_pred, self.plan.solver_iterations
                    ),
                    zero,
                )
            case _ as unreachable:
                assert_never(unreachable)
        return pos_new, vel_new, lams_final, max_res

    @checked
    def step(
        self,
        state: XPBDTetrahedralState,
        dt: ArrayLike,
        /,
        *,
        external_acceleration: ArrayLike | None = None,
        external_forces: ArrayLike | None = None,
        material: XPBDTetrahedralMaterial | None = None,
        compute_stress: bool | None = None,
        checkpoint_mode: CheckpointedScanMode = "full",
        block_size: int | None = None,
    ) -> tuple[XPBDTetrahedralState, XPBDDeformableEvidence]:
        """Advance one frame by ``plan.substeps`` substepped XPBD steps."""
        mat = self.plan.material if material is None else material
        dt_arr = _scalar_real(dt, "dt")
        dtype = jnp.result_type(
            state.positions.dtype, dt_arr.dtype, mat.young_modulus.dtype
        )
        dt_arr = _validate_admissible(
            dt_arr.astype(dtype),
            dt_arr <= jnp.asarray(0.0, dtype=dt_arr.dtype),
            "dt must be strictly positive.",
        )
        pos0 = state.positions.astype(dtype)
        vel0 = state.velocities.astype(dtype)
        if pos0.shape != (self.vertex_count, 3) or vel0.shape != (self.vertex_count, 3):
            raise ValueError("State positions and velocities do not match vertex_count.")
        ext_accel = (
            jnp.zeros((self.vertex_count, 3), dtype=dtype)
            if external_acceleration is None
            else jnp.broadcast_to(
                jnp.asarray(external_acceleration, dtype=dtype), (self.vertex_count, 3)
            )
        )
        ext_forces = (
            jnp.zeros((self.vertex_count, 3), dtype=dtype)
            if external_forces is None
            else jnp.asarray(external_forces, dtype=dtype)
        )
        if ext_forces.shape != (self.vertex_count, 3):
            raise ValueError("external_forces must have shape (vertex_count, 3).")

        dt_sub = dt_arr / jnp.asarray(self.plan.substeps, dtype=dtype)
        xs = jnp.arange(self.plan.substeps, dtype=jnp.int32)

        def substep_body(
            carry: tuple[Array, Array], _: Array
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            p_c, v_c = carry
            p_n, v_n, lams, res = self._substep(
                p_c, v_c, dt_sub, ext_accel, ext_forces, mat
            )
            return (p_n, v_n), (lams, res)

        (pos_final, vel_final), (lams_hist, res_hist) = checkpointed_scan(
            substep_body,
            (pos0, vel0),
            xs,
            length=self.plan.substeps,
            mode=checkpoint_mode,
            block_size=block_size,
        )
        lams_last = lams_hist[-1]
        max_res = jnp.max(res_hist)
        masses, _ = self.nodal_masses(material=mat)
        kinetic = jnp.asarray(0.5, dtype=dtype) * jnp.sum(
            masses.astype(dtype) * jnp.sum(vel_final * vel_final, axis=-1)
        )
        potential, min_det, inverted = _evaluate_tet_energy_and_det(
            pos_final,
            self.tetrahedra,
            self.rest_shape_inverse.astype(dtype),
            self.rest_volume.astype(dtype),
            mat.young_modulus.astype(dtype),
            mat.poisson_ratio.astype(dtype),
            mat.constitutive,
        )
        want_stress = (
            self.plan.enable_stress_output if compute_stress is None else compute_stress
        )
        stress = (
            self.evaluate_cauchy_stress(
                pos_final, material=mat, multipliers=lams_last, dt=dt_sub
            )
            if want_stress
            else None
        )
        next_state = XPBDTetrahedralState(
            positions=pos_final,
            velocities=vel_final,
            multipliers=lams_last,
            stress=stress,
            step_index=state.step_index + jnp.asarray(1, dtype=jnp.int32),
        )
        evidence = _build_xpbd_evidence(
            self.capability_id,
            self.prepared_id,
            self.plan.substeps,
            self.plan.solver_iterations,
            max_res,
            min_det,
            inverted,
            kinetic,
            potential,
            pos_final,
            vel_final,
        )
        return next_state, evidence

    @checked
    def rollout(
        self,
        initial_state: XPBDTetrahedralState,
        dt: ArrayLike,
        step_count: int,
        /,
        *,
        external_acceleration: ArrayLike | None = None,
        external_forces: ArrayLike | None = None,
        material: XPBDTetrahedralMaterial | None = None,
        checkpoint_mode: CheckpointedScanMode = "full",
        block_size: int | None = None,
    ) -> tuple[XPBDTetrahedralState, XPBDDeformableEvidence]:
        """Execute a ``checkpointed_scan`` rollout of ``step_count`` frames."""
        count = _validate_positive_int(step_count, "step_count", minimum=1)
        xs = jnp.arange(count, dtype=jnp.int32)

        def step_body(
            carry: XPBDTetrahedralState, _: Array
        ) -> tuple[XPBDTetrahedralState, XPBDDeformableEvidence]:
            return self.step(
                carry,
                dt,
                external_acceleration=external_acceleration,
                external_forces=external_forces,
                material=material,
            )

        return checkpointed_scan(
            step_body,
            initial_state,
            xs,
            length=count,
            mode=checkpoint_mode,
            block_size=block_size,
        )


# ---------------------------------------------------------------------------
# Discrete-Shell Cloth XPBD Data Structures & Kernels
# ---------------------------------------------------------------------------


@final
class XPBDShellClothMaterial(StrictModule, NonTrainableState):
    """Isotropic or orthotropic anisotropic membrane + discrete-shell cloth material."""

    __strict_contract__ = True

    young_warp: Float[Scalar]
    young_weft: Float[Scalar]
    shear_modulus: Float[Scalar]
    poisson_warp_weft: Float[Scalar]
    thickness: Float[Scalar]
    density: Float[Scalar]
    bending_modulus: Float[Scalar]
    in_plane_damping: Float[Scalar]
    bending_damping: Float[Scalar]
    linear_damping: Float[Scalar]
    is_isotropic: bool = eqx.field(static=True)
    material_id: str = eqx.field(static=True)

    def __init__(
        self,
        young_warp: ArrayLike,
        young_weft: ArrayLike,
        shear_modulus: ArrayLike,
        poisson_warp_weft: ArrayLike,
        /,
        *,
        thickness: ArrayLike,
        density: ArrayLike,
        bending_modulus: ArrayLike | None = None,
        in_plane_damping: ArrayLike = 0.0,
        bending_damping: ArrayLike = 0.0,
        linear_damping: ArrayLike = 0.0,
        is_isotropic: bool = False,
        material_id: str | None = None,
    ) -> None:
        e1 = _scalar_real(young_warp, "young_warp")
        e2 = _scalar_real(young_weft, "young_weft")
        g12 = _scalar_real(shear_modulus, "shear_modulus")
        nu12 = _scalar_real(poisson_warp_weft, "poisson_warp_weft")
        h = _scalar_real(thickness, "thickness")
        rho = _scalar_real(density, "density")
        d_in = _scalar_real(in_plane_damping, "in_plane_damping")
        d_bend = _scalar_real(bending_damping, "bending_damping")
        d_lin = _scalar_real(linear_damping, "linear_damping")
        dtype = jnp.result_type(e1, e2, g12, nu12, h, rho, d_in, d_bend, d_lin)
        e1, e2, g12, nu12 = (
            e1.astype(dtype),
            e2.astype(dtype),
            g12.astype(dtype),
            nu12.astype(dtype),
        )
        h, rho = h.astype(dtype), rho.astype(dtype)
        d_in, d_bend, d_lin = (
            d_in.astype(dtype),
            d_bend.astype(dtype),
            d_lin.astype(dtype),
        )

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        nu21 = nu12 * (e2 / jnp.where(e1 > zero, e1, one))
        denom = one - nu12 * nu21
        if bending_modulus is None:
            bend_mod = (
                jnp.asarray(0.5, dtype=dtype)
                * (e1 + e2)
                / (jnp.asarray(12.0, dtype=dtype) * jnp.where(denom > zero, denom, one))
            )
        else:
            bend_mod = _scalar_real(bending_modulus, "bending_modulus").astype(dtype)

        (
            e1,
            e2,
            g12,
            nu12,
            h,
            rho,
            bend_mod,
            d_in,
            d_bend,
            d_lin,
        ) = _validate_admissible(
            (e1, e2, g12, nu12, h, rho, bend_mod, d_in, d_bend, d_lin),
            (e1 <= zero)
            | (e2 <= zero)
            | (g12 <= zero)
            | (denom <= zero)
            | (h <= zero)
            | (rho <= zero)
            | (bend_mod < zero)
            | (d_in < zero)
            | (d_bend < zero)
            | (d_lin < zero),
            "XPBDShellClothMaterial requires positive moduli, thickness, density, "
            "thermodynamic stability 1 - nu_12 * nu_21 > 0, and nonnegative damping.",
        )

        traced = any(
            isinstance(v, Tracer)
            for v in (e1, e2, g12, nu12, h, rho, bend_mod, d_in, d_bend, d_lin)
        )
        if material_id is not None:
            resolved = str(material_id)
            if not resolved:
                raise ValueError("material_id must be nonempty or None.")
        elif traced:
            resolved = canonical_fingerprint(
                {
                    "kind": "xpbd-shell-cloth-material-traced",
                    "is_isotropic": bool(is_isotropic),
                    "dtype": str(dtype),
                }
            )
        else:
            resolved = canonical_fingerprint(
                {
                    "kind": "xpbd-shell-cloth-material",
                    "is_isotropic": bool(is_isotropic),
                    "young_warp": float(np.asarray(e1)),
                    "young_weft": float(np.asarray(e2)),
                    "shear_modulus": float(np.asarray(g12)),
                    "poisson_warp_weft": float(np.asarray(nu12)),
                    "thickness": float(np.asarray(h)),
                    "density": float(np.asarray(rho)),
                    "bending_modulus": float(np.asarray(bend_mod)),
                    "in_plane_damping": float(np.asarray(d_in)),
                    "bending_damping": float(np.asarray(d_bend)),
                    "linear_damping": float(np.asarray(d_lin)),
                }
            )

        self.young_warp = e1
        self.young_weft = e2
        self.shear_modulus = g12
        self.poisson_warp_weft = nu12
        self.thickness = h
        self.density = rho
        self.bending_modulus = bend_mod
        self.in_plane_damping = d_in
        self.bending_damping = d_bend
        self.linear_damping = d_lin
        self.is_isotropic = bool(is_isotropic)
        self.material_id = resolved

    @classmethod
    def isotropic(
        cls,
        young_modulus: ArrayLike,
        poisson_ratio: ArrayLike,
        *,
        thickness: ArrayLike,
        density: ArrayLike,
        bending_scale: ArrayLike = 1.0,
        in_plane_damping: ArrayLike = 0.0,
        bending_damping: ArrayLike = 0.0,
        linear_damping: ArrayLike = 0.0,
        material_id: str | None = None,
    ) -> XPBDShellClothMaterial:
        """Construct an isotropic plane-stress discrete-shell cloth material."""
        young = _scalar_real(young_modulus, "young_modulus")
        nu = _scalar_real(poisson_ratio, "poisson_ratio")
        b_scale = _scalar_real(bending_scale, "bending_scale")
        dtype = jnp.result_type(young, nu, b_scale)
        young = young.astype(dtype)
        nu = nu.astype(dtype)
        b_scale = b_scale.astype(dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        nu = _validate_admissible(
            nu,
            (nu <= -one) | (nu >= one),
            "Isotropic shell poisson_ratio must lie strictly in (-1, 1).",
        )
        shear = young / (two * (one + nu))
        bend_mod = b_scale * young / (jnp.asarray(12.0, dtype=dtype) * (one - nu * nu))
        return cls(
            young,
            young,
            shear,
            nu,
            thickness=thickness,
            density=density,
            bending_modulus=bend_mod,
            in_plane_damping=in_plane_damping,
            bending_damping=bending_damping,
            linear_damping=linear_damping,
            is_isotropic=True,
            material_id=material_id,
        )

    @classmethod
    def anisotropic(
        cls,
        young_warp: ArrayLike,
        young_weft: ArrayLike,
        shear_modulus: ArrayLike,
        poisson_warp_weft: ArrayLike,
        *,
        thickness: ArrayLike,
        density: ArrayLike,
        bending_modulus: ArrayLike | None = None,
        in_plane_damping: ArrayLike = 0.0,
        bending_damping: ArrayLike = 0.0,
        linear_damping: ArrayLike = 0.0,
        material_id: str | None = None,
    ) -> XPBDShellClothMaterial:
        """Construct an orthotropic anisotropic ``(E_warp, E_weft, G, nu)`` material."""
        return cls(
            young_warp,
            young_weft,
            shear_modulus,
            poisson_warp_weft,
            thickness=thickness,
            density=density,
            bending_modulus=bending_modulus,
            in_plane_damping=in_plane_damping,
            bending_damping=bending_damping,
            linear_damping=linear_damping,
            is_isotropic=False,
            material_id=material_id,
        )


@final
class XPBDShellClothState(StrictModule):
    """Dynamic state of a substepped XPBD discrete-shell cloth."""

    positions: Array
    velocities: Array
    step_index: Array


@final
class XPBDShellClothPlan(StrictModule, NonTrainableState):
    """Immutable host specification for a substepped XPBD discrete-shell cloth."""

    rest_positions: Array
    triangles: Array
    material: XPBDShellClothMaterial
    fixed_mask: Array
    warp_direction: Array
    substeps: int = eqx.field(static=True)
    solver_iterations: int = eqx.field(static=True)
    max_color_partitions: int = eqx.field(static=True)
    jacobi_damping: float = eqx.field(static=True)
    non_manifold_edge_policy: NonManifoldEdgePolicy = eqx.field(static=True)
    contact_thickness: float = eqx.field(static=True)
    enable_self_collision: bool = eqx.field(static=True)
    max_self_collision_pairs: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        rest_positions: ArrayLike,
        triangles: ArrayLike,
        material: XPBDShellClothMaterial,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        warp_direction: ArrayLike | None = None,
        substeps: int = 4,
        solver_iterations: int = 4,
        max_color_partitions: int = 16,
        jacobi_damping: float = 0.85,
        non_manifold_edge_policy: NonManifoldEdgePolicy = "skip-hinge",
        contact_thickness: float = 0.0,
        enable_self_collision: bool = False,
        max_self_collision_pairs: int = 4096,
        plan_id: str | None = None,
    ) -> None:
        nm_policy = parse(
            non_manifold_edge_policy, NonManifoldEdgePolicy, "non_manifold_edge_policy"
        )
        coords = _validate_positions_host(rest_positions, "rest_positions")
        vertex_count = coords.shape[0]
        raw_tris = np.asarray(triangles)
        if raw_tris.ndim != 2 or raw_tris.shape[1:] != (3,) or raw_tris.shape[0] < 1:
            raise ValueError(
                "triangles must have shape (triangle_count, 3) and be nonempty."
            )
        if np.issubdtype(raw_tris.dtype, np.bool_) or not np.issubdtype(
            raw_tris.dtype, np.integer
        ):
            raise TypeError("triangles must contain integer vertex indices.")
        tri_arr = np.asarray(raw_tris, dtype=np.int32)
        if np.any(tri_arr < 0) or np.any(tri_arr >= vertex_count):
            raise ValueError("triangles contain out-of-range vertex indices.")
        if np.any(np.diff(np.sort(tri_arr, axis=1), axis=1) == 0):
            raise ValueError("triangles cannot repeat vertices.")

        fixed = _validate_fixed_mask_host(fixed_mask, vertex_count)
        warp = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if warp_direction is None
            else np.asarray(warp_direction, dtype=np.float64)
        )
        if warp.shape != (3,) or not np.all(np.isfinite(warp)):
            raise ValueError("warp_direction must be a finite 3-D vector.")
        warp_norm = float(np.linalg.norm(warp))
        if warp_norm <= 1.0e-12:
            raise ValueError("warp_direction must be nonzero.")
        warp = warp / warp_norm

        n_sub = _validate_positive_int(substeps, "substeps", minimum=1)
        n_iter = _validate_positive_int(solver_iterations, "solver_iterations", minimum=1)
        max_colors = _validate_positive_int(
            max_color_partitions, "max_color_partitions", minimum=0
        )
        max_sc = _validate_positive_int(
            max_self_collision_pairs, "max_self_collision_pairs", minimum=1
        )
        j_damp = float(jacobi_damping)
        if not isfinite(j_damp) or not (0.0 < j_damp <= 1.0):
            raise ValueError("jacobi_damping must lie in (0, 1].")
        c_thick = float(contact_thickness)
        if not isfinite(c_thick) or c_thick < 0.0:
            raise ValueError("contact_thickness must be finite and nonnegative.")
        if not isinstance(enable_self_collision, bool):
            raise TypeError("enable_self_collision must be a bool.")

        dtype = material.young_warp.dtype
        generated = canonical_fingerprint(
            {
                "kind": "xpbd-shell-cloth-plan",
                "capability": XPBD_SHELL_CLOTH_CAPABILITY_ID,
                "rest_positions": array_tree_fingerprint(coords),
                "triangles": array_tree_fingerprint(tri_arr),
                "material": material.material_id,
                "fixed_mask": array_tree_fingerprint(fixed),
                "warp_direction": array_tree_fingerprint(warp),
                "substeps": n_sub,
                "solver_iterations": n_iter,
                "max_color_partitions": max_colors,
                "jacobi_damping": j_damp.hex(),
                "non_manifold_edge_policy": nm_policy,
                "contact_thickness": c_thick.hex(),
                "enable_self_collision": enable_self_collision,
            }
        )
        resolved = generated if plan_id is None else str(plan_id)
        if not resolved:
            raise ValueError("plan_id must be nonempty or None.")

        self.rest_positions = jnp.asarray(coords, dtype=dtype)
        self.triangles = jnp.asarray(tri_arr, dtype=jnp.int32)
        self.material = material
        self.fixed_mask = jnp.asarray(fixed, dtype=jnp.bool_)
        self.warp_direction = jnp.asarray(warp, dtype=dtype)
        self.substeps = n_sub
        self.solver_iterations = n_iter
        self.max_color_partitions = max_colors
        self.jacobi_damping = j_damp
        self.non_manifold_edge_policy = nm_policy
        self.contact_thickness = c_thick
        self.enable_self_collision = enable_self_collision
        self.max_self_collision_pairs = max_sc
        self.plan_id = resolved

    def prepare(self) -> PreparedXPBDShellCloth:
        """Extract hinges, 3-bit edge ownership, and edge-matched color partitions."""
        return PreparedXPBDShellCloth(self)


def _dihedral_angle_host(
    positions: np.ndarray,
    opp0: int,
    opp1: int,
    e0: int,
    e1: int,
    /,
) -> float:
    x0, x1, x2, x3 = positions[opp0], positions[opp1], positions[e0], positions[e1]
    n0 = np.cross(x2 - x0, x3 - x0)
    n1 = np.cross(x3 - x1, x2 - x1)
    n0 = n0 / max(float(np.linalg.norm(n0)), 1.0e-15)
    n1 = n1 / max(float(np.linalg.norm(n1)), 1.0e-15)
    e = x3 - x2
    e_hat = e / max(float(np.linalg.norm(e)), 1.0e-15)
    sin_a = float(np.dot(np.cross(n0, n1), e_hat))
    cos_a = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
    return float(np.arctan2(sin_a, cos_a))


def _build_cloth_rest_metrics_host(
    positions: np.ndarray,
    triangles: np.ndarray,
    warp_dir: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tri_count = triangles.shape[0]
    vertex_count = positions.shape[0]
    qinv = np.empty((tri_count, 2, 2), dtype=np.float64)
    rest_area = np.empty((tri_count,), dtype=np.float64)
    nodal_area = np.zeros((vertex_count,), dtype=np.float64)

    for t_idx in range(tri_count):
        v0, v1, v2 = (int(v) for v in triangles[t_idx].tolist())
        p0, p1, p2 = positions[v0], positions[v1], positions[v2]
        e1 = p1 - p0
        e2 = p2 - p0
        normal = np.cross(e1, e2)
        double_area = float(np.linalg.norm(normal))
        if not isfinite(double_area) or double_area <= 1.0e-14:
            raise ValueError(f"Rest-pose cloth triangle {t_idx} is degenerate.")
        unit_n = normal / double_area
        area = 0.5 * double_area
        rest_area[t_idx] = area
        nodal_area[v0] += area / 3.0
        nodal_area[v1] += area / 3.0
        nodal_area[v2] += area / 3.0

        u_axis = warp_dir - float(np.dot(warp_dir, unit_n)) * unit_n
        u_norm = float(np.linalg.norm(u_axis))
        if u_norm <= 1.0e-8:
            alt = (
                np.array([0.0, 1.0, 0.0], dtype=np.float64)
                if abs(float(unit_n[1])) < 0.9
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            u_axis = alt - float(np.dot(alt, unit_n)) * unit_n
            u_norm = float(np.linalg.norm(u_axis))
        u_axis = u_axis / u_norm
        v_axis = np.cross(unit_n, u_axis)
        dm = np.array(
            [
                [float(np.dot(u_axis, e1)), float(np.dot(u_axis, e2))],
                [float(np.dot(v_axis, e1)), float(np.dot(v_axis, e2))],
            ],
            dtype=np.float64,
        )
        det2 = float(dm[0, 0] * dm[1, 1] - dm[0, 1] * dm[1, 0])
        if abs(det2) <= 1.0e-14:
            raise ValueError(f"Rest-pose cloth triangle {t_idx} has singular metric.")
        qinv[t_idx] = (
            np.array([[dm[1, 1], -dm[0, 1]], [-dm[1, 0], dm[0, 0]]], dtype=np.float64)
            / det2
        )

    if np.any(nodal_area <= 0.0):
        raise ValueError("Every cloth vertex must belong to at least one triangle.")
    return qinv, rest_area, nodal_area


def _dominant_non_manifold_pair_host(
    positions: np.ndarray,
    uses: list[tuple[int, int, int, int, int]],
    /,
) -> tuple[tuple[int, int, int, int, int], tuple[int, int, int, int, int]]:
    best_cos = -2.0
    best_pair = (uses[0], uses[1])
    for i in range(len(uses)):
        for j in range(i + 1, len(uses)):
            li, rj = uses[i], uses[j]
            ang = _dihedral_angle_host(positions, li[4], rj[4], li[2], li[3])
            c_val = float(np.cos(ang))
            if c_val > best_cos:
                best_cos = c_val
                best_pair = (li, rj)
    return best_pair


def _extract_cloth_edges_and_hinges_host(
    positions: np.ndarray,
    triangles: np.ndarray,
    rest_area: np.ndarray,
    nm_policy: NonManifoldEdgePolicy,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    tri_count = triangles.shape[0]
    edge_uses: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    for t_idx, tri in enumerate(triangles.tolist()):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for local_e, start, end, opp in ((0, a, b, c), (1, b, c, a), (2, c, a, b)):
            key = (min(start, end), max(start, end))
            edge_uses.setdefault(key, []).append((t_idx, local_e, start, end, opp))

    edge_ownership = np.zeros((tri_count,), dtype=np.uint8)
    owned_edges_list: list[tuple[int, int]] = []
    owned_edge_tris_list: list[int] = []
    hinge_stencils_list: list[tuple[int, int, int, int]] = []
    hinge_tris_list: list[tuple[int, int]] = []
    non_manifold_list: list[tuple[int, int]] = []

    for key in sorted(edge_uses):
        uses = edge_uses[key]
        owner_tri, owner_local_e, _, _, _ = uses[0]
        edge_ownership[owner_tri] |= np.uint8(1 << owner_local_e)
        owned_edges_list.append(key)
        owned_edge_tris_list.append(owner_tri)
        if len(uses) == 2:
            left, right = uses
            hinge_stencils_list.append((left[4], right[4], left[2], left[3]))
            hinge_tris_list.append((left[0], right[0]))
        elif len(uses) > 2:
            non_manifold_list.append(key)
            match nm_policy:
                case "skip-hinge":
                    pass
                case "dominant-pair":
                    left, right = _dominant_non_manifold_pair_host(positions, uses)
                    hinge_stencils_list.append((left[4], right[4], left[2], left[3]))
                    hinge_tris_list.append((left[0], right[0]))
                case _ as unreachable:
                    assert_never(unreachable)

    hinge_stencils = np.asarray(hinge_stencils_list, dtype=np.int32).reshape((-1, 4))
    hinge_tris = np.asarray(hinge_tris_list, dtype=np.int32).reshape((-1, 2))
    hinge_count = hinge_stencils.shape[0]
    rest_dihedral = np.zeros((hinge_count,), dtype=np.float64)
    hinge_weight = np.zeros((hinge_count,), dtype=np.float64)
    for h_idx in range(hinge_count):
        opp0, opp1, e0, e1 = (int(v) for v in hinge_stencils[h_idx].tolist())
        t0, t1 = int(hinge_tris[h_idx, 0]), int(hinge_tris[h_idx, 1])
        rest_dihedral[h_idx] = _dihedral_angle_host(positions, opp0, opp1, e0, e1)
        e_len_sq = float(np.sum((positions[e1] - positions[e0]) ** 2))
        hinge_weight[h_idx] = 3.0 * e_len_sq / (rest_area[t0] + rest_area[t1])

    return (
        edge_ownership,
        np.asarray(owned_edges_list, dtype=np.int32).reshape((-1, 2)),
        np.asarray(owned_edge_tris_list, dtype=np.int32),
        hinge_stencils,
        hinge_tris,
        rest_dihedral,
        hinge_weight,
        np.asarray(non_manifold_list, dtype=np.int32).reshape((-1, 2)),
    )


def _color_subset_host(
    ids: np.ndarray,
    stencils: np.ndarray,
    vertex_count: int,
    max_colors: int,
    /,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    width = stencils.shape[1]
    selected = stencils[ids] if ids.size > 0 else np.zeros((0, width), dtype=np.int32)
    parts_loc, ov_loc, ov_counts = _greedy_element_color_partitions(
        selected, vertex_count, max_colors
    )
    parts = tuple(ids[p] for p in parts_loc)
    ov = ids[ov_loc] if ov_loc.size > 0 else np.zeros((0,), dtype=np.int32)
    return parts, ov, ov_counts


def _build_cloth_topology_host(
    positions: np.ndarray,
    triangles: np.ndarray,
    warp_dir: np.ndarray,
    nm_policy: NonManifoldEdgePolicy,
    max_colors: int,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
]:
    qinv, rest_area, nodal_area = _build_cloth_rest_metrics_host(
        positions, triangles, warp_dir
    )
    (
        edge_ownership,
        owned_edges,
        owned_edge_tris,
        hinge_stencils,
        hinge_tris,
        rest_dihedral,
        hinge_weight,
        non_manifold_edges,
    ) = _extract_cloth_edges_and_hinges_host(positions, triangles, rest_area, nm_policy)

    matched_tri = np.zeros((triangles.shape[0],), dtype=np.bool_)
    shared_hinge_ids: list[int] = []
    nonshared_hinge_ids: list[int] = []
    for h_idx in range(hinge_stencils.shape[0]):
        t0, t1 = int(hinge_tris[h_idx, 0]), int(hinge_tris[h_idx, 1])
        if not matched_tri[t0] and not matched_tri[t1]:
            matched_tri[t0] = True
            matched_tri[t1] = True
            shared_hinge_ids.append(h_idx)
        else:
            nonshared_hinge_ids.append(h_idx)

    unmatched_tri_ids = np.flatnonzero(~matched_tri).astype(np.int32)
    shared_pair_hinges = np.asarray(shared_hinge_ids, dtype=np.int32)
    nonshared_hinges = np.asarray(nonshared_hinge_ids, dtype=np.int32)

    vertex_count = positions.shape[0]
    sp_parts, sp_ov, sp_ov_counts = _color_subset_host(
        shared_pair_hinges, hinge_stencils, vertex_count, max_colors
    )
    ut_parts, ut_ov, ut_ov_counts = _color_subset_host(
        unmatched_tri_ids, triangles, vertex_count, max_colors
    )
    nh_parts, nh_ov, nh_ov_counts = _color_subset_host(
        nonshared_hinges, hinge_stencils, vertex_count, max_colors
    )
    return (
        qinv,
        rest_area,
        nodal_area,
        edge_ownership,
        owned_edges,
        owned_edge_tris,
        hinge_stencils,
        hinge_tris,
        rest_dihedral,
        hinge_weight,
        non_manifold_edges,
        shared_pair_hinges,
        unmatched_tri_ids,
        sp_parts,
        sp_ov,
        sp_ov_counts,
        ut_parts,
        ut_ov,
        ut_ov_counts,
        nh_parts,
        nh_ov,
        nh_ov_counts,
    )


def _build_default_self_collision_pairs_host(
    vertex_count: int,
    triangles: np.ndarray,
    owned_edges: np.ndarray,
    max_pairs: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact non-adjacent VT and owned-edge EE tables, failing closed on overflow."""
    tri_count = triangles.shape[0]
    edge_count = owned_edges.shape[0]
    total_vt = tri_count * max(vertex_count - 3, 0)
    degrees = np.zeros((vertex_count,), dtype=np.int64)
    if edge_count > 0:
        np.add.at(degrees, owned_edges.reshape((-1,)), 1)
    adjacent_ee = int(np.sum(degrees * (degrees - 1) // 2))
    total_ee = edge_count * (edge_count - 1) // 2 - adjacent_ee
    if total_vt > max_pairs or total_ee > max_pairs:
        raise ValueError(
            f"Default all-pairs cloth self-collision enumeration requires "
            f"{total_vt} VT pairs and {total_ee} EE pairs, exceeding "
            f"max_self_collision_pairs={max_pairs}. Increase "
            "max_self_collision_pairs or disable enable_self_collision and "
            "pass explicit spatial-broadphase vt_pairs/ee_pairs to "
            "project_cloth_self_collisions."
        )

    tri_rows = triangles.tolist()
    vt_list = [
        (v_idx, t_idx)
        for v_idx in range(vertex_count)
        for t_idx, tri in enumerate(tri_rows)
        if v_idx not in tri
    ]
    edge_rows = owned_edges.tolist()
    ee_list = [
        (i, j)
        for i in range(edge_count)
        for j in range(i + 1, edge_count)
        if edge_rows[i][0] not in edge_rows[j] and edge_rows[i][1] not in edge_rows[j]
    ]
    vt_arr = np.asarray(vt_list, dtype=np.int32).reshape((-1, 2))
    ee_arr = np.asarray(ee_list, dtype=np.int32).reshape((-1, 2))
    return vt_arr, ee_arr


def _solve_cloth_membrane_triangle(
    p_tri: Array,
    w_tri: Array,
    qinv: Array,
    rest_area: Array,
    lam_prev: Array,
    dt: Array,
    compliance_mat: Array,
    thickness: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Coupled 3x3 torque-free corotated orthotropic/isotropic membrane XPBD solve."""
    dtype = p_tri.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)

    e1 = p_tri[1] - p_tri[0]
    e2 = p_tri[2] - p_tri[0]
    l1 = safe_norm(e1, axis=-1)
    valid1 = l1 > eps
    axis0 = domain_guard(
        valid1,
        e1 / domain_guard(valid1, l1, one),
        jnp.asarray((1.0, 0.0, 0.0), dtype=dtype),
    )
    normal = jnp.cross(e1, e2)
    b_raw = jnp.cross(normal, axis0)
    lb = safe_norm(b_raw, axis=-1)
    valid_b = lb > eps
    axis1 = domain_guard(
        valid_b,
        b_raw / domain_guard(valid_b, lb, one),
        jnp.asarray((0.0, 1.0, 0.0), dtype=dtype),
    )
    valid = valid1 & valid_b

    ds_2d = jnp.stack(
        (
            jnp.stack((jnp.dot(axis0, e1), jnp.dot(axis0, e2))),
            jnp.stack((jnp.dot(axis1, e1), jnp.dot(axis1, e2))),
        ),
        axis=0,
    )
    f_2d = ds_2d @ qinv
    rot = signed_polar_rotation2(f_2d).value
    r0 = rot[:, 0]
    r1 = rot[:, 1]
    u_sym = jnp.asarray(0.5, dtype=dtype) * (rot.T @ f_2d + f_2d.T @ rot)
    stretch = u_sym - jnp.eye(2, dtype=dtype)
    c_vec = jnp.stack(
        (stretch[0, 0], stretch[1, 1], jnp.asarray(2.0, dtype=dtype) * stretch[0, 1])
    )

    def grads_2d_from_dCdF(d_f0: Array, d_f1: Array) -> Array:
        g1 = qinv[0, 0] * d_f0 + qinv[0, 1] * d_f1
        g2 = qinv[1, 0] * d_f0 + qinv[1, 1] * d_f1
        g0 = -(g1 + g2)
        return jnp.stack((g0, g1, g2), axis=0)

    # Exact derivative of U = R(F)^T F including dR: strictly zero torque at all strains.
    tr_u = u_sym[0, 0] + u_sym[1, 1]
    pos_tr = jnp.abs(tr_u) > eps
    inv_tr = jnp.where(pos_tr, one / domain_guard(pos_tr, tr_u, one), zero)
    q01 = u_sym[0, 1] * inv_tr
    q_diff = (u_sym[1, 1] - u_sym[0, 0]) * inv_tr

    j0 = grads_2d_from_dCdF(r0 + q01 * r1, -q01 * r0)
    j1 = grads_2d_from_dCdF(-q01 * r1, r1 + q01 * r0)
    j2 = grads_2d_from_dCdF((one + q_diff) * r1, (one - q_diff) * r0)
    j_all = jnp.stack((j0, j1, j2), axis=0)
    weighted_j = j_all * w_tri[None, :, None]
    delassus = jnp.sum(j_all[:, None, :, :] * weighted_j[None, :, :, :], axis=(-2, -1))
    vol = rest_area * thickness
    alpha_mat = compliance_mat / (vol * dt * dt)
    rhs = -(c_vec + alpha_mat @ lam_prev)
    solved = solve_small_linear(_SOLVE3, delassus + alpha_mat, rhs)
    dl = jnp.where(valid & solved.successful, solved.value, jnp.zeros((3,), dtype=dtype))
    new_lam = lam_prev + dl
    dp_2d = w_tri[:, None] * jnp.sum(dl[:, None, None] * j_all, axis=0)
    dp_3d = dp_2d[:, 0:1] * axis0[None, :] + dp_2d[:, 1:2] * axis1[None, :]
    res = jnp.where(valid, jnp.max(jnp.abs(c_vec + alpha_mat @ new_lam)), zero)
    return dp_3d, new_lam, res


def _hinge_angle_and_gradients(
    p_hinge: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Return ``(dihedral_angle, gradients (4, 3), valid)`` for ``(opp0, opp1, e0, e1)``."""
    dtype = p_hinge.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    x0, x1, x2, x3 = p_hinge[0], p_hinge[1], p_hinge[2], p_hinge[3]
    x02 = x2 - x0
    x03 = x3 - x0
    x12 = x2 - x1
    x13 = x3 - x1
    e = x3 - x2
    e_len = safe_norm(e, axis=-1)
    n0_raw = jnp.cross(x02, x03)
    n1_raw = jnp.cross(x13, x12)
    l0 = safe_norm(n0_raw, axis=-1)
    l1 = safe_norm(n1_raw, axis=-1)
    valid = (e_len > eps) & (l0 > eps) & (l1 > eps)
    safe_e = domain_guard(valid, e_len, one)
    safe_l0 = domain_guard(valid, l0, one)
    safe_l1 = domain_guard(valid, l1, one)
    e_hat = e / safe_e
    n0 = n0_raw / safe_l0
    n1 = n1_raw / safe_l1
    sin_a = jnp.dot(jnp.cross(n0, n1), e_hat)
    cos_a = jnp.clip(jnp.dot(n0, n1), -one, one)
    angle = jnp.arctan2(sin_a, cos_a)
    t0 = n0 / safe_l0
    t1 = n1 / safe_l1
    g0 = -e_len * t0
    g1 = -e_len * t1
    g2 = jnp.dot(x03, e_hat) * t0 + jnp.dot(x13, e_hat) * t1
    g3 = -(jnp.dot(x02, e_hat) * t0 + jnp.dot(x12, e_hat) * t1)
    grads = jnp.where(
        valid, jnp.stack((g0, g1, g2, g3), axis=0), jnp.zeros((4, 3), dtype=dtype)
    )
    return angle, grads, valid


def _solve_cloth_hinge_bending(
    p_hinge: Array,
    w_hinge: Array,
    rest_angle: Array,
    hinge_weight: Array,
    lam_prev: Array,
    dt: Array,
    bending_rigidity: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Grinspun/Bridson discrete-shell dihedral hinge XPBD projection."""
    dtype = p_hinge.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    angle, grads, valid = _hinge_angle_and_gradients(p_hinge)
    diff = jnp.arctan2(jnp.sin(angle - rest_angle), jnp.cos(angle - rest_angle))
    half_pi = jnp.asarray(0.5 * np.pi, dtype=dtype)
    c_val = switch_clip("xpbd_cloth.hinge_angle_clamp", diff, -half_pi, half_pi)
    k_hinge = bending_rigidity * hinge_weight
    active = valid & (k_hinge > jnp.asarray(1.0e-18, dtype=dtype))
    safe_k = domain_guard(active, k_hinge, one)
    alpha = one / (safe_k * dt * dt)
    w_sum = jnp.sum(w_hinge * jnp.sum(grads * grads, axis=-1))
    denom = w_sum + alpha
    safe_denom = domain_guard(active & (denom > zero), denom, one)
    dl = jnp.where(
        active & (denom > zero), -(c_val + alpha * lam_prev) / safe_denom, zero
    )
    new_lam = lam_prev + dl
    dp = w_hinge[:, None] * (dl * grads)
    return dp, new_lam, jnp.where(active, jnp.abs(c_val + alpha * new_lam), zero)


class _ClothStepParams(NamedTuple):
    """Per-substep material parameters shared by discrete-shell cloth kernels."""

    dt: Array
    compliance_mat: Array
    thickness: Array
    bending_rigidity: Array


class _SharedPairElement(NamedTuple):
    """Rest metrics and local triangle indexing for one edge-matched quad."""

    tri0_local: Array
    tri1_local: Array
    qinv0: Array
    qinv1: Array
    area0: Array
    area1: Array
    rest_angle: Array
    hinge_weight: Array


def _solve_shared_triangle_pair(
    p_quad: Array,
    w_quad: Array,
    elem: _SharedPairElement,
    lam_mem0: Array,
    lam_mem1: Array,
    lam_hinge: Array,
    params: _ClothStepParams,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Solve membrane on both adjacent triangles and shared hinge bending together."""
    p_cur = p_quad
    dp0, l0_new, r0 = _solve_cloth_membrane_triangle(
        p_cur[elem.tri0_local],
        w_quad[elem.tri0_local],
        elem.qinv0,
        elem.area0,
        lam_mem0,
        params.dt,
        params.compliance_mat,
        params.thickness,
    )
    p_cur = p_cur.at[elem.tri0_local].add(dp0)
    dp1, l1_new, r1 = _solve_cloth_membrane_triangle(
        p_cur[elem.tri1_local],
        w_quad[elem.tri1_local],
        elem.qinv1,
        elem.area1,
        lam_mem1,
        params.dt,
        params.compliance_mat,
        params.thickness,
    )
    p_cur = p_cur.at[elem.tri1_local].add(dp1)
    dp_b, lb_new, r_b = _solve_cloth_hinge_bending(
        p_cur,
        w_quad,
        elem.rest_angle,
        elem.hinge_weight,
        lam_hinge,
        params.dt,
        params.bending_rigidity,
    )
    p_cur = p_cur + dp_b
    return p_cur - p_quad, l0_new, l1_new, lb_new, jnp.maximum(jnp.maximum(r0, r1), r_b)


def _in_plane_momentum_conserving_damping(
    positions: Array,
    velocities: Array,
    masses: Array,
    inv_mass: Array,
    fixed_mask: Array,
    triangles: Array,
    damping_rate: Array,
    dt: Array,
    /,
) -> Array:
    """Exact linear- and angular-momentum-conserving in-plane velocity damping."""
    dtype = positions.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    kappa = jnp.clip(damping_rate * dt, zero, one)
    counts = jnp.zeros((positions.shape[0],), dtype=dtype).at[triangles].add(one)
    safe_counts = domain_guard(counts > zero, counts, one)
    split_mass = masses / safe_counts

    def per_tri(tri: Array) -> Array:
        p = positions[tri]
        v = velocities[tri]
        m = split_mass[tri]
        mob = ~fixed_mask[tri]
        all_mobile = jnp.all(mob)
        m_sum = jnp.sum(m)
        safe_msum = domain_guard(m_sum > eps, m_sum, one)
        x_c = jnp.sum(m[:, None] * p, axis=0) / safe_msum
        v_c = jnp.sum(m[:, None] * v, axis=0) / safe_msum
        r = p - x_c[None, :]
        u = v - v_c[None, :]
        raw_n = jnp.cross(p[1] - p[0], p[2] - p[0])
        n_len = safe_norm(raw_n, axis=-1)
        valid_n = n_len > eps
        n_hat = domain_guard(
            valid_n,
            raw_n / domain_guard(valid_n, n_len, one),
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype),
        )
        u_proj = u - jnp.sum(u * n_hat[None, :], axis=-1, keepdims=True) * n_hat[None, :]
        n_cross_r = jnp.cross(jnp.broadcast_to(n_hat[None, :], r.shape), r)
        ang_mom = jnp.sum(m * jnp.sum(jnp.cross(r, u_proj) * n_hat[None, :], axis=-1))
        inertia = jnp.sum(m * jnp.sum(n_cross_r * n_cross_r, axis=-1))
        valid_i = valid_n & (inertia > eps)
        omega = jnp.where(valid_i, ang_mom / domain_guard(valid_i, inertia, one), zero)
        u_def = u_proj - omega * n_cross_r
        # Scatter momentum impulse dp_i = -kappa * m_split_i * u_def_i so
        # sum(dp_i) == 0 and sum(x_i x dp_i) == 0 identically for arbitrary valence!
        dp = jnp.where(
            valid_i & all_mobile,
            -kappa * m[:, None] * u_def,
            jnp.where(
                valid_i & mob[:, None],
                -kappa * m[:, None] * u_proj,
                jnp.zeros_like(v),
            ),
        )
        return dp

    dp_all = jax.vmap(per_tri)(triangles)
    impulse = jnp.zeros_like(velocities).at[triangles].add(dp_all)
    return velocities + inv_mass[:, None] * impulse


def _hinge_momentum_conserving_damping(
    positions: Array,
    velocities: Array,
    inv_mass: Array,
    hinge_stencils: Array,
    damping_rate: Array,
    dt: Array,
    /,
) -> Array:
    """Exact linear- and angular-momentum-conserving dihedral hinge velocity damping."""
    if hinge_stencils.shape[0] == 0:
        return velocities
    dtype = positions.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    kappa = jnp.clip(damping_rate * dt, zero, one)
    h_counts = jnp.zeros((positions.shape[0],), dtype=dtype).at[hinge_stencils].add(one)
    safe_h_counts = jnp.maximum(h_counts, one)

    def per_hinge(stencil: Array) -> Array:
        p = positions[stencil]
        v = velocities[stencil]
        w = inv_mass[stencil]
        w_split = safe_h_counts[stencil] * w
        _, grads, valid = _hinge_angle_and_gradients(p)
        theta_dot = jnp.sum(grads * v)
        w_sum = jnp.sum(w_split * jnp.sum(grads * grads, axis=-1))
        active = valid & (w_sum > eps)
        j_imp = jnp.where(
            active, -kappa * theta_dot / domain_guard(active, w_sum, one), zero
        )
        return w[:, None] * (j_imp * grads)

    dv_all = jax.vmap(per_hinge)(hinge_stencils)
    return velocities + jnp.zeros_like(velocities).at[hinge_stencils].add(dv_all)


def _closest_point_on_triangle_jax(
    point: Array, a: Array, b: Array, c: Array, /
) -> tuple[Array, Array]:
    """Pure-JAX closest point and barycentrics on triangle ``(a, b, c)``."""
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = jnp.dot(ab, ap)
    d2 = jnp.dot(ac, ap)
    bp = point - b
    d3 = jnp.dot(ab, bp)
    d4 = jnp.dot(ac, bp)
    cp = point - c
    d5 = jnp.dot(ab, cp)
    d6 = jnp.dot(ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    r_a = (d1 <= zero) & (d2 <= zero)
    r_b = (d3 >= zero) & (d4 <= d3)
    r_ab = (vc <= zero) & (d1 >= zero) & (d3 <= zero)
    r_c = (d6 >= zero) & (d5 <= d6)
    r_ac = (vb <= zero) & (d2 >= zero) & (d6 <= zero)
    r_bc = (va <= zero) & ((d4 - d3) >= zero) & ((d5 - d6) >= zero)

    denom_ab = d1 - d3
    v_ab = jnp.where(
        denom_ab > zero, d1 / domain_guard(denom_ab > zero, denom_ab, one), zero
    )
    denom_ac = d2 - d6
    w_ac = jnp.where(
        denom_ac > zero, d2 / domain_guard(denom_ac > zero, denom_ac, one), zero
    )
    denom_bc = (d4 - d3) + (d5 - d6)
    w_bc = jnp.where(
        denom_bc > zero, (d4 - d3) / domain_guard(denom_bc > zero, denom_bc, one), zero
    )
    denom_in = va + vb + vc
    inv_in = jnp.where(
        denom_in > zero, one / domain_guard(denom_in > zero, denom_in, one), zero
    )
    v_in = vb * inv_in
    w_in = vc * inv_in

    bary = jnp.stack((one - v_in - w_in, v_in, w_in))
    bary = jnp.where(r_bc, jnp.stack((zero, one - w_bc, w_bc)), bary)
    bary = jnp.where(r_ac, jnp.stack((one - w_ac, zero, w_ac)), bary)
    bary = jnp.where(r_c, jnp.stack((zero, zero, one)), bary)
    bary = jnp.where(r_ab, jnp.stack((one - v_ab, v_ab, zero)), bary)
    bary = jnp.where(r_b, jnp.stack((zero, one, zero)), bary)
    bary = jnp.where(r_a, jnp.stack((one, zero, zero)), bary)
    closest = bary[0] * a + bary[1] * b + bary[2] * c
    return closest, bary


def _closest_points_segment_segment_jax(
    a0: Array, a1: Array, b0: Array, b1: Array, /
) -> tuple[Array, Array]:
    """Pure-JAX clamped closest segment parameters ``(s, t) in [0, 1]^2``."""
    dtype = a0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = jnp.dot(d1, d1)
    e = jnp.dot(d2, d2)
    f = jnp.dot(d2, r)
    c = jnp.dot(d1, r)
    b = jnp.dot(d1, d2)
    denom = a * e - b * b

    safe_denom = domain_guard(denom > eps, denom, one)
    s_unc = jnp.where(
        denom > eps, jnp.clip((b * f - c * e) / safe_denom, zero, one), zero
    )
    safe_e = domain_guard(e > eps, e, one)
    t_raw = jnp.where(e > eps, (b * s_unc + f) / safe_e, zero)
    t_clamped = jnp.clip(t_raw, zero, one)
    safe_a = domain_guard(a > eps, a, one)
    s_final = jnp.where(
        a > eps,
        jnp.where(
            t_raw < zero,
            jnp.clip(-c / safe_a, zero, one),
            jnp.where(t_raw > one, jnp.clip((b - c) / safe_a, zero, one), s_unc),
        ),
        zero,
    )
    return s_final, t_clamped


def _project_cloth_vt_contacts(
    prepared: PreparedXPBDShellCloth,
    pos: Array,
    inv_m: Array,
    d_min: Array,
    vt: Array,
    element_filter: PreparedDeformableElementFilter | None,
    body_id: int,
    /,
) -> tuple[Array, Array]:
    """Project unilateral vertex-triangle cloth self-collision contacts."""
    dtype = pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    if element_filter is not None:
        v_keys = pack_element_filter_keys(body_id, "vertex", vt[:, 0])
        t_keys = pack_element_filter_keys(body_id, "triangle", vt[:, 1])
        vt_allowed = ~element_filter.is_excluded(v_keys, t_keys)
    else:
        vt_allowed = jnp.ones((vt.shape[0],), dtype=jnp.bool_)

    def solve_vt(pair: Array, allowed: Array) -> tuple[Array, Array, Array]:
        v_idx = pair[0]
        tri = prepared.triangles[pair[1]]
        p_v = pos[v_idx]
        a, b, c = pos[tri[0]], pos[tri[1]], pos[tri[2]]
        closest, bary = _closest_point_on_triangle_jax(p_v, a, b, c)
        sep = p_v - closest
        dist = safe_norm(sep, axis=-1)
        pen = d_min - dist
        hit = allowed & (pen > zero)
        n_tri = jnp.cross(b - a, c - a)
        n_tri_len = safe_norm(n_tri, axis=-1)
        tri_unit = domain_guard(
            n_tri_len > eps,
            n_tri / domain_guard(n_tri_len > eps, n_tri_len, one),
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype),
        )
        normal = domain_guard(
            dist > eps, sep / domain_guard(dist > eps, dist, one), tri_unit
        )
        w_v = inv_m[v_idx]
        w_t = inv_m[tri]
        w_eff = w_v + jnp.sum(bary * bary * w_t)
        safe_w = domain_guard(hit & (w_eff > eps), w_eff, one)
        lam = switch_where(
            "xpbd_cloth.self_collision_penetration",
            hit & (w_eff > eps),
            pen / safe_w,
            zero,
            indicator=pen,
        )
        dp_v = w_v * lam * normal
        dp_t = -(w_t[:, None] * bary[:, None] * lam) * normal[None, :]
        return dp_v, dp_t, (hit & (w_eff > eps)).astype(jnp.int32)

    dp_v_all, dp_t_all, vt_hits = jax.vmap(solve_vt)(vt, vt_allowed)
    vt_tris = prepared.triangles[vt[:, 1]]
    dp_total = jnp.zeros_like(pos).at[vt[:, 0]].add(dp_v_all).at[vt_tris].add(dp_t_all)
    return dp_total, jnp.sum(vt_hits, dtype=jnp.int32)


def _project_cloth_ee_contacts(
    prepared: PreparedXPBDShellCloth,
    pos: Array,
    inv_m: Array,
    d_min: Array,
    ee: Array,
    element_filter: PreparedDeformableElementFilter | None,
    body_id: int,
    /,
) -> tuple[Array, Array]:
    """Project unilateral owned-edge edge-edge cloth self-collision contacts."""
    dtype = pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    if element_filter is not None:
        e0_keys = pack_element_filter_keys(body_id, "edge", ee[:, 0])
        e1_keys = pack_element_filter_keys(body_id, "edge", ee[:, 1])
        ee_allowed = ~element_filter.is_excluded(e0_keys, e1_keys)
    else:
        ee_allowed = jnp.ones((ee.shape[0],), dtype=jnp.bool_)

    def solve_ee(pair: Array, allowed: Array) -> tuple[Array, Array]:
        ea = prepared.owned_edges[pair[0]]
        eb = prepared.owned_edges[pair[1]]
        a0, a1 = pos[ea[0]], pos[ea[1]]
        b0, b1 = pos[eb[0]], pos[eb[1]]
        s, t = _closest_points_segment_segment_jax(a0, a1, b0, b1)
        pa = (one - s) * a0 + s * a1
        pb = (one - t) * b0 + t * b1
        sep = pa - pb
        dist = safe_norm(sep, axis=-1)
        pen = d_min - dist
        # Fall back to normalized cross(d1, d2) on exact non-parallel edge crossings.
        cross_d = jnp.cross(a1 - a0, b1 - b0)
        cross_len = safe_norm(cross_d, axis=-1)
        has_cross = cross_len > eps
        cross_unit = domain_guard(
            has_cross,
            cross_d / domain_guard(has_cross, cross_len, one),
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype),
        )
        has_sep = dist > eps
        has_normal = has_sep | has_cross
        hit = allowed & (pen > zero) & has_normal
        normal = domain_guard(
            has_sep,
            sep / domain_guard(has_sep, dist, one),
            cross_unit,
        )
        w_a0, w_a1 = inv_m[ea[0]], inv_m[ea[1]]
        w_b0, w_b1 = inv_m[eb[0]], inv_m[eb[1]]
        w_eff = (
            (one - s) ** 2 * w_a0 + s * s * w_a1 + (one - t) ** 2 * w_b0 + t * t * w_b1
        )
        safe_w = domain_guard(hit & (w_eff > eps), w_eff, one)
        lam = switch_where(
            "xpbd_cloth.self_collision_penetration",
            hit & (w_eff > eps),
            pen / safe_w,
            zero,
            indicator=pen,
        )
        dp_4 = jnp.stack(
            (
                w_a0 * (one - s) * lam * normal,
                w_a1 * s * lam * normal,
                -w_b0 * (one - t) * lam * normal,
                -w_b1 * t * lam * normal,
            ),
            axis=0,
        )
        return dp_4, (hit & (w_eff > eps)).astype(jnp.int32)

    dp_ee_all, ee_hits = jax.vmap(solve_ee)(ee, ee_allowed)
    ee_verts = jnp.concatenate(
        (prepared.owned_edges[ee[:, 0]], prepared.owned_edges[ee[:, 1]]), axis=1
    )
    dp_total = jnp.zeros_like(pos).at[ee_verts].add(dp_ee_all)
    return dp_total, jnp.sum(ee_hits, dtype=jnp.int32)


def project_cloth_self_collisions(
    prepared: PreparedXPBDShellCloth,
    positions: ArrayLike,
    inv_mass: ArrayLike,
    contact_thickness: ArrayLike,
    /,
    *,
    vt_pairs: ArrayLike | None = None,
    ee_pairs: ArrayLike | None = None,
    element_filter: PreparedDeformableElementFilter | None = None,
    body_id: int = 0,
) -> tuple[Array, Array]:
    """Project unilateral VT + 3-bit-edge-owned EE cloth self-collisions in pure JAX."""
    if vt_pairs is None and ee_pairs is None and not prepared.plan.enable_self_collision:
        raise ValueError(
            "project_cloth_self_collisions requires either "
            "plan.enable_self_collision=True or explicit vt_pairs/ee_pairs."
        )
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    inv_m = jnp.asarray(inv_mass, dtype=dtype)
    d_min = jnp.asarray(contact_thickness, dtype=dtype)
    vt = (
        prepared.default_vt_pairs
        if vt_pairs is None
        else jnp.asarray(vt_pairs, dtype=jnp.int32)
    )
    ee = (
        prepared.default_ee_pairs
        if ee_pairs is None
        else jnp.asarray(ee_pairs, dtype=jnp.int32)
    )

    dp_total = jnp.zeros_like(pos)
    active_contacts = jnp.asarray(0, dtype=jnp.int32)
    if vt.shape[0] > 0:
        dp_vt, vt_hits = _project_cloth_vt_contacts(
            prepared, pos, inv_m, d_min, vt, element_filter, body_id
        )
        dp_total = dp_total + dp_vt
        active_contacts = active_contacts + vt_hits
    if ee.shape[0] > 0:
        dp_ee, ee_hits = _project_cloth_ee_contacts(
            prepared, pos, inv_m, d_min, ee, element_filter, body_id
        )
        dp_total = dp_total + dp_ee
        active_contacts = active_contacts + ee_hits
    return pos + dp_total, active_contacts


@final
class PreparedXPBDShellCloth(StrictModule, NonTrainableState):
    """Prepared discrete-shell cloth XPBD solver with edge-matched coloring."""

    __strict_contract__ = True

    plan: XPBDShellClothPlan
    rest_positions: Array
    triangles: Array
    rest_shape_inverse: Array
    rest_area: Array
    nodal_reference_area: Array
    fixed_mask: Array
    triangle_edge_ownership: UInt8[ClothTriDim]
    owned_edges: Int32[ClothEdgeDim, Literal[2]]
    owned_edge_triangles: Int32[ClothEdgeDim]
    hinge_stencils: Array
    hinge_triangles: Array
    rest_dihedral: Array
    hinge_weight: Array
    non_manifold_edges: Array
    shared_pair_tri0_local: Array
    shared_pair_tri1_local: Array
    shared_pair_partitions: tuple[Array, ...]
    shared_pair_overflow: Array
    shared_pair_overflow_counts: Array
    unmatched_tri_partitions: tuple[Array, ...]
    unmatched_tri_overflow: Array
    unmatched_tri_overflow_counts: Array
    nonshared_hinge_partitions: tuple[Array, ...]
    nonshared_hinge_overflow: Array
    nonshared_hinge_overflow_counts: Array
    default_vt_pairs: Array
    default_ee_pairs: Array
    vertex_count: int = eqx.field(static=True)
    triangle_count: int = eqx.field(static=True)
    unique_edge_count: int = eqx.field(static=True)
    hinge_count: int = eqx.field(static=True)
    non_manifold_edge_count: int = eqx.field(static=True)
    shared_pair_count: int = eqx.field(static=True)
    capability_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: XPBDShellClothPlan, /) -> None:
        coords = np.asarray(plan.rest_positions, dtype=np.float64)
        tris = np.asarray(plan.triangles, dtype=np.int32)
        warp = np.asarray(plan.warp_direction, dtype=np.float64)
        (
            qinv,
            rest_area,
            nodal_area,
            edge_ownership,
            owned_edges,
            owned_edge_tris,
            hinge_stencils,
            hinge_tris,
            rest_dihedral,
            hinge_weight,
            non_manifold_edges,
            shared_pair_hinges,
            _,
            sp_parts,
            sp_ov,
            sp_ov_counts,
            ut_parts,
            ut_ov,
            ut_ov_counts,
            nh_parts,
            nh_ov,
            nh_ov_counts,
        ) = _build_cloth_topology_host(
            coords,
            tris,
            warp,
            plan.non_manifold_edge_policy,
            plan.max_color_partitions,
        )

        # Map each hinge's two triangles onto local indices inside its 4-vertex stencil.
        hinge_count = hinge_stencils.shape[0]
        tri0_local = np.zeros((hinge_count, 3), dtype=np.int32)
        tri1_local = np.zeros((hinge_count, 3), dtype=np.int32)
        for h_idx in range(hinge_count):
            stencil = hinge_stencils[h_idx].tolist()
            t0 = tris[int(hinge_tris[h_idx, 0])].tolist()
            t1 = tris[int(hinge_tris[h_idx, 1])].tolist()
            tri0_local[h_idx] = [stencil.index(v) for v in t0]
            tri1_local[h_idx] = [stencil.index(v) for v in t1]

        if plan.enable_self_collision:
            vt_pairs, ee_pairs = _build_default_self_collision_pairs_host(
                coords.shape[0], tris, owned_edges, plan.max_self_collision_pairs
            )
        else:
            vt_pairs = np.zeros((0, 2), dtype=np.int32)
            ee_pairs = np.zeros((0, 2), dtype=np.int32)

        dtype = plan.rest_positions.dtype
        self.plan = plan
        self.rest_positions = plan.rest_positions
        self.triangles = plan.triangles
        self.rest_shape_inverse = jnp.asarray(qinv, dtype=dtype)
        self.rest_area = jnp.asarray(rest_area, dtype=dtype)
        self.nodal_reference_area = jnp.asarray(nodal_area, dtype=dtype)
        self.fixed_mask = plan.fixed_mask
        self.triangle_edge_ownership = jnp.asarray(edge_ownership, dtype=jnp.uint8)
        self.owned_edges = jnp.asarray(owned_edges, dtype=jnp.int32)
        self.owned_edge_triangles = jnp.asarray(owned_edge_tris, dtype=jnp.int32)
        self.hinge_stencils = jnp.asarray(hinge_stencils, dtype=jnp.int32)
        self.hinge_triangles = jnp.asarray(hinge_tris, dtype=jnp.int32)
        self.rest_dihedral = jnp.asarray(rest_dihedral, dtype=dtype)
        self.hinge_weight = jnp.asarray(hinge_weight, dtype=dtype)
        self.non_manifold_edges = jnp.asarray(non_manifold_edges, dtype=jnp.int32)
        self.shared_pair_tri0_local = jnp.asarray(tri0_local, dtype=jnp.int32)
        self.shared_pair_tri1_local = jnp.asarray(tri1_local, dtype=jnp.int32)
        self.shared_pair_partitions = tuple(
            jnp.asarray(p, dtype=jnp.int32) for p in sp_parts
        )
        self.shared_pair_overflow = jnp.asarray(sp_ov, dtype=jnp.int32)
        self.shared_pair_overflow_counts = jnp.asarray(sp_ov_counts, dtype=dtype)
        self.unmatched_tri_partitions = tuple(
            jnp.asarray(p, dtype=jnp.int32) for p in ut_parts
        )
        self.unmatched_tri_overflow = jnp.asarray(ut_ov, dtype=jnp.int32)
        self.unmatched_tri_overflow_counts = jnp.asarray(ut_ov_counts, dtype=dtype)
        self.nonshared_hinge_partitions = tuple(
            jnp.asarray(p, dtype=jnp.int32) for p in nh_parts
        )
        self.nonshared_hinge_overflow = jnp.asarray(nh_ov, dtype=jnp.int32)
        self.nonshared_hinge_overflow_counts = jnp.asarray(nh_ov_counts, dtype=dtype)
        self.default_vt_pairs = jnp.asarray(vt_pairs, dtype=jnp.int32)
        self.default_ee_pairs = jnp.asarray(ee_pairs, dtype=jnp.int32)
        self.vertex_count = coords.shape[0]
        self.triangle_count = tris.shape[0]
        self.unique_edge_count = owned_edges.shape[0]
        self.hinge_count = hinge_count
        self.non_manifold_edge_count = non_manifold_edges.shape[0]
        self.shared_pair_count = shared_pair_hinges.shape[0]
        self.capability_id = XPBD_SHELL_CLOTH_CAPABILITY_ID
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-xpbd-shell-cloth",
                "capability": XPBD_SHELL_CLOTH_CAPABILITY_ID,
                "plan": plan.plan_id,
                "edge_ownership": array_tree_fingerprint(edge_ownership),
                "hinges": array_tree_fingerprint(hinge_stencils),
                "non_manifold_edges": array_tree_fingerprint(non_manifold_edges),
            }
        )

    def nodal_masses(
        self, *, material: XPBDShellClothMaterial | None = None
    ) -> tuple[Array, Array]:
        """Return dynamic ``(nodal_mass, inverse_mass)`` scaled by ``density * thickness``."""
        mat = self.plan.material if material is None else material
        dtype = jnp.result_type(mat.density.dtype, mat.thickness.dtype)
        mass = (
            mat.density.astype(dtype)
            * mat.thickness.astype(dtype)
            * self.nodal_reference_area.astype(dtype)
        )
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        inv_mass = jnp.where(self.fixed_mask, zero, one / mass)
        return mass, inv_mass

    def initial_state(
        self,
        *,
        positions: ArrayLike | None = None,
        velocities: ArrayLike | None = None,
    ) -> XPBDShellClothState:
        """Create a canonical initial ``XPBDShellClothState``."""
        dtype = self.rest_positions.dtype
        pos = (
            self.rest_positions
            if positions is None
            else jnp.asarray(positions, dtype=dtype)
        )
        vel = (
            jnp.zeros_like(pos)
            if velocities is None
            else jnp.asarray(velocities, dtype=dtype)
        )
        if pos.shape != (self.vertex_count, 3) or vel.shape != (self.vertex_count, 3):
            raise ValueError(
                "positions and velocities must have shape (vertex_count, 3)."
            )
        vel = jnp.where(self.fixed_mask[:, None], jnp.asarray(0.0, dtype=dtype), vel)
        return XPBDShellClothState(
            positions=pos,
            velocities=vel,
            step_index=jnp.asarray(0, dtype=jnp.int32),
        )

    def _compliance_matrix(
        self, mat: XPBDShellClothMaterial, dtype: jnp.dtype, /
    ) -> Array:
        e1 = mat.young_warp.astype(dtype)
        e2 = mat.young_weft.astype(dtype)
        g12 = mat.shear_modulus.astype(dtype)
        nu12 = mat.poisson_warp_weft.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        s00 = one / e1
        s11 = one / e2
        s01 = -nu12 / e1
        s22 = one / g12
        return jnp.stack(
            (
                jnp.stack((s00, s01, zero)),
                jnp.stack((s01, s11, zero)),
                jnp.stack((zero, zero, s22)),
            ),
            axis=0,
        )

    def _solve_cloth_shared_pairs_step(
        self,
        pos: Array,
        inv_mass: Array,
        mem_lams: Array,
        hinge_lams: Array,
        max_res: Array,
        params: _ClothStepParams,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        dtype = pos.dtype
        qinv_all = self.rest_shape_inverse.astype(dtype)
        area_all = self.rest_area.astype(dtype)
        rest_ang = self.rest_dihedral.astype(dtype)
        h_weight = self.hinge_weight.astype(dtype)
        omega = jnp.asarray(self.plan.jacobi_damping, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        for part in self.shared_pair_partitions:
            stencils = self.hinge_stencils[part]
            t_pair = self.hinge_triangles[part]
            elems = _SharedPairElement(
                self.shared_pair_tri0_local[part],
                self.shared_pair_tri1_local[part],
                qinv_all[t_pair[:, 0]],
                qinv_all[t_pair[:, 1]],
                area_all[t_pair[:, 0]],
                area_all[t_pair[:, 1]],
                rest_ang[part],
                h_weight[part],
            )
            dp, l0_new, l1_new, lb_new, res = jax.vmap(
                lambda st, elem, lm0, lm1, lb: _solve_shared_triangle_pair(
                    pos[st], inv_mass[st], elem, lm0, lm1, lb, params
                )
            )(
                stencils,
                elems,
                mem_lams[t_pair[:, 0]],
                mem_lams[t_pair[:, 1]],
                hinge_lams[part],
            )
            pos = pos.at[stencils].add(dp)
            mem_lams = mem_lams.at[t_pair[:, 0]].set(l0_new)
            mem_lams = mem_lams.at[t_pair[:, 1]].set(l1_new)
            hinge_lams = hinge_lams.at[part].set(lb_new)
            max_res = jnp.maximum(max_res, jnp.max(res))

        if self.shared_pair_overflow.shape[0] > 0:
            ov = self.shared_pair_overflow
            stencils = self.hinge_stencils[ov]
            t_pair = self.hinge_triangles[ov]
            lm0_old = mem_lams[t_pair[:, 0]]
            lm1_old = mem_lams[t_pair[:, 1]]
            lb_old = hinge_lams[ov]
            counts = self.shared_pair_overflow_counts.astype(dtype)
            active = counts > zero
            safe_c = domain_guard(active, counts, one)
            w_split = safe_c * inv_mass
            elems_ov = _SharedPairElement(
                self.shared_pair_tri0_local[ov],
                self.shared_pair_tri1_local[ov],
                qinv_all[t_pair[:, 0]],
                qinv_all[t_pair[:, 1]],
                area_all[t_pair[:, 0]],
                area_all[t_pair[:, 1]],
                rest_ang[ov],
                h_weight[ov],
            )
            dp, l0_new, l1_new, lb_new, res = jax.vmap(
                lambda st, elem, lm0, lm1, lb: _solve_shared_triangle_pair(
                    pos[st], w_split[st], elem, lm0, lm1, lb, params
                )
            )(stencils, elems_ov, lm0_old, lm1_old, lb_old)
            accum = jnp.zeros_like(pos).at[stencils].add(dp)
            pos = pos + jnp.where(
                active[:, None], (omega / safe_c[:, None]) * accum, zero
            )
            mem_lams = mem_lams.at[t_pair[:, 0]].set(lm0_old + omega * (l0_new - lm0_old))
            mem_lams = mem_lams.at[t_pair[:, 1]].set(lm1_old + omega * (l1_new - lm1_old))
            hinge_lams = hinge_lams.at[ov].set(lb_old + omega * (lb_new - lb_old))
            max_res = jnp.maximum(max_res, jnp.max(res))

        return pos, mem_lams, hinge_lams, max_res

    def _solve_cloth_unmatched_tris_step(
        self,
        pos: Array,
        inv_mass: Array,
        mem_lams: Array,
        max_res: Array,
        dt: Array,
        compliance_mat: Array,
        thickness: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = pos.dtype
        qinv_all = self.rest_shape_inverse.astype(dtype)
        area_all = self.rest_area.astype(dtype)
        omega = jnp.asarray(self.plan.jacobi_damping, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        for part in self.unmatched_tri_partitions:
            tris = self.triangles[part]
            dp, l_new, res = jax.vmap(
                lambda tri, qi, ar, lm: _solve_cloth_membrane_triangle(
                    pos[tri],
                    inv_mass[tri],
                    qi,
                    ar,
                    lm,
                    dt,
                    compliance_mat,
                    thickness,
                )
            )(tris, qinv_all[part], area_all[part], mem_lams[part])
            pos = pos.at[tris].add(dp)
            mem_lams = mem_lams.at[part].set(l_new)
            max_res = jnp.maximum(max_res, jnp.max(res))

        if self.unmatched_tri_overflow.shape[0] > 0:
            ov = self.unmatched_tri_overflow
            tris = self.triangles[ov]
            lm_old = mem_lams[ov]
            counts = self.unmatched_tri_overflow_counts.astype(dtype)
            active = counts > zero
            safe_c = domain_guard(active, counts, one)
            w_split = safe_c * inv_mass
            dp, l_new, res = jax.vmap(
                lambda tri, qi, ar, lm: _solve_cloth_membrane_triangle(
                    pos[tri],
                    w_split[tri],
                    qi,
                    ar,
                    lm,
                    dt,
                    compliance_mat,
                    thickness,
                )
            )(tris, qinv_all[ov], area_all[ov], lm_old)
            accum = jnp.zeros_like(pos).at[tris].add(dp)
            pos = pos + jnp.where(
                active[:, None], (omega / safe_c[:, None]) * accum, zero
            )
            mem_lams = mem_lams.at[ov].set(lm_old + omega * (l_new - lm_old))
            max_res = jnp.maximum(max_res, jnp.max(res))

        return pos, mem_lams, max_res

    def _solve_cloth_nonshared_hinges_step(
        self,
        pos: Array,
        inv_mass: Array,
        hinge_lams: Array,
        max_res: Array,
        dt: Array,
        bending_rigidity: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = pos.dtype
        rest_ang = self.rest_dihedral.astype(dtype)
        h_weight = self.hinge_weight.astype(dtype)
        omega = jnp.asarray(self.plan.jacobi_damping, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        for part in self.nonshared_hinge_partitions:
            stencils = self.hinge_stencils[part]
            dp, lb_new, res = jax.vmap(
                lambda st, ra, hw, lb: _solve_cloth_hinge_bending(
                    pos[st], inv_mass[st], ra, hw, lb, dt, bending_rigidity
                )
            )(stencils, rest_ang[part], h_weight[part], hinge_lams[part])
            pos = pos.at[stencils].add(dp)
            hinge_lams = hinge_lams.at[part].set(lb_new)
            max_res = jnp.maximum(max_res, jnp.max(res))

        if self.nonshared_hinge_overflow.shape[0] > 0:
            ov = self.nonshared_hinge_overflow
            stencils = self.hinge_stencils[ov]
            lb_old = hinge_lams[ov]
            counts = self.nonshared_hinge_overflow_counts.astype(dtype)
            active = counts > zero
            safe_c = domain_guard(active, counts, one)
            w_split = safe_c * inv_mass
            dp, lb_new, res = jax.vmap(
                lambda st, ra, hw, lb: _solve_cloth_hinge_bending(
                    pos[st], w_split[st], ra, hw, lb, dt, bending_rigidity
                )
            )(stencils, rest_ang[ov], h_weight[ov], lb_old)
            accum = jnp.zeros_like(pos).at[stencils].add(dp)
            pos = pos + jnp.where(
                active[:, None], (omega / safe_c[:, None]) * accum, zero
            )
            hinge_lams = hinge_lams.at[ov].set(lb_old + omega * (lb_new - lb_old))
            max_res = jnp.maximum(max_res, jnp.max(res))

        return pos, hinge_lams, max_res

    def _solve_cloth_iteration(
        self,
        positions: Array,
        inv_mass: Array,
        mem_lams: Array,
        hinge_lams: Array,
        dt: Array,
        compliance_mat: Array,
        thickness: Array,
        bending_rigidity: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        max_res = jnp.asarray(0.0, dtype=positions.dtype)
        params = _ClothStepParams(dt, compliance_mat, thickness, bending_rigidity)
        pos, mem_lams, hinge_lams, max_res = self._solve_cloth_shared_pairs_step(
            positions,
            inv_mass,
            mem_lams,
            hinge_lams,
            max_res,
            params,
        )
        pos, mem_lams, max_res = self._solve_cloth_unmatched_tris_step(
            pos,
            inv_mass,
            mem_lams,
            max_res,
            dt,
            compliance_mat,
            thickness,
        )
        pos, hinge_lams, max_res = self._solve_cloth_nonshared_hinges_step(
            pos,
            inv_mass,
            hinge_lams,
            max_res,
            dt,
            bending_rigidity,
        )
        return pos, mem_lams, hinge_lams, max_res

    @checked
    def apply_velocity_damping(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        dt: ArrayLike,
        /,
        *,
        material: XPBDShellClothMaterial | None = None,
    ) -> Array:
        """Apply exact linear- and angular-momentum-conserving in-plane & hinge damping."""
        mat = self.plan.material if material is None else material
        dt_arr = _scalar_real(dt, "dt")
        pos_arr = jnp.asarray(positions)
        vel_arr = jnp.asarray(velocities)
        dtype = jnp.result_type(
            pos_arr.dtype,
            vel_arr.dtype,
            dt_arr.dtype,
            mat.in_plane_damping.dtype,
            mat.bending_damping.dtype,
        )
        pos_arr = pos_arr.astype(dtype)
        vel_arr = vel_arr.astype(dtype)
        if pos_arr.shape != (self.vertex_count, 3) or vel_arr.shape != (
            self.vertex_count,
            3,
        ):
            raise ValueError(
                "positions and velocities must have shape (vertex_count, 3)."
            )
        dt_arr = _validate_admissible(
            dt_arr.astype(dtype),
            dt_arr <= jnp.asarray(0.0, dtype=dt_arr.dtype),
            "dt must be strictly positive.",
        )
        masses, inv_mass = self.nodal_masses(material=mat)
        masses = masses.astype(dtype)
        inv_mass = inv_mass.astype(dtype)
        v_damped = _in_plane_momentum_conserving_damping(
            pos_arr,
            vel_arr,
            masses,
            inv_mass,
            self.fixed_mask,
            self.triangles,
            mat.in_plane_damping.astype(dtype),
            dt_arr,
        )
        return _hinge_momentum_conserving_damping(
            pos_arr,
            v_damped,
            inv_mass,
            self.hinge_stencils,
            mat.bending_damping.astype(dtype),
            dt_arr,
        )

    def _evaluate_cloth_energy_and_area_ratio(
        self,
        positions: Array,
        mat: XPBDShellClothMaterial,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = positions.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        e1 = mat.young_warp.astype(dtype)
        e2 = mat.young_weft.astype(dtype)
        g12 = mat.shear_modulus.astype(dtype)
        nu12 = mat.poisson_warp_weft.astype(dtype)
        nu21 = nu12 * (e2 / e1)
        denom = one - nu12 * nu21
        stiff = jnp.stack(
            (
                jnp.stack((e1 / denom, nu21 * e1 / denom, zero)),
                jnp.stack((nu12 * e2 / denom, e2 / denom, zero)),
                jnp.stack((zero, zero, g12)),
            ),
            axis=0,
        )
        thickness = mat.thickness.astype(dtype)

        def per_tri(tri: Array, qi: Array, area0: Array) -> tuple[Array, Array]:
            p = positions[tri]
            v1 = p[1] - p[0]
            v2 = p[2] - p[0]
            raw_n = jnp.cross(v1, v2)
            area = half * safe_norm(raw_n, axis=-1)
            l1 = safe_norm(v1, axis=-1)
            eps = jnp.asarray(1.0e-12, dtype=dtype)
            ax0 = domain_guard(
                l1 > eps,
                v1 / domain_guard(l1 > eps, l1, one),
                jnp.asarray((1.0, 0.0, 0.0), dtype=dtype),
            )
            b_raw = jnp.cross(raw_n, ax0)
            lb = safe_norm(b_raw, axis=-1)
            ax1 = domain_guard(
                lb > eps,
                b_raw / domain_guard(lb > eps, lb, one),
                jnp.asarray((0.0, 1.0, 0.0), dtype=dtype),
            )
            ds = jnp.stack(
                (
                    jnp.stack((jnp.dot(ax0, v1), jnp.dot(ax0, v2))),
                    jnp.stack((jnp.dot(ax1, v1), jnp.dot(ax1, v2))),
                ),
                axis=0,
            )
            f_2d = ds @ qi
            rot = signed_polar_rotation2(f_2d).value
            strain = half * (rot.T @ f_2d + f_2d.T @ rot) - jnp.eye(2, dtype=dtype)
            voigt = jnp.stack(
                (strain[0, 0], strain[1, 1], jnp.asarray(2.0, dtype=dtype) * strain[0, 1])
            )
            e_mem = half * thickness * area0 * jnp.dot(voigt, stiff @ voigt)
            return e_mem, area / area0

        mem_e, area_ratios = jax.vmap(per_tri)(
            self.triangles,
            self.rest_shape_inverse.astype(dtype),
            self.rest_area.astype(dtype),
        )
        total_e = jnp.sum(mem_e)
        if self.hinge_count > 0:
            rigidity = mat.bending_modulus.astype(dtype) * (thickness**3)

            def per_hinge(st: Array, ra: Array, hw: Array) -> Array:
                ang, _, valid = _hinge_angle_and_gradients(positions[st])
                diff = jnp.arctan2(jnp.sin(ang - ra), jnp.cos(ang - ra))
                return jnp.where(valid, half * rigidity * hw * diff * diff, zero)

            total_e = total_e + jnp.sum(
                jax.vmap(per_hinge)(
                    self.hinge_stencils,
                    self.rest_dihedral.astype(dtype),
                    self.hinge_weight.astype(dtype),
                )
            )
        degenerate = jnp.sum(
            area_ratios <= jnp.asarray(1.0e-10, dtype=dtype), dtype=jnp.int32
        )
        return total_e, jnp.min(area_ratios), degenerate

    def _validate_cloth_step_inputs(
        self,
        state: XPBDShellClothState,
        dt: ArrayLike,
        external_acceleration: ArrayLike | None,
        external_forces: ArrayLike | None,
        mat: XPBDShellClothMaterial,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dt_arr = _scalar_real(dt, "dt")
        dtype = jnp.result_type(
            state.positions.dtype,
            dt_arr.dtype,
            mat.young_warp.dtype,
            mat.thickness.dtype,
        )
        dt_arr = _validate_admissible(
            dt_arr.astype(dtype),
            dt_arr <= jnp.asarray(0.0, dtype=dt_arr.dtype),
            "dt must be strictly positive.",
        )
        pos0 = state.positions.astype(dtype)
        vel0 = state.velocities.astype(dtype)
        if pos0.shape != (self.vertex_count, 3) or vel0.shape != (self.vertex_count, 3):
            raise ValueError("State positions and velocities do not match vertex_count.")
        ext_accel = (
            jnp.zeros((self.vertex_count, 3), dtype=dtype)
            if external_acceleration is None
            else jnp.broadcast_to(
                jnp.asarray(external_acceleration, dtype=dtype), (self.vertex_count, 3)
            )
        )
        ext_forces = (
            jnp.zeros((self.vertex_count, 3), dtype=dtype)
            if external_forces is None
            else jnp.asarray(external_forces, dtype=dtype)
        )
        if ext_forces.shape != (self.vertex_count, 3):
            raise ValueError("external_forces must have shape (vertex_count, 3).")
        return dt_arr, pos0, vel0, ext_accel, ext_forces

    def _cloth_substep(
        self,
        p_c: Array,
        v_c: Array,
        masses: Array,
        inv_mass: Array,
        ext_accel: Array,
        ext_forces: Array,
        mat: XPBDShellClothMaterial,
        params: _ClothStepParams,
        element_filter: PreparedDeformableElementFilter | None,
        body_id: int,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = p_c.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        mobile = (~self.fixed_mask)[:, None]
        dt_sub = params.dt
        accel = ext_accel + inv_mass[:, None] * ext_forces
        damp = jnp.maximum(one - mat.linear_damping.astype(dtype) * dt_sub, zero)
        v_pred = jnp.where(mobile, v_c * damp + dt_sub * accel, zero)
        p_pred = p_c + dt_sub * v_pred
        mem_lams_zero = jnp.zeros((self.triangle_count, 3), dtype=dtype)
        hinge_lams_zero = jnp.zeros((self.hinge_count,), dtype=dtype)

        def iter_body(
            _: Array, inner: tuple[Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array]:
            p_i, m_lams, h_lams, _ = inner
            p_next, m_next, h_next, res_i = self._solve_cloth_iteration(
                p_i,
                inv_mass,
                m_lams,
                h_lams,
                dt_sub,
                params.compliance_mat,
                params.thickness,
                params.bending_rigidity,
            )
            if self.plan.enable_self_collision and self.plan.contact_thickness > 0.0:
                p_next, _ = project_cloth_self_collisions(
                    self,
                    p_next,
                    inv_mass,
                    jnp.asarray(self.plan.contact_thickness, dtype=dtype),
                    element_filter=element_filter,
                    body_id=body_id,
                )
            return jnp.where(mobile, p_next, p_c), m_next, h_next, res_i

        p_new, _, _, max_res = jax.lax.fori_loop(
            0,
            self.plan.solver_iterations,
            iter_body,
            (p_pred, mem_lams_zero, hinge_lams_zero, zero),
        )
        v_new = jnp.where(mobile, (p_new - p_c) / dt_sub, zero)
        v_new = _in_plane_momentum_conserving_damping(
            p_new,
            v_new,
            masses,
            inv_mass,
            self.fixed_mask,
            self.triangles,
            mat.in_plane_damping.astype(dtype),
            dt_sub,
        )
        v_new = _hinge_momentum_conserving_damping(
            p_new,
            v_new,
            inv_mass,
            self.hinge_stencils,
            mat.bending_damping.astype(dtype),
            dt_sub,
        )
        return p_new, v_new, max_res

    @checked
    def step(
        self,
        state: XPBDShellClothState,
        dt: ArrayLike,
        /,
        *,
        external_acceleration: ArrayLike | None = None,
        external_forces: ArrayLike | None = None,
        material: XPBDShellClothMaterial | None = None,
        element_filter: PreparedDeformableElementFilter | None = None,
        body_id: int = 0,
        checkpoint_mode: CheckpointedScanMode = "full",
        block_size: int | None = None,
    ) -> tuple[XPBDShellClothState, XPBDDeformableEvidence]:
        """Advance one frame by ``plan.substeps`` substepped XPBD cloth steps."""
        mat = self.plan.material if material is None else material
        dt_arr, pos0, vel0, ext_accel, ext_forces = self._validate_cloth_step_inputs(
            state, dt, external_acceleration, external_forces, mat
        )
        dtype = pos0.dtype
        masses, inv_mass = self.nodal_masses(material=mat)
        masses = masses.astype(dtype)
        inv_mass = inv_mass.astype(dtype)
        thickness = mat.thickness.astype(dtype)
        params = _ClothStepParams(
            dt=dt_arr / jnp.asarray(self.plan.substeps, dtype=dtype),
            compliance_mat=self._compliance_matrix(mat, dtype),
            thickness=thickness,
            bending_rigidity=mat.bending_modulus.astype(dtype) * (thickness**3),
        )
        xs = jnp.arange(self.plan.substeps, dtype=jnp.int32)

        def substep_body(
            carry: tuple[Array, Array], _: Array
        ) -> tuple[tuple[Array, Array], Array]:
            p_new, v_new, max_res = self._cloth_substep(
                carry[0],
                carry[1],
                masses,
                inv_mass,
                ext_accel,
                ext_forces,
                mat,
                params,
                element_filter,
                body_id,
            )
            return (p_new, v_new), max_res

        (pos_final, vel_final), res_hist = checkpointed_scan(
            substep_body,
            (pos0, vel0),
            xs,
            length=self.plan.substeps,
            mode=checkpoint_mode,
            block_size=block_size,
        )
        max_res = jnp.max(res_hist)
        kinetic = jnp.asarray(0.5, dtype=dtype) * jnp.sum(
            masses * jnp.sum(vel_final * vel_final, axis=-1)
        )
        potential, min_area_ratio, degenerate_count = (
            self._evaluate_cloth_energy_and_area_ratio(pos_final, mat)
        )
        next_state = XPBDShellClothState(
            positions=pos_final,
            velocities=vel_final,
            step_index=state.step_index + jnp.asarray(1, dtype=jnp.int32),
        )
        evidence = _build_xpbd_evidence(
            self.capability_id,
            self.prepared_id,
            self.plan.substeps,
            self.plan.solver_iterations,
            max_res,
            min_area_ratio,
            degenerate_count,
            kinetic,
            potential,
            pos_final,
            vel_final,
        )
        return next_state, evidence

    @checked
    def rollout(
        self,
        initial_state: XPBDShellClothState,
        dt: ArrayLike,
        step_count: int,
        /,
        *,
        external_acceleration: ArrayLike | None = None,
        external_forces: ArrayLike | None = None,
        material: XPBDShellClothMaterial | None = None,
        element_filter: PreparedDeformableElementFilter | None = None,
        body_id: int = 0,
        checkpoint_mode: CheckpointedScanMode = "full",
        block_size: int | None = None,
    ) -> tuple[XPBDShellClothState, XPBDDeformableEvidence]:
        """Execute a ``checkpointed_scan`` rollout of ``step_count`` cloth frames."""
        count = _validate_positive_int(step_count, "step_count", minimum=1)
        xs = jnp.arange(count, dtype=jnp.int32)

        def step_body(
            carry: XPBDShellClothState, _: Array
        ) -> tuple[XPBDShellClothState, XPBDDeformableEvidence]:
            return self.step(
                carry,
                dt,
                external_acceleration=external_acceleration,
                external_forces=external_forces,
                material=material,
                element_filter=element_filter,
                body_id=body_id,
            )

        return checkpointed_scan(
            step_body,
            initial_state,
            xs,
            length=count,
            mode=checkpoint_mode,
            block_size=block_size,
        )


__all__ = [
    "XPBD_CLOTH_SWITCH_DECLARATIONS",
    "XPBD_SHELL_CLOTH_CAPABILITY_ID",
    "XPBD_TET_SWITCH_DECLARATIONS",
    "XPBD_TETRAHEDRAL_CAPABILITY_ID",
    "CauchyStressState",
    "ClothEdgeDim",
    "ClothTriDim",
    "ClothVertexDim",
    "NonManifoldEdgePolicy",
    "PreparedXPBDShellCloth",
    "PreparedXPBDTetrahedral",
    "TetElementDim",
    "TetVertexDim",
    "VelocityAveragingMode",
    "XPBDAdmissibilityReason",
    "XPBDDeformableEvidence",
    "XPBDShellClothMaterial",
    "XPBDShellClothPlan",
    "XPBDShellClothState",
    "XPBDTetConstitutiveKind",
    "XPBDTetTopologyKind",
    "XPBDTetrahedralMaterial",
    "XPBDTetrahedralPlan",
    "XPBDTetrahedralState",
    "project_cloth_self_collisions",
]
